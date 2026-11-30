"""Text a model derived from media, kept separable from the caller's own content.

Transcripts, visual descriptions, distilled facts, and speech identities are appended behind
per-asset markers, so the caller's text stays byte-identical at the front of a record and every
reader can strip or select the derived sections without a second table.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

from sensemem.exceptions import ModelError, ValidationError
from sensemem.identity import FaceObservation, SpeakerSegment
from sensemem.infrastructure.local.store import IndexDocument, SpeechPlan, StoredAsset, StoredMemory
from sensemem.kernel.content import PreparedContent, PreparedMemory, is_derived_only_text
from sensemem.kernel.lifecycle import OperationLease
from sensemem.kernel.validation import MAX_TEXT_CHARACTERS, validated_text
from sensemem.models.base import ModelInput
from sensemem.perception import SpeechAnalysis, VisualDescription
from sensemem.processing import StageResult
from sensemem.types import MemoryCategory, Modality

# A describer is shown this write's own transcript as context, under the same labels the index
# prints (`speaker_prose`), so a fact naming a speaker resolves to the same person. Uncapped,
# one long clip's words would dominate the token budget every visual in it pays; cut at a line
# boundary so a turn is never split mid-sentence.
MAX_DESCRIBE_CONTEXT_CHARACTERS = 12_000

SPEECH_IDENTITIES_PREFIX = "[speech identities:"


@dataclass(slots=True)
class OperationAssets:
    """Transient perception and staging caches tied to one `OperationLease`."""

    lease: OperationLease = field(default_factory=OperationLease)
    transcripts: dict[str, str] = field(default_factory=dict)
    transcript_updates: dict[str, str] = field(default_factory=dict)
    speech_updates: dict[str, SpeechAnalysis] = field(default_factory=dict)
    speech_segments: dict[str, tuple[SpeakerSegment, ...]] = field(default_factory=dict)
    face_observations: dict[str, tuple[FaceObservation, ...]] = field(default_factory=dict)
    descriptions: dict[str, VisualDescription] = field(default_factory=dict)
    query_descriptions: dict[str, VisualDescription | ModelError] = field(default_factory=dict)
    # Identity ID -> inferred name and the source assets whose captions stated it. Staged rather
    # than applied on the spot: the naming assertion reindexes every memory that mentions the
    # person, and this write's own memory does not exist until it commits.
    speaker_names: dict[str, tuple[str, set[str]]] = field(default_factory=dict)
    speech_plans: list[SpeechPlan] = field(default_factory=list)
    stage_results: dict[tuple[str, str, str], StageResult] = field(default_factory=dict)
    # A naming fact that named nobody: a label no recognizer in this clip produced, an identity
    # that no longer exists by binding time, or a name that failed validation. Counted rather
    # than only logged, alongside the refusals `_bind_speaker_names` already counts for a name
    # that conflicts with one a person already carries.
    speaker_names_refused: int = 0

    @property
    def leased(self) -> list[StoredAsset]:
        return self.lease.leased

    @property
    def cleanup(self) -> list[StoredAsset]:
        return self.lease.cleanup

    @property
    def persisted(self) -> set[str]:
        return self.lease.persisted


def section_marker(kind: str, asset_id: str) -> str:
    return f"[{kind}:{asset_id}]"


def has_asset_section(text: str, asset_id: str, *kinds: str) -> bool:
    return any(f"{section_marker(kind, asset_id)}\n" in text for kind in kinds)


def strip_derived_sections(
    content: PreparedContent,
    removed: Sequence[tuple[str, str]],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Remove selected derived sections from the trailing derived suffix without touching originals."""
    original = "\n\n".join(value for kind, value in content.canonical_parts if kind == "text")
    # Enrichment follows the original words. Restrict replacement to that suffix so an
    # original quote equal to a derived section can never be edited as a side effect.
    suffix = content.text[len(original) :] if original else f"\n\n{content.text}"
    for _kind, value in removed:
        suffix = suffix.replace(f"\n\n{value}", "", 1)
    text = "\n\n".join(value for value in (original, suffix.strip()) if value)
    removed_set = set(removed)
    remaining_parts = tuple(part for part in content.canonical_parts if part not in removed_set)
    return text, remaining_parts


def prepared_from_stored(memory: StoredMemory) -> PreparedMemory:
    """Rebuild the prepared form of a captured row so one path enriches add and settle alike."""
    return PreparedMemory(
        memory_id=memory.memory_id,
        content=PreparedContent(
            text=memory.content,
            assets=memory.assets,
            modality=Modality(memory.modality),
            canonical_parts=tuple((part.kind, part.value) for part in memory.parts),
            audio_transcript=has_stream_transcript(memory.content, memory.assets),
            visual_description=has_stream_description(memory.content, memory.assets),
        ),
        metadata_json=memory.metadata_json,
        occurred_at=memory.occurred_at,
        occurred_end=memory.occurred_end,
        memory_type=MemoryCategory(memory.memory_type),
        place_id=memory.place_id,
    )


def with_stream_transcript(
    prepared: PreparedContent,
    transcript: str,
) -> PreparedContent:
    audio = tuple(asset for asset in prepared.assets if asset.modality == Modality.AUDIO.value)
    if len(audio) != 1:
        raise ValidationError("stream transcript requires exactly one audio asset")
    text = validated_text(transcript, "stream transcript")
    section = f"[transcript:{audio[0].asset_id}]\n{text}"
    return _with_stream_section(prepared, section, "audio_transcript")


def with_stream_description(
    prepared: PreparedContent,
    description: str,
) -> PreparedContent:
    visual = tuple(
        asset
        for asset in prepared.assets
        if asset.modality in {Modality.IMAGE.value, Modality.VIDEO.value}
    )
    if len(visual) != 1:
        raise ValidationError("stream description requires exactly one visual asset")
    text = validated_text(description, "stream description")
    section = f"[visual description:{visual[0].asset_id}]\n{text}"
    return _with_stream_section(prepared, section, "visual_description")


def with_stream_interpretation(
    prepared: PreparedContent,
    interpretation: str,
) -> PreparedContent:
    """Keep a stream model's lossy interpretation separate from original source text."""
    text = validated_text(interpretation, "stream interpretation")
    section = f"[model interpretation: not original evidence]\n{text}"
    return _with_stream_section(prepared, section, "model_interpretation")


def _with_stream_section(
    prepared: PreparedContent,
    section: str,
    kind: Literal["audio_transcript", "visual_description", "model_interpretation"],
) -> PreparedContent:
    content = (
        prepared.text
        if kind != "model_interpretation" and section in prepared.text
        else "\n\n".join(value for value in (prepared.text, section) if value)
    )
    if len(content) > MAX_TEXT_CHARACTERS:
        raise ValidationError(f"content text must not exceed {MAX_TEXT_CHARACTERS} characters")
    return replace(
        prepared,
        text=content,
        canonical_parts=(*prepared.canonical_parts, (kind, section)),
        audio_transcript=prepared.audio_transcript or kind == "audio_transcript",
        visual_description=prepared.visual_description or kind == "visual_description",
    )


def refresh_stream_content(existing: PreparedContent, supplied: PreparedContent) -> PreparedContent:
    """Replace explicitly supplied derived kinds without discarding other enrichment."""
    replacements = tuple(
        (kind, value) for kind, value in supplied.canonical_parts if kind not in {"text", "asset"}
    )
    if not replacements or all(part in existing.canonical_parts for part in replacements):
        return existing
    kinds = {kind for kind, _value in replacements}
    removed = tuple(part for part in existing.canonical_parts if part[0] in kinds)
    base_text, kept_parts = strip_derived_sections(existing, removed)
    text = "\n\n".join(
        value for value in (base_text, *(value for _kind, value in replacements)) if value
    )
    if len(text) > MAX_TEXT_CHARACTERS:
        raise ValidationError(f"content text must not exceed {MAX_TEXT_CHARACTERS} characters")
    return replace(
        existing,
        text=text,
        canonical_parts=(*kept_parts, *replacements),
        audio_transcript=existing.audio_transcript or supplied.audio_transcript,
        visual_description=existing.visual_description or supplied.visual_description,
    )


def has_stream_transcript(text: str, assets: Sequence[StoredAsset]) -> bool:
    return any(
        asset.modality == Modality.AUDIO.value
        and has_asset_section(text, asset.asset_id, "transcript")
        for asset in assets
    )


def has_stream_description(text: str, assets: Sequence[StoredAsset]) -> bool:
    return any(
        asset.modality in {Modality.IMAGE.value, Modality.VIDEO.value}
        and has_asset_section(text, asset.asset_id, "visual description", "facts")
        for asset in assets
    )


_NO_NAMES: Mapping[str, str] = {}


def description_sections(
    asset_id: str, description: VisualDescription, names: Mapping[str, str] = _NO_NAMES
) -> tuple[str, ...]:
    """Render one caption as the document sections it becomes, what-is-shown first.

    A caption whose visible half is empty still contributes its facts, and one with no facts is
    exactly the single section this produced before facts existed.

    `names` projects the facts half through whatever `speaker_N` -> name binding this write
    already knows, the same way transcript prose is projected (`speech_retrieval_text`) -- see
    `project_fact_labels` for why this projection runs once, here, and never again.
    """
    visible, facts = description.text, "\n".join(description.facts)
    if facts and names:
        facts = project_fact_labels(facts, names)
    return (
        *((f"[visual description:{asset_id}]\n{visible}",) if visible else ()),
        *((f"[facts:{asset_id}]\n{facts}",) if facts else ()),
    )


def project_fact_labels(facts: str, names: Mapping[str, str]) -> str:
    """Replace a speaker label with the name already known for it, at write time only.

    Unlike `[speech identities:]`, which `_retrieval_text` re-projects from the current name on
    every index rebuild, `[facts:]` is rendered once, when the memory is written, from whatever
    names this write already knows -- its own newly staged ones and any identity already named
    before it. A name a *later* clip asserts does not retroactively rewrite an earlier one's
    stored facts; only the identity's own projected name (`identities()`, `[speech identities:]`)
    stays current for a person the store keeps renaming.
    """
    for label, name in names.items():
        facts = re.sub(rf"\b{re.escape(label)}\b", name, facts)
    return facts


def derived_text(text: str, assets: Sequence[StoredAsset]) -> str:
    return "\n\n".join((*((text,) if text else ()), *transcript_sections(text, assets)))


def transcript_sections(text: str, assets: Sequence[StoredAsset]) -> tuple[str, ...]:
    """Build only transcript sections absent from this record's representation."""
    sections: list[str] = []
    seen: set[str] = set()
    for asset in assets:
        # A transcript is only ever cached for an asset the transcriber declared, so its presence
        # is the routing decision; a second modality comparison here would discard video speech.
        transcript = asset.transcript
        if not transcript or asset.asset_id in seen:
            continue
        seen.add(asset.asset_id)
        # Modality-neutral on purpose. This text becomes `memory_records.content`, which is the
        # BM25 document, so every word in the marker is a term any query matches for free -- and a
        # lexical match alone clears `minimum_relevance`. Naming the modality here labelled video
        # speech "audio" and handed every video memory a free match on that word; deriving it from
        # `asset.modality` would only move the free match to the commoner word. The modality is
        # already published on the record's assets, so nothing is lost by leaving it out.
        marker = f"[transcript:{asset.asset_id}]"
        identity_marker = f"[speech identities:{asset.asset_id}]\n"
        if marker not in text and identity_marker not in text:
            sections.append(f"{marker}\n{transcript}")
    return tuple(sections)


def speech_identity_text(
    text: str,
    assets: Sequence[StoredAsset],
    segments_by_asset: Mapping[str, tuple[SpeakerSegment, ...]],
) -> str:
    sections = [text] if text else []
    for asset in dict.fromkeys(asset.asset_id for asset in assets):
        segments = segments_by_asset[asset]
        if not segments:
            continue
        sections.append(
            f"[speech identities:{asset}]\n"
            + json.dumps(
                speech_evidence(asset, segments), ensure_ascii=False, separators=(",", ":")
            )
        )
    return "\n\n".join(sections)


def speech_evidence(asset_id: str, segments: Sequence[SpeakerSegment]) -> dict[str, object]:
    """Shape one asset's speaker evidence: the form the document holds and the projection reads."""
    return {
        "asset_id": asset_id,
        "segments": [
            {
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "text": segment.text,
                "speaker_id": segment.speaker_id,
                "speaker_name": segment.speaker_name,
                "identity_score": segment.identity_score,
            }
            for segment in segments
        ],
    }


def truncated_describe_context(text: str) -> str:
    """Cap what a describer is shown of a clip's own words at a bounded character budget.

    Cut at a line boundary -- each line is one speaker's turn (see `speaker_prose`) -- so a
    truncated context still ends on a whole turn rather than a sentence sliced in half.
    """
    if len(text) <= MAX_DESCRIBE_CONTEXT_CHARACTERS:
        return text
    cut = text.rfind("\n", 0, MAX_DESCRIBE_CONTEXT_CHARACTERS)
    return text[:cut] if cut > 0 else text[:MAX_DESCRIBE_CONTEXT_CHARACTERS]


def speaker_prose(asset_id: str, segments: Sequence[SpeakerSegment]) -> str | None:
    """Render one asset's turns as the prose the index carries, or None when nothing was said.

    Routed through the stored evidence shape and `speech_retrieval_text` rather than formatted
    here, so the labels a describer is shown are byte-for-byte the labels the searchable document
    prints. Anything else and a fact naming `speaker_2` would name a different person than the
    transcript the reader sees.
    """
    if not segments:
        return None
    return speech_retrieval_text(
        json.dumps(speech_evidence(asset_id, segments), ensure_ascii=False), asset_id
    )


def _speaker_alias(speaker_id: object, aliases: dict[str, str]) -> str | None:
    """Assign each per-run `identity_*` ID a deterministic `speaker_N` alias in encounter order."""
    if isinstance(speaker_id, str) and speaker_id.startswith("identity_"):
        return aliases.setdefault(speaker_id, f"speaker_{len(aliases) + 1}")
    return speaker_id if isinstance(speaker_id, str) else None


def speaker_labels(segments: Sequence[SpeakerSegment]) -> dict[str, str]:
    """Map each per-run identity ID to the stable `speaker_N` label the projection prints."""
    labels: dict[str, str] = {}
    for segment in segments:
        _speaker_alias(segment.speaker_id, labels)
    return labels


def face_identity_text(
    text: str,
    assets: Sequence[StoredAsset],
    observations_by_asset: Mapping[str, tuple[FaceObservation, ...]],
) -> str:
    sections = [text] if text else []
    for asset_id in dict.fromkeys(asset.asset_id for asset in assets):
        grouped: dict[str, list[FaceObservation]] = {}
        for observation in observations_by_asset[asset_id]:
            grouped.setdefault(observation.identity_id, []).append(observation)
        if not grouped:
            continue
        identities = []
        for identity_id, observations in grouped.items():
            times = tuple(
                observation.observed_at_ms
                for observation in observations
                if observation.observed_at_ms is not None
            )
            scores = tuple(
                observation.identity_score
                for observation in observations
                if observation.identity_score is not None
            )
            identities.append(
                {
                    "identity_id": identity_id,
                    "identity_name": observations[0].identity_name,
                    "first_observed_at_ms": min(times) if times else None,
                    "last_observed_at_ms": max(times) if times else None,
                    "observation_count": len(observations),
                    "representative_box": observations[0].bounding_box,
                    "max_identity_score": max(scores) if scores else None,
                }
            )
        evidence = {"asset_id": asset_id, "identities": identities}
        sections.append(
            f"[face identities:{asset_id}]\n"
            + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
        )
    return "\n\n".join(sections)


def has_indexed_speech(memory: StoredMemory) -> bool:
    """Report whether stored content carries a speech projection that names its speakers."""
    return any(
        has_asset_section(memory.content, asset.asset_id, "speech identities")
        for asset in memory.assets
        if asset.modality in {"audio", "video"}
    )


def without_speech_identities(text: str, asset_ids: Sequence[str]) -> str:
    markers = tuple(f"{section_marker('speech identities', asset_id)}\n" for asset_id in asset_ids)
    return "\n\n".join(section for section in text.split("\n\n") if not section.startswith(markers))


def retrieval_content(prepared: PreparedContent) -> PreparedContent:
    if SPEECH_IDENTITIES_PREFIX not in prepared.text:
        return prepared
    asset_ids = frozenset(asset.asset_id for asset in prepared.assets)
    return replace(
        prepared,
        text=_retrieval_text(prepared.text, asset_ids),
        canonical_parts=tuple(
            (kind, _retrieval_text(value, asset_ids))
            if kind == "text" and SPEECH_IDENTITIES_PREFIX in value
            else (kind, value)
            for kind, value in prepared.canonical_parts
        ),
    )


def retrieval_document(
    document: IndexDocument,
    asset_ids: frozenset[str],
) -> IndexDocument:
    if SPEECH_IDENTITIES_PREFIX not in document.content:
        return document
    return replace(document, content=_retrieval_text(document.content, asset_ids))


def _retrieval_text(text: str, asset_ids: frozenset[str]) -> str:
    sections = []
    for section in text.split("\n\n"):
        marker, separator, payload = section.partition("\n")
        if separator and marker.startswith(SPEECH_IDENTITIES_PREFIX) and marker.endswith("]"):
            asset_id = marker.removeprefix(SPEECH_IDENTITIES_PREFIX).removesuffix("]")
            if asset_id in asset_ids:
                projected = speech_retrieval_text(payload, asset_id)
                if projected is not None:
                    sections.append(f"{marker}\n{projected}")
                    continue
        sections.append(section)
    return "\n\n".join(sections)


def speech_retrieval_text(payload: str, asset_id: str) -> str | None:
    """Project stored speech evidence into the prose the derived index and embedding should carry.

    Stored content keeps the JSON, because the answering model reads it as structured evidence and
    needs the timings and scores. The derived projections do not: as JSON, `start_ms`, `end_ms`,
    `speaker_id` and `identity_score` all became BM25 tokens surrounding the words someone
    actually said, and the embedder encoded the schema along with the speech. Index content is the
    only lever that moves the R@20 ceiling, so the projection carries the utterance and who said
    it and nothing else.

    An unstable per-run `identity_*` id is still replaced by a stable `speaker_N` alias, which is
    what this function existed for: without it a recognizer that re-minted a person rewrote every
    document that mentioned them. A named speaker is projected under their name, which is also the
    token a caller would search for.
    """
    try:
        evidence = json.loads(payload)
        if not isinstance(evidence, dict) or evidence.get("asset_id") != asset_id:
            return None
        segments = evidence["segments"]
        if not isinstance(segments, list):
            return None
        aliases: dict[str, str] = {}
        lines = []
        for segment in segments:
            if not isinstance(segment, dict) or "speaker_id" not in segment:
                return None
            speaker_id = _speaker_alias(segment.get("speaker_id"), aliases)
            name = segment.get("speaker_name")
            speaker = name if isinstance(name, str) and name.strip() else speaker_id
            spoken = segment.get("text")
            said = spoken.strip() if isinstance(spoken, str) else ""
            if not isinstance(speaker, str) or not speaker.strip():
                if said:
                    lines.append(said)
                continue
            lines.append(f"{speaker.strip()}: {said}" if said else speaker.strip())
        if not lines:
            # Nothing was said, so there is no prose to carry. Leaving the payload alone keeps an
            # empty analysis byte-identical to what it was before this projection existed.
            return payload
        return "\n".join(lines)
    except (KeyError, TypeError, ValueError):
        return None


def validated_descriptions(
    descriptions: object, inputs: Sequence[ModelInput]
) -> tuple[VisualDescription, ...]:
    if not isinstance(descriptions, (tuple, list)) or len(descriptions) != len(inputs):
        raise ModelError("vision model returned invalid output", reason="response_invalid")
    if any(not isinstance(description, VisualDescription) for description in descriptions):
        raise ModelError("vision model returned invalid output", reason="response_invalid")
    values = tuple(cast(VisualDescription, value) for value in descriptions)
    if any(len(description.content) > MAX_TEXT_CHARACTERS for description in values):
        raise ModelError(
            "vision description exceeded the supported text length", reason="payload_too_large"
        )
    return values


def has_derived_text(text: str, asset_id: str, modality: Modality) -> bool:
    """A representation belongs to one asset, never to an entire mixed observation."""
    kinds: list[str] = []
    if modality in {Modality.AUDIO, Modality.VIDEO}:
        kinds.extend(("transcript", "speech identities"))
    if modality in {Modality.IMAGE, Modality.VIDEO}:
        kinds.extend(("visual description", "facts"))
    markers = {section_marker(kind, asset_id) for kind in kinds}
    return any(
        marker in markers and bool(body.strip())
        for section in text.split("\n\n")
        for marker, _, body in (section.partition("\n"),)
    )


def derived_modalities(values: Sequence[ModelInput]) -> frozenset[Modality]:
    """Report modalities with a source-backed representation for every supplied asset."""
    available: set[Modality] = set()
    missing: set[Modality] = set()
    for value in values:
        for asset in value.assets:
            modality = asset.modality
            if modality is not None:
                available.add(modality)
                if not has_derived_text(value.text, asset.id, modality):
                    missing.add(modality)
    return frozenset(available - missing)


def with_descriptions(
    prepared: PreparedContent,
    descriptions: Mapping[str, VisualDescription | ModelError],
    *,
    names_for: Callable[[str], Mapping[str, str]] | None = None,
) -> PreparedContent:
    """Attach bounded, source-labelled descriptions without changing source identity."""
    sections = tuple(
        section
        for asset in prepared.assets
        if (description := descriptions.get(asset.asset_id)) is not None
        and not isinstance(description, ModelError)
        and not has_stream_description(prepared.text, (asset,))
        for section in description_sections(
            asset.asset_id,
            description,
            _NO_NAMES if names_for is None else names_for(asset.asset_id),
        )
    )
    if not sections:
        return prepared
    text = prepared.text
    parts = list(prepared.canonical_parts)
    described = prepared.visual_description
    for section in sections:
        candidate = "\n\n".join(value for value in (text, section) if value)
        if len(candidate) <= MAX_TEXT_CHARACTERS:
            text = candidate
            parts.append(("visual_description", section))
            described = True
    return replace(prepared, text=text, canonical_parts=tuple(parts), visual_description=described)


def route_input(
    prepared: PreparedContent,
    value: ModelInput,
    supported: frozenset[Modality],
    operation: str,
) -> ModelInput:
    """Keep native assets, substituting only source-backed text for unsupported assets."""
    missing = value.modalities - supported
    if not missing:
        return value
    if missing == {Modality.TEXT} and is_derived_only_text(prepared):
        return ModelInput(assets=value.assets)
    unsupported = []
    for asset in prepared.assets:
        modality = Modality(asset.modality)
        if modality in supported:
            continue
        transcript = bool(asset.transcript and asset.transcript.strip())
        if Modality.TEXT not in supported or not (
            transcript or has_derived_text(prepared.text, asset.asset_id, modality)
        ):
            unsupported.append(modality)
    if Modality.TEXT in missing:
        unsupported.append(Modality.TEXT)
    if unsupported:
        names = ", ".join(sorted({modality.value for modality in unsupported}))
        raise ModelError(
            f"configured {operation} model does not support: {names}",
            reason="unsupported_modality",
        )
    text = derived_text(value.text, prepared.assets)
    assets = tuple(asset for asset in value.assets if asset.modality in supported)
    if not text and not assets:
        raise ModelError(
            f"configured {operation} model has no usable representation",
            reason="unsupported_modality",
        )
    return ModelInput(text=text, assets=assets, parts=value.parts)
