"""Built-in evidence-gated cross-modal identity linker speaking only OmniPluginABI."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    ClaimDraft,
    ClaimView,
    IsolationMode,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
_FACE_PREDICATES = frozenset({"face_observed", "face_obs"})
_VOICE_PREDICATES = frozenset({"voice_observed", "voice_obs"})


@dataclass(frozen=True, slots=True)
class _FaceObs:
    subject_id: str
    claim_id: str
    confidence: float
    mouth_activity: float | None


@dataclass(frozen=True, slots=True)
class _VoiceObs:
    subject_id: str
    claim_id: str
    confidence: float


def _unit_threshold(value: float, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValidationError(f"{label} must be within [0.0, 1.0]")
    return float(value)


def _optional_unit_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return max(0.0, min(1.0, num))


def _claim_matches_span(
    claim: ClaimView,
    span_id: str,
    span_blobs: frozenset[str],
    mono_window_ns: tuple[int, int],
) -> bool:
    for ref in claim.evidence_refs:
        if ref == span_id or ref == f"span:{span_id}" or ref.startswith(f"{span_id}:"):
            return True
    if span_blobs and any(ref in span_blobs for ref in claim.evidence_refs):
        mono_start, mono_end = mono_window_ns
        if claim.valid_from_ns <= mono_end and (
            claim.valid_until_ns is None or claim.valid_until_ns >= mono_start
        ):
            return True
    return False


def _collect_container_mouth(
    container: Mapping[str, object],
    by_entity: dict[str, float],
    scalar_mouth: float | None,
) -> float | None:
    raw_mouth = container.get("mouth_activity")
    if isinstance(raw_mouth, Mapping):
        for key, val in raw_mouth.items():
            if isinstance(key, str) and key.strip():
                parsed = _optional_unit_float(val)
                if parsed is not None:
                    eid = key.strip()
                    by_entity[eid] = max(by_entity.get(eid, 0.0), parsed)
    else:
        parsed_scalar = _optional_unit_float(raw_mouth)
        if parsed_scalar is not None:
            scalar_mouth = (
                parsed_scalar if scalar_mouth is None else max(scalar_mouth, parsed_scalar)
            )
    for list_key in ("detections", "faces", "regions"):
        items = container.get(list_key)
        if not isinstance(items, Sequence) or isinstance(items, str | bytes | bytearray):
            continue
        for item in items:
            if isinstance(item, Mapping):
                _record_entity_mouth(item, by_entity)
    _record_entity_mouth(container, by_entity)
    return scalar_mouth


def _record_entity_mouth(item: Mapping[str, object], by_entity: dict[str, float]) -> None:
    raw_eid = item.get("entity_id", item.get("face_label"))
    parsed = _optional_unit_float(item.get("mouth_activity"))
    if isinstance(raw_eid, str) and raw_eid.strip() and parsed is not None:
        eid = raw_eid.strip()
        by_entity[eid] = max(by_entity.get(eid, 0.0), parsed)


def _extract_rollup_mouth_map(plugin_input: PluginInput) -> tuple[dict[str, float], float | None]:
    by_entity: dict[str, float] = {}
    scalar_mouth: float | None = None
    for sl in plugin_input.channel_slices.values():
        if not isinstance(sl.rollup, Mapping):
            continue
        summary = sl.rollup.get("summary")
        containers = (summary, sl.rollup) if isinstance(summary, Mapping) else (sl.rollup,)
        for container in containers:
            scalar_mouth = _collect_container_mouth(container, by_entity, scalar_mouth)
    return by_entity, scalar_mouth


def _extract_claim_mouth(
    claim: ClaimView,
    rollup_by_entity: Mapping[str, float],
) -> float | None:
    if isinstance(claim.object_value, Mapping):
        direct = _optional_unit_float(claim.object_value.get("mouth_activity"))
        if direct is not None:
            return direct
        raw_eid = claim.object_value.get("entity_id")
        if isinstance(raw_eid, str) and raw_eid.strip() in rollup_by_entity:
            return rollup_by_entity[raw_eid.strip()]
    return rollup_by_entity.get(claim.subject_id)


def _merge_face_obs(existing: _FaceObs | None, incoming: _FaceObs) -> _FaceObs:
    if existing is None:
        return incoming
    if incoming.mouth_activity is not None and existing.mouth_activity is not None:
        if incoming.mouth_activity > existing.mouth_activity:
            return incoming
        if incoming.mouth_activity < existing.mouth_activity:
            return existing
    elif incoming.mouth_activity is not None and existing.mouth_activity is None:
        return incoming
    elif existing.mouth_activity is not None and incoming.mouth_activity is None:
        return existing
    return incoming if incoming.confidence > existing.confidence else existing


class CrossModalIdentityPlugin:
    """Evidence-gated cross-modal face <-> voice identity linker over OmniPluginABI.

    Consumes active atomic ``face_observed`` and ``voice_observed`` claims for the
    current span and emits ``same_as`` merges only when visual mouth activity and
    multi-face disambiguation margins satisfy strict evidence gates, otherwise
    emitting non-merging ``candidate_same_as`` links.
    """

    def __init__(
        self,
        *,
        active_speaker_min_mouth: float = 0.70,
        active_speaker_min_margin: float = 0.35,
        off_screen_max_mouth: float = 0.30,
        version: str = "1.0.0",
        isolation: IsolationMode = "inline",
        timeout_ms: int = 300,
        max_concurrency: int = 2,
        cost_units: float = 0.2,
        max_standby: int = 0,
    ) -> None:
        self._active_speaker_min_mouth = _unit_threshold(
            active_speaker_min_mouth, "active_speaker_min_mouth"
        )
        self._active_speaker_min_margin = _unit_threshold(
            active_speaker_min_margin, "active_speaker_min_margin"
        )
        self._off_screen_max_mouth = _unit_threshold(off_screen_max_mouth, "off_screen_max_mouth")
        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.identity_linker",
            version=version,
            capabilities=frozenset({"identity.cross_modal"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=_DEFAULT_TIERS,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            max_standby=max_standby,
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def _collect_span_observations(
        self, plugin_input: PluginInput
    ) -> tuple[list[_FaceObs], list[_VoiceObs]]:
        span_blobs = frozenset(
            bid for sl in plugin_input.channel_slices.values() for bid in sl.blob_ids
        )
        rollup_mouth_by_entity, scalar_mouth = _extract_rollup_mouth_map(plugin_input)
        faces_by_subj: dict[str, _FaceObs] = {}
        voices_by_subj: dict[str, _VoiceObs] = {}
        for claim in plugin_input.existing_claims:
            if claim.status != "active":
                continue
            if not _claim_matches_span(
                claim, plugin_input.span_id, span_blobs, plugin_input.mono_window_ns
            ):
                continue
            if claim.predicate in _FACE_PREDICATES:
                obs = _FaceObs(
                    subject_id=claim.subject_id,
                    claim_id=claim.claim_id,
                    confidence=claim.confidence,
                    mouth_activity=_extract_claim_mouth(claim, rollup_mouth_by_entity),
                )
                faces_by_subj[claim.subject_id] = _merge_face_obs(
                    faces_by_subj.get(claim.subject_id), obs
                )
            elif claim.predicate in _VOICE_PREDICATES:
                v_obs = _VoiceObs(
                    subject_id=claim.subject_id,
                    claim_id=claim.claim_id,
                    confidence=claim.confidence,
                )
                prev_v = voices_by_subj.get(claim.subject_id)
                if prev_v is None or v_obs.confidence > prev_v.confidence:
                    voices_by_subj[claim.subject_id] = v_obs
        faces = list(faces_by_subj.values())
        if len(faces) == 1 and faces[0].mouth_activity is None and scalar_mouth is not None:
            faces[0] = _FaceObs(
                subject_id=faces[0].subject_id,
                claim_id=faces[0].claim_id,
                confidence=faces[0].confidence,
                mouth_activity=scalar_mouth,
            )
        voices = sorted(voices_by_subj.values(), key=lambda v: (-v.confidence, v.subject_id))
        return faces, voices

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        faces, voices = self._collect_span_observations(plugin_input)
        if not faces or not voices:
            return PluginOutput()
        mono_start, mono_end = plugin_input.mono_window_ns
        if len(voices) > 1:
            return self._emit_multi_voice_candidates(
                plugin_input.span_id, faces, voices, mono_start, mono_end
            )
        if len(faces) == 1:
            return self._link_single_face(
                plugin_input.span_id, faces[0], voices[0], mono_start, mono_end
            )
        return self._link_multi_face(plugin_input.span_id, faces, voices[0], mono_start, mono_end)

    def close(self) -> None:
        return None

    def _link_single_face(
        self,
        span_id: str,
        face: _FaceObs,
        voice: _VoiceObs,
        mono_start: int,
        mono_end: int,
    ) -> PluginOutput:
        if face.subject_id == voice.subject_id:
            return PluginOutput()
        refs = (span_id, face.claim_id, voice.claim_id)
        deps = (face.claim_id, voice.claim_id)
        if face.mouth_activity is not None and face.mouth_activity < self._off_screen_max_mouth:
            return PluginOutput(
                claims=(
                    ClaimDraft(
                        kind="candidate_link",
                        subject_id=face.subject_id,
                        predicate="candidate_same_as",
                        object_value={
                            "target": voice.subject_id,
                            "reason": "off_screen_voice",
                            "mouth_activity": round(face.mouth_activity, 4),
                            "span_id": span_id,
                        },
                        confidence=round(min(face.confidence, voice.confidence) * 0.5, 4),
                        evidence_refs=refs,
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                        depends_on=deps,
                    ),
                )
            )
        obj: dict[str, object] = {
            "target": voice.subject_id,
            "reason": "single_face_cooccurrence",
            "span_id": span_id,
        }
        if face.mouth_activity is not None:
            obj["mouth_activity"] = round(face.mouth_activity, 4)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id=face.subject_id,
                    predicate="same_as",
                    object_value=obj,
                    confidence=round(min(face.confidence, voice.confidence), 4),
                    evidence_refs=refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                    depends_on=deps,
                ),
            )
        )

    def _link_multi_face(
        self,
        span_id: str,
        faces: Sequence[_FaceObs],
        voice: _VoiceObs,
        mono_start: int,
        mono_end: int,
    ) -> PluginOutput:
        ranked = sorted(
            faces,
            key=lambda f: (
                -(0.0 if f.mouth_activity is None else f.mouth_activity),
                -f.confidence,
                f.subject_id,
            ),
        )
        top = ranked[0]
        second = ranked[1]
        top_mouth = 0.0 if top.mouth_activity is None else top.mouth_activity
        second_mouth = 0.0 if second.mouth_activity is None else second.mouth_activity
        margin = top_mouth - second_mouth

        if (
            top_mouth >= self._active_speaker_min_mouth
            and margin >= self._active_speaker_min_margin
        ):
            if top.subject_id == voice.subject_id:
                return PluginOutput()
            return PluginOutput(
                claims=(
                    ClaimDraft(
                        kind="identity_binding",
                        subject_id=top.subject_id,
                        predicate="same_as",
                        object_value={
                            "target": voice.subject_id,
                            "reason": "active_speaker",
                            "mouth_activity": round(top_mouth, 4),
                            "margin": round(margin, 4),
                            "span_id": span_id,
                        },
                        confidence=round(min(top.confidence, voice.confidence, top_mouth), 4),
                        evidence_refs=(span_id, top.claim_id, voice.claim_id),
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                        depends_on=(top.claim_id, voice.claim_id),
                    ),
                )
            )

        reason = (
            "off_screen_voice" if top_mouth < self._off_screen_max_mouth else "ambiguous_speaker"
        )
        drafts: list[ClaimDraft] = []
        for face in ranked:
            if face.subject_id == voice.subject_id:
                continue
            mouth_val = 0.0 if face.mouth_activity is None else face.mouth_activity
            drafts.append(
                ClaimDraft(
                    kind="candidate_link",
                    subject_id=face.subject_id,
                    predicate="candidate_same_as",
                    object_value={
                        "target": voice.subject_id,
                        "reason": reason,
                        "mouth_activity": round(mouth_val, 4),
                        "span_id": span_id,
                    },
                    confidence=round(min(face.confidence, voice.confidence) * 0.5, 4),
                    evidence_refs=(span_id, face.claim_id, voice.claim_id),
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                    depends_on=(face.claim_id, voice.claim_id),
                )
            )
        return PluginOutput(claims=tuple(drafts))

    def _emit_multi_voice_candidates(
        self,
        span_id: str,
        faces: Sequence[_FaceObs],
        voices: Sequence[_VoiceObs],
        mono_start: int,
        mono_end: int,
    ) -> PluginOutput:
        ranked_faces = sorted(
            faces,
            key=lambda f: (
                -(0.0 if f.mouth_activity is None else f.mouth_activity),
                -f.confidence,
                f.subject_id,
            ),
        )
        top_voice = voices[0]
        drafts: list[ClaimDraft] = []
        for face in ranked_faces:
            if face.subject_id == top_voice.subject_id:
                continue
            mouth_val = 0.0 if face.mouth_activity is None else face.mouth_activity
            drafts.append(
                ClaimDraft(
                    kind="candidate_link",
                    subject_id=face.subject_id,
                    predicate="candidate_same_as",
                    object_value={
                        "target": top_voice.subject_id,
                        "reason": "multiple_voices",
                        "mouth_activity": round(mouth_val, 4),
                        "span_id": span_id,
                    },
                    confidence=round(min(face.confidence, top_voice.confidence) * 0.5, 4),
                    evidence_refs=(span_id, face.claim_id, top_voice.claim_id),
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                    depends_on=(face.claim_id, top_voice.claim_id),
                )
            )
        return PluginOutput(claims=tuple(drafts))


__all__ = ["CrossModalIdentityPlugin"]
