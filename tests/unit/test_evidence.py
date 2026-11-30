from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from sensemem.content import AssetRef
from sensemem.evidence import (
    answer_constraint_payloads,
    answer_evidence_payloads,
    evidence_aliases,
    evidence_identity_ids,
    retain_source_complete_hits,
)
from sensemem.prompts import generation as prompts
from sensemem.records import SearchHit
from sensemem.semantics import RecordSemantics
from sensemem.types import EvidenceBasis, Modality, RecordKind

NOW = datetime(2026, 9, 7, tzinfo=timezone.utc)


def test_answer_local_aliases_match_payload_labels_with_duplicate_records() -> None:
    second, first = _hit("second"), _hit("first")
    hits = (second, first, second)
    assert evidence_aliases(hits) == {"second": "E1", "first": "E2"}
    assert [payload["evidence_label"] for payload in answer_evidence_payloads(hits)] == [
        "E1",
        "E2",
        "E1",
    ]


def test_identity_evidence_uses_only_structured_speech_and_face_sections() -> None:
    content = "\n\n".join(
        (
            'Prose mentions identity_unwitnessed and {"speaker_id":"not-evidence"}.',
            '[speech identities:audio]\n{"segments":[{"speaker_id":"voice"},'
            '{"speaker_id":"voice"},{"speaker_id":null}]}',
            '[face identities:image]\n{"identities":[{"identity_id":"face"},'
            '{"identity_id":" "},{"speaker_id":"not-a-face"}]}',
            "[speech identities:invalid]\nnot JSON",
            '[face identities:wrong-shape]\n{"identities":"not-a-list"}',
        )
    )
    assert evidence_identity_ids(content) == (("voice",), ("face",))


def test_transport_closure_preserves_shared_sources_and_direct_partial_pool_labels() -> None:
    source = _hit("source")
    first = _hit("first", evidence_ids=(source.id,))
    second = _hit("second", evidence_ids=(source.id,))
    external = _hit("external", evidence_ids=("not-supplied",))
    hits = (first, second, source, external)
    assert retain_source_complete_hits(hits, hits) == hits
    assert retain_source_complete_hits((first, second, external), hits) == (external,)
    payload = answer_evidence_payloads((external,))[0]
    assert cast(dict[str, object], payload["context"])["sources_not_in_context"] == ["S1"]


def test_constraint_candidates_preserve_scope_and_report_competing_values() -> None:
    source = _hit("vegetarian", evidence_ids=("capture",))
    assert source.context is not None
    vegetarian = replace(
        source,
        content="Ada prefers vegetarian lunches, except when travelling.",
        context=replace(
            source.context,
            kind=RecordKind.TRAIT,
            subject="Ada",
            predicate="meal_preference",
            value="vegetarian",
            valid_from=NOW,
        ),
    )
    assert vegetarian.context is not None
    fish = replace(
        vegetarian,
        id="fish",
        content="Ada prefers fish lunches.",
        context=replace(vegetarian.context, value="fish"),
    )
    assert fish.context is not None
    other = replace(fish, id="other-person", context=replace(fish.context, subject="Bea"))
    hits = (vegetarian, fish, other)
    payloads = answer_evidence_payloads(hits)
    first, second, third = answer_constraint_payloads(hits, payloads)
    assert first["evidence_label"] == "E1"
    assert first["subject"] == "Ada"
    assert first["valid_from"] == NOW.isoformat()
    assert "read" in str(first["conditions_and_exceptions"])
    assert first["competing_evidence_labels"] == ["E2"]
    assert second["competing_evidence_labels"] == ["E1"]
    assert "competing_evidence_labels" not in third
    assert "except when travelling" in str(payloads[0]["content"])
    assert vegetarian.context is not None and vegetarian.context.evidence_ids == ("capture",)


def test_retired_or_nonoverlapping_constraints_are_not_current_competitors() -> None:
    first = _hit("first")
    assert first.context is not None
    later = datetime(2026, 9, 8, tzinfo=timezone.utc)
    first = replace(
        first,
        context=replace(
            first.context,
            kind=RecordKind.STATE,
            subject="Ada",
            predicate="preference",
            value="first",
            valid_from=NOW,
            valid_until=later,
        ),
    )
    assert first.context is not None
    second = replace(
        first,
        id="second",
        context=replace(first.context, value="second", valid_from=later, valid_until=None),
    )
    assert second.context is not None
    retired = replace(
        second, id="retired", context=replace(second.context, value="obsolete", retired_at=later)
    )
    hits = (first, second, retired)
    values = answer_constraint_payloads(hits, answer_evidence_payloads(hits))
    assert not any("competing_evidence_labels" in value for value in values)
    assert values[-1]["current_version"] is False


def _hit(
    memory_id: str,
    *,
    evidence_ids: tuple[str, ...] = (),
    source_id: str | None = None,
    supersedes_id: str | None = None,
) -> SearchHit:
    return SearchHit(
        id=memory_id,
        content=f"content for {memory_id}",
        score=0.8,
        created_at=NOW,
        context=RecordSemantics(
            kind=RecordKind.EVENT,
            basis=EvidenceBasis.MODEL_INFERENCE,
            confidence=0.7,
            valid_from=None,
            valid_until=None,
            recorded_at=NOW,
            evidence_ids=evidence_ids,
            source_id=source_id,
            supersedes_id=supersedes_id,
        ),
    )


def test_source_origin_stays_separate_from_supporting_evidence() -> None:
    hits = (
        _hit(
            "derived",
            evidence_ids=("selected-source", "omitted-support"),
            source_id="provenance-origin",
        ),
        SearchHit(
            id="selected-source",
            content="selected source",
            score=0.7,
            created_at=NOW,
        ),
    )

    context = answer_evidence_payloads(hits)[0]["context"]

    assert context == {
        "kind": "event",
        "basis": "model_inference",
        "confidence": 0.7,
        "recorded_at": NOW.isoformat(),
        "evidence_labels": ["E2", "S1"],
        "supporting_record_count": 2,
        "sources_not_in_context": ["S1"],
        "source_label": "S2",
        "source_not_in_context": True,
    }


def test_support_count_is_unique_across_selected_and_omitted_sources() -> None:
    """Repeated lineage edges remain one supporting record in the answer context."""
    hits = (
        _hit(
            "derived",
            evidence_ids=(
                "selected-source",
                "omitted-support",
                "selected-source",
                "omitted-support",
            ),
        ),
        SearchHit(
            id="selected-source",
            content="selected source",
            score=0.7,
            created_at=NOW,
        ),
    )

    context = cast(Mapping[str, object], answer_evidence_payloads(hits)[0]["context"])

    assert context["supporting_record_count"] == 2
    assert context["evidence_labels"] == ["E2", "S1"]
    assert context["sources_not_in_context"] == ["S1"]


def test_support_count_is_invariant_when_omitted_sources_switch_to_aggregate() -> None:
    """The compact projection keeps each record's unique support cardinality."""
    for omitted_count, compact in ((64, False), (65, True)):
        omitted = tuple(f"source-{index}" for index in range(omitted_count))
        hits = (
            _hit("derived", evidence_ids=("selected-source", *omitted, omitted[0])),
            SearchHit(
                id="selected-source",
                content="selected source",
                score=0.7,
                created_at=NOW,
            ),
        )

        context = cast(Mapping[str, object], answer_evidence_payloads(hits)[0]["context"])

        assert context["supporting_record_count"] == omitted_count + 1
        assert ("sources_not_in_context_count" in context) is compact


def test_origin_and_correction_do_not_increase_support_count() -> None:
    hits = (
        _hit(
            "derived",
            evidence_ids=("support",),
            source_id="origin-only",
            supersedes_id="correction-only",
        ),
    )

    context = cast(Mapping[str, object], answer_evidence_payloads(hits)[0]["context"])

    assert context["supporting_record_count"] == 1
    assert context["evidence_labels"] == ["S1"]
    assert context["source_label"] == "S2"
    assert context["supersedes_label"] == "S3"


def test_plain_text_payload_preserves_the_existing_wire_without_qualifying_provenance() -> None:
    hit = SearchHit(
        id="raw",
        content="unchanged raw memory",
        score=0.8,
        created_at=NOW,
        metadata={"capture": "sdk"},
    )

    assert json.dumps(answer_evidence_payloads((hit,)), separators=(",", ":")) == (
        '[{"content":"unchanged raw memory","memory_type":"semantic",'
        f'"created_at":"{NOW.isoformat()}","metadata":{{"capture":"sdk"}}}}]'
    )


def test_source_modality_is_the_record_kind_not_derived_text_or_supporting_source(
    tmp_path: Path,
) -> None:
    assets = []
    for kind, media_type in (
        (Modality.IMAGE, "image/png"),
        (Modality.VIDEO, "video/mp4"),
        (Modality.AUDIO, "audio/wav"),
    ):
        path = tmp_path / kind.value
        path.write_bytes(kind.value.encode())
        assets.append(
            AssetRef(
                kind.value,
                modality=kind,
                media_type=media_type,
                size_bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                path=path,
            )
        )
    hits = (
        *(
            SearchHit(asset.id, "derived description", 0.8, NOW, assets=(asset,), modality=kind)
            for asset, kind in zip(
                assets, (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO), strict=True
            )
        ),
        SearchHit(
            "mixed", "mixed description", 0.8, NOW, assets=tuple(assets), modality=Modality.OMNI
        ),
        _hit("derived-text", source_id="video", evidence_ids=("image", "video")),
    )
    payloads = answer_evidence_payloads(hits)
    assert [payload["source_modality"] for payload in payloads[:-1]] == [
        "image",
        "video",
        "audio",
        "omni",
    ]
    assert "source_modality" not in payloads[-1]


def _large_payload(source_count: int) -> tuple[tuple[SearchHit, ...], list[dict[str, object]]]:
    common = tuple(f"private-source-{index:05d}" for index in range(source_count))
    hits = (
        _hit(
            "first-derived",
            evidence_ids=("selected-source", *common),
            source_id="origin-first",
            supersedes_id="corrected-first",
        ),
        _hit(
            "second-derived",
            evidence_ids=(*common[:5], "second-only-source"),
            source_id="origin-second",
        ),
        SearchHit(
            id="selected-source",
            content="selected source",
            score=0.6,
            created_at=NOW,
        ),
    )
    return hits, answer_evidence_payloads(hits)


def test_large_omitted_fanout_is_counted_with_bounded_shared_overlap() -> None:
    hits, payloads = _large_payload(10_000)
    first = cast(Mapping[str, object], payloads[0]["context"])
    second = cast(Mapping[str, object], payloads[1]["context"])

    assert first["evidence_labels"] == ["E3"]
    assert first["supporting_record_count"] == 10_001
    assert first["sources_not_in_context_count"] == 10_000
    assert first["shared_sources_not_in_context"] == [{"evidence_label": "E2", "count": 5}]
    assert first["source_label"] == "S1"
    assert first["source_not_in_context"] is True
    assert first["supersedes_label"] == "S2"
    assert second["sources_not_in_context_count"] == 6
    assert second["supporting_record_count"] == 6
    assert second["shared_sources_not_in_context"] == [{"evidence_label": "E1", "count": 5}]

    rendered = json.dumps(payloads)
    assert "private-source-" not in rendered
    assert len(rendered) - len(json.dumps(_large_payload(100)[1])) < 10
    assert prompts.answer_system_prompt(
        has_qualified_evidence=any(hit.context is not None for hit in hits),
        has_compact_provenance=any(
            isinstance(context := payload.get("context"), dict)
            and "sources_not_in_context_count" in context
            for payload in payloads
        ),
    ) == (
        prompts.GROUNDED_SYSTEM_PROMPT
        + prompts.QUALIFIED_EVIDENCE_PROMPT
        + prompts.COMPACT_PROVENANCE_PROMPT
    )
