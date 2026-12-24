from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from sensemem import Memory, MemorySettings
from sensemem.content import AssetRef, DerivedView
from sensemem.evidence import (
    answer_evidence_payloads,
    evidence_aliases,
)
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import ClaimDraft, StreamFrame
from sensemem.records import AnswerResult, SearchHit
from sensemem.types import AnswerPolicy, Modality

NOW = datetime(2026, 9, 7, tzinfo=timezone.utc)


def _hit(memory_id: str) -> SearchHit:
    return SearchHit(
        id=memory_id,
        content=f"content for {memory_id}",
        score=0.8,
        created_at=NOW,
    )


def test_answer_local_aliases_match_payload_labels_with_duplicate_records() -> None:
    second, first = _hit("second"), _hit("first")
    hits = (second, first, second)
    assert evidence_aliases(hits) == {"second": "E1", "first": "E2"}
    assert [payload["evidence_label"] for payload in answer_evidence_payloads(hits)] == [
        "E1",
        "E2",
        "E1",
    ]


def test_plain_text_payload_preserves_the_existing_wire_without_qualifying_provenance() -> None:
    hit = SearchHit(
        id="raw",
        content="unchanged raw memory",
        score=0.8,
        created_at=NOW,
        metadata={"capture": "sdk"},
    )

    assert json.dumps(answer_evidence_payloads((hit,)), separators=(",", ":")) == (
        '[{"evidence_label":"E1","content":"unchanged raw memory","memory_type":"semantic",'
        f'"event_level":"raw","retention_tier":"hot","created_at":"{NOW.isoformat()}",'
        '"metadata":{"capture":"sdk"}}]'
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
        _hit("plain-text"),
    )
    payloads = answer_evidence_payloads(hits)
    assert [payload["source_modality"] for payload in payloads[:-1]] == [
        "image",
        "video",
        "audio",
        "omni",
    ]
    assert "source_modality" not in payloads[-1]


def test_answer_evidence_payloads_include_non_empty_derived_views() -> None:
    plain = _hit("plain")
    with_view = SearchHit(
        id="span-1",
        content="image span",
        score=0.9,
        created_at=NOW,
        derived_views=(DerivedView(kind="visual_description", text="blue box with keys"),),
    )
    payloads = answer_evidence_payloads((plain, with_view))
    assert "derived_views" not in payloads[0]
    assert payloads[1]["derived_views"] == [
        {"kind": "visual_description", "text": "blue box with keys"}
    ]


def test_text_only_answerer_uses_derived_views_for_image_span(tmp_path: Path) -> None:
    class _TextEmbedder:
        embedding_capabilities = frozenset({Modality.TEXT})
        embedding_model = "ev-embed"
        embedding_space = "ev:4"
        embedding_dimension = 4

        def embed(
            self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
        ) -> tuple[tuple[float, ...], ...]:
            del task
            return tuple((1.0, 0.0, 0.0, 0.0) for _ in inputs)

        def close(self) -> None:
            pass

    class _TextOnlyAnswerer:
        generation_capabilities = frozenset({Modality.TEXT})
        generation_model = "ev-text-gen"
        captured_hits: tuple[SearchHit, ...] = ()

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            del question, answer_policy, exhaustive
            assert all(not hit.assets for hit in hits)
            self.captured_hits = tuple(hits)
            return AnswerResult(answer="keys are in the blue box", hits=tuple(hits))

        def close(self) -> None:
            pass

    answerer = _TextOnlyAnswerer()
    with Memory(
        tmp_path / "text_only_ask",
        embedder=_TextEmbedder(),
        answerer=answerer,
        settings=MemorySettings(enable_default_plugins=False, minimum_relevance=0.0),
    ) as mem:
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam0",
                mono_ns=0,
                wall_utc_ns=1_700_000_000_000_000_000,
                media_type="image/jpeg",
                payload=b"\xff\xd8\xff\xe0img\xff\xd9",
            ),
            auto_seal=False,
        )
        span = mem.seal_evidence_span("cam", 0, 1_000_000_000, run_plugins=False)
        mem._claim_graph.append_claims(
            "sensemem.builtin.ocr",
            "1.0.0",
            (
                ClaimDraft(
                    kind="observation",
                    subject_id=span.span_id,
                    predicate="ocr_text",
                    object_value={"text": "KEYS IN BLUE BOX"},
                    confidence=0.95,
                    evidence_refs=(span.span_id,),
                    valid_from_ns=0,
                ),
            ),
        )
        res = mem.ask("where are the keys?", limit=3)
        assert res.answer == "keys are in the blue box"
        assert answerer.captured_hits
        assert any(
            h.id == span.span_id and h.modality is Modality.TEXT and not h.assets
            for h in answerer.captured_hits
        )
