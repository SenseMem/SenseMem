"""Public SDK tests for semantic ordering after authoritative candidate filtering."""

from __future__ import annotations

import math
import shutil
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from sensemem import (
    Blob,
    Memory,
    Modality,
    ObservationContext,
    RetrievalScope,
)
from sensemem.exceptions import ModelError, ValidationError
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.records import RetrievalCandidateTrace
from sensemem.types import MemoryCategory


class Embedder:
    embedding_capabilities = frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO})
    embedding_model = "reranking-fixture"
    embedding_space = "reranking-fixture:64"
    embedding_dimension = 64

    def __init__(self) -> None:
        self.document_calls = 0

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        if task is EmbedTask.DOCUMENT:
            self.document_calls += 1
        return tuple(
            (
                (1.0, 0.0)
                if task is EmbedTask.QUERY
                else (0.6, 0.8)
                if "cancelled" in value.text
                else (0.95, math.sqrt(1 - 0.95**2))
                if value.assets and not value.text
                else (0.9, math.sqrt(0.19))
            )
            + (0.0,) * 62
            for value in inputs
        )

    def close(self) -> None:
        return None


class Reranker:
    reranking_model = "query-document-fixture@fixed"
    reranking_capabilities = frozenset({Modality.TEXT})

    def __init__(self, *, scores: tuple[float, ...] | None = None, fail: bool = False) -> None:
        self.calls: list[tuple[ModelInput, tuple[ModelInput, ...]]] = []
        self.scores = scores
        self.fail = fail
        self.closed = 0

    def rerank(self, query: ModelInput, documents: Sequence[ModelInput]) -> tuple[float, ...]:
        self.calls.append((query, tuple(documents)))
        if self.fail:
            raise RuntimeError("private provider body")
        if self.scores is not None:
            return self.scores
        return tuple(8.0 if "cancelled" in document.text else -3.0 for document in documents)

    def close(self) -> None:
        self.closed += 1


def test_complete_eligible_pool_is_reranked_before_limit(
    tmp_path: Path,
) -> None:
    reranker = Reranker()
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with Memory(
        tmp_path,
        embedder=Embedder(),
        reranker=reranker,
        tracer=provider.get_tracer("test"),
    ) as memory:
        decoys = [memory.add(f"confirmed reservation {index}") for index in range(12)]
        target = memory.add("cancelled reservation, refunded GBP 55")
        result = memory.search("Which reservation was cancelled?", limit=1, explain=True)
        assert result.trace is not None
        assert result.hits[0].id == target.id
        assert result.hits[0].content == target.content
        assert result.hits[0].score == pytest.approx(1.0)
        assert len(reranker.calls[0][1]) == 13
        complete = memory.search("Which reservation was cancelled?", limit=20).hits
        assert {row.id for row in complete} == {target.id, *(row.id for row in decoys)}
        spans = [
            span
            for span in exporter.get_finished_spans()
            if span.name == "sensemem.model.reranking"
        ]
        assert len(spans) == 2
        for span in spans:
            assert span.attributes is not None
            assert span.attributes["sensemem.model.batch_size"] == 13
    assert reranker.closed == 1


def test_reranker_never_receives_deleted_out_of_range_or_wrong_type_sources(
    tmp_path: Path,
) -> None:
    reranker = Reranker()
    embedder = Embedder()
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    scope = RetrievalScope(place_id="visible")
    with Memory(
        tmp_path,
        embedder=embedder,
        reranker=reranker,
    ) as memory:
        live = memory.add(
            "cancelled live",
            memory_type=MemoryCategory.EPISODIC,
            occurred_at=now,
            context=ObservationContext(place_id="visible"),
        )
        stale = memory.add(
            "stale source",
            memory_type=MemoryCategory.EPISODIC,
            occurred_at=now,
            context=ObservationContext(place_id="visible"),
        )
        memory.add(
            "wrong type",
            memory_type=MemoryCategory.PROCEDURAL,
            occurred_at=now,
            context=ObservationContext(place_id="visible"),
        )
        memory.add(
            "outside requested time",
            memory_type=MemoryCategory.EPISODIC,
            occurred_at=datetime(2022, 1, 1, tzinfo=timezone.utc),
            context=ObservationContext(place_id="visible"),
        )
        memory.add(
            "outside requested place",
            memory_type=MemoryCategory.EPISODIC,
            occurred_at=now,
            context=ObservationContext(place_id="other"),
        )
        assert memory.delete(stale.id) is True
        result = memory.search(
            "live",
            memory_type=MemoryCategory.EPISODIC,
            occurred_from=now,
            scope=scope,
            limit=5,
            explain=True,
        )
        assert result.trace is not None
        assert [row.id for row in result.hits] == [live.id]
    shutil.rmtree(tmp_path / "zvec")
    document_calls = embedder.document_calls
    with Memory(
        tmp_path,
        embedder=embedder,
        reranker=Reranker(),
    ) as rebuilt:
        assert embedder.document_calls == document_calls
        assert rebuilt.reindex() == 4
        assert (
            rebuilt.search(
                "live", memory_type=MemoryCategory.EPISODIC, occurred_from=now, scope=scope
            )
            .hits[0]
            .id
            == live.id
        )
        assert embedder.document_calls == document_calls


def test_text_reranking_scores_text_candidates_and_skips_media_only_queries(
    tmp_path: Path,
) -> None:
    reranker = Reranker()
    with Memory(
        tmp_path,
        embedder=Embedder(),
        reranker=reranker,
    ) as memory:
        media = memory.add(Blob(b"original", "image/png"))
        confirmed = memory.add("confirmed reservation")
        cancelled = memory.add("cancelled reservation")
        hits = memory.search("cancelled reservation", limit=3).hits
        assert [row.id for row in hits] == [cancelled.id, media.id, confirmed.id]
        assert len(reranker.calls[-1][1]) == 2
        captioned = memory.add(("cancelled photo caption", Blob(b"captioned", "image/png")))
        mixed = memory.search("cancelled reservation", limit=4).hits
        assert captioned.id in {row.id for row in mixed}
        assert any("cancelled photo caption" in document.text for document in reranker.calls[-1][1])
        assert len(reranker.calls[-1][1]) == 3
        calls = len(reranker.calls)
        memory.search(Blob(b"query", "image/png"), limit=3)
        assert len(reranker.calls) == calls


@pytest.mark.parametrize("scores", [(1.0,), (float("nan"), 1.0)])
def test_invalid_reranking_output_is_explicit_instead_of_silent_fallback(
    tmp_path: Path, scores: tuple[float, ...]
) -> None:
    with Memory(
        tmp_path,
        embedder=Embedder(),
        reranker=Reranker(scores=scores),
    ) as memory:
        memory.add("first")
        memory.add("second")
        with pytest.raises(ModelError) as raised:
            memory.search("query")
        assert raised.value.reason == "response_invalid"
        assert raised.value.stage == "reranking"


@pytest.mark.parametrize("limit", [1, 2])
def test_reranker_failure_is_sanitized_even_when_base_candidates_tie(
    tmp_path: Path, limit: int
) -> None:
    reranker = Reranker(fail=True)
    with Memory(
        tmp_path,
        embedder=Embedder(),
        reranker=reranker,
    ) as memory:
        memory.add("first")
        memory.add("second")
        with pytest.raises(ModelError) as raised:
            memory.search("query", limit=limit)
        assert str(raised.value) == "reranking model failed"
        assert raised.value.reason == "model_failed"
        assert raised.value.stage == "reranking"


def test_trace_reranking_logits_allow_negative_values_without_relaxing_existing_scores() -> None:
    assert (
        RetrievalCandidateTrace("source", ("index",), reranking_score=-8.0).reranking_score == -8.0
    )
    with pytest.raises(ValidationError, match="reranking_score"):
        RetrievalCandidateTrace("source", ("index",), reranking_score=float("inf"))
    with pytest.raises(ValidationError, match="must not exceed one"):
        RetrievalCandidateTrace("source", ("index",), final_score=8.0)
