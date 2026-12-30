from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import shutil
import sqlite3
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import MISSING, asdict, dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event, Thread
from typing import ClassVar, cast

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer

import sensemem.configuration as configuration_module
import sensemem.memory as memory_module
from sensemem import (
    AsyncMemory,
    FaceAnalysis,
    FaceEmbedding,
    FacePlugin,
    MemoryPlugins,
    MemorySettings,
    SpeakerEmbedding,
    SpeechAnalysis,
    SpeechTurn,
    VoiceprintPlugin,
)
from sensemem.content import AssetRef, Blob
from sensemem.exceptions import (
    MemoryNotFoundError,
    ModelError,
    StorageError,
    ValidationError,
)
from sensemem.infrastructure.local.store import (
    IndexDocument,
)
from sensemem.infrastructure.local.store.embeddings import EmbeddingProjectionStore
from sensemem.infrastructure.local.zvec_index import IndexHit
from sensemem.memory import Memory
from sensemem.models.base import EmbedTask, ModelInput, StreamingGenerationBackend
from sensemem.models.openai_completion import OpenAICompletion
from sensemem.plugin_abi import StreamFrame
from sensemem.records import AnswerResult, MemoryRecord, SearchHit
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import (
    AbstentionReason,
    AnswerPolicy,
    IndexQuantization,
    MemoryCategory,
    Modality,
    RetrievalMode,
)

ALL_INPUT_MODALITIES = frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO})


@dataclass(frozen=True, slots=True)
class _Capabilities:
    embedding: frozenset[Modality]
    generation: frozenset[Modality]
    transcription: frozenset[Modality]


class _FakeModels:
    def __init__(
        self,
        *,
        model: str = "fake-embedding",
        transcription_space: str = "fake-asr:test",
        capabilities: _Capabilities | None = None,
    ) -> None:
        self.embed_batches: list[tuple[str, ...]] = []
        self.embed_inputs: list[tuple[ModelInput, ...]] = []
        self.embed_tasks: list[EmbedTask] = []
        self.answer_calls: list[tuple[ModelInput, tuple[SearchHit, ...]]] = []
        # Whether the reader uses program order (predicate or sequence), rather than rank order.
        self.exhaustive_calls: list[bool] = []
        self.transcribe_calls: list[tuple[AssetRef, ...]] = []
        # The recall plan this backend replies with, and every planning call it was asked for.
        # None is a backend that plans nothing, which is what most of these tests want.
        self.recall_plan: str | None = None
        self.plan_error: ModelError | None = None
        self.plan_calls: list[tuple[str, datetime, str, str]] = []
        # How many of the next answers report thin evidence, which is what a second recall
        # round exists to respond to.
        self.abstentions = 0
        self.embedding_model = model
        self.embedding_space = f"{model}:2:test"
        self.transcription_model = "fake-transcription"
        self.transcription_space = transcription_space
        self.embedding_dimension = 2
        self.fail_embedding = False
        # Asset ids the model refuses to carry inline, mirroring a provider's per-item size limit.
        self.oversized_assets: frozenset[str] = frozenset()
        selected = capabilities or _Capabilities(
            embedding=ALL_INPUT_MODALITIES,
            generation=ALL_INPUT_MODALITIES,
            transcription=frozenset({Modality.AUDIO}),
        )
        self.embedding_capabilities = selected.embedding
        self.generation_capabilities = selected.generation
        self.transcription_capabilities = selected.transcription
        self.closed = False
        self.close_calls = 0

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        if self.fail_embedding:
            raise ModelError("simulated embedding failure", stage="embed")
        batch = tuple(inputs)
        if any(asset.id in self.oversized_assets for value in batch for asset in value.assets):
            raise ModelError(
                "encoded inline model media item exceeds the limit",
                reason="payload_too_large",
            )
        self.embed_inputs.append(batch)
        self.embed_batches.append(tuple(value.text for value in batch))
        self.embed_tasks.append(task)
        return tuple(
            (1.0, 0.0) if "red" in value.text.casefold() else (0.0, 1.0) for value in batch
        )

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        grounded = tuple(hits)
        self.answer_calls.append((question, grounded))
        self.exhaustive_calls.append(exhaustive)
        answer = f"Grounded in: {grounded[0].content}" if grounded else "I do not know."
        if self.abstentions:
            self.abstentions -= 1
            return AnswerResult(
                answer=answer,
                hits=grounded,
                abstained=True,
                abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
            )
        return AnswerResult(answer=answer, hits=grounded)

    def plan_recall(
        self,
        question: str,
        *,
        reference_at: datetime,
        corpus_digest: str,
        attempted: str = "",
    ) -> str | None:
        self.plan_calls.append((question, reference_at, corpus_digest, attempted))
        if self.plan_error is not None:
            raise self.plan_error
        return self.recall_plan

    def transcribe(self, assets: Sequence[AssetRef]) -> tuple[str, ...]:
        batch = tuple(assets)
        self.transcribe_calls.append(batch)
        return tuple("spoken red wrench" for _asset in batch)

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class _FakeEmbedder:
    def __init__(
        self,
        *,
        capabilities: frozenset[Modality] = ALL_INPUT_MODALITIES,
        model_id: str = "fake-separate-embedding",
    ) -> None:
        self.embedding_capabilities = capabilities
        self.embedding_model = model_id
        self.embedding_space = f"{model_id}:2:test"
        self.embedding_dimension = 2
        self.embed_inputs: list[tuple[ModelInput, ...]] = []
        self.embed_tasks: list[EmbedTask] = []
        self.closed = False
        self.close_calls = 0

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        batch = tuple(inputs)
        self.embed_inputs.append(batch)
        self.embed_tasks.append(task)
        return tuple(
            (1.0, 0.0) if "red" in value.text.casefold() else (0.0, 1.0) for value in batch
        )

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class _FakeSpeech:
    transcription_capabilities = frozenset({Modality.AUDIO, Modality.VIDEO})
    transcription_model = "fake-funasr"
    transcription_space = "fake-funasr:speech:test"

    def __init__(self) -> None:
        self.calls: list[tuple[AssetRef, ...]] = []
        self.closed = False

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[SpeechAnalysis, ...]:
        batch = tuple(assets)
        self.calls.append(batch)
        return tuple(
            SpeechAnalysis(
                turns=(SpeechTurn(0, 900, "spoken red wrench", "0"),),
                speakers=(SpeakerEmbedding("0", (1.0, 0.0)),),
            )
            for _asset in batch
        )

    def close(self) -> None:
        self.closed = True


class _FakeFace:
    face_capabilities = frozenset({Modality.IMAGE, Modality.VIDEO})
    face_model = "fake-sface"
    face_space = "fake-sface:2:test"
    face_analysis_space = "fake-yunet-sface:test"

    def __init__(self) -> None:
        self.calls: list[tuple[AssetRef, ...]] = []
        self.closed = False

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[FaceAnalysis, ...]:
        batch = tuple(assets)
        self.calls.append(batch)
        return tuple(
            FaceAnalysis(
                (
                    FaceEmbedding(
                        "face-0",
                        (0.0, 1.0),
                        (0.1, 0.1, 0.4, 0.5),
                        100 if asset.modality is Modality.VIDEO else None,
                    ),
                )
            )
            for asset in batch
        )

    def close(self) -> None:
        self.closed = True


class _FakeIndex:
    documents_by_path: ClassVar[dict[str, dict[str, IndexDocument]]] = {}
    instances: ClassVar[list[_FakeIndex]] = []

    def __init__(
        self,
        path: str | Path,
        dimension: int,
        *,
        quantization: IndexQuantization = IndexQuantization.NONE,
        primary_space_id: str | None = None,
        spaces: Mapping[str, int] | None = None,
    ) -> None:
        self.path = Path(path).resolve()
        self.dimension = dimension
        self.quantization = quantization
        self.primary_space_id = primary_space_id
        self.spaces = dict(spaces) if spaces is not None else {}
        key = str(self.path)
        if not self.path.exists():
            self.documents_by_path[key] = {}
            self.path.mkdir(parents=True)
        self.documents = self.documents_by_path.setdefault(key, {})
        self.fail_next_flush = False
        self.hits_override: tuple[IndexHit, ...] | None = None
        self.dense_hits_override: tuple[IndexHit, ...] | None = None
        self.lexical_hits_override: tuple[IndexHit, ...] | None = None
        self.upsert_calls: list[tuple[str, ...]] = []
        self.flush_calls = 0
        self.delete_calls: list[tuple[str, ...]] = []
        self.dense_search_calls = 0
        self.lexical_search_calls = 0
        self.lexical_queries: list[str] = []
        self.optimize_calls = 0
        self.optimize_if_needed_calls = 0
        self.rebuild_calls = 0
        self.rebuild_batch_sizes: list[int] = []
        self.fail_next_rebuild = False
        self.closed = False
        self.instances.append(self)

    @classmethod
    def reset(cls) -> None:
        cls.documents_by_path.clear()
        cls.instances.clear()

    def upsert(self, documents: Sequence[IndexDocument]) -> None:
        self.upsert_calls.append(tuple(document.embedding.embedding_id for document in documents))
        for document in documents:
            self.documents[document.embedding.embedding_id] = document

    def delete(self, ids: Sequence[str]) -> None:
        self.delete_calls.append(tuple(ids))
        for document_id in ids:
            self.documents.pop(document_id, None)

    def search(
        self,
        values: Sequence[float],
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        ef: int | None = None,
        exact: bool = False,
    ) -> tuple[IndexHit, ...]:
        self.dense_search_calls += 1
        if self.dense_hits_override is not None:
            return self.dense_hits_override[:limit]
        if self.hits_override is not None:
            return self.hits_override[:limit]
        return tuple(
            IndexHit(id=document_id, relevance=0.75, confidence=0.75)
            for document_id, document in self.documents.items()
            if (space_id is None or document.embedding.space_id == space_id)
            and (task is None or document.embedding.task == task)
            and self._matches_projection(document, place_id, identity_id)
            and self._matches_time_and_type(document, memory_type, occurred_from, occurred_until)
        )[:limit]

    @staticmethod
    def _matches_projection(
        document: IndexDocument,
        place_id: str | None,
        identity_id: str | None,
    ) -> bool:
        return (place_id is None or document.place_id == place_id) and (
            identity_id is None or identity_id in document.entity_ids
        )

    def lexical_search(
        self,
        text: str,
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> tuple[IndexHit, ...]:
        self.lexical_search_calls += 1
        self.lexical_queries.append(text)
        if self.lexical_hits_override is not None:
            return self.lexical_hits_override[:limit]
        if self.hits_override is not None:
            return tuple(hit for hit in self.hits_override if hit.lexical_match)[:limit]
        query_terms = set(re.findall(r"\w+", text.casefold()))
        matched = []
        for document_id, document in self.documents.items():
            embedding = document.embedding
            if space_id is not None and embedding.space_id != space_id:
                continue
            if task is not None and embedding.task != task:
                continue
            if not self._matches_projection(document, place_id, identity_id):
                continue
            if not self._matches_time_and_type(
                document, memory_type, occurred_from, occurred_until
            ):
                continue
            if query_terms & set(re.findall(r"\w+", document.content.casefold())):
                matched.append(document_id)
        return tuple(
            IndexHit(
                id=document_id,
                relevance=61 / (60 + rank),
                confidence=0.0,
                lexical_match=True,
            )
            for rank, document_id in enumerate(sorted(matched)[:limit], start=1)
        )

    @staticmethod
    def _matches_time_and_type(
        document: IndexDocument | None,
        memory_type: str | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
    ) -> bool:
        if memory_type is None and occurred_from is None and occurred_until is None:
            return True
        if document is None or (memory_type is not None and document.memory_type != memory_type):
            return False
        if occurred_from is None and occurred_until is None:
            return True
        occurred_at = document.occurred_at
        if occurred_at is None:
            return False
        occurred_end = document.occurred_end or occurred_at + timedelta(microseconds=1)
        return (occurred_from is None or occurred_end > occurred_from) and (
            occurred_until is None or occurred_at < occurred_until
        )

    def flush(self) -> None:
        self.flush_calls += 1
        if self.fail_next_flush:
            self.fail_next_flush = False
            raise RuntimeError("simulated flush failure")

    def optimize(self, *, concurrency: int = 0) -> None:
        self.optimize_calls += 1

    def optimize_if_needed(
        self, *, minimum_unindexed: int = 100_000, minimum_flushes: int = 64
    ) -> bool:
        self.optimize_if_needed_calls += 1
        return False

    def rebuild(
        self,
        documents: Iterable[IndexDocument],
        *,
        batch_size: int = 1_024,
        optimize_concurrency: int = 0,
    ) -> int:
        self.rebuild_calls += 1
        self.rebuild_batch_sizes.append(batch_size)
        self.documents.clear()
        count = 0
        for document in documents:
            self.documents[document.embedding.embedding_id] = document
            count += 1
            if self.fail_next_rebuild:
                self.fail_next_rebuild = False
                raise RuntimeError("simulated interrupted rebuild")
        self.flush()
        return count

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _fake_index(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeIndex.reset()
    monkeypatch.setattr(memory_module, "ZvecIndex", _FakeIndex)


def _memory(
    data_dir: Path,
    models: _FakeModels | None = None,
    *,
    embedder: _FakeEmbedder | None = None,
    transcriber: _FakeSpeech | None = None,
    decay_half_life_days: float | None = None,
    evidence_budget_chars: int | None = None,
    minimum_relevance: float = MemorySettings().minimum_relevance,
    ambiguity_margin: float = MemorySettings().ambiguity_margin,
    index_quantization: IndexQuantization = IndexQuantization.NONE,
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
    tracer: Tracer | None = None,
) -> Memory:
    models = models or _FakeModels()
    return Memory(
        data_dir,
        embedder=models if embedder is None else embedder,
        answerer=models,
        transcriber=models if transcriber is None else transcriber,
        settings=MemorySettings(
            decay_half_life_days=decay_half_life_days,
            evidence_budget_chars=evidence_budget_chars,
            minimum_relevance=minimum_relevance,
            ambiguity_margin=ambiguity_margin,
            index_quantization=index_quantization,
            retrieval_mode=retrieval_mode,
        ),
        tracer=tracer,
    )


def test_crud_search_ask_and_stable_duplicate(tmp_path: Path) -> None:
    models = _FakeModels()
    occurred_at = datetime(2026, 8, 27, 9, 30, tzinfo=timezone(timedelta(hours=8)))

    with _memory(tmp_path, models) as memory:
        first = memory.add(
            "  red screwdriver in drawer two  ",
            occurred_at=occurred_at,
            metadata={"room": "workshop", "priority": 2},
        )
        duplicate = memory.add(
            "red screwdriver in drawer two",
            occurred_at=occurred_at.astimezone(timezone.utc),
            metadata={"priority": 2, "room": "workshop"},
        )
        assert duplicate == first
        assert len(first.id) == 64
        assert len(models.embed_batches) == 1
        assert memory.get(first.id) == first

        hits = memory.search("red screwdriver").hits
        assert [hit.id for hit in hits] == [first.id]
        answer = memory.ask("where is the red screwdriver?")
        assert first.content in answer.answer
        assert answer.hits[0].id == first.id

        assert memory.delete(first.id) is True
        assert memory.delete(first.id) is False
        with pytest.raises(MemoryNotFoundError):
            memory.get(first.id)

    assert models.closed is True
    assert models.close_calls == 1


def test_lexical_mode_ranks_by_native_full_text_relevance(tmp_path: Path) -> None:
    models = _FakeModels()
    with _memory(
        tmp_path,
        models,
        retrieval_mode=RetrievalMode.LEXICAL,
    ) as memory:
        first = memory.add("marigold courtyard first")
        second = memory.add("marigold courtyard second")
        index = _FakeIndex.instances[-1]
        parent_by_embedding = {
            embedding_id: document.embedding.memory_id
            for embedding_id, document in index.documents.items()
        }
        first_embedding_id = next(
            embedding_id
            for embedding_id, memory_id in parent_by_embedding.items()
            if memory_id == first.id
        )
        second_embedding_id = next(
            embedding_id
            for embedding_id, memory_id in parent_by_embedding.items()
            if memory_id == second.id
        )
        index.lexical_hits_override = (
            IndexHit(id=first_embedding_id, relevance=0.2, lexical_match=True),
            IndexHit(id=second_embedding_id, relevance=0.9, lexical_match=True),
        )

        hits = memory.search("where is the marigold?").hits

    assert [hit.id for hit in hits] == [second.id, first.id]


def test_placed_memory_keeps_its_id_without_crossing_places(
    tmp_path: Path,
) -> None:
    context = ObservationContext(place_id="kitchen")
    with _memory(tmp_path, _FakeModels()) as memory:
        original = memory.add("red toolbox", context=context)

    with _memory(tmp_path, _FakeModels()) as memory:
        duplicate = memory.add("red toolbox", context=context)
        other = memory.add(
            "red toolbox",
            context=ObservationContext(place_id="garage"),
        )
        assert duplicate.id == original.id
        assert other.id != original.id
        assert memory.get(original.id).place_id == "kitchen"
        assert memory.get(other.id).place_id == "garage"
        assert [
            hit.id
            for hit in memory.search(
                "red toolbox",
                scope=RetrievalScope(place_id="kitchen"),
            ).hits
        ] == [original.id]
        assert [
            hit.id
            for hit in memory.search(
                "red toolbox",
                scope=RetrievalScope(place_id="garage"),
            ).hits
        ] == [other.id]
        assert memory.delete(original.id) is True
        with pytest.raises(MemoryNotFoundError):
            memory.get(original.id)


def test_memory_traces_end_to_end_stages(tmp_path: Path) -> None:
    class StreamingModels(_FakeModels):
        generation_model = "fake-generation"

        def stream_answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
        ) -> Generator[str, None, AnswerResult]:
            yield "grounded "
            yield "answer"
            return AnswerResult(answer="grounded answer", hits=tuple(hits))

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    models = StreamingModels()
    with Memory(
        tmp_path,
        embedder=models,
        answerer=models,
        transcriber=models,
        tracer=provider.get_tracer("test"),
    ) as memory:
        memory.add("red trace evidence")
        assert memory.ask("what is red?").answer == "grounded answer"
    provider.shutdown()

    spans = exporter.get_finished_spans()
    names = {span.name for span in spans}
    assert {
        "sensemem.add_many",
        "sensemem.ask",
        "sensemem.model.embedding",
    } <= names
    embedding_spans = [span for span in spans if span.name == "sensemem.model.embedding"]
    assert len(embedding_spans) == 2


def test_trace_errors_never_export_exception_details(tmp_path: Path) -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    models = _FakeModels()
    with Memory(tmp_path, embedder=models, tracer=provider.get_tracer("test")) as memory:
        with pytest.raises(ValidationError):
            memory.add(tmp_path / "private-missing-image.png")
        models.fail_embedding = True
        with pytest.raises(ModelError):
            memory.add("private model input")
    provider.shutdown()

    failed = tuple(
        span
        for span in exporter.get_finished_spans()
        if span.status.status_code is StatusCode.ERROR
    )
    assert {span.name for span in failed} >= {
        "sensemem.add_many",
        "sensemem.model.embedding",
    }
    assert all(not span.events and span.status.description is None for span in failed)


def test_streaming_answer_reports_only_the_hits_the_stream_used(tmp_path: Path) -> None:
    class SelectingStreamModels(_FakeModels):
        def stream_answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> Generator[str, None, AnswerResult]:
            yield "grounded"
            return AnswerResult(answer="grounded", hits=(hits[0],))

    models = SelectingStreamModels()
    with _memory(tmp_path, models) as memory:
        memory.add_many(("red first", "red second"))
        result = memory.ask("red", limit=2)

    assert result.answer == "grounded"
    assert len(result.hits) == 1


def test_streaming_answer_preserves_structured_abstention(tmp_path: Path) -> None:
    class AbstainingStreamModels(_FakeModels):
        def stream_answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> Generator[str, None, AnswerResult]:
            yield "unknown"
            return AnswerResult(
                answer="unknown",
                hits=(hits[0],),
                abstained=True,
                abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
            )

    with _memory(tmp_path, AbstainingStreamModels()) as memory:
        memory.add("red evidence")
        result = memory.ask("red")

    assert result.abstained is True
    assert result.abstention_reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    assert len(result.hits) == 1


def test_openai_stream_marks_an_empty_retrieval_as_insufficient_evidence(tmp_path: Path) -> None:
    with Memory(
        tmp_path,
        embedder=_FakeModels(),
        answerer=OpenAICompletion(),
    ) as memory:
        result = memory.ask("unknown")

    assert result.abstained is True
    assert result.abstention_reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    assert result.hits == ()


def test_memory_types_are_stable_and_filterable(tmp_path: Path) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        semantic = memory.add("shared instruction")
        assert memory.add("shared instruction", memory_type=MemoryCategory.SEMANTIC) == semantic
        episodic = memory.add("shared instruction", memory_type=MemoryCategory.EPISODIC)
        procedural = memory.add("shared instruction", memory_type=MemoryCategory.PROCEDURAL)
        _FakeIndex.instances[-1].hits_override = tuple(
            IndexHit(id=record.id, relevance=1.0) for record in (semantic, procedural, episodic)
        )

        assert len({semantic.id, episodic.id, procedural.id}) == 3
        assert semantic.memory_type is MemoryCategory.SEMANTIC
        assert (
            memory.search("shared", memory_type=MemoryCategory.EPISODIC).hits[0].id == episodic.id
        )
        assert (
            memory.search("shared", memory_type=MemoryCategory.PROCEDURAL).hits[0].id
            == procedural.id
        )
        with pytest.raises(ValidationError, match="MemoryCategory"):
            memory.add("invalid type", memory_type="episodic")  # type: ignore[arg-type]


def test_explicit_event_range_is_a_strict_overlap_filter(tmp_path: Path) -> None:
    start = datetime(2026, 8, 17, tzinfo=timezone.utc)
    until = datetime(2026, 8, 24, tzinfo=timezone.utc)
    with _memory(tmp_path, _FakeModels()) as memory:
        memory.add("project review without a time")
        before = memory.add(
            "project review before",
            occurred_at=datetime(2026, 8, 16, tzinfo=timezone.utc),
        )
        overlap = memory.add(
            "project review overlap",
            occurred_at=datetime(2026, 8, 16, tzinfo=timezone.utc),
            occurred_end=datetime(2026, 8, 18, tzinfo=timezone.utc),
        )
        inside = memory.add(
            "project review inside",
            occurred_at=datetime(2026, 8, 20, tzinfo=timezone.utc),
        )
        boundary = memory.add(
            "project review boundary",
            occurred_at=until,
        )

        bounded = memory.search(
            "project review",
            occurred_from=start,
            occurred_until=until,
        ).hits
        from_only = memory.search("project review", occurred_from=until).hits
        until_only = memory.search("project review", occurred_until=start).hits

    assert {hit.id for hit in bounded} == {overlap.id, inside.id}
    assert [hit.id for hit in from_only] == [boundary.id]
    assert {hit.id for hit in until_only} == {before.id, overlap.id}


@pytest.mark.parametrize(
    ("occurred_from", "occurred_until", "message"),
    [
        (datetime(2026, 8, 20, tzinfo=timezone.utc).replace(tzinfo=None), None, "occurred_from"),
        (None, datetime(2026, 8, 20, tzinfo=timezone.utc).replace(tzinfo=None), "occurred_until"),
        (
            datetime(2026, 8, 21, tzinfo=timezone.utc),
            datetime(2026, 8, 20, tzinfo=timezone.utc),
            "later than",
        ),
    ],
)
def test_explicit_event_range_is_validated_before_embedding(
    tmp_path: Path,
    occurred_from: datetime | None,
    occurred_until: datetime | None,
    message: str,
) -> None:
    models = _FakeModels()
    with _memory(tmp_path, models) as memory, pytest.raises(ValidationError, match=message):
        memory.search(
            "project review",
            occurred_from=occurred_from,
            occurred_until=occurred_until,
        )

    assert models.embed_batches == []


def test_search_explain_reports_bounded_candidates_without_evidence_content(
    tmp_path: Path,
) -> None:
    models = _FakeModels()
    with Memory(
        tmp_path,
        embedder=models,
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        first = memory.add(
            ("private-alpha", "atomic child"),
            metadata={"private": "metadata-secret"},
        )
        memory.add("private-beta")

        result = memory.search("private-alpha", limit=1, explain=True)
        assert result.trace is not None
        ordinary = memory.search("private-alpha", limit=1).hits

    assert result.hits == ordinary
    assert [hit.id for hit in result.hits] == [first.id]
    assert len(result.trace.candidates) == 1
    candidate = result.trace.candidates[0]
    assert candidate.memory_id == first.id
    assert candidate.rank == 1
    assert candidate.final_score == result.hits[0].score
    serialized = json.dumps(asdict(result.trace))
    assert all(
        secret not in serialized
        for secret in ("private-alpha", "private-beta", "metadata-secret", "atomic child")
    )


@pytest.mark.parametrize("days", [True, 0, -1, float("nan"), float("inf"), "7"])
def test_decay_half_life_rejects_invalid_values(tmp_path: Path, days: object) -> None:
    with pytest.raises(ValidationError, match="positive finite number"):
        Memory(tmp_path, embedder=_FakeModels(), settings=MemorySettings(decay_half_life_days=days))  # type: ignore[arg-type]


def test_text_reranking_does_not_override_strong_semantic_evidence(tmp_path: Path) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        semantic = memory.add("A scarlet package reached the destination.")
        question_echo = memory.add("Did the red parcel arrive?")
        _FakeIndex.instances[-1].hits_override = (
            IndexHit(id=question_echo.id, relevance=0.1, confidence=0.9, lexical_match=True),
            IndexHit(id=semantic.id, relevance=0.9, confidence=0.95),
        )

        hits = memory.search("Did the red parcel arrive?", limit=2).hits

    assert [hit.id for hit in hits] == [semantic.id, question_echo.id]


def test_exact_lexical_evidence_beats_a_weak_dense_neighbor(tmp_path: Path) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        exact = memory.add("obsidian key green drawer")
        neighbor = memory.add("unrelated scene")
        index = _FakeIndex.instances[-1]
        index.dense_hits_override = (
            IndexHit(id=neighbor.id, relevance=0.72, confidence=0.86),
            IndexHit(id=exact.id, relevance=0.1, confidence=0.55),
        )
        index.lexical_hits_override = (
            IndexHit(id=exact.id, relevance=1.0, confidence=0.0, lexical_match=True),
        )

        hits = memory.search("obsidian key green drawer", limit=2).hits

    assert [hit.id for hit in hits] == [exact.id, neighbor.id]


def test_lexical_candidate_confidence_does_not_decay_with_its_result_rank(
    tmp_path: Path,
) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        exact = memory.add("BMVC hotel reservation total cost")
        index = _FakeIndex.instances[-1]
        index.dense_hits_override = ()
        index.lexical_hits_override = (
            IndexHit(id=exact.id, relevance=0.2, confidence=0.0, lexical_match=True),
        )

        hits = memory.search("BMVC accommodation total", limit=1).hits

    assert [hit.id for hit in hits] == [exact.id]


def test_evidence_budget_rejects_values_that_cannot_bound_anything(tmp_path: Path) -> None:
    for value in (0, -1, True):
        with pytest.raises(ValidationError, match="evidence_budget_chars"):
            Memory(
                tmp_path,
                embedder=_FakeModels(),
                settings=MemorySettings(evidence_budget_chars=value),
            )
    with Memory(
        tmp_path, embedder=_FakeModels(), settings=MemorySettings(evidence_budget_chars=None)
    ) as memory:
        assert memory._settings.evidence_budget is None


def test_event_span_overlapping_query_day_is_temporally_exact(tmp_path: Path) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        spanning = memory.add(
            "overnight project review",
            occurred_at=datetime(2026, 8, 19, 23, tzinfo=timezone.utc),
            occurred_end=datetime(2026, 8, 20, 1, tzinfo=timezone.utc),
        )
        memory.add(
            "later project review",
            occurred_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
        )

        hit = memory.search("What happened on 2026-08-20?", limit=1).hits[0]

    assert hit.id == spanning.id
    assert hit.occurred_end == datetime(2026, 8, 20, 1, tzinfo=timezone.utc)


def test_ask_without_answerer_fails_before_retrieval(tmp_path: Path) -> None:
    models = _FakeModels()
    with Memory(
        tmp_path,
        embedder=models,
        settings=MemorySettings(decay_half_life_days=7),
    ) as memory:
        memory.add("red target")
        index = _FakeIndex.instances[-1]

        with pytest.raises(ModelError, match="answer backend is not configured") as unconfigured:
            memory.ask("red target")
        assert unconfigured.value.reason == "backend_not_configured"
        assert unconfigured.value.retryable is False

        assert models.embed_tasks == [EmbedTask.DOCUMENT]
        assert index.dense_search_calls == 0
        assert index.lexical_search_calls == 0


def test_unsupported_schema_is_permanent_where_a_busy_directory_is_not(tmp_path: Path) -> None:
    with _memory(tmp_path) as memory:
        memory.add("remember this")

    with closing(sqlite3.connect(tmp_path / "state.sqlite3")) as connection:
        connection.execute("PRAGMA user_version = 999")
        connection.commit()

    with pytest.raises(StorageError) as failure:
        _memory(tmp_path)

    assert failure.value.reason == "schema_unsupported"
    assert failure.value.retryable is False
    assert failure.value.stage == "open"


def test_a_failing_batch_item_rejects_empty_text(tmp_path: Path) -> None:
    with _memory(tmp_path) as memory, pytest.raises(ValidationError, match="non-empty text"):
        memory.add_many(("first", "second", "   "))


def test_storage_failures_name_the_stage_that_failed(tmp_path: Path) -> None:
    with _memory(tmp_path) as memory:
        memory.add("remember this")
        with (
            _failing_store(memory._store.claim_graph, "query_claims"),
            pytest.raises(StorageError) as failure,
        ):
            memory.list()

    assert failure.value.reason == "io_failed"
    assert failure.value.retryable is False


@contextmanager
def _failing_store(family: object, method: str) -> Iterator[None]:
    original = getattr(family, method)

    def fail(*_args: object, **_kwargs: object) -> object:
        raise sqlite3.OperationalError("disk I/O error")

    setattr(family, method, fail)
    try:
        yield
    finally:
        setattr(family, method, original)


def test_explicit_embedder_owns_embedding_and_models_own_generation(tmp_path: Path) -> None:
    models = _FakeModels()
    embedder = _FakeEmbedder(capabilities=frozenset({Modality.TEXT}))

    with _memory(tmp_path, models, embedder=embedder) as memory:
        record = memory.add("red separate backend")
        answer = memory.ask("where is red?")
        document = _FakeIndex.instances[-1].documents[record.id]

        assert answer.hits[0].id == record.id
        assert models.embed_batches == []
        assert models.answer_calls
        assert embedder.embed_tasks == [EmbedTask.DOCUMENT, EmbedTask.QUERY]
        assert document.embedding.model_id == embedder.embedding_model
        assert document.embedding.space_id == embedder.embedding_space

        stored_image = memory.add(Blob(b"unsupported image", "image/png", "frame.png"))
        assert stored_image.assets[0].media_type == "image/png"
        assert embedder.embed_tasks == [EmbedTask.DOCUMENT, EmbedTask.QUERY]

    assert embedder.close_calls == 1
    assert models.close_calls == 1


def test_memory_composes_explicit_plugins_and_local_policy(tmp_path: Path) -> None:
    models = _FakeModels()
    faces = _FakeFace()
    plugins = MemoryPlugins(
        embedder=models,
        answerer=models,
        transcriber=models,
        plugins=(FacePlugin(backend=faces, owns_backend=True),),
    )
    config = MemorySettings(
        index_quantization=IndexQuantization.FP16,
        minimum_relevance=0,
        ambiguity_margin=0,
        decay_half_life_days=7,
    )

    with Memory.from_plugins(tmp_path, plugins=plugins, settings=config) as memory:
        assert memory.add("red plugin-composed memory")
        assert memory._backends.embedder is models
        assert memory._backends.answerer is models
        assert memory._backends.transcriber is models
        assert "identity.face" in memory.capabilities.dynamic_capabilities
        assert _FakeIndex.instances[-1].quantization is IndexQuantization.FP16
        assert memory._settings.minimum_relevance == 0
        assert memory._settings.ambiguity_margin == 0
        assert memory._settings.decay_half_life == timedelta(days=7)

    assert models.close_calls == 1
    assert faces.closed is True


def test_memory_from_config_uses_the_same_kernel_and_closes_resolved_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = _FakeEmbedder()
    answerer = _FakeModels()
    speech = _FakeSpeech()
    faces = _FakeFace()
    monkeypatch.setattr(configuration_module, "_build_embedding", lambda _spec: embedder)
    monkeypatch.setattr(configuration_module, "_build_generation", lambda _spec: answerer)
    monkeypatch.setattr(configuration_module, "_build_speech", lambda _spec: speech)
    monkeypatch.setattr(configuration_module, "_build_face", lambda _spec: faces)

    config = {
        "data_dir": tmp_path,
        "embedding": {
            "provider": "sentence-transformers",
            "model": "google/embeddinggemma-2",
            "revision": "a" * 40,
        },
        "generation": {"provider": "openai", "model": "gpt-5-mini"},
        "speech": {"provider": "funasr"},
        "plugins": [
            {
                "factory": "sensemem.plugin.face",
                "options": {
                    "provider": "opencv",
                    "detector_model": tmp_path / "yunet.onnx",
                    "recognizer_model": tmp_path / "sface.onnx",
                },
            }
        ],
        "settings": {
            "index_quantization": "fp16",
            "minimum_relevance": 0,
        },
    }

    with Memory.from_config(config) as memory:
        record = memory.add("red declarative memory")
        assert memory.search("red declarative").hits[0].id == record.id
        assert memory._backends.embedder is embedder
        assert memory._backends.answerer is answerer
        assert memory._backends.transcriber is speech
        assert "identity.face" in memory.capabilities.dynamic_capabilities
        assert memory._settings.minimum_relevance == 0
        assert _FakeIndex.instances[-1].quantization is IndexQuantization.FP16

    assert embedder.close_calls == 1
    assert answerer.close_calls == 1
    assert speech.closed is True
    assert faces.closed is True


def test_memory_from_config_reports_the_invalid_field_before_opening_storage(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "store"
    with pytest.raises(ValidationError, match=r"config\.embedding\.provider"):
        Memory.from_config(
            {
                "data_dir": data_dir,
                "embedding": {"provider": "unknown"},
            }
        )

    assert not data_dir.exists()


def test_memory_from_config_validates_settings_before_building_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_build(_spec: object) -> object:
        pytest.fail("backend construction must follow settings validation")

    monkeypatch.setattr(configuration_module, "_build_embedding", unexpected_build)

    with pytest.raises(ValidationError, match=r"config\.settings\.minimum_relevance"):
        Memory.from_config(
            {
                "embedding": {
                    "provider": "sentence-transformers",
                    "model": "google/embeddinggemma-2",
                    "revision": "a" * 40,
                },
                "settings": {"minimum_relevance": 2},
            }
        )


def test_config_resolution_closes_an_earlier_backend_when_a_later_one_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = _FakeEmbedder()
    monkeypatch.setattr(configuration_module, "_build_embedding", lambda _spec: embedder)

    def fail(_spec: object) -> object:
        raise ValidationError("generation config failed")

    monkeypatch.setattr(configuration_module, "_build_generation", fail)

    with pytest.raises(ValidationError, match="generation config failed"):
        Memory.from_config(
            {
                "embedding": {
                    "provider": "sentence-transformers",
                    "model": "google/embeddinggemma-2",
                    "revision": "a" * 40,
                },
                "generation": {"provider": "openai"},
            }
        )

    assert embedder.close_calls == 1


def test_memory_rejects_invalid_composition_values(tmp_path: Path) -> None:
    plugins = MemoryPlugins(embedder=_FakeModels())
    with pytest.raises(ValidationError, match="plugins"):
        Memory.from_plugins(tmp_path, plugins=object())  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="settings"):
        Memory.from_plugins(tmp_path, plugins=plugins, settings=object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "protocol"),
    [
        ("embedder", "EmbeddingBackend"),
        ("answerer", "GenerationBackend"),
        ("transcriber", "SpeechBackend or TranscriptionBackend"),
        ("vision_describer", "VisionDescriptionBackend"),
        ("reranker", "RerankingBackend"),
    ],
)
def test_memory_plugins_reject_malformed_adapters_before_opening_storage(
    tmp_path: Path,
    field: str,
    protocol: str,
) -> None:
    values: dict[str, object] = {"embedder": _FakeModels(), field: object()}
    data_dir = tmp_path / field

    for bundled in (False, True):
        with pytest.raises(ValidationError, match=rf"plugins\.{field}.*{protocol}"):
            if bundled:
                Memory.from_plugins(
                    data_dir,
                    plugins=MemoryPlugins(**values),  # type: ignore[arg-type]
                )
            else:
                Memory(data_dir, **values)  # type: ignore[arg-type]
        assert not data_dir.exists()


def test_async_memory_rejects_anything_but_an_open_memory(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Memory instance"):
        AsyncMemory(cast(Memory, object()))
    memory = Memory(tmp_path, embedder=_FakeEmbedder())
    memory.close()
    with pytest.raises(StorageError, match="closed"):
        asyncio.run(AsyncMemory(memory).__aenter__())


def test_plugin_composition_stays_in_constructor_parity() -> None:
    parameters = inspect.signature(Memory).parameters
    # The async facade wraps an open Memory rather than repeating its constructor.
    assert list(inspect.signature(AsyncMemory).parameters) == ["memory"]
    assert (
        inspect.signature(Memory.search).parameters
        == inspect.signature(AsyncMemory.search).parameters
    )
    assert (
        inspect.signature(Memory.from_plugins).parameters
        == inspect.signature(AsyncMemory.from_plugins).parameters
    )
    assert (
        inspect.signature(Memory.from_config).parameters
        == inspect.signature(AsyncMemory.from_config).parameters
    )
    for name, method in vars(Memory).items():
        if name.startswith("_") or not inspect.isfunction(method):
            continue
        asynchronous = getattr(AsyncMemory, name)
        synchronous_parameters = inspect.signature(method).parameters
        asynchronous_parameters = inspect.signature(asynchronous).parameters
        assert {
            key: value.replace(annotation=inspect.Parameter.empty)
            for key, value in synchronous_parameters.items()
        } == {
            key: value.replace(annotation=inspect.Parameter.empty)
            for key, value in asynchronous_parameters.items()
        }, name
        if name != "ask_stream":
            assert (
                inspect.signature(method).return_annotation
                == inspect.signature(asynchronous).return_annotation
            ), name

    composition_fields = fields(MemoryPlugins)
    assert {field.name for field in composition_fields} == set(parameters) - {
        "data_dir",
        "tracer",
        "settings",
    }
    for field in composition_fields:
        default = inspect.Parameter.empty if field.default is MISSING else field.default
        assert parameters[field.name].default == default


def test_search_does_not_serialize_callers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original = _FakeIndex.search
    barrier = Barrier(2)

    def synchronized_search(
        index: _FakeIndex,
        values: Sequence[float],
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        ef: int | None = None,
        exact: bool = False,
    ) -> tuple[IndexHit, ...]:
        barrier.wait(timeout=3)
        return original(
            index,
            values,
            limit=limit,
            space_id=space_id,
            task=task,
            memory_type=memory_type,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            place_id=place_id,
            identity_id=identity_id,
            ef=ef,
            exact=exact,
        )

    with _memory(tmp_path, _FakeModels()) as memory:
        memory.add("red reference")
        monkeypatch.setattr(_FakeIndex, "search", synchronized_search)
        index = _FakeIndex.instances[-1]

        with ThreadPoolExecutor(max_workers=2) as executor:
            concurrent = tuple(executor.map(memory.search, ("what", "where")))

        assert all(concurrent)
        assert index.dense_search_calls == 2


def test_default_search_batches_summaries_without_hydrating_every_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        memory.add_many(tuple(f"shared memory {index}" for index in range(120)))
        bridge = memory._bridge
        original = bridge._get_optional
        calls = 0

        def counted_get(memory_id: str) -> MemoryRecord | None:
            nonlocal calls
            calls += 1
            return original(memory_id)

        monkeypatch.setattr(bridge, "_get_optional", counted_get)
        result = memory.search("shared memory", limit=10)

        assert result.hits
        assert calls <= 40


def test_equal_scores_use_memory_id_as_a_stable_tiebreaker(tmp_path: Path) -> None:
    models = _FakeModels()
    with Memory(
        tmp_path, embedder=models, answerer=models, settings=MemorySettings(ambiguity_margin=0)
    ) as memory:
        records = memory.add_many(("first evidence", "second evidence"))
        _FakeIndex.instances[-1].hits_override = tuple(
            IndexHit(id=record.id, relevance=0.9, confidence=0.9) for record in reversed(records)
        )

        hits = memory.search("unrelated", limit=2).hits

    assert [hit.id for hit in hits] == sorted(record.id for record in records)


def test_add_many_deduplicates_one_model_and_store_batch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models = _FakeModels()
    original = EmbeddingProjectionStore.upsert
    store_batches: list[tuple[str, ...]] = []

    def counted_upsert(
        store: EmbeddingProjectionStore,
        documents: Sequence[IndexDocument],
    ) -> None:
        batch = tuple(documents)
        store_batches.append(tuple(doc.embedding.memory_id for doc in batch))
        original(store, batch)

    monkeypatch.setattr(EmbeddingProjectionStore, "upsert", counted_upsert)
    with _memory(tmp_path, models) as memory:
        records = memory.add_many(("alpha", "alpha", "red beta"))
        assert [record.id for record in records] == [records[0].id, records[0].id, records[2].id]
        assert models.embed_batches == [("alpha", "red beta")]
        assert len(store_batches) == 1
        assert len(store_batches[0]) == 2

        repeated = memory.add_many(("alpha", "red beta"))
        assert [record.id for record in repeated] == [records[0].id, records[2].id]
        assert models.embed_batches == [("alpha", "red beta")]
        assert len(store_batches) == 1


def test_add_many_preserves_per_record_event_time_and_metadata(tmp_path: Path) -> None:
    occurred = datetime(2026, 8, 20, 9, tzinfo=timezone.utc)
    occurred_end = occurred + timedelta(minutes=5)
    with _memory(tmp_path, _FakeModels()) as memory:
        records = memory.add_many(
            ("first", "second"),
            occurred_at=(occurred, None),
            occurred_end=(occurred_end, None),
            metadata=({"source_id": "one"}, {"source_id": "two"}),
        )

        assert records[0].occurred_at == occurred
        assert records[0].occurred_end == occurred_end
        assert records[0].metadata == {"source_id": "one"}
        assert records[1].occurred_at is None
        assert records[1].metadata == {"source_id": "two"}
        with pytest.raises(ValidationError, match="one value per content"):
            memory.add_many(("third",), occurred_at=(occurred, None))


def test_existing_memory_types_form_evidence_separated_interaction_memory(tmp_path: Path) -> None:
    occurred = datetime(2026, 8, 20, 9, tzinfo=timezone.utc)

    with _memory(tmp_path, _FakeModels()) as memory:
        records = (
            memory.add(
                "The user explicitly says they prefer calm red explanations.",
                metadata={"basis": "user_statement", "evidence_ids": ["turn-1"]},
                memory_type=MemoryCategory.SEMANTIC,
            ),
            memory.add(
                "The user became tense while discussing the red deadline.",
                occurred_at=occurred,
                metadata={"basis": "observed_episode", "evidence_ids": ["turn-2"]},
                memory_type=MemoryCategory.EPISODIC,
            ),
            memory.add(
                "When a red deadline is discussed, acknowledge pressure before proposing steps.",
                metadata={"basis": "response_feedback", "evidence_ids": ["turn-2"]},
                memory_type=MemoryCategory.PROCEDURAL,
            ),
        )
        recalled = {
            memory_type: memory.search("red deadline", memory_type=memory_type, limit=1).hits[0]
            for memory_type in MemoryCategory
        }

    assert {record.memory_type for record in records} == set(MemoryCategory)
    assert {memory_type: hit.memory_type for memory_type, hit in recalled.items()} == {
        memory_type: memory_type for memory_type in MemoryCategory
    }
    assert all(hit.metadata["evidence_ids"] for hit in recalled.values())


def test_keyset_pages_reindex_optimize_and_missing_index_recovery(tmp_path: Path) -> None:
    models = _FakeModels()
    memory = _memory(tmp_path, models)
    records = memory.add_many(("one", "two", "three", "four", "five"))

    seen: list[str] = []
    cursor = None
    while True:
        page = memory.list(limit=2, cursor=cursor)
        seen.extend(record.id for record in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == len(records)
    assert memory.reindex() == len(records)
    memory.optimize()
    assert _FakeIndex.instances[-1].rebuild_calls == 1
    assert _FakeIndex.instances[-1].rebuild_batch_sizes == [1024]
    assert _FakeIndex.instances[-1].optimize_calls >= 1
    memory.close()

    embed_calls = len(models.embed_batches)
    shutil.rmtree(tmp_path / "zvec")
    reopened_models = _FakeModels()
    with _memory(tmp_path, reopened_models) as reopened:
        assert reopened.reindex() == len(records)
        assert reopened.search("one").hits
        assert reopened_models.embed_batches == [("one",)]
        assert len(models.embed_batches) == embed_calls


def test_data_directories_are_isolated_and_busy_dirs_fail_fast(tmp_path: Path) -> None:
    first_models = _FakeModels()
    second_models = _FakeModels()
    with (
        _memory(tmp_path / "first", first_models) as first,
        _memory(tmp_path / "second", second_models) as second,
    ):
        with pytest.raises(StorageError, match="already in use") as busy:
            _memory(tmp_path / "first", _FakeModels())
        # Transient and permanent open failures no longer collapse into one message, and the
        # directory travels in subject rather than in the message every transport forwards.
        assert busy.value.reason == "data_dir_in_use"
        assert busy.value.retryable is True
        assert busy.value.stage == "open"
        assert busy.value.subject == str(tmp_path / "first")
        assert str(tmp_path / "first") not in str(busy.value)
        record = first.add("red item only in first")
        assert second.search("red item").hits == ()
        assert second.list().items == ()
        assert first.get(record.id).id == record.id


def test_invalid_zvec_embedding_space_cannot_poison_store_metadata(tmp_path: Path) -> None:
    invalid = _FakeModels()
    invalid.embedding_space = "invalid'space"

    with pytest.raises(ValidationError, match="unsupported by Zvec"):
        _memory(tmp_path, invalid)

    with _memory(tmp_path, _FakeModels()) as memory:
        assert memory.add("valid after rejected contract").content


def test_path_media_uses_native_dense_search_and_cas_lifecycle(tmp_path: Path) -> None:
    source = tmp_path / "frame.png"
    source.write_bytes(b"stored image")
    models = _FakeModels()

    with _memory(tmp_path / "memory", models) as memory:
        record = memory.add(source)
        assert record.content == ""
        assert record.modality is Modality.IMAGE
        assert record.assets[0].media_type == "image/png"
        assert record.assets[0].path is not None
        assert record.assets[0].path.read_bytes() == b"stored image"
        assert models.embed_inputs[0][0].modalities == {Modality.IMAGE}

        hits = memory.search(Blob(b"query image", "image/png", "query.png")).hits
        assert hits[0].id == record.id
        assert _FakeIndex.instances[-1].dense_search_calls == 1
        asset_files = tuple(
            path for path in (tmp_path / "memory" / "evidence_blobs").rglob("*") if path.is_file()
        )
        assert record.assets[0].path in asset_files

        assert memory.delete(record.id) is True
        assert memory.list().items == ()
        assert record.assets[0].path.exists()


def _table_counts(data_dir: Path) -> dict[str, int]:
    with closing(sqlite3.connect(data_dir / "state.sqlite3")) as connection:
        names = tuple(
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        )
        return {
            name: int(connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
            for name in names
        }


def test_delete_retires_claims_and_removes_embeddings_while_keeping_immutable_evidence(
    tmp_path: Path,
) -> None:
    """Deletion removes active memory claims, event spans, and index embeddings while keeping CAS."""
    audio = Blob(b"spoken audio bytes", "audio/wav", "voice.wav")
    image = Blob(b"portrait bytes", "image/png", "portrait.png")
    models = _FakeModels()

    with Memory(
        tmp_path,
        embedder=models,
        answerer=models,
        settings=MemorySettings(minimum_relevance=0),
    ) as memory:
        heard = memory.add(("red note one", audio))
        echoed = memory.add(("red note two", audio))
        seen = memory.add(("red portrait", image))
        memory.ask("red portrait")
        blobs = {path.name for path in (tmp_path / "evidence_blobs").rglob("*") if path.is_file()}
        assert {
            asset.path.name
            for rec in (heard, echoed, seen)
            for asset in rec.assets
            if asset.path is not None
        } <= blobs
        populated = _table_counts(tmp_path)
        assert populated["event_spans"] > 0
        assert populated["claims"] > 0
        assert populated["embeddings"] > 0

        assert memory.delete(heard.id) is True
        assert memory.delete(echoed.id) is True
        assert memory.delete(seen.id) is True
        assert memory.delete(heard.id) is False

        assert {
            path.name for path in (tmp_path / "evidence_blobs").rglob("*") if path.is_file()
        } == blobs
        remaining = _table_counts(tmp_path)
        assert remaining["event_spans"] == populated["event_spans"]
        assert remaining["embeddings"] == 0
        assert memory.list().items == ()
        with pytest.raises(MemoryNotFoundError):
            memory.get(heard.id)


def test_duplicate_asset_names_return_authoritative_cas_metadata(tmp_path: Path) -> None:
    with _memory(tmp_path, _FakeModels()) as memory:
        record = memory.add(
            (
                Blob(b"same image", "image/png", "first.png"),
                Blob(b"same image", "image/png", "second.png"),
            )
        )

        assert [asset.name for asset in record.assets] == ["first.png", "second.png"]
        assert memory.get(record.id) == record


def test_no_hit_strict_ask_abstains_without_calling_answerer(tmp_path: Path) -> None:
    models = _FakeModels(
        capabilities=_Capabilities(
            embedding=ALL_INPUT_MODALITIES,
            generation=frozenset({Modality.TEXT}),
            transcription=frozenset({Modality.AUDIO}),
        )
    )
    with _memory(tmp_path, models) as memory:
        result = memory.ask(Blob(b"question audio", "audio/wav", "question.wav"))

    assert result.abstained is True
    assert result.abstention_reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    assert result.hits == ()
    assert models.answer_calls == []


class _CountingStreamer(_FakeModels):
    """A streaming answerer that reports how far the caller has pulled."""

    generation_model = "fake-streaming-generation"

    def __init__(self) -> None:
        super().__init__()
        self.emitted: list[str] = []

    def stream_answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> Generator[str, None, AnswerResult]:
        for part in ("the red ", "toolbox is ", "on the bench"):
            self.emitted.append(part)
            yield part
        return AnswerResult(answer="the red toolbox is on the bench", hits=tuple(hits[:1]))


def test_ask_stream_yields_deltas_then_the_result_ask_would_have_returned(
    tmp_path: Path,
) -> None:
    models = _CountingStreamer()
    with _memory(tmp_path, models) as memory:
        memory.add("the red toolbox is on the bench")
        memory.add("the blue crate is in bay three")

        chunks = list(memory.ask_stream("where is the red toolbox?"))
        buffered = memory.ask("where is the red toolbox?")

    deltas = [chunk.text for chunk in chunks if chunk.result is None]
    finals = [chunk.result for chunk in chunks if chunk.result is not None]
    assert deltas == ["the red ", "toolbox is ", "on the bench"]
    # Exactly one terminal chunk, and it is the whole ask() contract: answer, grounding,
    # and abstention, not just the joined text.
    assert len(finals) == 1
    assert "".join(deltas) == finals[0].answer == buffered.answer
    assert [hit.id for hit in finals[0].hits] == [hit.id for hit in buffered.hits]
    assert finals[0].abstained is buffered.abstained is False


def test_ask_stream_delivers_each_delta_before_the_next_is_produced(tmp_path: Path) -> None:
    models = _CountingStreamer()
    with _memory(tmp_path, models) as memory:
        memory.add("the red toolbox is on the bench")

        stream = memory.ask_stream("where is the red toolbox?")
        first = next(stream)

        # The point of the operation: the caller holds text while the model is still producing.
        assert first.text == "the red "
        assert models.emitted == ["the red "]
        stream.close()


def test_ask_stream_yields_one_delta_when_the_backend_does_not_stream(tmp_path: Path) -> None:
    models = _FakeModels()
    assert not isinstance(models, StreamingGenerationBackend)
    with _memory(tmp_path, models) as memory:
        memory.add("the red toolbox is on the bench")

        chunks = list(memory.ask_stream("where is the red toolbox?"))

    deltas = [chunk.text for chunk in chunks if chunk.result is None]
    finals = [chunk.result for chunk in chunks if chunk.result is not None]
    assert len(deltas) == 1
    assert deltas[0] == finals[0].answer


def test_ask_stream_validates_before_yielding(tmp_path: Path) -> None:
    with _memory(tmp_path) as memory:
        memory.add("the red toolbox is on the bench")

        with pytest.raises(ValidationError, match="limit must be between 1 and 100"):
            next(memory.ask_stream("where is it?", limit=0))


def test_ask_stream_without_answerer_fails_at_start(tmp_path: Path) -> None:
    models = _FakeModels()
    with Memory(tmp_path, embedder=models) as memory:
        memory.add("the red toolbox is on the bench")

        with pytest.raises(ModelError, match="answer backend is not configured") as unconfigured:
            next(memory.ask_stream("where is it?"))
        assert unconfigured.value.reason == "backend_not_configured"


def test_abandoning_ask_stream_releases_the_operation_it_holds(tmp_path: Path) -> None:
    models = _CountingStreamer()
    memory = _memory(tmp_path, models)
    try:
        memory.add("the red toolbox is on the bench")

        stream = memory.ask_stream("where is the red toolbox?")
        next(stream)
        assert memory._lifecycle._active_operations == 1

        # close() waits on open operations, so a stream that pinned one would hang shutdown
        # rather than fail a test.
        stream.close()
        assert memory._lifecycle._active_operations == 0
    finally:
        memory.close()


def test_abandoning_ask_stream_closes_the_generation_stream_inside_the_operation(
    tmp_path: Path,
) -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    closed: list[bool] = []

    class ClosingStreamer(_CountingStreamer):
        def stream_answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> Generator[str, None, AnswerResult]:
            try:
                return (
                    yield from super().stream_answer(
                        question, hits, answer_policy=answer_policy, exhaustive=exhaustive
                    )
                )
            finally:
                # Where a real adapter releases the provider's streaming response.
                closed.append(True)

    models = ClosingStreamer()
    memory = Memory(
        tmp_path,
        embedder=models,
        answerer=models,
        tracer=provider.get_tracer("test"),
    )
    try:
        memory.add("the red toolbox is on the bench")
        stream = memory.ask_stream("where is the red toolbox?")
        next(stream)
        assert closed == []
        stream.close()
    finally:
        memory.close()
    provider.shutdown()

    assert closed == [True]
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert "sensemem.ask" in spans


def test_ask_returns_hits_selected_by_answerer(tmp_path: Path) -> None:
    class SelectingModels(_FakeModels):
        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            super().answer(question, hits)
            return AnswerResult(answer="grounded", hits=(hits[0],))

    models = SelectingModels()
    with _memory(tmp_path, models) as memory:
        memory.add_many(("red first", "red second"))
        result = memory.ask("red", limit=2)

    assert result.answer == "grounded"
    assert result.hits == (models.answer_calls[-1][1][0],)


def test_text_only_add_never_reaches_the_transcriber(tmp_path: Path) -> None:
    models = _FakeModels()

    with _memory(tmp_path, models) as memory:
        record = memory.add("red wrench on the bench")

    assert record.content == "red wrench on the bench"
    assert models.transcribe_calls == []
    assert models.embed_batches == [("red wrench on the bench",)]


def test_memory_rejects_oversized_and_recursive_input_before_model_work(tmp_path: Path) -> None:
    models = _FakeModels()
    recursive: dict[str, object] = {}
    recursive["recursive"] = recursive

    with _memory(tmp_path, models) as memory:
        with pytest.raises(ValidationError, match="65536"):
            memory.add("x" * 65_537)
        with pytest.raises(ValidationError, match="262144"):
            memory.add("valid", metadata={"blob": "x" * 262_144})
        with pytest.raises(ValidationError, match="JSON-compatible"):
            memory.add("valid", metadata=recursive)

    assert models.embed_batches == []


def test_cas_write_failure_maps_to_storage_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_replace(_source: Path, _destination: Path) -> None:
        raise OSError("simulated full disk")

    monkeypatch.setattr(
        "sensemem.infrastructure.local.store.evidence_axis.os.replace", fail_replace
    )
    with (
        _memory(tmp_path, _FakeModels()) as memory,
        pytest.raises(StorageError),
    ):
        memory.add(Blob(b"image", "image/png", "image.png"))

    assert not any(path.is_file() for path in (tmp_path / ".evidence-staging").iterdir())


def test_memory_instances_cannot_be_reused_after_fork(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path, _FakeModels())
    owner_pid = os.getpid()
    with monkeypatch.context() as changed:
        changed.setattr(os, "getpid", lambda: owner_pid + 1)
        with pytest.raises(StorageError, match="after fork"):
            memory.list()
        with pytest.raises(StorageError, match="after fork"):
            memory.close()
    memory.close()


def test_close_waits_for_an_active_search(tmp_path: Path) -> None:
    class BlockingEmbedder(_FakeEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.started = Event()
            self.release = Event()
            self.closed_during_embed = False

        def embed(
            self,
            inputs: Sequence[ModelInput],
            task: EmbedTask = EmbedTask.DOCUMENT,
        ) -> tuple[tuple[float, ...], ...]:
            self.started.set()
            assert self.release.wait(5)
            self.closed_during_embed = self.closed
            return super().embed(inputs, task)

    models = _FakeModels()
    embedder = BlockingEmbedder()
    memory = _memory(tmp_path, models, embedder=embedder)
    errors: list[BaseException] = []
    close_done = Event()

    def search() -> None:
        try:
            memory.search("active query")
        except BaseException as error:
            errors.append(error)

    def close() -> None:
        try:
            memory.close()
        except BaseException as error:
            errors.append(error)
        finally:
            close_done.set()

    search_thread = Thread(target=search)
    close_thread = Thread(target=close)
    search_thread.start()
    assert embedder.started.wait(2)
    close_thread.start()
    assert not close_done.wait(0.05)
    embedder.release.set()
    search_thread.join(5)
    close_thread.join(5)

    assert not search_thread.is_alive()
    assert not close_thread.is_alive()
    assert errors == []
    assert embedder.closed_during_embed is False
    assert embedder.close_calls == 1
    assert models.closed is True
    assert models.close_calls == 1


def test_model_work_runs_concurrently_while_index_access_stays_serialized(tmp_path: Path) -> None:
    class ConcurrentModels(_FakeModels):
        def __init__(self) -> None:
            super().__init__()
            self.query_barrier = Barrier(2)
            self.block_queries = False

        def embed(
            self,
            inputs: Sequence[ModelInput],
            task: EmbedTask = EmbedTask.DOCUMENT,
        ) -> tuple[tuple[float, ...], ...]:
            if self.block_queries and task is EmbedTask.QUERY:
                self.query_barrier.wait(timeout=3)
            return super().embed(inputs, task)

    models = ConcurrentModels()
    memory = _memory(tmp_path, models)
    memory.add("red concurrent memory")
    models.block_queries = True
    errors: list[BaseException] = []

    def search() -> None:
        try:
            memory.search("red concurrent")
        except BaseException as error:
            errors.append(error)

    threads = [Thread(target=search) for _index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    memory.close()

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []


def test_temporary_media_gc_is_not_starved_by_an_unrelated_long_request(tmp_path: Path) -> None:
    class LongQueryModels(_FakeModels):
        def __init__(self) -> None:
            super().__init__()
            self.started = Event()
            self.release = Event()

        def embed(
            self,
            inputs: Sequence[ModelInput],
            task: EmbedTask = EmbedTask.DOCUMENT,
        ) -> tuple[tuple[float, ...], ...]:
            if task is EmbedTask.QUERY and inputs[0].text == "long query":
                self.started.set()
                assert self.release.wait(5)
            return super().embed(inputs, task)

    models = LongQueryModels()
    memory = _memory(tmp_path, models)
    memory.add("red target")
    errors: list[BaseException] = []

    def long_search() -> None:
        try:
            memory.search("long query")
        except BaseException as error:
            errors.append(error)

    thread = Thread(target=long_search)
    thread.start()
    assert models.started.wait(2)
    for index in range(8):
        memory.search(Blob(f"query-{index}".encode(), "image/png", f"query-{index}.png"))

    assert not any(path.is_file() for path in (tmp_path / "assets").rglob("*"))
    models.release.set()
    thread.join(5)
    memory.close()

    assert not thread.is_alive()
    assert errors == []


@pytest.mark.asyncio
async def test_async_memory_matches_sync_surface(tmp_path: Path) -> None:
    models = _FakeModels()
    embedder = _FakeEmbedder()
    async with AsyncMemory(
        Memory(
            tmp_path,
            embedder=embedder,
            answerer=models,
            transcriber=models,
        )
    ) as memory:
        records = await memory.add_many(("red async memory", "another memory"))
        assert await memory.get(records[0].id) == records[0]
        assert ((await memory.search("red async")).hits)[0].id == records[0].id
        assert (await memory.ask("what is red?")).hits
        assert (await memory.list(limit=1)).items
        assert await memory.reindex() == 2
        await memory.optimize()
        assert await memory.delete(records[0].id) is True

    assert models.embed_batches == []
    assert embedder.close_calls == 1
    assert models.close_calls == 1


@pytest.mark.asyncio
async def test_async_ask_stream_yields_the_same_chunks_as_the_sync_stream(tmp_path: Path) -> None:
    models = _CountingStreamer()
    async with AsyncMemory(Memory(tmp_path, embedder=models, answerer=models)) as memory:
        await memory.add("the red toolbox is on the bench")

        deltas: list[str] = []
        final: AnswerResult | None = None
        async for chunk in memory.ask_stream("where is the red toolbox?"):
            if chunk.result is None:
                deltas.append(chunk.text)
            else:
                final = chunk.result

        assert deltas == ["the red ", "toolbox is ", "on the bench"]
        assert final is not None
        assert "".join(deltas) == final.answer
        assert (await memory.ask("where is the red toolbox?")).answer == final.answer


@pytest.mark.asyncio
async def test_async_ask_stream_propagates_trace_context_and_reports_queue_time(
    tmp_path: Path,
) -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    models = _CountingStreamer()
    async with AsyncMemory(
        Memory(
            tmp_path,
            embedder=models,
            answerer=models,
            tracer=tracer,
        )
    ) as memory:
        await memory.add("the red toolbox is on the bench")
        with tracer.start_as_current_span("caller") as caller:
            chunks = [chunk async for chunk in memory.ask_stream("where is the red toolbox?")]
    provider.shutdown()

    assert "".join(chunk.text for chunk in chunks) == "the red toolbox is on the bench"
    ask = next(span for span in exporter.get_finished_spans() if span.name == "sensemem.ask")
    assert ask.parent is not None
    assert ask.parent.span_id == caller.get_span_context().span_id


@pytest.mark.asyncio
async def test_async_buffered_ask_traces_end_to_end(
    tmp_path: Path,
) -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    models = _CountingStreamer()
    async with AsyncMemory(
        Memory(
            tmp_path,
            embedder=models,
            answerer=models,
            tracer=provider.get_tracer("test"),
        )
    ) as memory:
        await memory.add("the red toolbox is on the bench")
        answer = await memory.ask("where is the red toolbox?")
    provider.shutdown()

    assert answer.answer == "the red toolbox is on the bench"
    span = next(item for item in exporter.get_finished_spans() if item.name == "sensemem.ask")
    assert span.name == "sensemem.ask"


@pytest.mark.asyncio
async def test_async_ask_stream_rejects_arguments_at_the_call_like_the_sync_stream(
    tmp_path: Path,
) -> None:
    models = _CountingStreamer()
    async with AsyncMemory(Memory(tmp_path, embedder=models, answerer=models)) as memory:
        with pytest.raises(ValidationError, match="limit must be between 1 and 100"):
            await anext(memory.ask_stream("where is it?", limit=0))


@pytest.mark.asyncio
async def test_async_ask_stream_releases_the_operation_when_the_caller_stops_early(
    tmp_path: Path,
) -> None:
    models = _CountingStreamer()
    memory = AsyncMemory(Memory(tmp_path, embedder=models, answerer=models))
    try:
        await memory.add("the red toolbox is on the bench")

        stream = memory.ask_stream("where is the red toolbox?")
        assert (await anext(stream)).text == "the red "
        # Closing the async generator has to close the synchronous one behind it, off the
        # event loop; otherwise close() waits on an operation nobody will finish.
        await stream.aclose()

        # aclose() awaits the synchronous close through the worker, so the operation is
        # already released when it returns; a poll here would hide a leak behind a timeout.
        assert memory._memory._lifecycle._active_operations == 0
    finally:
        await memory.close()


@pytest.mark.asyncio
async def test_async_memory_composes_explicit_plugins(tmp_path: Path) -> None:
    models = _FakeModels()
    plugins = MemoryPlugins(embedder=models, answerer=models, transcriber=models)

    async with AsyncMemory.from_plugins(tmp_path, plugins=plugins) as memory:
        record = await memory.add("red async plugin-composed memory")
        assert ((await memory.search("red async plugin")).hits)[0].id == record.id
        traced = await memory.search("red async plugin", explain=True)
        assert traced.trace is not None
        assert traced.hits[0].id == record.id
        assert traced.trace.candidates[0].memory_id == record.id

    assert models.close_calls == 1


@pytest.mark.asyncio
async def test_async_memory_from_config_uses_the_same_composition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = _FakeEmbedder()
    monkeypatch.setattr(configuration_module, "_build_embedding", lambda _spec: embedder)

    async with AsyncMemory.from_config(
        {
            "data_dir": tmp_path,
            "embedding": {
                "provider": "sentence-transformers",
                "model": "google/embeddinggemma-2",
                "revision": "a" * 40,
            },
            "settings": {"minimum_relevance": 0},
        }
    ) as memory:
        record = await memory.add("red async configured memory")
        assert ((await memory.search("red configured")).hits)[0].id == record.id

    assert embedder.close_calls == 1


def test_capabilities_declares_what_a_composition_can_do(tmp_path: Path) -> None:
    """A caller and an agent must be able to ask, not infer, what this composition supports.

    Nothing published this before, so the library itself reached
    self._memory._memory._backends.embedding_capabilities to learn it. When internal code needs two
    underscores to find a fact, an external caller has no route at all: /healthz returned
    {"status": "ok"} and no transport could report which modalities would actually work.
    """
    models = _FakeModels()
    with Memory(tmp_path, embedder=models, answerer=models) as memory:
        declared = memory.capabilities

        assert declared.embedding == models.embedding_capabilities
        assert declared.generation == models.generation_capabilities
        assert declared.embedding_model == models.embedding_model
        assert declared.embedding_space == models.embedding_space
        assert declared.embedding_dimension == models.embedding_dimension
        # Optional backends this composition did not supply read as absent rather than raising.
        assert declared.vision == frozenset()
        assert declared.vision_model is None
        assert "identity.voiceprint" not in declared.dynamic_capabilities

    speech = _FakeSpeech()
    with _memory(tmp_path / "speech", transcriber=speech) as memory:
        assert "identity.voiceprint" not in memory.capabilities.dynamic_capabilities
        assert memory.capabilities.transcription == speech.transcription_capabilities

    with Memory(
        tmp_path / "speech_vp",
        embedder=models,
        answerer=models,
        transcriber=speech,
        plugins=(VoiceprintPlugin(backend=speech),),
    ) as memory:
        assert "identity.voiceprint" in memory.capabilities.dynamic_capabilities


def test_ranking_does_not_hydrate_stored_embedding_vectors(tmp_path: Path) -> None:
    # Ranking reads index scores and event times; the stored FP32 vector and the memory content
    # are never consulted. Hydrating them anyway unpacked and revalidated one vector per
    # candidate, which measured at twenty-one times the cost of the query that produced the row.
    # Failing the full-document read proves ranking reaches the projection instead: reverting the
    # search path to read_index_documents turns this red.
    with Memory(tmp_path, embedder=_FakeEmbedder()) as memory:
        memory.add("a stored fact about winter")
        memory.add("an unrelated fact about summer")
        # add drains the search-index outbox, which legitimately needs whole documents. Only
        # the ranking path that follows is under test.
        store = memory._store
        calls: list[int] = []
        original = store.embeddings.list_documents

        def _refuse(*, limit: int | None = None, offset: int = 0) -> tuple[IndexDocument, ...]:
            calls.append(offset)
            raise AssertionError("ranking hydrated whole index documents")

        store.embeddings.list_documents = _refuse  # type: ignore[method-assign]
        try:
            hits = memory.search("winter", limit=5).hits
        finally:
            store.embeddings.list_documents = original  # type: ignore[method-assign]

    assert calls == []
    assert [hit.content for hit in hits][:1] == ["a stored fact about winter"]


def _scripted(script: dict[str, tuple[str, str]], ref: AssetRef) -> tuple[str, str]:
    """Look up a clip's (speaker, visible face) by the blob name the test gave it."""
    assert ref.name is not None
    return script[ref.name]


class _ScriptedSpeech:
    """A speech backend whose speaker vector is chosen per asset by a clip script."""

    transcription_capabilities = frozenset({Modality.AUDIO, Modality.VIDEO})
    transcription_model = "scripted-cam"
    transcription_space = "scripted-cam:speech:test"

    def __init__(self, script: dict[str, tuple[str, str]], voices: Sequence[str]) -> None:
        self.script = script
        self.voices = tuple(voices)

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[SpeechAnalysis, ...]:
        return tuple(
            SpeechAnalysis(
                turns=(SpeechTurn(0, 900, "talking", "0"),),
                speakers=(
                    SpeakerEmbedding("0", _one_hot(self.voices, _scripted(self.script, ref)[0])),
                ),
            )
            for ref in assets
        )

    def close(self) -> None:
        return None


class _ScriptedFace:
    """A face backend whose face vector is chosen per asset by the same clip script."""

    face_capabilities = frozenset({Modality.IMAGE, Modality.VIDEO})
    face_model = "scripted-sface"
    face_space = "scripted-sface:test"
    face_analysis_space = "scripted-yunet:test"

    def __init__(self, script: dict[str, tuple[str, str]], faces: Sequence[str]) -> None:
        self.script = script
        self.faces = tuple(faces)

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[FaceAnalysis, ...]:
        return tuple(
            FaceAnalysis(
                (
                    FaceEmbedding(
                        "face-0",
                        _one_hot(self.faces, _scripted(self.script, ref)[1]),
                        (0.1, 0.1, 0.4, 0.5),
                        100,
                    ),
                )
            )
            for ref in assets
        )

    def close(self) -> None:
        return None


def _one_hot(members: Sequence[str], member: str) -> tuple[float, ...]:
    return tuple(1.0 if other == member else 0.0 for other in members)


def test_ask_hands_the_caller_chosen_answer_policy_to_the_answerer(tmp_path: Path) -> None:
    policies: list[str] = []

    class _PolicyAnswerer(_FakeModels):
        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            policies.append(answer_policy)
            return super().answer(question, hits, answer_policy=answer_policy)

    with _memory(tmp_path, _PolicyAnswerer()) as memory:
        memory.add("the toolbox is red")
        memory.ask("what colour is the toolbox?")
        memory.ask("what colour is the toolbox?", answer_policy="best_effort")
        with pytest.raises(ValidationError, match="answer_policy"):
            memory.ask("what colour is the toolbox?", answer_policy="guess")  # type: ignore[arg-type]

    assert policies == ["strict", "best_effort"]


def test_answer_backends_receive_the_full_current_keyword_contract(
    tmp_path: Path,
) -> None:
    calls: list[AnswerPolicy] = []

    class _CurrentAnswerer(_FakeModels):
        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            **options: object,
        ) -> AnswerResult:
            calls.append(cast(AnswerPolicy, options["answer_policy"]))
            return AnswerResult(answer="Current.", hits=tuple(hits))

    class _CurrentStreamingAnswerer(_CurrentAnswerer):
        def stream_answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            **options: object,
        ) -> Generator[str, None, AnswerResult]:
            calls.append(cast(AnswerPolicy, options["answer_policy"]))
            yield "Current."
            return AnswerResult(answer="Current.", hits=tuple(hits))

    for models in (_CurrentAnswerer(), _CurrentStreamingAnswerer()):
        with _memory(tmp_path / type(models).__name__, models) as memory:
            memory.add("the toolbox is red")
            assert memory.ask("what colour is the toolbox?").answer == "Current."
            assert (
                memory.ask("what colour is the toolbox?", answer_policy="best_effort").answer
                == "Current."
            )

    assert calls == ["strict", "best_effort"] * 2


def test_ask_reports_hits_from_answerer(tmp_path: Path) -> None:
    class _ReorderingModels(_FakeModels):
        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            result = super().answer(question, hits[::-1], answer_policy=answer_policy)
            return replace(result, hits=tuple(hits[::-1]))

    with _memory(tmp_path, _ReorderingModels()) as memory:
        records = memory.add_many(("evidence one", "evidence two"))
        _FakeIndex.instances[-1].dense_hits_override = (
            IndexHit(id=records[0].id, relevance=0.9, confidence=0.9),
            IndexHit(id=records[1].id, relevance=0.8, confidence=0.9),
        )

        result = memory.ask("find evidence", limit=2)

    assert [hit.id for hit in result.hits] == [records[1].id, records[0].id]


def test_converged_write_surface_validation_and_close_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert memory_module.__dict__["AsyncMemory"] is AsyncMemory

    with _memory(tmp_path, _FakeModels()) as memory:
        with pytest.raises(ValidationError, match="defer"):
            memory.add("bad defer", defer="yes")  # type: ignore[arg-type]

        memory.ingest_frame(
            StreamFrame(
                stream_id="cam-1",
                channel_id="src-1",
                mono_ns=1,
                wall_utc_ns=1,
                media_type="text/plain",
                payload=b"desk lamp turned on",
            )
        )
        memory.seal_evidence_span("cam-1", 0, 10)
        window = memory.load_evidence_window("cam-1", 0, 10)
        assert "src-1" in window
        assert len(window["src-1"].blob_ids) == 1

        # close() delegates to lifecycle close cleanly, and skips work once closed.
        order: list[str] = []
        real_lifecycle_close = memory._lifecycle.close

        def spy_close(finish: object, *, timeout_seconds: float) -> None:
            order.append(f"close:{timeout_seconds}")
            real_lifecycle_close(finish, timeout_seconds=timeout_seconds)  # type: ignore[arg-type]

        monkeypatch.setattr(memory._lifecycle, "close", spy_close)
        memory.close(timeout_seconds=7.0)
        memory.close(timeout_seconds=7.0)
        assert order == ["close:7.0", "close:7.0"]
