"""Developer-facing local memory API.

Memory is the facade over the kernel in sensemem.kernel. It validates local policy and
backend contracts once, opens the store and the index in the documented order, wires one object
per plane -- write, retrieval, answering, recall, progressive recall, event engine, tiered
retention, records -- with the dependencies each declares, and forwards every public operation
to the plane that owns it. The planes share nothing implicitly: the store, the media store, the
locks, the backends, and the settings travel as explicit constructor arguments.
"""

from __future__ import annotations

import asyncio
import builtins
import errno
import json
import logging
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import TypeVar

from opentelemetry import trace
from opentelemetry.trace import Tracer

from sensemem._capacity import Capacity
from sensemem._resources import Resource, close_quietly, unique_resources
from sensemem._telemetry import TRACER_NAME
from sensemem._validation import strict_bool
from sensemem.candidate_sources import CandidateSource, DefaultCandidateSource
from sensemem.capabilities import MemoryCapabilities
from sensemem.configuration import (
    MemorySpec,
    PluginFactory,
    build_memory_composition,
)
from sensemem.content import Blob, ContentInput
from sensemem.events import CompactionReport
from sensemem.evidence_ops import EvidenceOperationOutcome, InvalidEvidenceOperation
from sensemem.exceptions import (
    IndexUnavailableError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.infrastructure.local.assets import AssetStore
from sensemem.infrastructure.local.store import LocalStore
from sensemem.infrastructure.local.store.rows import StoredEntity
from sensemem.infrastructure.local.zvec_index import ZvecIndex, validate_index_configuration
from sensemem.kernel.answering import Answering
from sensemem.kernel.boundary import FastBoundaryDetector
from sensemem.kernel.candidates import Candidates
from sensemem.kernel.content import decode_metadata, encode_metadata
from sensemem.kernel.contracts import resolve_backends
from sensemem.kernel.embedding import DOCUMENT_TASK, Embedding
from sensemem.kernel.events import EventEngine
from sensemem.kernel.execution import Execution, StreamWorkers
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.ingestion import Ingestion
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.live_window import LiveWindow
from sensemem.kernel.materialization import Materializer
from sensemem.kernel.processing import IngestionStages
from sensemem.kernel.projection import Projection
from sensemem.kernel.querying import Querying
from sensemem.kernel.recall import ProgressiveRecall, Recall
from sensemem.kernel.records import Records
from sensemem.kernel.recovery import Recovery
from sensemem.kernel.retention import TieredRetention
from sensemem.kernel.retrieval import Retrieval
from sensemem.kernel.runtime import (
    Index,
    Storage,
    open_store,
    translate_storage_errors,
)
from sensemem.kernel.settings import resolve_settings
from sensemem.kernel.speech import Speech
from sensemem.kernel.validation import validate_limit, validated_identifier
from sensemem.kernel.vision import Vision
from sensemem.models.base import (
    EmbeddingBackend,
    FaceBackend,
    GenerationBackend,
    ModelInput,
    RecallPlanningBackend,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
)
from sensemem.plugins import MemoryPlugins, validate_computation_plugins
from sensemem.processing import IngestionStage
from sensemem.query_policy import DefaultQueryPolicy, QueryPolicy
from sensemem.ranking_policy import DefaultRankingPolicy, RankingPolicy
from sensemem.records import (
    AnswerChunk,
    AnswerResult,
    EntityState,
    LiveWindowSnapshot,
    MemoryRecord,
    Page,
    PendingCapture,
    RetentionPolicy,
    RetentionReport,
    SearchResult,
    TimelineEntry,
    ZoomResult,
)
from sensemem.settings import MemorySettings
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.stream_values import StreamChunk, StreamInput
from sensemem.tools import ToolRegistry, ToolResult
from sensemem.types import AnswerPolicy, EventLevel, MemoryCategory, ZoomResolution

LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")


def _entity_state(entity: StoredEntity) -> EntityState:
    state: object = json.loads(entity.state_json)
    assert isinstance(state, dict)
    return EntityState(
        entity_id=entity.entity_id,
        label=entity.label,
        state=state,
        created_at=entity.created_at,
        updated_at=entity.updated_at,
    )


class Memory:
    """Persist and retrieve native text, image, video, audio, and omni memories."""

    def __init__(
        self,
        data_dir: str | Path = ".sensemem",
        *,
        embedder: EmbeddingBackend,
        answerer: GenerationBackend | None = None,
        transcriber: SpeechBackend | TranscriptionBackend | None = None,
        vision_describer: VisionDescriptionBackend | None = None,
        face_analyzer: FaceBackend | None = None,
        reranker: RerankingBackend | None = None,
        query_policy: QueryPolicy | None = None,
        candidate_source: CandidateSource | None = None,
        ranking_policy: RankingPolicy | None = None,
        ingestion_stages: tuple[IngestionStage, ...] = (),
        tools: ToolRegistry | None = None,
        settings: MemorySettings | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._open(
            data_dir,
            plugins=MemoryPlugins(
                embedder=embedder,
                answerer=answerer,
                transcriber=transcriber,
                vision_describer=vision_describer,
                face_analyzer=face_analyzer,
                reranker=reranker,
                query_policy=query_policy,
                candidate_source=candidate_source,
                ranking_policy=ranking_policy,
                ingestion_stages=ingestion_stages,
                tools=tools,
            ),
            settings=settings,
            tracer=tracer,
            close_plugins=True,
        )

    def _open(
        self,
        data_dir: str | Path,
        *,
        plugins: MemoryPlugins,
        settings: MemorySettings | None,
        tracer: Tracer | None,
        close_plugins: bool,
    ) -> None:
        self._close_plugins = strict_bool(close_plugins, "close_plugins")
        self._plugins = plugins
        self._tools = plugins.tools if plugins.tools is not None else ToolRegistry()
        self._ranking_policy = (
            DefaultRankingPolicy() if plugins.ranking_policy is None else plugins.ranking_policy
        )
        self._query_policy = (
            DefaultQueryPolicy() if plugins.query_policy is None else plugins.query_policy
        )
        self._candidate_source = (
            DefaultCandidateSource()
            if plugins.candidate_source is None
            else plugins.candidate_source
        )
        self._ingestion_stages = plugins.ingestion_stages
        owned_plugins: tuple[Resource, ...] = (
            (
                plugins,
                self._query_policy,
                self._candidate_source,
                self._ranking_policy,
                self._tools,
            )
            if self._close_plugins
            else ()
        )
        store: LocalStore | None = None
        execution: Execution | None = None
        try:
            if plugins.tools is not None and not isinstance(plugins.tools, ToolRegistry):
                raise ValidationError("tools must be a ToolRegistry")
            validate_computation_plugins(
                self._ranking_policy,
                self._ingestion_stages,
                self._query_policy,
                self._candidate_source,
            )
            self.data_dir = Path(data_dir).expanduser().resolve()
            tracer = trace.get_tracer(TRACER_NAME) if tracer is None else tracer
            self._tracer = tracer
            self._settings = resolve_settings(settings)
            if (
                self._settings.recall_planning
                and plugins.answerer is not None
                and not isinstance(plugins.answerer, RecallPlanningBackend)
            ):
                # Planning deliberately falls back on failures; flag missing wiring at assembly.
                LOGGER.warning(
                    "recall_planning is on but the answerer cannot plan; every question runs the "
                    "fallback plan"
                )
            self._backends = resolve_backends(
                embedder=plugins.embedder,
                answerer=plugins.answerer,
                transcriber=plugins.transcriber,
                vision_describer=plugins.vision_describer,
                face_analyzer=plugins.face_analyzer,
                reranker=plugins.reranker,
            )
            try:
                validate_index_configuration(
                    self._backends.embedding_dimension, self._settings.index_quantization
                )
            except ValueError as error:
                raise ValidationError(str(error)) from None
            self._store = store = open_store(self.data_dir)
            assets = AssetStore(self.data_dir)
            self._storage = Storage(
                store=self._store,
                assets=assets,
                write_lock=RLock(),
            )
            self._write_lock = self._storage.write_lock
            # Validate authoritative state and queue index recovery before opening Zvec.
            self._lifecycle = Lifecycle(
                storage=self._storage,
            )
            self._execution = execution = Execution(lifecycle=self._lifecycle)
            self._hydrator = Hydrator(
                storage=self._storage,
            )
            self._materializer = materializer = Materializer(
                storage=self._storage,
                lifecycle=self._lifecycle,
                hydrator=self._hydrator,
            )
            self._lifecycle.collect_orphan_assets(scan_physical=True)
            index_path = self.data_dir / "zvec"
            self._backends = Recovery(
                storage=self._storage,
                backends=self._backends,
                settings=self._settings,
                ingestion_stages=self._ingestion_stages,
            ).reconcile_store(index_path)
        except BaseException:
            close_quietly(*owned_plugins, execution, store)
            raise

        try:
            self._index: Index = ZvecIndex(
                index_path,
                dimension=self._backends.embedding_dimension,
                quantization=self._settings.index_quantization,
            )
        except Exception as error:
            close_quietly(*owned_plugins, self._execution, self._store)
            if isinstance(error, OSError) and error.errno in {errno.EMFILE, errno.ENFILE}:
                raise StorageError(
                    "local file descriptor capacity exceeded",
                    stage="open",
                    reason="capacity_exceeded",
                ) from error
            raise IndexUnavailableError(
                "failed to open the local search index", stage="open", reason="index_missing"
            ) from error

        speech = Speech(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            hydrator=self._hydrator,
        )
        embedding = Embedding(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            hydrator=self._hydrator,
            speech=speech,
        )
        self._projection = Projection(
            tracer=tracer,
            storage=self._storage,
            index=self._index,
            lifecycle=self._lifecycle,
        )
        self._vision = Vision(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
        )
        querying = Querying(
            tracer=tracer,
            policy=self._query_policy,
            embedding=embedding,
            capabilities=self._backends.capabilities,
        )
        self._retrieval = Retrieval(
            querying=querying,
            candidates=Candidates(
                tracer=tracer,
                source=self._candidate_source,
                store=self._store,
                index=self._index,
                execution=self._execution,
                space_id=self._backends.space_id,
                task=DOCUMENT_TASK,
                dimension=self._backends.embedding_dimension,
            ),
            ranking_policy=self._ranking_policy,
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
            speech=speech,
            embedding=embedding,
            vision=self._vision,
            projection=self._projection,
        )
        self._ingestion = Ingestion(
            processing=IngestionStages(
                tracer=tracer, stages=self._ingestion_stages, hydrator=self._hydrator
            ),
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
            speech=speech,
            embedding=embedding,
            projection=self._projection,
            vision=self._vision,
            execution=self._execution,
        )
        self._recall = Recall(
            tracer=tracer,
            store=self._store,
            settings=self._settings,
            hydrator=self._hydrator,
            retrieval=self._retrieval,
            planner=plugins.answerer
            if isinstance(plugins.answerer, RecallPlanningBackend)
            else None,
        )
        self._answering = Answering(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
            speech=speech,
            vision=self._vision,
            retrieval=self._retrieval,
            execution=self._execution,
            recall=self._recall,
        )
        self._records = Records(
            tracer=tracer,
            storage=self._storage,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            projection=self._projection,
        )
        self._live_window = LiveWindow(
            max_chunks_per_stream=self._settings.live_max_chunks_per_stream,
            max_bytes_per_stream=self._settings.live_max_bytes_per_stream,
            max_streams=self._settings.live_max_streams,
        )
        self._detector = FastBoundaryDetector(
            min_event_seconds=self._settings.boundary_min_event_seconds,
            max_event_seconds=self._settings.boundary_max_event_seconds,
            max_event_bytes=self._settings.boundary_max_event_bytes,
        )
        self._events = EventEngine(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
            live_window=self._live_window,
            detector=self._detector,
            projection=self._projection,
            index=self._index,
        )
        self._retention = TieredRetention(
            tracer=tracer,
            storage=self._storage,
            lifecycle=self._lifecycle,
            settings=self._settings,
        )
        self._progressive_recall = ProgressiveRecall(
            tracer=tracer,
            storage=self._storage,
            hydrator=self._hydrator,
            live_window=self._live_window,
            retrieval=self._retrieval,
        )
        self._lifecycle.mark_open()
        try:
            with self._write_lock:
                self._projection.drain()
        except BaseException:
            self._lifecycle.mark_closed()
            self._close_resources()
            raise

    @classmethod
    def from_plugins(
        cls,
        data_dir: str | Path = ".sensemem",
        *,
        plugins: MemoryPlugins,
        settings: MemorySettings | None = None,
        tracer: Tracer | None = None,
        close_plugins: bool = True,
    ) -> Memory:
        """Open memory from an explicit capability bundle and local policy."""
        if not isinstance(plugins, MemoryPlugins):
            raise ValidationError("plugins must be a MemoryPlugins value")
        instance = cls.__new__(cls)
        instance._open(
            data_dir,
            plugins=plugins,
            settings=settings,
            tracer=tracer,
            close_plugins=close_plugins,
        )
        return instance

    @classmethod
    def from_config(
        cls,
        config: MemorySpec | Mapping[str, object],
        *,
        factories: Mapping[str, PluginFactory] | None = None,
        tracer: Tracer | None = None,
    ) -> Memory:
        """Open memory from validated declarative configuration."""
        composition = build_memory_composition(config, factories=factories)
        return cls.from_plugins(
            composition.data_dir,
            plugins=composition.plugins,
            settings=composition.settings,
            tracer=tracer,
        )

    def __enter__(self) -> Memory:
        self._lifecycle.require_open()
        return self

    def __exit__(self, *_error: object) -> None:
        self.close()

    def add(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryRecord:
        """Add one native or mixed-modal memory and return its stable record."""
        return self._ingestion.add(
            content,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )

    def add_many(
        self,
        contents: Sequence[ContentInput],
        *,
        occurred_at: Sequence[datetime | None] | None = None,
        occurred_end: Sequence[datetime | None] | None = None,
        metadata: Sequence[Mapping[str, object] | None] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: Sequence[ObservationContext | None] | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """Add memories in one model batch and one SQLite transaction."""
        return self._ingestion.add_many(
            contents,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )

    def capture(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryRecord:
        """Commit one memory without calling any model; settle() makes it searchable."""
        return self._ingestion.capture(
            content,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )

    def settle(
        self,
        *,
        limit: int = 100,
        max_attempts: int = 3,
        memory_ids: Sequence[str] | None = None,
    ) -> int:
        """Enrich, embed, and index up to limit captured records in enqueue order."""
        return self._ingestion.settle(limit=limit, max_attempts=max_attempts, memory_ids=memory_ids)

    def pending_captures(
        self,
        *,
        limit: int = 100,
        memory_ids: Sequence[str] | None = None,
        cursor: str | None = None,
    ) -> tuple[PendingCapture, ...]:
        """Return up to limit records whose deferred work is not finished, oldest first."""
        return self._ingestion.pending_captures(limit=limit, memory_ids=memory_ids, cursor=cursor)

    def add_stream(
        self,
        contents: Iterable[ContentInput | StreamInput],
        *,
        capture: bool = False,
    ) -> Iterator[MemoryRecord]:
        """Add a lazy omni stream one durable, searchable observation at a time."""
        return self._ingestion.add_stream(contents, capture=capture)

    def add_async_stream(
        self,
        contents: AsyncIterable[ContentInput | StreamInput],
        *,
        capture: bool = False,
    ) -> AsyncIterator[MemoryRecord]:
        """Add an async omni stream one durable, searchable observation at a time."""
        return self._ingestion.add_async_stream(contents, capture=capture)

    def ingest_chunk(self, chunk: StreamChunk) -> tuple[LiveWindowSnapshot, MemoryRecord | None]:
        """Append one chunk to the live ring buffer and seal when stage-1 triggers."""
        return self._events.ingest_chunk(chunk)

    def flush_stream(self, stream_id: str) -> MemoryRecord | None:
        """Force-seal any open chunks buffered for ``stream_id``."""
        return self._events.flush_stream(stream_id)

    def compact_events(
        self,
        *,
        stream_id: str | None = None,
        episode_gap_seconds: float = 300.0,
        min_atomic_per_episode: int = 2,
    ) -> CompactionReport:
        """Idempotently compact uncompacted atomic -> episode -> day hierarchical events."""
        return self._events.compact_events(
            stream_id=stream_id,
            episode_gap_seconds=episode_gap_seconds,
            min_atomic_per_episode=min_atomic_per_episode,
        )

    def search(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        scope: RetrievalScope | None = None,
        explain: bool = False,
    ) -> SearchResult:
        """Return ranked memories for a native or mixed-modal query."""
        return self._retrieval.search(
            query,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            scope=scope,
            explain=explain,
        )

    def ask(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> AnswerResult:
        """Answer a native or mixed-modal question only from retrieved memories."""
        return self._answering.ask(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )

    def ask_stream(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        """Answer as ask() does, yielding deltas while the model generates."""
        return self._answering.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )

    def browse_timeline(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        level: EventLevel | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
        limit: int = 50,
    ) -> tuple[TimelineEntry, ...]:
        """List coarse timeline entries across persisted events and optional live snapshots."""
        self._lifecycle.require_open()
        return self._progressive_recall.browse_timeline(
            start=start,
            end=end,
            level=level,
            stream_id=stream_id,
            include_live=include_live,
            limit=limit,
        )

    def search_events(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        level: EventLevel | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
    ) -> SearchResult:
        """Search closed storage and the live ring buffer, deduplicating and ranking by score."""
        self._lifecycle.require_open()
        return self._progressive_recall.search_events(
            query,
            limit=limit,
            level=level,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            stream_id=stream_id,
            include_live=include_live,
        )

    def live_window(self, stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]:
        """Inspect active open-event snapshots in the non-blocking live ring buffer."""
        self._lifecycle.require_open()
        return self._progressive_recall.live_window(stream_id=stream_id)

    def zoom_in(
        self,
        event_id: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        resolution: ZoomResolution = ZoomResolution.CLIP,
        fps: float = 2.0,
        max_frames: int = 16,
    ) -> ZoomResult:
        """Fetch high-resolution media slices or tier-degraded fallbacks for one event."""
        self._lifecycle.require_open()
        return self._progressive_recall.zoom_in(
            event_id,
            start_ms=start_ms,
            end_ms=end_ms,
            resolution=resolution,
            fps=fps,
            max_frames=max_frames,
        )

    def operate(
        self,
        operation: str | Mapping[str, object],
        *,
        evidence_ids: Sequence[str] | None = None,
        query: str = "",
    ) -> EvidenceOperationOutcome:
        """Hydrate evidence_ids or search by query and run one deterministic evidence operation."""
        self._lifecycle.require_open()
        try:
            return self._progressive_recall.operate(
                operation,
                evidence_ids=evidence_ids,
                query=query,
            )
        except InvalidEvidenceOperation as error:
            raise ValidationError(str(error), reason="input_invalid") from None

    def apply_retention(
        self,
        policy: RetentionPolicy | None = None,
        *,
        now: datetime | None = None,
    ) -> RetentionReport:
        """Apply Hot -> Warm -> Cold tiered retention over stored media."""
        return self._retention.apply(policy, now=now)

    def upsert_entity(
        self,
        entity_id: str,
        *,
        label: str | None = None,
        state: Mapping[str, object] | None = None,
    ) -> EntityState:
        """Create or update a lightweight entity cluster label and application state."""
        normalized_id = validated_identifier(entity_id, "entity_id")
        normalized_label = None if label is None else validated_identifier(label, "label")
        validated_state = None if state is None else decode_metadata(encode_metadata(state))
        with (
            self._tracer.start_as_current_span("sensemem.upsert_entity"),
            self._lifecycle.operation(),
            self._write_lock,
            translate_storage_errors("upsert entity"),
        ):
            stored = self._store.entities.upsert_entity(
                normalized_id,
                label=normalized_label,
                state=validated_state,
            )
            return _entity_state(stored)

    def get_entity(self, entity_id: str) -> EntityState | None:
        """Read one entity cluster and its state, or None when it does not exist."""
        normalized_id = validated_identifier(entity_id, "entity_id")
        with (
            self._tracer.start_as_current_span("sensemem.get_entity"),
            self._lifecycle.operation(),
            self._write_lock,
            translate_storage_errors("read entity"),
        ):
            stored = self._store.entities.get_entity(normalized_id)
            return None if stored is None else _entity_state(stored)

    def list_entities(self, *, limit: int = 100) -> tuple[EntityState, ...]:
        """List lightweight entities ordered by most recently updated."""
        validate_limit(limit, maximum=1_000)
        with (
            self._tracer.start_as_current_span("sensemem.list_entities"),
            self._lifecycle.operation(),
            self._write_lock,
            translate_storage_errors("list entities"),
        ):
            return tuple(
                _entity_state(item) for item in self._store.entities.list_entities(limit=limit)
            )

    def delete_entity(self, entity_id: str) -> bool:
        """Delete one lightweight entity record."""
        normalized_id = validated_identifier(entity_id, "entity_id")
        with (
            self._tracer.start_as_current_span("sensemem.delete_entity"),
            self._lifecycle.operation(),
            self._write_lock,
            translate_storage_errors("delete entity"),
        ):
            return self._store.entities.delete_entity(normalized_id)

    @property
    def tools(self) -> ToolRegistry:
        """The shared capability catalog for application pipelines and borrowed agent runners."""
        self._lifecycle.require_open()
        return self._tools

    def call_tool(
        self, name: str, arguments: Mapping[str, object], *, call_id: str = ""
    ) -> ToolResult:
        """Run one registered capability under this instance's operation lifecycle."""
        with self._lifecycle.operation(model_work=True):
            return self._tools.call(name, arguments, call_id=call_id)

    def prepare_input(self, content: ContentInput) -> AbstractContextManager[ModelInput]:
        """Lease model-ready media for a custom computation without creating a memory record."""
        return self._materializer.lease_model_input(content)

    @property
    def capabilities(self) -> MemoryCapabilities:
        """What this composition supports, from the same declarations routing reads."""
        return self._backends.capabilities

    def get(self, memory_id: str) -> MemoryRecord:
        """Return one memory or raise MemoryNotFoundError."""
        return self._records.get(memory_id)

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        """Read and verify original media belonging to a retained memory."""
        return self._records.read_asset(memory_id, asset_id)

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        """List newest memories with an opaque stable keyset cursor."""
        return self._records.list(limit=limit, cursor=cursor)

    def delete(self, memory_id: str) -> bool:
        """Delete one memory and garbage-collect media no memory still references."""
        return self._records.delete(memory_id)

    def stats(self) -> dict[str, object]:
        """Return authoritative record counts, media tier byte totals, and live window state."""
        with (
            self._tracer.start_as_current_span("sensemem.stats"),
            self._lifecycle.operation(),
        ):
            with self._write_lock, translate_storage_errors("read memory stats"):
                digest = self._store.recall.recall_digest()
                tiers = self._store.media.tier_byte_totals()
                entities = len(self._store.entities.list_entities(limit=1_000))
            live = self._live_window.snapshot()
            return {
                "records": digest.records,
                "earliest": digest.earliest,
                "latest": digest.latest,
                "modalities": digest.modalities,
                "entities": entities,
                "named_entities": digest.named_entities,
                "hot_bytes": tiers.get("hot", 0),
                "warm_bytes": tiers.get("warm", 0),
                "cold_bytes": tiers.get("cold", 0),
                "live_streams": len(live),
                "live_chunks": sum(snap.chunk_count for snap in live),
            }

    def rebuild_index(self) -> int:
        """Rebuild the disposable Zvec collection from authoritative SQLite rows."""
        return self._projection.reindex()

    def reindex(self) -> int:
        """Rebuild the disposable Zvec collection from authoritative SQLite rows."""
        return self._projection.reindex()

    def optimize(self) -> None:
        """Merge staged Zvec vectors into the configured index."""
        return self._projection.optimize()

    def close(self, *, timeout_seconds: float = 30.0) -> None:
        """Close model, index, and SQLite resources; repeated calls are harmless."""
        self._lifecycle.close(self._finish_close, timeout_seconds=timeout_seconds)

    def _finish_close(self) -> None:
        try:
            with self._write_lock:
                failures = []
                try:
                    self._lifecycle.cleanup_pending_assets()
                except Exception as error:
                    failures.append(error)
                # Rows a failed flush leaves pending are durable in SQLite and replay on open.
                try:
                    self._projection.flush_pending()
                except Exception as error:
                    failures.append(error)
                failures.extend(self._close_resources())
        finally:
            self._lifecycle.mark_closed()
        if not failures:
            return
        first = failures[0]
        if isinstance(first, SenseMemError):
            raise first
        raise StorageError(
            "failed to close local memory resources", reason="io_failed", stage="close"
        ) from first

    def _stream_workers(self) -> StreamWorkers:
        return self._execution.streams

    def _request_capacity(self) -> Capacity:
        return self._execution.requests

    def _close_resources(self) -> builtins.list[Exception]:
        failures: builtins.list[Exception] = []
        owned: builtins.list[Resource] = [self._execution]
        if self._close_plugins:
            owned.extend(
                (
                    self._tools,
                    self._ranking_policy,
                    self._query_policy,
                    self._candidate_source,
                    self._plugins,
                )
            )
        owned.extend((self._index, self._store))
        for resource in unique_resources(owned):
            try:
                resource.close()
            except Exception as error:
                failures.append(error)
        return failures


class AsyncMemory:
    """Async facade over one open synchronous Memory, which it owns and closes."""

    def __init__(self, memory: Memory) -> None:
        if not isinstance(memory, Memory):
            raise ValidationError("memory must be a Memory instance")
        self._memory = memory

    @classmethod
    def from_plugins(
        cls,
        data_dir: str | Path = ".sensemem",
        *,
        plugins: MemoryPlugins,
        settings: MemorySettings | None = None,
        tracer: Tracer | None = None,
        close_plugins: bool = True,
    ) -> AsyncMemory:
        """Open async memory from an explicit capability bundle and local policy."""
        return cls(
            Memory.from_plugins(
                data_dir,
                plugins=plugins,
                settings=settings,
                tracer=tracer,
                close_plugins=close_plugins,
            )
        )

    @classmethod
    def from_config(
        cls,
        config: MemorySpec | Mapping[str, object],
        *,
        factories: Mapping[str, PluginFactory] | None = None,
        tracer: Tracer | None = None,
    ) -> AsyncMemory:
        """Open async memory from validated declarative configuration."""
        return cls(Memory.from_config(config, factories=factories, tracer=tracer))

    async def __aenter__(self) -> AsyncMemory:
        self._memory._lifecycle.require_open()
        return self

    async def __aexit__(self, *_error: object) -> None:
        await self.close()

    async def add(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryRecord:
        return await self._memory._execution.run_in_worker(
            self._memory.add,
            content,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )

    async def add_many(
        self,
        contents: Sequence[ContentInput],
        *,
        occurred_at: Sequence[datetime | None] | None = None,
        occurred_end: Sequence[datetime | None] | None = None,
        metadata: Sequence[Mapping[str, object] | None] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: Sequence[ObservationContext | None] | None = None,
    ) -> tuple[MemoryRecord, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.add_many,
            contents,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )

    async def capture(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryRecord:
        return await self._memory._execution.run_in_worker(
            self._memory.capture,
            content,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )

    async def settle(
        self,
        *,
        limit: int = 100,
        max_attempts: int = 3,
        memory_ids: Sequence[str] | None = None,
    ) -> int:
        return await self._memory._execution.run_in_worker(
            self._memory.settle,
            limit=limit,
            max_attempts=max_attempts,
            memory_ids=memory_ids,
        )

    async def pending_captures(
        self,
        *,
        limit: int = 100,
        memory_ids: Sequence[str] | None = None,
        cursor: str | None = None,
    ) -> tuple[PendingCapture, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.pending_captures, limit=limit, memory_ids=memory_ids, cursor=cursor
        )

    async def _write_stream_item(
        self, content: ContentInput | StreamInput, *, capture: bool, index: int | None = None
    ) -> MemoryRecord:
        return await self._memory._execution.run_in_worker(
            self._memory._ingestion.add_stream_item, content, index=index, capture=capture
        )

    @property
    def _max_asset_bytes(self) -> int:
        return self._memory._storage.assets.max_bytes

    async def _run_in_worker(self, call: Callable[[], _T]) -> _T:
        return await self._memory._execution.run_in_worker(call)

    async def _describe_image_if_configured(self, image: Blob) -> str | None:
        if self._memory._backends.vision_describer is None:
            return None
        return (
            await self._memory._execution.run_in_worker(self._memory._vision.describe, (image,))
        )[0]

    async def add_stream(
        self,
        contents: AsyncIterable[ContentInput | StreamInput],
        *,
        capture: bool = False,
    ) -> AsyncIterator[MemoryRecord]:
        """Add an async omni stream one durable, searchable observation at a time."""
        async for record in self._memory._ingestion.add_async_stream(contents, capture=capture):
            yield record

    async def add_async_stream(
        self,
        contents: AsyncIterable[ContentInput | StreamInput],
        *,
        capture: bool = False,
    ) -> AsyncIterator[MemoryRecord]:
        """Add an async omni stream one durable, searchable observation at a time."""
        async for record in self._memory._ingestion.add_async_stream(contents, capture=capture):
            yield record

    async def ingest_chunk(
        self, chunk: StreamChunk
    ) -> tuple[LiveWindowSnapshot, MemoryRecord | None]:
        return await self._memory._execution.run_in_worker(self._memory.ingest_chunk, chunk)

    async def flush_stream(self, stream_id: str) -> MemoryRecord | None:
        return await self._memory._execution.run_in_worker(self._memory.flush_stream, stream_id)

    async def compact_events(
        self,
        *,
        stream_id: str | None = None,
        episode_gap_seconds: float = 300.0,
        min_atomic_per_episode: int = 2,
    ) -> CompactionReport:
        return await self._memory._execution.run_in_worker(
            self._memory.compact_events,
            stream_id=stream_id,
            episode_gap_seconds=episode_gap_seconds,
            min_atomic_per_episode=min_atomic_per_episode,
        )

    async def search(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        scope: RetrievalScope | None = None,
        explain: bool = False,
    ) -> SearchResult:
        return await self._memory._execution.run_in_worker(
            self._memory.search,
            query,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            scope=scope,
            explain=explain,
        )

    async def ask(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> AnswerResult:
        return await self._memory._execution.run_in_worker(
            self._memory.ask,
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )

    def ask_stream(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> AsyncGenerator[AnswerChunk, None]:
        """Answer as ask() does, yielding chunks as the model produces them."""
        stream = self._memory.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )
        return self._memory._execution.pump(stream)

    async def browse_timeline(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        level: EventLevel | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
        limit: int = 50,
    ) -> tuple[TimelineEntry, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.browse_timeline,
            start=start,
            end=end,
            level=level,
            stream_id=stream_id,
            include_live=include_live,
            limit=limit,
        )

    async def search_events(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        level: EventLevel | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
    ) -> SearchResult:
        return await self._memory._execution.run_in_worker(
            self._memory.search_events,
            query,
            limit=limit,
            level=level,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            stream_id=stream_id,
            include_live=include_live,
        )

    async def live_window(self, stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.live_window, stream_id=stream_id
        )

    async def zoom_in(
        self,
        event_id: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        resolution: ZoomResolution = ZoomResolution.CLIP,
        fps: float = 2.0,
        max_frames: int = 16,
    ) -> ZoomResult:
        return await self._memory._execution.run_in_worker(
            self._memory.zoom_in,
            event_id,
            start_ms=start_ms,
            end_ms=end_ms,
            resolution=resolution,
            fps=fps,
            max_frames=max_frames,
        )

    async def operate(
        self,
        operation: str | Mapping[str, object],
        *,
        evidence_ids: Sequence[str] | None = None,
        query: str = "",
    ) -> EvidenceOperationOutcome:
        return await self._memory._execution.run_in_worker(
            self._memory.operate,
            operation,
            evidence_ids=evidence_ids,
            query=query,
        )

    async def apply_retention(
        self,
        policy: RetentionPolicy | None = None,
        *,
        now: datetime | None = None,
    ) -> RetentionReport:
        return await self._memory._execution.run_in_worker(
            self._memory.apply_retention, policy, now=now
        )

    async def upsert_entity(
        self,
        entity_id: str,
        *,
        label: str | None = None,
        state: Mapping[str, object] | None = None,
    ) -> EntityState:
        return await self._memory._execution.run_in_worker(
            self._memory.upsert_entity, entity_id, label=label, state=state
        )

    async def get_entity(self, entity_id: str) -> EntityState | None:
        return await self._memory._execution.run_in_worker(self._memory.get_entity, entity_id)

    async def list_entities(self, *, limit: int = 100) -> tuple[EntityState, ...]:
        return await self._memory._execution.run_in_worker(self._memory.list_entities, limit=limit)

    async def delete_entity(self, entity_id: str) -> bool:
        return await self._memory._execution.run_in_worker(self._memory.delete_entity, entity_id)

    @property
    def tools(self) -> ToolRegistry:
        return self._memory.tools

    async def call_tool(
        self, name: str, arguments: Mapping[str, object], *, call_id: str = ""
    ) -> ToolResult:
        return await self._memory._execution.run_in_worker(
            self._memory.call_tool, name, arguments, call_id=call_id
        )

    def prepare_input(self, content: ContentInput) -> AbstractContextManager[ModelInput]:
        """Return a synchronous media scope; async hosts run the whole custom stage in a worker."""
        return self._memory.prepare_input(content)

    @property
    def capabilities(self) -> MemoryCapabilities:
        """The composition's declared capabilities; read from memory, so no thread is needed."""
        return self._memory.capabilities

    async def get(self, memory_id: str) -> MemoryRecord:
        return await self._memory._execution.run_in_worker(self._memory.get, memory_id)

    async def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        return await self._memory._execution.run_in_worker(
            self._memory.read_asset, memory_id, asset_id
        )

    async def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        return await self._memory._execution.run_in_worker(
            self._memory.list, limit=limit, cursor=cursor
        )

    async def delete(self, memory_id: str) -> bool:
        return await self._memory._execution.run_in_worker(self._memory.delete, memory_id)

    async def stats(self) -> dict[str, object]:
        return await self._memory._execution.run_in_worker(self._memory.stats)

    async def rebuild_index(self) -> int:
        return await self._memory._execution.run_in_worker(self._memory.rebuild_index)

    async def reindex(self) -> int:
        return await self._memory._execution.run_in_worker(self._memory.reindex)

    async def optimize(self) -> None:
        await self._memory._execution.run_in_worker(self._memory.optimize)

    async def close(self, *, timeout_seconds: float = 30.0) -> None:
        await asyncio.to_thread(self._memory.close, timeout_seconds=timeout_seconds)
