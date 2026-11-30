"""Developer-facing local memory API.

`Memory` is the facade over the kernel in `sensemem.kernel`. It validates local policy and
backend contracts once, opens the store and the index in the documented order, wires one object
per plane -- write, retrieval, answering, compilation, identity, control, records -- with the
dependencies each declares, and forwards every public operation to the plane that owns it. The
planes share nothing implicitly: the store, the media store, the locks, the backends, and the
settings travel as explicit constructor arguments.
"""

from __future__ import annotations

import builtins
import errno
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
from sensemem.context_bundle import ContextBundle
from sensemem.context_selection import ContextSelector, DefaultContextSelector
from sensemem.context_values import ContextBudget, ContextSupplement
from sensemem.control_values import (
    ConsolidationCandidate,
    ConsolidationReport,
    ExportBundle,
    MemoryOperation,
    MemoryOperationRecord,
    MemoryOutcome,
    MemoryTrigger,
    QueryFailure,
    RetentionReport,
)
from sensemem.exceptions import (
    IndexUnavailableError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.identity import (
    ConsentState,
    IdentityErasure,
    IdentityProfile,
    PerceptionKind,
    PerceptionResult,
)
from sensemem.infrastructure.local.assets import AssetStore
from sensemem.infrastructure.local.event_checkpoint import EventCheckpoint
from sensemem.infrastructure.local.store import LocalStore
from sensemem.infrastructure.local.zvec_index import ZvecIndex, validate_index_configuration
from sensemem.kernel.answering import Answering
from sensemem.kernel.candidates import Candidates
from sensemem.kernel.compilation import Compilation
from sensemem.kernel.contracts import resolve_backends
from sensemem.kernel.control_plane import ControlPlane
from sensemem.kernel.embedding import DOCUMENT_TASK, Embedding
from sensemem.kernel.events import EventSegmentation
from sensemem.kernel.execution import Execution, StreamWorkers
from sensemem.kernel.formation import Formation
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.identity import Identities
from sensemem.kernel.ingestion import Ingestion
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.materialization import Materializer
from sensemem.kernel.processing import IngestionStages
from sensemem.kernel.projection import Projection
from sensemem.kernel.querying import Querying
from sensemem.kernel.recall import Recall
from sensemem.kernel.records import Records
from sensemem.kernel.recovery import Recovery
from sensemem.kernel.retrieval import Retrieval
from sensemem.kernel.runtime import (
    Index,
    Storage,
    open_store,
)
from sensemem.kernel.settings import resolve_settings
from sensemem.kernel.speech import Speech
from sensemem.kernel.vision import Vision
from sensemem.models.base import (
    ConsolidationBackend,
    EmbeddingBackend,
    EventSegmentationBackend,
    FaceBackend,
    FormationBackend,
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
    MemoryRecord,
    Page,
    PendingCapture,
    SearchResult,
)
from sensemem.settings import MemorySettings
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.stream_values import StreamInput
from sensemem.tools import ToolRegistry, ToolResult
from sensemem.types import AnswerPolicy, MemoryCategory

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")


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
        former: FormationBackend | None = None,
        consolidator: ConsolidationBackend | None = None,
        reranker: RerankingBackend | None = None,
        query_policy: QueryPolicy | None = None,
        candidate_source: CandidateSource | None = None,
        ranking_policy: RankingPolicy | None = None,
        context_selector: ContextSelector | None = None,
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
                former=former,
                consolidator=consolidator,
                reranker=reranker,
                query_policy=query_policy,
                candidate_source=candidate_source,
                ranking_policy=ranking_policy,
                context_selector=context_selector,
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
        self._context_selector = (
            DefaultContextSelector()
            if plugins.context_selector is None
            else plugins.context_selector
        )
        self._ingestion_stages = plugins.ingestion_stages
        owned_plugins: tuple[Resource, ...] = (
            (
                plugins,
                self._query_policy,
                self._candidate_source,
                self._ranking_policy,
                self._context_selector,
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
                self._context_selector,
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
                _LOGGER.warning(
                    "recall_planning is on but the answerer cannot plan; every question runs the "
                    "fallback plan"
                )
            self._backends = resolve_backends(
                embedder=plugins.embedder,
                answerer=plugins.answerer,
                transcriber=plugins.transcriber,
                vision_describer=plugins.vision_describer,
                face_analyzer=plugins.face_analyzer,
                former=plugins.former,
                consolidator=plugins.consolidator,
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
                formation_lock=RLock(),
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
        self._formation = Formation(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            materializer=materializer,
            embedding=embedding,
            projection=self._projection,
            hydrator=self._hydrator,
        )
        self._identities = Identities(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            lifecycle=self._lifecycle,
            materializer=materializer,
            speech=speech,
            embedding=embedding,
            projection=self._projection,
            vision=self._vision,
            formation=self._formation,
            settings=self._settings,
            execution=self._execution,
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
            formation=self._formation,
            identities=self._identities,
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
            identities=self._identities,
            recall=self._recall,
        )
        self._compilation = Compilation(
            context_selector=self._context_selector,
            tracer=tracer,
            storage=self._storage,
            settings=self._settings,
            backends=self._backends,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
            speech=speech,
            retrieval=self._retrieval,
            recall=self._recall,
        )
        self._control = ControlPlane(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            materializer=materializer,
            projection=self._projection,
            retrieval=self._retrieval,
            embedding=embedding,
            formation=self._formation,
            identities=self._identities,
        )
        self._records = Records(
            tracer=tracer,
            storage=self._storage,
            settings=self._settings,
            lifecycle=self._lifecycle,
            hydrator=self._hydrator,
            projection=self._projection,
            identities=self._identities,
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
        """Commit one memory without calling any model; `settle()` makes it searchable.

        The returned record is the content-addressed record `add()` returns for the same input, so
        capturing and then adding the same content is one memory. It is durable and readable
        through `get()` and `list()` immediately and invisible to `search()` until settled.

        `settle()` appends the text its models derive to `content`; it never rewrites what the
        caller supplied. See `MemoryRecord` for how derived sections are marked and where the raw
        evidence lives.
        """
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
        """Enrich, embed, index, and form up to `limit` captured records in enqueue order.

        Every readable record is attempted: a failing one keeps its queue row, its attempt count,
        and its reason, and the records behind it still settle. The first failure is raised once
        the batch is done, with `subject` naming its record; the rest are readable through
        `pending_captures()`. A record that has already failed `max_attempts` times is skipped
        rather than retried, so one poisoned capture cannot block the queue forever. It stays
        queued and visible, and raising the ceiling is what retries it.

        Pass `memory_ids` to settle only those records. Naming a record is the host asking for it
        by hand, so the retry ceiling does not apply and `max_attempts` is ignored: that is how a
        record parked at the ceiling is retried, quarantined by simply never being named, or
        settled ahead of the queue. IDs that are not queued are skipped.

        Settlement claims individual records: calls over disjoint records can overlap, while
        callers naming the same record share its completed work.
        """
        return self._ingestion.settle(limit=limit, max_attempts=max_attempts, memory_ids=memory_ids)

    def pending_captures(
        self,
        *,
        limit: int = 100,
        memory_ids: Sequence[str] | None = None,
        cursor: str | None = None,
    ) -> tuple[PendingCapture, ...]:
        """Return up to `limit` records whose deferred work is not finished, oldest first.

        With a formation backend, `add()` holds a row between its commit and formation, so a
        queued record may already be searchable and owe formation only. Pass `memory_ids` to ask
        whether specific records are still waiting: one that is absent from the result is not
        pending, which means it is settled or was never stored, and `get()` tells the two apart.
        """
        return self._ingestion.pending_captures(limit=limit, memory_ids=memory_ids, cursor=cursor)

    def add_stream(
        self,
        contents: Iterable[ContentInput | StreamInput],
        *,
        capture: bool = False,
    ) -> Iterator[MemoryRecord]:
        """Add a lazy omni stream one durable, searchable observation at a time.

        Index applies are batched in bounded groups, so a fast source pays one outbox drain per
        group instead of one per item; a reader always drains first, so a committed item is
        searchable before the group closes.

        With `capture=True` each item commits through `capture()` instead: every yielded record is
        durable and readable but has no vectors, so the stream keeps its acknowledgement off the
        model path and the host owes the matching `settle()` before anything is searchable.
        """
        return self._ingestion.add_stream(contents, capture=capture)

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
        """Answer a native or mixed-modal question only from retrieved memories.

        `answer_policy` decides what happens when the retrieved evidence is thin. The default,
        `"strict"`, refuses: `answer` is a fixed sentence and `abstained` is true. With
        `"best_effort"` the answerer commits to the most likely answer the evidence supports --
        for a multiple-choice question, always one of the options -- and still reports the same
        `abstained` and `abstention_reason`, so a caller whose protocol gives no credit for
        "unknown" gets a usable answer without losing the confidence signal.

        Recognition keeps voice and face identities separate. Only a host-authored
        `apply(MemoryOperation(intent=MemoryIntent.MERGE, identity=...))` confirms a binding.
        """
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
        """Answer as `ask()` does, but yield the answer while the model is still producing it.

        Retrieval runs to completion before the first chunk; only generation is incremental. The
        terminal chunk carries the same `AnswerResult` `ask()` returns, and a backend without
        `stream_answer` still yields its whole answer as one delta.

        Reading to the terminal chunk releases everything the answer held, so stopping there
        needs no cleanup. Abandoning the stream mid-answer leaves one operation open until the
        generator is closed or collected, and `close()` waits for open operations.
        """
        return self._answering.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )

    def compile(
        self,
        goal: ContentInput,
        *,
        budget: ContextBudget | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        allow_partial_sources: bool = False,
        supplements: Sequence[ContextSupplement] = (),
    ) -> ContextBundle:
        """Compile one bounded, structured context bundle for a goal."""
        return self._compilation.compile(
            goal,
            budget=budget,
            reference_at=reference_at,
            scope=scope,
            allow_partial_sources=allow_partial_sources,
            supplements=supplements,
        )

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
        """What this composition supports, from the same declarations routing reads.

        Published so a caller does not have to construct a probe write to find out, and so a
        transport can report the composition instead of a bare liveness flag.
        """
        return self._backends.capabilities

    def get(self, memory_id: str) -> MemoryRecord:
        """Return one memory or raise `MemoryNotFoundError`."""
        return self._records.get(memory_id)

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        """Read and verify original media belonging to a retained memory."""
        return self._records.read_asset(memory_id, asset_id)

    def replay_sources(self, destination: Memory) -> Generator[MemoryRecord, None, None]:
        """Re-ingest active originals and retired originals supporting live knowledge."""
        if destination is self:
            raise ValidationError("replay destination must be a different memory instance")
        return self._records.replay_sources(destination)

    def perceive(
        self, memory_id: str, *, kinds: frozenset[PerceptionKind] | None = None
    ) -> PerceptionResult:
        """Recognize a stored memory with configured plugins, or explicitly selected kinds."""
        return self._identities.perceive_memory(memory_id, kinds=kinds)

    def register_identity(
        self,
        identity_id: str,
        name: str,
        *,
        relationship: str | None = None,
    ) -> None:
        """Assign or replace the name, and optionally the relationship, of one identity.

        Omitting ``relationship`` leaves any recorded relationship intact, so renaming a person
        never silently discards it. There is deliberately no way to clear one here.
        """
        return self._identities.register_identity(identity_id, name, relationship=relationship)

    def identity(self, identity_id: str) -> IdentityProfile | None:
        """Return one identity's recorded name and relationship, or None when it does not exist.

        Face and speech observations carry an ``identity_id``; this resolves that id, following
        a merge alias, to whatever a caller has registered for the person.
        """
        return self._identities.identity(identity_id)

    def record_consent(
        self,
        identity_id: str,
        state: ConsentState,
        *,
        note: str | None = None,
    ) -> MemoryOperationRecord | None:
        """Record what one recognized person said about being processed as a recognized person.

        Consent is an assertion in the same family as naming: an identity-bound, evidence-bearing
        claim that stands until a later one supersedes it, recorded as `USER_STATEMENT` because
        only a person can give it. A model may not propose one -- the kernel refuses a proposed
        `CONSENT` operation as `unauthorized` the way it refuses a proposed `MERGE` -- so this is
        the only path that writes one.

        `WITHHELD` and `WITHDRAWN` restrain the kernel identically from the next observation on:
        `perceive()` and `ask()` stop enrolling new face and voice
        exemplars for this person and stop merging their voice and face identities, and
        `compile()` leaves them out of the actors section and says so with a `CONSENT_WITHHELD`
        unknown. Recognition against exemplars already held is deliberately untouched: a
        question about a photo the host already has is not new processing of a person, and
        destroying what is already held is `forget_identity`, which this is not.

        Returns the logged operation, or `None` when the same statement already stands, so the
        decision is auditable through `operations()` and reversible through `rollback()`, which
        restores whatever was recorded before it.
        """
        return self._identities.record_consent(identity_id, state, note=note)

    def consent(self, identity_id: str) -> ConsentState | None:
        """Return the consent state one identity's standing assertion projects, or None.

        `None` means nobody has recorded a statement, which is neither consent nor a refusal:
        the kernel restrains itself only on a statement that was actually made.
        """
        return self._identities.consent(identity_id)

    def unlink_identity(self, alias_id: str) -> str | None:
        """Reverse one recorded face-and-voice merge, restoring ``alias_id`` as its own identity.

        Cross-modal binding requires an explicit host-confirmed MERGE operation. Returns the
        restored identity ID, or None when the merge is not reversible
        because no record names which modality was contributed. The restored identity keeps no
        name or relationship; the identity it was merged into keeps both.

        The split durably rejects the pair. Rescanning old or new assets cannot merge it again;
        another explicit host confirmation or rollback of the split can override that rejection.

        A split is the `CORRECT` half of the control plane's "correct or split" intent, so it
        commits with its own log row: it shows up in `operations()` and `rollback()` of that row
        re-merges the pair under the identity that survived.
        """
        return self._identities.unlink_identity(alias_id)

    def forget_identity(self, identity_id: str) -> IdentityErasure:
        """Erase a person: their biometric template, their aliases, and their indexed name.

        `delete` removes a memory; this removes a *person* from every memory. Both are needed,
        because they answer different requests: "forget that evening" and "forget me". Erasing
        the identity rows alone would not honour the second one, since a registered name is
        written into the indexed document, so the search projection would still answer to it.

        Memories, their content and their media survive, and a transcript keeps its words with
        the speaker attribution dropped. Forgetting a person is not forgetting the evening.

        This does **not** stop a later encounter from minting a fresh identity for the same
        person: recognising someone as previously-forgotten would require keeping the template
        this destroys. A deployment that wants "never recognise this person again" needs a
        retained blocklist, which is the opposite of a deletion and must not be spelled like one.
        """
        return self._identities.forget_identity(identity_id)

    def reinforce(self, memory_ids: Sequence[str]) -> int:
        """Record explicit positive feedback for existing memories."""
        return self._records.reinforce(memory_ids)

    # -- Agentic memory control plane ----------------------------------------------------------
    # One bounded memory-management loop (gate 3 of docs/context-os.md). The backend sees a
    # bounded evidence set and only proposes; every field is validated here, each accepted
    # operation commits with its own append-only log row, and `rollback()` reverses it. Physical
    # deletion is not an intent: it stays on `delete()` under host authority. None of these
    # methods is exposed on REST or MCP.

    def consolidation_candidates(
        self,
        *,
        limit: int = 32,
        idle: bool = False,
    ) -> tuple[ConsolidationCandidate, ...]:
        """Ask what needs deliberation, at most `limit` rows, interleaved across triggers.

        This is the durable trigger the slow loop runs on: every row is derived from state
        already committed -- evidence links, lineage disagreement, recorded confirmations,
        recorded recall failures, the configured record budget -- rather than from a clock. Hand
        a row's `memory_ids` straight to `consolidate(evidence_ids=...)` with the row's
        `trigger`, or call `consolidate_pending()` to run the candidate loop.

        `idle` is the operator declaring an approved idle or charging window. The kernel does not
        guess it from a clock: whether now is a good time to spend the device's battery on
        reasoning is the host's knowledge.
        """
        return self._control.consolidation_candidates(limit=limit, idle=idle)

    def consolidate(
        self,
        *,
        evidence_ids: Sequence[str] | None = None,
        query: ContentInput | None = None,
        limit: int = 32,
        trigger: MemoryTrigger = MemoryTrigger.MANUAL,
        query_failure: QueryFailure | None = None,
    ) -> ConsolidationReport:
        """Process one explicit or selected evidence set in a single pass."""
        return self._control.consolidate(
            evidence_ids=evidence_ids,
            query=query,
            limit=limit,
            trigger=trigger,
            query_failure=query_failure,
        )

    def consolidate_pending(
        self, *, limit: int = 32, max_rounds: int = 4, idle: bool = False
    ) -> ConsolidationReport:
        """Run due consolidation candidates within the supplied scheduling budget."""
        return self._control.consolidate_pending(limit=limit, max_rounds=max_rounds, idle=idle)

    def apply(self, operation: MemoryOperation) -> MemoryOperationRecord:
        """Apply one operation the host supplies, through the same kernel validation.

        This is the public replay surface: a logged `MemoryOperation` re-applied against a fresh
        store reproduces the derived state, without a `ConsolidationBackend` and without a model.
        Nothing is trusted because the host supplied it. The window is the operation's own cited
        evidence and named targets, eligibility is checked exactly as it is for a proposal, and
        the apply transaction re-checks every target so one that moved meanwhile is refused as
        stale rather than half-applied.

        Raises `ValidationError` naming the kernel's own rejection reason when the operation is
        refused, because a single operation the caller chose has nowhere else to report it.
        """
        return self._control.apply(operation)

    def record_outcome(
        self,
        operation_id: int,
        outcome: MemoryOutcome,
        *,
        note: str | None = None,
    ) -> bool:
        """Record what later evidence said about one applied operation.

        Post-hoc and purely for measurement: the kernel never reads it back into a decision, and
        recording `REFUTED` does not reverse anything -- `rollback()` does that. It exists so the
        slow loop's quality is derivable from the log rather than only its rollback success:
        consolidation precision and contradiction recovery are `CONFIRMED` rates over
        `CONSOLIDATE` and `CORRECT` rows, and false retirement is the `REFUTED` rate over rows
        that forgot something.

        Reports `False` for an unknown `operation_id`. A later call replaces an earlier
        judgement, because later evidence supersedes earlier evidence here as everywhere.
        """
        return self._control.record_outcome(operation_id, outcome, note=note)

    def forget(self, memory_ids: Sequence[str]) -> MemoryOperationRecord | None:
        """Cognitively forget memories: recall skips them, `get()` and `list()` keep them.

        This is not deletion. `MemoryRecord.forgotten_at` stays readable for audit and
        `rollback()` of the returned operation is what restores recall -- re-adding the same
        content does not, because content addressing returns the record that already exists and
        leaves its `forgotten_at` standing. Use `delete()` to remove a record and its media.

        All or nothing: an unknown ID raises `MemoryNotFoundError` the way `get()` and `delete()`
        do. The host names the IDs here, so partially applying them and logging the rest would
        make the operation log claim an effect that never happened.

        `None` means nothing changed and nothing was logged: no IDs were named, a record was
        already forgotten, the set named a bound naming assertion (only `rollback()` of the
        operation that asserted a name may retire it), a target moved under the proposal, or an
        identical operation is already in the log.
        """
        return self._control.forget(memory_ids)

    def rollback(self, operation_id: int) -> bool:
        """Reverse one applied operation, newest first on a lineage.

        Reports `False` for an unknown or already-reversed `operation_id`, and for one a later
        standing operation has built on: when a second consolidation superseded the record this
        one put in force, reversing this one first would leave two current versions in the
        lineage, so the newer operation must be rolled back first.

        Also reports `False`, without reversing anything, for the one operation that is not
        reversible: the erasure of a person. A `FORGET` row carrying an identity is physical
        forgetting, and its log row is the audit trail that it happened rather than a copy of
        what it destroyed.
        """
        return self._control.rollback(operation_id)

    def operations(self, *, limit: int = 100) -> tuple[MemoryOperationRecord, ...]:
        """List logged control-plane operations, newest first."""
        return self._control.operations(limit=limit)

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        """List newest memories with an opaque stable keyset cursor."""
        return self._records.list(limit=limit, cursor=cursor)

    def delete(self, memory_id: str) -> bool:
        """Delete one memory and garbage-collect media no memory still references.

        A naming assertion is an ordinary record, so deleting one is allowed and moves the
        projection it fed. The registry and the indexed text that quoted the name are rebuilt
        in the same commit, because a name nothing asserts must not stay searchable.
        """
        return self._records.delete(memory_id)

    def export(
        self,
        *,
        identity_id: str | None = None,
        memory_ids: Sequence[str] | None = None,
    ) -> ExportBundle:
        """Return everything this memory holds about one data subject, in transferable form.

        Name exactly one subject: `identity_id` for a recognized person -- every memory they
        occur in, every name and consent statement asserted about them, their registry row, and
        every logged operation that moved any of it -- or `memory_ids` for a set of records a
        caller already knows, with the log rows that touched them.

        Records come back in every version, including retired ones and ones cognitively
        forgotten, because the question this answers is what is held rather than what is
        current. Media travels as asset identity, size, and digest on each record; the bytes
        stay on disk, so copying them is the host's decision and not an accident of asking.

        This reads only. Nothing here forgets, deletes, or acknowledges anything, and a merged
        alias resolves to its canonical identity exactly as every other identity read does.
        """
        return self._records.export(identity_id=identity_id, memory_ids=memory_ids)

    def apply_retention(self, *, dry_run: bool = False) -> RetentionReport:
        """Delete what the declared retention policy says has outlived its purpose.

        Physical forgetting under a deterministic policy: aged media and every memory that
        still references it, records cognitively forgotten longer ago than the policy allows,
        and capture-queue rows whose repeated failures have aged out. Deletion runs through
        `delete()`, so media is garbage-collected and the naming projection is rebuilt exactly
        as they are for a hand-deleted record.

        An unset field in `RetentionPolicy` is not a zero-day policy: it does nothing at all.
        A policy that names no age therefore makes this a no-op, which is the right default for
        an operation whose effect cannot be undone.

        `dry_run=True` reports the same identifiers and deletes nothing, so a policy can be
        read back against a real store before it is allowed to run.
        """
        return self._records.apply_retention(dry_run=dry_run)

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
                    self._context_selector,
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
    """Async facade over one open synchronous `Memory`, which it owns and closes."""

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

    def _create_event_plane(
        self,
        *,
        segmenter: EventSegmentationBackend,
        max_streams: int,
        max_chunks: int,
        max_buffer_bytes: int,
        max_pending_bytes: int,
        checkpoint_path: Path | None,
    ) -> EventSegmentation:
        core = self._memory
        return EventSegmentation(
            tracer=core._tracer,
            segmenter=segmenter,
            lifecycle=core._lifecycle,
            materializer=core._materializer,
            hydrator=core._hydrator,
            max_streams=max_streams,
            max_chunks=max_chunks,
            max_buffer_bytes=max_buffer_bytes,
            max_pending_bytes=max_pending_bytes,
            checkpoint=(
                None
                if checkpoint_path is None
                else EventCheckpoint(checkpoint_path, data_dir=core.data_dir)
            ),
        )

    async def add_stream(
        self,
        contents: AsyncIterable[ContentInput | StreamInput],
        *,
        capture: bool = False,
    ) -> AsyncIterator[MemoryRecord]:
        """Add an async omni stream one durable, searchable observation at a time.

        With `capture=True` each item commits through `capture()` and owes a later `settle()`.
        """
        async for record in self._memory._ingestion.add_async_stream(contents, capture=capture):
            yield record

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
        """Answer as `ask()` does, yielding chunks as the model produces them.

        Every step of the underlying synchronous stream runs in a worker thread, so the event
        loop stays free while the provider is generating. Abandoning or cancelling the stream
        closes it, which releases the operation the answer holds open.

        This is a plain function returning an async generator, not an `async def` generator, so
        that arguments are rejected at the call exactly as `Memory.ask_stream` rejects them; an
        `async def` generator would defer them to the first `__anext__`.
        """
        # Validation and generator construction only, no I/O, so the event loop is not blocked.
        stream = self._memory.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )
        return self._memory._execution.pump(stream)

    async def compile(
        self,
        goal: ContentInput,
        *,
        budget: ContextBudget | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        allow_partial_sources: bool = False,
        supplements: Sequence[ContextSupplement] = (),
    ) -> ContextBundle:
        return await self._memory._execution.run_in_worker(
            self._memory.compile,
            goal,
            budget=budget,
            reference_at=reference_at,
            scope=scope,
            allow_partial_sources=allow_partial_sources,
            supplements=supplements,
        )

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

    async def replay_sources(self, destination: AsyncMemory) -> AsyncIterator[MemoryRecord]:
        if not isinstance(destination, AsyncMemory):
            raise ValidationError("replay destination must be an AsyncMemory instance")
        records = self._memory.replay_sources(destination._memory)
        try:
            while (
                record := await self._memory._execution.run_in_worker(next, records, None)
            ) is not None:
                yield record
        finally:
            records.close()

    async def perceive(
        self, memory_id: str, *, kinds: frozenset[PerceptionKind] | None = None
    ) -> PerceptionResult:
        return await self._memory._execution.run_in_worker(
            self._memory.perceive, memory_id, kinds=kinds
        )

    async def register_identity(
        self,
        identity_id: str,
        name: str,
        *,
        relationship: str | None = None,
    ) -> None:
        await self._memory._execution.run_in_worker(
            self._memory.register_identity,
            identity_id,
            name,
            relationship=relationship,
        )

    async def identity(self, identity_id: str) -> IdentityProfile | None:
        return await self._memory._execution.run_in_worker(self._memory.identity, identity_id)

    async def unlink_identity(self, alias_id: str) -> str | None:
        return await self._memory._execution.run_in_worker(self._memory.unlink_identity, alias_id)

    async def forget_identity(self, identity_id: str) -> IdentityErasure:
        return await self._memory._execution.run_in_worker(
            self._memory.forget_identity, identity_id
        )

    async def record_consent(
        self,
        identity_id: str,
        state: ConsentState,
        *,
        note: str | None = None,
    ) -> MemoryOperationRecord | None:
        return await self._memory._execution.run_in_worker(
            self._memory.record_consent, identity_id, state, note=note
        )

    async def consent(self, identity_id: str) -> ConsentState | None:
        return await self._memory._execution.run_in_worker(self._memory.consent, identity_id)

    async def export(
        self,
        *,
        identity_id: str | None = None,
        memory_ids: Sequence[str] | None = None,
    ) -> ExportBundle:
        return await self._memory._execution.run_in_worker(
            self._memory.export, identity_id=identity_id, memory_ids=memory_ids
        )

    async def apply_retention(self, *, dry_run: bool = False) -> RetentionReport:
        return await self._memory._execution.run_in_worker(
            self._memory.apply_retention, dry_run=dry_run
        )

    async def reinforce(self, memory_ids: Sequence[str]) -> int:
        return await self._memory._execution.run_in_worker(self._memory.reinforce, memory_ids)

    async def consolidation_candidates(
        self,
        *,
        limit: int = 32,
        idle: bool = False,
    ) -> tuple[ConsolidationCandidate, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.consolidation_candidates, limit=limit, idle=idle
        )

    async def apply(self, operation: MemoryOperation) -> MemoryOperationRecord:
        return await self._memory._execution.run_in_worker(self._memory.apply, operation)

    async def record_outcome(
        self,
        operation_id: int,
        outcome: MemoryOutcome,
        *,
        note: str | None = None,
    ) -> bool:
        return await self._memory._execution.run_in_worker(
            self._memory.record_outcome, operation_id, outcome, note=note
        )

    async def consolidate(
        self,
        *,
        evidence_ids: Sequence[str] | None = None,
        query: ContentInput | None = None,
        limit: int = 32,
        trigger: MemoryTrigger = MemoryTrigger.MANUAL,
        query_failure: QueryFailure | None = None,
    ) -> ConsolidationReport:
        return await self._memory._execution.run_in_worker(
            self._memory.consolidate,
            evidence_ids=evidence_ids,
            query=query,
            limit=limit,
            trigger=trigger,
            query_failure=query_failure,
        )

    async def consolidate_pending(
        self, *, limit: int = 32, max_rounds: int = 4, idle: bool = False
    ) -> ConsolidationReport:
        return await self._memory._execution.run_in_worker(
            self._memory.consolidate_pending, limit=limit, max_rounds=max_rounds, idle=idle
        )

    async def forget(self, memory_ids: Sequence[str]) -> MemoryOperationRecord | None:
        return await self._memory._execution.run_in_worker(self._memory.forget, memory_ids)

    async def rollback(self, operation_id: int) -> bool:
        return await self._memory._execution.run_in_worker(self._memory.rollback, operation_id)

    async def operations(self, *, limit: int = 100) -> tuple[MemoryOperationRecord, ...]:
        return await self._memory._execution.run_in_worker(self._memory.operations, limit=limit)

    async def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        return await self._memory._execution.run_in_worker(
            self._memory.list, limit=limit, cursor=cursor
        )

    async def delete(self, memory_id: str) -> bool:
        return await self._memory._execution.run_in_worker(self._memory.delete, memory_id)

    async def reindex(self) -> int:
        return await self._memory._execution.run_in_worker(self._memory.reindex)

    async def optimize(self) -> None:
        await self._memory._execution.run_in_worker(self._memory.optimize)

    async def close(self, *, timeout_seconds: float = 30.0) -> None:
        await self._memory._lifecycle.close_async(
            self._memory._finish_close, timeout_seconds=timeout_seconds
        )
