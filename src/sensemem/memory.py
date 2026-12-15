"""Developer-facing local memory API.

Memory is the facade over the 4-primitive microkernel in sensemem.kernel (EvidenceAxis,
ClaimGraph, PluginRuntime, SalienceBudgetScheduler) plus UnifiedRecall and MemoryBridge.
"""

from __future__ import annotations

import builtins
import errno
import logging
from collections.abc import Generator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from threading import RLock

from opentelemetry import trace
from opentelemetry.trace import Tracer

from sensemem._capacity import Capacity
from sensemem._resources import Resource, close_quietly, unique_resources
from sensemem._telemetry import TRACER_NAME
from sensemem._validation import strict_bool
from sensemem.capabilities import MemoryCapabilities
from sensemem.configuration import (
    MemorySpec,
    PluginFactory,
    build_memory_composition,
)
from sensemem.content import Blob, ContentInput
from sensemem.exceptions import (
    IndexUnavailableError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.infrastructure.local.store import LocalStore
from sensemem.infrastructure.local.zvec_index import ZvecIndex, validate_index_configuration
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.contracts import resolve_backends
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.kernel.execution import Execution, StreamWorkers
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.memory_bridge import MemoryBridge
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.kernel.runtime import Index, Storage, open_store
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.kernel.settings import resolve_settings
from sensemem.kernel.unified_recall import UnifiedRecall
from sensemem.models.base import (
    EmbeddingBackend,
    EmbedTask,
    FaceBackend,
    GenerationBackend,
    ModelInput,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
)
from sensemem.plugin_abi import (
    AssociativeQuery,
    BackfillReport,
    BreakerSnapshot,
    ChannelSlice,
    ClaimDraft,
    ClaimStatus,
    ClaimView,
    ClockReport,
    EventSpan,
    EvidenceFlushReport,
    OmniPlugin,
    PluginExecutionResult,
    PluginInput,
    PluginManifest,
    ReadPolicyPlugin,
    RecallHit,
    RetentionOutcome,
    RevocationReport,
    SalienceSnapshot,
    StreamFrame,
    TriggerTier,
    json_ready_value,
)
from sensemem.plugins import MemoryPlugins, validate_runtime_plugins
from sensemem.records import (
    AnswerChunk,
    AnswerResult,
    MemoryRecord,
    Page,
    SearchResult,
)
from sensemem.settings import MemorySettings, ProgressiveZoomMode
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import (
    AnswerPolicy,
    MemoryCategory,
    Modality,
)

__all__ = ["Memory"]

LOGGER = logging.getLogger(__name__)


class Memory:
    """Persist and retrieve native text, image, video, audio, and omni memories."""

    def __init__(
        self,
        data_dir: str | Path = ".sensemem",
        *,
        embedder: EmbeddingBackend | None = None,
        answerer: GenerationBackend | None = None,
        transcriber: SpeechBackend | TranscriptionBackend | None = None,
        vision_describer: VisionDescriptionBackend | None = None,
        face_analyzer: FaceBackend | None = None,
        reranker: RerankingBackend | None = None,
        stream_plugins: tuple[OmniPlugin, ...] = (),
        read_policies: tuple[ReadPolicyPlugin, ...] = (),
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
                stream_plugins=stream_plugins,
                read_policies=read_policies,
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
        owned_plugins: tuple[Resource, ...] = (plugins,) if self._close_plugins else ()
        store: LocalStore | None = None
        execution: Execution | None = None
        try:
            validate_runtime_plugins(plugins.stream_plugins, plugins.read_policies)
            self.data_dir = Path(data_dir).expanduser().resolve()
            tracer = trace.get_tracer(TRACER_NAME) if tracer is None else tracer
            self._tracer = tracer
            self._settings = resolve_settings(settings)
            self._backends = resolve_backends(
                embedder=plugins.embedder,
                answerer=plugins.answerer,
                transcriber=plugins.transcriber,
                vision_describer=plugins.vision_describer,
                face_analyzer=plugins.face_analyzer,
                reranker=plugins.reranker,
            )
            if self._backends.embedder is not None:
                try:
                    validate_index_configuration(
                        self._backends.embedding_dimension, self._settings.index_quantization
                    )
                except ValueError as error:
                    raise ValidationError(str(error)) from None
            self._store = store = open_store(self.data_dir)
            self._storage = Storage(store=self._store, write_lock=RLock())
            self._write_lock = self._storage.write_lock
            self._lifecycle = Lifecycle(storage=self._storage)
            self._execution = execution = Execution(lifecycle=self._lifecycle)
        except BaseException:
            close_quietly(*owned_plugins, execution, store)
            raise

        self._index = self._open_index(owned_plugins)
        self._wire_planes(tracer)
        self._lifecycle.mark_open()
        try:
            for stream_plugin in plugins.stream_plugins:
                self.register_plugin(stream_plugin)
            for read_policy in plugins.read_policies:
                self.register_read_policy(read_policy)
        except BaseException:
            self._lifecycle.mark_closed()
            self._close_resources()
            raise

    def _open_index(self, owned_plugins: tuple[Resource, ...]) -> Index | None:
        if self._backends.embedder is None:
            return None
        index_path = self.data_dir / "zvec"
        try:
            existing_spaces = dict(self._store.read_embedding_spaces())
            return ZvecIndex(
                index_path,
                dimension=self._backends.embedding_dimension,
                quantization=self._settings.index_quantization,
                primary_space_id=self._backends.space_id,
                spaces=existing_spaces,
            )
        except (OSError, RuntimeError, ValueError) as error:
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
        except BaseException:
            close_quietly(*owned_plugins, self._execution, self._store)
            raise

    def _wire_planes(self, tracer: Tracer) -> None:
        self._evidence_axis = EvidenceAxis(store=self._store.evidence_axis)
        self._plugin_runtime = PluginRuntime(store=self._store.evidence_axis)
        self._claim_graph = ClaimGraph(store=self._store.claim_graph)
        self._salience = SalienceBudgetScheduler(store=self._store.salience)
        self._unified_recall = UnifiedRecall(
            evidence_axis=self._evidence_axis,
            claim_graph=self._claim_graph,
            salience=self._salience,
            plugin_runtime=self._plugin_runtime,
            zvec_index=self._index,
            embed_fn=(
                self._embed_unified_query
                if self._backends.embedder is not None
                and Modality.TEXT in self._backends.capabilities.embedding
                else None
            ),
            space_id=self._backends.space_id if self._backends.embedder is not None else None,
        )
        self._bridge = MemoryBridge(
            tracer=tracer,
            storage=self._storage,
            backends=self._backends,
            settings=self._settings,
            lifecycle=self._lifecycle,
            evidence_axis=self._evidence_axis,
            claim_graph=self._claim_graph,
            plugin_runtime=self._plugin_runtime,
            salience=self._salience,
            unified_recall=self._unified_recall,
            index=self._index,
            run_plugin_on_span=lambda pid, sid, tier: self._run_plugin_on_span_impl(
                pid, sid, tier=tier, env_bucket="default"
            ),
        )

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
        defer: bool = False,
    ) -> MemoryRecord:
        """Add one memory; defer=True stores raw evidence and claims without model calls."""
        return self._bridge.add(
            content,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
            defer=defer,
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
        defer: bool = False,
    ) -> tuple[MemoryRecord, ...]:
        """Add memories in one batch over EvidenceAxis, ClaimGraph, embeddings, and ZvecIndex."""
        return self._bridge.add_many(
            contents,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
            defer=defer,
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
        return self._bridge.search(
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
        writeback: bool | None = None,
        progressive_zoom: ProgressiveZoomMode | None = None,
    ) -> AnswerResult:
        """Answer a native or mixed-modal question only from retrieved memories."""
        return self._bridge.ask(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
            writeback=writeback,
            progressive_zoom=progressive_zoom,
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
        writeback: bool | None = None,
        progressive_zoom: ProgressiveZoomMode | None = None,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        """Answer as ask() does, yielding deltas while the model generates."""
        return self._bridge.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
            writeback=writeback,
            progressive_zoom=progressive_zoom,
        )

    def _embed_unified_query(self, text: str) -> tuple[float, ...]:
        if self._backends.embedder is None:
            return ()
        vectors = self._backends.embedder.embed((ModelInput(text=text),), task=EmbedTask.QUERY)
        return vectors[0] if vectors else ()

    def _all_evidence_spans(self) -> tuple[EventSpan, ...]:
        limit = 10_000
        while True:
            spans = self._evidence_axis.list_spans(limit=limit)
            if len(spans) < limit:
                return spans
            limit *= 10

    def register_plugin(
        self, plugin: OmniPlugin, *, enqueue_backfill: bool = True
    ) -> PluginManifest:
        """Register one OmniPlugin and optionally queue historical sealed spans for backfill."""
        self._lifecycle.require_open()
        manifest = self._plugin_runtime.register_plugin(plugin)
        if enqueue_backfill and (manifest.trigger_tiers & {"seal_time", "idle_backfill"}):
            spans = self._all_evidence_spans()
            if spans:
                self._salience.enqueue_backfill(
                    [span.span_id for span in spans],
                    manifest.plugin_id,
                    manifest.version,
                )
        return manifest

    def register_read_policy(self, plugin: ReadPolicyPlugin) -> PluginManifest:
        """Register one ReadPolicyPlugin under PluginRuntime timeout and breaker isolation."""
        self._lifecycle.require_open()
        return self._plugin_runtime.register_read_policy(plugin)

    def unregister_plugin(self, plugin_id: str, *, revoke_claims: bool = False) -> bool:
        """Unregister one plugin, drop pending backfill, and optionally revoke its claims."""
        self._lifecycle.require_open()
        removed = self._plugin_runtime.unregister_plugin(plugin_id)
        if removed:
            self._salience.drop_plugin(plugin_id)
            if revoke_claims:
                self._claim_graph.revoke_plugin(plugin_id)
        return removed

    def list_plugins(self) -> tuple[PluginManifest, ...]:
        """List manifests of all plugins currently registered on this instance."""
        self._lifecycle.require_open()
        return self._plugin_runtime.list_plugins()

    def plugin_breaker(self, plugin_id: str) -> BreakerSnapshot | None:
        """Return persisted CircuitBreaker telemetry for one plugin."""
        self._lifecycle.require_open()
        return self._plugin_runtime.breaker_snapshot(plugin_id)

    def run_plugin(
        self,
        plugin_id: str,
        tier: TriggerTier,
        plugin_input: PluginInput,
    ) -> PluginExecutionResult:
        """Invoke one registered OmniPlugin under boundary validation and fault isolation."""
        with self._lifecycle.operation(model_work=True):
            return self._plugin_runtime.invoke(plugin_id, tier, plugin_input)

    def run_plugin_on_span(
        self,
        plugin_id: str,
        span_id: str,
        *,
        tier: TriggerTier = "seal_time",
        env_bucket: str = "default",
    ) -> PluginExecutionResult:
        """Run one plugin against a sealed EventSpan and commit claims to ClaimGraph."""
        with self._lifecycle.operation(model_work=True):
            return self._run_plugin_on_span_impl(
                plugin_id, span_id, tier=tier, env_bucket=env_bucket
            )

    def _scoped_existing_claims_for_span(
        self,
        span: EventSpan,
        slices: Mapping[str, ChannelSlice],
    ) -> tuple[ClaimView, ...]:
        subject_candidates, all_span_refs = self._span_ref_sets(span, slices)
        by_id: dict[str, ClaimView] = {
            c.claim_id: c
            for c in self._claim_graph.query_claims(subject_id=span.span_id, status="active")
        }
        extra_subjects = sorted(subject_candidates - {span.span_id})
        if extra_subjects:
            for claim in self._store.claim_graph.fetch_claims_for_subjects(
                extra_subjects, status="active"
            ):
                by_id[claim.claim_id] = claim

        span_entities = {
            c.subject_id
            for c in by_id.values()
            if c.subject_id != span.span_id and c.kind != "context_primitive"
        }
        self._add_identity_and_label_priors(
            span=span,
            subject_candidates=subject_candidates,
            all_span_refs=all_span_refs,
            span_entities=span_entities,
            by_id=by_id,
        )
        prior_place = self._latest_prior_place_claim(span.span_id, span.mono_start_ns)
        if prior_place is not None:
            by_id[prior_place.claim_id] = prior_place

        return tuple(
            sorted(
                by_id.values(),
                key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id),
            )
        )

    @staticmethod
    def _span_ref_sets(
        span: EventSpan,
        slices: Mapping[str, ChannelSlice],
    ) -> tuple[set[str], set[str]]:
        span_refs: set[str] = {span.span_id, f"span:{span.span_id}"}
        blob_refs: set[str] = set(span.blob_ids)
        subject_candidates: set[str] = set(span.blob_ids)
        for channel_id, sl in slices.items():
            span_ref = f"{span.span_id}:{channel_id}"
            span_refs.add(span_ref)
            subject_candidates.add(span_ref)
            blob_refs.update(sl.blob_ids)
            subject_candidates.update(sl.blob_ids)
        return subject_candidates, span_refs | blob_refs

    @staticmethod
    def _claim_relates_to_span(
        claim: ClaimView,
        *,
        span_id: str,
        subject_candidates: set[str],
        all_span_refs: set[str],
    ) -> bool:
        if claim.subject_id == span_id or claim.subject_id in subject_candidates:
            return True
        span_prefix = f"{span_id}:"
        return any(
            ref in all_span_refs or ref.startswith(span_prefix) for ref in claim.evidence_refs
        )

    def _add_identity_and_label_priors(
        self,
        *,
        span: EventSpan,
        subject_candidates: set[str],
        all_span_refs: set[str],
        span_entities: set[str],
        by_id: dict[str, ClaimView],
    ) -> None:
        atomic_preds = {"face_obs", "voice_obs", "face_observed", "voice_observed"}
        target_keys = ("same_as", "target_id", "entity_id", "target", "object_id", "id")
        for claim in self._store.claim_graph.list_active_identity_claims():
            relates = self._claim_relates_to_span(
                claim,
                span_id=span.span_id,
                subject_candidates=subject_candidates,
                all_span_refs=all_span_refs,
            )
            overlaps = claim.valid_from_ns <= span.mono_end_ns and (
                claim.valid_until_ns is None or claim.valid_until_ns >= span.mono_start_ns
            )
            if claim.predicate in atomic_preds and not (relates or overlaps):
                continue
            by_id[claim.claim_id] = claim
            span_entities.add(claim.subject_id)
            if claim.predicate not in atomic_preds and isinstance(claim.object_value, Mapping):
                for key in target_keys:
                    target = claim.object_value.get(key)
                    if isinstance(target, str) and target.strip():
                        span_entities.add(target.strip())

        for claim in self._claim_graph.query_claims(kind="entity_label", status="active"):
            by_id[claim.claim_id] = claim

        if not span_entities:
            return
        for claim in self._store.claim_graph.fetch_claims_for_subjects(
            sorted(span_entities), status="active"
        ):
            if claim.predicate in {"label", "name"} or self._claim_relates_to_span(
                claim,
                span_id=span.span_id,
                subject_candidates=subject_candidates,
                all_span_refs=all_span_refs,
            ):
                by_id[claim.claim_id] = claim

    def _latest_prior_place_claim(self, span_id: str, mono_start_ns: int) -> ClaimView | None:
        with self._store.claim_graph.read_transaction() as conn:
            row = conn.execute(
                """
                SELECT claim_id
                FROM claims
                WHERE kind = 'context_primitive'
                  AND status = 'active'
                  AND predicate IN ('Place', 'place', 'context.place', 'at_place', 'location')
                  AND subject_id != ?
                  AND valid_from_ns <= ?
                ORDER BY valid_from_ns DESC, known_at_ns DESC, claim_id DESC
                LIMIT 1
                """,
                (span_id, mono_start_ns),
            ).fetchone()
            if row is None:
                return None
            prior_id = str(row["claim_id"])
            claims = self._store.claim_graph.fetch_claims((prior_id,), connection=conn)
            return claims[0] if claims else None

    def _run_plugin_on_span_impl(
        self,
        plugin_id: str,
        span_id: str,
        *,
        tier: TriggerTier,
        env_bucket: str,
    ) -> PluginExecutionResult:
        span = self._evidence_axis.get_span(span_id)
        if span is None:
            raise ValidationError(f"unknown event span: {span_id}")
        slices = self._evidence_axis.load_window(
            span.stream_id, span.mono_start_ns, span.mono_end_ns
        )
        existing = self._scoped_existing_claims_for_span(span, slices)
        plugin_input = PluginInput(
            span_id=span.span_id,
            mono_window_ns=(span.mono_start_ns, span.mono_end_ns),
            wall_window_ns=(span.wall_start_ns, span.wall_end_ns),
            channel_slices=slices,
            env_bucket=env_bucket,
            existing_claims=existing,
        )
        result = self._plugin_runtime.invoke(plugin_id, tier, plugin_input)
        if result.ok and result.output is not None:
            if result.output.surprise_signal is not None:
                signal = max(0.0, float(result.output.surprise_signal))
                existing_salience = self._salience.get_salience(span.span_id)
                if existing_salience is None or existing_salience.initial_surprise == 0.0:
                    pinned = False if existing_salience is None else existing_salience.pinned
                    self._salience.record_span_salience(span.span_id, signal, pinned=pinned)
                elif signal > 0.0:
                    self._salience.boost_salience(span.span_id, signal)

            drafts: builtins.list[ClaimDraft] = list(result.output.claims)
            for view in result.output.derived_views:
                refs = view.evidence_refs if view.evidence_refs else (span.span_id,)
                drafts.append(
                    ClaimDraft(
                        kind="derived_view",
                        subject_id=span.span_id,
                        predicate=f"derived_view:{view.kind}",
                        object_value={
                            "kind": view.kind,
                            "text": view.text,
                            "metadata": json_ready_value(view.metadata),
                        },
                        confidence=1.0,
                        evidence_refs=refs,
                        valid_from_ns=span.mono_start_ns,
                        valid_until_ns=span.mono_end_ns,
                    )
                )
            if drafts:
                self._claim_graph.append_claims(
                    result.plugin_id,
                    result.version,
                    drafts,
                )
                self._evidence_axis.mark_span_consolidated(span.span_id)
        return result

    def step_backfill(self, *, max_steps: int = 10, respect_budget: bool = True) -> BackfillReport:
        """Run bounded priority backfill tasks for historical spans under foreground preemption."""
        with self._lifecycle.operation(model_work=True):

            def _execute(span_id: str, plugin_id: str, _plugin_version: str) -> bool:
                manifests = {m.plugin_id: m for m in self._plugin_runtime.list_plugins()}
                manifest = manifests.get(plugin_id)
                if manifest is None:
                    return False
                tier: TriggerTier = (
                    "idle_backfill" if "idle_backfill" in manifest.trigger_tiers else "seal_time"
                )
                res = self._run_plugin_on_span_impl(
                    plugin_id, span_id, tier=tier, env_bucket="default"
                )
                return res.ok

            return self._salience.step_backfill(
                _execute, max_steps=max_steps, respect_budget=respect_budget
            )

    def zoom_evidence_span(
        self,
        span_id: str,
        *,
        plugin_ids: Sequence[str] | None = None,
    ) -> tuple[PluginExecutionResult, ...]:
        """Run lazy_read_time plugins on an EventSpan and reinforce span salience."""
        with self._lifecycle.operation(model_work=True):
            target_ids = (
                tuple(plugin_ids)
                if plugin_ids is not None
                else tuple(m.plugin_id for m in self._plugin_runtime.plugins_for("lazy_read_time"))
            )
            results = tuple(
                self._run_plugin_on_span_impl(
                    pid, span_id, tier="lazy_read_time", env_bucket="default"
                )
                for pid in target_ids
            )
            self._salience.record_access(span_id)
            return results

    def boost_span_salience(
        self,
        span_id: str,
        delta: float,
        *,
        related_span_ids: Sequence[str] = (),
        decay: float = 0.5,
    ) -> SalienceSnapshot:
        """Retroactively boost salience on an EventSpan and linked spans."""
        with self._lifecycle.operation():
            return self._salience.boost_salience(
                span_id, delta, related_span_ids=related_span_ids, decay=decay
            )

    def apply_evidence_retention(
        self,
        budget_bytes: int,
        *,
        span_sizes: Mapping[str, int] | None = None,
    ) -> RetentionOutcome:
        """Evaluate salience-aware HOT retention under budget_bytes without erasing raw bytes."""
        with self._lifecycle.operation():
            spans = self._all_evidence_spans()
            sizes = self._evidence_axis.span_byte_sizes() if span_sizes is None else span_sizes
            consolidated = frozenset(span.span_id for span in spans if span.consolidated)
            outcome = self._salience.apply_retention(
                budget_bytes, span_sizes=sizes, consolidated_spans=consolidated
            )
            if outcome.demoted_warm:
                self._evidence_axis.apply_span_retention(outcome.demoted_warm)
            return outcome

    def revoke_plugin_claims(
        self,
        plugin_id: str,
        *,
        plugin_version: str | None = None,
        reason: str = "plugin_unloaded",
    ) -> RevocationReport:
        """Locally revoke all claims from one plugin and propagate BFS closure."""
        with self._lifecycle.operation():
            return self._claim_graph.revoke_plugin(
                plugin_id, plugin_version=plugin_version, reason=reason
            )

    def inject_counter_evidence(
        self,
        source_id: str,
        target_claim_ids: Sequence[str],
        replacement_drafts: Sequence[ClaimDraft] = (),
        *,
        reason: str = "counter_evidence",
    ) -> RevocationReport:
        """Contest target claims, propagate dependency closure, and optionally replace them."""
        with self._lifecycle.operation():
            return self._claim_graph.inject_counter_evidence(
                source_id, target_claim_ids, replacement_drafts, reason=reason
            )

    def query_claims(
        self,
        *,
        kind: str | None = None,
        subject_id: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query provenanced claims in ClaimGraph."""
        with self._lifecycle.operation():
            return self._claim_graph.query_claims(
                kind=kind, subject_id=subject_id, plugin_id=plugin_id, status=status
            )

    def claim_view(self, subject_id: str, predicate: str) -> object | None:
        """Return the active materialized ClaimGraph value for `(subject_id, predicate)`."""
        with self._lifecycle.operation():
            return self._claim_graph.view(subject_id, predicate)

    def entity_clusters(self) -> tuple[dict[str, object], ...]:
        """Return resolved identity connected-component clusters from ClaimGraph."""
        with self._lifecycle.operation():
            return self._claim_graph.entity_clusters()

    def associative_recall(
        self,
        query: AssociativeQuery,
        *,
        span_embeddings: Mapping[str, tuple[float, ...]] | None = None,
        span_texts: Mapping[str, str] | None = None,
    ) -> tuple[RecallHit, ...]:
        """Execute 4-axis spatiotemporal/semantic/entity recall over ClaimGraph."""
        with self._lifecycle.operation():
            return self._claim_graph.recall(
                query, span_embeddings=span_embeddings, span_texts=span_texts
            )

    def search_context(
        self,
        query: AssociativeQuery,
        *,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> tuple[RecallHit, ...]:
        """Run unified 4-axis, FTS5, dense ANN, salience, and ReadPolicyPlugin recall."""
        with self._lifecycle.operation(model_work=True):
            return self._unified_recall.search(
                query,
                query_embedding=query_embedding,
                read_policy_id=read_policy_id,
            )

    def ask_context(
        self,
        question: str,
        *,
        query: AssociativeQuery | None = None,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> dict[str, object]:
        """Answer a question strictly grounded in active unified recall hits and ClaimViews."""
        with self._lifecycle.operation(model_work=True):
            return self._unified_recall.ask(
                question,
                query=query,
                query_embedding=query_embedding,
                read_policy_id=read_policy_id,
            )

    def ingest_frame(self, frame: StreamFrame) -> None:
        """Ingest one dual-clock StreamFrame into the immutable EvidenceAxis."""
        with self._lifecycle.operation(), self._salience.foreground():
            self._evidence_axis.ingest(frame)

    def flush_evidence(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> EvidenceFlushReport:
        """Flush buffered EvidenceAxis frames to SQLite WAL and return durable watermarks."""
        with self._lifecycle.operation():
            return self._evidence_axis.flush(stream_id, before_mono_ns=before_mono_ns)

    def seal_evidence_span(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        span_id: str | None = None,
        initial_surprise: float = 0.0,
        run_plugins: bool = False,
    ) -> EventSpan:
        """Seal an immutable EventSpan, record salience, and optionally run seal_time plugins."""
        with self._lifecycle.operation(model_work=run_plugins):
            span = self._evidence_axis.seal_span(
                stream_id, mono_start_ns, mono_end_ns, span_id=span_id
            )
            self._salience.record_span_salience(span.span_id, initial_surprise)
            if run_plugins:
                for manifest in self._plugin_runtime.plugins_for("seal_time"):
                    self._run_plugin_on_span_impl(
                        manifest.plugin_id,
                        span.span_id,
                        tier="seal_time",
                        env_bucket="default",
                    )
                updated = self._evidence_axis.get_span(span.span_id)
                if updated is not None:
                    return updated
            return span

    def load_evidence_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        channels: Sequence[str] | None = None,
    ) -> dict[str, ChannelSlice]:
        """Load aligned multi-rate channel slices and rollups over a monotonic window."""
        with self._lifecycle.operation():
            return self._evidence_axis.load_window(
                stream_id, mono_start_ns, mono_end_ns, channels=channels
            )

    def evidence_clock_report(self) -> dict[str, ClockReport]:
        """Return dual-clock monotonic watermark and jump telemetry per stream."""
        self._lifecycle.require_open()
        return self._evidence_axis.clock_report()

    @property
    def capabilities(self) -> MemoryCapabilities:
        """What this composition supports, from the same declarations routing reads."""
        return self._backends.capabilities

    def get(self, memory_id: str) -> MemoryRecord:
        """Return one memory or raise MemoryNotFoundError."""
        return self._bridge.get(memory_id)

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        """Read and verify original media belonging to a retained memory."""
        return self._bridge.read_asset(memory_id, asset_id)

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        """List newest memories with an opaque stable keyset cursor."""
        return self._bridge.list(limit=limit, cursor=cursor)

    def delete(self, memory_id: str) -> bool:
        """Delete one memory and remove its embeddings and active claims."""
        return self._bridge.delete(memory_id)

    def stats(self) -> dict[str, object]:
        """Return live counts across EvidenceAxis, ClaimGraph, PluginRuntime, embeddings, and Zvec."""
        return self._bridge.stats()

    def reindex(self) -> int:
        """Rebuild the disposable Zvec collection from authoritative SQLite embeddings."""
        return self._bridge.reindex()

    def optimize(self) -> None:
        """Optimize the configured Zvec index and SQLite WAL."""
        return self._bridge.optimize()

    def close(self, *, timeout_seconds: float = 30.0) -> None:
        """Close model, index, and SQLite resources; repeated calls are harmless."""
        self._lifecycle.require_owner_process()
        self._lifecycle.close(self._finish_close, timeout_seconds=timeout_seconds)

    def _finish_close(self) -> None:
        failures: builtins.list[Exception] = []
        try:
            try:
                self._evidence_axis.close()
            except Exception as error:
                failures.append(error)
            try:
                self._plugin_runtime.close()
            except Exception as error:
                failures.append(error)
            with self._write_lock:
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
            owned.append(self._plugins)
        if self._index is not None:
            owned.append(self._index)
        owned.append(self._store)
        for resource in unique_resources(owned):
            try:
                resource.close()
            except Exception as error:
                failures.append(error)
        return failures
