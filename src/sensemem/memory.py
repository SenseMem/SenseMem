"""Developer-facing local memory API.

Memory is the facade over the 4-primitive microkernel in sensemem.kernel (EvidenceAxis,
ClaimGraph, PluginRuntime, SalienceBudgetScheduler) plus UnifiedRecall and MemoryBridge.
"""

from __future__ import annotations

import builtins
import errno
import json
import shutil
from collections.abc import Generator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Protocol, cast, runtime_checkable

from opentelemetry import trace
from opentelemetry.trace import Tracer

from sensemem._capacity import Capacity
from sensemem._resources import Resource, close_quietly, unique_resources
from sensemem._telemetry import TRACER_NAME
from sensemem._validation import strict_bool
from sensemem.builtin_plugins import (
    MCPCapabilityDiscovery,
    default_builtin_plugins,
)
from sensemem.builtin_plugins.policies import (
    AdaptiveSpanCutter,
    AdaptiveSpanCutterPolicyPlugin,
    BLCICMRConsolidationPlugin,
    PhaseVoIGatePolicyPlugin,
    PredicateTieredConflictPolicyPlugin,
    SalienceKVPagerPolicyPlugin,
)
from sensemem.capabilities import MemoryCapabilities
from sensemem.configuration import (
    MemorySpec,
    PluginFactory,
    build_memory_composition,
)
from sensemem.content import AssetRef, Blob, ContentInput
from sensemem.exceptions import (
    IndexUnavailableError,
    ModelError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.infrastructure.local.store import LocalStore
from sensemem.infrastructure.local.store.rows import IndexDocument, StoredEmbedding
from sensemem.infrastructure.local.zvec_index import ZvecIndex, validate_index_configuration
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.context_ir import CompiledContext, ConsumerCapabilities
from sensemem.kernel.contracts import resolve_backends
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.kernel.execution import Execution, StreamWorkers
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.memory_bridge import MemoryBridge
from sensemem.kernel.plugin_runtime import PluginRuntime, run_wave_tasks
from sensemem.kernel.runtime import Index, Storage, open_store
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.kernel.settings import resolve_settings
from sensemem.kernel.tool_projector import PluginToolProjector
from sensemem.kernel.unified_recall import UnifiedRecall
from sensemem.models.base import (
    EmbeddingBackend,
    EmbedTask,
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
    BackpressurePolicy,
    BreakerSnapshot,
    ChannelSlice,
    ClaimDraft,
    ClaimStatus,
    ClaimView,
    ClockReport,
    ConflictPolicy,
    ConsolidationIndex,
    ConsolidationPolicy,
    DeviceProfileConfig,
    EventSpan,
    EvidenceFlushReport,
    OmniPlugin,
    PluginDerivedView,
    PluginExecutionResult,
    PluginInput,
    PluginManifest,
    PolicyKind,
    PolicyPlugin,
    ReadPolicyPlugin,
    RecallHit,
    RecallTier,
    RetentionOutcome,
    RevocationReport,
    RuntimePlugin,
    SalienceSnapshot,
    SpanCutterPolicy,
    StreamFrame,
    TemporalQueryMode,
    TriggerTier,
    json_ready_value,
)
from sensemem.plugins import (
    EMBEDDING_PLUGIN_ID,
    MemoryPlugins,
    validate_runtime_plugins,
)
from sensemem.prompts.generation import UNKNOWN_ANSWER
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


@runtime_checkable
class _ErrorCapturingPlugin(Protocol):
    def pop_last_error(self) -> SenseMemError | None: ...


@runtime_checkable
class _PlanInvalidatingPlugin(Protocol):
    def invalidate_cached_plan(self) -> None: ...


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
        reranker: RerankingBackend | None = None,
        stream_plugins: tuple[OmniPlugin, ...] = (),
        read_policies: tuple[ReadPolicyPlugin, ...] = (),
        plugins: tuple[RuntimePlugin, ...] = (),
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
                reranker=reranker,
                stream_plugins=stream_plugins,
                read_policies=read_policies,
                plugins=plugins,
            ),
            settings=settings,
            tracer=tracer,
            close_plugins=True,
        )

    def _register_startup_plugins(self, plugins: MemoryPlugins) -> None:
        unified = plugins.unified_runtime_plugins(data_dir=self.data_dir)
        explicit_ids = {item.manifest.plugin_id for item in unified}
        if self._settings.enable_default_plugins:
            for builtin_plugin in default_builtin_plugins(
                transcriber=plugins.transcriber,
            ):
                manifest = builtin_plugin.manifest
                pid = manifest.plugin_id
                if (
                    pid in explicit_ids
                    or self._device_profile.profile not in manifest.supported_profiles
                ):
                    close_quietly(builtin_plugin)
                    continue
                self._plugin_runtime.register_plugin(builtin_plugin)
                self._default_plugin_ids.add(pid)
        for runtime_plugin in unified:
            self._register_unified_plugin_at_open(runtime_plugin)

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
        self._mcp_discovery: MCPCapabilityDiscovery | None = None
        owned_plugins: tuple[Resource, ...] = (plugins,) if self._close_plugins else ()
        store: LocalStore | None = None
        execution: Execution | None = None
        try:
            validate_runtime_plugins(plugins.stream_plugins, plugins.read_policies, plugins.plugins)
            self.data_dir = Path(data_dir).expanduser().resolve()
            tracer = trace.get_tracer(TRACER_NAME) if tracer is None else tracer
            self._tracer = tracer
            self._settings = resolve_settings(settings)
            self._device_profile = self._settings.device_profile
            self._backends = resolve_backends(
                embedder=plugins.effective_embedder(),
                answerer=plugins.effective_answerer(),
                transcriber=plugins.transcriber,
                vision_describer=plugins.vision_describer,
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

        self._default_plugin_ids: set[str] = set()
        self._span_cutter_policy: SpanCutterPolicy
        self._latent_cause: ConsolidationIndex | None = None
        self._index = self._open_index(owned_plugins)
        self._wire_planes(tracer)
        self._lifecycle.mark_open()
        try:
            self._register_startup_plugins(plugins)
        except BaseException:
            self._lifecycle.mark_closed()
            self._close_resources()
            raise

    def _apply_policy_plugin(self, plugin: RuntimePlugin, manifest: PluginManifest) -> None:
        if manifest.role != "policy":
            return
        if manifest.policy_kind == "span_cutter" and isinstance(plugin, SpanCutterPolicy):
            self._span_cutter_policy = plugin
        elif manifest.policy_kind == "conflict_resolution" and isinstance(plugin, ConflictPolicy):
            self._claim_graph.set_conflict_policy(plugin)
        elif (
            manifest.policy_kind == "consolidation"
            and isinstance(plugin, ConsolidationPolicy)
            and self._backends.embedder is not None
        ):
            new_index = plugin.create_index(dimension=self._backends.embedding_dimension)
            if isinstance(new_index, ConsolidationIndex):
                self._latent_cause = new_index
                self._unified_recall._latent_cause = new_index
                self._bridge._latent_cause = new_index
                self._bridge._rebuild_latent_cause(self._store.embeddings.list_documents())
            else:
                self._latent_cause = None
                self._unified_recall._latent_cause = None
                self._bridge._latent_cause = None

    def _register_unified_plugin_at_open(self, plugin: RuntimePlugin) -> None:
        replace_existing = plugin.manifest.role == "policy"
        manifest = self._plugin_runtime.register_plugin(plugin, replace=replace_existing)
        self._apply_policy_plugin(plugin, manifest)
        if (
            self._device_profile.backfill_rate_ms_per_s > 0.0
            and manifest.role == "stream"
            and (manifest.trigger_tiers & {"idle_backfill"})
            and "seal_time" not in manifest.trigger_tiers
        ):
            spans = self._all_evidence_spans()
            if spans:
                self._salience.enqueue_backfill(
                    [span.span_id for span in spans],
                    manifest.plugin_id,
                    manifest.version,
                )

    def _open_index(self, owned_plugins: tuple[Resource, ...]) -> Index | None:
        if self._backends.embedder is None:
            return None
        index_path = self.data_dir / "zvec"
        existing_spaces = dict(self._store.read_embedding_spaces())
        try:
            return ZvecIndex(
                index_path,
                dimension=self._backends.embedding_dimension,
                quantization=self._settings.index_quantization,
                primary_space_id=self._backends.space_id,
                spaces=existing_spaces,
            )
        except (OSError, RuntimeError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in {errno.EMFILE, errno.ENFILE}:
                close_quietly(*owned_plugins, self._execution, self._store)
                raise StorageError(
                    "local file descriptor capacity exceeded",
                    stage="open",
                    reason="capacity_exceeded",
                ) from error
            # Zvec is a disposable projection of authoritative SQLite embeddings:
            # wipe and rebuild cleanly on corruption or incompatible index format.
            if index_path.exists():
                shutil.rmtree(index_path, ignore_errors=True)
            try:
                rebuilt = ZvecIndex(
                    index_path,
                    dimension=self._backends.embedding_dimension,
                    quantization=self._settings.index_quantization,
                    primary_space_id=self._backends.space_id,
                    spaces=existing_spaces,
                )
                stored_docs = self._store.embeddings.list_documents()
                if stored_docs:
                    rebuilt.rebuild(stored_docs)
                return rebuilt
            except BaseException as rebuild_error:
                close_quietly(*owned_plugins, self._execution, self._store)
                raise IndexUnavailableError(
                    "failed to open the local search index",
                    stage="open",
                    reason="index_missing",
                ) from rebuild_error
        except BaseException:
            close_quietly(*owned_plugins, self._execution, self._store)
            raise

    def _wire_planes(self, tracer: Tracer) -> None:
        profile = self._device_profile
        self._evidence_axis = EvidenceAxis(
            store=self._store.evidence_axis,
            batch_window_ns=profile.batch_window_ns,
        )
        self._span_cutter = AdaptiveSpanCutter()
        self._span_cutter_policy = AdaptiveSpanCutterPolicyPlugin(self._span_cutter)
        self._plugin_runtime = PluginRuntime(
            store=self._store.evidence_axis,
            profile=profile,
        )
        self._conflict_policy_plugin = PredicateTieredConflictPolicyPlugin()
        self._proactive_gate_policy = PhaseVoIGatePolicyPlugin()
        self._kv_paging_policy = SalienceKVPagerPolicyPlugin()
        self._plugin_runtime.register_plugin(self._span_cutter_policy, replace=True)
        self._plugin_runtime.register_plugin(self._conflict_policy_plugin, replace=True)
        self._plugin_runtime.register_plugin(self._proactive_gate_policy, replace=True)
        self._plugin_runtime.register_plugin(self._kv_paging_policy, replace=True)
        self._default_plugin_ids.update(
            {
                self._span_cutter_policy.manifest.plugin_id,
                self._conflict_policy_plugin.manifest.plugin_id,
                self._proactive_gate_policy.manifest.plugin_id,
                self._kv_paging_policy.manifest.plugin_id,
            }
        )

        def _runtime_conflict_classifier(kind: str, predicate: str) -> str:
            ok, out, _res = self._plugin_runtime.invoke_policy(
                "conflict_resolution",
                lambda p: p.classify(kind, predicate),  # type: ignore[attr-defined]
                tier="hot_path",
                method_name="classify",
                args=(kind, predicate),
                validator=lambda v: (
                    v
                    if v
                    in {
                        "evolvable_single",
                        "multi_valued",
                        "conservative_identity",
                        "bounded_episode",
                    }
                    else "multi_valued"
                ),
            )
            if ok and isinstance(out, str):
                return out
            from sensemem.kernel.claim_graph import classify_conflict_policy

            return classify_conflict_policy(kind, predicate)

        self._claim_graph = ClaimGraph(
            store=self._store.claim_graph,
            conflict_classifier=_runtime_conflict_classifier,  # type: ignore[arg-type]
            verify_evidence_refs=True,
            identity_authority_check=lambda pid: self._plugin_runtime.has_capability(
                pid, "identity.agentic_binding"
            ),
        )
        self._salience = SalienceBudgetScheduler(
            store=self._store.salience,
            rate_ms_per_s=profile.backfill_rate_ms_per_s,
            capacity_ms=profile.backfill_capacity_ms,
            max_retries=2,
        )
        self._latent_cause = None
        if (
            self._settings.latent_cause_max_causes is not None
            and self._backends.embedder is not None
        ):
            consolidation_plugin = BLCICMRConsolidationPlugin(
                max_causes=self._settings.latent_cause_max_causes,
                mode=self._settings.latent_cause_mode,
            )
            self._plugin_runtime.register_plugin(consolidation_plugin, replace=True)
            self._latent_cause = consolidation_plugin.create_index(
                dimension=self._backends.embedding_dimension
            )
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
            redact_biometrics_for_remote=self._settings.redact_biometrics_for_remote,
            latent_cause=self._latent_cause,
            latent_cause_page_budget=self._settings.latent_cause_page_budget,
            latent_cause_thread_chronologically=self._settings.latent_cause_thread_chronologically,
            zoom_fn=self._zoom_evidence_span_impl,
        )

        def _evict_invalidated_l0(sids: frozenset[str]) -> None:
            for sid in sids:
                self._unified_recall.evict_l0_entry(sid)

        self._claim_graph.set_invalidation_callback(_evict_invalidated_l0)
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
            latent_cause=self._latent_cause,
            run_plugin_on_span=lambda pid, sid, tier: self._run_plugin_on_span_impl(
                pid, sid, tier=tier, env_bucket="default"
            ),
            backfill_enabled=profile.backfill_rate_ms_per_s > 0.0,
            unknown_answer=UNKNOWN_ANSWER,
        )
        self._reconcile_index_and_start_backfill()

    def _reconcile_index_and_start_backfill(self) -> None:
        if self._latent_cause is not None:
            self._bridge._rebuild_latent_cause(self._store.embeddings.list_documents())
        if self._index is not None:
            raw_count = getattr(self._index, "doc_count", None)
            doc_count = raw_count() if callable(raw_count) else raw_count
            stored_count = self._store.embeddings.count()
            if stored_count == 0 and doc_count and doc_count > 0:
                self._index.rebuild(())
            elif stored_count > 0 and (doc_count == 0 or doc_count != stored_count):
                stored_docs = self._store.embeddings.list_documents()
                if stored_docs:
                    self._index.rebuild(stored_docs)
        self._backfill_stop = Event()
        self._backfill_thread: Thread | None = None
        if self._device_profile.backfill_rate_ms_per_s > 0.0:
            self._backfill_thread = Thread(
                target=self._idle_backfill_loop,
                name="sensemem-idle-backfill",
                daemon=True,
            )
            self._backfill_thread.start()

    def _idle_backfill_loop(self) -> None:
        while not self._backfill_stop.wait(0.5):
            try:
                self._lifecycle.require_open()
                if self._salience.pending_count() > 0:
                    self.step_backfill(max_steps=1, respect_budget=True)
            except StorageError:
                return
            except Exception:
                continue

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
        with self._salience.foreground():
            record = self._bridge.add(
                content,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                metadata=metadata,
                memory_type=memory_type,
                context=context,
                defer=defer,
            )
            return record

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
        with self._salience.foreground():
            records = self._bridge.add_many(
                contents,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                metadata=metadata,
                memory_type=memory_type,
                context=context,
                defer=defer,
            )
            for rec in records:
                if rec.content.strip():
                    self._unified_recall.record_l0_entry(rec.id, rec.content, score_hint=0.85)
            return records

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
        deadline_ms: float | None = None,
        max_tier: RecallTier = "L2",
    ) -> SearchResult:
        """Return ranked memories for a native or mixed-modal query."""
        with self._salience.foreground():
            return self._bridge.search(
                query,
                limit=limit,
                memory_type=memory_type,
                reference_at=reference_at,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                scope=scope,
                explain=explain,
                deadline_ms=deadline_ms,
                max_tier=max_tier,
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
        max_tier: RecallTier = "L2",
        deadline_ms: float | None = None,
    ) -> AnswerResult:
        """Answer a native or mixed-modal question only from retrieved memories."""
        with self._salience.foreground():
            return self._bridge.ask(
                question,
                limit=limit,
                memory_type=memory_type,
                reference_at=reference_at,
                scope=scope,
                answer_policy=answer_policy,
                writeback=writeback,
                progressive_zoom=progressive_zoom,
                max_tier=max_tier,
                deadline_ms=deadline_ms,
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
        max_tier: RecallTier = "L2",
        deadline_ms: float | None = None,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        """Answer as ask() does, yielding deltas while the model generates."""
        with self._salience.foreground():
            return (
                yield from self._bridge.ask_stream(
                    question,
                    limit=limit,
                    memory_type=memory_type,
                    reference_at=reference_at,
                    scope=scope,
                    answer_policy=answer_policy,
                    writeback=writeback,
                    progressive_zoom=progressive_zoom,
                    max_tier=max_tier,
                    deadline_ms=deadline_ms,
                )
            )

    def compile_context(
        self,
        query: ContentInput,
        *,
        limit: int = 24,
        consumer: ConsumerCapabilities | None = None,
        scope: RetrievalScope | None = None,
        max_tier: RecallTier = "L2",
        deadline_ms: float | None = None,
    ) -> CompiledContext:
        """Compile multi-axis memory recall into a Pareto-optimal CompiledContext IR."""
        with self._salience.foreground():
            return cast(
                CompiledContext,
                self._bridge.compile_context(
                    query,
                    limit=limit,
                    consumer=consumer,
                    scope=scope,
                    max_tier=max_tier,
                    deadline_ms=deadline_ms,
                ),
            )

    def scan_timeline(
        self,
        *,
        anchor_span_id: str | None = None,
        stream_id: str | None = None,
        window: int = 6,
    ) -> tuple[MemoryRecord, ...]:
        """Read-only chronological neighborhood scan around an anchor span."""
        return self._bridge.scan_timeline(
            anchor_span_id=anchor_span_id,
            stream_id=stream_id,
            window=window,
        )

    def inspect_raw(self, span_id: str) -> tuple[AssetRef, ...]:
        """Read-only raw immutable media asset lookup for a sealed span."""
        return self._bridge.inspect_raw(span_id)

    def _embed_unified_query(self, text: str) -> tuple[float, ...]:
        emb_plugins = self._plugin_runtime.plugins_by_role("embedding")
        if not emb_plugins:
            return ()
        manifest = emb_plugins[0]
        pid = manifest.plugin_id
        tier: TriggerTier = (
            "hot_path"
            if "hot_path" in manifest.trigger_tiers
            else next(iter(sorted(manifest.trigger_tiers)))
        )
        ok, vectors, res = self._plugin_runtime.invoke_embedding(
            pid,
            (ModelInput(text=text),),
            task=EmbedTask.QUERY.value,
            tier=tier,
        )
        if ok and vectors:
            return vectors[0]
        if not ok:
            plugin = self._plugin_runtime.get_plugin(pid)
            if isinstance(plugin, _ErrorCapturingPlugin):
                captured = plugin.pop_last_error()
                if captured is not None:
                    raise captured
            reason = "timeout" if res.error_code == "timeout" else "model_failed"
            raise ModelError("embedding plugin failed", reason=reason, stage="embed")
        return ()

    def _all_evidence_spans(self) -> tuple[EventSpan, ...]:
        limit = 10_000
        while True:
            spans = self._evidence_axis.list_spans(limit=limit)
            if len(spans) < limit:
                return spans
            limit *= 10

    @property
    def device_profile(self) -> DeviceProfileConfig:
        """Return the resolved hardware profile wired across kernel planes."""
        return self._device_profile

    def configure_channel_backpressure(
        self, stream_id: str, channel_id: str, policy: BackpressurePolicy
    ) -> None:
        """Configure per-channel backpressure policy on EvidenceAxis."""
        self._lifecycle.require_open()
        self._evidence_axis.configure_channel_backpressure(stream_id, channel_id, policy)

    def backpressure_stats(self) -> dict[str, int]:
        """Return dropped/spilled/pending write telemetry from EvidenceAxis."""
        self._lifecycle.require_open()
        return self._evidence_axis.backpressure_stats()

    def register_plugin(
        self,
        plugin: RuntimePlugin,
        *,
        enqueue_backfill: bool = True,
        replace: bool = False,
    ) -> PluginManifest:
        """Register one RuntimePlugin and optionally queue historical sealed spans for backfill."""
        self._lifecycle.require_open()
        pid = plugin.manifest.plugin_id
        effective_replace = replace or (pid in self._default_plugin_ids)
        if effective_replace and pid in self._default_plugin_ids:
            self._salience.drop_plugin(pid)
            self._default_plugin_ids.discard(pid)
        manifest = self._plugin_runtime.register_plugin(plugin, replace=effective_replace)
        self._apply_policy_plugin(plugin, manifest)
        if (
            enqueue_backfill
            and self._device_profile.backfill_rate_ms_per_s > 0.0
            and manifest.role == "stream"
            and (manifest.trigger_tiers & {"seal_time", "idle_backfill"})
        ):
            spans = self._all_evidence_spans()
            if spans:
                self._salience.enqueue_backfill(
                    [span.span_id for span in spans],
                    manifest.plugin_id,
                    manifest.version,
                )
        return manifest

    def attach_mcp_discovery(self, discovery: MCPCapabilityDiscovery | None) -> None:
        """Attach or clear automatic MCP plugin discovery for unknown incoming MIME types."""
        self._lifecycle.require_open()
        if discovery is not None and not isinstance(discovery, MCPCapabilityDiscovery):
            raise ValidationError("discovery must be an MCPCapabilityDiscovery instance or None")
        self._mcp_discovery = discovery

    def _maybe_discover_mcp_for_media(self, media_types: Sequence[str]) -> None:
        discovery = self._mcp_discovery
        if discovery is None or not media_types:
            return
        self.discover_mcp_plugins(
            discovery,
            media_types,
            enqueue_backfill=self._device_profile.backfill_rate_ms_per_s > 0.0,
        )

    def discover_mcp_plugins(
        self,
        discovery: MCPCapabilityDiscovery,
        media_types: Sequence[str],
        *,
        enqueue_backfill: bool = True,
    ) -> tuple[PluginManifest, ...]:
        """Discover and register MCPPluginAdapters covering unknown MIME types."""
        self._lifecycle.require_open()
        existing = tuple(
            item
            for m in self._plugin_runtime.plugins_by_role("stream")
            if isinstance((item := self._plugin_runtime.get_plugin(m.plugin_id)), OmniPlugin)
        )
        discovered = discovery.discover_for_media_types(media_types, existing)
        manifests: list[PluginManifest] = []
        for adapter in discovered:
            manifests.append(self.register_plugin(adapter, enqueue_backfill=enqueue_backfill))
        return tuple(manifests)

    def register_read_policy(
        self, plugin: ReadPolicyPlugin, *, replace: bool = False
    ) -> PluginManifest:
        """Register one ReadPolicyPlugin under PluginRuntime timeout and breaker isolation."""
        self._lifecycle.require_open()
        return self._plugin_runtime.register_plugin(plugin, replace=replace)

    def _delete_embeddings_for_report(
        self,
        report: RevocationReport,
        *,
        root_plugin_id: str | None = None,
        root_plugin_version: str | None = None,
    ) -> None:
        deleted_ids: list[str] = []
        if root_plugin_id is not None:
            deleted_ids.extend(
                self._store.embeddings.delete_for_plugin_derived_views(
                    root_plugin_id, plugin_version=root_plugin_version
                )
            )
        affected_claim_ids = (
            *report.revoked_claim_ids,
            *report.retracted_claim_ids,
        )
        if affected_claim_ids:
            affected = self._claim_graph.get_claims_by_ids(affected_claim_ids)
            span_plugins = list(
                {
                    (claim.subject_id, claim.plugin_id)
                    for claim in affected
                    if claim.kind == "derived_view" and claim.subject_id
                }
            )
            if span_plugins:
                deleted_ids.extend(self._store.embeddings.delete_for_span_plugins(span_plugins))
        unique_deleted = tuple(dict.fromkeys(deleted_ids))
        if unique_deleted and self._index is not None:
            self._index.delete(unique_deleted)
        if unique_deleted and self._latent_cause is not None:
            self._latent_cause.remove(unique_deleted)

    @staticmethod
    def _candidate_spans_from_claims(claims: Sequence[ClaimView]) -> list[str]:
        candidate_spans: set[str] = set()
        for claim in claims:
            if claim.subject_id:
                candidate_spans.add(claim.subject_id)
            for ref in claim.evidence_refs:
                if ref.startswith("span:"):
                    candidate_spans.add(ref[5:])
                elif ":" in ref:
                    candidate_spans.add(ref.split(":", 1)[0])
                else:
                    candidate_spans.add(ref)
        return sorted(candidate_spans)

    def _sync_revoked_spans_to_indexes(self, report: RevocationReport) -> None:
        affected_ids = set(report.revoked_claim_ids) | set(report.retracted_claim_ids)
        if not affected_ids or (self._latent_cause is None and self._index is None):
            return
        claims = self._claim_graph.get_claims_by_ids(sorted(affected_ids))
        for sid in self._candidate_spans_from_claims(claims):
            span_claims = self._claim_graph.query_claims(subject_id=sid)
            if span_claims and any(c.status == "active" for c in span_claims):
                continue
            emb_ids = self._store.embeddings.list_embedding_ids(sid)
            if not emb_ids:
                continue
            self._unified_recall.evict_l0_entry(sid)
            if self._latent_cause is not None:
                self._latent_cause.remove(emb_ids)
            if self._index is not None:
                self._index.delete(tuple(dict.fromkeys([sid, *emb_ids])))

    def _revoke_plugin_claims_and_views(
        self,
        plugin_id: str,
        *,
        plugin_version: str | None = None,
        reason: str = "plugin_unloaded",
    ) -> RevocationReport:
        live_plugin = self._plugin_runtime.get_plugin(plugin_id)
        if isinstance(live_plugin, _PlanInvalidatingPlugin):
            live_plugin.invalidate_cached_plan()
        report = self._claim_graph.revoke_plugin(
            plugin_id, plugin_version=plugin_version, reason=reason
        )
        self._delete_embeddings_for_report(
            report, root_plugin_id=plugin_id, root_plugin_version=plugin_version
        )
        self._sync_revoked_spans_to_indexes(report)
        return report

    def unregister_plugin(self, plugin_id: str, *, revoke_claims: bool = False) -> bool:
        """Unregister one plugin, drop pending backfill, and optionally revoke its claims."""
        self._lifecycle.require_open()
        self._default_plugin_ids.discard(plugin_id)
        live_plugin = self._plugin_runtime.get_plugin(plugin_id)
        removed_policy_kind = (
            live_plugin.manifest.policy_kind
            if live_plugin is not None and live_plugin.manifest.role == "policy"
            else None
        )
        if isinstance(live_plugin, _PlanInvalidatingPlugin):
            live_plugin.invalidate_cached_plan()
        removed = self._plugin_runtime.unregister_plugin(plugin_id)
        if removed:
            self._salience.drop_plugin(plugin_id)
            if removed_policy_kind == "consolidation":
                fallback = self._plugin_runtime.active_policy("consolidation")
                if fallback is not None:
                    self._apply_policy_plugin(fallback, fallback.manifest)
                else:
                    self._latent_cause = None
                    self._unified_recall._latent_cause = None
                    self._bridge._latent_cause = None
            if revoke_claims:
                self._revoke_plugin_claims_and_views(plugin_id, reason="plugin_unloaded")
            else:
                skill_plans = self._claim_graph.query_claims(
                    kind="skill_plan", plugin_id=plugin_id, status="active"
                )
                if skill_plans:
                    self._claim_graph.retire_claims(
                        [c.claim_id for c in skill_plans], reason="plugin_unloaded"
                    )
        return removed

    def list_plugins(self) -> tuple[PluginManifest, ...]:
        """List manifests of all plugins currently registered on this instance."""
        self._lifecycle.require_open()
        return self._plugin_runtime.list_plugins()

    def active_policy(self, policy_kind: PolicyKind) -> PolicyPlugin | None:
        """Return the active PolicyPlugin for policy_kind, if registered."""
        self._lifecycle.require_open()
        return self._plugin_runtime.active_policy(policy_kind)

    def tool_projector(self, *, progressive_disclosure_threshold: int = 12) -> PluginToolProjector:
        """Return a PluginToolProjector over this instance's PluginRuntime."""
        self._lifecycle.require_open()
        return PluginToolProjector(
            self._plugin_runtime,
            progressive_disclosure_threshold=progressive_disclosure_threshold,
        )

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
        *,
        plugin_id: str | None = None,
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

        window_start_ns = max(0, span.mono_start_ns - 30_000_000_000)
        for claim in self._store.claim_graph.fetch_claims_by_predicate_window(
            ("speech_transcript",),
            mono_from_ns=window_start_ns,
            mono_until_ns=span.mono_end_ns,
            status="active",
        ):
            claim_end = (
                claim.valid_from_ns if claim.valid_until_ns is None else claim.valid_until_ns
            )
            if claim_end >= window_start_ns and claim.valid_from_ns <= span.mono_end_ns:
                by_id[claim.claim_id] = claim

        if plugin_id is not None:
            for claim in self._claim_graph.query_claims(
                kind="skill_plan", subject_id=plugin_id, plugin_id=plugin_id, status="active"
            ):
                by_id[claim.claim_id] = claim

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

    @staticmethod
    def _extract_entity_targets(claim: ClaimView) -> tuple[str, ...]:
        if not isinstance(claim.object_value, Mapping):
            return ()
        targets: list[str] = []
        for key in ("same_as", "target_id", "entity_id", "target", "object_id", "id"):
            target = claim.object_value.get(key)
            if isinstance(target, str) and target.strip():
                targets.append(target.strip())
        return tuple(targets)

    def _add_identity_and_label_priors(
        self,
        *,
        span: EventSpan,
        subject_candidates: set[str],
        all_span_refs: set[str],
        span_entities: set[str],
        by_id: dict[str, ClaimView],
    ) -> None:
        link_preds = {"same_as", "observed_as"}
        window_start_ns = max(0, span.mono_start_ns - 30_000_000_000)
        for claim in self._store.claim_graph.list_active_identity_claims():
            relates = self._claim_relates_to_span(
                claim,
                span_id=span.span_id,
                subject_candidates=subject_candidates,
                all_span_refs=all_span_refs,
            )
            overlaps = claim.valid_from_ns <= span.mono_end_ns and (
                claim.valid_until_ns is None or claim.valid_until_ns >= window_start_ns
            )
            is_atomic = claim.kind == "identity_binding" and claim.predicate not in link_preds
            if is_atomic and not (relates or overlaps):
                continue
            by_id[claim.claim_id] = claim
            span_entities.add(claim.subject_id)
            if not is_atomic:
                span_entities.update(self._extract_entity_targets(claim))

        for claim in self._store.claim_graph.list_active_candidate_links(
            sorted(span_entities | {span.span_id})
        ):
            by_id[claim.claim_id] = claim
            span_entities.add(claim.subject_id)
            span_entities.update(self._extract_entity_targets(claim))

        for claim in self._claim_graph.query_claims(kind="entity_label", status="active"):
            by_id[claim.claim_id] = claim

        if not span_entities:
            return
        entity_preds = {
            "label",
            "name",
            "same_as",
            "observed_as",
            "candidate_same_as",
            "candidate_link",
        }
        for claim in self._store.claim_graph.fetch_claims_for_subjects(
            sorted(span_entities), status="active"
        ):
            if (
                claim.kind in {"entity_label", "identity_binding", "candidate_link"}
                or claim.predicate in entity_preds
                or self._claim_relates_to_span(
                    claim,
                    span_id=span.span_id,
                    subject_candidates=subject_candidates,
                    all_span_refs=all_span_refs,
                )
            ):
                by_id[claim.claim_id] = claim

    def _latest_prior_place_claim(self, span_id: str, mono_start_ns: int) -> ClaimView | None:
        return self._claim_graph.fetch_latest_prior_place_claim(span_id, mono_start_ns)

    def _index_derived_views_for_span(
        self,
        span: EventSpan,
        views: Sequence[PluginDerivedView],
        *,
        plugin_id: str,
        tier: TriggerTier,
    ) -> None:
        if (
            not views
            or self._index is None
            or self._backends.embedder is None
            or Modality.TEXT not in self._backends.capabilities.embedding
        ):
            return
        texts = [clean for view in views if (clean := view.text.strip())]
        if not texts:
            return
        emb_plugins = self._plugin_runtime.plugins_by_role("embedding")
        if emb_plugins:
            emb_manifest = emb_plugins[0]
            emb_plugin_id = emb_manifest.plugin_id
            emb_tier: TriggerTier = (
                tier
                if tier in emb_manifest.trigger_tiers
                else next(iter(sorted(emb_manifest.trigger_tiers)))
            )
        else:
            emb_plugin_id = EMBEDDING_PLUGIN_ID
            emb_tier = tier
        ok, vectors, _res = self._plugin_runtime.invoke_embedding(
            emb_plugin_id,
            [ModelInput(text=text) for text in texts],
            task=EmbedTask.DOCUMENT.value,
            tier=emb_tier,
        )
        if not ok or vectors is None or len(vectors) != len(texts):
            return
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        created_at = epoch + timedelta(microseconds=span.wall_start_ns // 1_000)
        occurred_end_dt = epoch + timedelta(microseconds=span.wall_end_ns // 1_000)
        occurred_end = occurred_end_dt if occurred_end_dt > created_at else None
        meta_json = json.dumps({"plugin_id": plugin_id})
        docs = [
            IndexDocument(
                embedding=StoredEmbedding(
                    embedding_id=f"{span.span_id}:dv:{plugin_id}:{idx}",
                    memory_id=span.span_id,
                    values=tuple(float(v) for v in vec),
                    model_id=self._backends.embedding_model,
                    space_id=self._backends.space_id,
                    task=EmbedTask.DOCUMENT.value,
                    created_at=created_at,
                ),
                content=text,
                metadata_json=meta_json,
                memory_type="episodic",
                occurred_at=created_at,
                occurred_end=occurred_end,
                place_id=None,
            )
            for idx, (text, vec) in enumerate(zip(texts, vectors, strict=True))
        ]
        self._store.embeddings.upsert(docs)
        self._index.upsert(docs)
        self._bridge._stream_docs_to_latent_cause(docs)

    def _record_span_surprise(self, span_id: str, raw_surprise: float | None) -> None:
        if raw_surprise is None:
            return
        signal = max(0.0, float(raw_surprise))
        existing_salience = self._salience.get_salience(span_id)
        if existing_salience is None or existing_salience.initial_surprise == 0.0:
            pinned = False if existing_salience is None else existing_salience.pinned
            self._salience.record_span_salience(span_id, signal, pinned=pinned)
        elif signal > 0.0:
            self._salience.boost_salience(span_id, signal)

    @staticmethod
    def _partition_span_drafts(
        span: EventSpan,
        claims: Sequence[ClaimDraft],
        derived_views: Sequence[PluginDerivedView],
    ) -> tuple[builtins.list[ClaimDraft], builtins.list[ClaimDraft], builtins.list[str]]:
        normal_drafts: builtins.list[ClaimDraft] = []
        contradiction_drafts: builtins.list[ClaimDraft] = []
        supersede_targets: builtins.list[str] = []
        seen_targets: set[str] = set()
        for draft in claims:
            raw_targets = (
                draft.object_value.get("supersedes_claim_ids")
                if isinstance(draft.object_value, Mapping)
                else None
            )
            if (
                isinstance(raw_targets, Sequence)
                and not isinstance(raw_targets, str | bytes | bytearray)
                and len(raw_targets) > 0
            ):
                contradiction_drafts.append(draft)
                for target in raw_targets:
                    if isinstance(target, str) and target not in seen_targets:
                        seen_targets.add(target)
                        supersede_targets.append(target)
            else:
                normal_drafts.append(draft)
        shared_deps = tuple(
            dict.fromkeys(dep for draft in normal_drafts for dep in draft.depends_on)
        )
        for view in derived_views:
            refs = view.evidence_refs if view.evidence_refs else (span.span_id,)
            normal_drafts.append(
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
                    depends_on=shared_deps,
                )
            )
        return normal_drafts, contradiction_drafts, supersede_targets

    def _resolve_existing_claims_for_plugin(
        self,
        span: EventSpan,
        slices: Mapping[str, ChannelSlice],
        plugin_id: str,
        preloaded_base_claims: Mapping[str, ClaimView] | None,
    ) -> tuple[ClaimView, ...]:
        if preloaded_base_claims is None:
            return self._scoped_existing_claims_for_span(span, slices, plugin_id=plugin_id)
        merged_claims = dict(preloaded_base_claims)
        for claim in self._claim_graph.query_claims(
            kind="skill_plan", subject_id=plugin_id, plugin_id=plugin_id, status="active"
        ):
            merged_claims[claim.claim_id] = claim
        return tuple(
            sorted(
                merged_claims.values(),
                key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id),
            )
        )

    def _run_plugin_on_span_impl(
        self,
        plugin_id: str,
        span_id: str,
        *,
        tier: TriggerTier,
        env_bucket: str,
        preloaded_slices: Mapping[str, ChannelSlice] | None = None,
        preloaded_span: EventSpan | None = None,
        preloaded_base_claims: Mapping[str, ClaimView] | None = None,
    ) -> PluginExecutionResult:
        span = (
            preloaded_span if preloaded_span is not None else self._evidence_axis.get_span(span_id)
        )
        if span is None:
            raise ValidationError(f"unknown event span: {span_id}")
        slices = (
            dict(preloaded_slices)
            if preloaded_slices is not None
            else self._evidence_axis.load_window(
                span.stream_id, span.mono_start_ns, span.mono_end_ns
            )
        )
        existing = self._resolve_existing_claims_for_plugin(
            span, slices, plugin_id, preloaded_base_claims
        )
        plugin_input = PluginInput(
            span_id=span.span_id,
            mono_window_ns=(span.mono_start_ns, span.mono_end_ns),
            wall_window_ns=(span.wall_start_ns, span.wall_end_ns),
            channel_slices=slices,
            env_bucket=env_bucket,
            existing_claims=existing,
        )
        result = self._plugin_runtime.invoke(plugin_id, tier, plugin_input)
        if not result.ok or result.output is None:
            return result

        self._record_span_surprise(span.span_id, result.output.surprise_signal)
        normal_drafts, contradiction_drafts, supersede_targets = self._partition_span_drafts(
            span, result.output.claims, result.output.derived_views
        )
        if supersede_targets:
            active_by_id = {c.claim_id: c for c in existing if c.status == "active"}
            for target_id in supersede_targets:
                target = active_by_id.get(target_id)
                if target is None or (
                    target.plugin_id != result.plugin_id
                    and target.kind not in {"identity_binding", "candidate_link", "entity_label"}
                ):
                    raise ValidationError(
                        f"plugin {result.plugin_id} cannot supersede claim {target_id!r}"
                    )
        committed = False
        if normal_drafts:
            self._claim_graph.append_claims(result.plugin_id, result.version, normal_drafts)
            committed = True
        if supersede_targets or contradiction_drafts:
            self._claim_graph.inject_counter_evidence(
                result.plugin_id,
                tuple(supersede_targets),
                contradiction_drafts,
                plugin_version=result.version,
                reason="contradiction_supersede",
            )
            committed = True
        if result.output.derived_views:
            self._index_derived_views_for_span(
                span, result.output.derived_views, plugin_id=result.plugin_id, tier=tier
            )
        if committed:
            self._evidence_axis.mark_span_consolidated(span.span_id)
        return result

    def step_backfill(self, *, max_steps: int = 10, respect_budget: bool = True) -> BackfillReport:
        """Run bounded priority backfill tasks for historical spans under foreground preemption."""
        with self._lifecycle.operation(model_work=True):

            def _execute(span_id: str, plugin_id: str, _plugin_version: str) -> bool:
                if plugin_id == EMBEDDING_PLUGIN_ID:
                    return self._bridge.backfill_span_embedding(span_id)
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
                if res.ok and res.output is not None and not res.output.is_empty:
                    self._index_span_l0(span_id, 0.5)
                return res.ok

            return self._salience.step_backfill(
                _execute, max_steps=max_steps, respect_budget=respect_budget
            )

    def _zoom_evidence_span_impl(
        self,
        span_id: str,
        *,
        plugin_ids: Sequence[str] | None = None,
    ) -> tuple[PluginExecutionResult, ...]:
        span = self._evidence_axis.get_span(span_id)
        if span is None:
            return ()
        slices = self._evidence_axis.load_window(
            span.stream_id, span.mono_start_ns, span.mono_end_ns
        )
        media_types = frozenset(sl.media_type for sl in slices.values())
        if plugin_ids is not None:
            target_ids = tuple(plugin_ids)
            results = tuple(
                self._run_plugin_on_span_impl(
                    pid, span_id, tier="lazy_read_time", env_bucket="default"
                )
                for pid in target_ids
            )
        else:
            waves = self._plugin_runtime.execution_waves(
                "lazy_read_time", media_types, role="stream"
            )
            collected: list[PluginExecutionResult] = []
            for wave in waves:
                if len(wave) == 1:
                    collected.append(
                        self._run_plugin_on_span_impl(
                            wave[0].plugin_id,
                            span_id,
                            tier="lazy_read_time",
                            env_bucket="default",
                        )
                    )
                else:
                    collected.extend(
                        run_wave_tasks(
                            wave,
                            lambda m: self._run_plugin_on_span_impl(
                                m.plugin_id,
                                span_id,
                                tier="lazy_read_time",
                                env_bucket="default",
                            ),
                            max_workers=self._device_profile.max_concurrency,
                        )
                    )
            results = tuple(collected)
        if any(r.ok and r.output is not None and not r.output.is_empty for r in results):
            self._index_span_l0(span_id, 0.6)
        self._salience.record_access(span_id)
        return results

    def zoom_evidence_span(
        self,
        span_id: str,
        *,
        plugin_ids: Sequence[str] | None = None,
    ) -> tuple[PluginExecutionResult, ...]:
        """Run eligible lazy_read_time stream plugins on an EventSpan in DAG waves."""
        with self._lifecycle.operation(model_work=True), self._salience.foreground():
            return self._zoom_evidence_span_impl(span_id, plugin_ids=plugin_ids)

    def boost_span_salience(
        self,
        span_id: str,
        delta: float,
        *,
        related_span_ids: Sequence[str] = (),
        decay: float = 0.5,
    ) -> SalienceSnapshot:
        """Retroactively boost salience on an EventSpan using linked spans or STC lookback."""
        with self._lifecycle.operation():
            if related_span_ids:
                return self._salience.boost_salience(
                    span_id, delta, related_span_ids=related_span_ids, decay=decay
                )
            anchor = self._evidence_axis.get_span(span_id)
            if anchor is None:
                return self._salience.boost_salience(span_id, delta, decay=decay)
            neighbors = [
                (s.span_id, s.wall_start_ns)
                for s in self._evidence_axis.list_spans(limit=256)
                if s.span_id != span_id
            ]
            if not neighbors:
                return self._salience.boost_salience(span_id, delta, decay=decay)
            updated = self._salience.propagate_synaptic_capture(
                span_id,
                delta,
                candidate_spans=neighbors,
                anchor_time_ns=anchor.wall_start_ns,
            )
            for snap in updated:
                if snap.span_id == span_id:
                    return snap
            return self._salience.boost_salience(span_id, delta, decay=decay)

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
            return self._revoke_plugin_claims_and_views(
                plugin_id, plugin_version=plugin_version, reason=reason
            )

    def append_claims(
        self,
        plugin_id: str,
        plugin_version: str,
        drafts: Sequence[ClaimDraft],
        *,
        known_at_ns: int | None = None,
    ) -> tuple[ClaimView, ...]:
        """Append validated claims directly through ClaimGraph (public SDK boundary)."""
        with self._lifecycle.operation():
            return self._claim_graph.append_claims(
                plugin_id, plugin_version, drafts, known_at_ns=known_at_ns
            )

    def inject_counter_evidence(
        self,
        source_id: str,
        target_claim_ids: Sequence[str],
        replacement_drafts: Sequence[ClaimDraft] = (),
        *,
        reason: str = "counter_evidence",
        trusted_authority: bool = True,
    ) -> RevocationReport:
        """Contest target claims, propagate dependency closure, and optionally replace them."""
        with self._lifecycle.operation():
            report = self._claim_graph.inject_counter_evidence(
                source_id,
                target_claim_ids,
                replacement_drafts,
                reason=reason,
                trusted_authority=trusted_authority,
            )
            self._delete_embeddings_for_report(report)
            self._sync_revoked_spans_to_indexes(report)
            return report

    def get_claims_by_ids(self, claim_ids: Sequence[str]) -> tuple[ClaimView, ...]:
        """Fetch claims directly by primary key without scanning the claims table."""
        with self._lifecycle.operation():
            return self._claim_graph.get_claims_by_ids(claim_ids)

    def query_bitemporal(
        self,
        *,
        mode: TemporalQueryMode = "current",
        subject_id: str | None = None,
        predicate: str | None = None,
        kind: str | None = None,
        valid_at_ns: int | None = None,
        known_at_ns: int | None = None,
        span_id: str | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query claims using one of the 5 PC-DBTM bitemporal operators."""
        with self._lifecycle.operation():
            return self._claim_graph.query_bitemporal(
                mode=mode,
                subject_id=subject_id,
                predicate=predicate,
                kind=kind,
                valid_at_ns=valid_at_ns,
                known_at_ns=known_at_ns,
                span_id=span_id,
            )

    def query_claims(
        self,
        *,
        kind: str | None = None,
        subject_id: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
        span_id: str | None = None,
        since_epoch: int | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query provenanced claims in ClaimGraph."""
        with self._lifecycle.operation():
            return self._claim_graph.query_claims(
                kind=kind,
                subject_id=subject_id,
                plugin_id=plugin_id,
                status=status,
                span_id=span_id,
                since_epoch=since_epoch,
            )

    def claim_view(self, subject_id: str, predicate: str) -> object | None:
        """Return the active materialized ClaimGraph value for `(subject_id, predicate)`."""
        with self._lifecycle.operation():
            return self._claim_graph.view(subject_id, predicate)

    def claim_views_for_key(
        self, subject_id: str, predicate: str, *, include_history: bool = False
    ) -> tuple[ClaimView, ...]:
        """Return active (or historical) ClaimGraph claims for `(subject_id, predicate)`."""
        with self._lifecycle.operation():
            claims = self._claim_graph.query_claims(subject_id=subject_id)
            matched = [c for c in claims if c.predicate == predicate]
            if not include_history:
                matched = [c for c in matched if c.status in {"active", "pending_confirmation"}]
            return tuple(matched)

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
        include_history: bool = False,
        valid_at_ns: int | None = None,
    ) -> tuple[RecallHit, ...]:
        """Execute 4-axis spatiotemporal/semantic/entity recall over ClaimGraph."""
        with self._lifecycle.operation():
            return self._claim_graph.recall(
                query,
                span_embeddings=span_embeddings,
                span_texts=span_texts,
                include_history=include_history or query.include_history,
                valid_at_ns=query.valid_at_ns if valid_at_ns is None else valid_at_ns,
            )

    def search_context(
        self,
        query: AssociativeQuery,
        *,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> tuple[RecallHit, ...]:
        """Run unified 4-axis, FTS5, dense ANN, salience, and ReadPolicyPlugin recall."""
        with self._lifecycle.operation(model_work=True), self._salience.foreground():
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
        with self._lifecycle.operation(model_work=True), self._salience.foreground():
            return self._unified_recall.ask(
                question,
                query=query,
                query_embedding=query_embedding,
                read_policy_id=read_policy_id,
            )

    def _observe_span_cutter(
        self, frame: StreamFrame, max_surprise: float | None, *, auto_seal: bool
    ) -> tuple[int, int] | None:
        effective_surprise = max_surprise
        if effective_surprise is not None:
            ok_g, shaking, _ = self._plugin_runtime.invoke_policy(
                "span_cutter",
                lambda p: p.is_gyro_shaking(frame.stream_id),  # type: ignore[attr-defined]
                tier="hot_path",
                method_name="is_gyro_shaking",
                args=(frame.stream_id,),
                validator=lambda v: bool(v),
            )
            if ok_g and shaking:
                effective_surprise = None
        if not (auto_seal and self._settings.auto_span_segmentation):
            return None
        ok_c, cut_res, _ = self._plugin_runtime.invoke_policy(
            "span_cutter",
            lambda p: p.observe(frame, surprise_signal=effective_surprise),  # type: ignore[attr-defined]
            tier="hot_path",
            method_name="observe",
            args=(frame,),
            kwargs={"surprise_signal": effective_surprise},
        )
        if (
            ok_c
            and isinstance(cut_res, tuple)
            and len(cut_res) == 2
            and isinstance(cut_res[0], int)
            and isinstance(cut_res[1], int)
        ):
            return (cut_res[0], cut_res[1])
        return None

    def ingest_frame(self, frame: StreamFrame, *, auto_seal: bool = True) -> None:
        """Ingest one dual-clock StreamFrame, run hot_path plugins, and optionally auto-seal."""
        cut: tuple[int, int] | None = None
        max_surprise: float | None = None
        with self._lifecycle.operation(), self._salience.foreground():
            self._maybe_discover_mcp_for_media((frame.media_type,))
            self._evidence_axis.ingest(frame)
            hot_waves = self._plugin_runtime.execution_waves(
                "hot_path", frozenset({frame.media_type}), role="stream"
            )
            if hot_waves:
                end_ns = frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns
                transient_slice = ChannelSlice(
                    channel_id=frame.channel_id,
                    media_type=frame.media_type,
                    mono_start_ns=frame.mono_ns,
                    mono_end_ns=end_ns,
                    wall_start_ns=frame.wall_utc_ns,
                    wall_end_ns=frame.wall_utc_ns,
                    blob_ids=(),
                    sample_count=frame.sample_count,
                    axis_count=frame.axis_count,
                    samples_bytes=frame.payload if frame.sample_count > 0 else b"",
                    rollup=frame.metadata,
                )
                hot_input = PluginInput(
                    span_id=f"hot:{frame.stream_id}:{frame.mono_ns}",
                    mono_window_ns=(frame.mono_ns, end_ns),
                    wall_window_ns=(frame.wall_utc_ns, frame.wall_utc_ns),
                    channel_slices={frame.channel_id: transient_slice},
                    env_bucket="hot_path",
                    existing_claims=(),
                )
                for wave in hot_waves:
                    if len(wave) >= 2:
                        wave_results = run_wave_tasks(
                            wave,
                            lambda manifest: self._plugin_runtime.invoke(
                                manifest.plugin_id, "hot_path", hot_input
                            ),
                            max_workers=self._device_profile.max_concurrency,
                        )
                    else:
                        wave_results = tuple(
                            self._plugin_runtime.invoke(manifest.plugin_id, "hot_path", hot_input)
                            for manifest in wave
                        )
                    for res in wave_results:
                        if (
                            res.ok
                            and res.output is not None
                            and res.output.surprise_signal is not None
                        ):
                            sig = max(0.0, float(res.output.surprise_signal))
                            max_surprise = sig if max_surprise is None else max(max_surprise, sig)
            cut = self._observe_span_cutter(frame, max_surprise, auto_seal=auto_seal)
        if cut is not None:
            with self._salience.foreground():
                has_seal_plugins = bool(
                    self._plugin_runtime.execution_waves(
                        "seal_time", frozenset({frame.media_type}), role="stream"
                    )
                )
                self.seal_evidence_span(
                    frame.stream_id,
                    cut[0],
                    cut[1],
                    initial_surprise=0.0 if max_surprise is None else max_surprise,
                    run_plugins=has_seal_plugins,
                )

    def flush_evidence(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> EvidenceFlushReport:
        """Flush buffered EvidenceAxis frames to SQLite WAL and return durable watermarks."""
        with self._lifecycle.operation():
            return self._evidence_axis.flush(stream_id, before_mono_ns=before_mono_ns)

    @staticmethod
    def _filter_eligible_wave(
        wave: Sequence[PluginManifest], failed_caps: set[str]
    ) -> tuple[PluginManifest, ...]:
        eligible: list[PluginManifest] = []
        for manifest in wave:
            if manifest.depends_on_capabilities & failed_caps:
                failed_caps.update(manifest.capabilities)
            else:
                eligible.append(manifest)
        return tuple(eligible)

    def _run_seal_waves(
        self,
        span: EventSpan,
        slices: Mapping[str, ChannelSlice],
        media_types: frozenset[str],
    ) -> set[str]:
        waves = self._plugin_runtime.execution_waves("seal_time", media_types, role="stream")
        executed_seal_ids: set[str] = set()
        if not waves:
            return executed_seal_ids
        base_claims = {
            c.claim_id: c
            for c in self._scoped_existing_claims_for_span(span, slices, plugin_id=None)
        }
        failed_caps: set[str] = set()
        for wave in waves:
            eligible = self._filter_eligible_wave(wave, failed_caps)
            if not eligible:
                continue
            snapshot = base_claims

            def _run_manifest(
                manifest: PluginManifest,
                claims_snap: Mapping[str, ClaimView] = snapshot,
            ) -> PluginExecutionResult:
                return self._run_plugin_on_span_impl(
                    manifest.plugin_id,
                    span.span_id,
                    tier="seal_time",
                    env_bucket="default",
                    preloaded_slices=slices,
                    preloaded_span=span,
                    preloaded_base_claims=claims_snap,
                )

            if len(eligible) >= 2:
                wave_res = run_wave_tasks(
                    eligible,
                    _run_manifest,
                    max_workers=self._device_profile.max_concurrency,
                )
            else:
                wave_res = tuple(_run_manifest(manifest) for manifest in eligible)
            for manifest, res in zip(eligible, wave_res, strict=True):
                if not res.ok:
                    failed_caps.update(manifest.capabilities)
            executed_seal_ids.update(m.plugin_id for m in eligible)
            if any(r.ok and r.output and r.output.claims for r in wave_res):
                base_claims = {
                    c.claim_id: c
                    for c in self._scoped_existing_claims_for_span(span, slices, plugin_id=None)
                }
        return executed_seal_ids

    def seal_evidence_span(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        span_id: str | None = None,
        initial_surprise: float | None = None,
        run_plugins: bool = False,
    ) -> EventSpan:
        """Seal an immutable EventSpan, record salience, and optionally run seal_time DAG waves."""
        with self._lifecycle.operation(model_work=run_plugins), self._salience.foreground():
            span = self._evidence_axis.seal_span(
                stream_id, mono_start_ns, mono_end_ns, span_id=span_id
            )
            effective_surprise = 0.0 if initial_surprise is None else float(initial_surprise)
            self._salience.record_span_salience(span.span_id, effective_surprise)
            executed_seal_ids: set[str] = set()
            slices = self._evidence_axis.load_window(
                span.stream_id, span.mono_start_ns, span.mono_end_ns
            )
            media_types = frozenset(sl.media_type for sl in slices.values())
            if run_plugins:
                self._maybe_discover_mcp_for_media(tuple(media_types))
                executed_seal_ids = self._run_seal_waves(span, slices, media_types)
            if self._device_profile.backfill_rate_ms_per_s > 0.0:
                for manifest in self._plugin_runtime.plugins_for(
                    "idle_backfill", media_types, role="stream"
                ):
                    if manifest.plugin_id in executed_seal_ids:
                        continue
                    breaker = self._plugin_runtime.breaker_snapshot(manifest.plugin_id)
                    ewma_ms = 10.0 if breaker is None else max(0.0, breaker.latency_ewma_ms)
                    self._salience.enqueue_backfill(
                        (span.span_id,),
                        manifest.plugin_id,
                        manifest.version,
                        cost_units=manifest.cost_units,
                        ewma_ms=ewma_ms,
                    )
            self._index_span_l0(span.span_id, effective_surprise)
            if run_plugins:
                updated = self._evidence_axis.get_span(span.span_id)
                if updated is not None:
                    return updated
            return span

    def _index_span_l0(self, span_id: str, initial_surprise: float) -> None:
        span_claims = self._claim_graph.query_claims(span_id=span_id, status="active")
        summary_parts: list[str] = []
        entity_ids: list[str] = []
        for claim in span_claims:
            if claim.predicate in {"speech_transcript", "ocr_text", "visual_description"}:
                val = claim.object_value
                text_val = (
                    str(val.get("text", "")).strip()
                    if isinstance(val, Mapping)
                    else str(val).strip()
                )
                if text_val:
                    summary_parts.append(text_val)
            elif claim.kind == "identity_binding" and claim.predicate not in {
                "same_as",
                "observed_as",
                "candidate_link",
                "candidate_same_as",
            }:
                entity_ids.append(claim.subject_id)
        if summary_parts or entity_ids:
            dedup_entities = tuple(dict.fromkeys(entity_ids))
            self._unified_recall.record_l0_entry(
                span_id,
                " ".join(summary_parts[:3]) or f"entities: {', '.join(dedup_entities)}",
                entity_ids=dedup_entities,
                score_hint=min(1.0, max(0.3, initial_surprise)),
            )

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
        """What this composition supports, including dynamically registered plugin capabilities."""
        dynamic = frozenset(
            cap for manifest in self._plugin_runtime.list_plugins() for cap in manifest.capabilities
        )
        return replace(self._backends.capabilities, dynamic_capabilities=dynamic)

    def get(self, memory_id: str) -> MemoryRecord:
        """Return one memory or raise MemoryNotFoundError."""
        with self._salience.foreground():
            return self._bridge.get(memory_id)

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        """Read and verify original media belonging to a retained memory."""
        return self._bridge.read_asset(memory_id, asset_id)

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        """List newest memories with an opaque stable keyset cursor."""
        with self._salience.foreground():
            return self._bridge.list(limit=limit, cursor=cursor)

    def delete(self, memory_id: str) -> bool:
        """Delete one memory and remove its embeddings and active claims."""
        with self._salience.foreground():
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
            backfill_stop = getattr(self, "_backfill_stop", None)
            if backfill_stop is not None:
                backfill_stop.set()
            backfill_thread = getattr(self, "_backfill_thread", None)
            if backfill_thread is not None and backfill_thread.is_alive():
                backfill_thread.join(timeout=2.0)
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
