"""Async facade over one open synchronous Memory, running each call in a worker thread."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping, Sequence
from datetime import datetime
from pathlib import Path

from opentelemetry.trace import Tracer

from sensemem.builtin_plugins import MCPCapabilityDiscovery
from sensemem.capabilities import MemoryCapabilities
from sensemem.configuration import MemorySpec, PluginFactory
from sensemem.content import AssetRef, Blob, ContentInput
from sensemem.exceptions import ValidationError
from sensemem.kernel.context_ir import CompiledContext, ConsumerCapabilities
from sensemem.kernel.tool_projector import PluginToolProjector
from sensemem.memory import Memory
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
    DeviceProfileConfig,
    EventSpan,
    EvidenceFlushReport,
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
    StreamFrame,
    TemporalQueryMode,
    TriggerTier,
)
from sensemem.plugins import MemoryPlugins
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
)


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
        defer: bool = False,
    ) -> MemoryRecord:
        return await self._memory._execution.run_in_worker(
            self._memory.add,
            content,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
            defer=defer,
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
        defer: bool = False,
    ) -> tuple[MemoryRecord, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.add_many,
            contents,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
            defer=defer,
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
        deadline_ms: float | None = None,
        max_tier: RecallTier = "L2",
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
            deadline_ms=deadline_ms,
            max_tier=max_tier,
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
        writeback: bool | None = None,
        progressive_zoom: ProgressiveZoomMode | None = None,
        max_tier: RecallTier = "L2",
        deadline_ms: float | None = None,
    ) -> AnswerResult:
        return await self._memory._execution.run_in_worker(
            self._memory.ask,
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

    async def compile_context(
        self,
        query: ContentInput,
        *,
        limit: int = 24,
        consumer: ConsumerCapabilities | None = None,
        scope: RetrievalScope | None = None,
        max_tier: RecallTier = "L2",
        deadline_ms: float | None = None,
    ) -> CompiledContext:
        return await self._memory._execution.run_in_worker(
            self._memory.compile_context,
            query,
            limit=limit,
            consumer=consumer,
            scope=scope,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
        )

    async def scan_timeline(
        self,
        *,
        anchor_span_id: str | None = None,
        stream_id: str | None = None,
        window: int = 6,
    ) -> tuple[MemoryRecord, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.scan_timeline,
            anchor_span_id=anchor_span_id,
            stream_id=stream_id,
            window=window,
        )

    async def inspect_raw(self, span_id: str) -> tuple[AssetRef, ...]:
        return await self._memory._execution.run_in_worker(self._memory.inspect_raw, span_id)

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
    ) -> AsyncGenerator[AnswerChunk, None]:
        """Answer as ask() does, yielding chunks as the model produces them."""
        stream = self._memory.ask_stream(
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
        return self._memory._execution.pump(stream)

    @property
    def device_profile(self) -> DeviceProfileConfig:
        """Return the resolved hardware profile wired across kernel planes."""
        return self._memory.device_profile

    async def configure_channel_backpressure(
        self, stream_id: str, channel_id: str, policy: BackpressurePolicy
    ) -> None:
        await self._memory._execution.run_in_worker(
            self._memory.configure_channel_backpressure, stream_id, channel_id, policy
        )

    async def backpressure_stats(self) -> dict[str, int]:
        return await self._memory._execution.run_in_worker(self._memory.backpressure_stats)

    async def register_plugin(
        self,
        plugin: RuntimePlugin,
        *,
        enqueue_backfill: bool = True,
        replace: bool = False,
    ) -> PluginManifest:
        return await self._memory._execution.run_in_worker(
            self._memory.register_plugin,
            plugin,
            enqueue_backfill=enqueue_backfill,
            replace=replace,
        )

    async def attach_mcp_discovery(self, discovery: MCPCapabilityDiscovery | None) -> None:
        await self._memory._execution.run_in_worker(
            self._memory.attach_mcp_discovery,
            discovery,
        )

    async def discover_mcp_plugins(
        self,
        discovery: MCPCapabilityDiscovery,
        media_types: Sequence[str],
        *,
        enqueue_backfill: bool = True,
    ) -> tuple[PluginManifest, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.discover_mcp_plugins,
            discovery,
            media_types,
            enqueue_backfill=enqueue_backfill,
        )

    async def register_read_policy(
        self, plugin: ReadPolicyPlugin, *, replace: bool = False
    ) -> PluginManifest:
        return await self._memory._execution.run_in_worker(
            self._memory.register_read_policy, plugin, replace=replace
        )

    async def unregister_plugin(self, plugin_id: str, *, revoke_claims: bool = False) -> bool:
        return await self._memory._execution.run_in_worker(
            self._memory.unregister_plugin, plugin_id, revoke_claims=revoke_claims
        )

    async def list_plugins(self) -> tuple[PluginManifest, ...]:
        return await self._memory._execution.run_in_worker(self._memory.list_plugins)

    async def active_policy(self, policy_kind: PolicyKind) -> PolicyPlugin | None:
        return await self._memory._execution.run_in_worker(self._memory.active_policy, policy_kind)

    async def tool_projector(
        self, *, progressive_disclosure_threshold: int = 12
    ) -> PluginToolProjector:
        return await self._memory._execution.run_in_worker(
            self._memory.tool_projector,
            progressive_disclosure_threshold=progressive_disclosure_threshold,
        )

    async def append_claims(
        self,
        plugin_id: str,
        plugin_version: str,
        drafts: Sequence[ClaimDraft],
        *,
        known_at_ns: int | None = None,
    ) -> tuple[ClaimView, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.append_claims,
            plugin_id,
            plugin_version,
            drafts,
            known_at_ns=known_at_ns,
        )

    async def query_bitemporal(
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
        return await self._memory._execution.run_in_worker(
            self._memory.query_bitemporal,
            mode=mode,
            subject_id=subject_id,
            predicate=predicate,
            kind=kind,
            valid_at_ns=valid_at_ns,
            known_at_ns=known_at_ns,
            span_id=span_id,
        )

    async def plugin_breaker(self, plugin_id: str) -> BreakerSnapshot | None:
        return await self._memory._execution.run_in_worker(self._memory.plugin_breaker, plugin_id)

    async def run_plugin(
        self,
        plugin_id: str,
        tier: TriggerTier,
        plugin_input: PluginInput,
    ) -> PluginExecutionResult:
        return await self._memory._execution.run_in_worker(
            self._memory.run_plugin, plugin_id, tier, plugin_input
        )

    async def run_plugin_on_span(
        self,
        plugin_id: str,
        span_id: str,
        *,
        tier: TriggerTier = "seal_time",
        env_bucket: str = "default",
    ) -> PluginExecutionResult:
        return await self._memory._execution.run_in_worker(
            self._memory.run_plugin_on_span,
            plugin_id,
            span_id,
            tier=tier,
            env_bucket=env_bucket,
        )

    async def step_backfill(
        self, *, max_steps: int = 10, respect_budget: bool = True
    ) -> BackfillReport:
        return await self._memory._execution.run_in_worker(
            self._memory.step_backfill, max_steps=max_steps, respect_budget=respect_budget
        )

    async def zoom_evidence_span(
        self,
        span_id: str,
        *,
        plugin_ids: Sequence[str] | None = None,
    ) -> tuple[PluginExecutionResult, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.zoom_evidence_span, span_id, plugin_ids=plugin_ids
        )

    async def boost_span_salience(
        self,
        span_id: str,
        delta: float,
        *,
        related_span_ids: Sequence[str] = (),
        decay: float = 0.5,
    ) -> SalienceSnapshot:
        return await self._memory._execution.run_in_worker(
            self._memory.boost_span_salience,
            span_id,
            delta,
            related_span_ids=related_span_ids,
            decay=decay,
        )

    async def apply_evidence_retention(
        self,
        budget_bytes: int,
        *,
        span_sizes: Mapping[str, int] | None = None,
    ) -> RetentionOutcome:
        return await self._memory._execution.run_in_worker(
            self._memory.apply_evidence_retention, budget_bytes, span_sizes=span_sizes
        )

    async def revoke_plugin_claims(
        self,
        plugin_id: str,
        *,
        plugin_version: str | None = None,
        reason: str = "plugin_unloaded",
    ) -> RevocationReport:
        return await self._memory._execution.run_in_worker(
            self._memory.revoke_plugin_claims,
            plugin_id,
            plugin_version=plugin_version,
            reason=reason,
        )

    async def inject_counter_evidence(
        self,
        source_id: str,
        target_claim_ids: Sequence[str],
        replacement_drafts: Sequence[ClaimDraft] = (),
        *,
        reason: str = "counter_evidence",
        trusted_authority: bool = True,
    ) -> RevocationReport:
        return await self._memory._execution.run_in_worker(
            self._memory.inject_counter_evidence,
            source_id,
            target_claim_ids,
            replacement_drafts,
            reason=reason,
            trusted_authority=trusted_authority,
        )

    async def query_claims(
        self,
        *,
        kind: str | None = None,
        subject_id: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
        span_id: str | None = None,
        since_epoch: int | None = None,
    ) -> tuple[ClaimView, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.query_claims,
            kind=kind,
            subject_id=subject_id,
            plugin_id=plugin_id,
            status=status,
            span_id=span_id,
            since_epoch=since_epoch,
        )

    async def get_claims_by_ids(self, claim_ids: Sequence[str]) -> tuple[ClaimView, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.get_claims_by_ids, claim_ids
        )

    async def claim_view(self, subject_id: str, predicate: str) -> object | None:
        return await self._memory._execution.run_in_worker(
            self._memory.claim_view, subject_id, predicate
        )

    async def claim_views_for_key(
        self, subject_id: str, predicate: str, *, include_history: bool = False
    ) -> tuple[ClaimView, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.claim_views_for_key,
            subject_id,
            predicate,
            include_history=include_history,
        )

    async def entity_clusters(self) -> tuple[dict[str, object], ...]:
        return await self._memory._execution.run_in_worker(self._memory.entity_clusters)

    async def associative_recall(
        self,
        query: AssociativeQuery,
        *,
        span_embeddings: Mapping[str, tuple[float, ...]] | None = None,
        span_texts: Mapping[str, str] | None = None,
        include_history: bool = False,
        valid_at_ns: int | None = None,
    ) -> tuple[RecallHit, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.associative_recall,
            query,
            span_embeddings=span_embeddings,
            span_texts=span_texts,
            include_history=include_history,
            valid_at_ns=valid_at_ns,
        )

    async def search_context(
        self,
        query: AssociativeQuery,
        *,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> tuple[RecallHit, ...]:
        return await self._memory._execution.run_in_worker(
            self._memory.search_context,
            query,
            query_embedding=query_embedding,
            read_policy_id=read_policy_id,
        )

    async def ask_context(
        self,
        question: str,
        *,
        query: AssociativeQuery | None = None,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> dict[str, object]:
        return await self._memory._execution.run_in_worker(
            self._memory.ask_context,
            question,
            query=query,
            query_embedding=query_embedding,
            read_policy_id=read_policy_id,
        )

    async def ingest_frame(self, frame: StreamFrame, *, auto_seal: bool = True) -> None:
        await self._memory._execution.run_in_worker(
            self._memory.ingest_frame, frame, auto_seal=auto_seal
        )

    async def flush_evidence(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> EvidenceFlushReport:
        return await self._memory._execution.run_in_worker(
            self._memory.flush_evidence, stream_id, before_mono_ns=before_mono_ns
        )

    async def seal_evidence_span(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        span_id: str | None = None,
        initial_surprise: float | None = None,
        run_plugins: bool = False,
    ) -> EventSpan:
        return await self._memory._execution.run_in_worker(
            self._memory.seal_evidence_span,
            stream_id,
            mono_start_ns,
            mono_end_ns,
            span_id=span_id,
            initial_surprise=initial_surprise,
            run_plugins=run_plugins,
        )

    async def load_evidence_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        channels: Sequence[str] | None = None,
    ) -> dict[str, ChannelSlice]:
        return await self._memory._execution.run_in_worker(
            self._memory.load_evidence_window,
            stream_id,
            mono_start_ns,
            mono_end_ns,
            channels=channels,
        )

    async def evidence_clock_report(self) -> dict[str, ClockReport]:
        return await self._memory._execution.run_in_worker(self._memory.evidence_clock_report)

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

    async def reindex(self) -> int:
        return await self._memory._execution.run_in_worker(self._memory.reindex)

    async def optimize(self) -> None:
        await self._memory._execution.run_in_worker(self._memory.optimize)

    async def close(self, *, timeout_seconds: float = 30.0) -> None:
        await asyncio.to_thread(self._memory.close, timeout_seconds=timeout_seconds)
