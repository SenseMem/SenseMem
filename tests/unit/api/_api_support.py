"""Shared values and result fixtures for REST and MCP adapter tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from sensemem._capacity import Capacity
from sensemem.content import AssetRef, ContentInput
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
    PluginExecutionResult,
    PluginManifest,
    PluginOutput,
    RecallHit,
    ReduceStats,
    RetentionOutcome,
    RevocationReport,
    SalienceSnapshot,
    StreamFrame,
    TriggerTier,
)
from sensemem.records import (
    AnswerResult,
    MemoryRecord,
    RetrievalCandidateTrace,
    RetrievalRejection,
    RetrievalTrace,
    SearchHit,
    SearchResult,
)
from sensemem.settings import ProgressiveZoomMode
from sensemem.spatial import RetrievalScope
from sensemem.types import (
    AnswerPolicy,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
)

NOW = datetime(2026, 8, 27, 12, 0, tzinfo=timezone.utc)
OCCURRED_FROM = datetime(2026, 8, 27, tzinfo=timezone.utc)
OCCURRED_UNTIL = datetime(2026, 8, 28, tzinfo=timezone.utc)
ENVELOPE_FIELDS = {
    "code",
    "reason",
    "retryable",
    "stage",
    "subject",
    "message",
    "trace_id",
    "issues",
}
ASSET = AssetRef(
    id="asset_image",
    modality=Modality.IMAGE,
    media_type="image/png",
    size_bytes=3,
    sha256="a" * 64,
    name="frame.png",
    path=Path("/private/sensemem/assets/frame.png"),
)


class MemoryStub:
    """Record SDK calls shared by the REST and MCP transport fixtures."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.close_count = 0
        self.failure = failure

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
        max_tier: str = "L2",
    ) -> SearchResult:
        del scope, deadline_ms, max_tier
        self._fail()
        self.calls.append(
            (
                "search",
                query,
                limit,
                memory_type,
                reference_at,
                occurred_from,
                occurred_until,
            )
        )
        return SearchResult(hits=() if explain else (_hit(),), trace=_trace() if explain else None)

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
        max_tier: str = "L2",
        deadline_ms: float | None = None,
    ) -> AnswerResult:
        del scope, writeback, progressive_zoom, max_tier, deadline_ms
        self._fail()
        self.calls.append(("ask", question, limit, memory_type, reference_at, answer_policy))
        return AnswerResult(answer="The toolbox is blue.", hits=(_hit(),))

    def ingest_frame(self, frame: StreamFrame, *, auto_seal: bool = True) -> None:
        del auto_seal
        self._fail()
        self.calls.append(("ingest_frame", frame.stream_id, frame.channel_id, frame.mono_ns))

    def flush_evidence(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> EvidenceFlushReport:
        self._fail()
        self.calls.append(("flush_evidence", stream_id, before_mono_ns))
        return EvidenceFlushReport(
            sensor_chunks_committed=2,
            blobs_committed=1,
            durable_watermarks_ns={stream_id or "cam-1": 1_000_000},
        )

    def evidence_clock_report(self) -> dict[str, ClockReport]:
        self._fail()
        self.calls.append(("evidence_clock_report",))
        return {
            "cam-1": ClockReport(
                stream_id="cam-1",
                max_mono_ns=2_000_000,
                watermark_ns=1_000_000,
                clock_jumps=0,
                late_frames=0,
            )
        }

    def load_evidence_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        channels: Sequence[str] | None = None,
    ) -> dict[str, ChannelSlice]:
        self._fail()
        self.calls.append(
            (
                "load_evidence_window",
                stream_id,
                mono_start_ns,
                mono_end_ns,
                None if channels is None else tuple(channels),
            )
        )
        return {
            "imu": ChannelSlice(
                channel_id="imu",
                media_type="application/octet-stream",
                mono_start_ns=mono_start_ns,
                mono_end_ns=mono_end_ns,
                wall_start_ns=1_000,
                wall_end_ns=2_000,
                sample_count=1,
                axis_count=3,
                samples_bytes=b"\x00" * 12,
                wall_ns_bytes=b"\x00" * 8,
            )
        }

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
        self._fail()
        self.calls.append(
            (
                "seal_evidence_span",
                stream_id,
                mono_start_ns,
                mono_end_ns,
                span_id,
                initial_surprise,
                run_plugins,
            )
        )
        return _span(span_id or "span_1", stream_id=stream_id)

    def zoom_evidence_span(
        self,
        span_id: str,
        *,
        plugin_ids: Sequence[str] | None = None,
    ) -> tuple[PluginExecutionResult, ...]:
        self._fail()
        self.calls.append(
            (
                "zoom_evidence_span",
                span_id,
                None if plugin_ids is None else tuple(plugin_ids),
            )
        )
        return (_plugin_execution_result(),)

    def boost_span_salience(
        self,
        span_id: str,
        delta: float,
        *,
        related_span_ids: Sequence[str] = (),
        decay: float = 0.5,
    ) -> SalienceSnapshot:
        self._fail()
        self.calls.append(("boost_span_salience", span_id, delta, tuple(related_span_ids), decay))
        return SalienceSnapshot(
            span_id=span_id,
            initial_surprise=0.2,
            boost_score=delta,
            access_count=1,
            salience=0.2 + delta,
            pinned=False,
            updated_at_ns=1_000,
        )

    def apply_evidence_retention(
        self,
        budget_bytes: int,
        *,
        span_sizes: Mapping[str, int] | None = None,
    ) -> RetentionOutcome:
        self._fail()
        self.calls.append(("apply_evidence_retention", budget_bytes, span_sizes))
        return RetentionOutcome(
            kept_hot=("span_1",),
            demoted_warm=("span_0",),
            deferred_unconsolidated=(),
            hot_bytes_after=512,
        )

    def step_backfill(self, *, max_steps: int = 10, respect_budget: bool = True) -> BackfillReport:
        self._fail()
        self.calls.append(("step_backfill", max_steps, respect_budget))
        return BackfillReport(
            executed=1,
            succeeded=1,
            failed=0,
            preempted=0,
            remaining=0,
            budget_exhausted=False,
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
        del span_id, since_epoch
        self._fail()
        self.calls.append(("query_claims", kind, subject_id, plugin_id, status))
        return (_claim_view(subject_id=subject_id or "entity_1"),)

    def claim_view(self, subject_id: str, predicate: str) -> object | None:
        self._fail()
        self.calls.append(("claim_view", subject_id, predicate))
        return {"role": "engineer"}

    def inject_counter_evidence(
        self,
        source_id: str,
        target_claim_ids: Sequence[str],
        replacement_drafts: Sequence[ClaimDraft] = (),
        *,
        reason: str = "counter_evidence",
    ) -> RevocationReport:
        self._fail()
        self.calls.append(
            (
                "inject_counter_evidence",
                source_id,
                tuple(target_claim_ids),
                len(replacement_drafts),
                reason,
            )
        )
        return _revocation_report()

    def revoke_plugin_claims(
        self,
        plugin_id: str,
        *,
        plugin_version: str | None = None,
        reason: str = "plugin_unloaded",
    ) -> RevocationReport:
        self._fail()
        self.calls.append(("revoke_plugin_claims", plugin_id, plugin_version, reason))
        return _revocation_report()

    def entity_clusters(self) -> tuple[dict[str, object], ...]:
        self._fail()
        self.calls.append(("entity_clusters",))
        return ({"cluster_id": "cluster_1", "members": ["entity_1"], "label": "Alice"},)

    def associative_recall(
        self,
        query: AssociativeQuery,
        *,
        span_embeddings: Mapping[str, tuple[float, ...]] | None = None,
        span_texts: Mapping[str, str] | None = None,
    ) -> tuple[RecallHit, ...]:
        del span_embeddings, span_texts
        self._fail()
        self.calls.append(("associative_recall", query))
        return (_recall_hit(),)

    def search_context(
        self,
        query: AssociativeQuery,
        *,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> tuple[RecallHit, ...]:
        self._fail()
        self.calls.append(("search_context", query, query_embedding, read_policy_id))
        return (_recall_hit(),)

    def ask_context(
        self,
        question: str,
        *,
        query: AssociativeQuery | None = None,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> dict[str, object]:
        self._fail()
        self.calls.append(("ask_context", question, query, query_embedding, read_policy_id))
        return {
            "answer": "The toolbox is blue.",
            "abstained": False,
            "citations": ["span_1"],
            "hits": [_recall_hit()],
        }

    def list_plugins(self) -> tuple[PluginManifest, ...]:
        self._fail()
        self.calls.append(("list_plugins",))
        return (_plugin_manifest(),)

    def plugin_breaker(self, plugin_id: str) -> BreakerSnapshot | None:
        self._fail()
        self.calls.append(("plugin_breaker", plugin_id))
        return BreakerSnapshot(
            plugin_id=plugin_id,
            state="closed",
            consecutive_failures=0,
            opened_at_ns=None,
            total_calls=3,
            total_timeouts=0,
            latency_ewma_ms=4.5,
        )

    def run_plugin_on_span(
        self,
        plugin_id: str,
        span_id: str,
        *,
        tier: TriggerTier = "seal_time",
        env_bucket: str = "default",
    ) -> PluginExecutionResult:
        self._fail()
        self.calls.append(("run_plugin_on_span", plugin_id, span_id, tier, env_bucket))
        return _plugin_execution_result(plugin_id=plugin_id)

    def reindex(self) -> int:
        self._fail()
        self.calls.append(("reindex",))
        return 1

    def optimize(self) -> None:
        self._fail()
        self.calls.append(("optimize",))

    def stats(self) -> dict[str, object]:
        self._fail()
        self.calls.append(("stats",))
        return {
            "records": 1,
            "earliest": NOW,
            "latest": NOW,
            "modalities": ["text"],
            "entities": 1,
            "named_entities": 1,
            "hot_bytes": 128,
            "warm_bytes": 0,
            "cold_bytes": 0,
            "live_streams": 0,
            "live_chunks": 0,
            "spans": 1,
            "claims": 1,
            "active_claims": 1,
            "plugins": 1,
            "embeddings": 1,
            "zvec_docs": 1,
        }

    def close(self) -> None:
        self.close_count += 1

    def _request_capacity(self) -> Capacity:
        return Capacity(32)

    def _stream_workers(self) -> None:
        return None

    def _fail(self) -> None:
        if self.failure is not None:
            raise self.failure


def _record(
    memory_id: str = "memory_1",
    content: str = "The toolbox is blue.",
    *,
    occurred_at: datetime | None = None,
    occurred_end: datetime | None = None,
    metadata: Mapping[str, object] | None = None,
    assets: tuple[AssetRef, ...] = (),
    modality: Modality = Modality.TEXT,
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
    event_level: EventLevel = EventLevel.RAW,
    stream_id: str | None = None,
    source_event_ids: tuple[str, ...] = (),
    retention_tier: RetentionTier = RetentionTier.HOT,
) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id,
        content=content,
        modality=modality,
        memory_type=memory_type,
        event_level=event_level,
        stream_id=stream_id,
        source_event_ids=source_event_ids,
        retention_tier=retention_tier,
        assets=assets,
        created_at=NOW,
        occurred_at=occurred_at,
        occurred_end=occurred_end,
        metadata=metadata or {},
    )


def _span(span_id: str = "span_1", *, stream_id: str = "cam-1") -> EventSpan:
    return EventSpan(
        span_id=span_id,
        stream_id=stream_id,
        mono_start_ns=1_000,
        mono_end_ns=2_000,
        wall_start_ns=10_000,
        wall_end_ns=20_000,
        retention_tier=RetentionTier.HOT,
        consolidated=False,
        created_at_ns=30_000,
        blob_ids=(),
    )


def _claim_view(subject_id: str = "entity_1") -> ClaimView:
    return ClaimView(
        claim_id="claim_1",
        kind="observation",
        subject_id=subject_id,
        predicate="role",
        object_value="engineer",
        plugin_id="sensemem.builtin.asr",
        plugin_version="1.0.0",
        confidence=0.95,
        evidence_refs=("span_1",),
        valid_from_ns=1_000,
        valid_until_ns=None,
        known_at_ns=1_000,
        status="active",
        epoch=1,
    )


def _recall_hit(span_id: str = "span_1") -> RecallHit:
    return RecallHit(
        span_id=span_id,
        score=0.9,
        matched_axes=("fts5",),
        evidence_refs=("span_1",),
        summary="The toolbox is blue.",
    )


def _plugin_manifest(plugin_id: str = "sensemem.builtin.ocr") -> PluginManifest:
    return PluginManifest(
        plugin_id=plugin_id,
        version="1.0.0",
        capabilities=frozenset({"ocr"}),
        accepted_media_types=frozenset({"image/*"}),
        trigger_tiers=frozenset({"seal_time", "lazy_read_time"}),
    )


def _plugin_execution_result(
    plugin_id: str = "sensemem.builtin.ocr",
) -> PluginExecutionResult:
    return PluginExecutionResult(
        plugin_id=plugin_id,
        version="1.0.0",
        tier="lazy_read_time",
        ok=True,
        elapsed_ms=2.5,
        output=PluginOutput(),
    )


def _revocation_report() -> RevocationReport:
    return RevocationReport(
        revoked_claim_ids=("claim_1",),
        contested_claim_ids=(),
        retracted_claim_ids=(),
        reduce_stats=ReduceStats(keys_reduced=1, clusters_reduced=1, claims_read=1, epoch=2),
    )


def _trace() -> RetrievalTrace:
    return RetrievalTrace(
        candidates=(
            RetrievalCandidateTrace(
                memory_id="memory_1",
                index_ids=("index_1",),
                dense_relevance=0.42,
                dense_confidence=None,
                lexical_relevance=None,
                lexical_rerank_bonus=None,
                lexical_match=False,
                gate_relevance=0.31,
                base_relevance=None,
                reinforcement_factor=None,
                temporal_factor=None,
                retention_factor=None,
                final_score=0.4,
                reranking_score=None,
                rank=None,
                rejected_by=RetrievalRejection.MINIMUM_RELEVANCE,
            ),
        ),
        candidate_limit=50,
        exhaustive=True,
        ambiguous=True,
    )


def _hit() -> SearchHit:
    return SearchHit(
        id="memory_1",
        content="The toolbox is blue.",
        score=0.9,
        modality=Modality.TEXT,
        created_at=NOW,
    )
