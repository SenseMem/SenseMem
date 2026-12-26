"""Shared transport response schemas and safe projections, independent of REST and MCP."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Annotated, Literal, cast

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
)

from sensemem.capabilities import MemoryCapabilities
from sensemem.content import ContentPart, DerivedView
from sensemem.plugin_abi import (
    BreakerStatus,
    ChannelSlice,
    ClaimDraft,
    ClaimStatus,
    ClaimView,
    DeviceProfile,
    EvidenceFlushReport,
    IsolationMode,
    PluginDerivedView,
    PluginExecutionResult,
    PluginManifest,
    PluginOutput,
    PluginRole,
    TriggerTier,
    json_ready_value,
)
from sensemem.records import RetrievalTrace
from sensemem.types import (
    AbstentionReason,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
    SpatialAnchor,
)


class _ResponseModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class AssetResponse(_ResponseModel):
    id: str
    modality: Modality
    media_type: str
    size_bytes: int
    sha256: str
    name: str | None = None


class SpatialContextResponse(_ResponseModel):
    frame_id: str
    anchor: SpatialAnchor
    x: float
    y: float
    z: float = 0.0
    orientation_xyzw: tuple[float, float, float, float] | None = None
    position_uncertainty_m: float | None = None


class _BaseMemoryResponse(_ResponseModel):
    id: str
    content: str
    modality: Modality
    memory_type: MemoryCategory
    event_level: EventLevel = EventLevel.RAW
    stream_id: str | None = None
    source_event_ids: tuple[str, ...] = ()
    retention_tier: RetentionTier = RetentionTier.HOT
    assets: tuple[AssetResponse, ...] = ()
    parts: tuple[ContentPart, ...] = ()
    derived_views: tuple[DerivedView, ...] = ()
    created_at: AwareDatetime
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    metadata: dict[str, JsonValue]
    place_id: str | None = None
    forgotten_at: AwareDatetime | None = None


class MemoryResponse(_BaseMemoryResponse):
    valid_from: AwareDatetime | None = None
    valid_until: AwareDatetime | None = None
    superseded_by: str | None = None
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    access_count: int = 0
    spatial: SpatialContextResponse | None = None


class MemoryListResponse(_ResponseModel):
    memories: tuple[MemoryResponse, ...]


class SearchHitResponse(_BaseMemoryResponse):
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    is_live: bool = False


class SearchResponse(_ResponseModel):
    hits: tuple[SearchHitResponse, ...]
    trace: RetrievalTrace | None = None


class AnswerResponse(_ResponseModel):
    answer: str
    hits: tuple[SearchHitResponse, ...]
    abstained: bool
    abstention_reason: AbstentionReason | None


class DeleteResponse(_ResponseModel):
    deleted: bool


class PageResponse(_ResponseModel):
    items: tuple[MemoryResponse, ...]
    next_cursor: str | None = None


class StatsResponse(_ResponseModel):
    records: int
    earliest: AwareDatetime | None = None
    latest: AwareDatetime | None = None
    modalities: tuple[str, ...] = ()
    entities: int = 0
    named_entities: int = 0
    hot_bytes: int = 0
    warm_bytes: int = 0
    cold_bytes: int = 0
    live_streams: int = 0
    live_chunks: int = 0
    spans: int = 0
    claims: int = 0
    active_claims: int = 0
    plugins: int = 0
    embeddings: int = 0
    zvec_docs: int = 0


class ReindexResponse(_ResponseModel):
    memories: int


class StatusResponse(_ResponseModel):
    ok: bool = True


class EvidenceFlushResponse(_ResponseModel):
    sensor_chunks_committed: int
    blobs_committed: int
    durable_watermarks_ns: dict[str, int]


class ClockReportResponse(_ResponseModel):
    stream_id: str
    max_mono_ns: int
    watermark_ns: int
    clock_jumps: int
    late_frames: int


class ClockReportMapResponse(_ResponseModel):
    clocks: dict[str, ClockReportResponse]


class EventSpanResponse(_ResponseModel):
    span_id: str
    stream_id: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    wall_end_ns: int
    retention_tier: RetentionTier
    consolidated: bool
    created_at_ns: int
    blob_ids: tuple[str, ...] = ()


class ChannelSliceResponse(_ResponseModel):
    channel_id: str
    media_type: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    wall_end_ns: int
    blob_ids: tuple[str, ...] = ()
    sample_count: int = 0
    axis_count: int = 0
    samples_base64: str = ""
    wall_ns_base64: str = ""
    rollup: dict[str, JsonValue] | None = None


class ChannelSliceMapResponse(_ResponseModel):
    slices: dict[str, ChannelSliceResponse]


class ClaimViewResponse(_ResponseModel):
    claim_id: str
    kind: str
    subject_id: str
    predicate: str
    object_value: JsonValue
    plugin_id: str
    plugin_version: str
    confidence: float
    evidence_refs: tuple[str, ...]
    event_time_ns: int | None = None
    valid_from_ns: int
    valid_until_ns: int | None
    known_at_ns: int
    status: ClaimStatus
    epoch: int


class ClaimListResponse(_ResponseModel):
    claims: tuple[ClaimViewResponse, ...]


class ClaimViewValueResponse(_ResponseModel):
    subject_id: str
    predicate: str
    value: JsonValue | None = None


class EntityClusterListResponse(_ResponseModel):
    clusters: tuple[dict[str, JsonValue], ...]


class ReduceStatsResponse(_ResponseModel):
    keys_reduced: int
    clusters_reduced: int
    claims_read: int
    epoch: int


class RevocationReportResponse(_ResponseModel):
    revoked_claim_ids: tuple[str, ...]
    contested_claim_ids: tuple[str, ...]
    retracted_claim_ids: tuple[str, ...]
    reduce_stats: ReduceStatsResponse


class RecallHitResponse(_ResponseModel):
    span_id: str
    score: float
    matched_axes: tuple[str, ...]
    evidence_refs: tuple[str, ...] = ()
    summary: str = ""


class RecallHitListResponse(_ResponseModel):
    hits: tuple[RecallHitResponse, ...]


class ContextAskResponse(_ResponseModel):
    abstained: bool
    answer: str
    hits: tuple[RecallHitResponse, ...]


class SalienceSnapshotResponse(_ResponseModel):
    span_id: str
    initial_surprise: float
    boost_score: float
    access_count: int
    salience: float
    pinned: bool
    updated_at_ns: int


class BackfillReportResponse(_ResponseModel):
    executed: int
    succeeded: int
    failed: int
    preempted: int
    remaining: int
    budget_exhausted: bool


class EvidenceRetentionResponse(_ResponseModel):
    kept_hot: tuple[str, ...]
    demoted_warm: tuple[str, ...]
    deferred_unconsolidated: tuple[str, ...]
    hot_bytes_after: int


class PluginManifestResponse(_ResponseModel):
    plugin_id: str
    version: str
    capabilities: tuple[str, ...]
    accepted_media_types: tuple[str, ...]
    produced_media_types: tuple[str, ...] = ()
    fidelity_loss_rank: int = 0
    trigger_tiers: tuple[TriggerTier, ...]
    isolation: IsolationMode
    timeout_ms: int
    max_concurrency: int
    cost_units: float
    embedding_space_id: str | None = None
    max_standby: int = 0
    role: PluginRole = "stream"
    policy_kind: str | None = None
    depends_on_capabilities: tuple[str, ...] = ()
    produces_predicates: tuple[str, ...] = ()
    tool_specs: tuple[dict[str, JsonValue], ...] = ()
    supported_profiles: tuple[DeviceProfile, ...] = ("edge_host", "glasses", "mobile")


class PluginManifestListResponse(_ResponseModel):
    plugins: tuple[PluginManifestResponse, ...]


class BreakerSnapshotResponse(_ResponseModel):
    plugin_id: str
    state: BreakerStatus
    consecutive_failures: int
    opened_at_ns: int | None
    total_calls: int
    total_timeouts: int
    latency_ewma_ms: float


class PluginBreakerResponse(_ResponseModel):
    breaker: BreakerSnapshotResponse | None = None


class ClaimDraftResponse(_ResponseModel):
    kind: str
    subject_id: str
    predicate: str
    object_value: JsonValue
    confidence: float
    evidence_refs: tuple[str, ...]
    event_time_ns: int | None = None
    valid_from_ns: int
    valid_until_ns: int | None = None
    depends_on: tuple[str, ...] = ()


class PluginDerivedViewResponse(_ResponseModel):
    kind: str
    text: str
    evidence_refs: tuple[str, ...] = ()
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class PluginOutputResponse(_ResponseModel):
    claims: tuple[ClaimDraftResponse, ...] = ()
    surprise_signal: float | None = None
    derived_views: tuple[PluginDerivedViewResponse, ...] = ()


class PluginExecutionResponse(_ResponseModel):
    plugin_id: str
    version: str
    tier: TriggerTier
    ok: bool
    output: PluginOutputResponse | None
    error_code: str | None = None
    error_detail: str | None = None
    elapsed_ms: float = 0.0
    breaker_state: BreakerStatus = "closed"
    killed_on_timeout: bool = False


class PluginExecutionListResponse(_ResponseModel):
    results: tuple[PluginExecutionResponse, ...]


class EmbeddingRouteResponse(_ResponseModel):
    modalities: tuple[Modality, ...]
    max_assets_per_modality: int | None


class CapabilitiesResponse(_ResponseModel):
    """What the composition behind this process can actually do."""

    embedding: tuple[Modality, ...]
    embedding_model: str
    embedding_space: str
    embedding_dimension: int
    embedding_routes: tuple[EmbeddingRouteResponse, ...]
    generation: tuple[Modality, ...]
    generation_routes: tuple[tuple[Modality, ...], ...]
    transcription: tuple[Modality, ...]
    vision: tuple[Modality, ...]
    reranking: tuple[Modality, ...]
    reranking_model: str | None
    generation_model: str | None
    transcription_space: str | None
    vision_model: str | None
    embedding_spaces: tuple[tuple[str, int], ...] = ()
    dynamic_capabilities: tuple[str, ...] = ()
    operations: tuple[str, ...]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    capabilities: CapabilitiesResponse


def _json_dict(mapping: Mapping[str, object] | None) -> dict[str, JsonValue] | None:
    if mapping is None:
        return None
    converted = json_ready_value(dict(mapping))
    return cast("dict[str, JsonValue]", converted)


def evidence_flush_response(report: EvidenceFlushReport) -> EvidenceFlushResponse:
    """Project EvidenceFlushReport onto its JSON transport response."""
    return EvidenceFlushResponse(
        sensor_chunks_committed=report.sensor_chunks_committed,
        blobs_committed=report.blobs_committed,
        durable_watermarks_ns=dict(report.durable_watermarks_ns),
    )


def channel_slice_response(sl: ChannelSlice) -> ChannelSliceResponse:
    """Project ChannelSlice onto its JSON transport response."""
    return ChannelSliceResponse(
        channel_id=sl.channel_id,
        media_type=sl.media_type,
        mono_start_ns=sl.mono_start_ns,
        mono_end_ns=sl.mono_end_ns,
        wall_start_ns=sl.wall_start_ns,
        wall_end_ns=sl.wall_end_ns,
        blob_ids=sl.blob_ids,
        sample_count=sl.sample_count,
        axis_count=sl.axis_count,
        samples_base64=base64.b64encode(sl.samples_bytes).decode("ascii")
        if sl.samples_bytes
        else "",
        wall_ns_base64=base64.b64encode(sl.wall_ns_bytes).decode("ascii")
        if sl.wall_ns_bytes
        else "",
        rollup=_json_dict(sl.rollup),
    )


def claim_view_response(claim: ClaimView) -> ClaimViewResponse:
    """Project ClaimView onto its JSON transport response."""
    return ClaimViewResponse(
        claim_id=claim.claim_id,
        kind=claim.kind,
        subject_id=claim.subject_id,
        predicate=claim.predicate,
        object_value=cast("JsonValue", json_ready_value(claim.object_value)),
        plugin_id=claim.plugin_id,
        plugin_version=claim.plugin_version,
        confidence=claim.confidence,
        evidence_refs=claim.evidence_refs,
        event_time_ns=claim.event_time_ns,
        valid_from_ns=claim.valid_from_ns,
        valid_until_ns=claim.valid_until_ns,
        known_at_ns=claim.known_at_ns,
        status=claim.status,
        epoch=claim.epoch,
    )


def plugin_manifest_response(manifest: PluginManifest) -> PluginManifestResponse:
    """Project PluginManifest with deterministically sorted capability/media/tier sets."""
    return PluginManifestResponse(
        plugin_id=manifest.plugin_id,
        version=manifest.version,
        capabilities=tuple(sorted(manifest.capabilities)),
        accepted_media_types=tuple(sorted(manifest.accepted_media_types)),
        produced_media_types=tuple(sorted(manifest.produced_media_types)),
        fidelity_loss_rank=manifest.fidelity_loss_rank,
        trigger_tiers=tuple(sorted(manifest.trigger_tiers)),
        isolation=manifest.isolation,
        timeout_ms=manifest.timeout_ms,
        max_concurrency=manifest.max_concurrency,
        cost_units=manifest.cost_units,
        embedding_space_id=manifest.embedding_space_id,
        max_standby=manifest.max_standby,
        role=manifest.role,
        policy_kind=manifest.policy_kind,
        depends_on_capabilities=tuple(sorted(manifest.depends_on_capabilities)),
        produces_predicates=tuple(sorted(manifest.produces_predicates)),
        supported_profiles=tuple(sorted(manifest.supported_profiles)),
        tool_specs=tuple(
            {
                "name": spec.name,
                "description": spec.description,
                "latency_sla_ms": spec.latency_sla_ms,
                "allowed_phases": cast("JsonValue", sorted(spec.allowed_phases)),
                "mutates_state": spec.mutates_state,
                "always_visible": spec.always_visible,
            }
            for spec in manifest.tool_specs
        ),
    )


def _claim_draft_response(draft: ClaimDraft) -> ClaimDraftResponse:
    return ClaimDraftResponse(
        kind=draft.kind,
        subject_id=draft.subject_id,
        predicate=draft.predicate,
        object_value=cast("JsonValue", json_ready_value(draft.object_value)),
        confidence=draft.confidence,
        evidence_refs=draft.evidence_refs,
        event_time_ns=draft.event_time_ns,
        valid_from_ns=draft.valid_from_ns,
        valid_until_ns=draft.valid_until_ns,
        depends_on=draft.depends_on,
    )


def _plugin_derived_view_response(view: PluginDerivedView) -> PluginDerivedViewResponse:
    return PluginDerivedViewResponse(
        kind=view.kind,
        text=view.text,
        evidence_refs=view.evidence_refs,
        metadata=_json_dict(view.metadata) or {},
    )


def _plugin_output_response(output: PluginOutput) -> PluginOutputResponse:
    return PluginOutputResponse(
        claims=tuple(_claim_draft_response(draft) for draft in output.claims),
        surprise_signal=output.surprise_signal,
        derived_views=tuple(_plugin_derived_view_response(view) for view in output.derived_views),
    )


def plugin_execution_response(result: PluginExecutionResult) -> PluginExecutionResponse:
    """Project PluginExecutionResult onto its JSON transport response."""
    return PluginExecutionResponse(
        plugin_id=result.plugin_id,
        version=result.version,
        tier=result.tier,
        ok=result.ok,
        output=None if result.output is None else _plugin_output_response(result.output),
        error_code=result.error_code,
        error_detail=result.error_detail,
        elapsed_ms=result.elapsed_ms,
        breaker_state=result.breaker_state,
        killed_on_timeout=result.killed_on_timeout,
    )


def _capabilities_response(
    capabilities: MemoryCapabilities, *, served: frozenset[str]
) -> CapabilitiesResponse:
    """Serialize the one capability document MCP and the CLI publish too, minus what has no route."""
    return CapabilitiesResponse.model_validate(capabilities.document(served=served))
