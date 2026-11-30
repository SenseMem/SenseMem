"""Shared transport response schemas and safe projections, independent of REST and MCP."""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
)

from sensemem.capabilities import MemoryCapabilities
from sensemem.content import AssetRef, Blob, ContentPart
from sensemem.records import RetrievalTrace, ZoomResult
from sensemem.types import (
    AbstentionReason,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
    ZoomResolution,
)


class _ResponseModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


def _to_json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    return str(value)


def _to_json_object(mapping: Mapping[str, object]) -> dict[str, JsonValue]:
    return {str(key): _to_json_value(value) for key, value in mapping.items()}


class AssetResponse(_ResponseModel):
    id: str
    modality: Modality
    media_type: str
    size_bytes: int
    sha256: str
    name: str | None = None


class MemoryResponse(_ResponseModel):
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
    created_at: AwareDatetime
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    metadata: dict[str, JsonValue]
    place_id: str | None = None
    forgotten_at: AwareDatetime | None = None


class SearchHitResponse(MemoryResponse):
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    is_live: bool = False


class MemoryBatchResponse(_ResponseModel):
    memories: tuple[MemoryResponse, ...]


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


class SettleResponse(_ResponseModel):
    settled: int


class PendingCaptureResponse(_ResponseModel):
    memory_id: str
    enqueued_at: AwareDatetime
    attempts: int
    last_error: str | None = None
    awaiting: Literal["enrichment", "formation"]
    cursor: str


class PendingCapturesResponse(_ResponseModel):
    items: tuple[PendingCaptureResponse, ...]
    next_cursor: str | None = None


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


class TimelineEntryResponse(_ResponseModel):
    id: str
    level: EventLevel
    stream_id: str | None = None
    occurred_at: AwareDatetime
    occurred_end: AwareDatetime | None = None
    summary: str
    thumbnail_asset_id: str | None = None
    retention_tier: RetentionTier
    source_event_ids: tuple[str, ...] = ()
    is_live: bool = False


class TimelineResponse(_ResponseModel):
    entries: tuple[TimelineEntryResponse, ...]


class LiveWindowSnapshotResponse(_ResponseModel):
    stream_id: str
    open_event_id: str
    started_at: AwareDatetime
    updated_at: AwareDatetime
    chunk_count: int
    summary: str
    recent_text: str
    asset_ids: tuple[str, ...]
    duration_ms: int


class LiveWindowResponse(_ResponseModel):
    snapshots: tuple[LiveWindowSnapshotResponse, ...]


class StreamChunkResponse(_ResponseModel):
    snapshot: LiveWindowSnapshotResponse
    sealed: MemoryResponse | None = None


class FlushStreamResponse(_ResponseModel):
    sealed: MemoryResponse | None = None


class CompactionResponse(_ResponseModel):
    episodes_created: int
    days_created: int
    atomic_compacted: int
    episodes_compacted: int


class ZoomAssetResponse(_ResponseModel):
    asset_id: str | None = None
    modality: Modality | None = None
    media_type: str | None = None
    size_bytes: int | None = None
    name: str | None = None
    data_base64: str | None = None


class ZoomResponse(_ResponseModel):
    event_id: str
    resolution: ZoomResolution
    start_ms: int | None = None
    end_ms: int | None = None
    retention_tier: RetentionTier
    degraded: bool
    assets: tuple[ZoomAssetResponse, ...]
    transcript: str
    metadata: dict[str, JsonValue]


class OperateResponse(_ResponseModel):
    status: Literal["executed", "needs_evidence"]
    answer: str | None = None
    hits: tuple[SearchHitResponse, ...]
    reason: AbstentionReason | None = None
    missing: tuple[str, ...]
    scope_assurance: Literal["model_assessed", "runtime_closed"]


class RetentionResponse(_ResponseModel):
    demoted_to_warm: int
    demoted_to_cold: int
    bytes_reclaimed: int
    hot_bytes: int
    warm_bytes: int


class EntityResponse(_ResponseModel):
    entity_id: str
    label: str | None = None
    state: dict[str, JsonValue]
    created_at: AwareDatetime | None = None
    updated_at: AwareDatetime | None = None


class EntityListResponse(_ResponseModel):
    entities: tuple[EntityResponse, ...]


class EntityDeleteResponse(_ResponseModel):
    deleted: bool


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
    face: tuple[Modality, ...]
    reranking: tuple[Modality, ...]
    reranking_model: str | None
    generation_model: str | None
    transcription_space: str | None
    vision_model: str | None
    face_model: str | None
    speaker_recognition: bool
    operations: tuple[str, ...]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    capabilities: CapabilitiesResponse


def _zoom_asset_response(item: AssetRef | Blob) -> ZoomAssetResponse:
    if isinstance(item, Blob):
        return ZoomAssetResponse(
            media_type=item.media_type,
            size_bytes=len(item.data),
            name=item.name,
            data_base64=base64.b64encode(item.data).decode("ascii"),
        )
    return ZoomAssetResponse(
        asset_id=item.id,
        modality=item.modality,
        media_type=item.media_type,
        size_bytes=item.size_bytes,
        name=item.name,
    )


def zoom_response(result: ZoomResult) -> ZoomResponse:
    """Project a ZoomResult onto its JSON transport response."""
    return ZoomResponse(
        event_id=result.event_id,
        resolution=result.resolution,
        start_ms=result.start_ms,
        end_ms=result.end_ms,
        retention_tier=result.retention_tier,
        degraded=result.degraded,
        assets=tuple(_zoom_asset_response(item) for item in result.assets),
        transcript=result.transcript,
        metadata=_to_json_object(result.metadata),
    )


def _capabilities_response(
    capabilities: MemoryCapabilities, *, served: frozenset[str]
) -> CapabilitiesResponse:
    """Serialize the one capability document MCP and the CLI publish too, minus what has no route."""
    return CapabilitiesResponse.model_validate(capabilities.document(served=served))
