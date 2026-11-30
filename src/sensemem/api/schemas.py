"""REST request contracts, independent of application routing."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import (
    AwareDatetime,
    Field,
    JsonValue,
    model_validator,
)

from sensemem.api.content import (
    Content,
    Filename,
    Identifier,
    Limit,
    MediaType,
    StrictModel,
    decode_base64,
)
from sensemem.content import Blob
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import AnswerPolicy, EventLevel, MemoryCategory, ZoomResolution

_BodyMemoryId = Identifier


class MemoryCreate(StrictModel):
    content: Content
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    metadata: dict[str, JsonValue] | None = None
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC
    context: ObservationContext | None = None


class MemoryBatchCreate(StrictModel):
    contents: Annotated[list[Content], Field(min_length=1, max_length=100)]
    occurred_at: list[AwareDatetime | None] | None = None
    occurred_end: list[AwareDatetime | None] | None = None
    metadata: list[dict[str, JsonValue] | None] | None = None
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC
    context: list[ObservationContext | None] | None = None


class QueryRequest(StrictModel):
    query: Content
    limit: Limit = 10
    memory_type: MemoryCategory | None = None
    reference_at: AwareDatetime | None = None
    occurred_from: AwareDatetime | None = None
    occurred_until: AwareDatetime | None = None
    scope: RetrievalScope | None = None
    explain: bool = False

    @model_validator(mode="after")
    def validate_occurrence_range(self) -> QueryRequest:
        if (
            self.occurred_from is not None
            and self.occurred_until is not None
            and self.occurred_until <= self.occurred_from
        ):
            raise ValueError("occurred_until must be later than occurred_from")
        return self


class AnswerRequest(StrictModel):
    question: Content
    limit: Limit = 5
    memory_type: MemoryCategory | None = None
    reference_at: AwareDatetime | None = None
    scope: RetrievalScope | None = None
    answer_policy: AnswerPolicy = "strict"


class SettleRequest(StrictModel):
    limit: Limit = 100
    max_attempts: Annotated[int, Field(strict=True, ge=1)] = 3
    memory_ids: Annotated[list[_BodyMemoryId], Field(min_length=1, max_length=100)] | None = None


class StreamMediaInput(StrictModel):
    data_base64: str
    media_type: MediaType
    name: Filename | None = None

    @model_validator(mode="after")
    def validate_media(self) -> StreamMediaInput:
        if self.media_type.endswith("/*") or self.media_type.split("/", 1)[0] not in {
            "image",
            "video",
            "audio",
        }:
            raise ValueError("media_type must be a concrete image, video, or audio type")
        decode_base64(self.data_base64)
        return self

    def blob(self) -> Blob:
        return Blob(decode_base64(self.data_base64), self.media_type, self.name)


class StreamChunkRequest(StrictModel):
    stream_id: Identifier = "default"
    occurred_at: AwareDatetime
    occurred_end: AwareDatetime
    text: str = ""
    media: tuple[StreamMediaInput, ...] = ()
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    embedding: list[float] | None = None

    @model_validator(mode="after")
    def validate_chunk(self) -> StreamChunkRequest:
        if self.occurred_end < self.occurred_at:
            raise ValueError("occurred_end must not precede occurred_at")
        if self.embedding is not None and (
            not self.embedding or any(not math.isfinite(item) for item in self.embedding)
        ):
            raise ValueError("embedding must be a non-empty list of finite numbers")
        return self


class CompactEventsRequest(StrictModel):
    stream_id: Identifier | None = None
    episode_gap_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 300.0
    min_atomic_per_episode: Annotated[int, Field(strict=True, ge=1)] = 2


class SearchEventsRequest(StrictModel):
    query: Content
    limit: Limit = 10
    level: EventLevel | None = None
    occurred_from: AwareDatetime | None = None
    occurred_until: AwareDatetime | None = None
    stream_id: Identifier | None = None
    include_live: Annotated[bool, Field(strict=True)] = True

    @model_validator(mode="after")
    def validate_occurrence_range(self) -> SearchEventsRequest:
        if (
            self.occurred_from is not None
            and self.occurred_until is not None
            and self.occurred_until <= self.occurred_from
        ):
            raise ValueError("occurred_until must be later than occurred_from")
        return self


class ZoomRequest(StrictModel):
    start_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    end_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    resolution: ZoomResolution = ZoomResolution.CLIP
    fps: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 2.0
    max_frames: Annotated[int, Field(strict=True, ge=1, le=64)] = 16

    @model_validator(mode="after")
    def validate_bounds(self) -> ZoomRequest:
        if self.start_ms is not None and self.end_ms is not None and self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class OperateRequest(StrictModel):
    operation: str | dict[str, JsonValue]
    evidence_ids: list[_BodyMemoryId] | None = None
    query: str = ""


class RetentionApplyRequest(StrictModel):
    max_hot_bytes: Annotated[int, Field(strict=True, ge=0)] | None = None
    max_warm_bytes: Annotated[int, Field(strict=True, ge=0)] | None = None
    hot_ttl_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    warm_ttl_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    now: AwareDatetime | None = None


class EntityUpsertRequest(StrictModel):
    label: Identifier | None = None
    state: dict[str, JsonValue] | None = None
