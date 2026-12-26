"""REST request contracts, independent of application routing."""

from __future__ import annotations

import base64
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    Field,
    JsonValue,
    model_validator,
)

from sensemem.api.content import (
    Content,
    Identifier,
    Limit,
    MediaType,
    StrictModel,
    Text,
)
from sensemem.plugin_abi import AssociativeQuery, ClaimDraft, RecallTier, StreamFrame, TriggerTier
from sensemem.settings import ProgressiveZoomMode
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import AnswerPolicy, MemoryCategory

_FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
_NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
_UnitFloat = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
_PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]


class MemoryCreate(StrictModel):
    content: Content
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    metadata: dict[str, JsonValue] | None = None
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC
    context: ObservationContext | None = None
    defer: Annotated[bool, Field(strict=True)] = False


class MemoryCaptureCreate(MemoryCreate):
    """Capture route defaults to deferred storage while honoring explicit defer=false."""

    defer: Annotated[bool, Field(strict=True)] = True


class MemoryBatchItem(StrictModel):
    content: Content
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    metadata: dict[str, JsonValue] | None = None
    context: ObservationContext | None = None


class MemoryBatchCreate(StrictModel):
    items: Annotated[tuple[MemoryBatchItem, ...], Field(min_length=1, max_length=1024)]
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC
    defer: Annotated[bool, Field(strict=True)] = False


class QueryRequest(StrictModel):
    query: Content
    limit: Limit = 10
    memory_type: MemoryCategory | None = None
    reference_at: AwareDatetime | None = None
    occurred_from: AwareDatetime | None = None
    occurred_until: AwareDatetime | None = None
    scope: RetrievalScope | None = None
    explain: Annotated[bool, Field(strict=True)] = False
    max_tier: RecallTier = "L2"
    deadline_ms: Annotated[float | None, Field(gt=0.0, allow_inf_nan=False)] = None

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
    writeback: Annotated[bool, Field(strict=True)] | None = None
    progressive_zoom: ProgressiveZoomMode | None = None
    max_tier: RecallTier = "L2"
    deadline_ms: _PositiveFloat | None = None


class StreamFrameRequest(StrictModel):
    stream_id: Identifier
    channel_id: Identifier
    mono_ns: _NonNegativeInt
    wall_utc_ns: _NonNegativeInt
    media_type: MediaType
    payload_base64: str | None = None
    samples: list[list[_FiniteFloat]] | list[_FiniteFloat] | None = None
    mono_end_ns: _NonNegativeInt | None = None
    sample_count: _NonNegativeInt = 0
    axis_count: _NonNegativeInt = 0
    sample_rate_hz: _PositiveFloat | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    auto_seal: Annotated[bool, Field(strict=True)] = True

    @model_validator(mode="after")
    def validate_frame(self) -> StreamFrameRequest:
        has_payload = self.payload_base64 is not None
        has_samples = self.samples is not None
        if has_payload == has_samples:
            raise ValueError("exactly one of payload_base64 or samples is required")
        if has_samples and self.sample_rate_hz is None:
            raise ValueError("sample_rate_hz is required when samples are provided")
        if self.mono_end_ns is not None and self.mono_end_ns < self.mono_ns:
            raise ValueError("mono_end_ns must be >= mono_ns")
        if has_payload:
            assert self.payload_base64 is not None
            try:
                raw = base64.b64decode(self.payload_base64, validate=True)
            except ValueError as error:
                raise ValueError("payload_base64 must be valid base64") from error
            if not raw:
                raise ValueError("payload_base64 must decode to non-empty bytes")
        return self

    def to_frame(self) -> StreamFrame:
        if self.samples is not None:
            assert self.sample_rate_hz is not None
            normalized_samples: list[list[float]] = [
                list(row) if isinstance(row, list) else [float(row)] for row in self.samples
            ]
            return StreamFrame.from_samples(
                stream_id=self.stream_id,
                channel_id=self.channel_id,
                mono_ns=self.mono_ns,
                wall_utc_ns=self.wall_utc_ns,
                media_type=self.media_type,
                samples=normalized_samples,
                sample_rate_hz=self.sample_rate_hz,
                metadata=self.metadata,
            )
        assert self.payload_base64 is not None
        payload = base64.b64decode(self.payload_base64, validate=True)
        return StreamFrame(
            stream_id=self.stream_id,
            channel_id=self.channel_id,
            mono_ns=self.mono_ns,
            wall_utc_ns=self.wall_utc_ns,
            media_type=self.media_type,
            payload=payload,
            mono_end_ns=self.mono_end_ns,
            sample_count=self.sample_count,
            axis_count=self.axis_count,
            sample_rate_hz=self.sample_rate_hz,
            metadata=self.metadata,
        )


class FlushEvidenceRequest(StrictModel):
    stream_id: Identifier | None = None
    before_mono_ns: _NonNegativeInt | None = None


class SealSpanRequest(StrictModel):
    stream_id: Identifier
    mono_start_ns: _NonNegativeInt
    mono_end_ns: _NonNegativeInt
    span_id: Identifier | None = None
    initial_surprise: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    run_plugins: Annotated[bool, Field(strict=True)] = False

    @model_validator(mode="after")
    def validate_bounds(self) -> SealSpanRequest:
        if self.mono_end_ns < self.mono_start_ns:
            raise ValueError("mono_end_ns must be >= mono_start_ns")
        return self


class LoadWindowRequest(StrictModel):
    mono_start_ns: _NonNegativeInt
    mono_end_ns: _NonNegativeInt
    channels: tuple[Identifier, ...] | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> LoadWindowRequest:
        if self.mono_end_ns < self.mono_start_ns:
            raise ValueError("mono_end_ns must be >= mono_start_ns")
        return self


class ZoomSpanRequest(StrictModel):
    plugin_ids: tuple[Identifier, ...] | None = None


class BoostSalienceRequest(StrictModel):
    delta: _FiniteFloat
    related_span_ids: tuple[Identifier, ...] = ()
    decay: _UnitFloat = 0.5


class EvidenceRetentionRequest(StrictModel):
    budget_bytes: _NonNegativeInt
    span_sizes: dict[Identifier, _NonNegativeInt] | None = None


class BackfillStepRequest(StrictModel):
    max_steps: Annotated[int, Field(strict=True, ge=1, le=10_000)] = 10
    respect_budget: Annotated[bool, Field(strict=True)] = True


class AssociativeQueryRequest(StrictModel):
    text: str = ""
    embedding: tuple[_FiniteFloat, ...] | None = None
    mono_from_ns: _NonNegativeInt | None = None
    mono_until_ns: _NonNegativeInt | None = None
    place: Identifier | None = None
    trajectory: tuple[Identifier, Identifier] | None = None
    activity: Identifier | None = None
    co_present_entities: tuple[Identifier, ...] = ()
    entity_ids: tuple[Identifier, ...] = ()
    limit: Limit = 10
    max_tier: RecallTier = "L2"
    deadline_ms: _PositiveFloat | None = None
    include_history: Annotated[bool, Field(strict=True)] = False
    valid_at_ns: _NonNegativeInt | None = None

    def to_query(self) -> AssociativeQuery:
        return AssociativeQuery(
            text=self.text,
            embedding=self.embedding,
            mono_from_ns=self.mono_from_ns,
            mono_until_ns=self.mono_until_ns,
            place=self.place,
            trajectory=self.trajectory,
            activity=self.activity,
            co_present_entities=frozenset(self.co_present_entities),
            entity_ids=frozenset(self.entity_ids),
            limit=self.limit,
            max_tier=self.max_tier,
            deadline_ms=self.deadline_ms,
            include_history=self.include_history,
            valid_at_ns=self.valid_at_ns,
        )


class ContextSearchRequest(StrictModel):
    query: AssociativeQueryRequest
    query_embedding: tuple[_FiniteFloat, ...] | None = None
    read_policy_id: Identifier | None = None


class ContextAskRequest(StrictModel):
    question: Text
    query: AssociativeQueryRequest | None = None
    query_embedding: tuple[_FiniteFloat, ...] | None = None
    read_policy_id: Identifier | None = None


class ClaimDraftInput(StrictModel):
    kind: Identifier
    subject_id: Identifier
    predicate: Identifier
    object_value: JsonValue
    confidence: _UnitFloat = 1.0
    evidence_refs: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    event_time_ns: _NonNegativeInt | None = None
    valid_from_ns: _NonNegativeInt
    valid_until_ns: _NonNegativeInt | None = None
    depends_on: tuple[Identifier, ...] = ()

    def to_draft(self) -> ClaimDraft:
        return ClaimDraft(
            kind=self.kind,
            subject_id=self.subject_id,
            predicate=self.predicate,
            object_value=self.object_value,
            confidence=self.confidence,
            evidence_refs=self.evidence_refs,
            event_time_ns=self.event_time_ns,
            valid_from_ns=self.valid_from_ns,
            valid_until_ns=self.valid_until_ns,
            depends_on=self.depends_on,
        )


class CounterEvidenceRequest(StrictModel):
    source_id: Identifier
    target_claim_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    replacement_drafts: tuple[ClaimDraftInput, ...] = ()
    reason: Identifier = "counter_evidence"


class RunPluginOnSpanRequest(StrictModel):
    tier: TriggerTier = "seal_time"
    env_bucket: Identifier = "default"


class RevokePluginRequest(StrictModel):
    plugin_version: Identifier | None = None
    reason: Identifier = "plugin_unloaded"


class ContextCompileRequest(StrictModel):
    """Request body for capability-negotiated `POST /v1/context/compile`."""

    query: Identifier
    limit: Annotated[int, Field(strict=True, ge=1, le=200)] = 24
    accepted_media_types: tuple[str, ...] = ("text/*",)
    max_tokens: Annotated[int, Field(strict=True, ge=64, le=1_000_000)] = 24_000
    max_media_items: Annotated[int, Field(strict=True, ge=0, le=64)] = 12
    max_video_items: Annotated[int, Field(strict=True, ge=0, le=16)] = 4
    max_audio_items: Annotated[int, Field(strict=True, ge=0, le=32)] = 8
    ordering_profile: Literal[
        "chronological", "u_shape", "recency", "cause_threaded", "two_zone_radix"
    ] = "two_zone_radix"
    max_tier: RecallTier = "L2"
    deadline_ms: Annotated[float, Field(gt=0)] | None = None
    render_format: Literal["ir", "cascade_text"] = "ir"
