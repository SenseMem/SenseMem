"""Records values and pure operations for the public SDK."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal

from sensemem._validation import (
    encode_page_cursor,
    non_negative_int,
    nonempty_text,
    positive_int,
    require_aware,
    require_interval,
    strict_bool,
    trace_number,
    trimmed_text,
    unit_interval,
)
from sensemem.content import AssetRef, Blob, ContentPart, _assets
from sensemem.exceptions import ValidationError
from sensemem.types import (
    AbstentionReason,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
    ZoomResolution,
)


def _validate_memory_fields(record: MemoryRecord | SearchHit) -> None:
    nonempty_text(record.id, "id")
    require_aware(record.created_at, "created_at")
    require_interval(record.occurred_at, record.occurred_end)
    require_aware(record.forgotten_at, "forgotten_at")
    if record.place_id is not None:
        trimmed_text(record.place_id, "place_id")
    if record.stream_id is not None:
        trimmed_text(record.stream_id, "stream_id")
    if not isinstance(record.modality, Modality):
        raise ValidationError("memory modality is invalid")
    if not isinstance(record.memory_type, MemoryCategory):
        raise ValidationError("memory_type is invalid")
    if not isinstance(record.event_level, EventLevel):
        raise ValidationError("event_level is invalid")
    if not isinstance(record.retention_tier, RetentionTier):
        raise ValidationError("retention_tier is invalid")
    assets = _assets(record.assets, record.modality)
    if not isinstance(record.content, str) or (not record.content.strip() and not assets):
        raise ValidationError("memory must contain content or media assets")
    object.__setattr__(record, "metadata", dict(record.metadata))
    object.__setattr__(record, "assets", assets)
    if any(not isinstance(part, ContentPart) for part in record.parts):
        raise ValidationError("parts must contain ContentPart values")
    source_ids = tuple(record.source_event_ids)
    for source_id in source_ids:
        nonempty_text(source_id, "source_event_id")
    object.__setattr__(record, "source_event_ids", source_ids)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """One stored memory or hierarchical audio-visual event."""

    id: str
    content: str
    created_at: datetime
    occurred_at: datetime | None = None
    occurred_end: datetime | None = None
    metadata: Mapping[str, object] = field(default_factory=dict, hash=False)
    assets: tuple[AssetRef, ...] = ()
    modality: Modality = Modality.TEXT
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC
    event_level: EventLevel = EventLevel.RAW
    stream_id: str | None = None
    source_event_ids: tuple[str, ...] = ()
    retention_tier: RetentionTier = RetentionTier.HOT
    place_id: str | None = None
    forgotten_at: datetime | None = None
    parts: tuple[ContentPart, ...] = ()

    def __post_init__(self) -> None:
        _validate_memory_fields(self)


@dataclass(frozen=True, slots=True)
class VisualRetrievalMatch:
    """An image-only retrieval association, not a verified identity or factual claim."""

    query_asset_id: str
    memory_id: str
    source_asset_id: str
    rank: int
    cosine_similarity: float

    def __post_init__(self) -> None:
        nonempty_text(self.query_asset_id, "query asset id")
        nonempty_text(self.memory_id, "memory id")
        nonempty_text(self.source_asset_id, "source asset id")
        positive_int(self.rank, "visual retrieval rank")
        value = self.cosine_similarity
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not -1.0 <= value <= 1.0
        ):
            raise ValidationError("visual retrieval cosine must be between minus one and one")


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One ranked memory or live-window observation, flattened for direct use."""

    id: str
    content: str
    score: float
    created_at: datetime
    occurred_at: datetime | None = None
    occurred_end: datetime | None = None
    metadata: Mapping[str, object] = field(default_factory=dict, hash=False)
    assets: tuple[AssetRef, ...] = ()
    modality: Modality = Modality.TEXT
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC
    event_level: EventLevel = EventLevel.RAW
    stream_id: str | None = None
    source_event_ids: tuple[str, ...] = ()
    retention_tier: RetentionTier = RetentionTier.HOT
    place_id: str | None = None
    forgotten_at: datetime | None = None
    parts: tuple[ContentPart, ...] = ()
    is_live: bool = False

    def __post_init__(self) -> None:
        unit_interval(self.score, "score")
        strict_bool(self.is_live, "is_live")
        _validate_memory_fields(self)


@dataclass(frozen=True, slots=True)
class PendingCapture:
    """One record whose deferred work is not finished, and why it is still waiting.

    Memory.pending_captures returns these. awaiting is the stage the record is stopped at:
    "enrichment" has no vectors and is invisible to search, while "formation" is already
    embedded, indexed, and searchable and owes only the formation add holds a row for between
    its commit and its model call. A memory ID that is absent from the result is not pending: it
    is either settled or unknown, and get distinguishes the two. attempts and last_error are
    the failure state a poisoned record accumulates, so an operator can see the reason without
    opening SQLite.
    """

    memory_id: str
    enqueued_at: datetime
    attempts: int = 0
    last_error: str | None = None
    awaiting: Literal["enrichment", "formation"] = "enrichment"

    @property
    def cursor(self) -> str:
        return encode_page_cursor(self.enqueued_at, self.memory_id)

    def __post_init__(self) -> None:
        nonempty_text(self.memory_id, "memory_id")
        if self.enqueued_at is None:
            raise ValidationError("enqueued_at must include a timezone")
        require_aware(self.enqueued_at, "enqueued_at")
        if self.awaiting not in {"enrichment", "formation"}:
            raise ValidationError("awaiting must be enrichment or formation")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int):
            raise ValidationError("attempts must be an integer")
        if self.attempts < 0:
            raise ValidationError("attempts must not be negative")
        if self.last_error is not None and not isinstance(self.last_error, str):
            raise ValidationError("last_error must be text")


class RetrievalRejection(str, Enum):
    """Why one bounded retrieval candidate did not become a search hit."""

    STALE_INDEX = "stale_index"
    OCCURRENCE_RANGE = "occurrence_range"
    MISSING_MEMORY = "missing_memory"
    MEMORY_TYPE = "memory_type"
    MINIMUM_RELEVANCE = "minimum_relevance"
    AMBIGUITY = "ambiguity"
    LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class RetrievalCandidateTrace:
    """Effective score components and final disposition for one considered parent memory.

    Dense values can come from an unquantized ANN hit or from exact persisted-vector scoring
    for quantized candidates and lexical-only parents. index_ids are the candidates that
    admitted the parent; they neither identify the admitting route nor list every persisted
    part used by exact scoring. reranking_score is an optional raw query-document logit;
    it can change rank without changing the bounded final_score or relevance gate.
    """

    memory_id: str | None
    index_ids: tuple[str, ...]
    dense_relevance: float | None = None
    dense_confidence: float | None = None
    lexical_relevance: float | None = None
    lexical_rerank_bonus: float | None = None
    lexical_match: bool = False
    gate_relevance: float | None = None
    base_relevance: float | None = None
    reinforcement_factor: float | None = None
    temporal_factor: float | None = None
    retention_factor: float | None = None
    final_score: float | None = None
    reranking_score: float | None = None
    rank: int | None = None
    rejected_by: RetrievalRejection | None = None

    def __post_init__(self) -> None:
        if self.memory_id is not None:
            nonempty_text(self.memory_id, "trace memory_id")
        index_ids = tuple(self.index_ids)
        if not index_ids or len(set(index_ids)) != len(index_ids):
            raise ValidationError("trace index_ids must be non-empty and unique")
        for index_id in index_ids:
            nonempty_text(index_id, "trace index_id")
        for name in ("reinforcement_factor", "temporal_factor", "retention_factor"):
            trace_number(getattr(self, name), name)
        for name in (
            "dense_relevance",
            "dense_confidence",
            "lexical_relevance",
            "lexical_rerank_bonus",
            "gate_relevance",
            "base_relevance",
            "final_score",
        ):
            trace_number(getattr(self, name), name, maximum=1.0)
        if self.reranking_score is not None and (
            isinstance(self.reranking_score, bool)
            or not isinstance(self.reranking_score, int | float)
            or not math.isfinite(self.reranking_score)
        ):
            raise ValidationError("trace reranking_score must be a finite number")
        strict_bool(self.lexical_match, "trace lexical_match")
        if self.rank is not None:
            positive_int(self.rank, "trace rank")
        if self.rejected_by is not None and not isinstance(self.rejected_by, RetrievalRejection):
            raise ValidationError("trace rejected_by is invalid")
        object.__setattr__(self, "index_ids", index_ids)


@dataclass(frozen=True, slots=True)
class RetrievalTrace:
    """Bounded candidate trace for one explicit traced search."""

    candidates: tuple[RetrievalCandidateTrace, ...]
    candidate_limit: int
    exhaustive: bool
    ambiguous: bool = False

    def __post_init__(self) -> None:
        candidates = tuple(self.candidates)
        if any(not isinstance(candidate, RetrievalCandidateTrace) for candidate in candidates):
            raise ValidationError("trace candidates are invalid")
        positive_int(self.candidate_limit, "trace candidate_limit")
        if not isinstance(self.exhaustive, bool) or not isinstance(self.ambiguous, bool):
            raise ValidationError("trace exhaustive and ambiguous must be booleans")
        object.__setattr__(self, "candidates", candidates)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Ranked search hits with an optional diagnostic trace."""

    hits: tuple[SearchHit, ...]
    trace: RetrievalTrace | None = None

    def __post_init__(self) -> None:
        hits = tuple(self.hits)
        if any(not isinstance(hit, SearchHit) for hit in hits):
            raise ValidationError("search hits are invalid")
        if self.trace is not None and not isinstance(self.trace, RetrievalTrace):
            raise ValidationError("search trace is invalid")
        object.__setattr__(self, "hits", hits)


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """A grounded answer and the memories used to produce it."""

    answer: str
    hits: tuple[SearchHit, ...] = ()
    abstained: bool = False
    abstention_reason: AbstentionReason | None = None

    def __post_init__(self) -> None:
        nonempty_text(self.answer, "answer")
        try:
            hits = tuple(self.hits)
        except TypeError:
            raise ValidationError("answer hits must contain SearchHit values") from None
        if any(not isinstance(hit, SearchHit) for hit in hits):
            raise ValidationError("answer hits must contain SearchHit values")
        object.__setattr__(self, "hits", hits)
        strict_bool(self.abstained, "abstained")
        if self.abstention_reason is not None and not isinstance(
            self.abstention_reason, AbstentionReason
        ):
            raise ValidationError("abstention_reason is invalid")
        if self.abstained != (self.abstention_reason is not None):
            raise ValidationError("abstained and abstention_reason must agree")


@dataclass(frozen=True, slots=True)
class AnswerChunk:
    """One streamed answer delta, or the terminal chunk carrying the grounded result.

    Exactly one field is populated. A delta carries text and no result; the single terminal
    chunk carries result and no text. "".join(chunk.text for chunk in stream) therefore
    reconstructs the answer, and a caller that only wants the grounded outcome can wait for the
    chunk whose result is set.
    """

    text: str = ""
    result: AnswerResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValidationError("answer chunk text must be a string")
        if self.result is not None and not isinstance(self.result, AnswerResult):
            raise ValidationError("answer chunk result is invalid")
        if bool(self.text) == (self.result is not None):
            raise ValidationError("an answer chunk carries either text or a result")


@dataclass(frozen=True, slots=True)
class Page:
    """One stable page of memories."""

    items: tuple[MemoryRecord, ...]
    next_cursor: str | None = None

    def __post_init__(self) -> None:
        if self.next_cursor is not None:
            nonempty_text(self.next_cursor, "next_cursor")


@dataclass(frozen=True, slots=True)
class EntityState:
    """Lightweight speaker or visual entity cluster with mutable application state."""

    entity_id: str
    label: str | None = None
    state: Mapping[str, object] = field(default_factory=dict, hash=False)
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_id", nonempty_text(self.entity_id, "entity_id"))
        if self.label is not None:
            object.__setattr__(self, "label", nonempty_text(self.label, "entity label"))
        object.__setattr__(self, "state", dict(self.state))
        if self.created_at is not None:
            require_aware(self.created_at, "created_at")
        if self.updated_at is not None:
            require_aware(self.updated_at, "updated_at")


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    """Coarse timeline anchor returned by progressive browse_timeline."""

    id: str
    level: EventLevel
    stream_id: str | None
    occurred_at: datetime
    occurred_end: datetime | None = None
    summary: str = ""
    thumbnail_asset_id: str | None = None
    retention_tier: RetentionTier = RetentionTier.HOT
    source_event_ids: tuple[str, ...] = ()
    is_live: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", nonempty_text(self.id, "timeline entry id"))
        if not isinstance(self.level, EventLevel):
            raise ValidationError("timeline level is invalid")
        if self.stream_id is not None:
            object.__setattr__(self, "stream_id", trimmed_text(self.stream_id, "stream_id"))
        require_aware(self.occurred_at, "occurred_at")
        require_interval(self.occurred_at, self.occurred_end)
        if not isinstance(self.retention_tier, RetentionTier):
            raise ValidationError("retention_tier is invalid")
        strict_bool(self.is_live, "is_live")
        object.__setattr__(self, "source_event_ids", tuple(self.source_event_ids))


@dataclass(frozen=True, slots=True)
class LiveWindowSnapshot:
    """Current in-flight open event held in the zero-blocking live ring buffer."""

    stream_id: str
    open_event_id: str
    started_at: datetime
    updated_at: datetime
    chunk_count: int
    summary: str = ""
    recent_text: str = ""
    asset_ids: tuple[str, ...] = ()
    duration_ms: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "stream_id", nonempty_text(self.stream_id, "stream_id"))
        object.__setattr__(
            self, "open_event_id", nonempty_text(self.open_event_id, "open_event_id")
        )
        require_aware(self.started_at, "started_at")
        require_aware(self.updated_at, "updated_at")
        non_negative_int(self.chunk_count, "chunk_count")
        non_negative_int(self.duration_ms, "duration_ms")
        object.__setattr__(self, "asset_ids", tuple(self.asset_ids))


@dataclass(frozen=True, slots=True)
class ZoomResult:
    """On-demand high-fidelity media/text slice returned by zoom_in."""

    event_id: str
    resolution: ZoomResolution
    start_ms: int | None = None
    end_ms: int | None = None
    retention_tier: RetentionTier = RetentionTier.HOT
    degraded: bool = False
    assets: tuple[AssetRef | Blob, ...] = ()
    transcript: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", nonempty_text(self.event_id, "event_id"))
        if not isinstance(self.resolution, ZoomResolution):
            raise ValidationError("zoom resolution is invalid")
        if self.start_ms is not None:
            non_negative_int(self.start_ms, "start_ms")
        if self.end_ms is not None:
            non_negative_int(self.end_ms, "end_ms")
        if not isinstance(self.retention_tier, RetentionTier):
            raise ValidationError("retention_tier is invalid")
        strict_bool(self.degraded, "degraded")
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Disk-budget and TTL thresholds for Hot -> Warm -> Cold tiered retention."""

    max_hot_bytes: int | None = None
    max_warm_bytes: int | None = None
    hot_ttl_seconds: float | None = None
    warm_ttl_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_hot_bytes", "max_warm_bytes"):
            value = getattr(self, name)
            if value is not None:
                non_negative_int(value, name)
        for name in ("hot_ttl_seconds", "warm_ttl_seconds"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int | float) or value < 0
            ):
                raise ValidationError(f"{name} must be a non-negative number")


@dataclass(frozen=True, slots=True)
class RetentionReport:
    """Outcome summary from one TieredRetention evaluation pass."""

    demoted_to_warm: int = 0
    demoted_to_cold: int = 0
    bytes_reclaimed: int = 0
    hot_bytes: int = 0
    warm_bytes: int = 0

    def __post_init__(self) -> None:
        for name in (
            "demoted_to_warm",
            "demoted_to_cold",
            "bytes_reclaimed",
            "hot_bytes",
            "warm_bytes",
        ):
            non_negative_int(getattr(self, name), name)
