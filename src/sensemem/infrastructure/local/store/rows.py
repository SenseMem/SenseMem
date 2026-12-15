"""Validated row values the store reads and writes."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Literal, NoReturn, Self

from sensemem.content import ContentPart, DerivedView
from sensemem.perception import SpeakerSegment, SpeechAnalysis

MEMORY_MODALITIES = frozenset({"text", "image", "video", "audio", "omni"})
MEMORY_TYPES = frozenset({"semantic", "episodic", "procedural"})
EVENT_LEVELS = frozenset({"raw", "atomic", "episode", "day", "state"})
RETENTION_TIERS = frozenset({"hot", "warm", "cold"})
WAL_STATUSES = frozenset({"open", "sealing", "sealed"})
_ASSET_MODALITIES = frozenset({"image", "video", "audio"})
_SHA256_HEX_LENGTH = 64
_MEDIA_TYPE = re.compile(r"[!#$&^_.+0-9A-Za-z-]+/[!#$&^_.+0-9A-Za-z-]+\Z")


def searchable_document(content: str, derived_views: Sequence[DerivedView]) -> str:
    """Join original content and derived view texts into the one document retrieval reads.

    No labels, markers, or asset identifiers: every word in this text is a lexical term and a
    piece of the embedded key, so only what was written or derived from the media belongs here.
    """
    return "\n\n".join(
        value for value in (content, *(view.text for view in derived_views)) if value.strip()
    )


@dataclass(frozen=True, slots=True)
class RecallDigest:
    """Compact summary of the active corpus for query planning."""

    records: int
    earliest: datetime | None
    latest: datetime | None
    modalities: tuple[str, ...]
    named_entities: int


class RecallRead(tuple["StoredMemory", ...]):
    """Rows returned by a recall primitive alongside SQL selection count."""

    selected: int

    def __new__(
        cls,
        memories: Sequence[StoredMemory] = (),
        *,
        selected: int | None = None,
    ) -> Self:
        read = super().__new__(cls, memories)
        read.selected = len(read) if selected is None else selected
        return read


@dataclass(frozen=True, slots=True)
class StoredEntity:
    """One lightweight speaker or visual entity cluster."""

    entity_id: str
    label: str | None
    state_json: str
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        require_identifier(self.entity_id, "entity_id")
        if self.label is not None:
            require_identifier(self.label, "entity label")
        object.__setattr__(self, "state_json", canonical_object_json(self.state_json))
        require_aware(self.created_at, "created_at")
        require_aware(self.updated_at, "updated_at")


@dataclass(frozen=True, slots=True)
class StoredAsset:
    """Metadata for one content-addressed local media asset."""

    asset_id: str
    modality: str
    mime_type: str
    size_bytes: int
    sha256: str
    relative_path: str
    created_at: datetime
    name: str | None = None
    transcript: str | None = None
    retention_tier: str = "hot"
    duration_ms: int | None = None
    keyframe_index_json: str | None = None
    parent_asset_id: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None

    def __post_init__(self) -> None:
        validated_sha256(self.sha256)
        if self.asset_id != self.sha256:
            raise ValueError("asset_id must equal the asset sha256")
        validated_modality(self.modality, asset=True)
        object.__setattr__(self, "mime_type", validated_mime_type(self.mime_type, self.modality))
        if self.size_bytes <= 0:
            raise ValueError("size_bytes must be a positive integer")
        expected_path = _asset_relative_path(self.sha256)
        if self.relative_path != expected_path:
            raise ValueError(f"relative_path must be {expected_path!r}")
        if self.name is not None:
            validate_asset_name(self.name)
        if self.retention_tier not in RETENTION_TIERS:
            raise ValueError("retention_tier must be hot, warm, or cold")
        if self.duration_ms is not None and self.duration_ms < 0:
            raise ValueError("duration_ms must be a non-negative integer")
        if self.parent_asset_id is not None:
            validated_sha256(self.parent_asset_id)
        require_aware(self.created_at, "created_at")


@dataclass(frozen=True, slots=True)
class StoredMemory:
    """The authoritative local representation of one memory or hierarchical event."""

    memory_id: str
    content: str
    metadata_json: str
    created_at: datetime
    updated_at: datetime
    occurred_at: datetime | None = None
    occurred_end: datetime | None = None
    modality: str = "text"
    memory_type: str = "semantic"
    event_level: str = "raw"
    stream_id: str | None = None
    source_event_ids: tuple[str, ...] = ()
    retention_tier: str = "hot"
    assets: tuple[StoredAsset, ...] = ()
    forgotten_at: datetime | None = None
    place_id: str | None = None
    parts: tuple[ContentPart, ...] = ()
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    superseded_by: str | None = None
    superseded_at: datetime | None = None
    source_known_at: tuple[tuple[str, datetime], ...] = ()
    confidence: float = 1.0
    access_count: int = 0
    last_accessed_at: datetime | None = None
    spatial_json: str | None = None
    derived_views: tuple[DerivedView, ...] = ()

    @property
    def searchable_text(self) -> str:
        return searchable_document(self.content, self.derived_views)

    def __post_init__(self) -> None:
        require_identifier(self.memory_id, "memory_id")
        require_optional_identifier(self.place_id, "place_id")
        require_optional_identifier(self.stream_id, "stream_id")
        validated_modality(self.modality, asset=False)
        if self.memory_type not in MEMORY_TYPES:
            raise ValueError("memory_type must be semantic, episodic, or procedural")
        if self.event_level not in EVENT_LEVELS:
            raise ValueError("event_level must be raw, atomic, episode, day, or state")
        if self.retention_tier not in RETENTION_TIERS:
            raise ValueError("retention_tier must be hot, warm, or cold")
        _validate_memory_content_and_assets(self.modality, self.content, self.assets)
        object.__setattr__(self, "metadata_json", canonical_object_json(self.metadata_json))
        for source_id in self.source_event_ids:
            require_identifier(source_id, "source_event_id")
        if not self.parts:
            object.__setattr__(
                self,
                "parts",
                (
                    *((ContentPart("text", self.content),) if self.content else ()),
                    *(ContentPart("asset", asset.asset_id) for asset in self.assets),
                ),
            )
        require_aware(self.created_at, "created_at")
        require_aware(self.updated_at, "updated_at")
        _require_interval(self.occurred_at, self.occurred_end)
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        _validate_stored_memory_extensions(self)


def _validate_stored_memory_extensions(memory: StoredMemory) -> None:
    if memory.forgotten_at is not None:
        require_aware(memory.forgotten_at, "forgotten_at")
    if memory.valid_from is not None:
        require_aware(memory.valid_from, "valid_from")
    if memory.valid_until is not None:
        require_aware(memory.valid_until, "valid_until")
    if (
        memory.valid_from is not None
        and memory.valid_until is not None
        and memory.valid_until <= memory.valid_from
    ):
        raise ValueError("valid_until must be later than valid_from")
    require_optional_identifier(memory.superseded_by, "superseded_by")
    if memory.superseded_at is not None:
        require_aware(memory.superseded_at, "superseded_at")
    for source_id, known_at in memory.source_known_at:
        require_identifier(source_id, "source_known_at")
        require_aware(known_at, "source_known_at")
    object.__setattr__(memory, "confidence", _require_unit_float(memory.confidence, "confidence"))
    _require_non_negative_int(memory.access_count, "access_count")
    if memory.last_accessed_at is not None:
        require_aware(memory.last_accessed_at, "last_accessed_at")
    if memory.spatial_json is not None:
        object.__setattr__(
            memory,
            "spatial_json",
            canonical_object_json(memory.spatial_json, field_name="spatial_json"),
        )


def _validate_memory_content_and_assets(
    modality: str, content: str, assets: tuple[StoredAsset, ...]
) -> None:
    asset_modalities = {asset.modality for asset in assets}
    if modality == "text" and assets:
        raise ValueError("text memories cannot contain media assets")
    if modality in _ASSET_MODALITIES and asset_modalities != {modality}:
        raise ValueError(f"{modality} memories require only {modality} assets")
    if modality == "omni" and len(asset_modalities) < 2:
        raise ValueError("omni memories require at least two media modalities")
    if not content.strip() and not assets:
        raise ValueError("a memory must contain text or at least one asset")


@dataclass(frozen=True, slots=True)
class StoredTextSpanPiece:
    """One exact, digest-bound source range used to build a text embedding key."""

    role: Literal["context", "body"]
    start_codepoint: int
    end_codepoint: int
    piece_sha256: str

    def __post_init__(self) -> None:
        if self.role not in {"context", "body"}:
            raise ValueError("text span role must be context or body")
        if self.start_codepoint < 0 or self.end_codepoint <= self.start_codepoint:
            raise ValueError("text span offsets must be a non-empty half-open interval")
        validated_sha256(self.piece_sha256)


@dataclass(frozen=True, slots=True)
class StoredTextSelector:
    """One exact source-piece recipe for an embedding input."""

    parent_content_sha256: str
    embedding_input_sha256: str
    recipe_version: str
    pieces: tuple[StoredTextSpanPiece, ...]

    def __post_init__(self) -> None:
        validated_sha256(self.parent_content_sha256)
        validated_sha256(self.embedding_input_sha256)
        require_identifier(self.recipe_version, "text selector recipe version")
        if not self.pieces:
            raise ValueError("a text selector must contain at least one source piece")
        roles = tuple(piece.role for piece in self.pieces)
        if roles not in {("body",), ("context", "body")}:
            raise ValueError("text selector pieces must be one body or one context then one body")


@dataclass(frozen=True, slots=True)
class StoredEmbedding:
    """An FP32 vector retained in SQLite so the search index is rebuildable."""

    embedding_id: str
    memory_id: str
    values: tuple[float, ...]
    model_id: str
    space_id: str
    task: str
    created_at: datetime
    object_part: int = 0
    normalized: bool = False
    text_selectors: tuple[StoredTextSelector, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.embedding_id, "embedding_id")
        require_identifier(self.memory_id, "memory_id")
        require_identifier(self.model_id, "model_id")
        require_identifier(self.space_id, "space_id")
        require_identifier(self.task, "task")
        require_aware(self.created_at, "created_at")
        if self.object_part < 0:
            raise ValueError("object_part must not be negative")


@dataclass(frozen=True, slots=True)
class IndexOperation:
    """One durable mutation awaiting a successful search-index flush."""

    operation_id: int
    embedding_id: str
    action: Literal["upsert", "delete"]


@dataclass(frozen=True, slots=True)
class IndexDocument:
    """Current SQLite payload for an embedding queued for indexing."""

    embedding: StoredEmbedding
    content: str
    metadata_json: str
    memory_type: str = "semantic"
    occurred_at: datetime | None = None
    occurred_end: datetime | None = None
    place_id: str | None = None
    entity_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.memory_type not in MEMORY_TYPES:
            raise ValueError("memory_type must be semantic, episodic, or procedural")
        _require_interval(self.occurred_at, self.occurred_end)
        require_optional_identifier(self.place_id, "place_id")
        for entity_id in self.entity_ids:
            require_identifier(entity_id, "entity_id")


@dataclass(frozen=True, slots=True)
class IndexCandidate:
    """Ranking-path projection of an indexed embedding."""

    embedding_id: str
    memory_id: str
    occurred_at: datetime | None = None
    occurred_end: datetime | None = None

    def __post_init__(self) -> None:
        require_identifier(self.embedding_id, "embedding_id")
        require_identifier(self.memory_id, "memory_id")
        _require_interval(self.occurred_at, self.occurred_end)


@dataclass(frozen=True, slots=True)
class SpeechPlan:
    """A reversible preview, committed together with its indexed observation."""

    asset: StoredAsset
    analysis: SpeechAnalysis
    segments: tuple[SpeakerSegment, ...]
    entities: tuple[tuple[str, str], ...]
    model_id: str
    space_id: str
    minimum_similarity: float
    minimum_margin: float


@dataclass(frozen=True, slots=True)
class StoredWalChunk:
    """One durable streaming WAL entry awaiting or undergoing event sealing."""

    seq: int
    stream_id: str
    open_event_id: str
    occurred_at: datetime
    occurred_end: datetime
    text: str
    metadata_json: str
    created_at: datetime
    asset_ids_json: str = "[]"
    embedding_blob: bytes | None = None
    status: str = "open"

    def __post_init__(self) -> None:
        _require_non_negative_int(self.seq, "seq")
        require_identifier(self.stream_id, "stream_id")
        require_identifier(self.open_event_id, "open_event_id")
        require_aware(self.occurred_at, "occurred_at")
        require_aware(self.occurred_end, "occurred_end")
        if self.occurred_end <= self.occurred_at:
            raise ValueError("occurred_end must be later than occurred_at")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        object.__setattr__(self, "metadata_json", canonical_object_json(self.metadata_json))
        object.__setattr__(
            self,
            "asset_ids_json",
            canonical_string_array_json(self.asset_ids_json, field_name="asset_ids_json"),
        )
        if self.embedding_blob is not None and not isinstance(self.embedding_blob, bytes):
            raise ValueError("embedding_blob must be bytes or None")
        if self.status not in WAL_STATUSES:
            raise ValueError("status must be open, sealing, or sealed")
        require_aware(self.created_at, "created_at")


@dataclass(frozen=True, slots=True)
class StoredProceduralSkill:
    """One persisted agentic procedural skill entry."""

    skill_id: str
    capability_kind: str
    trigger_modalities_json: str
    tool_name: str
    created_at: datetime
    updated_at: datetime
    argument_template_json: str = "{}"
    success_count: int = 0
    failure_count: int = 0
    crystallized: bool = False

    def __post_init__(self) -> None:
        require_identifier(self.skill_id, "skill_id")
        require_identifier(self.capability_kind, "capability_kind")
        object.__setattr__(
            self,
            "trigger_modalities_json",
            canonical_string_array_json(
                self.trigger_modalities_json, field_name="trigger_modalities_json"
            ),
        )
        require_identifier(self.tool_name, "tool_name")
        object.__setattr__(
            self,
            "argument_template_json",
            canonical_object_json(self.argument_template_json, field_name="argument_template_json"),
        )
        _require_non_negative_int(self.success_count, "success_count")
        _require_non_negative_int(self.failure_count, "failure_count")
        if not isinstance(self.crystallized, bool):
            raise ValueError("crystallized must be a boolean")
        require_aware(self.created_at, "created_at")
        require_aware(self.updated_at, "updated_at")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")


@dataclass(frozen=True, slots=True)
class StoredEntityLink:
    """One factor-graph edge connecting two entity clusters."""

    left_entity_id: str
    right_entity_id: str
    factor_type: str
    weight: float
    updated_at: datetime
    evidence_memory_id: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.left_entity_id, "left_entity_id")
        require_identifier(self.right_entity_id, "right_entity_id")
        require_identifier(self.factor_type, "factor_type")
        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, int | float)
            or not math.isfinite(self.weight)
        ):
            raise ValueError("weight must be a finite number")
        object.__setattr__(self, "weight", float(self.weight))
        require_optional_identifier(self.evidence_memory_id, "evidence_memory_id")
        require_aware(self.updated_at, "updated_at")


@dataclass(frozen=True, slots=True)
class StoredEntityMerge:
    """One reversible entity merge audit log entry."""

    merge_id: str
    target_entity_id: str
    source_entity_id: str
    source_snapshot_json: str
    created_at: datetime

    def __post_init__(self) -> None:
        require_identifier(self.merge_id, "merge_id")
        require_identifier(self.target_entity_id, "target_entity_id")
        require_identifier(self.source_entity_id, "source_entity_id")
        object.__setattr__(
            self,
            "source_snapshot_json",
            canonical_object_json(self.source_snapshot_json, field_name="source_snapshot_json"),
        )
        require_aware(self.created_at, "created_at")


def _require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_unit_float(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be between 0.0 and 1.0")
    return float(value)


def require_aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _require_interval(start: datetime | None, end: datetime | None) -> None:
    if start is not None:
        require_aware(start, "occurred_at")
    if end is not None:
        require_aware(end, "occurred_end")
        if start is None or end <= start:
            raise ValueError("occurred_end must be later than occurred_at")


def require_identifier(value: str, name: str) -> None:
    if not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty and trimmed")


def require_optional_identifier(value: str | None, name: str) -> None:
    if value is not None:
        require_identifier(value, name)


def validated_sha256(value: str) -> str:
    if (
        len(value) != _SHA256_HEX_LENGTH
        or value != value.lower()
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
    return value


def validated_modality(value: str, *, asset: bool) -> str:
    choices = _ASSET_MODALITIES if asset else MEMORY_MODALITIES
    if value not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"modality must be one of: {allowed}")
    return value


def validated_mime_type(value: str, modality: str) -> str:
    if not value or value != value.strip():
        raise ValueError("mime_type must be non-empty and trimmed")
    canonical = value.casefold()
    if _MEDIA_TYPE.fullmatch(canonical) is None or canonical.split("/", 1)[0] != modality:
        raise ValueError(f"mime_type must be a canonical {modality} media type")
    return canonical


def _asset_relative_path(digest: str) -> str:
    return f"assets/{digest[:2]}/{digest}"


def validate_asset_name(value: str) -> str:
    if (
        not value
        or value != value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or len(value.encode("utf-8")) > 255
    ):
        raise ValueError("asset name must be a safe filename of at most 255 bytes")
    return value


_CANONICAL_JSON_CACHE_CHARS = 4_096


def canonical_object_json(value: str, *, field_name: str = "metadata_json") -> str:
    if field_name == "metadata_json" and len(value) <= _CANONICAL_JSON_CACHE_CHARS:
        return _canonical_object_json_cached(value)
    return _canonical_object_json_uncached(value, field_name=field_name)


@lru_cache(maxsize=1024)
def _canonical_object_json_cached(value: str) -> str:
    return _canonical_object_json_uncached(value, field_name="metadata_json")


def _canonical_object_json_uncached(value: str, *, field_name: str = "metadata_json") -> str:
    try:
        decoded: object = json.loads(value, parse_constant=_reject_json_constant)
    except ValueError as error:
        raise ValueError(f"{field_name} must be valid JSON") from error
    if not isinstance(decoded, dict):
        raise ValueError(f"{field_name} must encode an object")
    return json.dumps(
        decoded, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def canonical_string_array_json(value: str, *, field_name: str) -> str:
    try:
        decoded: object = json.loads(value, parse_constant=_reject_json_constant)
    except ValueError as error:
        raise ValueError(f"{field_name} must be valid JSON") from error
    if not isinstance(decoded, list) or any(not isinstance(item, str) for item in decoded):
        raise ValueError(f"{field_name} must encode an array of strings")
    return json.dumps(decoded, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON number is not supported: {value}")
