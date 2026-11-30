"""Validated row values the store reads and writes."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Literal, NoReturn, Self

from sensemem.content import ContentPart
from sensemem.perception import SpeakerSegment, SpeechAnalysis

MEMORY_MODALITIES = frozenset({"text", "image", "video", "audio", "omni"})
MEMORY_TYPES = frozenset({"semantic", "episodic", "procedural"})
EVENT_LEVELS = frozenset({"raw", "atomic", "episode", "day", "state"})
RETENTION_TIERS = frozenset({"hot", "warm", "cold"})
_ASSET_MODALITIES = frozenset({"image", "video", "audio"})
_SHA256_HEX_LENGTH = 64
_MEDIA_TYPE = re.compile(r"[!#$&^_.+0-9A-Za-z-]+/[!#$&^_.+0-9A-Za-z-]+\Z")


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
        digest = validated_sha256(self.sha256)
        if self.asset_id != digest:
            raise ValueError("asset_id must equal the asset sha256")
        object.__setattr__(self, "sha256", digest)
        modality = validated_modality(self.modality, asset=True)
        object.__setattr__(self, "modality", modality)
        mime_type = validated_mime_type(self.mime_type, modality)
        object.__setattr__(self, "mime_type", mime_type)
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes <= 0
        ):
            raise ValueError("size_bytes must be a positive integer")
        expected_path = _asset_relative_path(digest)
        if self.relative_path != expected_path:
            raise ValueError(f"relative_path must be {expected_path!r}")
        if self.name is not None:
            object.__setattr__(self, "name", validate_asset_name(self.name))
        if self.transcript is not None and not isinstance(self.transcript, str):
            raise ValueError("transcript must be text or None")
        if self.retention_tier not in RETENTION_TIERS:
            raise ValueError("retention_tier must be hot, warm, or cold")
        if self.duration_ms is not None and (
            isinstance(self.duration_ms, bool)
            or not isinstance(self.duration_ms, int)
            or self.duration_ms < 0
        ):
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

    def __post_init__(self) -> None:
        require_identifier(self.memory_id, "memory_id")
        require_optional_identifier(self.place_id, "place_id")
        require_optional_identifier(self.stream_id, "stream_id")
        object.__setattr__(self, "modality", validated_modality(self.modality, asset=False))
        if self.memory_type not in MEMORY_TYPES:
            raise ValueError("memory_type must be semantic, episodic, or procedural")
        if self.event_level not in EVENT_LEVELS:
            raise ValueError("event_level must be raw, atomic, episode, day, or state")
        if self.retention_tier not in RETENTION_TIERS:
            raise ValueError("retention_tier must be hot, warm, or cold")
        _validate_memory_content_and_assets(self.modality, self.content, self.assets)
        object.__setattr__(self, "metadata_json", canonical_object_json(self.metadata_json))
        source_ids = tuple(self.source_event_ids)
        for source_id in source_ids:
            require_identifier(source_id, "source_event_id")
        object.__setattr__(self, "source_event_ids", source_ids)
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
        not isinstance(value, str)
        or len(value) != _SHA256_HEX_LENGTH
        or value != value.lower()
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
    return value


def validated_modality(value: str, *, asset: bool) -> str:
    choices = _ASSET_MODALITIES if asset else MEMORY_MODALITIES
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"modality must be one of: {allowed}")
    return value


def validated_mime_type(value: str, modality: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("mime_type must be non-empty and trimmed")
    canonical = value.casefold()
    if _MEDIA_TYPE.fullmatch(canonical) is None or canonical.split("/", 1)[0] != modality:
        raise ValueError(f"mime_type must be a canonical {modality} media type")
    return canonical


def _asset_relative_path(digest: str) -> str:
    return f"assets/{digest[:2]}/{digest}"


def validate_asset_name(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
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


def canonical_object_json(value: str) -> str:
    if len(value) > _CANONICAL_JSON_CACHE_CHARS:
        return _canonical_object_json_uncached(value)
    return _canonical_object_json_cached(value)


@lru_cache(maxsize=1024)
def _canonical_object_json_cached(value: str) -> str:
    return _canonical_object_json_uncached(value)


def _canonical_object_json_uncached(value: str) -> str:
    try:
        decoded: object = json.loads(value, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as error:
        raise ValueError("metadata_json must be valid JSON") from error
    if not isinstance(decoded, dict):
        raise ValueError("metadata_json must encode an object")
    return json.dumps(
        decoded, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON number is not supported: {value}")
