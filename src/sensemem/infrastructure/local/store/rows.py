"""Validated row values the store reads and writes."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import NoReturn

from sensemem.content import DerivedView

MEMORY_TYPES = frozenset({"semantic", "episodic", "procedural"})
RETENTION_TIERS = frozenset({"hot", "warm", "cold"})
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
        expected_legacy = f"assets/{self.sha256[:2]}/{self.sha256}"
        expected_cas = f"evidence_blobs/{self.sha256[:2]}/{self.sha256}"
        if self.relative_path not in {expected_legacy, expected_cas}:
            raise ValueError(f"relative_path must be {expected_cas!r}")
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
    choices = _ASSET_MODALITIES if asset else frozenset({"text", "image", "video", "audio", "omni"})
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
    return f"evidence_blobs/{digest[:2]}/{digest}"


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
