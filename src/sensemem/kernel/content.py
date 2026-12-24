"""What the caller gave: content preparation, identity, and bounded text keys.

The memory ID is a digest of canonical ordered content, so everything that contributes to it
lives here and nowhere else. Text a model derived from the media rides beside the caller's
content as typed derived views, which never enter the identity or the original text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from sensemem.content import Blob, ContentAtom, ContentPart, DerivedView
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store._codec import datetime_text, optional_datetime_text
from sensemem.infrastructure.local.store.rows import (
    StoredAsset,
    searchable_document,
)
from sensemem.kernel.validation import validated_occurred_at, validated_occurred_end
from sensemem.spatial import ObservationContext, SpatialContext
from sensemem.types import MemoryCategory, Modality, SpatialAnchor

_MAX_METADATA_BYTES = 262_144


_MEDIA_TYPES = {
    ".aac": "audio/aac",
    ".avi": "video/x-msvideo",
    ".avif": "image/avif",
    ".bmp": "image/bmp",
    ".flac": "audio/flac",
    ".gif": "image/gif",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".m4a": "audio/mp4",
    ".m4v": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".oga": "audio/ogg",
    ".ogg": "audio/ogg",
    ".ogv": "video/ogg",
    ".opus": "audio/ogg",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".wav": "audio/wav",
    ".weba": "audio/webm",
    ".webm": "video/webm",
    ".webp": "image/webp",
}


ContentPartKind = Literal[
    "text", "asset", "audio_transcript", "visual_description", "model_interpretation"
]


@dataclass(frozen=True, slots=True)
class PreparedContent:
    text: str
    assets: tuple[StoredAsset, ...]
    modality: Modality
    canonical_parts: tuple[tuple[ContentPartKind, str], ...]
    audio_transcript: bool = False
    visual_description: bool = False
    derived_views: tuple[DerivedView, ...] = ()

    @property
    def parts(self) -> tuple[ContentPart, ...]:
        return tuple(
            ContentPart(kind=kind, value=value) for kind, value in self.canonical_parts if value
        )

    @property
    def searchable_text(self) -> str:
        """Original text followed by derived view texts: the document retrieval reads."""
        return searchable_document(self.text, self.derived_views)


@dataclass(frozen=True, slots=True)
class PreparedMemory:
    memory_id: str
    content: PreparedContent
    metadata_json: str
    occurred_at: datetime | None
    occurred_end: datetime | None
    memory_type: MemoryCategory
    context: ObservationContext | None = None
    place_id: str | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    confidence: float = 1.0
    spatial_json: str | None = None


@dataclass(frozen=True, slots=True)
class _TextKeySpan:
    role: Literal["context", "body"]
    start_codepoint: int
    end_codepoint: int


@dataclass(frozen=True, slots=True)
class _TextKeyDescriptor:
    key: str
    spans: tuple[_TextKeySpan, ...]


def declared_atom_modality(atom: ContentAtom) -> Modality | None:
    if isinstance(atom, str):
        return Modality.TEXT
    if isinstance(atom, Blob):
        return media_hint(atom.name, atom.media_type)[0]
    if isinstance(atom, Path):
        return media_hint(atom.name, None)[0]
    if atom.modality is not None:
        return atom.modality
    if atom.media_type is not None:
        return media_hint(atom.name, atom.media_type)[0]
    return None


def prepare_memory(
    content: PreparedContent,
    *,
    occurred_at: datetime | None,
    occurred_end: datetime | None,
    metadata: Mapping[str, object] | None,
    memory_type: MemoryCategory,
    context: ObservationContext | None = None,
) -> PreparedMemory:
    """Build an identity from prepared content and a validated memory type."""
    normalized_occurred_at = validated_occurred_at(occurred_at)
    normalized_occurred_end = validated_occurred_end(normalized_occurred_at, occurred_end)
    metadata_json = encode_metadata(metadata)
    identity: dict[str, object] = {
        "parts": tuple(
            (kind, value) for kind, value in content.canonical_parts if kind in {"text", "asset"}
        ),
        "metadata": json.loads(metadata_json),
        "occurred_at": optional_datetime_text(normalized_occurred_at),
    }
    if normalized_occurred_end is not None:
        identity["occurred_end"] = datetime_text(normalized_occurred_end)
    if memory_type is not MemoryCategory.SEMANTIC:
        identity["memory_type"] = memory_type.value
    if context is not None:
        if not isinstance(context, ObservationContext):
            raise ValidationError("context must be an ObservationContext")
        identity["context"] = observation_context_identity(context)
    memory_id = _observation_memory_id(identity)
    return PreparedMemory(
        memory_id=memory_id,
        content=content,
        metadata_json=metadata_json,
        occurred_at=normalized_occurred_at,
        occurred_end=normalized_occurred_end,
        memory_type=memory_type,
        context=context,
        place_id=None if context is None else context.place_id,
        valid_from=None if context is None else context.valid_from,
        valid_until=None if context is None else context.valid_until,
        confidence=1.0 if context is None else context.confidence,
        spatial_json=None if context is None else encode_spatial_context(context.spatial),
    )


def encode_spatial_context(spatial: SpatialContext | None) -> str | None:
    """Serialize an optional SpatialContext into canonical JSON for SQLite storage."""
    if spatial is None:
        return None
    payload: dict[str, object] = {
        "frame_id": spatial.frame_id,
        "anchor": spatial.anchor.value,
        "position_m": [spatial.x, spatial.y, spatial.z],
        "orientation_xyzw": (
            None if spatial.orientation_xyzw is None else list(spatial.orientation_xyzw)
        ),
        "position_uncertainty_m": spatial.position_uncertainty_m,
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def decode_spatial_context(spatial_json: str | None) -> SpatialContext | None:
    """Decode stored spatial_json into a validated SpatialContext."""
    if spatial_json is None:
        return None
    payload = json.loads(spatial_json)
    if not isinstance(payload, Mapping):
        raise ValidationError("stored spatial_json must be a JSON object")
    position = payload.get("position_m")
    if isinstance(position, (list, tuple)) and len(position) == 3:
        raw_x, raw_y, raw_z = position[0], position[1], position[2]
    else:
        raw_x, raw_y, raw_z = payload.get("x"), payload.get("y"), payload.get("z", 0.0)
    if (
        isinstance(raw_x, bool)
        or not isinstance(raw_x, int | float)
        or isinstance(raw_y, bool)
        or not isinstance(raw_y, int | float)
        or isinstance(raw_z, bool)
        or not isinstance(raw_z, int | float)
    ):
        raise ValidationError("stored spatial coordinates must be numbers")
    raw_orientation = payload.get("orientation_xyzw")
    orientation: tuple[float, float, float, float] | None = None
    if isinstance(raw_orientation, (list, tuple)) and len(raw_orientation) == 4:
        orientation = (
            float(raw_orientation[0]),
            float(raw_orientation[1]),
            float(raw_orientation[2]),
            float(raw_orientation[3]),
        )
    raw_uncertainty = payload.get("position_uncertainty_m")
    uncertainty = None if raw_uncertainty is None else float(raw_uncertainty)
    return SpatialContext(
        frame_id=str(payload["frame_id"]),
        anchor=SpatialAnchor(str(payload["anchor"])),
        x=float(raw_x),
        y=float(raw_y),
        z=float(raw_z),
        orientation_xyzw=orientation,
        position_uncertainty_m=uncertainty,
    )


def _observation_memory_id(identity: Mapping[str, object]) -> str:
    payload = json.dumps(
        identity,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def observation_context_identity(context: ObservationContext) -> dict[str, object]:
    spatial = context.spatial
    value: dict[str, object] = {
        "basis": context.basis,
        "source_id": context.source_id,
        "confidence": context.confidence,
        "valid_from": optional_datetime_text(context.valid_from),
        "valid_until": optional_datetime_text(context.valid_until),
    }
    if context.place_id is not None:
        value["place_id"] = context.place_id
    if spatial is not None:
        value["spatial"] = {
            "frame_id": spatial.frame_id,
            "anchor": spatial.anchor.value,
            "position_m": (spatial.x, spatial.y, spatial.z),
            "orientation_xyzw": spatial.orientation_xyzw,
            "position_uncertainty_m": spatial.position_uncertainty_m,
        }
    return value


def media_hint(name: str | None, media_type: str | None) -> tuple[Modality, str]:
    resolved = media_type
    if resolved is None and name:
        resolved = _MEDIA_TYPES.get(Path(name).suffix.casefold())
    if resolved is None:
        raise ValidationError(
            "media type could not be inferred; provide a known file suffix or media_type"
        )
    normalized = resolved.strip().lower()
    top_level = normalized.split("/", 1)[0]
    try:
        modality = Modality(top_level)
    except ValueError:
        modality = Modality.OMNI
    if modality not in {Modality.IMAGE, Modality.VIDEO, Modality.AUDIO, Modality.OMNI}:
        modality = Modality.OMNI
    return modality, normalized


def memory_modality(assets: Sequence[StoredAsset]) -> Modality:
    kinds = {asset.modality for asset in assets}
    if not kinds:
        return Modality.TEXT
    if len(kinds) == 1:
        return Modality(next(iter(kinds)))
    return Modality.OMNI


def encode_metadata(metadata: Mapping[str, object] | None) -> str:
    if metadata is None:
        return "{}"
    return _validate_metadata(metadata)[1]


def _validate_metadata(metadata: Mapping[str, object]) -> tuple[dict[str, object], str]:
    if not isinstance(metadata, Mapping):
        raise ValidationError("metadata must be a mapping")
    copied = dict(metadata)
    if any(not isinstance(key, str) or not key.strip() for key in copied):
        raise ValidationError("metadata keys must be non-empty strings")
    try:
        serialized = json.dumps(
            copied,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (RecursionError, TypeError, ValueError):
        raise ValidationError("metadata must contain JSON-compatible values") from None
    if len(serialized.encode("utf-8")) > _MAX_METADATA_BYTES:
        raise ValidationError(f"metadata must not exceed {_MAX_METADATA_BYTES} UTF-8 bytes")
    return copied, serialized


def embedding_row_id(memory_id: str, object_part: int) -> str:
    if object_part == 0:
        return memory_id
    return hashlib.sha256(f"sensemem-embedding:{memory_id}:{object_part}".encode()).hexdigest()
