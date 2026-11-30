"""Pure scalar and value validation shared by public values, the kernel, and model adapters."""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from urllib.parse import urlsplit

from sensemem.exceptions import ValidationError
from sensemem.types import Modality

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
MEDIA_TYPE_PATTERN = re.compile(r"[!#$&^_.+0-9A-Za-z-]+/[!#$&^_.+0-9A-Za-z-]+\Z")


def encode_page_cursor(at: datetime, identifier: str) -> str:
    payload = json.dumps(
        ["v1", at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"), identifier],
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_page_cursor(cursor: object) -> tuple[datetime, str]:
    if not isinstance(cursor, str) or not cursor.strip() or cursor != cursor.strip():
        raise ValidationError("cursor is invalid")
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = base64.b64decode(cursor + padding, altchars=b"-_", validate=True)
        decoded: object = json.loads(payload)
        if (
            not isinstance(decoded, list)
            or len(decoded) != 3
            or decoded[0] != "v1"
            or not isinstance(decoded[1], str)
            or not isinstance(decoded[2], str)
        ):
            raise ValueError
        created_at = datetime.fromisoformat(decoded[1].replace("Z", "+00:00"))
        if created_at.tzinfo is None or created_at.utcoffset() is None:
            raise ValueError
        memory_id = trimmed_text(decoded[2], "cursor memory_id")
    except ValueError:
        raise ValidationError("cursor is invalid") from None
    return created_at, memory_id


def strict_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a boolean")
    return value


def unit_interval(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or not 0.0 <= value <= 1.0
    ):
        raise ValidationError(f"{name} must be between zero and one")
    return float(value)


def bounded_optional(
    value: object | None,
    name: str,
    minimum: float,
    maximum: float,
) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or not minimum <= value <= maximum
    ):
        raise ValidationError(f"{name} must be between {minimum:g} and {maximum:g}")
    return float(value)


def positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer")
    return value


def non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")
    return value


def positive_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValidationError(f"{name} must be a positive finite number")
    return float(value)


def non_negative_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or value < 0
    ):
        raise ValidationError(f"{name} must be a non-negative finite number")
    return float(value)


def nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be non-empty text")
    return value.strip()


def optional_text(value: object | None, name: str) -> str | None:
    return None if value is None else nonempty_text(value, name)


def trimmed_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValidationError(f"{name} must be non-empty and trimmed")
    return value


def printable_label(value: object, name: str, *, max_length: int = 255) -> str:
    text = nonempty_text(value, name)
    if len(text) > max_length or not text.isprintable():
        raise ValidationError(f"{name} must be at most {max_length} printable characters")
    return text


def media_type(value: object) -> str:
    if not isinstance(value, str):
        raise ValidationError("media_type must be an image, video, or audio media type")
    normalized = value.strip().lower()
    if MEDIA_TYPE_PATTERN.fullmatch(normalized) is None or normalized.split("/", 1)[0] not in {
        "image",
        "video",
        "audio",
    }:
        raise ValidationError("media_type must be an image, video, or audio media type")
    return normalized


def optional_media_type(value: object | None) -> str | None:
    return None if value is None else media_type(value)


def require_matching_media_type(modality: Modality, value: str) -> None:
    if value.split("/", 1)[0] != modality.value:
        raise ValidationError("asset modality does not match media_type")


def memory_ids(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationError(f"{name} must be a sequence of memory IDs")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValidationError(f"{name} must contain non-blank memory IDs")
    return tuple(dict.fromkeys(values))


def require_aware(value: datetime | None, name: str) -> None:
    if value is not None and (
        not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None
    ):
        raise ValidationError(f"{name} must include a timezone")


def require_interval(
    start: datetime | None,
    end: datetime | None,
    start_name: str = "occurred_at",
    end_name: str = "occurred_end",
) -> None:
    require_aware(start, start_name)
    require_aware(end, end_name)
    if end is not None and (start is None or end <= start):
        raise ValidationError(f"{end_name} must be later than {start_name}")


def require_ms_range(start_ms: object, end_ms: object, name: str) -> None:
    if (
        isinstance(start_ms, bool)
        or not isinstance(start_ms, int)
        or isinstance(end_ms, bool)
        or not isinstance(end_ms, int)
        or start_ms < 0
        or end_ms <= start_ms
    ):
        raise ValidationError(f"{name} must have a positive time range")


def normalized_bounding_box(
    values: Sequence[float], name: str = "face bounding_box"
) -> tuple[float, float, float, float]:
    box = tuple(values)
    if len(box) != 4 or any(not math.isfinite(value) for value in box):
        raise ValidationError(f"{name} must contain four finite values")
    x, y, width, height = box
    if x < 0.0 or y < 0.0 or width <= 0.0 or height <= 0.0 or x + width > 1.0 or y + height > 1.0:
        raise ValidationError(f"{name} must be normalized within the frame")
    return (x, y, width, height)


def trace_number(value: object, name: str, *, maximum: float | None = None) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or value < 0.0
    ):
        raise ValidationError(f"trace {name} must be a non-negative finite number")
    if maximum is not None and value > maximum:
        raise ValidationError(f"trace {name} must not exceed one")


def commit_revision(value: object) -> str:
    normalized = nonempty_text(value, "revision").lower()
    if re.fullmatch(r"[0-9a-f]{40}", normalized) is None:
        raise ValidationError("revision must be an immutable 40-character commit hash")
    return normalized


def absolute_http_url(value: str) -> bool:
    """Check an absolute HTTP URL accepted by OpenAI-compatible clients."""
    if any(character.isspace() for character in value) or "\\" in value:
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme.casefold() in {"http", "https"}
        and parsed.hostname is not None
        and (port is None or 1 <= port <= 65_535)
    )


def server_base_url(value: str) -> str:
    """Normalize a server root whose endpoint path will be appended by the client."""
    value = nonempty_text(value, "base_url")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValidationError("base_url must be an absolute HTTP or HTTPS URL") from None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or (port is not None and not 1 <= port <= 65535)
        or parsed.query
        or parsed.fragment
        or "\\" in value
        or any(character.isspace() for character in value)
    ):
        raise ValidationError(
            "base_url must be an absolute HTTP or HTTPS URL without query or fragment"
        )
    return value.rstrip("/")
