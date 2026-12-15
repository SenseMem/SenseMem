"""Validation of caller-supplied arguments at the public boundary."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Protocol, get_args

from sensemem._validation import decode_page_cursor, encode_page_cursor
from sensemem.exceptions import ValidationError
from sensemem.spatial import RetrievalScope
from sensemem.types import AnswerPolicy, MemoryCategory

MAX_TEXT_CHARACTERS = 65_536


class _CursorRecord(Protocol):
    @property
    def created_at(self) -> datetime: ...

    @property
    def memory_id(self) -> str: ...


def validated_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be non-empty text")
    normalized = unicodedata.normalize("NFC", value.strip())
    if len(normalized) > MAX_TEXT_CHARACTERS:
        raise ValidationError(f"{name} must not exceed {MAX_TEXT_CHARACTERS} characters")
    return normalized


def validated_retrieval_scope(value: RetrievalScope | None) -> RetrievalScope | None:
    if value is not None and not isinstance(value, RetrievalScope):
        raise ValidationError("scope must be a RetrievalScope")
    return value


def validated_memory_type(value: object) -> MemoryCategory:
    if not isinstance(value, MemoryCategory):
        raise ValidationError("memory_type must be a MemoryCategory value")
    return value


def optional_memory_type(value: object) -> MemoryCategory | None:
    return None if value is None else validated_memory_type(value)


def pushed_memory_types(
    requested: MemoryCategory | frozenset[MemoryCategory] | None,
) -> frozenset[MemoryCategory] | None:
    """Return the type filter to push into the index, or None when it would filter nothing.

    A request naming every type is the unfiltered request written out, and pushing it would buy
    one index route per type for a filter that removes nothing.
    """
    if requested is None:
        return None
    pushed = frozenset({requested}) if isinstance(requested, MemoryCategory) else requested
    return None if pushed >= frozenset(MemoryCategory) else pushed


def validated_identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValidationError(f"{name} must be non-empty and trimmed")
    return value


def strict_bool(value: object, name: str) -> bool:
    """Read a switch as the boolean it is: a truthy value is a mistake, not a silent yes."""
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a boolean")
    return value


def validated_memory_ids(
    memory_ids: Sequence[str], *, deduplicate: bool = False
) -> tuple[str, ...]:
    """Validate a sequence of memory IDs, rejecting bare strings and non-iterables."""
    if isinstance(memory_ids, (str, bytes)):
        raise ValidationError("memory_ids must be a sequence of memory IDs")
    try:
        validated = (validated_identifier(memory_id, "memory_id") for memory_id in memory_ids)
        return tuple(dict.fromkeys(validated) if deduplicate else validated)
    except TypeError:
        raise ValidationError("memory_ids must be a sequence of memory IDs") from None


def memory_id_filter(memory_ids: Sequence[str] | None) -> tuple[str, ...] | None:
    """Normalize an optional `memory_ids` filter."""
    return None if memory_ids is None else validated_memory_ids(memory_ids)


def validate_limit(value: object, *, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValidationError(f"limit must be between 1 and {maximum}")


def validate_answer_policy(value: object) -> None:
    if value not in get_args(AnswerPolicy):
        raise ValidationError("answer_policy must be 'strict' or 'best_effort'")


def encode_cursor(memory: _CursorRecord) -> str:
    return encode_page_cursor(memory.created_at, memory.memory_id)


def decode_cursor(cursor: object) -> tuple[datetime, str]:
    return decode_page_cursor(cursor)


def validated_occurred_at(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError("occurred_at must include a timezone")
    return value.astimezone(timezone.utc)


def validated_occurred_end(start: datetime | None, value: datetime | None) -> datetime | None:
    end = validated_occurred_at(value)
    if end is not None and (start is None or end <= start):
        raise ValidationError("occurred_end must be later than occurred_at")
    return end


def resolved_reference_at(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError("reference_at must include a timezone")
    return value


def search_occurrence_range(
    occurred_from: datetime | None,
    occurred_until: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    bounds: list[datetime | None] = []
    for value, name in (
        (occurred_from, "occurred_from"),
        (occurred_until, "occurred_until"),
    ):
        if value is not None and (
            not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValidationError(f"{name} must include a timezone")
        bounds.append(None if value is None else value.astimezone(timezone.utc))
    start, end = bounds
    if start is not None and end is not None and end <= start:
        raise ValidationError("occurred_until must be later than occurred_from")
    return start, end


def occurrence_overlaps(
    occurred_at: datetime | None,
    occurred_end: datetime | None,
    occurred_from: datetime | None,
    occurred_until: datetime | None,
) -> bool:
    if occurred_from is None and occurred_until is None:
        return True
    if occurred_at is None:
        return False
    return (
        occurred_from is None
        or (
            occurred_end > occurred_from
            if occurred_end is not None
            else occurred_at >= occurred_from
        )
    ) and (occurred_until is None or occurred_at < occurred_until)
