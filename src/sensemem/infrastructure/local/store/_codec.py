"""Row accessors and the text, time, and vector encodings every table shares."""

from __future__ import annotations

import math
import sqlite3
import struct
import unicodedata
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from operator import mul
from typing import TypeVar

from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.infrastructure.local.store.rows import require_aware

SQLITE_PARAMETER_BATCH = 900
RECALL_FOLD_FUNCTION = "sensemem_fold"

_T = TypeVar("_T")


def recall_fold(value: str) -> str:
    """Fold text the one way the recall primitives compare it: NFKC, case-folded."""
    return unicodedata.normalize("NFKC", value).casefold()


def batched_ids(
    values: Sequence[_T], *, batch_size: int | None = None
) -> Iterator[tuple[Sequence[_T], str]]:
    """Yield `(slice, placeholders)` chunks within SQLite's bind-parameter budget."""
    size = SQLITE_PARAMETER_BATCH if batch_size is None else batch_size
    for offset in range(0, len(values), size):
        batch = values[offset : offset + size]
        yield batch, ", ".join("?" for _item in batch)


def row_text(row: sqlite3.Row, column: str) -> str:
    value = row[column]
    if not isinstance(value, str):
        raise StoredDataError(f"stored {column} is not text")
    return value


def optional_row_text(row: sqlite3.Row, column: str) -> str | None:
    return None if row[column] is None else row_text(row, column)


def row_blob(row: sqlite3.Row, column: str) -> bytes:
    value = row[column]
    if not isinstance(value, bytes):
        raise StoredDataError(f"stored {column} is not a BLOB")
    return value


def row_int(row: sqlite3.Row, column: str) -> int:
    value = row[column]
    if isinstance(value, bool) or not isinstance(value, int):
        raise StoredDataError(f"stored {column} is not an integer")
    return value


def row_float(row: sqlite3.Row, column: str) -> float:
    value = row[column]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StoredDataError(f"stored {column} is not a number")
    return float(value)


def require_storable_vector(values: tuple[float, ...], *, normalized: bool) -> None:
    """Check vector content once, at the boundary where it becomes authoritative."""
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("embedding values must be finite and non-empty")
    if normalized and not math.isclose(
        math.sqrt(sum(map(mul, values, values))),
        1.0,
        rel_tol=1e-4,
        abs_tol=1e-6,
    ):
        raise ValueError("normalized embedding must have unit length")


def pack_vector(values: tuple[float, ...]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def unpack_vector(value: bytes, dimension: int) -> tuple[float, ...]:
    if dimension <= 0 or len(value) != dimension * 4:
        raise StoredDataError("stored embedding dimension does not match its FP32 BLOB")
    return struct.unpack(f"<{dimension}f", value)


def datetime_text(value: datetime) -> str:
    require_aware(value, "timestamp")
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def optional_datetime_text(value: datetime | None) -> str | None:
    return None if value is None else datetime_text(value)
