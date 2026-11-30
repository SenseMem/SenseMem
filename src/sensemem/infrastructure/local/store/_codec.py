"""Row accessors and the text, time, and vector encodings every table shares."""

from __future__ import annotations

import math
import sqlite3
import struct
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from functools import lru_cache
from operator import mul
from typing import Literal, TypeVar

from pydantic import TypeAdapter

from sensemem.content import ContentPart
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.infrastructure.local.store.rows import (
    IndexDocument,
    StoredAsset,
    StoredEmbedding,
    StoredEntity,
    StoredMemory,
    require_aware,
)

_CONTENT_PARTS = TypeAdapter(tuple[ContentPart, ...])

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
        if batch:
            yield batch, ", ".join("?" for _item in batch)


def prepare_write_batch(
    memories: Iterable[StoredMemory],
    embeddings: Iterable[StoredEmbedding],
) -> tuple[
    tuple[StoredMemory, ...],
    tuple[StoredEmbedding, ...],
    dict[str, set[str]],
]:
    supplied_memories = tuple(memories)
    supplied_embeddings = tuple(embeddings)
    memory_ids = [memory.memory_id for memory in supplied_memories]
    memory_id_set = set(memory_ids)
    if len(memory_id_set) != len(memory_ids):
        raise ValueError("memory IDs must be unique")
    if any(embedding.memory_id not in memory_id_set for embedding in supplied_embeddings):
        raise ValueError("all embeddings must belong to a written memory")
    embedding_ids = [embedding.embedding_id for embedding in supplied_embeddings]
    if len(set(embedding_ids)) != len(embedding_ids):
        raise ValueError("embedding IDs must be unique")
    supplied_by_memory: dict[str, set[str]] = {memory_id: set() for memory_id in memory_ids}
    for embedding in supplied_embeddings:
        supplied_by_memory[embedding.memory_id].add(embedding.embedding_id)
    return supplied_memories, supplied_embeddings, supplied_by_memory


def entity_from_row(row: sqlite3.Row) -> StoredEntity:
    try:
        return StoredEntity(
            entity_id=row_text(row, "entity_id"),
            label=optional_row_text(row, "label"),
            state_json=row_text(row, "state_json"),
            created_at=parse_datetime(row_text(row, "created_at")),
            updated_at=parse_datetime(row_text(row, "updated_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored entity is invalid") from error


def memory_from_row(
    row: sqlite3.Row,
    *,
    assets: tuple[StoredAsset, ...] = (),
    source_event_ids: tuple[str, ...] = (),
) -> StoredMemory:
    if (
        not assets
        and not source_event_ids
        and len(row_text(row, "content")) + len(row_text(row, "metadata_json")) <= 2_048
    ):
        return _text_memory_from_row(row)
    return _memory_from_row(row, assets=assets, source_event_ids=source_event_ids)


@lru_cache(maxsize=1_024)
def _text_memory_from_row(row: sqlite3.Row) -> StoredMemory:
    return _memory_from_row(row)


def _memory_from_row(
    row: sqlite3.Row,
    *,
    assets: tuple[StoredAsset, ...] = (),
    source_event_ids: tuple[str, ...] = (),
) -> StoredMemory:
    try:
        return StoredMemory(
            memory_id=row_text(row, "memory_id"),
            content=row_text(row, "content"),
            parts=_CONTENT_PARTS.validate_json(row_text(row, "parts_json")),
            modality=row_text(row, "modality"),
            memory_type=row_text(row, "memory_type"),
            event_level=row_text(row, "event_level"),
            stream_id=optional_row_text(row, "stream_id"),
            source_event_ids=source_event_ids,
            retention_tier=row_text(row, "retention_tier"),
            place_id=optional_row_text(row, "place_id"),
            assets=assets,
            metadata_json=row_text(row, "metadata_json"),
            occurred_at=optional_datetime_from_row(row, "occurred_at"),
            occurred_end=optional_datetime_from_row(row, "occurred_end"),
            created_at=parse_datetime(row_text(row, "created_at")),
            updated_at=parse_datetime(row_text(row, "updated_at")),
            forgotten_at=optional_datetime_from_row(row, "forgotten_at"),
        )
    except ValueError as error:
        raise StoredDataError("stored memory is invalid") from error


def asset_from_row(row: sqlite3.Row) -> StoredAsset:
    keys = row.keys()
    try:
        return StoredAsset(
            asset_id=row_text(row, "asset_id"),
            modality=row_text(row, "modality"),
            mime_type=row_text(row, "mime_type"),
            size_bytes=int(row["size_bytes"]),
            sha256=row_text(row, "sha256"),
            relative_path=row_text(row, "relative_path"),
            name=None if row["name"] is None else row_text(row, "name"),
            transcript=(None if row["transcript"] is None else row_text(row, "transcript")),
            retention_tier=(
                row_text(row, "retention_tier") if "retention_tier" in keys else "hot"
            ),
            duration_ms=(
                None
                if "duration_ms" not in keys or row["duration_ms"] is None
                else int(row["duration_ms"])
            ),
            keyframe_index_json=(
                None
                if "keyframe_index_json" not in keys
                else optional_row_text(row, "keyframe_index_json")
            ),
            parent_asset_id=(
                None if "parent_asset_id" not in keys else optional_row_text(row, "parent_asset_id")
            ),
            start_ms=(
                None
                if "start_ms" not in keys or row["start_ms"] is None
                else int(row["start_ms"])
            ),
            end_ms=(
                None if "end_ms" not in keys or row["end_ms"] is None else int(row["end_ms"])
            ),
            created_at=parse_datetime(row_text(row, "created_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored asset is invalid") from error


def embedding_from_row(row: sqlite3.Row) -> StoredEmbedding:
    try:
        dimension = int(row["dimension"])
        vector = row["vector"]
        if not isinstance(vector, bytes):
            raise StoredDataError("stored embedding vector is not a BLOB")
        return StoredEmbedding(
            embedding_id=row_text(row, "embedding_id"),
            memory_id=row_text(row, "memory_id"),
            object_part=int(row["object_part"]),
            model_id=row_text(row, "model_id"),
            space_id=row_text(row, "space_id"),
            task=row_text(row, "task"),
            values=unpack_vector(vector, dimension),
            normalized=bool(int(row["normalized"])),
            created_at=parse_datetime(row_text(row, "created_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored embedding is invalid") from error


def index_document_from_row(
    row: sqlite3.Row,
    entity_ids: Mapping[str, tuple[str, ...]],
) -> IndexDocument:
    return IndexDocument(
        embedding=embedding_from_row(row),
        content=row_text(row, "content"),
        metadata_json=row_text(row, "metadata_json"),
        memory_type=row_text(row, "memory_type"),
        occurred_at=optional_datetime_from_row(row, "occurred_at"),
        occurred_end=optional_datetime_from_row(row, "occurred_end"),
        place_id=optional_row_text(row, "place_id"),
        entity_ids=entity_ids.get(row_text(row, "memory_id"), ()),
    )


def index_action(row: sqlite3.Row) -> Literal["upsert", "delete"]:
    action = row_text(row, "action")
    if action == "upsert":
        return "upsert"
    if action == "delete":
        return "delete"
    raise StoredDataError(f"invalid queued index action: {action}")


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


def normalized_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    normalized = tuple(float(value) for value in values)
    if not normalized or any(not math.isfinite(value) for value in normalized):
        raise ValueError(f"{name} must contain finite values")
    norm = math.sqrt(sum(value * value for value in normalized))
    if norm <= 0:
        raise ValueError(f"{name} must have non-zero magnitude")
    return tuple(value / norm for value in normalized)


def datetime_text(value: datetime) -> str:
    require_aware(value, "timestamp")
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def optional_datetime_text(value: datetime | None) -> str | None:
    return None if value is None else datetime_text(value)


def optional_datetime_from_row(row: sqlite3.Row, column: str) -> datetime | None:
    value = row[column]
    return None if value is None else parse_datetime(row_text(row, column))


def parse_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise StoredDataError("stored timestamp is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise StoredDataError("stored timestamp has no timezone")
    return parsed
