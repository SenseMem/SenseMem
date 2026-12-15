"""Row accessors and the text, time, and vector encodings every table shares."""

from __future__ import annotations

import json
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

from sensemem.content import ContentPart, DerivedView
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.infrastructure.local.store.rows import (
    IndexDocument,
    StoredAsset,
    StoredEmbedding,
    StoredEntity,
    StoredEntityLink,
    StoredEntityMerge,
    StoredMemory,
    StoredProceduralSkill,
    StoredWalChunk,
    require_aware,
    searchable_document,
)

_CONTENT_PARTS = TypeAdapter(tuple[ContentPart, ...])
_DERIVED_VIEWS = TypeAdapter(tuple[DerivedView, ...])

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
    source_known_at: tuple[tuple[str, datetime], ...] = (),
) -> StoredMemory:
    if (
        not assets
        and not source_event_ids
        and len(row_text(row, "content")) + len(row_text(row, "metadata_json")) <= 2_048
    ):
        return _text_memory_from_row(row)
    return _memory_from_row(
        row,
        assets=assets,
        source_event_ids=source_event_ids,
        source_known_at=source_known_at,
    )


@lru_cache(maxsize=1_024)
def _text_memory_from_row(row: sqlite3.Row) -> StoredMemory:
    return _memory_from_row(row)


def _memory_from_row(
    row: sqlite3.Row,
    *,
    assets: tuple[StoredAsset, ...] = (),
    source_event_ids: tuple[str, ...] = (),
    source_known_at: tuple[tuple[str, datetime], ...] = (),
) -> StoredMemory:
    columns = frozenset(row.keys())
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
            source_known_at=source_known_at,
            retention_tier=row_text(row, "retention_tier"),
            place_id=optional_row_text(row, "place_id"),
            assets=assets,
            metadata_json=row_text(row, "metadata_json"),
            occurred_at=optional_datetime_from_row(row, "occurred_at"),
            occurred_end=optional_datetime_from_row(row, "occurred_end"),
            created_at=parse_datetime(row_text(row, "created_at")),
            updated_at=parse_datetime(row_text(row, "updated_at")),
            forgotten_at=optional_datetime_from_row(row, "forgotten_at"),
            valid_from=(
                optional_datetime_from_row(row, "valid_from") if "valid_from" in columns else None
            ),
            valid_until=(
                optional_datetime_from_row(row, "valid_until") if "valid_until" in columns else None
            ),
            superseded_by=(
                optional_row_text(row, "superseded_by") if "superseded_by" in columns else None
            ),
            superseded_at=(
                optional_datetime_from_row(row, "superseded_at")
                if "superseded_at" in columns
                else None
            ),
            confidence=(
                row_float(row, "confidence")
                if "confidence" in columns and row["confidence"] is not None
                else 1.0
            ),
            access_count=(
                row_int(row, "access_count")
                if "access_count" in columns and row["access_count"] is not None
                else 0
            ),
            last_accessed_at=(
                optional_datetime_from_row(row, "last_accessed_at")
                if "last_accessed_at" in columns
                else None
            ),
            spatial_json=(
                optional_row_text(row, "spatial_json") if "spatial_json" in columns else None
            ),
            derived_views=(
                _DERIVED_VIEWS.validate_json(row_text(row, "derived_views_json"))
                if "derived_views_json" in columns
                else ()
            ),
        )
    except ValueError as error:
        raise StoredDataError("stored memory is invalid") from error


def decode_derived_views(value: str) -> tuple[DerivedView, ...]:
    return _DERIVED_VIEWS.validate_json(value)


def encode_derived_views(views: Sequence[DerivedView]) -> str:
    """Serialize derived views in order; the column is their only durable form."""
    return json.dumps(
        [
            {"kind": view.kind, "text": view.text, "asset_id": view.asset_id, "source": view.source}
            for view in views
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def wal_chunk_from_row(row: sqlite3.Row) -> StoredWalChunk:
    try:
        return StoredWalChunk(
            seq=row_int(row, "seq"),
            stream_id=row_text(row, "stream_id"),
            open_event_id=row_text(row, "open_event_id"),
            occurred_at=parse_datetime(row_text(row, "occurred_at")),
            occurred_end=parse_datetime(row_text(row, "occurred_end")),
            text=row_text(row, "text"),
            metadata_json=row_text(row, "metadata_json"),
            asset_ids_json=row_text(row, "asset_ids_json"),
            embedding_blob=optional_row_blob(row, "embedding_blob"),
            status=row_text(row, "status"),
            created_at=parse_datetime(row_text(row, "created_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored wal chunk is invalid") from error


def procedural_skill_from_row(row: sqlite3.Row) -> StoredProceduralSkill:
    try:
        return StoredProceduralSkill(
            skill_id=row_text(row, "skill_id"),
            capability_kind=row_text(row, "capability_kind"),
            trigger_modalities_json=row_text(row, "trigger_modalities_json"),
            tool_name=row_text(row, "tool_name"),
            argument_template_json=row_text(row, "argument_template_json"),
            success_count=row_int(row, "success_count"),
            failure_count=row_int(row, "failure_count"),
            crystallized=bool(row_int(row, "crystallized")),
            created_at=parse_datetime(row_text(row, "created_at")),
            updated_at=parse_datetime(row_text(row, "updated_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored procedural skill is invalid") from error


def entity_link_from_row(row: sqlite3.Row) -> StoredEntityLink:
    try:
        return StoredEntityLink(
            left_entity_id=row_text(row, "left_entity_id"),
            right_entity_id=row_text(row, "right_entity_id"),
            factor_type=row_text(row, "factor_type"),
            weight=row_float(row, "weight"),
            evidence_memory_id=optional_row_text(row, "evidence_memory_id"),
            updated_at=parse_datetime(row_text(row, "updated_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored entity link is invalid") from error


def entity_merge_from_row(row: sqlite3.Row) -> StoredEntityMerge:
    try:
        return StoredEntityMerge(
            merge_id=row_text(row, "merge_id"),
            target_entity_id=row_text(row, "target_entity_id"),
            source_entity_id=row_text(row, "source_entity_id"),
            source_snapshot_json=row_text(row, "source_snapshot_json"),
            created_at=parse_datetime(row_text(row, "created_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored entity merge is invalid") from error


def asset_from_row(row: sqlite3.Row, *, include_span: bool = False) -> StoredAsset:
    try:
        return StoredAsset(
            asset_id=row_text(row, "asset_id"),
            modality=row_text(row, "modality"),
            mime_type=row_text(row, "mime_type"),
            size_bytes=int(row["size_bytes"]),
            sha256=row_text(row, "sha256"),
            relative_path=row_text(row, "relative_path"),
            name=optional_row_text(row, "name"),
            transcript=optional_row_text(row, "transcript"),
            retention_tier=row_text(row, "retention_tier"),
            duration_ms=None if row["duration_ms"] is None else int(row["duration_ms"]),
            keyframe_index_json=optional_row_text(row, "keyframe_index_json"),
            parent_asset_id=optional_row_text(row, "parent_asset_id"),
            start_ms=None if not include_span or row["start_ms"] is None else int(row["start_ms"]),
            end_ms=None if not include_span or row["end_ms"] is None else int(row["end_ms"]),
            created_at=parse_datetime(row_text(row, "created_at")),
        )
    except ValueError as error:
        raise StoredDataError("stored asset is invalid") from error


def embedding_from_row(row: sqlite3.Row) -> StoredEmbedding:
    try:
        dimension = int(row["dimension"])
        vector = row_blob(row, "vector")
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
        content=searchable_document(
            row_text(row, "content"),
            _DERIVED_VIEWS.validate_json(row_text(row, "derived_views_json")),
        ),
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


def optional_row_blob(row: sqlite3.Row, column: str) -> bytes | None:
    return None if row[column] is None else row_blob(row, column)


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


def queue_asset_entity_projection(connection: sqlite3.Connection, asset_id: str) -> None:
    """Re-enqueue memories that reference an asset whose entities just changed."""
    connection.execute(
        """
        INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
        SELECT e.embedding_id, 'upsert', ?
        FROM embeddings AS e
        WHERE EXISTS (
            SELECT 1 FROM memory_assets AS ma
            WHERE ma.memory_id = e.memory_id AND ma.asset_id = ?
        )
        ORDER BY e.embedding_id
        """,
        (datetime_text(datetime.now(timezone.utc)), asset_id),
    )
