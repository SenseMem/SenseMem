"""Durable SQLite projection of embeddings for rebuildable ZvecIndex recovery."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from sensemem.infrastructure.local.store._codec import (
    batched_ids,
    optional_row_text,
    pack_vector,
    require_storable_vector,
    row_blob,
    row_int,
    row_text,
    unpack_vector,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.infrastructure.local.store.rows import (
    IndexDocument,
    StoredEmbedding,
    require_aware,
    require_identifier,
)

_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _datetime_to_ns(value: datetime) -> int:
    require_aware(value, "timestamp")
    delta = value.astimezone(timezone.utc) - _UNIX_EPOCH
    return ((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000


def _optional_datetime_to_ns(value: datetime | None) -> int | None:
    return None if value is None else _datetime_to_ns(value)


def _ns_to_datetime(ns: int) -> datetime:
    return _UNIX_EPOCH + timedelta(microseconds=ns // 1_000)


def _optional_ns_to_datetime(row: sqlite3.Row, column: str) -> datetime | None:
    raw = row[column]
    if raw is None:
        return None
    return _ns_to_datetime(row_int(row, column))


def _document_from_row(row: sqlite3.Row) -> IndexDocument:
    try:
        dimension = row_int(row, "dimension")
        values = unpack_vector(row_blob(row, "vector_blob"), dimension)
        embedding = StoredEmbedding(
            embedding_id=row_text(row, "embedding_id"),
            memory_id=row_text(row, "span_id"),
            values=values,
            model_id=row_text(row, "model_id"),
            space_id=row_text(row, "space_id"),
            task=row_text(row, "task"),
            created_at=_ns_to_datetime(row_int(row, "created_at_ns")),
        )
        return IndexDocument(
            embedding=embedding,
            content=row_text(row, "content"),
            metadata_json=row_text(row, "metadata_json"),
            memory_type=row_text(row, "memory_type"),
            occurred_at=_optional_ns_to_datetime(row, "occurred_at"),
            occurred_end=_optional_ns_to_datetime(row, "occurred_end"),
            place_id=optional_row_text(row, "place_id"),
        )
    except ValueError as error:
        raise StoredDataError("stored embedding document is invalid") from error


class EmbeddingProjectionStore:
    """Authoritative SQLite store for rebuildable `IndexDocument` vectors and payloads."""

    def __init__(self, connections: Connections) -> None:
        self._connections = connections

    def upsert(self, documents: Sequence[IndexDocument]) -> None:
        """Insert or update `IndexDocument` rows in a single SQLite transaction."""
        if not documents:
            return
        rows: list[tuple[object, ...]] = []
        for doc in documents:
            emb = doc.embedding
            require_storable_vector(emb.values, normalized=emb.normalized)
            rows.append(
                (
                    emb.embedding_id,
                    emb.memory_id,
                    emb.model_id,
                    emb.space_id,
                    emb.task,
                    len(emb.values),
                    pack_vector(emb.values),
                    doc.content,
                    doc.metadata_json,
                    doc.memory_type,
                    _optional_datetime_to_ns(doc.occurred_at),
                    _optional_datetime_to_ns(doc.occurred_end),
                    doc.place_id,
                    _datetime_to_ns(emb.created_at),
                )
            )
        with self._connections.transaction() as connection:
            connection.executemany(
                """
                INSERT INTO embeddings (
                    embedding_id, span_id, model_id, space_id, task,
                    dimension, vector_blob, content, metadata_json,
                    memory_type, occurred_at, occurred_end, place_id, created_at_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (embedding_id) DO UPDATE SET
                    span_id = excluded.span_id,
                    model_id = excluded.model_id,
                    space_id = excluded.space_id,
                    task = excluded.task,
                    dimension = excluded.dimension,
                    vector_blob = excluded.vector_blob,
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    memory_type = excluded.memory_type,
                    occurred_at = excluded.occurred_at,
                    occurred_end = excluded.occurred_end,
                    place_id = excluded.place_id,
                    created_at_ns = excluded.created_at_ns
                """,
                rows,
            )

    def delete_for_span(self, span_id: str) -> tuple[str, ...]:
        """Delete all embeddings for `span_id` and return the deleted `embedding_id`s."""
        require_identifier(span_id, "span_id")
        with self._connections.transaction() as connection:
            id_rows = connection.execute(
                "SELECT embedding_id FROM embeddings WHERE span_id = ? ORDER BY embedding_id ASC",
                (span_id,),
            ).fetchall()
            deleted_ids = tuple(row_text(row, "embedding_id") for row in id_rows)
            if deleted_ids:
                connection.execute("DELETE FROM embeddings WHERE span_id = ?", (span_id,))
        return deleted_ids

    def delete_for_plugin_derived_views(self, plugin_id: str) -> tuple[str, ...]:
        """Delete derived-view embeddings authored by `plugin_id` and return deleted IDs."""
        require_identifier(plugin_id, "plugin_id")
        escaped = plugin_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        id_pattern = f"%:dv:{escaped}:%"
        meta_pattern = f"%{escaped}%"
        with self._connections.transaction() as connection:
            rows = connection.execute(
                """
                SELECT embedding_id, metadata_json
                FROM embeddings
                WHERE span_id || '' != ''
                  AND (
                    embedding_id LIKE ? ESCAPE '\\'
                    OR metadata_json LIKE ? ESCAPE '\\'
                  )
                ORDER BY embedding_id ASC
                """,
                (id_pattern, meta_pattern),
            ).fetchall()
            matched_ids: list[str] = []
            for row in rows:
                emb_id = row_text(row, "embedding_id")
                raw_meta = row_text(row, "metadata_json")
                is_match = False
                if ":dv:" in emb_id:
                    tail = emb_id.split(":dv:", 1)[1]
                    if ":" in tail and tail.rsplit(":", 1)[0] == plugin_id:
                        is_match = True
                if not is_match and raw_meta:
                    try:
                        decoded = json.loads(raw_meta)
                    except ValueError:
                        decoded = None
                    if isinstance(decoded, dict) and decoded.get("plugin_id") == plugin_id:
                        is_match = True
                if is_match:
                    matched_ids.append(emb_id)
            if matched_ids:
                for batch, placeholders in batched_ids(matched_ids):
                    connection.execute(
                        f"DELETE FROM embeddings WHERE embedding_id IN ({placeholders})",
                        tuple(batch),
                    )
        return tuple(matched_ids)

    def delete_by_ids(self, embedding_ids: Sequence[str]) -> int:
        """Delete embeddings matching `embedding_ids` and return the deleted row count."""
        if not embedding_ids:
            return 0
        unique_ids: list[str] = []
        seen: set[str] = set()
        for embedding_id in embedding_ids:
            require_identifier(embedding_id, "embedding_id")
            if embedding_id not in seen:
                seen.add(embedding_id)
                unique_ids.append(embedding_id)
        deleted = 0
        with self._connections.transaction() as connection:
            for batch, placeholders in batched_ids(unique_ids):
                cursor = connection.execute(
                    f"DELETE FROM embeddings WHERE embedding_id IN ({placeholders})",
                    tuple(batch),
                )
                deleted += max(cursor.rowcount, 0)
        return deleted

    def list_documents(self) -> tuple[IndexDocument, ...]:
        """Load every stored embedding as an `IndexDocument` for `ZvecIndex.rebuild()`."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT embedding_id, span_id, model_id, space_id, task,
                       dimension, vector_blob, content, metadata_json,
                       memory_type, occurred_at, occurred_end, place_id, created_at_ns
                FROM embeddings
                ORDER BY created_at_ns ASC, embedding_id ASC
                """
            ).fetchall()
        return tuple(_document_from_row(row) for row in rows)

    def list_embedding_ids(self, span_id: str) -> tuple[str, ...]:
        """Return ordered `embedding_id`s associated with `span_id`."""
        require_identifier(span_id, "span_id")
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                "SELECT embedding_id FROM embeddings WHERE span_id = ? ORDER BY embedding_id ASC",
                (span_id,),
            ).fetchall()
        return tuple(row_text(row, "embedding_id") for row in rows)

    def count(self) -> int:
        """Return total number of stored embeddings."""
        with self._connections.read_transaction() as connection:
            row = connection.execute("SELECT COUNT(*) AS cnt FROM embeddings").fetchone()
        return 0 if row is None else row_int(row, "cnt")
