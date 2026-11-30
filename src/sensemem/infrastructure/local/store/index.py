"""Embeddings, text selectors, index documents, and the durable search-index outbox."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import closing
from datetime import datetime, timezone
from typing import Literal

from sensemem.infrastructure.local.store._cache import ReadCache
from sensemem.infrastructure.local.store._codec import (
    SQLITE_PARAMETER_BATCH,
    batched_ids,
    datetime_text,
    embedding_from_row,
    index_action,
    index_document_from_row,
    optional_datetime_from_row,
    pack_vector,
    require_storable_vector,
    row_text,
    unpack_vector,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store._membership import (
    IDENTITY_MEMORIES_SQL,
    identity_projections,
)
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.infrastructure.local.store.rows import (
    IndexCandidate,
    IndexDocument,
    IndexOperation,
    StoredEmbedding,
    StoredTextSelector,
    StoredTextSpanPiece,
    require_identifier,
)


def write_embedding(
    connection: sqlite3.Connection,
    embedding: StoredEmbedding,
) -> None:
    _write_embedding(connection, embedding, parent_content=None)


def write_embeddings(
    connection: sqlite3.Connection,
    embeddings: Sequence[StoredEmbedding],
) -> None:
    """Reuse one parent's selector source across its consecutive keys in this transaction."""
    parent_id: str | None = None
    parent_content: tuple[str, str] | None = None
    for embedding in embeddings:
        if embedding.memory_id != parent_id:
            parent_content = None
        parent_content = _write_embedding(connection, embedding, parent_content=parent_content)
        parent_id = embedding.memory_id


def _write_embedding(
    connection: sqlite3.Connection,
    embedding: StoredEmbedding,
    *,
    parent_content: tuple[str, str] | None,
) -> tuple[str, str] | None:
    # The only place a caller-supplied vector reaches the authoritative table, and so the only
    # place its content is checked. See StoredEmbedding for why hydration does not repeat this.
    require_storable_vector(embedding.values, normalized=embedding.normalized)
    connection.execute(
        """
        INSERT INTO embeddings (
            embedding_id, memory_id, object_part, model_id, space_id, task,
            dimension, normalized, vector, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (embedding_id) DO UPDATE SET
            memory_id = excluded.memory_id,
            object_part = excluded.object_part,
            model_id = excluded.model_id,
            space_id = excluded.space_id,
            task = excluded.task,
            dimension = excluded.dimension,
            normalized = excluded.normalized,
            vector = excluded.vector,
            created_at = excluded.created_at
        """,
        (
            embedding.embedding_id,
            embedding.memory_id,
            embedding.object_part,
            embedding.model_id,
            embedding.space_id,
            embedding.task,
            len(embedding.values),
            int(embedding.normalized),
            pack_vector(embedding.values),
            datetime_text(embedding.created_at),
        ),
    )
    connection.execute(
        "DELETE FROM embedding_text_selectors WHERE embedding_id = ?",
        (embedding.embedding_id,),
    )
    if not embedding.text_selectors:
        return parent_content
    if parent_content is None:
        row = connection.execute(
            "SELECT content FROM memory_records WHERE memory_id = ?",
            (embedding.memory_id,),
        ).fetchone()
        if row is None:
            raise ValueError("text selectors require an existing parent memory")
        content = row_text(row, "content")
        parent_content = (content, hashlib.sha256(content.encode("utf-8")).hexdigest())
    content, parent_digest = parent_content
    for selector_position, selector in enumerate(embedding.text_selectors):
        if selector.parent_content_sha256 != parent_digest:
            raise ValueError("text selector parent digest does not match stored content")
        source_pieces = tuple(
            content[piece.start_codepoint : piece.end_codepoint] for piece in selector.pieces
        )
        for piece, source_text in zip(selector.pieces, source_pieces, strict=True):
            if hashlib.sha256(source_text.encode("utf-8")).hexdigest() != piece.piece_sha256:
                raise ValueError("text selector piece does not match stored content")
        embedding_input = (
            source_pieces[0]
            if len(source_pieces) == 1
            else f"{source_pieces[0]}\n\n{source_pieces[1]}"
        )
        if (
            hashlib.sha256(embedding_input.encode("utf-8")).hexdigest()
            != selector.embedding_input_sha256
        ):
            raise ValueError("text selector does not reconstruct its embedding input")
        connection.execute(
            """
            INSERT INTO embedding_text_selectors (
                embedding_id, selector_position, parent_content_sha256,
                embedding_input_sha256, recipe_version
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                embedding.embedding_id,
                selector_position,
                selector.parent_content_sha256,
                selector.embedding_input_sha256,
                selector.recipe_version,
            ),
        )
        for piece_position, piece in enumerate(selector.pieces):
            connection.execute(
                """
                INSERT INTO embedding_text_span_pieces (
                    embedding_id, selector_position, piece_position, role,
                    start_codepoint, end_codepoint, piece_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    embedding.embedding_id,
                    selector_position,
                    piece_position,
                    piece.role,
                    piece.start_codepoint,
                    piece.end_codepoint,
                    piece.piece_sha256,
                ),
            )
    return parent_content


def queue_asset_identity_projection(connection: sqlite3.Connection, asset_id: str) -> None:
    """Re-enqueue the memories that already reference an asset whose people just became known.

    Speech and face analysis usually run while the memory is being written, but a caller can also
    ask for either after the fact, and then the indexed identity projection of an already-indexed
    memory is out of date the moment the observations land.
    """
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


def queue_identity_projection(connection: sqlite3.Connection, identity_id: str) -> None:
    """Re-enqueue every memory whose indexed identity projection this identity appears in.

    Merging, splitting and erasing an identity all re-point the rows the projection reads, and
    none of them touches the embeddings, so nothing else would tell the index its filter field
    is now wrong. Called before the re-pointing, while the rows still name this identity.
    """
    connection.execute(
        f"""
        INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
        SELECT e.embedding_id, 'upsert', ?
        FROM embeddings AS e
        WHERE e.memory_id IN ({IDENTITY_MEMORIES_SQL})
        ORDER BY e.embedding_id
        """,
        (datetime_text(datetime.now(timezone.utc)), identity_id, identity_id, identity_id),
    )


def queue_memory_embeddings(
    connection: sqlite3.Connection,
    memory_id: str,
    *,
    exclude: set[str],
) -> None:
    embedding_ids = connection.execute(
        "SELECT embedding_id FROM embeddings WHERE memory_id = ? ORDER BY embedding_id",
        (memory_id,),
    ).fetchall()
    now = datetime_text(datetime.now(timezone.utc))
    connection.executemany(
        """
        INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
        VALUES (?, 'upsert', ?)
        """,
        (
            (row_text(row, "embedding_id"), now)
            for row in embedding_ids
            if row_text(row, "embedding_id") not in exclude
        ),
    )


class IndexOutbox:
    """FP32 embeddings, text selectors, and the outbox the Zvec projection replays."""

    def __init__(
        self,
        *,
        connections: Connections,
    ) -> None:
        self._connections = connections
        self._candidate_cache: ReadCache[IndexCandidate] = ReadCache(1_024)

    def write_embedding(self, embedding: StoredEmbedding) -> bool:
        """Create or update one authoritative vector and enqueue its index mutation."""
        with self._connections.transaction() as connection:
            created = (
                connection.execute(
                    "SELECT 1 FROM embeddings WHERE embedding_id = ?",
                    (embedding.embedding_id,),
                ).fetchone()
                is None
            )
            write_embedding(connection, embedding)
        return created

    def read_embedding(self, embedding_id: str) -> StoredEmbedding | None:
        """Return one authoritative FP32 embedding."""
        require_identifier(embedding_id, "embedding_id")
        with self._connections.connection() as connection:
            row = connection.execute(
                """
                SELECT embedding_id, memory_id, object_part, model_id, space_id, task,
                       dimension, normalized, vector, created_at
                FROM embeddings
                WHERE embedding_id = ?
                """,
                (embedding_id,),
            ).fetchone()
        return None if row is None else embedding_from_row(row)

    def read_text_selectors(
        self,
        embedding_ids: Sequence[str],
    ) -> dict[str, tuple[StoredTextSelector, ...]]:
        """Read exact text selectors for a bounded embedding-ID batch."""
        if not embedding_ids:
            return {}
        for embedding_id in embedding_ids:
            require_identifier(embedding_id, "embedding_id")
        selector_rows: list[sqlite3.Row] = []
        piece_rows: list[sqlite3.Row] = []
        with self._connections.connection() as connection:
            for batch, placeholders in batched_ids(
                embedding_ids, batch_size=SQLITE_PARAMETER_BATCH
            ):
                selector_rows.extend(
                    connection.execute(
                        f"""
                        SELECT embedding_id, selector_position, parent_content_sha256,
                               embedding_input_sha256, recipe_version
                        FROM embedding_text_selectors
                        WHERE embedding_id IN ({placeholders})
                        ORDER BY embedding_id, selector_position
                        """,
                        tuple(batch),
                    ).fetchall()
                )
                piece_rows.extend(
                    connection.execute(
                        f"""
                        SELECT embedding_id, selector_position, piece_position, role,
                               start_codepoint, end_codepoint, piece_sha256
                        FROM embedding_text_span_pieces
                        WHERE embedding_id IN ({placeholders})
                        ORDER BY embedding_id, selector_position, piece_position
                        """,
                        tuple(batch),
                    ).fetchall()
                )
        pieces: dict[tuple[str, int], list[StoredTextSpanPiece]] = {}
        for row in piece_rows:
            key = (row_text(row, "embedding_id"), int(row["selector_position"]))
            raw_role = row_text(row, "role")
            role: Literal["context", "body"]
            if raw_role == "context":
                role = "context"
            elif raw_role == "body":
                role = "body"
            else:
                raise StoredDataError("embedding text span piece role is invalid")
            pieces.setdefault(key, []).append(
                StoredTextSpanPiece(
                    role=role,
                    start_codepoint=int(row["start_codepoint"]),
                    end_codepoint=int(row["end_codepoint"]),
                    piece_sha256=row_text(row, "piece_sha256"),
                )
            )
        grouped: dict[str, list[StoredTextSelector]] = {}
        for row in selector_rows:
            embedding_id = row_text(row, "embedding_id")
            position = int(row["selector_position"])
            selector_pieces = tuple(pieces.get((embedding_id, position), ()))
            if not selector_pieces:
                continue
            grouped.setdefault(embedding_id, []).append(
                StoredTextSelector(
                    parent_content_sha256=row_text(row, "parent_content_sha256"),
                    embedding_input_sha256=row_text(row, "embedding_input_sha256"),
                    recipe_version=row_text(row, "recipe_version"),
                    pieces=selector_pieces,
                )
            )
        return {
            embedding_id: tuple(grouped.get(embedding_id, ())) for embedding_id in embedding_ids
        }

    def read_index_documents(
        self,
        embedding_ids: Sequence[str],
    ) -> tuple[IndexDocument, ...]:
        """Hydrate existing index payloads on one connection, preserving input order."""
        if not embedding_ids:
            return ()
        for embedding_id in embedding_ids:
            require_identifier(embedding_id, "embedding_id")
        rows = []
        with self._connections.connection() as connection:
            for batch, placeholders in batched_ids(
                embedding_ids, batch_size=SQLITE_PARAMETER_BATCH
            ):
                rows.extend(
                    connection.execute(
                        f"""
                        SELECT e.embedding_id, e.memory_id, e.object_part, e.model_id, e.space_id,
                               e.task, e.dimension, e.normalized, e.vector, e.created_at,
                               m.content, m.metadata_json, m.memory_type,
                               m.occurred_at, m.occurred_end, m.place_id
                        FROM embeddings AS e
                        JOIN memory_records AS m ON m.memory_id = e.memory_id
                        WHERE e.embedding_id IN ({placeholders})
                        """,
                        tuple(batch),
                    ).fetchall()
                )
            identity_ids = identity_projections(
                connection,
                tuple({row_text(row, "memory_id") for row in rows}),
            )
        by_id: dict[str, IndexDocument] = {}
        for row in rows:
            document = index_document_from_row(row, identity_ids)
            by_id[document.embedding.embedding_id] = document
        return tuple(by_id[embedding_id] for embedding_id in embedding_ids if embedding_id in by_id)

    def read_index_candidates(
        self,
        embedding_ids: Sequence[str],
    ) -> tuple[IndexCandidate, ...]:
        """Project indexed embeddings onto the columns ranking reads, preserving input order."""
        if not embedding_ids:
            return ()
        for embedding_id in embedding_ids:
            require_identifier(embedding_id, "embedding_id")
        self._connections.require_open()
        generation = self._connections.read_generation
        if generation is not None:
            cached = self._candidate_cache.get(embedding_ids, generation=generation)
            if cached is not None:
                return cached
        rows: list[sqlite3.Row] = []
        with self._connections.connection() as connection:
            for batch, placeholders in batched_ids(
                embedding_ids, batch_size=SQLITE_PARAMETER_BATCH
            ):
                rows.extend(
                    connection.execute(
                        f"""
                        SELECT e.embedding_id, e.memory_id, m.occurred_at, m.occurred_end
                        FROM embeddings AS e
                        JOIN memory_records AS m ON m.memory_id = e.memory_id
                        WHERE e.embedding_id IN ({placeholders})
                        """,
                        tuple(batch),
                    ).fetchall()
                )
        # Decoding holds no SQLite state; return the exclusive connection before doing it.
        by_id: dict[str, IndexCandidate] = {}
        for row in rows:
            candidate = IndexCandidate(
                embedding_id=row_text(row, "embedding_id"),
                memory_id=row_text(row, "memory_id"),
                occurred_at=optional_datetime_from_row(row, "occurred_at"),
                occurred_end=optional_datetime_from_row(row, "occurred_end"),
            )
            by_id[candidate.embedding_id] = candidate
        candidates = tuple(
            by_id[embedding_id] for embedding_id in embedding_ids if embedding_id in by_id
        )
        if generation is not None and generation == self._connections.read_generation:
            self._candidate_cache.put(
                ((candidate.embedding_id, candidate) for candidate in candidates),
                generation=generation,
            )
        return candidates

    def read_memory_index_documents(
        self,
        memory_ids: Sequence[str],
    ) -> tuple[IndexDocument, ...]:
        """Hydrate every embedding for each memory, preserving memory and part order."""
        if not memory_ids:
            return ()
        for memory_id in memory_ids:
            require_identifier(memory_id, "memory_id")
        rows = []
        with self._connections.connection() as connection:
            for batch, placeholders in batched_ids(memory_ids, batch_size=SQLITE_PARAMETER_BATCH):
                rows.extend(
                    connection.execute(
                        f"""
                        SELECT e.embedding_id, e.memory_id, e.object_part, e.model_id, e.space_id,
                               e.task, e.dimension, e.normalized, e.vector, e.created_at,
                               m.content, m.metadata_json, m.memory_type,
                               m.occurred_at, m.occurred_end, m.place_id
                        FROM embeddings AS e
                        JOIN memory_records AS m ON m.memory_id = e.memory_id
                        WHERE e.memory_id IN ({placeholders})
                        ORDER BY e.object_part, e.embedding_id
                        """,
                        tuple(batch),
                    ).fetchall()
                )
            identity_ids = identity_projections(connection, memory_ids)
        by_memory: dict[str, list[IndexDocument]] = {}
        for row in rows:
            document = index_document_from_row(row, identity_ids)
            by_memory.setdefault(document.embedding.memory_id, []).append(document)
        return tuple(
            document for memory_id in memory_ids for document in by_memory.get(memory_id, ())
        )

    def iter_memory_embedding_vectors(
        self,
        memory_ids: Sequence[str],
        *,
        space_id: str,
        task: str,
    ) -> Generator[tuple[str, tuple[float, ...]], None, None]:
        """Stream matching vectors without hydrating parent memories or index payloads.

        The repeated memory ID is intentional: one memory can have an aggregate embedding and
        several retrieval-part embeddings. Callers that score parent memories must consider every
        row and reduce them under their own scoring rule.
        """
        with closing(
            self.iter_memory_embedding_parts(memory_ids, space_id=space_id, task=task)
        ) as parts:
            for memory_id, _embedding_id, vector in parts:
                yield memory_id, unpack_vector(vector, len(vector) // 4)

    def iter_memory_embedding_parts(
        self,
        memory_ids: Sequence[str],
        *,
        space_id: str,
        task: str,
    ) -> Generator[tuple[str, str, bytes], None, None]:
        """Stream vector identities and FP32 buffers in deterministic order from one snapshot."""
        if not memory_ids:
            return
        for memory_id in memory_ids:
            require_identifier(memory_id, "memory_id")
        require_identifier(space_id, "space_id")
        require_identifier(task, "task")
        with self._connections.read_transaction() as connection:
            for batch, placeholders in batched_ids(memory_ids, batch_size=SQLITE_PARAMETER_BATCH):
                rows = connection.execute(
                    f"""
                    SELECT memory_id, embedding_id, dimension, vector
                    FROM embeddings
                    WHERE memory_id IN ({placeholders})
                      AND space_id = ? AND task = ?
                    ORDER BY object_part, embedding_id
                    """,
                    (*batch, space_id, task),
                )
                for row in rows:
                    vector = row["vector"]
                    if not isinstance(vector, bytes):
                        raise StoredDataError("stored embedding vector is not a BLOB")
                    dimension = int(row["dimension"])
                    if dimension <= 0 or len(vector) != dimension * 4:
                        raise StoredDataError(
                            "stored embedding dimension does not match its FP32 BLOB"
                        )
                    yield (
                        row_text(row, "memory_id"),
                        row_text(row, "embedding_id"),
                        vector,
                    )

    def pending_index_operations(
        self, *, limit: int = 100, after: int = 0
    ) -> tuple[IndexOperation, ...]:
        """Read queued mutations with an operation id above after, without acknowledging them.

        Operation ids are AUTOINCREMENT and rows only ever leave through acknowledgement, so the
        cursor is exact: a caller that has applied every row up to after reads exactly the rest.
        """
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise ValueError("after must be a non-negative integer")
        with self._connections.connection() as connection:
            rows = connection.execute(
                """
                SELECT operation_id, embedding_id, action
                FROM search_index_queue
                WHERE operation_id > ?
                ORDER BY operation_id
                LIMIT ?
                """,
                (after, limit),
            ).fetchall()
        return tuple(
            IndexOperation(
                operation_id=int(row["operation_id"]),
                embedding_id=row_text(row, "embedding_id"),
                action=index_action(row),
            )
            for row in rows
        )

    def acknowledge_index_operations(self, operations: Sequence[IndexOperation]) -> int:
        """Remove exactly the operations made durable by the search index."""
        if not operations:
            return 0
        operation_ids = [operation.operation_id for operation in operations]
        if len(set(operation_ids)) != len(operation_ids):
            raise ValueError("operation IDs must be unique")
        with self._connections.transaction() as connection:
            cursor = connection.executemany(
                """
                DELETE FROM search_index_queue
                WHERE operation_id = ? AND embedding_id = ? AND action = ?
                """,
                (
                    (operation.operation_id, operation.embedding_id, operation.action)
                    for operation in operations
                ),
            )
        return cursor.rowcount

    def queue_all_embeddings(self) -> int:
        """Append one upsert per vector for a full search-index rebuild."""
        with self._connections.transaction() as connection:
            now = datetime_text(datetime.now(timezone.utc))
            cursor = connection.execute(
                """
                INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
                SELECT embeddings.embedding_id, 'upsert', ?
                FROM embeddings
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM search_index_queue
                    WHERE search_index_queue.embedding_id = embeddings.embedding_id
                      AND search_index_queue.action = 'upsert'
                )
                ORDER BY embeddings.embedding_id
                """,
                (now,),
            )
        return cursor.rowcount
