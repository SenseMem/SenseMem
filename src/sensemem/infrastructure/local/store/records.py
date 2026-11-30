"""Memory records: writing, reading, listing, timeline queries, and cascade deletion."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterable, Sequence
from datetime import datetime

from sensemem.infrastructure.local.store._cache import ReadCache
from sensemem.infrastructure.local.store._codec import (
    SQLITE_PARAMETER_BATCH,
    asset_from_row,
    batched_ids,
    datetime_text,
    memory_from_row,
    optional_datetime_text,
    prepare_write_batch,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.errors import LocalStoreCapacityError
from sensemem.infrastructure.local.store.index import queue_memory_embeddings, write_embeddings
from sensemem.infrastructure.local.store.media import (
    commit_speech_plans,
    read_unreferenced_assets,
    write_asset,
)
from sensemem.infrastructure.local.store.rows import (
    EVENT_LEVELS,
    RETENTION_TIERS,
    SpeechPlan,
    StoredAsset,
    StoredEmbedding,
    StoredMemory,
    require_aware,
    require_identifier,
    require_optional_identifier,
)

MAX_PENDING_CAPTURES = 10_000

_MEMORY_COLUMNS = """
    memory_id, content, parts_json, modality, memory_type,
    event_level, stream_id, retention_tier, metadata_json,
    occurred_at, occurred_end, created_at, updated_at, place_id, forgotten_at
"""


def enqueue_capture(connection: sqlite3.Connection, memory_id: str, enqueued_at: datetime) -> None:
    """Queue a captured memory for settlement; one already waiting keeps its earlier slot."""
    if (
        connection.execute(
            "SELECT 1 FROM capture_queue WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        is not None
    ):
        return
    if (
        connection.execute("SELECT count(*) FROM capture_queue").fetchone()[0]
        >= MAX_PENDING_CAPTURES
    ):
        raise LocalStoreCapacityError(
            "pending capture capacity exceeded; settle existing captures before retrying"
        )
    connection.execute(
        """
        INSERT INTO capture_queue (memory_id, enqueued_at) VALUES (?, ?)
        ON CONFLICT (memory_id) DO NOTHING
        """,
        (memory_id, datetime_text(enqueued_at)),
    )


def _read_source_event_ids(
    connection: sqlite3.Connection,
    memory_ids: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    unique_ids = tuple(dict.fromkeys(memory_ids))
    if not unique_ids:
        return {}
    collected: dict[str, list[str]] = {memory_id: [] for memory_id in unique_ids}
    for batch, placeholders in batched_ids(unique_ids):
        rows = connection.execute(
            f"""
            SELECT memory_id, source_id
            FROM memory_sources
            WHERE memory_id IN ({placeholders})
            ORDER BY memory_id, position
            """,
            tuple(batch),
        ).fetchall()
        for row in rows:
            collected[row_text(row, "memory_id")].append(row_text(row, "source_id"))
    return {memory_id: tuple(ids) for memory_id, ids in collected.items()}


def _read_memory_assets(
    connection: sqlite3.Connection,
    memory_ids: Sequence[str],
) -> dict[str, tuple[StoredAsset, ...]]:
    unique_ids = tuple(dict.fromkeys(memory_ids))
    if not unique_ids:
        return {}
    collected: dict[str, list[StoredAsset]] = {memory_id: [] for memory_id in unique_ids}
    for offset in range(0, len(unique_ids), SQLITE_PARAMETER_BATCH):
        batch = unique_ids[offset : offset + SQLITE_PARAMETER_BATCH]
        placeholders = ", ".join("?" for _memory_id in batch)
        rows = connection.execute(
            f"""
            SELECT ma.memory_id, ma.position, ma.start_ms, ma.end_ms,
                   a.asset_id, a.modality, a.mime_type, a.size_bytes, a.sha256,
                   a.relative_path, a.name, a.transcript, a.retention_tier,
                   a.duration_ms, a.keyframe_index_json, a.parent_asset_id, a.created_at
            FROM memory_assets AS ma
            JOIN media_assets AS a ON a.asset_id = ma.asset_id
            WHERE ma.memory_id IN ({placeholders})
            ORDER BY ma.memory_id, ma.position
            """,
            tuple(batch),
        ).fetchall()
        for row in rows:
            collected[row_text(row, "memory_id")].append(asset_from_row(row))
    return {memory_id: tuple(assets) for memory_id, assets in collected.items()}


def read_memories(
    connection: sqlite3.Connection,
    memory_ids: Sequence[str],
    *,
    place_id: str | None = None,
    entity_id: str | None = None,
    active_only: bool = False,
    retained_ids: Collection[str] = (),
) -> tuple[StoredMemory, ...]:
    """Hydrate scoped records inside the caller's authoritative read snapshot."""
    if not memory_ids:
        return ()
    for memory_id in memory_ids:
        require_identifier(memory_id, "memory_id")
    require_optional_identifier(place_id, "place_id")
    require_optional_identifier(entity_id, "entity_id")
    place_clause = "" if place_id is None else "AND place_id = ?"
    place_parameters: tuple[object, ...] = () if place_id is None else (place_id,)
    entity_clause = ""
    entity_parameters: tuple[object, ...] = ()
    if entity_id is not None:
        entity_clause = """
            AND memory_id IN (
                SELECT ma.memory_id FROM memory_assets AS ma
                WHERE ma.asset_id IN (
                    SELECT asset_id FROM face_observations WHERE entity_id = ?
                    UNION
                    SELECT asset_id FROM speech_segments WHERE entity_id = ?
                )
            )
        """
        entity_parameters = (entity_id, entity_id)
    rows: list[sqlite3.Row] = []
    for batch, placeholders in batched_ids(memory_ids):
        rows.extend(
            connection.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memory_records
                WHERE memory_id IN ({placeholders})
                {place_clause}
                {entity_clause}
                """,
                (*batch, *place_parameters, *entity_parameters),
            ).fetchall()
        )
    selected_ids = tuple(row_text(row, "memory_id") for row in rows)
    assets_by_memory = _read_memory_assets(connection, selected_ids)
    sources_by_memory = _read_source_event_ids(connection, selected_ids)
    retained = set(retained_ids)
    by_id: dict[str, StoredMemory] = {}
    for memory_id, row in zip(selected_ids, rows, strict=True):
        if active_only and row["forgotten_at"] is not None and memory_id not in retained:
            continue
        by_id[memory_id] = memory_from_row(
            row,
            assets=assets_by_memory.get(memory_id, ()),
            source_event_ids=sources_by_memory.get(memory_id, ()),
        )
    return tuple(by_id[memory_id] for memory_id in memory_ids if memory_id in by_id)


def write_memory(
    connection: sqlite3.Connection,
    memory: StoredMemory,
    *,
    supplied_embedding_ids: set[str],
) -> bool:
    existing = connection.execute(
        """
        SELECT content, modality, memory_type, event_level, stream_id, retention_tier,
               metadata_json, occurred_at, occurred_end, place_id
        FROM memory_records
        WHERE memory_id = ?
        """,
        (memory.memory_id,),
    ).fetchone()
    existing_asset_ids = tuple(
        row_text(row, "asset_id")
        for row in connection.execute(
            "SELECT asset_id FROM memory_assets WHERE memory_id = ? ORDER BY position",
            (memory.memory_id,),
        ).fetchall()
    )
    supplied_asset_ids = tuple(asset.asset_id for asset in memory.assets)
    index_content_changed = existing is not None and (
        row_text(existing, "content") != memory.content
        or row_text(existing, "modality") != memory.modality
        or row_text(existing, "memory_type") != memory.memory_type
        or row_text(existing, "metadata_json") != memory.metadata_json
        or existing["occurred_at"] != optional_datetime_text(memory.occurred_at)
        or existing["occurred_end"] != optional_datetime_text(memory.occurred_end)
        or existing_asset_ids != supplied_asset_ids
        or existing["place_id"] != memory.place_id
    )
    connection.execute(
        """
        INSERT INTO memory_records (
            memory_id, content, parts_json, modality, memory_type,
            event_level, stream_id, retention_tier, metadata_json,
            occurred_at, occurred_end, created_at, updated_at, place_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (memory_id) DO UPDATE SET
            content = excluded.content,
            parts_json = excluded.parts_json,
            modality = excluded.modality,
            memory_type = excluded.memory_type,
            event_level = excluded.event_level,
            stream_id = excluded.stream_id,
            retention_tier = excluded.retention_tier,
            metadata_json = excluded.metadata_json,
            occurred_at = excluded.occurred_at,
            occurred_end = excluded.occurred_end,
            updated_at = MAX(memory_records.updated_at, excluded.updated_at),
            place_id = excluded.place_id
        """,
        (
            memory.memory_id,
            memory.content,
            json.dumps([{"kind": part.kind, "value": part.value} for part in memory.parts]),
            memory.modality,
            memory.memory_type,
            memory.event_level,
            memory.stream_id,
            memory.retention_tier,
            memory.metadata_json,
            optional_datetime_text(memory.occurred_at),
            optional_datetime_text(memory.occurred_end),
            datetime_text(memory.created_at),
            datetime_text(memory.updated_at),
            memory.place_id,
        ),
    )
    for asset in memory.assets:
        write_asset(connection, asset)
    if existing_asset_ids != supplied_asset_ids:
        connection.execute("DELETE FROM memory_assets WHERE memory_id = ?", (memory.memory_id,))
        connection.executemany(
            """
            INSERT INTO memory_assets (memory_id, position, asset_id, start_ms, end_ms)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                (memory.memory_id, position, asset.asset_id, asset.start_ms, asset.end_ms)
                for position, asset in enumerate(memory.assets)
            ),
        )
    connection.execute("DELETE FROM memory_sources WHERE memory_id = ?", (memory.memory_id,))
    if memory.source_event_ids:
        connection.executemany(
            "INSERT INTO memory_sources (memory_id, source_id, position) VALUES (?, ?, ?)",
            (
                (memory.memory_id, source_id, position)
                for position, source_id in enumerate(dict.fromkeys(memory.source_event_ids))
            ),
        )
    if index_content_changed:
        queue_memory_embeddings(connection, memory.memory_id, exclude=supplied_embedding_ids)
    return existing is None


def _dependent_cascade(connection: sqlite3.Connection, root_id: str) -> tuple[str, ...]:
    """Find derived events whose sole remaining sources are deleted."""
    removed: list[str] = [root_id]
    removed_set = {root_id}
    frontier = [root_id]
    while frontier:
        next_frontier: list[str] = []
        for batch, placeholders in batched_ids(frontier):
            candidates = [
                row_text(row, "memory_id")
                for row in connection.execute(
                    f"SELECT DISTINCT memory_id FROM memory_sources WHERE source_id IN ({placeholders})",
                    tuple(batch),
                ).fetchall()
            ]
            for cand in candidates:
                if cand in removed_set:
                    continue
                remaining = connection.execute(
                    "SELECT source_id FROM memory_sources WHERE memory_id = ?",
                    (cand,),
                ).fetchall()
                if remaining and all(row_text(r, "source_id") in removed_set for r in remaining):
                    removed.append(cand)
                    removed_set.add(cand)
                    next_frontier.append(cand)
        frontier = next_frontier
    return tuple(removed)


def delete_memory(
    connection: sqlite3.Connection,
    memory_id: str,
) -> tuple[bool, tuple[StoredAsset, ...]]:
    """Delete one memory and cascade any derived events whose sources are all removed."""
    if (
        connection.execute(
            "SELECT 1 FROM memory_records WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        is None
    ):
        return False, ()
    removed_ids = _dependent_cascade(connection, memory_id)
    linked_ids: list[str] = []
    for batch, placeholders in batched_ids(removed_ids):
        linked_ids.extend(
            row_text(row, "asset_id")
            for row in connection.execute(
                f"SELECT asset_id FROM memory_assets WHERE memory_id IN ({placeholders})",
                tuple(batch),
            ).fetchall()
        )
    deleted_any = False
    for removed_id in reversed(removed_ids):
        cursor = connection.execute(
            "DELETE FROM memory_records WHERE memory_id = ?",
            (removed_id,),
        )
        if removed_id == memory_id:
            deleted_any = cursor.rowcount > 0
    unreferenced = read_unreferenced_assets(connection, tuple(dict.fromkeys(linked_ids)))
    return deleted_any, unreferenced


class MemoryRecords:
    """Authoritative memory rows, hierarchy source links, and timeline queries."""

    def __init__(self, *, connections: Connections) -> None:
        self._connections = connections
        self._read_cache: ReadCache[StoredMemory] = ReadCache(1_024)

    def write_memory(
        self,
        memory: StoredMemory,
        embeddings: Iterable[StoredEmbedding] = (),
    ) -> bool:
        return self.write_memories((memory,), embeddings)[0]

    def write_memories(
        self,
        memories: Iterable[StoredMemory],
        embeddings: Iterable[StoredEmbedding] = (),
        *,
        formation_pending_at: datetime | None = None,
        speech_plans: Sequence[SpeechPlan] = (),
        replace_embeddings: bool = False,
    ) -> tuple[bool, ...]:
        supplied_memories, supplied_embeddings, supplied_by_memory = prepare_write_batch(
            memories, embeddings
        )
        if not supplied_memories:
            return ()
        if formation_pending_at is not None:
            require_aware(formation_pending_at, "formation_pending_at")
        with self._connections.transaction() as connection:
            created_flags = []
            for memory in supplied_memories:
                if replace_embeddings:
                    connection.execute(
                        "DELETE FROM embeddings WHERE memory_id = ?", (memory.memory_id,)
                    )
                created_flags.append(
                    write_memory(
                        connection,
                        memory,
                        supplied_embedding_ids=supplied_by_memory[memory.memory_id],
                    )
                )
                if formation_pending_at is not None:
                    enqueue_capture(connection, memory.memory_id, formation_pending_at)
            commit_speech_plans(connection, speech_plans)
            write_embeddings(connection, supplied_embeddings)
        return tuple(created_flags)

    def read_memory(self, memory_id: str) -> StoredMemory | None:
        require_identifier(memory_id, "memory_id")
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                f"SELECT {_MEMORY_COLUMNS} FROM memory_records WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if row is None:
                return None
            assets = _read_memory_assets(connection, (memory_id,))[memory_id]
            sources = _read_source_event_ids(connection, (memory_id,))[memory_id]
        return memory_from_row(row, assets=assets, source_event_ids=sources)

    def read_memories(
        self,
        memory_ids: Sequence[str],
        *,
        place_id: str | None = None,
        entity_id: str | None = None,
        active_only: bool = False,
        retained_ids: Collection[str] = (),
    ) -> tuple[StoredMemory, ...]:
        cacheable = active_only and not retained_ids and place_id is None and entity_id is None
        generation = self._connections.read_generation if cacheable else None
        if generation is not None:
            self._connections.require_open()
            cached = self._read_cache.get(memory_ids, generation=generation)
            if cached is not None:
                return cached
        with self._connections.read_transaction() as connection:
            memories = read_memories(
                connection,
                memory_ids,
                place_id=place_id,
                entity_id=entity_id,
                active_only=active_only,
                retained_ids=retained_ids,
            )
        if generation is not None and generation == self._connections.read_generation:
            self._read_cache.put(
                (
                    (memory.memory_id, memory)
                    for memory in memories
                    if not memory.assets
                    and not memory.source_event_ids
                    and len(memory.content) + len(memory.metadata_json) <= 2_048
                ),
                generation=generation,
            )
        return memories

    def list_memories(
        self,
        *,
        limit: int = 100,
        after: tuple[datetime, str] | None = None,
        oldest_first: bool = False,
    ) -> tuple[StoredMemory, ...]:
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        parameters: tuple[object, ...]
        where = ""
        comparison, direction = (">", "ASC") if oldest_first else ("<", "DESC")
        if after is None:
            parameters = (limit,)
        else:
            created_at, memory_id = after
            require_aware(created_at, "after created_at")
            require_identifier(memory_id, "after memory_id")
            created_text = datetime_text(created_at)
            where = (
                f"WHERE created_at {comparison} ? OR (created_at = ? AND memory_id {comparison} ?)"
            )
            parameters = (created_text, created_text, memory_id, limit)
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memory_records
                {where}
                ORDER BY created_at {direction}, memory_id {direction}
                LIMIT ?
                """,
                parameters,
            ).fetchall()
            memory_ids = tuple(row_text(row, "memory_id") for row in rows)
            assets_by_memory = _read_memory_assets(connection, memory_ids)
            sources_by_memory = _read_source_event_ids(connection, memory_ids)
        return tuple(
            memory_from_row(
                row,
                assets=assets_by_memory.get(row_text(row, "memory_id"), ()),
                source_event_ids=sources_by_memory.get(row_text(row, "memory_id"), ()),
            )
            for row in rows
        )

    def list_timeline(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        event_level: str | None = None,
        stream_id: str | None = None,
        retention_tier: str | None = None,
        uncompacted_only: bool = False,
        limit: int = 100,
    ) -> tuple[StoredMemory, ...]:
        """List non-forgotten memories ordered chronologically by effective event time."""
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        if event_level is not None and event_level not in EVENT_LEVELS:
            raise ValueError("event_level is invalid")
        if retention_tier is not None and retention_tier not in RETENTION_TIERS:
            raise ValueError("retention_tier is invalid")
        require_optional_identifier(stream_id, "stream_id")
        clauses = ["forgotten_at IS NULL"]
        params: list[object] = []
        if start is not None:
            require_aware(start, "start")
            clauses.append("COALESCE(occurred_end, occurred_at, created_at) >= ?")
            params.append(datetime_text(start))
        if end is not None:
            require_aware(end, "end")
            clauses.append("COALESCE(occurred_at, created_at) < ?")
            params.append(datetime_text(end))
        if event_level is not None:
            clauses.append("event_level = ?")
            params.append(event_level)
        if stream_id is not None:
            clauses.append("stream_id = ?")
            params.append(stream_id)
        if retention_tier is not None:
            clauses.append("retention_tier = ?")
            params.append(retention_tier)
        if uncompacted_only:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM memory_sources AS ms WHERE ms.source_id = memory_records.memory_id)"
            )
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memory_records
                WHERE {" AND ".join(clauses)}
                ORDER BY COALESCE(occurred_at, created_at) ASC, rowid ASC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
            memory_ids = tuple(row_text(row, "memory_id") for row in rows)
            assets_by_memory = _read_memory_assets(connection, memory_ids)
            sources_by_memory = _read_source_event_ids(connection, memory_ids)
        return tuple(
            memory_from_row(
                row,
                assets=assets_by_memory.get(row_text(row, "memory_id"), ()),
                source_event_ids=sources_by_memory.get(row_text(row, "memory_id"), ()),
            )
            for row in rows
        )

    def delete_memory(self, memory_id: str) -> bool:
        deleted, _assets = self.delete_memory_with_assets(memory_id)
        return deleted

    def delete_memory_with_assets(
        self,
        memory_id: str,
    ) -> tuple[bool, tuple[StoredAsset, ...]]:
        require_identifier(memory_id, "memory_id")
        with self._connections.transaction() as connection:
            return delete_memory(connection, memory_id)
