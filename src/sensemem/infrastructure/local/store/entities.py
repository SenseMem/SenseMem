"""Lightweight speaker and visual entity clustering and state table family."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from sensemem.infrastructure.local.store._codec import (
    batched_ids,
    datetime_text,
    entity_from_row,
    pack_vector,
    row_blob,
    row_text,
    unpack_vector,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.rows import (
    StoredEntity,
    canonical_object_json,
    require_identifier,
)

MAX_EXEMPLARS_PER_ENTITY = 20

ENTITY_MEMORIES_SQL = """
SELECT DISTINCT ma.memory_id
FROM memory_assets AS ma
WHERE ma.asset_id IN (
    SELECT asset_id FROM face_observations WHERE entity_id = ?
    UNION
    SELECT asset_id FROM speech_segments WHERE entity_id = ?
)
"""


def entity_projections(
    connection: sqlite3.Connection,
    memory_ids: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """Return every entity ID observed in each memory's attached media."""
    unique_ids = tuple(dict.fromkeys(memory_ids))
    if not unique_ids:
        return {}
    found: dict[str, list[str]] = {memory_id: [] for memory_id in unique_ids}
    for batch, placeholders in batched_ids(unique_ids):
        rows = connection.execute(
            f"""
            SELECT DISTINCT ma.memory_id, obs.entity_id
            FROM memory_assets AS ma
            JOIN (
                SELECT asset_id, entity_id FROM face_observations WHERE entity_id IS NOT NULL
                UNION
                SELECT asset_id, entity_id FROM speech_segments WHERE entity_id IS NOT NULL
            ) AS obs ON obs.asset_id = ma.asset_id
            WHERE ma.memory_id IN ({placeholders})
            ORDER BY ma.memory_id, obs.entity_id
            """,
            tuple(batch),
        ).fetchall()
        for row in rows:
            found[row_text(row, "memory_id")].append(row_text(row, "entity_id"))
    return {memory_id: tuple(dict.fromkeys(ids)) for memory_id, ids in found.items()}


def match_or_create_entity(
    connection: sqlite3.Connection,
    observations: Mapping[str, tuple[tuple[float, ...], ...]],
    *,
    modality: str,
    model_id: str,
    space_id: str,
    minimum_similarity: float,
    minimum_margin: float,
    now: datetime,
    planned_entity_ids: Mapping[str, str] | None = None,
) -> dict[str, tuple[str, float | None]]:
    """Assign each observation label to the best matching entity cluster or create a new one."""
    if not observations:
        return {}
    dimension = len(next(iter(observations.values()))[0])
    rows = connection.execute(
        """
        SELECT entity_id, vector
        FROM entity_exemplars
        WHERE modality = ? AND space_id = ? AND dimension = ?
        ORDER BY entity_id, position
        """,
        (modality, space_id, dimension),
    ).fetchall()
    gallery: dict[str, list[tuple[float, ...]]] = {}
    for row in rows:
        gallery.setdefault(row_text(row, "entity_id"), []).append(
            unpack_vector(row_blob(row, "vector"), dimension)
        )
    results: dict[str, tuple[str, float | None]] = {}
    now_text = datetime_text(now)
    for label, vectors in observations.items():
        best_id: str | None = None
        best_score = -1.0
        second_score = -1.0
        for entity_id, exemplars in gallery.items():
            score = max(
                sum(a * b for a, b in zip(obs_vec, ex_vec, strict=True))
                for obs_vec in vectors
                for ex_vec in exemplars
            )
            if score > best_score:
                second_score = best_score
                best_score = score
                best_id = entity_id
            elif score > second_score:
                second_score = score
        matched = (
            best_id is not None
            and math.isfinite(best_score)
            and best_score >= minimum_similarity
            and (second_score < 0.0 or (best_score - second_score) >= minimum_margin)
        )
        if matched and best_id is not None:
            assigned_id = best_id
            score_out: float | None = max(0.0, min(1.0, best_score))
        else:
            planned_id = None if planned_entity_ids is None else planned_entity_ids.get(label)
            assigned_id = (
                planned_id
                if planned_id is not None and planned_id not in gallery
                else f"ent_{uuid.uuid4().hex[:16]}"
            )
            connection.execute(
                """
                INSERT INTO entities (entity_id, label, state_json, created_at, updated_at)
                VALUES (?, NULL, '{}', ?, ?)
                """,
                (assigned_id, now_text, now_text),
            )
            gallery[assigned_id] = []
            score_out = 1.0
        count = len(gallery[assigned_id])
        for vector in vectors:
            if count >= MAX_EXEMPLARS_PER_ENTITY:
                break
            connection.execute(
                """
                INSERT INTO entity_exemplars (
                    entity_id, modality, position, model_id, space_id, dimension, vector, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assigned_id,
                    modality,
                    count,
                    model_id,
                    space_id,
                    dimension,
                    pack_vector(vector),
                    now_text,
                ),
            )
            gallery[assigned_id].append(vector)
            count += 1
        results[label] = (assigned_id, score_out)
    return results


def delete_unobserved_entities(connection: sqlite3.Connection, entity_ids: Sequence[str]) -> None:
    """Drop unlabeled entities that no remaining speech, face, or exemplar row references."""
    for entity_id in dict.fromkeys(entity_ids):
        connection.execute(
            """
            DELETE FROM entities
            WHERE entity_id = ?
              AND label IS NULL
              AND state_json = '{}'
              AND NOT EXISTS (SELECT 1 FROM face_observations WHERE entity_id = entities.entity_id)
              AND NOT EXISTS (SELECT 1 FROM speech_segments WHERE entity_id = entities.entity_id)
            """,
            (entity_id,),
        )


class EntityStore:
    """Lightweight speaker/visual entity clusters and application state."""

    def __init__(self, *, connections: Connections) -> None:
        self._connections = connections

    def upsert_entity(
        self,
        entity_id: str,
        *,
        label: str | None = None,
        state: Mapping[str, object] | None = None,
    ) -> StoredEntity:
        """Create or update an entity cluster label and state dictionary."""
        require_identifier(entity_id, "entity_id")
        if label is not None:
            require_identifier(label, "entity label")
        state_json = (
            "{}"
            if state is None
            else canonical_object_json(json.dumps(dict(state), ensure_ascii=False, allow_nan=False))
        )
        now = datetime_text(datetime.now(timezone.utc))
        with self._connections.transaction() as connection:
            existing = connection.execute(
                "SELECT label, state_json FROM entities WHERE entity_id = ?",
                (entity_id,),
            ).fetchone()
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO entities (entity_id, label, state_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (entity_id, label, state_json, now, now),
                )
            else:
                merged_label = label if label is not None else existing["label"]
                if state is None:
                    merged_state_json = row_text(existing, "state_json")
                else:
                    prior = json.loads(row_text(existing, "state_json"))
                    prior.update(dict(state))
                    merged_state_json = canonical_object_json(
                        json.dumps(prior, ensure_ascii=False, allow_nan=False)
                    )
                connection.execute(
                    """
                    UPDATE entities
                    SET label = ?, state_json = ?, updated_at = ?
                    WHERE entity_id = ?
                    """,
                    (merged_label, merged_state_json, now, entity_id),
                )
            row = connection.execute(
                "SELECT entity_id, label, state_json, created_at, updated_at "
                "FROM entities WHERE entity_id = ?",
                (entity_id,),
            ).fetchone()
        assert row is not None
        return entity_from_row(row)

    def get_entity(self, entity_id: str) -> StoredEntity | None:
        require_identifier(entity_id, "entity_id")
        with self._connections.connection() as connection:
            row = connection.execute(
                "SELECT entity_id, label, state_json, created_at, updated_at "
                "FROM entities WHERE entity_id = ?",
                (entity_id,),
            ).fetchone()
        return None if row is None else entity_from_row(row)

    def list_entities(self, *, limit: int = 100) -> tuple[StoredEntity, ...]:
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        with self._connections.connection() as connection:
            rows = connection.execute(
                """
                SELECT entity_id, label, state_json, created_at, updated_at
                FROM entities
                ORDER BY updated_at DESC, entity_id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return tuple(entity_from_row(row) for row in rows)

    def delete_entity(self, entity_id: str) -> bool:
        require_identifier(entity_id, "entity_id")
        with self._connections.transaction() as connection:
            cursor = connection.execute("DELETE FROM entities WHERE entity_id = ?", (entity_id,))
        return cursor.rowcount > 0
