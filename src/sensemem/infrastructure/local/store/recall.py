"""Recall primitives: substring match, event-time windows, neighbours, and corpus digest."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from sqlite3 import Connection

from sensemem.infrastructure.local.store._codec import (
    RECALL_FOLD_FUNCTION,
    batched_ids,
    datetime_text,
    optional_datetime_from_row,
    recall_fold,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.records import read_memories
from sensemem.infrastructure.local.store.rows import (
    MEMORY_MODALITIES,
    MEMORY_TYPES,
    RecallDigest,
    RecallRead,
    require_aware,
    require_identifier,
)
from sensemem.recall import RECALL_MAX_ROWS, RECALL_MAX_TERM_CHARS

RECALL_EVENT_TIME = "COALESCE(occurred_at, created_at)"
RELATED_EDGES: tuple[str, ...] = ("stream", "place", "source", "entity")


def _recall_terms(terms: Sequence[str]) -> tuple[str, ...]:
    if isinstance(terms, (str, bytes)):
        raise ValueError("terms must be a sequence of strings")
    folded: list[str] = []
    for term in terms:
        if not isinstance(term, str) or not term.strip():
            raise ValueError("every term must be non-empty text")
        if len(term) > RECALL_MAX_TERM_CHARS:
            raise ValueError(f"a term must be at most {RECALL_MAX_TERM_CHARS} characters")
        folded.append(recall_fold(term.strip()))
    return tuple(dict.fromkeys(folded))


def _require_recall_window(
    occurred_from: datetime | None,
    occurred_until: datetime | None,
) -> None:
    if occurred_from is not None:
        require_aware(occurred_from, "occurred_from")
    if occurred_until is not None:
        require_aware(occurred_until, "occurred_until")
    if occurred_from is not None and occurred_until is not None and occurred_until <= occurred_from:
        raise ValueError("occurred_until must be later than occurred_from")


def _require_recall_filters(modality: str | None, memory_type: str | None, max_rows: int) -> None:
    if modality is not None and modality not in MEMORY_MODALITIES:
        raise ValueError("modality is invalid")
    if memory_type is not None and memory_type not in MEMORY_TYPES:
        raise ValueError("memory_type is invalid")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int):
        raise ValueError(f"max_rows must be between 1 and {RECALL_MAX_ROWS}")
    if not 1 <= max_rows <= RECALL_MAX_ROWS:
        raise ValueError(f"max_rows must be between 1 and {RECALL_MAX_ROWS}")


def _recall_time_clause(
    occurred_from: datetime | None,
    occurred_until: datetime | None,
) -> tuple[str, tuple[object, ...]]:
    clauses: list[str] = []
    parameters: list[object] = []
    if occurred_from is not None:
        start = datetime_text(occurred_from)
        clauses.append(
            f"""AND (
                (occurred_end IS NOT NULL AND occurred_end > ?)
                OR (occurred_end IS NULL AND {RECALL_EVENT_TIME} >= ?)
            )"""
        )
        parameters.extend((start, start))
    if occurred_until is not None:
        clauses.append(f"AND {RECALL_EVENT_TIME} < ?")
        parameters.append(datetime_text(occurred_until))
    return " ".join(clauses), tuple(parameters)


def _recall_term_clause(terms: Sequence[str], *, any_of: bool) -> tuple[str, tuple[object, ...]]:
    if not terms:
        return "", ()
    if not isinstance(any_of, bool):
        raise ValueError("any_of must be a boolean")
    joiner = " OR " if any_of else " AND "
    tests = joiner.join(f"instr({RECALL_FOLD_FUNCTION}(content), ?) > 0" for _term in terms)
    return f"AND ({tests})", tuple(terms)


def _entity_filter_clause(entity_id: str | None) -> tuple[str, tuple[object, ...]]:
    if entity_id is None:
        return "", ()
    return (
        """
        AND memory_id IN (
            SELECT ma.memory_id FROM memory_assets AS ma
            WHERE ma.asset_id IN (
                SELECT asset_id FROM face_observations WHERE entity_id = ?
                UNION
                SELECT asset_id FROM speech_segments WHERE entity_id = ?
            )
        )
        """,
        (entity_id, entity_id),
    )


class RecallReads:
    """Predicate reads that answer by completeness rather than by rank."""

    def __init__(self, *, connections: Connections) -> None:
        self._connections = connections
        self._digest: tuple[int, RecallDigest] | None = None

    def match_memories(
        self,
        terms: Sequence[str] = (),
        *,
        any_of: bool = True,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        modality: str | None = None,
        memory_type: str | None = None,
        max_rows: int = 200,
        place_id: str | None = None,
        entity_id: str | None = None,
    ) -> RecallRead:
        folded = _recall_terms(terms)
        _require_recall_window(occurred_from, occurred_until)
        _require_recall_filters(modality, memory_type, max_rows)
        clauses: list[str] = []
        parameters: list[object] = []
        time_clause, time_parameters = _recall_time_clause(occurred_from, occurred_until)
        clauses.append(time_clause)
        parameters.extend(time_parameters)
        for column, value in (("modality", modality), ("memory_type", memory_type)):
            if value is not None:
                clauses.append(f"AND {column} = ?")
                parameters.append(value)
        if place_id is not None:
            clauses.append("AND place_id = ?")
            parameters.append(place_id)
        term_clause, term_parameters = _recall_term_clause(folded, any_of=any_of)
        clauses.append(term_clause)
        parameters.extend(term_parameters)
        entity_clause, entity_parameters = _entity_filter_clause(entity_id)
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                f"""
                SELECT memory_id
                FROM memory_records
                WHERE forgotten_at IS NULL
                {" ".join(clauses)}
                {entity_clause}
                ORDER BY {RECALL_EVENT_TIME}, rowid
                LIMIT ?
                """,
                (*parameters, *entity_parameters, max_rows),
            ).fetchall()
            selected = tuple(row_text(row, "memory_id") for row in rows)
            hydrated = (
                read_memories(
                    connection,
                    selected,
                    place_id=place_id,
                    entity_id=entity_id,
                    active_only=True,
                )
                if selected
                else ()
            )
        return RecallRead(hydrated, selected=len(selected))

    def memories_in_window(
        self,
        *,
        occurred_from: datetime,
        occurred_until: datetime,
        modality: str | None = None,
        memory_type: str | None = None,
        max_rows: int = 200,
        place_id: str | None = None,
        entity_id: str | None = None,
    ) -> RecallRead:
        if occurred_from is None or occurred_until is None:
            raise ValueError("occurred_from and occurred_until are required")
        return self.match_memories(
            (),
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            modality=modality,
            memory_type=memory_type,
            max_rows=max_rows,
            place_id=place_id,
            entity_id=entity_id,
        )

    def neighbor_memories(
        self,
        memory_ids: Sequence[str],
        *,
        before: int = 1,
        after: int = 1,
        max_rows: int = 200,
        place_id: str | None = None,
        entity_id: str | None = None,
    ) -> RecallRead:
        anchors = tuple(dict.fromkeys(memory_ids))
        for memory_id in anchors:
            require_identifier(memory_id, "memory_id")
        if before == 0 and after == 0:
            raise ValueError("before and after must not both be zero")
        _require_recall_filters(None, None, max_rows)
        if not anchors:
            return RecallRead()
        found: list[tuple[str, int, str]] = []
        anchor_ids = set(anchors)
        place_clause = "" if place_id is None else "AND place_id = ?"
        place_parameters: tuple[object, ...] = () if place_id is None else (place_id,)
        entity_clause, entity_parameters = _entity_filter_clause(entity_id)
        with self._connections.read_transaction() as connection:
            for memory_id in anchors:
                position = connection.execute(
                    f"""
                    SELECT {RECALL_EVENT_TIME} AS event_time, rowid AS row_position
                    FROM memory_records
                    WHERE memory_id = ? AND forgotten_at IS NULL
                    """,
                    (memory_id,),
                ).fetchone()
                if position is None:
                    continue
                event_time = position["event_time"]
                row_position = position["row_position"]
                for comparison, order, count in (("<", "DESC", before), (">", "ASC", after)):
                    if count == 0:
                        continue
                    rows = connection.execute(
                        f"""
                        SELECT memory_id, {RECALL_EVENT_TIME} AS event_time, rowid AS row_position
                        FROM memory_records
                        WHERE forgotten_at IS NULL
                          AND (
                              {RECALL_EVENT_TIME} {comparison} ?
                              OR ({RECALL_EVENT_TIME} = ? AND rowid {comparison} ?)
                          )
                          {place_clause}
                          {entity_clause}
                        ORDER BY {RECALL_EVENT_TIME} {order}, rowid {order}
                        LIMIT ?
                        """,
                        (
                            event_time,
                            event_time,
                            row_position,
                            *place_parameters,
                            *entity_parameters,
                            count,
                        ),
                    ).fetchall()
                    found.extend(
                        (
                            row_text(row, "event_time"),
                            int(row["row_position"]),
                            row_text(row, "memory_id"),
                        )
                        for row in rows
                    )
            ordered = tuple(
                dict.fromkeys(
                    memory_id
                    for _event_time, _row_position, memory_id in sorted(found)
                    if memory_id not in anchor_ids
                )
            )
            selected = ordered[:max_rows]
            hydrated = (
                read_memories(
                    connection,
                    selected,
                    place_id=place_id,
                    entity_id=entity_id,
                    active_only=True,
                )
                if selected
                else ()
            )
        return RecallRead(hydrated, selected=len(selected))

    def order_memory_ids(self, memory_ids: Sequence[str]) -> tuple[str, ...]:
        candidates = tuple(dict.fromkeys(memory_ids))
        for memory_id in candidates:
            require_identifier(memory_id, "memory_id")
        if not candidates:
            return ()
        with self._connections.read_transaction() as connection:
            return self._ordered_candidates(connection, candidates)

    def _ordered_candidates(
        self,
        connection: Connection,
        candidates: Sequence[str],
    ) -> tuple[str, ...]:
        if not candidates:
            return ()
        found: list[tuple[str, int, str]] = []
        for batch, placeholders in batched_ids(candidates):
            found.extend(
                (
                    row_text(row, "event_time"),
                    int(row["row_position"]),
                    row_text(row, "memory_id"),
                )
                for row in connection.execute(
                    f"""
                    SELECT memory_id, {RECALL_EVENT_TIME} AS event_time, rowid AS row_position
                    FROM memory_records
                    WHERE memory_id IN ({placeholders})
                      AND forgotten_at IS NULL
                    """,
                    tuple(batch),
                )
            )
        return tuple(memory_id for _event_time, _row_position, memory_id in sorted(found))

    def recall_digest(self) -> RecallDigest:
        self._connections.require_open()
        generation = self._connections.read_generation
        cached = self._digest
        if generation is not None and cached is not None and cached[0] == generation:
            return cached[1]
        with self._connections.read_transaction() as connection:
            span = connection.execute(
                f"""
                SELECT COUNT(*) AS records,
                       MIN({RECALL_EVENT_TIME}) AS earliest,
                       MAX(COALESCE(occurred_end, occurred_at, created_at)) AS latest
                FROM memory_records
                WHERE forgotten_at IS NULL
                """
            ).fetchone()
            modalities = connection.execute(
                """
                SELECT DISTINCT modality
                FROM memory_records
                WHERE forgotten_at IS NULL
                ORDER BY modality
                """
            ).fetchall()
            named = connection.execute(
                "SELECT COUNT(*) AS named FROM entities WHERE label IS NOT NULL"
            ).fetchone()
        digest = RecallDigest(
            records=0 if span is None else int(span["records"]),
            earliest=None if span is None else optional_datetime_from_row(span, "earliest"),
            latest=None if span is None else optional_datetime_from_row(span, "latest"),
            modalities=tuple(row_text(row, "modality") for row in modalities),
            named_entities=0 if named is None else int(named["named"]),
        )
        if generation is not None and generation == self._connections.read_generation:
            self._digest = (generation, digest)
        return digest
