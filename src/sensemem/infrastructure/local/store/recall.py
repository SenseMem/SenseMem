"""Recall primitives: substring match, event-time windows, neighbours, and the corpus digest."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime
from sqlite3 import Connection

from sensemem._predicates import normalize_label
from sensemem.infrastructure.local.store._codec import (
    RECALL_FOLD_FUNCTION,
    SQLITE_PARAMETER_BATCH,
    batched_ids,
    datetime_text,
    optional_datetime_from_row,
    recall_fold,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store._identity import resolve_identity_id
from sensemem.infrastructure.local.store._membership import (
    IDENTITY_MEMORIES_SQL,
    identity_projections,
)
from sensemem.infrastructure.local.store._selection import (
    identity_scope,
    memory_time_clause,
)
from sensemem.infrastructure.local.store.records import read_memories
from sensemem.infrastructure.local.store.rows import (
    MEMORY_MODALITIES,
    MEMORY_TYPES,
    RecallDigest,
    RecallRead,
    RelatedRead,
    require_aware,
    require_identifier,
)
from sensemem.recall import RECALL_MAX_ROWS, RECALL_MAX_TERM_CHARS
from sensemem.spatial import SpatialContext

# The event time the recall primitives order and window by. A record with no stated `occurred_at`
# is placed at the time it was stored, which is the same substitution the answer prompt tells the
# reader about, so one timeline covers a corpus that dates some records and not others.
RECALL_EVENT_TIME = "COALESCE(occurred_at, created_at)"

# The structural edges a related read may follow. Every one is an authoritative column the kernel
# wrote, never a similarity: two records share a capture, a person, a room, a lineage, or an
# evidence link, or they do not. That is what makes expansion free -- the edges are already in
# SQLite, so recovering the rest of a question's support costs one indexed read and no model call.
RELATED_EDGES: tuple[str, ...] = ("capture", "identity", "place", "lineage", "evidence")

# Anchor rows to the keys one edge groups by, and those keys back to the memories that carry
# them. `identity` and `evidence` are not key lookups and are handled in `_related_memory_ids`.
_EDGE_KEYS: dict[str, str] = {
    "capture": (
        "SELECT DISTINCT source_id AS edge_key FROM memory_semantics "
        "WHERE memory_id IN ({ids}) AND source_id IS NOT NULL"
    ),
    "lineage": (
        "SELECT DISTINCT lineage_id AS edge_key FROM memory_semantics WHERE memory_id IN ({ids})"
    ),
    "place": (
        "SELECT DISTINCT place_id AS edge_key FROM memory_records "
        "WHERE memory_id IN ({ids}) AND place_id IS NOT NULL"
    ),
}

# ponytail: `memory_semantics.source_id` carries no index, so the capture edge is a scan of the
# semantic table -- fine at the sizes a companion store reaches, wrong for a million-record one.
# `CREATE INDEX memory_semantics_source_idx ON memory_semantics (source_id, memory_id) WHERE
# source_id IS NOT NULL` is the upgrade, and it needs a schema version.
_EDGE_MEMBERS: dict[str, str] = {
    "capture": "SELECT memory_id FROM memory_semantics WHERE source_id IN ({keys})",
    "lineage": "SELECT memory_id FROM memory_semantics WHERE lineage_id IN ({keys})",
    "place": "SELECT memory_id FROM memory_records WHERE place_id IN ({keys})",
}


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


def _require_recall_neighbors(before: int, after: int, max_rows: int) -> None:
    for name, value in (("before", before), ("after", after)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 50:
            raise ValueError(f"{name} must be between 0 and 50")
    if before == 0 and after == 0:
        raise ValueError("before and after must not both be zero")
    _require_recall_filters(None, None, max_rows)


def _recall_time_clause(
    occurred_from: datetime | None,
    occurred_until: datetime | None,
) -> tuple[str, tuple[object, ...]]:
    """Bound the effective event interval, start inclusive and end exclusive.

    Ranked index retrieval excludes rows without `occurred_at` from its preferred time route
    and retains a global fallback. These primitives are the answer themselves, so a record
    with no stated event time is placed at its `created_at` rather than left out of every window.
    """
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


def _neighbor_ids(
    connection: sqlite3.Connection,
    position: sqlite3.Row,
    *,
    before: int,
    after: int,
    place_id: str | None,
    identity_clause: str,
    identity_parameters: tuple[object, ...],
) -> tuple[tuple[str, int, str], ...]:
    """Read the rows immediately around one anchor, each with its own order key."""
    event_time = position["event_time"]
    row_position = position["row_position"]
    place_clause = "" if place_id is None else "AND place_id = ?"
    place_parameters: tuple[object, ...] = () if place_id is None else (place_id,)
    found: list[tuple[str, int, str]] = []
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
              {identity_clause}
            ORDER BY {RECALL_EVENT_TIME} {order}, rowid {order}
            LIMIT ?
            """,
            (event_time, event_time, row_position, *place_parameters, *identity_parameters, count),
        ).fetchall()
        found.extend(
            (row_text(row, "event_time"), int(row["row_position"]), row_text(row, "memory_id"))
            for row in rows
        )
    return tuple(found)


def _require_related_edges(edges: Sequence[str]) -> tuple[str, ...]:
    if isinstance(edges, (str, bytes)):
        raise ValueError("edges must be a sequence of edge names")
    chosen = tuple(dict.fromkeys(edges))
    unknown = tuple(edge for edge in chosen if edge not in RELATED_EDGES)
    if not chosen or unknown:
        raise ValueError(f"edges must be chosen from {', '.join(RELATED_EDGES)}")
    return chosen


def _related_memory_ids(
    connection: sqlite3.Connection,
    anchors: Sequence[str],
    *,
    edges: Sequence[str],
    ceiling: int | None,
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Return the memories each edge links the anchors to, and the edges that matched too much."""
    found: dict[str, tuple[str, ...]] = {}
    dropped: list[str] = []
    for edge in edges:
        if edge == "identity":
            keys = tuple(
                dict.fromkeys(
                    identity_id
                    for identities in identity_projections(connection, anchors).values()
                    for identity_id in identities
                )
            )
            members = tuple(
                row_text(row, "memory_id")
                for key in keys
                for row in connection.execute(IDENTITY_MEMORIES_SQL, (key, key, key))
            )
        elif edge == "evidence":
            members = tuple(
                row_text(row, "memory_id")
                for statement in (
                    "SELECT memory_id FROM memory_evidence "
                    "WHERE source_memory_id IN ({ids}) AND retired_at IS NULL",
                    "SELECT source_memory_id AS memory_id FROM memory_evidence "
                    "WHERE memory_id IN ({ids}) AND retired_at IS NULL",
                )
                for row in _rows_for_ids(connection, statement, anchors)
            )
        else:
            keys = tuple(
                dict.fromkeys(
                    row_text(row, "edge_key")
                    for row in _rows_for_ids(connection, _EDGE_KEYS[edge], anchors)
                )
            )
            members = tuple(
                row_text(row, "memory_id")
                for row in _rows_for_ids(connection, _EDGE_MEMBERS[edge], keys, key="keys")
            )
        linked = tuple(dict.fromkeys(members))
        if ceiling is not None and len(linked) > ceiling:
            dropped.append(edge)
            continue
        found[edge] = linked
    return found, tuple(dropped)


def _rows_for_ids(
    connection: sqlite3.Connection,
    statement: str,
    identifiers: Sequence[str],
    *,
    key: str = "ids",
) -> tuple[sqlite3.Row, ...]:
    """Run one `IN (...)` statement over an identifier set too large for a single bind."""
    rows: list[sqlite3.Row] = []
    for batch, placeholders in batched_ids(identifiers, batch_size=SQLITE_PARAMETER_BATCH):
        rows.extend(connection.execute(statement.format(**{key: placeholders}), tuple(batch)))
    return tuple(rows)


class RecallReads:
    """Predicate reads that answer by completeness rather than by rank."""

    def __init__(
        self,
        *,
        connections: Connections,
    ) -> None:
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
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
        near: SpatialContext | None = None,
        radius_m: float | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        entity_id: str | None = None,
    ) -> RecallRead:
        """Return every active memory whose content contains the terms, oldest first.

        This is the exhaustive counterpart to search: the answer is defined by the predicate and
        not by a relevance order, so a caller can say "these are all of them" up to `max_rows`.
        Matching is an NFKC case-folded substring over `content`, which already carries
        transcripts, visual descriptions and speech prose, so a media memory is reachable by the
        words its own record holds. No terms means the predicate is the time window alone.

        Valid time, known time, visibility, place and identity are applied before `max_rows`.
        The temporal predicate is shared with authoritative hydration. Metric scope remains a
        hydration filter, so `RecallRead.selected` still distinguishes truncation from an empty
        result when that filter drops selected rows.

        `entity_id` is an additional named-person predicate. It intersects the caller's
        `identity_id` scope before the row bound; a record can belong to both people.
        """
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
        eligibility_clause, eligibility_parameters = memory_time_clause(
            valid_at=valid_at, known_at=known_at
        )
        clauses.append(eligibility_clause)
        parameters.extend(eligibility_parameters)
        with self._connections.read_transaction() as connection:
            identity_clause, identity_parameters = identity_scope(connection, identity_id)
            if identity_clause is None:
                return RecallRead()
            entity_clause, entity_parameters = identity_scope(connection, entity_id)
            if entity_clause is None:
                return RecallRead()
            rows = connection.execute(
                f"""
                SELECT memory_id
                FROM memory_records
                WHERE forgotten_at IS NULL
                {" ".join(clauses)}
                {identity_clause}
                {entity_clause}
                ORDER BY {RECALL_EVENT_TIME}, rowid
                LIMIT ?
                """,
                (*parameters, *identity_parameters, *entity_parameters, max_rows),
            ).fetchall()
            selected = tuple(row_text(row, "memory_id") for row in rows)
            hydrated = (
                read_memories(
                    connection,
                    selected,
                    valid_at=valid_at,
                    known_at=known_at,
                    near=near,
                    radius_m=radius_m,
                    place_id=place_id,
                    identity_id=identity_id,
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
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
        near: SpatialContext | None = None,
        radius_m: float | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> RecallRead:
        """Return every active memory whose event time overlaps the window, oldest first.

        The window is half-open, start inclusive, and it is required: a window primitive with no
        bounds is the whole store, which is `list_memories`. A memory with no `occurred_at` is
        placed by its `created_at`, the same substitution the answer prompt describes, so a
        corpus that never states event times still has a timeline.
        """
        if occurred_from is None or occurred_until is None:
            raise ValueError("occurred_from and occurred_until are required")
        return self.match_memories(
            (),
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            modality=modality,
            memory_type=memory_type,
            max_rows=max_rows,
            valid_at=valid_at,
            known_at=known_at,
            near=near,
            radius_m=radius_m,
            place_id=place_id,
            identity_id=identity_id,
        )

    def neighbor_memories(
        self,
        memory_ids: Sequence[str],
        *,
        before: int = 1,
        after: int = 1,
        max_rows: int = 200,
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
        near: SpatialContext | None = None,
        radius_m: float | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> RecallRead:
        """Return the active memories adjacent to the anchors in corpus order, oldest first.

        Corpus order is `(effective event time, rowid)`. `memory_records` is a rowid table and
        every adapter writes one turn per `add`, in turn order, so the rowid breaks ties between
        records that share a timestamp by the order they arrived -- which is what "what did I say
        just before that" asks for. The anchors themselves are not returned: the step that found
        them already holds them.
        """
        anchors = tuple(dict.fromkeys(memory_ids))
        for memory_id in anchors:
            require_identifier(memory_id, "memory_id")
        _require_recall_neighbors(before, after, max_rows)
        if not anchors:
            return RecallRead()
        # ponytail: two statements per anchor, each an index-less ordered scan bounded by
        # `before`/`after`. Anchors are bounded by the caller's plan; if a plan ever wants
        # hundreds, a single window-function query over the whole ordered set is the upgrade.
        found: list[tuple[str, int, str]] = []
        anchor_ids = set(anchors)
        with self._connections.read_transaction() as connection:
            identity_clause, identity_parameters = identity_scope(connection, identity_id)
            if identity_clause is None:
                return RecallRead()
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
                found.extend(
                    _neighbor_ids(
                        connection,
                        position,
                        before=before,
                        after=after,
                        place_id=place_id,
                        identity_clause=identity_clause,
                        identity_parameters=identity_parameters,
                    )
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
                    valid_at=valid_at,
                    known_at=known_at,
                    near=near,
                    radius_m=radius_m,
                    place_id=place_id,
                    identity_id=identity_id,
                    active_only=True,
                )
                if selected
                else ()
            )
        return RecallRead(hydrated, selected=len(selected))

    def related_memories(
        self,
        memory_ids: Sequence[str],
        *,
        edges: Sequence[str] = RELATED_EDGES,
        ceiling: int | None = None,
        max_rows: int = 200,
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
        near: SpatialContext | None = None,
        radius_m: float | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> RelatedRead:
        """Return the active memories the anchors are structurally linked to, oldest first.

        The link is a column the kernel wrote -- the capture an observation was committed under,
        a recognized person, a symbolic place, a claim's lineage, an evidence edge -- so this
        read costs one query per edge and no model call. It is the counterpart to `neighbor_
        memories`: that one follows corpus order, which every corpus has and which therefore says
        nothing about a record beyond when it arrived; this one follows the structure the store
        actually knows about the records.

        The anchors are excluded, because the step that found them already holds them. `ceiling`
        drops an edge that links to more records than it allows, per edge and not per read, and
        names it in `dropped`: an edge that selects the corpus carries no information about the
        question, and gating the edges together would let one such edge discard a selective one
        beside it. Scope and hydration are `read_memories`', exactly as every other recall read.
        """
        anchors = tuple(dict.fromkeys(memory_ids))
        for memory_id in anchors:
            require_identifier(memory_id, "memory_id")
        chosen = _require_related_edges(edges)
        _require_recall_filters(None, None, max_rows)
        if ceiling is not None and (isinstance(ceiling, bool) or not isinstance(ceiling, int)):
            raise ValueError("ceiling must be an integer or None")
        if not anchors:
            return RelatedRead()
        anchor_ids = set(anchors)
        with self._connections.read_transaction() as connection:
            identity_clause, identity_parameters = identity_scope(connection, identity_id)
            if identity_clause is None:
                return RelatedRead()
            linked, dropped = _related_memory_ids(
                connection,
                anchors,
                edges=chosen,
                ceiling=ceiling,
            )
            members = {
                edge: {found for found in ids if found not in anchor_ids}
                for edge, ids in linked.items()
            }
            candidates = tuple(
                dict.fromkeys(
                    found for ids in linked.values() for found in ids if found not in anchor_ids
                )
            )
            ordered = self._ordered_candidates(
                connection,
                candidates,
                place_id=place_id,
                identity_clause=identity_clause,
                identity_parameters=identity_parameters,
            )
            selected = ordered[:max_rows]
            hydrated = (
                read_memories(
                    connection,
                    selected,
                    valid_at=valid_at,
                    known_at=known_at,
                    near=near,
                    radius_m=radius_m,
                    place_id=place_id,
                    identity_id=identity_id,
                    active_only=True,
                )
                if selected
                else ()
            )
        # Counted over the rows this read returns, not over what the edges linked to. Scope,
        # corpus order and `max_rows` all drop rows between the two, and the caller states the
        # attribution to a reader: an edge whose rows all fell out must not be named as the
        # reason a row is there.
        counts = {
            edge: sum(1 for found in selected if found in ids) for edge, ids in members.items()
        }
        return RelatedRead(
            hydrated,
            selected=len(selected),
            edges=counts,
            dropped=dropped,
        )

    def order_memory_ids(self, memory_ids: Sequence[str]) -> tuple[str, ...]:
        """Order selected active IDs by event time and SQLite insertion position.

        Several bounded recall reads can overlap or discover same-time rows in reverse order.
        Merge their already-scoped IDs without exposing rowid as a public record field.
        """
        candidates = tuple(dict.fromkeys(memory_ids))
        for memory_id in candidates:
            require_identifier(memory_id, "memory_id")
        if not candidates:
            return ()
        with self._connections.read_transaction() as connection:
            return self._ordered_candidates(
                connection,
                candidates,
                place_id=None,
                identity_clause="",
                identity_parameters=(),
            )

    def _ordered_candidates(
        self,
        connection: Connection,
        candidates: Sequence[str],
        *,
        place_id: str | None,
        identity_clause: str,
        identity_parameters: tuple[object, ...],
    ) -> tuple[str, ...]:
        """Put an unordered candidate set into corpus order, applying the pushed-down filters."""
        if not candidates:
            return ()
        place_clause = "" if place_id is None else "AND place_id = ?"
        place_parameters: tuple[object, ...] = () if place_id is None else (place_id,)
        found: list[tuple[str, int, str]] = []
        for batch, placeholders in batched_ids(candidates, batch_size=SQLITE_PARAMETER_BATCH):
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
                      {place_clause}
                      {identity_clause}
                    """,
                    (*batch, *place_parameters, *identity_parameters),
                )
            )
        return tuple(memory_id for _event_time, _row_position, memory_id in sorted(found))

    def identity_id_for_name(self, name: str, *, identity_id: str | None = None) -> str | None:
        """Resolve an unambiguous display name, with an optional explicit disambiguator.

        Unknown names return None for literal text fallback. Distinct people sharing a name
        require a matching caller identity; otherwise the optional recall step cannot run.
        """
        wanted = normalize_label(name)
        if wanted is None:
            return None
        with self._connections.connection() as connection:
            rows = connection.execute(
                """
                SELECT identity_id, name
                FROM identities
                WHERE name IS NOT NULL
                ORDER BY identity_id
                """
            ).fetchall()
            # Registry rows are canonical; merged IDs live only in identity_aliases.
            matches = {
                row_text(row, "identity_id")
                for row in rows
                if normalize_label(row_text(row, "name")) == wanted
            }
            preferred = (
                None if identity_id is None else resolve_identity_id(connection, identity_id)
            )
        if preferred in matches:
            return preferred
        if len(matches) > 1:
            raise ValueError("identity name is ambiguous; supply an identity scope")
        return next(iter(matches), None)

    def recall_digest(self) -> RecallDigest:
        """Summarize the active corpus, recomputed only after a commit.

        Three aggregate reads, none of them touching content or media: a count, the span of the
        effective event time, and what modalities and named identities exist at all.
        """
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
                "SELECT COUNT(*) AS named FROM identities WHERE name IS NOT NULL"
            ).fetchone()
        digest = RecallDigest(
            records=0 if span is None else int(span["records"]),
            earliest=None if span is None else optional_datetime_from_row(span, "earliest"),
            latest=None if span is None else optional_datetime_from_row(span, "latest"),
            modalities=tuple(row_text(row, "modality") for row in modalities),
            named_identities=0 if named is None else int(named["named"]),
        )
        if generation is not None and generation == self._connections.read_generation:
            self._digest = (generation, digest)
        return digest
