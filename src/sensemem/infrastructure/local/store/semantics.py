"""Formation and evidence: typed state committed with versions, evidence, and vectors."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime

from sensemem._corroboration import EvidenceNode
from sensemem.infrastructure.local.store._candidates import (
    FUNCTIONAL_CLAIM_PARAMETERS,
    FUNCTIONAL_CLAIM_SQL,
)
from sensemem.infrastructure.local.store._codec import (
    SQLITE_PARAMETER_BATCH,
    datetime_text,
    optional_row_text,
    prepare_write_batch,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store._corroboration import _load_nodes
from sensemem.infrastructure.local.store._identity import (
    reproject_named_identities,
    resolve_identity_id,
)
from sensemem.infrastructure.local.store._lineage import (
    add_evidence_clause,
    add_memory_evidence,
    memory_evidence_linked,
    refresh_multi_source_projections,
    require_active_memories,
    require_unretired_memories,
    require_visible_memories,
    response_policy_dependencies,
    set_forgotten,
    validate_formation_links,
    version_retired,
)
from sensemem.infrastructure.local.store._naming_projection import (
    NamingProjection,
    naming_snapshot,
    refresh_naming_documents,
)
from sensemem.infrastructure.local.store._operations import (
    active_operation_id,
    insert_operation,
    retained_evidence_edges,
)
from sensemem.infrastructure.local.store._selection import identity_scope, version_time_clause
from sensemem.infrastructure.local.store.errors import (
    ProtectedMemoryError,
    ReplacementNotVisibleError,
    StaleOperationError,
)
from sensemem.infrastructure.local.store.index import queue_memory_embeddings, write_embeddings
from sensemem.infrastructure.local.store.records import (
    read_memories,
    write_memory,
)
from sensemem.infrastructure.local.store.rows import (
    RecallRead,
    StoredEmbedding,
    StoredEvidenceClauseChange,
    StoredMemory,
    StoredOperation,
    canonical_object_json,
    require_aware,
    require_identifier,
    require_optional_identifier,
)
from sensemem.recall import RECALL_MAX_ROWS
from sensemem.spatial import RetrievalScope, SpatialContext
from sensemem.types import RecordKind


class Semantics:
    """Typed formation commits and the evidence they rest on."""

    def __init__(
        self,
        *,
        connections: Connections,
    ) -> None:
        self._connections = connections

    def delivery_evidence(
        self, memory_id: str, *, scope: RetrievalScope | None = None
    ) -> tuple[dict[str, EvidenceNode], tuple[StoredMemory, ...], bool]:
        """Read bounded current assessments and scoped records in one SQLite snapshot.

        Historical compilation uses the existing full closure path: current assessments cannot
        attest a past certificate. Scope and visibility apply to every delivered record.
        """
        require_identifier(memory_id, "memory_id")
        with self._connections.read_transaction() as connection:
            nodes, truncated = _load_nodes(connection, memory_id)
            retained = retained_evidence_edges(connection, tuple(nodes))
            retained_ids = frozenset(source for _parent, source in retained)
            records = read_memories(
                connection,
                tuple(nodes),
                valid_at=None if scope is None else scope.valid_at,
                known_at=None if scope is None else scope.known_at,
                near=None if scope is None else scope.near,
                radius_m=None if scope is None else scope.radius_m,
                place_id=None if scope is None else scope.place_id,
                identity_id=None if scope is None else scope.identity_id,
                active_only=True,
                retained_ids=retained_ids,
            )
            nodes = {
                parent: replace(
                    node,
                    assessments=tuple(
                        assessment
                        for assessment in node.assessments
                        if all(
                            source not in retained_ids or (parent, source) in retained
                            for source in assessment.sources
                        )
                    ),
                )
                for parent, node in nodes.items()
            }
        return nodes, records, truncated

    def affect_links(
        self,
        affect_ids: Sequence[str],
        *,
        limit: int = 128,
        scope: RetrievalScope | None = None,
    ) -> RecallRead:
        """Read every eligible polarity for exact affect episodes in one scoped snapshot.

        ``selected`` counts the eligible rows before the bound, so callers can withhold an
        explanation whose competing assertions could not all be read. Ordering is structural,
        never relevance-ranked; a denial competes on the same terms as an affirmation.
        """
        ids = tuple(dict.fromkeys(affect_ids))
        for memory_id in ids:
            require_identifier(memory_id, "affect_id")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= RECALL_MAX_ROWS
        ):
            raise ValueError(f"max_rows must be between 1 and {RECALL_MAX_ROWS}")
        if not ids:
            return RecallRead()
        version_clause, version_parameters = version_time_clause(
            valid_at=None if scope is None else scope.valid_at,
            known_at=None if scope is None else scope.known_at,
            active_only=True,
        )
        place_clause = ""
        place_parameters: tuple[object, ...] = ()
        if scope is not None and scope.place_id is not None:
            place_clause = "AND memory_records.place_id = ?"
            place_parameters = (scope.place_id,)
        spatial_clause = ""
        spatial_parameters: tuple[object, ...] = ()
        if scope is not None and scope.near is not None:
            near = scope.near
            spatial_clause = """
                AND s.spatial_frame_id = ? AND s.spatial_anchor = ?
                AND (s.spatial_x - ?) * (s.spatial_x - ?)
                  + (s.spatial_y - ?) * (s.spatial_y - ?)
                  + (s.spatial_z - ?) * (s.spatial_z - ?)
                  <= (? + COALESCE(s.spatial_uncertainty_m, 0))
                   * (? + COALESCE(s.spatial_uncertainty_m, 0))
            """
            assert scope.radius_m is not None
            tolerance = scope.radius_m + (near.position_uncertainty_m or 0.0)
            spatial_parameters = (
                near.frame_id,
                near.anchor.value,
                near.x,
                near.x,
                near.y,
                near.y,
                near.z,
                near.z,
                tolerance,
                tolerance,
            )
        selected = 0
        candidates: list[str] = []
        with self._connections.read_transaction() as connection:
            identity_clause, identity_parameters = identity_scope(
                connection, None if scope is None else scope.identity_id
            )
            if identity_clause is None:
                return RecallRead()
            for offset in range(0, len(ids), SQLITE_PARAMETER_BATCH // 2):
                batch = ids[offset : offset + SQLITE_PARAMETER_BATCH // 2]
                placeholders = ", ".join("?" for _memory_id in batch)
                statement = f"""
                    FROM memory_semantics AS s
                    JOIN memory_records ON memory_records.memory_id = s.memory_id
                    WHERE s.affect_id IN ({placeholders})
                      AND memory_records.forgotten_at IS NULL
                      AND EXISTS (
                          SELECT 1 FROM memory_versions AS v
                          WHERE v.memory_id = s.memory_id {version_clause}
                      )
                      AND (s.affect_object_identity_id IS NULL OR EXISTS (
                          SELECT 1 FROM identities
                          WHERE identity_id = s.affect_object_identity_id
                          UNION ALL
                          SELECT 1 FROM identity_aliases
                          WHERE alias_id = s.affect_object_identity_id
                      ))
                      {place_clause} {identity_clause} {spatial_clause}
                """
                parameters = (
                    *batch,
                    *version_parameters,
                    *place_parameters,
                    *identity_parameters,
                    *spatial_parameters,
                )
                selected += int(
                    connection.execute(f"SELECT COUNT(*) {statement}", parameters).fetchone()[0]
                )
                if len(candidates) < limit:
                    candidates.extend(
                        row_text(row, "memory_id")
                        for row in connection.execute(
                            f"""SELECT s.memory_id {statement}
                            ORDER BY s.affect_id, s.affect_role, s.affect_object_memory_id,
                                     s.affect_object_identity_id, s.affect_polarity, s.memory_id
                            LIMIT ?""",
                            (*parameters, limit - len(candidates)),
                        ).fetchall()
                    )
            records = read_memories(
                connection,
                candidates,
                valid_at=None if scope is None else scope.valid_at,
                known_at=None if scope is None else scope.known_at,
                near=None if scope is None else scope.near,
                radius_m=None if scope is None else scope.radius_m,
                place_id=None if scope is None else scope.place_id,
                identity_id=None if scope is None else scope.identity_id,
                active_only=True,
            )
        return RecallRead(records, selected=selected)

    def apply_formation(  # noqa: C901 - one atomic formation transaction
        self,
        memories: Iterable[StoredMemory],
        embeddings: Iterable[StoredEmbedding],
        *,
        evidence: Sequence[tuple[str, str, float]],
        evidence_clauses: Sequence[tuple[str, tuple[str, ...], float]] = (),
        source_memory_ids: Sequence[str],
        narrowed: Sequence[tuple[str, str | None, str]] = (),
        recipe: str,
        completed_at: datetime,
        operation: StoredOperation | None = None,
        forget_ids: Sequence[str] = (),
        require_active: Sequence[str] = (),
        require_unretired: Sequence[str] = (),
        require_visible: Sequence[str] = (),
        preserve_response_policies: bool = False,
        projection_identity_id: str | None = None,
        naming_projection: NamingProjection | None = None,
    ) -> bool:
        """Commit derived records, evidence, and source completion in one transaction.

        `operation` logs the control-plane operation that produced these records in the same
        transaction. Consolidation passes no `source_memory_ids`, so no `formation_runs` marker
        is written and the derived record stays open to further independent evidence.
        `forget_ids` is consolidation forgetting: sources the derived record replaces in ordinary
        recall, retired in this same commit and cleared again by rolling the operation back.
        `narrowed` is `(memory_id, place_id, metadata_json)` for records already written whose
        inherited columns no longer hold for all their evidence. When `place_id` changes, the
        record's existing embeddings are re-queued so Zvec's `place_id` filter stays authoritative.
        `require_active` names memories that must still exist and still be un-forgotten inside
        this transaction; if any moved since the caller validated it, nothing is written and
        `StaleOperationError` is raised. `require_unretired` names memories whose current version
        must additionally still stand, without excluding hidden reinforcement targets.
        `require_active` deliberately does not check version retirement.
        `require_visible` is stricter formation evidence: the record must still exist,
        be un-forgotten, and have a visible, unretired latest recorded version, if typed.
        Unlike reinforcement targets, inferred premises cannot remain hidden at commit.

        The lineage rule supersedes overlapping `STATE` versions only when the new assertion
        has sufficient authority and confidence; a user-stated `TRAIT` supersedes every
        overlapping version. Both include records nobody showed the backend. Those
        `(memory_id, version)` pairs are recorded on the operation row as `superseded` so
        `rollback_operation` can restore exactly them.
        """
        supplied_memories, supplied_embeddings, supplied_by_memory = prepare_write_batch(
            memories,
            embeddings,
        )
        if projection_identity_id is not None:
            require_identifier(projection_identity_id, "projection_identity_id")
        sources = tuple(dict.fromkeys(source_memory_ids))
        require_identifier(recipe, "recipe")
        require_aware(completed_at, "completed_at")
        validate_formation_links(sources, forget_ids, evidence)
        for memory_id, members, confidence in evidence_clauses:
            require_identifier(memory_id, "memory_id")
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("evidence clause confidence must be between zero and one")
            if not members or len(set(members)) != len(members):
                raise ValueError("evidence clause members must be non-empty and unique")
        with self._connections.transaction() as connection:
            # Same in-transaction idempotency check `apply_control_operation` makes: a duplicate
            # that arrives after the caller's pre-check must be refused, not surface as a
            # unique-index violation.
            if (
                operation is not None
                and active_operation_id(connection, operation.operation_key) is not None
            ):
                return False
            require_active_memories(connection, require_active)
            require_unretired_memories(connection, require_unretired)
            require_visible_memories(connection, require_visible)
            protected = (
                response_policy_dependencies(connection)
                if preserve_response_policies
                else frozenset()
            )
            blocked = protected.intersection(
                (
                    *(memory.memory_id for memory in supplied_memories),
                    *(memory_id for memory_id, _source, _confidence in evidence),
                    *(memory_id for memory_id, _members, _confidence in evidence_clauses),
                    *(memory_id for memory_id, _place, _metadata in narrowed),
                    *forget_ids,
                )
            )
            if blocked:
                raise ProtectedMemoryError(blocked)
            naming_before = naming_snapshot(
                connection,
                (
                    *(memory.memory_id for memory in supplied_memories),
                    *(memory_id for memory_id, _source, _confidence in evidence),
                    *forget_ids,
                ),
                identity_ids=tuple(
                    dict.fromkeys(
                        (
                            *(
                                memory.context.identity_id
                                for memory in supplied_memories
                                if memory.context is not None
                                and memory.context.identity_id is not None
                            ),
                            *(() if projection_identity_id is None else (projection_identity_id,)),
                        )
                    )
                ),
                force=projection_identity_id is not None,
            )
            if any(
                connection.execute(
                    """
                    SELECT 1 FROM formation_runs
                    WHERE source_memory_id = ? AND recipe = ?
                    """,
                    (source_memory_id, recipe),
                ).fetchone()
                is not None
                for source_memory_id in sources
            ):
                return False
            # What this operation has to roll back is measured before anything is written: a
            # restated record the store already holds attaches its own cited evidence on the way
            # through `write_memory`, so the link's absence beforehand, not who inserted it,
            # says whether this operation created it.
            already_linked = {
                (memory_id, source_memory_id)
                for memory_id, source_memory_id, _confidence in evidence
                if memory_evidence_linked(connection, memory_id, source_memory_id)
            }
            activated = tuple(
                memory.memory_id
                for memory in supplied_memories
                if memory.context is not None and version_retired(connection, memory.memory_id)
            )
            transaction_memory_ids: set[str] = set()
            superseded: list[tuple[str, int]] = []
            clause_memory_ids = {memory_id for memory_id, _members, _confidence in evidence_clauses}
            for memory in supplied_memories:
                has_explicit_clause = memory.memory_id in clause_memory_ids
                superseded_before = len(superseded)
                write_memory(
                    connection,
                    memory,
                    supplied_embedding_ids=supplied_by_memory[memory.memory_id],
                    transaction_memory_ids=transaction_memory_ids,
                    superseded=superseded,
                    write_context_evidence=not has_explicit_clause,
                    context_recorded_at=completed_at if has_explicit_clause else None,
                )
                transaction_memory_ids.add(memory.memory_id)
                # Attribute implicit retirement to the incoming proposal, so automatic
                # formation can discard it and retry its valid siblings as one batch.
                if protected.intersection(
                    memory_id for memory_id, _version in superseded[superseded_before:]
                ):
                    raise ProtectedMemoryError((memory.memory_id,))
            for memory_id, place_id, metadata_json in narrowed:
                current = connection.execute(
                    "SELECT place_id FROM memory_records WHERE memory_id = ?",
                    (memory_id,),
                ).fetchone()
                connection.execute(
                    """
                    UPDATE memory_records
                    SET place_id = ?,
                        metadata_json = ?,
                        updated_at = MAX(updated_at, ?)
                    WHERE memory_id = ?
                    """,
                    (
                        place_id,
                        canonical_object_json(metadata_json),
                        datetime_text(completed_at),
                        memory_id,
                    ),
                )
                if current is not None and optional_row_text(current, "place_id") != place_id:
                    queue_memory_embeddings(
                        connection,
                        memory_id,
                        exclude=supplied_by_memory.get(memory_id, set()),
                    )
            write_embeddings(connection, supplied_embeddings)
            linked: list[tuple[str, str]] = []
            clause_changes: list[StoredEvidenceClauseChange] = []
            for memory_id, members, confidence in evidence_clauses:
                change = add_evidence_clause(
                    connection,
                    memory_id,
                    members,
                    confidence=confidence,
                    recorded_at=completed_at,
                )
                if change is not None:
                    clause_changes.append(change)
            for memory_id, source_memory_id, confidence in evidence:
                add_memory_evidence(
                    connection,
                    memory_id,
                    source_memory_id,
                    confidence=confidence,
                    recorded_at=completed_at,
                )
                pair = (memory_id, source_memory_id)
                if pair not in already_linked:
                    already_linked.add(pair)
                    linked.append(pair)
            refresh_multi_source_projections(
                connection,
                supplied_memories,
                changed_at=completed_at,
            )
            if forget_ids:
                try:
                    require_visible_memories(
                        connection, tuple(memory.memory_id for memory in supplied_memories)
                    )
                except StaleOperationError as error:
                    raise ReplacementNotVisibleError(
                        "consolidation cannot retire sources behind an invisible replacement"
                    ) from error
            # Forgetting comes first: the projection has to be computed against the records that
            # remain, so consolidation forgetting a naming assertion stops projecting its name.
            forgotten: tuple[str, ...] = ()
            if operation is not None:
                forgotten = set_forgotten(connection, forget_ids, forgotten_at=completed_at)
            reproject_named_identities(
                connection,
                tuple(memory.memory_id for memory in supplied_memories)
                + tuple(memory_id for memory_id, _source, _confidence in evidence)
                + tuple(forget_ids),
            )
            if (
                projection_identity_id is not None
                and resolve_identity_id(connection, projection_identity_id) is None
            ):
                raise StaleOperationError(
                    f"{projection_identity_id} is no longer an active identity"
                )
            connection.executemany(
                """
                INSERT INTO formation_runs (source_memory_id, recipe, completed_at)
                VALUES (?, ?, ?)
                """,
                (
                    (source_memory_id, recipe, datetime_text(completed_at))
                    for source_memory_id in sources
                ),
            )
            if operation is not None:
                insert_operation(
                    connection,
                    replace(
                        operation,
                        activated_ids=activated,
                        forgotten_ids=forgotten,
                        linked=tuple(linked),
                        clause_changes=tuple(clause_changes),
                        superseded=tuple(dict.fromkeys(superseded)),
                    ),
                )
            refresh_naming_documents(
                connection,
                naming_before,
                naming_projection,
                # A staged display name may already match. The committed naming assertion
                # still owns refreshing its indexed documents and their atomic retrieval keys.
                force_ids=() if projection_identity_id is None else (projection_identity_id,),
            )
        return True

    def formation_completed(self, source_memory_id: str, recipe: str) -> bool:
        """Return whether one source was successfully formed with this recipe."""
        require_identifier(source_memory_id, "source_memory_id")
        require_identifier(recipe, "recipe")
        with self._connections.connection() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM formation_runs
                WHERE source_memory_id = ? AND recipe = ?
                """,
                (source_memory_id, recipe),
            ).fetchone()
        return row is not None

    def add_memory_evidence(
        self,
        memory_id: str,
        source_memory_id: str,
        *,
        confidence: float,
        recorded_at: datetime,
    ) -> bool:
        """Attach independent evidence and version the derived confidence projection."""
        require_identifier(memory_id, "memory_id")
        require_identifier(source_memory_id, "source_memory_id")
        require_aware(recorded_at, "recorded_at")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be between zero and one")
        with self._connections.transaction() as connection:
            added = add_evidence_clause(
                connection,
                memory_id,
                (source_memory_id,),
                confidence=float(confidence),
                recorded_at=recorded_at,
            )
            # Independent evidence is what makes an inferred naming assertion visible, so it is
            # also what can move the projection.
            reproject_named_identities(connection, (memory_id,))
            return added is not None

    def read_functional_lineage_representatives(
        self,
        lineage_ids: Sequence[str],
        *,
        per_lineage_limit: int,
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
        near: SpatialContext | None = None,
        radius_m: float | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> tuple[tuple[StoredMemory, ...], frozenset[str]]:
        """Read bounded current representatives for functional claim lineages.

        This is a completion read for context compilation, not a second retrieval route.  It starts
        from the lineage index, then uses ``read_memories`` for authoritative bitemporal, place,
        identity, and metric-scope filtering before it retains the rows for each distinct value.
        The compiler chooses one deliverable representative only after confidence, support, and
        consent checks, so an ineligible copy cannot hide an eligible copy of the same assertion.
        The value bound is applied after scope, so repeated or historical copies of the same
        assertion do not by themselves make a current claim incomplete.  The read may scan all
        current visible candidate rows of a requested lineage before identity and metric scope
        can prove which values survive; it never scans an unrelated lineage or uses a relevance
        score to choose a representative.
        """
        if not lineage_ids:
            return (), frozenset()
        for lineage_id in lineage_ids:
            require_identifier(lineage_id, "lineage_id")
        if (
            isinstance(per_lineage_limit, bool)
            or not isinstance(per_lineage_limit, int)
            or per_lineage_limit <= 0
        ):
            raise ValueError("per_lineage_limit must be a positive integer")
        version_clause, version_parameters = version_time_clause(
            valid_at=valid_at, known_at=known_at, active_only=True
        )
        selected_ids: list[str] = []
        with self._connections.read_transaction() as connection:
            for lineage_id in dict.fromkeys(lineage_ids):
                rows = connection.execute(
                    f"""
                    SELECT s.memory_id AS memory_id
                    FROM memory_semantics AS s
                    JOIN memory_versions AS v ON v.memory_id = s.memory_id
                    JOIN memory_records AS r ON r.memory_id = s.memory_id
                    WHERE s.lineage_id = ?
                      AND {FUNCTIONAL_CLAIM_SQL}
                      AND r.forgotten_at IS NULL
                      {version_clause}
                    ORDER BY s.memory_id
                    """,
                    (
                        lineage_id,
                        *FUNCTIONAL_CLAIM_PARAMETERS,
                        *version_parameters,
                    ),
                ).fetchall()
                selected_ids.extend(row_text(row, "memory_id") for row in rows)
            scoped = read_memories(
                connection,
                selected_ids,
                valid_at=valid_at,
                known_at=known_at,
                near=near,
                radius_m=radius_m,
                place_id=place_id,
                identity_id=identity_id,
                active_only=True,
            )
        representatives: list[StoredMemory] = []
        values: dict[str, set[str]] = {}
        incomplete: set[str] = set()
        for memory in scoped:
            context = memory.context
            if context is None or context.lineage_id is None or context.value is None:
                continue
            lineage_values = values.setdefault(context.lineage_id, set())
            if context.value in lineage_values:
                representatives.append(memory)
                continue
            if len(lineage_values) >= per_lineage_limit:
                incomplete.add(context.lineage_id)
                continue
            lineage_values.add(context.value)
            representatives.append(memory)
        return tuple(representatives), frozenset(incomplete)

    def read_co_derived_event_ids(
        self,
        memory_ids: Sequence[str],
        *,
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
        near: SpatialContext | None = None,
        radius_m: float | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Return, per memory, the active event records formed from the same observations.

        The edge is shared evidence: an event is reported for a memory exactly when both cite
        one `memory_evidence.source_memory_id`. That is co-occurrence inside one capture and
        not a cause, and the memory itself is never its own co-derived event. Both the join and
        scoped visibility check run in one read transaction. Empty entries are dropped, so a
        missing key means no event shares this memory's observations.
        """
        ids = tuple(dict.fromkeys(memory_ids))
        for memory_id in ids:
            require_identifier(memory_id, "memory_id")
        require_optional_identifier(place_id, "place_id")
        require_optional_identifier(identity_id, "identity_id")
        if not ids:
            return {}
        # Both evidence sides are read as of the same transaction time the versions are, so a
        # link retired after `known_at` still joins the pair it joined then.
        current = "{alias}.retired_at IS NULL"
        as_of = (
            "{alias}.recorded_at <= ? AND ({alias}.retired_at IS NULL OR {alias}.retired_at > ?)"
        )
        clause = current if known_at is None else as_of
        known_parameters: tuple[object, ...] = (
            () if known_at is None else (datetime_text(known_at), datetime_text(known_at))
        )
        derived: dict[str, list[str]] = {}
        # Half a batch: each statement binds the cue IDs once and the time bounds twice.
        with self._connections.read_transaction() as connection:
            for offset in range(0, len(ids), SQLITE_PARAMETER_BATCH // 2):
                batch = ids[offset : offset + SQLITE_PARAMETER_BATCH // 2]
                placeholders = ", ".join("?" for _memory_id in batch)
                for row in connection.execute(
                    f"""
                    SELECT DISTINCT cue.memory_id AS memory_id, ev.memory_id AS event_id
                    FROM memory_evidence AS cue
                    JOIN memory_evidence AS ev
                        ON ev.source_memory_id = cue.source_memory_id
                        AND ev.memory_id <> cue.memory_id
                    JOIN memory_semantics AS s ON s.memory_id = ev.memory_id
                    WHERE cue.memory_id IN ({placeholders}) AND s.kind = ?
                      AND {clause.format(alias="cue")} AND {clause.format(alias="ev")}
                    """,
                    (*batch, RecordKind.EVENT.value, *known_parameters, *known_parameters),
                ).fetchall():
                    derived.setdefault(row_text(row, "memory_id"), []).append(
                        row_text(row, "event_id")
                    )
            if not derived:
                return {}
            candidates = tuple(
                dict.fromkeys(event_id for events in derived.values() for event_id in events)
            )
            active = {
                memory.memory_id
                for memory in read_memories(
                    connection,
                    candidates,
                    valid_at=valid_at,
                    known_at=known_at,
                    near=near,
                    radius_m=radius_m,
                    place_id=place_id,
                    identity_id=identity_id,
                    active_only=True,
                )
            }
        return {
            memory_id: standing
            for memory_id, events in sorted(derived.items())
            if (standing := tuple(sorted(event for event in events if event in active)))
        }
