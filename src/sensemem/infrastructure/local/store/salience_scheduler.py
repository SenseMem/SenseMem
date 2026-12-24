"""SQLite persistence for SalienceBudgetScheduler (`span_salience` and `backfill_queue`)."""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from sensemem._validation import non_negative_finite, non_negative_int, nonempty_text, strict_bool
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store._codec import (
    batched_ids,
    row_float,
    row_int,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.plugin_abi import SalienceSnapshot

BackfillStatus: TypeAlias = Literal["pending", "running", "done", "failed"]
_VALID_BACKFILL_STATUSES = frozenset({"pending", "running", "done", "failed"})
ACCESS_SALIENCE_WEIGHT = 0.25


def compute_salience_score(
    initial_surprise: float,
    boost_score: float,
    access_count: int,
) -> float:
    """Combine initial surprise, retroactive boosts, and log-scaled access frequency."""
    return max(
        0.0,
        initial_surprise + boost_score + ACCESS_SALIENCE_WEIGHT * math.log1p(access_count),
    )


@dataclass(frozen=True, slots=True)
class StoredBackfillTask:
    """One persisted row in `backfill_queue`."""

    span_id: str
    plugin_id: str
    plugin_version: str
    priority: float
    status: BackfillStatus = "pending"
    enqueued_at_ns: int = 0


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number")
    return float(value)


def _validate_status(status: str) -> BackfillStatus:
    if status == "pending":
        return "pending"
    if status == "running":
        return "running"
    if status == "done":
        return "done"
    if status == "failed":
        return "failed"
    raise ValidationError(f"invalid backfill task status: {status!r}")


def _snapshot_from_row(row: sqlite3.Row) -> SalienceSnapshot:
    pinned_raw = row_int(row, "pinned")
    if pinned_raw not in (0, 1):
        raise StoredDataError("stored span_salience.pinned must be 0 or 1")
    return SalienceSnapshot(
        span_id=row_text(row, "span_id"),
        initial_surprise=row_float(row, "initial_surprise"),
        boost_score=row_float(row, "boost_score"),
        access_count=row_int(row, "access_count"),
        salience=row_float(row, "salience"),
        pinned=bool(pinned_raw),
        updated_at_ns=row_int(row, "updated_at_ns"),
    )


def _task_from_row(row: sqlite3.Row) -> StoredBackfillTask:
    raw_status = row_text(row, "status")
    if raw_status not in _VALID_BACKFILL_STATUSES:
        raise StoredDataError(f"stored backfill_queue status is invalid: {raw_status!r}")
    status = _validate_status(raw_status)
    return StoredBackfillTask(
        span_id=row_text(row, "span_id"),
        plugin_id=row_text(row, "plugin_id"),
        plugin_version=row_text(row, "plugin_version"),
        priority=row_float(row, "priority"),
        status=status,
        enqueued_at_ns=row_int(row, "enqueued_at_ns"),
    )


def _normalize_boost_updates(
    updates: Mapping[str, float] | Sequence[tuple[str, float]],
) -> dict[str, float]:
    pairs = updates.items() if isinstance(updates, Mapping) else updates
    accumulated: dict[str, float] = {}
    for raw_span_id, raw_delta in pairs:
        span_id = nonempty_text(raw_span_id, "span_id")
        delta = _finite_float(raw_delta, "delta")
        accumulated[span_id] = accumulated.get(span_id, 0.0) + delta
    return accumulated


def _fetch_snapshots_in_connection(
    connection: sqlite3.Connection,
    span_ids: Sequence[str],
) -> dict[str, SalienceSnapshot]:
    result: dict[str, SalienceSnapshot] = {}
    for batch, placeholders in batched_ids(span_ids):
        rows = connection.execute(
            f"""
            SELECT span_id, initial_surprise, boost_score, access_count,
                   salience, pinned, updated_at_ns
            FROM span_salience
            WHERE span_id IN ({placeholders})
            """,
            tuple(batch),
        ).fetchall()
        for row in rows:
            snap = _snapshot_from_row(row)
            result[snap.span_id] = snap
    return result


def _upsert_snapshots_in_connection(
    connection: sqlite3.Connection,
    snapshots: Sequence[SalienceSnapshot],
) -> None:
    connection.executemany(
        """
        INSERT INTO span_salience (
            span_id, initial_surprise, boost_score, access_count,
            salience, pinned, updated_at_ns
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(span_id) DO UPDATE SET
            initial_surprise = excluded.initial_surprise,
            boost_score = excluded.boost_score,
            access_count = excluded.access_count,
            salience = excluded.salience,
            pinned = excluded.pinned,
            updated_at_ns = excluded.updated_at_ns
        """,
        [
            (
                snap.span_id,
                snap.initial_surprise,
                snap.boost_score,
                snap.access_count,
                snap.salience,
                1 if snap.pinned else 0,
                snap.updated_at_ns,
            )
            for snap in snapshots
        ],
    )
    connection.executemany(
        """
        UPDATE backfill_queue
        SET priority = ?
        WHERE span_id = ? AND status = 'pending'
        """,
        [(snap.salience, snap.span_id) for snap in snapshots],
    )


class SalienceSchedulerStore:
    """Durable WAL store for span salience scores and backfill task queues.

    All reads execute on pooled WAL read transactions (`read_transaction()`) so they
    never serialize behind write locks; all mutations execute in short `transaction()`
    blocks.
    """

    def __init__(self, connections: Connections) -> None:
        self._connections = connections

    def upsert_salience(self, snapshot: SalienceSnapshot) -> SalienceSnapshot:
        """Insert or update one span salience snapshot and sync pending backfill priorities."""
        validated = SalienceSnapshot(
            span_id=nonempty_text(snapshot.span_id, "span_id"),
            initial_surprise=non_negative_finite(snapshot.initial_surprise, "initial_surprise"),
            boost_score=_finite_float(snapshot.boost_score, "boost_score"),
            access_count=non_negative_int(snapshot.access_count, "access_count"),
            salience=non_negative_finite(snapshot.salience, "salience"),
            pinned=bool(snapshot.pinned),
            updated_at_ns=non_negative_int(snapshot.updated_at_ns, "updated_at_ns"),
        )
        with self._connections.transaction() as connection:
            _upsert_snapshots_in_connection(connection, (validated,))
        return validated

    def record_span_salience(
        self,
        span_id: str,
        initial_surprise: float,
        *,
        pinned: bool = False,
        now_ns: int | None = None,
    ) -> SalienceSnapshot:
        """Atomically record initial surprise and pin state without clobbering boosts."""
        sid = nonempty_text(span_id, "span_id")
        surprise = non_negative_finite(initial_surprise, "initial_surprise")
        is_pinned = strict_bool(pinned, "pinned")
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")
        with self._connections.transaction() as connection:
            existing = _fetch_snapshots_in_connection(connection, (sid,)).get(sid)
            boost_score = 0.0 if existing is None else existing.boost_score
            access_count = 0 if existing is None else existing.access_count
            salience = compute_salience_score(surprise, boost_score, access_count)
            row = connection.execute(
                """
                INSERT INTO span_salience (
                    span_id, initial_surprise, boost_score, access_count,
                    salience, pinned, updated_at_ns
                )
                VALUES (?, ?, 0.0, 0, ?, ?, ?)
                ON CONFLICT (span_id) DO UPDATE SET
                    initial_surprise = excluded.initial_surprise,
                    salience = excluded.salience,
                    pinned = excluded.pinned,
                    updated_at_ns = excluded.updated_at_ns
                RETURNING span_id, initial_surprise, boost_score, access_count,
                          salience, pinned, updated_at_ns
                """,
                (sid, surprise, salience, 1 if is_pinned else 0, ts),
            ).fetchone()
            if row is None:
                raise StoredDataError(f"failed to persist span_salience row for {sid}")
            persisted = _snapshot_from_row(row)
            connection.execute(
                """
                UPDATE backfill_queue
                SET priority = ?
                WHERE span_id = ? AND status = 'pending'
                """,
                (persisted.salience, persisted.span_id),
            )
        return persisted

    def get_salience(self, span_id: str) -> SalienceSnapshot | None:
        """Read one span's salience snapshot using a WAL read transaction."""
        normalized = nonempty_text(span_id, "span_id")
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                """
                SELECT span_id, initial_surprise, boost_score, access_count,
                       salience, pinned, updated_at_ns
                FROM span_salience
                WHERE span_id = ?
                """,
                (normalized,),
            ).fetchone()
        return None if row is None else _snapshot_from_row(row)

    def list_salience(
        self,
        *,
        span_ids: Sequence[str] | None = None,
    ) -> tuple[SalienceSnapshot, ...]:
        """List stored salience snapshots (all or filtered by `span_ids`) via WAL read."""
        if span_ids is not None:
            unique_ids = tuple(dict.fromkeys(nonempty_text(sid, "span_id") for sid in span_ids))
            if not unique_ids:
                return ()
            with self._connections.read_transaction() as connection:
                existing = _fetch_snapshots_in_connection(connection, unique_ids)
            ordered = sorted(
                existing.values(),
                key=lambda snap: (-snap.salience, -snap.updated_at_ns, snap.span_id),
            )
            return tuple(ordered)
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT span_id, initial_surprise, boost_score, access_count,
                       salience, pinned, updated_at_ns
                FROM span_salience
                ORDER BY salience DESC, updated_at_ns DESC, span_id ASC
                """
            ).fetchall()
        return tuple(_snapshot_from_row(row) for row in rows)

    def boost_scores(
        self,
        updates: Mapping[str, float] | Sequence[tuple[str, float]],
        now_ns: int | None = None,
    ) -> tuple[SalienceSnapshot, ...]:
        """Atomically apply batch salience boost deltas and sync pending backfill priorities."""
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")
        deltas = _normalize_boost_updates(updates)
        if not deltas:
            return ()
        span_ids = tuple(deltas.keys())
        with self._connections.transaction() as connection:
            existing = _fetch_snapshots_in_connection(connection, span_ids)
            updated: list[SalienceSnapshot] = []
            for span_id in span_ids:
                delta = deltas[span_id]
                prev = existing.get(span_id)
                initial = 0.0 if prev is None else prev.initial_surprise
                new_boost = delta if prev is None else prev.boost_score + delta
                access_count = 0 if prev is None else prev.access_count
                pinned = False if prev is None else prev.pinned
                updated.append(
                    SalienceSnapshot(
                        span_id=span_id,
                        initial_surprise=initial,
                        boost_score=new_boost,
                        access_count=access_count,
                        salience=compute_salience_score(initial, new_boost, access_count),
                        pinned=pinned,
                        updated_at_ns=ts,
                    )
                )
            _upsert_snapshots_in_connection(connection, updated)
        return tuple(updated)

    def increment_access(
        self,
        span_ids: Sequence[str],
        now_ns: int | None = None,
    ) -> tuple[SalienceSnapshot, ...]:
        """Atomically increment `access_count` and recompute salience for a batch of spans."""
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")
        unique_ids = tuple(dict.fromkeys(nonempty_text(sid, "span_id") for sid in span_ids))
        if not unique_ids:
            return ()
        with self._connections.transaction() as connection:
            existing = _fetch_snapshots_in_connection(connection, unique_ids)
            updated: list[SalienceSnapshot] = []
            for span_id in unique_ids:
                prev = existing.get(span_id)
                initial = 0.0 if prev is None else prev.initial_surprise
                boost = 0.0 if prev is None else prev.boost_score
                access_count = 1 if prev is None else prev.access_count + 1
                pinned = False if prev is None else prev.pinned
                updated.append(
                    SalienceSnapshot(
                        span_id=span_id,
                        initial_surprise=initial,
                        boost_score=boost,
                        access_count=access_count,
                        salience=compute_salience_score(initial, boost, access_count),
                        pinned=pinned,
                        updated_at_ns=ts,
                    )
                )
            _upsert_snapshots_in_connection(connection, updated)
        return tuple(updated)

    def enqueue_tasks_returning(
        self,
        tasks: Sequence[StoredBackfillTask],
    ) -> tuple[StoredBackfillTask, ...]:
        """Insert pending backfill tasks (`INSERT OR IGNORE`) and return newly inserted rows."""
        if not tasks:
            return ()
        validated = [
            StoredBackfillTask(
                span_id=nonempty_text(task.span_id, "span_id"),
                plugin_id=nonempty_text(task.plugin_id, "plugin_id"),
                plugin_version=nonempty_text(task.plugin_version, "plugin_version"),
                priority=_finite_float(task.priority, "priority"),
                status=_validate_status(task.status),
                enqueued_at_ns=non_negative_int(task.enqueued_at_ns, "enqueued_at_ns"),
            )
            for task in tasks
        ]
        inserted: list[StoredBackfillTask] = []
        with self._connections.transaction() as connection:
            for task in validated:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO backfill_queue (
                        span_id, plugin_id, plugin_version, priority, status, enqueued_at_ns
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.span_id,
                        task.plugin_id,
                        task.plugin_version,
                        task.priority,
                        task.status,
                        task.enqueued_at_ns,
                    ),
                )
                if cursor.rowcount > 0:
                    inserted.append(task)
        return tuple(inserted)

    def enqueue_tasks(self, tasks: Sequence[StoredBackfillTask]) -> int:
        """Insert pending backfill tasks (`INSERT OR IGNORE`) and return inserted row count."""
        return len(self.enqueue_tasks_returning(tasks))

    def enqueue_pending_for_spans(
        self,
        span_ids: Sequence[str],
        plugin_id: str,
        plugin_version: str,
        *,
        enqueued_at_ns: int | None = None,
    ) -> tuple[StoredBackfillTask, ...]:
        """Atomically read span salience and enqueue pending backfill tasks in one transaction."""
        pid = nonempty_text(plugin_id, "plugin_id")
        pver = nonempty_text(plugin_version, "plugin_version")
        ts = (
            time.time_ns()
            if enqueued_at_ns is None
            else non_negative_int(enqueued_at_ns, "enqueued_at_ns")
        )
        unique_ids = tuple(dict.fromkeys(nonempty_text(sid, "span_id") for sid in span_ids))
        if not unique_ids:
            return ()
        inserted: list[StoredBackfillTask] = []
        with self._connections.transaction() as connection:
            snapshots = _fetch_snapshots_in_connection(connection, unique_ids)
            for sid in unique_ids:
                snap = snapshots.get(sid)
                priority = 0.0 if snap is None else snap.salience
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO backfill_queue (
                        span_id, plugin_id, plugin_version, priority, status, enqueued_at_ns
                    )
                    VALUES (?, ?, ?, ?, 'pending', ?)
                    """,
                    (sid, pid, pver, priority, ts),
                )
                if cursor.rowcount > 0:
                    inserted.append(
                        StoredBackfillTask(
                            span_id=sid,
                            plugin_id=pid,
                            plugin_version=pver,
                            priority=priority,
                            status="pending",
                            enqueued_at_ns=ts,
                        )
                    )
        return tuple(inserted)

    def load_pending_tasks(self) -> tuple[StoredBackfillTask, ...]:
        """Load all pending backfill tasks in priority order using a WAL read transaction."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT span_id, plugin_id, plugin_version, priority, status, enqueued_at_ns
                FROM backfill_queue
                WHERE status = 'pending'
                ORDER BY priority DESC, enqueued_at_ns ASC,
                         span_id ASC, plugin_id ASC, plugin_version ASC
                """
            ).fetchall()
        return tuple(_task_from_row(row) for row in rows)

    def mark_task_status(
        self,
        span_id: str,
        plugin_id: str,
        plugin_version: str,
        status: BackfillStatus,
    ) -> bool:
        """Transition one backfill task row to a new status in a short write transaction."""
        sid = nonempty_text(span_id, "span_id")
        pid = nonempty_text(plugin_id, "plugin_id")
        pver = nonempty_text(plugin_version, "plugin_version")
        validated_status = _validate_status(status)
        with self._connections.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE backfill_queue
                SET status = ?
                WHERE span_id = ? AND plugin_id = ? AND plugin_version = ?
                """,
                (validated_status, sid, pid, pver),
            )
            return cursor.rowcount > 0

    def delete_plugin_tasks(self, plugin_id: str, *, pending_only: bool = True) -> int:
        """Delete queued tasks for `plugin_id` (pending tasks by default)."""
        pid = nonempty_text(plugin_id, "plugin_id")
        query = (
            "DELETE FROM backfill_queue WHERE plugin_id = ? AND status = 'pending'"
            if pending_only
            else "DELETE FROM backfill_queue WHERE plugin_id = ?"
        )
        with self._connections.transaction() as connection:
            cursor = connection.execute(query, (pid,))
            return cursor.rowcount

    def delete_span_tasks(self, span_id: str) -> int:
        """Delete pending backfill tasks for ``span_id``."""
        sid = nonempty_text(span_id, "span_id")
        with self._connections.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM backfill_queue WHERE span_id = ? AND status = 'pending'",
                (sid,),
            )
            return cursor.rowcount

    def count_pending(self) -> int:
        """Count pending backfill tasks using a WAL read transaction."""
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS cnt FROM backfill_queue WHERE status = 'pending'"
            ).fetchone()
        return 0 if row is None else row_int(row, "cnt")
