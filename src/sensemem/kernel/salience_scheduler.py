"""SalienceBudgetScheduler kernel plane: M2_full salience, retention, and M1 idle backfill."""

from __future__ import annotations

import heapq
import math
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from sensemem._validation import (
    non_negative_finite,
    non_negative_int,
    nonempty_text,
    positive_int,
    strict_bool,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store.salience_scheduler import (
    BackfillStatus,
    SalienceSchedulerStore,
)
from sensemem.plugin_abi import BackfillReport, RetentionOutcome, SalienceSnapshot

_TaskKey = tuple[str, str, str]
# Max-heap via negated priority: (-priority, seq, span_id, plugin_id, plugin_version, version_tag)
_HeapEntry = tuple[float, int, str, str, str, int]

_HIGH_SALIENCE_THRESHOLD = 0.5
_COMPACT_MIN_HEAP_SIZE = 64


@dataclass(frozen=True, slots=True)
class BackfillTask:
    """One backfill work item dequeued from the in-memory priority heap."""

    span_id: str
    plugin_id: str
    plugin_version: str
    priority: float


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number")
    return float(value)


def _median_value(values: Sequence[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    mid = count // 2
    if count % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class SalienceBudgetScheduler:
    """Modality-agnostic kernel scheduler for salience, retention, and idle backfill."""

    def __init__(
        self,
        store: SalienceSchedulerStore,
        rate_ms_per_s: float = 200.0,
        capacity_ms: float = 2_000.0,
        lookback_ns: int = 600_000_000_000,
        *,
        clock: Callable[[], float] | None = None,
        max_retries: int = 0,
    ) -> None:
        self._store = store
        self._rate_ms_per_s = non_negative_finite(rate_ms_per_s, "rate_ms_per_s")
        self._capacity_ms = non_negative_finite(capacity_ms, "capacity_ms")
        self._lookback_ns = non_negative_int(lookback_ns, "lookback_ns")
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock
        self._max_retries = non_negative_int(max_retries, "max_retries")

        self._heap_lock = threading.Lock()
        self._heap: list[_HeapEntry] = []
        self._heap_loaded = False
        self._retry_counts: dict[tuple[str, str, str], int] = {}
        self._active_versions: dict[_TaskKey, int] = {}
        self._span_keys: dict[str, set[_TaskKey]] = {}
        self._plugin_drop_epoch: dict[str, int] = {}
        self._seq = 0
        self._version_counter = 0

        self._fg_lock = threading.Lock()
        self._fg_depth = 0

        self._bucket_lock = threading.Lock()
        self._tokens_ms = self._capacity_ms
        self._last_refill_s = self._clock()

    @property
    def lookback_ns(self) -> int:
        """Configured lookback window (ns) for retroactive salience attribution."""
        return self._lookback_ns

    @property
    def is_foreground_active(self) -> bool:
        """Whether at least one foreground operation is currently preempting idle backfill."""
        with self._fg_lock:
            return self._fg_depth > 0

    @property
    def available_budget_ms(self) -> float:
        """Current token-bucket CPU-ms balance after refilling to now."""
        with self._bucket_lock:
            self._refill_locked(self._clock())
            return self._tokens_ms

    @contextmanager
    def foreground(self) -> Iterator[None]:
        """Mark a foreground critical section that immediately preempts idle backfill."""
        with self._fg_lock:
            self._fg_depth += 1
        try:
            yield
        finally:
            with self._fg_lock:
                self._fg_depth -= 1

    def get_salience(self, span_id: str) -> SalienceSnapshot | None:
        """Fetch one span's salience snapshot via a lock-free WAL read."""
        return self._store.get_salience(nonempty_text(span_id, "span_id"))

    def record_span_salience(
        self,
        span_id: str,
        initial_surprise: float,
        *,
        pinned: bool = False,
        now_ns: int | None = None,
    ) -> SalienceSnapshot:
        """Atomically record or update initial surprise and pin state for a span."""
        sid = nonempty_text(span_id, "span_id")
        surprise = non_negative_finite(initial_surprise, "initial_surprise")
        is_pinned = strict_bool(pinned, "pinned")
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")

        with self._heap_lock:
            persisted = self._store.record_span_salience(
                sid,
                surprise,
                pinned=is_pinned,
                now_ns=ts,
            )
            self._update_heap_priorities_locked((persisted,))
            return persisted

    def boost_salience(
        self,
        span_id: str,
        delta: float,
        *,
        related_span_ids: Sequence[str] = (),
        decay: float = 0.5,
        now_ns: int | None = None,
    ) -> SalienceSnapshot:
        """Retroactively boost `span_id` by `delta` and propagate `delta * decay` to relatives."""
        sid = nonempty_text(span_id, "span_id")
        boost_delta = _finite_float(delta, "delta")
        decay_factor = unit_interval(decay, "decay")
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")

        updates: dict[str, float] = {sid: boost_delta}
        propagated = boost_delta * decay_factor
        for raw_related in related_span_ids:
            rel_id = nonempty_text(raw_related, "related_span_id")
            if rel_id != sid and rel_id not in updates:
                updates[rel_id] = propagated

        with self._heap_lock:
            updated = self._store.boost_scores(updates, ts)
            self._update_heap_priorities_locked(updated)
        for snap in updated:
            if snap.span_id == sid:
                return snap
        raise AssertionError(f"missing boosted snapshot for {sid}")

    def propagate_synaptic_capture(
        self,
        anchor_span_id: str,
        delta: float,
        *,
        candidate_spans: Sequence[tuple[str, int]],
        anchor_time_ns: int,
        half_life_ns: int | None = None,
        max_neighbors: int = 8,
        now_ns: int | None = None,
        semantic_affinity_fn: Callable[[str, str], float] | None = None,
        semantic_weight: float = 0.5,
    ) -> tuple[SalienceSnapshot, ...]:
        """Synaptic Tagging & Capture (STC): conceptually selective retroactive consolidation.

        Combines temporal proximity decay within `lookback_ns` with optional latent-cause or
        entity affinity `(1 + semantic_weight * sim(anchor, rel))` (Dunsmoor et al. 2015).
        """
        sid = nonempty_text(anchor_span_id, "anchor_span_id")
        boost_delta = _finite_float(delta, "delta")
        t_anchor = non_negative_int(anchor_time_ns, "anchor_time_ns")
        hl = (
            max(1, self._lookback_ns // 3)
            if half_life_ns is None
            else positive_int(half_life_ns, "half_life_ns")
        )
        cap = positive_int(max_neighbors, "max_neighbors")
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")
        mu_sem = max(0.0, float(semantic_weight))

        in_window: list[tuple[int, str]] = []
        seen: set[str] = {sid}
        for raw_rel, span_time_ns in candidate_spans:
            rel_id = nonempty_text(raw_rel, "candidate_span_id")
            if rel_id in seen:
                continue
            dt = abs(t_anchor - non_negative_int(span_time_ns, "span_time_ns"))
            if dt <= self._lookback_ns:
                seen.add(rel_id)
                in_window.append((dt, rel_id))
        in_window.sort(key=lambda pair: (pair[0], pair[1]))

        updates: dict[str, float] = {sid: boost_delta}
        for dt, rel_id in in_window[:cap]:
            factor = 0.5 ** (float(dt) / float(hl))
            sem_mult = 1.0
            if semantic_affinity_fn is not None and mu_sem > 0.0:
                sim = max(0.0, min(1.0, float(semantic_affinity_fn(sid, rel_id))))
                sem_mult = 1.0 + mu_sem * sim
            decayed = boost_delta * factor * sem_mult
            if abs(decayed) >= 1e-4:
                updates[rel_id] = decayed

        with self._heap_lock:
            updated = self._store.boost_scores(updates, ts)
            self._update_heap_priorities_locked(updated)
        return tuple(updated)

    def record_access(
        self,
        span_id: str,
        *,
        propagated_span_ids: Sequence[str] = (),
        now_ns: int | None = None,
    ) -> SalienceSnapshot:
        """Increment `access_count` on `span_id` and `propagated_span_ids` and refresh salience."""
        sid = nonempty_text(span_id, "span_id")
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")
        targets: list[str] = [sid]
        for raw_prop in propagated_span_ids:
            prop_id = nonempty_text(raw_prop, "propagated_span_id")
            if prop_id != sid:
                targets.append(prop_id)
        with self._heap_lock:
            updated = self._store.increment_access(targets, ts)
            self._update_heap_priorities_locked(updated)
        for snap in updated:
            if snap.span_id == sid:
                return snap
        raise AssertionError(f"missing accessed snapshot for {sid}")

    def apply_retention(
        self,
        budget_bytes: int,
        *,
        span_sizes: Mapping[str, int],
        consolidated_spans: frozenset[str] = frozenset(),
    ) -> RetentionOutcome:
        """Select HOT spans within `budget_bytes`, deferring high-salience unconsolidated spans."""
        budget = non_negative_int(budget_bytes, "budget_bytes")
        validated_sizes = {
            nonempty_text(sid, "span_id"): non_negative_int(size, "span_size")
            for sid, size in span_sizes.items()
        }
        if not validated_sizes:
            return RetentionOutcome(
                kept_hot=(),
                demoted_warm=(),
                deferred_unconsolidated=(),
                hot_bytes_after=0,
            )

        snapshots = {
            snap.span_id: snap
            for snap in self._store.list_salience(span_ids=tuple(validated_sizes.keys()))
        }
        return _evaluate_retention(
            budget=budget,
            span_sizes=validated_sizes,
            snapshots=snapshots,
            consolidated_spans=consolidated_spans,
        )

    def purge_span(self, span_id: str) -> int:
        """Remove pending backfill tasks for a deleted/retracted span."""
        sid = nonempty_text(span_id, "span_id")
        with self._heap_lock:
            removed = self._store.delete_span_tasks(sid)
            keys = list(self._span_keys.pop(sid, ()))
            for key in keys:
                self._remove_key_locked(key)
                self._retry_counts.pop(key, None)
            if self._heap:
                self._heap = [item for item in self._heap if item[2] != sid]
                heapq.heapify(self._heap)
            return removed

    def enqueue_backfill(
        self,
        span_ids: Sequence[str],
        plugin_id: str,
        plugin_version: str,
        *,
        cost_units: float = 1.0,
        ewma_ms: float = 10.0,
        now_ns: int | None = None,
    ) -> int:
        """Persist cost-normalized backfill tasks prioritized by salience / cost and push to heap."""
        pid = nonempty_text(plugin_id, "plugin_id")
        pver = nonempty_text(plugin_version, "plugin_version")
        cost = max(0.25, non_negative_finite(cost_units, "cost_units"))
        latency = max(0.0, non_negative_finite(ewma_ms, "ewma_ms"))
        norm_denom = max(1.0, math.log1p(latency) * cost)
        ts = time.time_ns() if now_ns is None else non_negative_int(now_ns, "now_ns")
        unique_ids = tuple(dict.fromkeys(nonempty_text(sid, "span_id") for sid in span_ids))
        if not unique_ids:
            return 0

        with self._heap_lock:
            self._ensure_heap_loaded_locked()
            inserted = self._store.enqueue_pending_for_spans(
                unique_ids,
                pid,
                pver,
                enqueued_at_ns=ts,
            )
            for task in inserted:
                self._push_task_locked(
                    task.span_id,
                    task.plugin_id,
                    task.plugin_version,
                    task.priority / norm_denom,
                )
            return len(inserted)

    def next_task(self) -> BackfillTask | None:
        """Pop the highest-priority pending backfill task from the in-memory heap in O(log N)."""
        with self._heap_lock:
            self._ensure_heap_loaded_locked()
            return self._pop_valid_locked()

    def pending_count(self) -> int:
        """Return the number of pending backfill tasks currently tracked in memory."""
        with self._heap_lock:
            self._ensure_heap_loaded_locked()
            return len(self._active_versions)

    def drop_plugin(self, plugin_id: str) -> int:
        """Invalidate in-memory backfill entries and delete pending DB rows for `plugin_id`."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._heap_lock:
            self._ensure_heap_loaded_locked()
            removed = self._store.delete_plugin_tasks(pid, pending_only=True)
            self._plugin_drop_epoch[pid] = self._plugin_drop_epoch.get(pid, 0) + 1
            to_remove = [key for key in self._active_versions if key[1] == pid]
            for key in to_remove:
                self._remove_key_locked(key)
            self._maybe_compact_locked()
            return removed

    def step_backfill(
        self,
        runner: Callable[[str, str, str], bool],
        *,
        max_steps: int = 10,
        respect_budget: bool = True,
        min_step_cost_ms: float = 0.0,
    ) -> BackfillReport:
        """Run up to `max_steps` idle backfill tasks with foreground preemption & token bucket."""
        steps = positive_int(max_steps, "max_steps")
        use_budget = strict_bool(respect_budget, "respect_budget")
        floor_cost_ms = non_negative_finite(min_step_cost_ms, "min_step_cost_ms")
        self._ensure_heap_loaded()

        executed = 0
        succeeded = 0
        failed = 0
        preempted = 0
        budget_exhausted = False

        deferred_retries: list[tuple[BackfillTask, int]] = []
        for _ in range(steps):
            if self.is_foreground_active:
                if self.pending_count() > 0:
                    preempted += 1
                break
            if use_budget and not self._has_budget():
                if self.pending_count() > 0:
                    budget_exhausted = True
                break
            popped = self._next_task_with_epoch()
            if popped is None:
                break
            task, drop_epoch = popped
            if self.is_foreground_active:
                self._requeue_in_memory(task, drop_epoch=drop_epoch)
                preempted += 1
                break
            ok, retry_task = self._run_one_task(
                task, runner, floor_cost_ms=floor_cost_ms, drop_epoch=drop_epoch
            )
            if retry_task is not None:
                deferred_retries.append((retry_task, drop_epoch))
            executed += 1
            if ok:
                succeeded += 1
            else:
                failed += 1
        self._requeue_deferred_retries(deferred_retries)

        return BackfillReport(
            executed=executed,
            succeeded=succeeded,
            failed=failed,
            preempted=preempted,
            remaining=self.pending_count(),
            budget_exhausted=budget_exhausted,
        )

    def _requeue_deferred_retries(self, retries: Sequence[tuple[BackfillTask, int]]) -> None:
        if not retries:
            return
        with self._heap_lock:
            for retry_task, drop_epoch in retries:
                if self._plugin_drop_epoch.get(retry_task.plugin_id, 0) != drop_epoch:
                    continue
                self._push_task_locked(
                    retry_task.span_id,
                    retry_task.plugin_id,
                    retry_task.plugin_version,
                    retry_task.priority,
                )

    def _run_one_task(
        self,
        task: BackfillTask,
        runner: Callable[[str, str, str], bool],
        *,
        floor_cost_ms: float,
        drop_epoch: int,
    ) -> tuple[bool, BackfillTask | None]:
        key = (task.span_id, task.plugin_id, task.plugin_version)
        self._store.mark_task_status(task.span_id, task.plugin_id, task.plugin_version, "running")
        t0 = self._clock()
        try:
            ok = bool(runner(task.span_id, task.plugin_id, task.plugin_version))
        except Exception:
            ok = False
        t1 = self._clock()
        elapsed_ms = max(0.0, (t1 - t0) * 1_000.0)
        self._consume_budget(max(elapsed_ms, floor_cost_ms), now_s=t1)
        retry_task: BackfillTask | None = None
        dropped = False
        with self._heap_lock:
            if self._plugin_drop_epoch.get(task.plugin_id, 0) != drop_epoch:
                dropped = True
                self._retry_counts.pop(key, None)
            elif ok:
                self._retry_counts.pop(key, None)
                status: BackfillStatus = "done"
            else:
                attempts = self._retry_counts.get(key, 0) + 1
                if attempts <= self._max_retries:
                    self._retry_counts[key] = attempts
                    status = "pending"
                    retry_task = task
                else:
                    self._retry_counts.pop(key, None)
                    status = "failed"
        if not dropped:
            self._store.mark_task_status(task.span_id, task.plugin_id, task.plugin_version, status)
        return ok, retry_task

    def _ensure_heap_loaded(self) -> None:
        with self._heap_lock:
            self._ensure_heap_loaded_locked()

    def _reset_running_tasks(self) -> None:
        reset_fn = getattr(self._store, "reset_running_tasks", None)
        if callable(reset_fn):
            reset_fn()
            return
        connections = getattr(self._store, "_connections", None)
        tx_factory = getattr(connections, "transaction", None)
        if callable(tx_factory):
            with tx_factory() as connection:
                connection.execute(
                    "UPDATE backfill_queue SET status = 'pending' WHERE status = 'running'"
                )

    def _ensure_heap_loaded_locked(self) -> None:
        if self._heap_loaded:
            return
        self._reset_running_tasks()
        pending = self._store.load_pending_tasks()
        for task in pending:
            key = (task.span_id, task.plugin_id, task.plugin_version)
            if key not in self._active_versions:
                self._push_task_locked(
                    task.span_id, task.plugin_id, task.plugin_version, task.priority
                )
        self._heap_loaded = True

    def _next_task_with_epoch(self) -> tuple[BackfillTask, int] | None:
        with self._heap_lock:
            self._ensure_heap_loaded_locked()
            task = self._pop_valid_locked()
            if task is None:
                return None
            return task, self._plugin_drop_epoch.get(task.plugin_id, 0)

    def _push_task_locked(
        self,
        span_id: str,
        plugin_id: str,
        plugin_version: str,
        priority: float,
    ) -> None:
        key = (span_id, plugin_id, plugin_version)
        self._seq += 1
        self._version_counter += 1
        ver = self._version_counter
        self._active_versions[key] = ver
        self._span_keys.setdefault(span_id, set()).add(key)
        heapq.heappush(self._heap, (-priority, self._seq, span_id, plugin_id, plugin_version, ver))

    def _pop_valid_locked(self) -> BackfillTask | None:
        while self._heap:
            neg_prio, _seq, span_id, plugin_id, plugin_version, ver = heapq.heappop(self._heap)
            key = (span_id, plugin_id, plugin_version)
            if self._active_versions.get(key) != ver:
                continue
            self._remove_key_locked(key)
            return BackfillTask(
                span_id=span_id,
                plugin_id=plugin_id,
                plugin_version=plugin_version,
                priority=-neg_prio,
            )
        return None

    def _requeue_in_memory(self, task: BackfillTask, *, drop_epoch: int | None = None) -> None:
        with self._heap_lock:
            if (
                drop_epoch is not None
                and self._plugin_drop_epoch.get(task.plugin_id, 0) != drop_epoch
            ):
                return
            self._push_task_locked(task.span_id, task.plugin_id, task.plugin_version, task.priority)

    def _remove_key_locked(self, key: _TaskKey) -> None:
        self._active_versions.pop(key, None)
        keys_for_span = self._span_keys.get(key[0])
        if keys_for_span is not None:
            keys_for_span.discard(key)
            if not keys_for_span:
                self._span_keys.pop(key[0], None)

    def _maybe_compact_locked(self) -> None:
        if len(self._heap) <= _COMPACT_MIN_HEAP_SIZE:
            return
        if len(self._heap) <= 2 * len(self._active_versions):
            return
        self._heap = [
            entry
            for entry in self._heap
            if self._active_versions.get((entry[2], entry[3], entry[4])) == entry[5]
        ]
        heapq.heapify(self._heap)

    def _update_heap_priorities_locked(self, snapshots: Sequence[SalienceSnapshot]) -> None:
        if not self._heap_loaded:
            return
        for snap in snapshots:
            keys = self._span_keys.get(snap.span_id)
            if not keys:
                continue
            for key in tuple(keys):
                if key in self._active_versions:
                    self._push_task_locked(key[0], key[1], key[2], snap.salience)
        self._maybe_compact_locked()

    def _refill_locked(self, now_s: float) -> None:
        elapsed = max(0.0, now_s - self._last_refill_s)
        self._last_refill_s = now_s
        if self._rate_ms_per_s > 0.0 and elapsed > 0.0:
            self._tokens_ms = min(
                self._capacity_ms,
                self._tokens_ms + elapsed * self._rate_ms_per_s,
            )

    def _has_budget(self) -> bool:
        with self._bucket_lock:
            self._refill_locked(self._clock())
            return self._tokens_ms > 0.0

    def _consume_budget(self, cost_ms: float, *, now_s: float) -> None:
        with self._bucket_lock:
            self._refill_locked(now_s)
            self._tokens_ms = max(-self._capacity_ms, self._tokens_ms - cost_ms)


def _evaluate_retention(
    *,
    budget: int,
    span_sizes: Mapping[str, int],
    snapshots: Mapping[str, SalienceSnapshot],
    consolidated_spans: frozenset[str],
) -> RetentionOutcome:
    salience_of: dict[str, float] = {}
    updated_of: dict[str, int] = {}
    pinned_ids: list[str] = []
    unpinned_ids: list[str] = []

    for sid in span_sizes:
        snap = snapshots.get(sid)
        salience_of[sid] = 0.0 if snap is None else snap.salience
        updated_of[sid] = 0 if snap is None else snap.updated_at_ns
        if snap is not None and snap.pinned:
            pinned_ids.append(sid)
        else:
            unpinned_ids.append(sid)

    def _rank_key(sid: str) -> tuple[float, int, str]:
        return (-salience_of[sid], -updated_of[sid], sid)

    pinned_ids.sort(key=_rank_key)
    unpinned_ids.sort(key=_rank_key)

    median_salience = _median_value(tuple(salience_of.values()))
    kept_hot: list[str] = []
    demoted_warm: list[str] = []
    deferred_unconsolidated: list[str] = []
    used_bytes = 0

    for sid in pinned_ids:
        kept_hot.append(sid)
        used_bytes += span_sizes[sid]

    for sid in unpinned_ids:
        size = span_sizes[sid]
        if used_bytes + size <= budget:
            kept_hot.append(sid)
            used_bytes += size
        elif (
            salience_of[sid] > _HIGH_SALIENCE_THRESHOLD or salience_of[sid] > median_salience
        ) and sid not in consolidated_spans:
            deferred_unconsolidated.append(sid)
        else:
            demoted_warm.append(sid)

    deferred_bytes = sum(span_sizes[sid] for sid in deferred_unconsolidated)
    return RetentionOutcome(
        kept_hot=tuple(kept_hot),
        demoted_warm=tuple(demoted_warm),
        deferred_unconsolidated=tuple(deferred_unconsolidated),
        hot_bytes_after=used_bytes + deferred_bytes,
    )
