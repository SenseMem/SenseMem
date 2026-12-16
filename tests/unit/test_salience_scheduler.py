"""Unit tests for Stage P3 SalienceSchedulerStore and SalienceBudgetScheduler."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from sensemem.builtin_plugins.visual_surprise import (
    VisualSurprisePlugin,
    compute_visual_surprise,
)
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local import DataDirectoryInUseError
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.salience_scheduler import (
    SalienceSchedulerStore,
    StoredBackfillTask,
)
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.plugin_abi import (
    ChannelSlice,
    OmniPlugin,
    PluginInput,
    PluginOutput,
    StreamFrame,
    validate_plugin_output,
)


class _FakeClock:
    def __init__(self, start_s: float = 100.0) -> None:
        self.now_s = start_s

    def __call__(self) -> float:
        return self.now_s

    def advance(self, delta_s: float) -> None:
        self.now_s += delta_s


def _make_textured_patch(
    seed: int = 7, shape: tuple[int, ...] = (32, 32)
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.2, 0.6, size=shape).astype(np.float32)


def test_visual_surprise_suppresses_flicker_and_camera_shake() -> None:
    prev = _make_textured_patch(seed=42, shape=(32, 32))

    # Global +/-45% multiplicative brightness flicker (0 FP)
    bright_mult = (prev * 1.45).astype(np.float32)
    dark_mult = (prev * 0.55).astype(np.float32)
    assert compute_visual_surprise(prev, bright_mult, gyro_norm_rad_s=0.1) < 0.5
    assert compute_visual_surprise(prev, dark_mult, gyro_norm_rad_s=0.1) < 0.5

    # Global +/-45% additive brightness flicker (0 FP)
    bright_add = (prev + 0.45).astype(np.float32)
    dark_add = (prev - 0.45).astype(np.float32)
    assert compute_visual_surprise(prev, bright_add, gyro_norm_rad_s=0.1) < 0.5
    assert compute_visual_surprise(prev, dark_add, gyro_norm_rad_s=0.1) < 0.5

    # Flicker plus mild sensor noise still stays below 0.5
    rng = np.random.default_rng(99)
    noisy_flicker = (prev * 1.45 + rng.normal(0.0, 0.004, size=prev.shape)).astype(np.float32)
    assert compute_visual_surprise(prev, noisy_flicker, gyro_norm_rad_s=0.1) < 0.5

    # Heavy camera shake (gyro_norm = 3.2 > 2.8 rad/s) returns 0.0 even on drastic patch change
    completely_different = _make_textured_patch(seed=123, shape=(32, 32)) + np.float32(0.4)
    assert compute_visual_surprise(prev, completely_different, gyro_norm_rad_s=3.2) == 0.0


def test_visual_surprise_detects_localized_object_placement() -> None:
    prev = _make_textured_patch(seed=11, shape=(32, 32))
    curr = prev.copy()
    # Simulate placing keys on a 4x4 region while head is steady (gyro_norm = 0.2)
    curr[12:16, 14:18] = np.float32(0.95)
    surprise = compute_visual_surprise(prev, curr, gyro_norm_rad_s=0.2)
    assert surprise > 3.0

    # Also works on 3D RGB patches
    prev_rgb = _make_textured_patch(seed=12, shape=(32, 32, 3))
    curr_rgb = prev_rgb.copy()
    curr_rgb[10:14, 10:14, :] = np.float32(0.95)
    assert compute_visual_surprise(prev_rgb, curr_rgb, gyro_norm_rad_s=0.2) > 3.0
    assert compute_visual_surprise(prev_rgb, (prev_rgb * 1.45).astype(np.float32)) < 0.5


def test_visual_surprise_validation_errors() -> None:
    a = np.zeros((8, 8), dtype=np.float32)
    b = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValidationError):
        compute_visual_surprise(a, b)
    bad = a.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValidationError):
        compute_visual_surprise(a, bad)
    with pytest.raises(ValidationError):
        compute_visual_surprise(a, a, gyro_norm_rad_s=-0.1)


def test_visual_surprise_plugin_omni_abi_with_imu_gating() -> None:
    plugin = VisualSurprisePlugin(gyro_gate_rad_s=2.8)
    assert isinstance(plugin, OmniPlugin)
    assert plugin.manifest.plugin_id == "sensemem.builtin.visual_surprise"
    assert plugin.manifest.role == "stream"
    assert plugin.manifest.accepts_media_type("image/png")
    assert plugin.manifest.accepts_media_type("sensor/imu")

    prev = _make_textured_patch(seed=11, shape=(32, 32))
    curr = prev.copy()
    curr[12:16, 14:18] = np.float32(0.95)
    packed_patches = np.stack([prev.reshape(-1), curr.reshape(-1)], axis=0).astype("<f4").tobytes()
    cam_slice = ChannelSlice(
        channel_id="camera.front",
        media_type="sensor/patch",
        mono_start_ns=0,
        mono_end_ns=100_000_000,
        wall_start_ns=1_000_000,
        wall_end_ns=101_000_000,
        sample_count=2,
        axis_count=32 * 32,
        samples_bytes=packed_patches,
        rollup={"patch_shape": [32, 32]},
    )

    steady_imu_frame = StreamFrame.from_samples(
        stream_id="wearable",
        channel_id="imu.main",
        mono_ns=0,
        wall_utc_ns=1_000_000,
        media_type="sensor/imu",
        samples=[[0.0, 0.0, 9.81, 0.1, 0.1, 0.0]],
        sample_rate_hz=100.0,
    )
    steady_imu = ChannelSlice(
        channel_id="imu.main",
        media_type="sensor/imu",
        mono_start_ns=0,
        mono_end_ns=100_000_000,
        wall_start_ns=1_000_000,
        wall_end_ns=101_000_000,
        sample_count=1,
        axis_count=6,
        samples_bytes=steady_imu_frame.payload,
    )
    steady_input = PluginInput(
        span_id="span-steady",
        mono_window_ns=(0, 100_000_000),
        wall_window_ns=(1_000_000, 101_000_000),
        channel_slices={"camera.front": cam_slice, "imu.main": steady_imu},
    )
    steady_out = validate_plugin_output(plugin.process("hot_path", steady_input), steady_input)
    assert steady_out.surprise_signal is not None
    assert steady_out.surprise_signal > 3.0

    shake_imu_frame = StreamFrame.from_samples(
        stream_id="wearable",
        channel_id="imu.main",
        mono_ns=0,
        wall_utc_ns=1_000_000,
        media_type="sensor/imu",
        samples=[[0.0, 0.0, 9.81, 3.2, 0.0, 0.0]],
        sample_rate_hz=100.0,
    )
    shake_imu = ChannelSlice(
        channel_id="imu.main",
        media_type="sensor/imu",
        mono_start_ns=0,
        mono_end_ns=100_000_000,
        wall_start_ns=1_000_000,
        wall_end_ns=101_000_000,
        sample_count=1,
        axis_count=6,
        samples_bytes=shake_imu_frame.payload,
    )
    shake_input = PluginInput(
        span_id="span-shake",
        mono_window_ns=(0, 100_000_000),
        wall_window_ns=(1_000_000, 101_000_000),
        channel_slices={"camera.front": cam_slice, "imu.main": shake_imu},
    )
    shake_out = validate_plugin_output(plugin.process("hot_path", shake_input), shake_input)
    assert shake_out.surprise_signal == 0.0

    # Rollup patch pair with global flicker stays below 0.5
    flicker_slice = ChannelSlice(
        channel_id="vision.patch",
        media_type="image/raw",
        mono_start_ns=0,
        mono_end_ns=100_000_000,
        wall_start_ns=1_000_000,
        wall_end_ns=101_000_000,
        rollup={
            "prev_patch": prev.tolist(),
            "curr_patch": (prev * 1.45).astype(np.float32).tolist(),
        },
    )
    flicker_input = PluginInput(
        span_id="span-flicker",
        mono_window_ns=(0, 100_000_000),
        wall_window_ns=(1_000_000, 101_000_000),
        channel_slices={"vision.patch": flicker_slice},
    )
    flicker_out = validate_plugin_output(plugin.process("seal_time", flicker_input), flicker_input)
    assert flicker_out.surprise_signal is not None
    assert flicker_out.surprise_signal < 0.5

    # No visual slices returns empty PluginOutput
    empty_input = PluginInput(
        span_id="span-empty",
        mono_window_ns=(0, 100_000_000),
        wall_window_ns=(1_000_000, 101_000_000),
        channel_slices={"imu.main": steady_imu},
    )
    assert plugin.process("hot_path", empty_input) == PluginOutput()

    # Optional patch_reader hook
    custom_plugin = VisualSurprisePlugin(patch_reader=lambda _in: (prev, curr))
    custom_out = custom_plugin.process("seal_time", empty_input)
    assert custom_out.surprise_signal is not None
    assert custom_out.surprise_signal > 3.0
    plugin.close()
    custom_plugin.close()


def test_retroactive_boost_keeps_target_span_under_tight_25pct_budget(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)

        span_ids = [f"span-{i:02d}" for i in range(20)]
        span_sizes = dict.fromkeys(span_ids, 1_000)
        for idx, sid in enumerate(span_ids):
            # Target span-03 initially has very low surprise (0.05)
            surprise = 0.05 if sid == "span-03" else 0.10 + 0.01 * idx
            scheduler.record_span_salience(sid, surprise, now_ns=1_000 + idx)

        # Delayed retroactive boost on span-03 with propagation to neighbor span-02
        boosted = scheduler.boost_salience(
            "span-03",
            delta=2.5,
            related_span_ids=("span-02",),
            decay=0.5,
            now_ns=50_000,
        )
        assert boosted.span_id == "span-03"
        assert boosted.boost_score == pytest.approx(2.5)
        assert boosted.salience == pytest.approx(2.55)

        neighbor = scheduler.get_salience("span-02")
        assert neighbor is not None
        assert neighbor.boost_score == pytest.approx(1.25)

        # 25% HOT budget = 5,000 bytes (fits only 5 of 20 spans)
        outcome = scheduler.apply_retention(
            budget_bytes=5_000,
            span_sizes=span_sizes,
            consolidated_spans=frozenset(span_ids),
        )
        assert "span-03" in outcome.kept_hot
        assert "span-02" in outcome.kept_hot
        assert len(outcome.kept_hot) == 5
        assert len(outcome.demoted_warm) == 15
        assert outcome.deferred_unconsolidated == ()
        assert outcome.hot_bytes_after == 5_000
    finally:
        connections.close()


def test_retention_pins_and_defers_unconsolidated_high_salience(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)

        scheduler.record_span_salience("pinned-low", 0.01, pinned=True, now_ns=10)
        scheduler.record_span_salience("high-top", 2.0, now_ns=20)
        scheduler.record_span_salience("high-unconsolidated", 1.2, now_ns=30)
        scheduler.record_span_salience("low-1", 0.1, now_ns=40)
        scheduler.record_span_salience("low-2", 0.1, now_ns=50)

        sizes = {
            "pinned-low": 1_000,
            "high-top": 1_000,
            "high-unconsolidated": 1_000,
            "low-1": 1_000,
            "low-2": 1_000,
        }
        # Budget fits 2 spans: pinned-low + high-top
        outcome = scheduler.apply_retention(
            budget_bytes=2_000,
            span_sizes=sizes,
            consolidated_spans=frozenset({"low-1", "low-2"}),
        )
        assert outcome.kept_hot == ("pinned-low", "high-top")
        assert outcome.deferred_unconsolidated == ("high-unconsolidated",)
        assert set(outcome.demoted_warm) == {"low-1", "low-2"}
        assert outcome.hot_bytes_after == 3_000

        # Once consolidated, high-unconsolidated can be demoted to warm
        after = scheduler.apply_retention(
            budget_bytes=2_000,
            span_sizes=sizes,
            consolidated_spans=frozenset(sizes.keys()),
        )
        assert after.deferred_unconsolidated == ()
        assert "high-unconsolidated" in after.demoted_warm
        assert after.hot_bytes_after == 2_000
    finally:
        connections.close()


def test_record_access_increments_and_propagates(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)
        s0 = scheduler.record_span_salience("s-main", 0.2, now_ns=100)
        scheduler.record_span_salience("s-rel", 0.2, now_ns=100)

        s1 = scheduler.record_access("s-main", propagated_span_ids=("s-rel",), now_ns=200)
        assert s1.access_count == 1
        assert s1.salience > s0.salience

        rel = scheduler.get_salience("s-rel")
        assert rel is not None
        assert rel.access_count == 1
        assert rel.salience > 0.2
    finally:
        connections.close()


def test_m1_500_span_heap_dequeues_in_order_without_db_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)

        span_ids = [f"span-{i:04d}" for i in range(500)]
        for i, sid in enumerate(span_ids):
            # Deterministic varied salience
            scheduler.record_span_salience(sid, float((i * 37) % 500) / 100.0, now_ns=i + 1)

        inserted = scheduler.enqueue_backfill(span_ids, "plugin.ocr", "1.0.0", now_ns=1_000)
        assert inserted == 500
        # Duplicate enqueue is ignored by INSERT OR IGNORE
        assert scheduler.enqueue_backfill(span_ids, "plugin.ocr", "1.0.0", now_ns=2_000) == 0

        # Boost one low-salience span and verify its heap priority jumps to the top
        scheduler.boost_salience("span-0000", delta=10.0, now_ns=3_000)

        # Spy on DB reads: next_task() must NOT touch SQLite at all!
        read_calls = 0
        original_read_tx = connections.read_transaction

        @contextmanager
        def _counting_read_tx() -> Iterator[object]:
            nonlocal read_calls
            read_calls += 1
            with original_read_tx() as conn:
                yield conn

        monkeypatch.setattr(connections, "read_transaction", _counting_read_tx)

        def _forbid_load() -> tuple[StoredBackfillTask, ...]:
            raise AssertionError("load_pending_tasks must not be called during next_task()")

        monkeypatch.setattr(store, "load_pending_tasks", _forbid_load)

        dequeued = []
        while (task := scheduler.next_task()) is not None:
            dequeued.append(task)

        assert read_calls == 0
        assert len(dequeued) == 500
        assert dequeued[0].span_id == "span-0000"
        priorities = [item.priority for item in dequeued]
        assert priorities == sorted(priorities, reverse=True)
    finally:
        connections.close()


def test_m1_lazy_heap_reload_after_restart(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        sched1 = SalienceBudgetScheduler(store=store)
        sched1.record_span_salience("s1", 0.2, now_ns=1)
        sched1.record_span_salience("s2", 1.8, now_ns=2)
        sched1.enqueue_backfill(["s1", "s2"], "plugin.asr", "1.0.0", now_ns=10)

        # Simulate process restart with a fresh scheduler over the same store
        sched2 = SalienceBudgetScheduler(store=store)
        first = sched2.next_task()
        second = sched2.next_task()
        assert first is not None and first.span_id == "s2"
        assert second is not None and second.span_id == "s1"
        assert sched2.next_task() is None
    finally:
        connections.close()


def test_m1_foreground_preemption_immediate_and_mid_batch(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)
        scheduler.enqueue_backfill([f"s-{i}" for i in range(6)], "plugin.face", "1.0.0", now_ns=1)

        executed: list[str] = []

        def _runner(span_id: str, plugin_id: str, plugin_version: str) -> bool:
            executed.append(f"{span_id}:{plugin_id}:{plugin_version}")
            return True

        # Active foreground preempts immediately before any task runs
        with scheduler.foreground():
            assert scheduler.is_foreground_active
            report = scheduler.step_backfill(_runner, max_steps=6)
        assert not scheduler.is_foreground_active
        assert report.executed == 0
        assert report.preempted == 1
        assert report.remaining == 6
        assert executed == []

        # Mid-batch preemption: enter foreground from another thread after 2 tasks
        fg_entered = threading.Event()
        release_fg = threading.Event()

        def _hold_foreground() -> None:
            with scheduler.foreground():
                fg_entered.set()
                release_fg.wait(timeout=5.0)

        bg_thread: threading.Thread | None = None

        def _preempting_runner(span_id: str, plugin_id: str, plugin_version: str) -> bool:
            nonlocal bg_thread
            executed.append(span_id)
            if len(executed) == 2:
                bg_thread = threading.Thread(target=_hold_foreground)
                bg_thread.start()
                assert fg_entered.wait(timeout=5.0)
            return True

        mid_report = scheduler.step_backfill(_preempting_runner, max_steps=6)
        release_fg.set()
        if bg_thread is not None:
            bg_thread.join(timeout=5.0)

        assert mid_report.executed == 2
        assert mid_report.succeeded == 2
        assert mid_report.preempted == 1
        assert mid_report.remaining == 4
        assert store.count_pending() == 4
    finally:
        connections.close()


def test_m1_token_bucket_exhaustion_and_refill(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        clock = _FakeClock(start_s=10.0)
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(
            store=store,
            rate_ms_per_s=100.0,
            capacity_ms=25.0,
            clock=clock,
        )
        scheduler.enqueue_backfill([f"t-{i}" for i in range(5)], "plugin.ocr", "1.0.0", now_ns=1)

        def _slow_runner(span_id: str, plugin_id: str, plugin_version: str) -> bool:
            del span_id, plugin_id, plugin_version
            # Consume 15ms of simulated CPU time per task
            clock.advance(0.015)
            return True

        # Start with 25ms tokens:
        # Task 1: +1.5ms refill -> 25ms (capped) - 15ms = 10ms
        # Task 2: +1.5ms refill -> 11.5ms - 15ms = -3.5ms -> exhausted before Task 3!
        rep1 = scheduler.step_backfill(_slow_runner, max_steps=5, respect_budget=True)
        assert rep1.executed == 2
        assert rep1.succeeded == 2
        assert rep1.budget_exhausted is True
        assert rep1.remaining == 3

        # Immediate retry stays exhausted
        rep2 = scheduler.step_backfill(_slow_runner, max_steps=5, respect_budget=True)
        assert rep2.executed == 0
        assert rep2.budget_exhausted is True
        assert rep2.remaining == 3

        # Advance 0.1s -> +10ms refill -> +6.5ms tokens available -> runs 1 more task
        clock.advance(0.1)
        rep3 = scheduler.step_backfill(_slow_runner, max_steps=5, respect_budget=True)
        assert rep3.executed == 1
        assert rep3.budget_exhausted is True
        assert rep3.remaining == 2

        # respect_budget=False drains remaining tasks regardless of empty bucket
        rep4 = scheduler.step_backfill(_slow_runner, max_steps=5, respect_budget=False)
        assert rep4.executed == 2
        assert rep4.remaining == 0
        assert rep4.budget_exhausted is False
    finally:
        connections.close()


def test_m1_failed_runner_and_drop_plugin(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)
        scheduler.enqueue_backfill(["a1", "a2", "a3"], "plugin.alpha", "1.0.0", now_ns=1)
        scheduler.enqueue_backfill(["b1", "b2"], "plugin.beta", "1.0.0", now_ns=2)

        # Drop plugin.alpha: cleans both heap and DB pending rows
        removed = scheduler.drop_plugin("plugin.alpha")
        assert removed == 3
        assert scheduler.pending_count() == 2
        assert store.count_pending() == 2

        # Runner returns False on b1 and raises on b2
        def _failing_runner(span_id: str, plugin_id: str, plugin_version: str) -> bool:
            del plugin_id, plugin_version
            if span_id == "b1":
                return False
            raise RuntimeError("boom")

        report = scheduler.step_backfill(_failing_runner, max_steps=5)
        assert report.executed == 2
        assert report.succeeded == 0
        assert report.failed == 2
        assert report.remaining == 0
        assert store.count_pending() == 0
    finally:
        connections.close()


def test_store_directory_isolation_and_concurrent_dirs(tmp_path: Path) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    conn_a = Connections(dir_a)
    try:
        with pytest.raises(DataDirectoryInUseError):
            Connections(dir_a)

        conn_b = Connections(dir_b)
        try:
            sched_a = SalienceBudgetScheduler(SalienceSchedulerStore(conn_a))
            sched_b = SalienceBudgetScheduler(SalienceSchedulerStore(conn_b))
            sched_a.record_span_salience("s1", 1.5, now_ns=10)
            sched_b.record_span_salience("s1", 0.3, now_ns=10)
            snap_a = sched_a.get_salience("s1")
            snap_b = sched_b.get_salience("s1")
            assert snap_a is not None and snap_a.salience == pytest.approx(1.5)
            assert snap_b is not None and snap_b.salience == pytest.approx(0.3)
        finally:
            conn_b.close()
    finally:
        conn_a.close()


def test_kernel_scheduler_is_modality_agnostic_and_persists_wall_utc_ns(tmp_path: Path) -> None:
    assert not hasattr(SalienceBudgetScheduler, "score_visual_patch")
    assert not hasattr(SalienceBudgetScheduler, "gyro_gate_rad_s")

    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)
        before_ns = time.time_ns()
        snap = scheduler.record_span_salience("s-wall", 1.2)
        scheduler.enqueue_backfill(["s-wall"], "plugin.ocr", "1.0.0")
        after_ns = time.time_ns()

        assert before_ns <= snap.updated_at_ns <= after_ns
        pending = store.load_pending_tasks()
        assert len(pending) == 1
        assert before_ns <= pending[0].enqueued_at_ns <= after_ns
    finally:
        connections.close()


def _run_barrier_workers(workers: list[Callable[[], None]]) -> None:
    barrier = threading.Barrier(len(workers))
    errors: list[BaseException] = []

    def _wrapped(fn: Callable[[], None]) -> None:
        try:
            barrier.wait(timeout=5.0)
            fn()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_wrapped, args=(fn,)) for fn in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)
        assert not thread.is_alive()
    assert errors == []


def test_concurrent_record_span_salience_and_boost_salience_is_atomic(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(store=store)
        scheduler.record_span_salience("s-race", 0.5, now_ns=1_000)

        def _boost_worker() -> None:
            for _ in range(25):
                scheduler.boost_salience("s-race", delta=0.1)

        def _record_worker() -> None:
            for _ in range(25):
                scheduler.record_span_salience("s-race", 1.5, pinned=True)

        def _access_worker() -> None:
            for _ in range(25):
                scheduler.record_access("s-race")

        _run_barrier_workers(
            [*([_boost_worker] * 4), *([_record_worker] * 4), *([_access_worker] * 2)]
        )
        snap = scheduler.get_salience("s-race")
        assert snap is not None
        expected_boost = 4 * 25 * 0.1
        expected_access = 2 * 25
        expected_salience = 1.5 + expected_boost + 0.25 * math.log1p(expected_access)
        assert snap.initial_surprise == pytest.approx(1.5)
        assert snap.boost_score == pytest.approx(expected_boost)
        assert snap.access_count == expected_access
        assert snap.pinned is True
        assert snap.salience == pytest.approx(expected_salience)
    finally:
        connections.close()


def test_store_concurrent_record_span_salience_and_boost_scores_is_atomic(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        store.record_span_salience("s-store", 0.25, now_ns=10)

        def _store_record() -> None:
            for _ in range(30):
                store.record_span_salience("s-store", 2.0)

        def _store_boost() -> None:
            for _ in range(30):
                store.boost_scores({"s-store": 0.25})

        _run_barrier_workers([_store_record, _store_record, _store_boost, _store_boost])
        snap = store.get_salience("s-store")
        assert snap is not None
        assert snap.initial_surprise == pytest.approx(2.0)
        assert snap.boost_score == pytest.approx(15.0)
        assert snap.salience == pytest.approx(17.0)
    finally:
        connections.close()


def test_token_bucket_debt_floored_at_negative_capacity(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        clock = _FakeClock(start_s=50.0)
        store = SalienceSchedulerStore(connections)
        scheduler = SalienceBudgetScheduler(
            store=store,
            rate_ms_per_s=100.0,
            capacity_ms=25.0,
            clock=clock,
        )
        scheduler.enqueue_backfill(["slow-1", "next-2"], "plugin.heavy", "1.0.0", now_ns=1)

        def _very_slow_runner(span_id: str, plugin_id: str, plugin_version: str) -> bool:
            del span_id, plugin_id, plugin_version
            clock.advance(0.5)  # 500ms >> 25ms capacity
            return True

        rep1 = scheduler.step_backfill(_very_slow_runner, max_steps=2, respect_budget=True)
        assert rep1.executed == 1
        assert rep1.budget_exhausted is True
        assert rep1.remaining == 1
        # Debt is floored at -capacity_ms (-25.0), not -475.0
        assert scheduler.available_budget_ms == pytest.approx(-25.0)

        # Advancing 0.3s refills +30ms -> +5ms positive balance, allowing next-2 to run
        clock.advance(0.3)
        assert scheduler.available_budget_ms == pytest.approx(5.0)
        rep2 = scheduler.step_backfill(_very_slow_runner, max_steps=2, respect_budget=True)
        assert rep2.executed == 1
        assert rep2.remaining == 0
    finally:
        connections.close()


def test_drop_plugin_cold_start_and_concurrent_syncs_heap_and_db(tmp_path: Path) -> None:
    connections = Connections(tmp_path)
    try:
        store = SalienceSchedulerStore(connections)
        sched1 = SalienceBudgetScheduler(store=store)
        sched1.enqueue_backfill(["a1", "a2"], "plugin.alpha", "1.0.0", now_ns=1)
        sched1.enqueue_backfill(["b1", "b2"], "plugin.beta", "1.0.0", now_ns=2)

        # Fresh scheduler (heap not yet loaded) drops plugin.alpha cleanly across heap & DB
        sched2 = SalienceBudgetScheduler(store=store)
        assert sched2.drop_plugin("plugin.alpha") == 2
        assert sched2.pending_count() == 2
        assert store.count_pending() == 2

        def _enqueue_alpha() -> None:
            for i in range(40):
                sched2.enqueue_backfill([f"ax-{i}"], "plugin.alpha", "1.0.0", now_ns=100 + i)

        def _enqueue_beta() -> None:
            for i in range(40):
                sched2.enqueue_backfill([f"bx-{i}"], "plugin.beta", "1.0.0", now_ns=100 + i)

        def _drop_alpha() -> None:
            for _ in range(20):
                sched2.drop_plugin("plugin.alpha")

        _run_barrier_workers([_enqueue_alpha, _enqueue_beta, _drop_alpha, _drop_alpha])
        sched2.drop_plugin("plugin.alpha")
        db_pending = store.load_pending_tasks()
        assert sched2.pending_count() == len(db_pending) == 42

        heap_keys: list[tuple[str, str, str]] = []
        while (task := sched2.next_task()) is not None:
            heap_keys.append((task.span_id, task.plugin_id, task.plugin_version))
        db_keys = [(t.span_id, t.plugin_id, t.plugin_version) for t in db_pending]
        assert set(heap_keys) == set(db_keys)
        assert len(heap_keys) == len(db_keys)
        assert all(pid == "plugin.beta" for _, pid, _ in heap_keys)
    finally:
        connections.close()
