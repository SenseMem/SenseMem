"""Unit tests for Stage P1 OmniPluginABI and PluginRuntime."""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from sensemem import (
    AsyncMemory,
    BreakerSnapshot,
    ClaimDraft,
    ClaimView,
    DeviceProfileConfig,
    Memory,
    MemoryPlugins,
    MemorySettings,
    Modality,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ReadCandidate,
    ReadContext,
    ReadProposal,
    StreamFrame,
    TriggerTier,
)
from sensemem.builtin_plugins.mcp_adapter import MCPPluginAdapter
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local import LocalStore
from sensemem.kernel.plugin_runtime import PluginRuntime, run_wave_tasks
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import IsolationMode, PluginRole, validate_plugin_output


class _StubEmbedder:
    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "stub"

    @property
    def embedding_space(self) -> str:
        return "stub-v1"

    @property
    def embedding_dimension(self) -> int:
        return 4

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple((1.0, 0.0, 0.0, 0.0) for _ in inputs)

    def close(self) -> None:
        return None


class _ImuGpsContextPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.imu_gps_context",
            version="1.0.0",
            capabilities=frozenset({"context.place", "context.activity"}),
            accepted_media_types=frozenset({"sensor/imu", "sensor/gps"}),
            trigger_tiers=frozenset({"seal_time", "idle_backfill"}),
            isolation="inline",
            timeout_ms=200,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        imu_slice = plugin_input.channel_slices["imu.accel_gyro"]
        arr = imu_slice.samples_array()
        activity = "walking" if float(np.mean(np.abs(arr))) > 0.5 else "still"
        draft = ClaimDraft(
            kind="context_primitive",
            subject_id=plugin_input.span_id,
            predicate="Activity",
            object_value={"label": activity},
            confidence=0.9,
            evidence_refs=(f"{plugin_input.span_id}:imu.accel_gyro",),
            valid_from_ns=plugin_input.mono_window_ns[0],
            valid_until_ns=plugin_input.mono_window_ns[1],
        )
        return PluginOutput(claims=(draft,))

    def close(self) -> None:
        return None


class _FaceVoicePlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.face_voice_combo",
            version="2.1.0",
            capabilities=frozenset({"identity.face", "identity.voiceprint"}),
            accepted_media_types=frozenset({"image/*", "audio/*"}),
            trigger_tiers=frozenset({"hot_path", "seal_time"}),
            isolation="thread",
            timeout_ms=500,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="person:alice",
                    predicate="voice_only_id",
                    object_value={"entity_id": "alice", "turns": []},
                    confidence=0.88,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            ),
            derived_views=(
                PluginDerivedView(
                    kind="identity_summary",
                    text="alice identified via voiceprint without ASR transcript",
                    evidence_refs=(plugin_input.span_id,),
                ),
            ),
        )

    def close(self) -> None:
        return None


class _ForgedRefPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.forged",
            version="0.1.0",
            capabilities=frozenset({"test.bad"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id="s1",
                    predicate="p1",
                    object_value={"x": 1},
                    confidence=0.9,
                    evidence_refs=("ungranted_blob_id",),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


class _FailThenRecoverPlugin:
    def __init__(self, *, fail: bool) -> None:
        self.fail = fail

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.flaky",
            version="1.0.0",
            capabilities=frozenset({"test.flaky"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="thread",
            timeout_ms=100,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        if self.fail:
            raise RuntimeError("boom")
        return PluginOutput()

    def close(self) -> None:
        return None


class _SlowHungProcessPlugin:
    def __init__(self, *, hang_on_odd: bool = True) -> None:
        self._hang_on_odd = hang_on_odd

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.hung_proc",
            version="1.0.0",
            capabilities=frozenset({"test.proc"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=100,
            max_standby=0,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if self._hang_on_odd and plugin_input.span_id.endswith("hang"):
            time.sleep(5.0)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="alive",
                    object_value=True,
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


def test_device_profile_presets() -> None:
    glasses = DeviceProfileConfig.for_profile("glasses")
    mobile = DeviceProfileConfig.for_profile("mobile")
    edge = DeviceProfileConfig.for_profile("edge_host")
    assert glasses.default_isolation == "thread"
    assert glasses.max_standby == 0
    assert glasses.backfill_rate_ms_per_s == 0.0
    assert mobile.backfill_rate_ms_per_s == 150.0
    assert edge.max_standby == 1


def test_memory_hotplug_imu_gps_and_face_voiceprint_without_asr(tmp_path: Path) -> None:
    with Memory.from_plugins(
        tmp_path / "mem",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        imu_manifest = mem.register_plugin(_ImuGpsContextPlugin())
        fv_manifest = mem.register_plugin(_FaceVoicePlugin())
        assert {m.plugin_id for m in mem.list_plugins() if m.role == "stream"} == {
            imu_manifest.plugin_id,
            fv_manifest.plugin_id,
        }

        frame = StreamFrame.from_samples(
            stream_id="s1",
            channel_id="imu.accel_gyro",
            mono_ns=0,
            wall_utc_ns=1_700_000_000_000_000_000,
            media_type="sensor/imu",
            samples=np.ones((20, 6), dtype=np.float32),
            sample_rate_hz=50.0,
        )
        mem.ingest_frame(frame)
        span = mem.seal_evidence_span("s1", 0, 380_000_000, span_id="span_0")
        slices = mem.load_evidence_window("s1", 0, 380_000_000)

        p_in = PluginInput(
            span_id=span.span_id,
            mono_window_ns=(span.mono_start_ns, span.mono_end_ns),
            wall_window_ns=(span.wall_start_ns, span.wall_end_ns),
            channel_slices=slices,
        )
        imu_res = mem.run_plugin("ext.imu_gps_context", "seal_time", p_in)
        fv_res = mem.run_plugin("ext.face_voice_combo", "seal_time", p_in)
        assert imu_res.ok and imu_res.output is not None
        assert imu_res.output.claims[0].object_value["label"] == "walking"  # type: ignore[index]
        assert fv_res.ok and fv_res.output is not None
        assert fv_res.output.claims[0].predicate == "voice_only_id"

        assert mem.unregister_plugin("ext.imu_gps_context") is True
        assert mem.unregister_plugin("ext.imu_gps_context") is False
        assert len([m for m in mem.list_plugins() if m.role == "stream"]) == 1


def test_boundary_validation_and_persisted_circuit_breaker(tmp_path: Path) -> None:
    db_dir = tmp_path / "cb"
    with LocalStore(db_dir) as store:
        rt = PluginRuntime(store=store.evidence_axis, failure_threshold=2, cooldown_seconds=0.05)
        rt.register_plugin(_ForgedRefPlugin())
        rt.register_plugin(_FailThenRecoverPlugin(fail=True))

        p_in = PluginInput(
            span_id="span_x",
            mono_window_ns=(0, 100),
            wall_window_ns=(0, 100),
            channel_slices={},
            existing_claims=(
                ClaimView(
                    claim_id="c_retracted",
                    kind="state",
                    subject_id="s1",
                    predicate="p",
                    object_value="v",
                    plugin_id="p",
                    plugin_version="1",
                    confidence=1.0,
                    evidence_refs=("span_x",),
                    valid_from_ns=0,
                    valid_until_ns=None,
                    known_at_ns=0,
                    status="retracted",
                    epoch=1,
                ),
            ),
        )
        bad = rt.invoke("ext.forged", "seal_time", p_in)
        assert not bad.ok
        assert bad.error_code == "invalid_output"
        with pytest.raises(ValidationError, match="unknown plugin"):
            rt.invoke("missing.plugin", "seal_time", p_in)

        r1 = rt.invoke("ext.flaky", "seal_time", p_in)
        r2 = rt.invoke("ext.flaky", "seal_time", p_in)
        r3 = rt.invoke("ext.flaky", "seal_time", p_in)
        assert not r1.ok and not r2.ok and not r3.ok
        assert r2.breaker_state == "open"
        assert r3.error_code == "circuit_open"
        rt.close()

    # Reopen store and verify open breaker state survived and recovers cleanly after cooldown.
    time.sleep(0.06)
    with LocalStore(db_dir) as store2:
        rt2 = PluginRuntime(store=store2.evidence_axis, failure_threshold=2, cooldown_seconds=0.05)
        rt2.register_plugin(_FailThenRecoverPlugin(fail=False))
        snap = rt2.breaker_snapshot("ext.flaky")
        assert snap is not None and snap.state == "open"
        recovered = rt2.invoke("ext.flaky", "seal_time", p_in)
        assert recovered.ok
        assert recovered.breaker_state == "closed"
        assert recovered.output is not None and recovered.output.is_empty
        rt2.close()


def test_process_isolation_sigkill_and_respawn(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "proc") as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            profile=DeviceProfileConfig.for_profile("mobile"),
            failure_threshold=5,
            cooldown_seconds=1.0,
        )
        rt.register_plugin(_SlowHungProcessPlugin())
        hang_in = PluginInput(
            span_id="span_hang",
            mono_window_ns=(0, 100),
            wall_window_ns=(0, 100),
            channel_slices={},
        )
        ok_in = PluginInput(
            span_id="span_ok",
            mono_window_ns=(100, 200),
            wall_window_ns=(100, 200),
            channel_slices={},
        )
        try:
            t0 = time.monotonic()
            hung = rt.invoke("ext.hung_proc", "seal_time", hang_in)
            elapsed = time.monotonic() - t0
            assert not hung.ok
            assert hung.error_code == "timeout"
            assert hung.killed_on_timeout is True
            assert elapsed < 1.0  # Killed far below the 5.0s sleep.

            ok = rt.invoke("ext.hung_proc", "seal_time", ok_in)
            assert ok.ok
            assert ok.output is not None
            assert ok.output.claims[0].subject_id == "span_ok"
        finally:
            rt.close()


async def test_async_memory_plugin_and_evidence_parity(tmp_path: Path) -> None:
    async with AsyncMemory.from_plugins(
        tmp_path / "async_mem",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as amem:
        manifest = await amem.register_plugin(_ImuGpsContextPlugin())
        assert manifest.plugin_id == "ext.imu_gps_context"
        await amem.ingest_frame(
            StreamFrame.from_samples(
                stream_id="s1",
                channel_id="imu.accel_gyro",
                mono_ns=0,
                wall_utc_ns=1_700_000_000_000_000_000,
                media_type="sensor/imu",
                samples=np.zeros((10, 6), dtype=np.float32),
                sample_rate_hz=50.0,
            )
        )
        flush_rep = await amem.flush_evidence("s1")
        assert flush_rep.durable_watermarks_ns["s1"] >= 0
        span = await amem.seal_evidence_span("s1", 0, 180_000_000, span_id="a_span")
        assert span.span_id == "a_span"
        clocks = await amem.evidence_clock_report()
        assert "s1" in clocks
        assert await amem.unregister_plugin("ext.imu_gps_context") is True


class _HalfOpenGatePlugin:
    def __init__(self) -> None:
        self.fail = True
        self.calls = 0
        self.started = threading.Event()
        self.release = threading.Event()

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.half_open_gate",
            version="1.0.0",
            capabilities=frozenset({"test.gate"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="thread",
            timeout_ms=1000,
            max_concurrency=4,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        self.calls += 1
        if self.fail:
            raise RuntimeError("trip breaker")
        self.started.set()
        assert self.release.wait(timeout=2.0)
        return PluginOutput()

    def close(self) -> None:
        self.release.set()


class _SlowUnregisterPlugin:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.unregister_race",
            version="1.0.0",
            capabilities=frozenset({"test.race"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="thread",
            timeout_ms=500,
            max_concurrency=2,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        self.started.set()
        self.release.wait(timeout=1.0)
        return PluginOutput()

    def close(self) -> None:
        self.release.set()


class _StubReadPolicyPlugin:
    def __init__(self, *, sleep_s: float = 0.0, invent_span: bool = False) -> None:
        self.sleep_s = sleep_s
        self.invent_span = invent_span

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.rerank_policy",
            version="1.0.0",
            role="read_policy",
            capabilities=frozenset({"read.rerank"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="thread",
            timeout_ms=60,
        )

    def rank(self, context: ReadContext) -> ReadProposal:
        if self.sleep_s > 0.0:
            time.sleep(self.sleep_s)
        if self.invent_span:
            return ReadProposal(ranked_scores=(("invented_span", 1.0),))
        scored = tuple(
            sorted(
                ((c.span_id, c.dense_score + c.salience) for c in context.candidates),
                key=lambda item: item[1],
                reverse=True,
            )
        )
        return ReadProposal(
            ranked_scores=scored,
            expanded_query=f"{context.query_text} expanded",
        )

    def close(self) -> None:
        return None


def _sample_input(span_id: str) -> PluginInput:
    return PluginInput(
        span_id=span_id,
        mono_window_ns=(0, 100),
        wall_window_ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_100),
        channel_slices={},
    )


def test_persisted_stale_and_future_opened_at_ns_recovers_with_wall_clock(tmp_path: Path) -> None:
    p_in = _sample_input("span_recover")

    # 1. Legacy small monotonic opened_at_ns (stale) recovers immediately via half_open -> closed.
    stale_dir = tmp_path / "stale"
    with LocalStore(stale_dir) as store:
        store.evidence_axis.save_breaker(
            BreakerSnapshot(
                plugin_id="ext.flaky",
                state="open",
                consecutive_failures=3,
                opened_at_ns=1_000_000,
                total_calls=3,
                total_timeouts=0,
                latency_ewma_ms=1.0,
            )
        )
        rt = PluginRuntime(store=store.evidence_axis, failure_threshold=2, cooldown_seconds=0.05)
        rt.register_plugin(_FailThenRecoverPlugin(fail=False))
        res = rt.invoke("ext.flaky", "seal_time", p_in)
        assert res.ok
        assert res.breaker_state == "closed"
        rt.close()

    # 2. Future opened_at_ns (e.g., clock jump / large monotonic value) resets to wall clock
    #    and recovers cleanly after cooldown_seconds instead of locking permanently.
    future_dir = tmp_path / "future"
    with LocalStore(future_dir) as store:
        store.evidence_axis.save_breaker(
            BreakerSnapshot(
                plugin_id="ext.flaky",
                state="open",
                consecutive_failures=3,
                opened_at_ns=time.time_ns() + 3_600_000_000_000,
                total_calls=3,
                total_timeouts=0,
                latency_ewma_ms=1.0,
            )
        )
        rt = PluginRuntime(store=store.evidence_axis, failure_threshold=2, cooldown_seconds=0.05)
        rt.register_plugin(_FailThenRecoverPlugin(fail=False))
        snap = rt.breaker_snapshot("ext.flaky")
        assert snap is not None and snap.opened_at_ns is not None
        assert snap.opened_at_ns <= time.time_ns()
        during_cooldown = rt.invoke("ext.flaky", "seal_time", p_in)
        assert not during_cooldown.ok
        assert during_cooldown.error_code == "circuit_open"

        time.sleep(0.06)
        recovered = rt.invoke("ext.flaky", "seal_time", p_in)
        assert recovered.ok
        assert recovered.breaker_state == "closed"
        rt.close()


def test_half_open_allows_only_single_concurrent_probe(tmp_path: Path) -> None:
    p_in = _sample_input("span_probe")
    plugin = _HalfOpenGatePlugin()
    with LocalStore(tmp_path / "half_open") as store:
        rt = PluginRuntime(store=store.evidence_axis, failure_threshold=1, cooldown_seconds=0.05)
        rt.register_plugin(plugin)
        try:
            first = rt.invoke("ext.half_open_gate", "seal_time", p_in)
            assert not first.ok
            assert first.breaker_state == "open"
            assert plugin.calls == 1

            time.sleep(0.06)
            plugin.fail = False
            with ThreadPoolExecutor(max_workers=2) as pool:
                probe_future = pool.submit(rt.invoke, "ext.half_open_gate", "seal_time", p_in)
                assert plugin.started.wait(timeout=2.0)

                rejected_1 = rt.invoke("ext.half_open_gate", "seal_time", p_in)
                rejected_2 = rt.invoke("ext.half_open_gate", "seal_time", p_in)
                assert not rejected_1.ok
                assert rejected_1.error_code == "circuit_open"
                assert rejected_1.breaker_state == "half_open"
                assert not rejected_2.ok
                assert rejected_2.error_code == "circuit_open"
                assert plugin.calls == 2  # Neither concurrent caller invoked process().

                plugin.release.set()
                probe_res = probe_future.result(timeout=2.0)
            assert probe_res.ok
            assert probe_res.breaker_state == "closed"
            assert plugin.calls == 2
        finally:
            rt.close()


def test_unregister_vs_invoke_race_returns_clean_error(tmp_path: Path) -> None:
    p_in = _sample_input("span_unreg")
    plugin = _SlowUnregisterPlugin()
    with LocalStore(tmp_path / "unreg") as store:
        rt = PluginRuntime(store=store.evidence_axis, failure_threshold=3, cooldown_seconds=1.0)
        rt.register_plugin(plugin)
        try:
            entry = rt._plugins["ext.unregister_race"]
            with ThreadPoolExecutor(max_workers=2) as pool:
                inflight = pool.submit(rt.invoke, "ext.unregister_race", "seal_time", p_in)
                assert plugin.started.wait(timeout=2.0)
                assert rt.unregister_plugin("ext.unregister_race") is True
                inflight_res = inflight.result(timeout=2.0)
                assert inflight_res.plugin_id == "ext.unregister_race"

                # Direct use of a grabbed entry after close must return clean plugin_unregistered.
                post_close = entry.invoke("seal_time", p_in)
                assert not post_close.ok
                assert post_close.error_code == "plugin_unregistered"
        finally:
            rt.close()


def test_read_policy_plugin_runtime_timeout_and_breaker(tmp_path: Path) -> None:
    ctx = ReadContext(
        query_text="coffee cup",
        candidates=(
            ReadCandidate(span_id="span_a", dense_score=0.3, salience=0.2),
            ReadCandidate(span_id="span_b", dense_score=0.8, salience=0.4),
        ),
        limit=5,
    )
    with LocalStore(tmp_path / "read_policy") as store:
        rt = PluginRuntime(store=store.evidence_axis, failure_threshold=2, cooldown_seconds=1.0)
        manifest = rt.register_read_policy(_StubReadPolicyPlugin())
        assert manifest.role == "read_policy"
        assert [m.plugin_id for m in rt.plugins_for("lazy_read_time", role="read_policy")] == [
            "ext.rerank_policy"
        ]
        assert rt.plugins_for("lazy_read_time", role="stream") == ()

        ok, proposal, res = rt.invoke_read_policy("ext.rerank_policy", ctx)
        assert ok and res.ok
        assert proposal is not None
        assert proposal.ranked_scores[0][0] == "span_b"
        assert proposal.expanded_query == "coffee cup expanded"

        # Role mismatch on stream invoke returns clean error without raising.
        mismatch = rt.invoke("ext.rerank_policy", "lazy_read_time", _sample_input("span_a"))
        assert not mismatch.ok
        assert mismatch.error_code == "role_mismatch"

        assert rt.unregister_plugin("ext.rerank_policy") is True

        # Timeout and breaker protection for ReadPolicyPlugin.
        rt.register_plugin(_StubReadPolicyPlugin(sleep_s=0.2))
        ok1, prop1, res1 = rt.invoke_read_policy("ext.rerank_policy", ctx)
        assert not ok1 and prop1 is None
        assert res1.error_code == "timeout"
        assert res1.breaker_state == "closed"

        ok2, prop2, res2 = rt.invoke_read_policy("ext.rerank_policy", ctx)
        assert not ok2 and prop2 is None
        assert res2.error_code == "timeout"
        assert res2.breaker_state == "open"

        ok3, prop3, res3 = rt.invoke_read_policy("ext.rerank_policy", ctx)
        assert not ok3 and prop3 is None
        assert res3.error_code == "circuit_open"
        assert res3.breaker_state == "open"

        rt.unregister_plugin("ext.rerank_policy")

        # Unknown candidate span_id is rejected by ReadProposal boundary validation.
        with LocalStore(tmp_path / "read_policy_invalid") as store_invalid:
            rt2 = PluginRuntime(
                store=store_invalid.evidence_axis, failure_threshold=3, cooldown_seconds=1.0
            )
            rt2.register_plugin(_StubReadPolicyPlugin(invent_span=True))
            ok_bad, prop_bad, res_bad = rt2.invoke_read_policy("ext.rerank_policy", ctx)
            assert not ok_bad and prop_bad is None
            assert res_bad.error_code == "invalid_output"
            rt2.close()
        rt.close()


def test_mcp_plugin_adapter_repairs_and_crystallizes_after_two_successes(tmp_path: Path) -> None:
    seen_args: list[dict[str, object]] = []
    repair_calls: list[tuple[dict[str, object], str]] = []

    def strict_mcp_tool(args: Mapping[str, object]) -> Mapping[str, object]:
        seen_args.append(dict(args))
        if set(args.keys()) != {"event_id", "stage"}:
            raise ValueError(f"expected keys {{'event_id', 'stage'}}, got {sorted(args.keys())}")
        return {"matched_event": args["event_id"], "stage": args["stage"]}

    def repair_fn(payload: Mapping[str, object], error_msg: str) -> Mapping[str, object]:
        repair_calls.append((dict(payload), error_msg))
        return {"event_id": payload["span_id"], "stage": payload["tier"]}

    manifest = PluginManifest(
        plugin_id="ext.mcp_strict",
        version="1.0.0",
        capabilities=frozenset({"mcp.tag"}),
        accepted_media_types=frozenset({"*/*"}),
        trigger_tiers=frozenset({"seal_time"}),
        isolation="thread",
        timeout_ms=500,
    )
    adapter = MCPPluginAdapter(manifest, strict_mcp_tool, repair_fn=repair_fn)

    with LocalStore(tmp_path / "mcp") as store:
        rt = PluginRuntime(store=store.evidence_axis)
        rt.register_plugin(adapter)
        try:
            r1 = rt.invoke("ext.mcp_strict", "seal_time", _sample_input("span_1"))
            assert r1.ok and r1.output is not None
            assert adapter.repair_calls == 1
            assert adapter.crystallized is False

            r2 = rt.invoke("ext.mcp_strict", "seal_time", _sample_input("span_2"))
            assert r2.ok and r2.output is not None
            assert adapter.repair_calls == 2
            assert adapter.crystallized is True
            assert adapter.learned_mapping == {"span_id": "event_id", "tier": "stage"}

            # Calls 3 and 4 use the crystallized mapping with zero repair calls.
            r3 = rt.invoke("ext.mcp_strict", "seal_time", _sample_input("span_3"))
            r4 = rt.invoke("ext.mcp_strict", "seal_time", _sample_input("span_4"))
            assert r3.ok and r3.output is not None
            assert r4.ok and r4.output is not None
            assert r3.output.claims[0].object_value == {
                "matched_event": "span_3",
                "stage": "seal_time",
            }
            assert r4.output.claims[0].object_value == {
                "matched_event": "span_4",
                "stage": "seal_time",
            }
            assert adapter.repair_calls == 2
            assert len(repair_calls) == 2
            assert seen_args[-2:] == [
                {"event_id": "span_3", "stage": "seal_time"},
                {"event_id": "span_4", "stage": "seal_time"},
            ]
        finally:
            rt.close()


class _CrashingOrSlowProcessPlugin:
    def __init__(self, *, plugin_id: str = "ext.standby_proc") -> None:
        self._plugin_id = plugin_id

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self._plugin_id,
            version="1.0.0",
            capabilities=frozenset({"test.standby"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=100,
            max_standby=0,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if plugin_input.span_id.endswith("hang"):
            time.sleep(5.0)
        if plugin_input.span_id.endswith("crash"):
            os._exit(1)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="pid",
                    object_value=os.getpid(),
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


class _WavePlugin:
    def __init__(
        self,
        *,
        plugin_id: str,
        version: str = "1.0.0",
        capabilities: frozenset[str],
        depends_on_capabilities: frozenset[str] = frozenset(),
        trigger_tiers: frozenset[TriggerTier] = frozenset({"seal_time"}),
        accepted_media_types: frozenset[str] = frozenset({"*/*"}),
        role: PluginRole = "stream",
    ) -> None:
        self._manifest = PluginManifest(
            plugin_id=plugin_id,
            version=version,
            role=role,
            capabilities=capabilities,
            depends_on_capabilities=depends_on_capabilities,
            accepted_media_types=accepted_media_types,
            trigger_tiers=trigger_tiers,
            isolation="inline",
        )
        self.closed = False

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        return PluginOutput()

    def close(self) -> None:
        self.closed = True


class _StubEmbeddingPlugin:
    def __init__(
        self,
        *,
        plugin_id: str = "ext.embed",
        isolation: IsolationMode = "thread",
        timeout_ms: int = 80,
        sleep_s: float = 0.0,
        bad_output: bool = False,
        fail: bool = False,
    ) -> None:
        self._plugin_id = plugin_id
        self._isolation = isolation
        self._timeout_ms = timeout_ms
        self._sleep_s = sleep_s
        self._bad_output = bad_output
        self._fail = fail

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self._plugin_id,
            version="1.0.0",
            role="embedding",
            capabilities=frozenset({"embed.text"}),
            accepted_media_types=frozenset({"text/*"}),
            trigger_tiers=frozenset({"hot_path", "lazy_read_time"}),
            isolation=self._isolation,
            timeout_ms=self._timeout_ms,
            embedding_space_id="stub-embed-v1",
            max_standby=0,
        )

    @property
    def embedding_dimension(self) -> int:
        return 3

    @property
    def embedding_space_id(self) -> str:
        return "stub-embed-v1"

    def embed(
        self, items: Sequence[object], *, task: str = "document"
    ) -> tuple[tuple[float, ...], ...]:
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        if self._fail:
            raise RuntimeError("embed failure")
        if self._bad_output:
            return ()  # Mismatched count when items is non-empty.
        scale = 2.0 if task == "query" else 1.0
        return tuple((scale, float(idx), 0.5) for idx, _ in enumerate(items))

    def close(self) -> None:
        return None


class _StubGenerationPlugin:
    def __init__(
        self,
        *,
        plugin_id: str = "ext.gen",
        isolation: IsolationMode = "thread",
        timeout_ms: int = 80,
        sleep_s: float = 0.0,
        return_none: bool = False,
        fail: bool = False,
    ) -> None:
        self._plugin_id = plugin_id
        self._isolation = isolation
        self._timeout_ms = timeout_ms
        self._sleep_s = sleep_s
        self._return_none = return_none
        self._fail = fail

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self._plugin_id,
            version="1.0.0",
            role="generation",
            capabilities=frozenset({"gen.answer"}),
            accepted_media_types=frozenset({"text/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation=self._isolation,
            timeout_ms=self._timeout_ms,
            max_standby=0,
        )

    def generate(
        self, prompt: object, hits: Sequence[object], *, answer_policy: str = "strict"
    ) -> object:
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        if self._fail:
            raise RuntimeError("gen failure")
        if self._return_none:
            return None
        return f"{answer_policy}:{prompt}:{len(hits)}"

    def close(self) -> None:
        return None


def test_default_profile_is_edge_host_with_standby(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "default_prof") as store:
        rt = PluginRuntime(store=store.evidence_axis)
        try:
            assert rt.profile.profile == "edge_host"
            assert rt.profile.max_standby == 1
        finally:
            rt.close()


def test_async_standby_sigkill_and_crash_recovery_sla(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "standby_sla") as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            failure_threshold=10,
            cooldown_seconds=1.0,
        )
        rt.register_plugin(_CrashingOrSlowProcessPlugin())
        try:
            first_ok = rt.invoke("ext.standby_proc", "seal_time", _sample_input("span_init"))
            assert first_ok.ok and first_ok.output is not None
            initial_pid = first_ok.output.claims[0].object_value

            # Timeout triggers SIGKILL + immediate standby promotion (async replenishment).
            hung = rt.invoke("ext.standby_proc", "seal_time", _sample_input("span_hang"))
            assert not hung.ok
            assert hung.error_code == "timeout"
            assert hung.killed_on_timeout is True

            # Pre-warmed standby serves next healthy call within sub-50ms SLA.
            t0 = time.perf_counter()
            post_kill = rt.invoke("ext.standby_proc", "seal_time", _sample_input("span_ok"))
            post_kill_elapsed = time.perf_counter() - t0
            assert post_kill.ok and post_kill.output is not None
            assert post_kill.output.claims[0].subject_id == "span_ok"
            assert post_kill.output.claims[0].object_value != initial_pid
            assert post_kill_elapsed < 0.05

            # Wait briefly so background replenishment finishes, then test abrupt crash recovery.
            deadline = time.monotonic() + 5.0
            proc_exec = rt._plugins["ext.standby_proc"]._proc_exec
            assert proc_exec is not None
            while time.monotonic() < deadline:
                with proc_exec._lock:
                    if proc_exec._standby:
                        break
                time.sleep(0.01)
            assert proc_exec._standby

            crashed = rt.invoke("ext.standby_proc", "seal_time", _sample_input("span_crash"))
            assert not crashed.ok
            assert crashed.error_code == "execution_failed"

            t1 = time.perf_counter()
            post_crash = rt.invoke("ext.standby_proc", "seal_time", _sample_input("span_after"))
            post_crash_elapsed = time.perf_counter() - t1
            assert post_crash.ok and post_crash.output is not None
            assert post_crash.output.claims[0].subject_id == "span_after"
            assert post_crash_elapsed < 0.05

            # Trigger another SIGKILL and close immediately while replenish may be in flight.
            hung2 = rt.invoke("ext.standby_proc", "seal_time", _sample_input("span_hang"))
            assert not hung2.ok and hung2.killed_on_timeout is True
        finally:
            rt.close()

    assert multiprocessing.active_children() == []


def test_execution_waves_cycle_rejection_and_replace(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "dag") as store:
        rt = PluginRuntime(store=store.evidence_axis)
        try:
            p_z = _WavePlugin(plugin_id="p.z", capabilities=frozenset({"cap.z"}))
            p_a = _WavePlugin(plugin_id="p.a", capabilities=frozenset({"cap.a"}))
            p_mid2 = _WavePlugin(
                plugin_id="p.mid2",
                capabilities=frozenset({"cap.mid2"}),
                depends_on_capabilities=frozenset({"cap.a", "cap.z"}),
                accepted_media_types=frozenset({"audio/*"}),
            )
            p_mid1 = _WavePlugin(
                plugin_id="p.mid1",
                capabilities=frozenset({"cap.mid1"}),
                depends_on_capabilities=frozenset({"cap.a"}),
            )
            p_leaf = _WavePlugin(
                plugin_id="p.leaf",
                capabilities=frozenset({"cap.leaf"}),
                depends_on_capabilities=frozenset({"cap.mid1", "cap.mid2"}),
            )
            p_other_tier = _WavePlugin(
                plugin_id="p.other_tier",
                capabilities=frozenset({"cap.other"}),
                trigger_tiers=frozenset({"hot_path"}),
            )
            for p in (p_leaf, p_mid2, p_z, p_mid1, p_a, p_other_tier):
                rt.register_plugin(p)

            assert rt.get_plugin("p.a") is p_a
            assert rt.get_plugin("missing") is None
            assert len(rt.plugins_by_role("stream")) == 6
            assert rt.plugins_by_role("embedding") == ()

            waves = rt.execution_waves("seal_time")
            assert [[m.plugin_id for m in w] for w in waves] == [
                ["p.a", "p.z"],
                ["p.mid1", "p.mid2"],
                ["p.leaf"],
            ]

            # Filtering by media_types restricts matched plugins before wave computation.
            img_waves = rt.execution_waves("seal_time", media_types=frozenset({"image/jpeg"}))
            assert [[m.plugin_id for m in w] for w in img_waves] == [
                ["p.a", "p.z"],
                ["p.mid1"],
                ["p.leaf"],
            ]

            # Duplicate without replace=True fails cleanly.
            p_a_v2 = _WavePlugin(
                plugin_id="p.a",
                version="2.0.0",
                capabilities=frozenset({"cap.a"}),
            )
            with pytest.raises(ValidationError, match="already registered"):
                rt.register_plugin(p_a_v2)

            # replace=True closes previous plugin and installs the replacement.
            replaced = rt.register_plugin(p_a_v2, replace=True)
            assert replaced.version == "2.0.0"
            assert p_a.closed is True
            assert rt.get_plugin("p.a") is p_a_v2

            # Self-cycle is rejected.
            with pytest.raises(ValidationError, match="cycle"):
                rt.register_plugin(
                    _WavePlugin(
                        plugin_id="p.self_cycle",
                        capabilities=frozenset({"cap.self"}),
                        depends_on_capabilities=frozenset({"cap.self"}),
                    )
                )

            # Multi-plugin cycle is rejected and leaves existing plugins intact.
            p_c1 = _WavePlugin(
                plugin_id="p.c1",
                capabilities=frozenset({"cap.c1"}),
                depends_on_capabilities=frozenset({"cap.c2"}),
            )
            rt.register_plugin(p_c1)
            with pytest.raises(ValidationError, match="cycle"):
                rt.register_plugin(
                    _WavePlugin(
                        plugin_id="p.c2",
                        capabilities=frozenset({"cap.c2"}),
                        depends_on_capabilities=frozenset({"cap.c1"}),
                    )
                )
            assert rt.get_plugin("p.c2") is None
            with pytest.raises(ValidationError, match="cycle"):
                rt.register_plugin(
                    _WavePlugin(
                        plugin_id="p.a",
                        version="3.0.0",
                        capabilities=frozenset({"cap.a"}),
                        depends_on_capabilities=frozenset({"cap.leaf"}),
                    ),
                    replace=True,
                )
            assert rt.get_plugin("p.a") is p_a_v2
        finally:
            rt.close()


def test_embedding_and_generation_plugins_breaker_and_process_isolation(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "unified_roles") as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            profile=DeviceProfileConfig.for_profile("mobile"),
            failure_threshold=2,
            cooldown_seconds=1.0,
        )
        try:
            # Role mismatch on register_plugin fails cleanly.
            with pytest.raises(ValidationError, match="EmbeddingPlugin"):
                rt.register_plugin(
                    _WavePlugin(
                        plugin_id="bad.embed",
                        capabilities=frozenset({"embed.bad"}),
                        role="embedding",
                    )
                )

            embed_ok = _StubEmbeddingPlugin(plugin_id="ext.embed_ok", isolation="thread")
            gen_ok = _StubGenerationPlugin(plugin_id="ext.gen_ok", isolation="thread")
            rt.register_plugin(embed_ok)
            rt.register_plugin(gen_ok)

            assert [m.plugin_id for m in rt.plugins_by_role("embedding")] == ["ext.embed_ok"]
            assert [m.plugin_id for m in rt.plugins_by_role("generation")] == ["ext.gen_ok"]

            ok_e, vecs, res_e = rt.invoke_embedding(
                "ext.embed_ok", ["hello", "world"], task="query"
            )
            assert ok_e and res_e.ok
            assert vecs == ((2.0, 0.0, 0.5), (2.0, 1.0, 0.5))

            ok_g, answer, res_g = rt.invoke_generation(
                "ext.gen_ok", "where are keys?", ["hit1", "hit2"], answer_policy="concise"
            )
            assert ok_g and res_g.ok
            assert answer == "concise:where are keys?:2"

            # Role mismatch on invoke returns role_mismatch without raising.
            ok_mm, vec_mm, res_mm = rt.invoke_embedding("ext.gen_ok", ["a"], tier="lazy_read_time")
            assert not ok_mm and vec_mm is None and res_mm.error_code == "role_mismatch"
            ok_mm2, ans_mm2, res_mm2 = rt.invoke_generation("ext.embed_ok", "q", ["h"])
            assert not ok_mm2 and ans_mm2 is None and res_mm2.error_code == "role_mismatch"

            # Invalid outputs are caught and trip/record failures cleanly.
            rt.register_plugin(_StubEmbeddingPlugin(plugin_id="ext.embed_bad", bad_output=True))
            ok_bad_e, _, res_bad_e = rt.invoke_embedding("ext.embed_bad", ["one"])
            assert not ok_bad_e and res_bad_e.error_code == "invalid_output"

            rt.register_plugin(_StubGenerationPlugin(plugin_id="ext.gen_none", return_none=True))
            ok_bad_g, _, res_bad_g = rt.invoke_generation("ext.gen_none", "q", [])
            assert not ok_bad_g and res_bad_g.error_code == "invalid_output"

            # Timeout trips circuit breaker for embedding and generation plugins.
            rt.register_plugin(
                _StubEmbeddingPlugin(plugin_id="ext.embed_slow", timeout_ms=40, sleep_s=0.2)
            )
            assert rt.invoke_embedding("ext.embed_slow", ["a"])[2].error_code == "timeout"
            t2 = rt.invoke_embedding("ext.embed_slow", ["a"])[2]
            assert t2.error_code == "timeout" and t2.breaker_state == "open"
            assert rt.invoke_embedding("ext.embed_slow", ["a"])[2].error_code == "circuit_open"

            rt.register_plugin(
                _StubGenerationPlugin(plugin_id="ext.gen_slow", timeout_ms=40, sleep_s=0.2)
            )
            assert rt.invoke_generation("ext.gen_slow", "q", [])[2].error_code == "timeout"
            g2 = rt.invoke_generation("ext.gen_slow", "q", [])[2]
            assert g2.error_code == "timeout" and g2.breaker_state == "open"
            assert rt.invoke_generation("ext.gen_slow", "q", [])[2].error_code == "circuit_open"

            # Process isolation works for both embedding and generation plugins.
            rt.register_plugin(
                _StubEmbeddingPlugin(
                    plugin_id="ext.embed_proc", isolation="process", timeout_ms=1000
                )
            )
            rt.register_plugin(
                _StubGenerationPlugin(
                    plugin_id="ext.gen_proc", isolation="process", timeout_ms=1000
                )
            )
            ok_ep, vecs_p, _ = rt.invoke_embedding("ext.embed_proc", ["x"])
            ok_gp, ans_p, _ = rt.invoke_generation("ext.gen_proc", "prompt", ["hit"])
            assert ok_ep and vecs_p == ((1.0, 0.0, 0.5),)
            assert ok_gp and ans_p == "strict:prompt:1"
        finally:
            rt.close()

    assert multiprocessing.active_children() == []


class _StandbyRequestedProcessPlugin(_CrashingOrSlowProcessPlugin):
    def __init__(self, *, plugin_id: str, max_standby: int, timeout_ms: int = 100) -> None:
        super().__init__(plugin_id=plugin_id)
        self._max_standby = max_standby
        self._timeout_ms = timeout_ms

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self._plugin_id,
            version="1.0.0",
            capabilities=frozenset({"test.standby_multi"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=self._timeout_ms,
            max_standby=self._max_standby,
        )


class _TimedWavePlugin:
    def __init__(self, *, plugin_id: str, sleep_s: float) -> None:
        self._manifest = PluginManifest(
            plugin_id=plugin_id,
            version="1.0.0",
            capabilities=frozenset({f"cap.{plugin_id}"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
            timeout_ms=1000,
        )
        self._sleep_s = sleep_s

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        time.sleep(self._sleep_s)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=self._manifest.plugin_id,
                    predicate="done",
                    object_value={"span_id": plugin_input.span_id},
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


class _SupersedingPlugin:
    def __init__(self, *, plugin_id: str, supersedes: object) -> None:
        self._manifest = PluginManifest(
            plugin_id=plugin_id,
            version="1.0.0",
            capabilities=frozenset({f"cap.{plugin_id}"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )
        self._supersedes = supersedes

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id="subj_1",
                    predicate="updated",
                    object_value={"supersedes_claim_ids": self._supersedes},
                    confidence=0.9,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


def test_boundary_trigger_tier_removed() -> None:
    with pytest.raises(ValidationError, match="TriggerTier"):
        PluginManifest(
            plugin_id="ext.bad_tier",
            version="1.0.0",
            capabilities=frozenset({"cap.bad"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"boundary"}),  # type: ignore[arg-type]
        )


def test_glasses_enforces_thread_isolation_and_profile_caps_max_standby(tmp_path: Path) -> None:
    # Glasses downgrades "process" plugins to "thread" and enforces max_standby=0.
    with LocalStore(tmp_path / "glasses") as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            profile=DeviceProfileConfig.for_profile("glasses"),
            failure_threshold=5,
            cooldown_seconds=1.0,
        )
        try:
            rt.register_plugin(
                _StandbyRequestedProcessPlugin(
                    plugin_id="ext.glasses_proc",
                    max_standby=3,
                    timeout_ms=60,
                )
            )
            entry = rt._plugins["ext.glasses_proc"]
            assert entry._isolation == "thread"
            assert entry._proc_exec is None
            assert entry._pool is not None
            assert multiprocessing.active_children() == []

            timed_out = rt.invoke("ext.glasses_proc", "seal_time", _sample_input("span_hang"))
            assert not timed_out.ok
            assert timed_out.error_code == "timeout"
            assert timed_out.killed_on_timeout is False
        finally:
            rt.close()

    # Mobile preserves "process" isolation while strictly capping max_standby at 0.
    with LocalStore(tmp_path / "mobile_cap") as store:
        rt_mobile = PluginRuntime(
            store=store.evidence_axis,
            profile=DeviceProfileConfig.for_profile("mobile"),
            failure_threshold=5,
            cooldown_seconds=1.0,
        )
        try:
            rt_mobile.register_plugin(
                _StandbyRequestedProcessPlugin(
                    plugin_id="ext.mobile_proc",
                    max_standby=4,
                    timeout_ms=80,
                )
            )
            proc_exec = rt_mobile._plugins["ext.mobile_proc"]._proc_exec
            assert proc_exec is not None
            assert proc_exec._max_standby == 0
            assert len(proc_exec._standby) == 0
        finally:
            rt_mobile.close()

    # Edge host caps manifest max_standby=4 down to profile.max_standby=1.
    with LocalStore(tmp_path / "edge_cap") as store:
        rt_edge = PluginRuntime(
            store=store.evidence_axis,
            profile=DeviceProfileConfig.for_profile("edge_host"),
        )
        try:
            rt_edge.register_plugin(
                _StandbyRequestedProcessPlugin(
                    plugin_id="ext.edge_proc",
                    max_standby=4,
                )
            )
            proc_exec = rt_edge._plugins["ext.edge_proc"]._proc_exec
            assert proc_exec is not None
            assert proc_exec._max_standby == 1
            assert len(proc_exec._standby) == 1
        finally:
            rt_edge.close()

    assert multiprocessing.active_children() == []


def test_process_executor_deque_supports_multiple_standby_workers(tmp_path: Path) -> None:
    profile = DeviceProfileConfig(
        profile="edge_host",
        default_isolation="thread",
        max_standby=2,
        batch_window_ns=1_000_000_000,
        backfill_rate_ms_per_s=200.0,
        backfill_capacity_ms=2_000.0,
    )
    with LocalStore(tmp_path / "deque_standby") as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            profile=profile,
            failure_threshold=10,
            cooldown_seconds=1.0,
        )
        rt.register_plugin(
            _StandbyRequestedProcessPlugin(
                plugin_id="ext.multi_standby",
                max_standby=5,
                timeout_ms=100,
            )
        )
        try:
            proc_exec = rt._plugins["ext.multi_standby"]._proc_exec
            assert proc_exec is not None
            assert proc_exec._max_standby == 2
            assert len(proc_exec._standby) == 2

            first = rt.invoke("ext.multi_standby", "seal_time", _sample_input("span_1"))
            assert first.ok and first.output is not None
            pid_1 = first.output.claims[0].object_value

            # Two rapid crashes back-to-back both promote pre-warmed standby handles.
            c1 = rt.invoke("ext.multi_standby", "seal_time", _sample_input("span_crash"))
            assert not c1.ok and c1.error_code == "execution_failed"
            t1 = time.perf_counter()
            ok1 = rt.invoke("ext.multi_standby", "seal_time", _sample_input("span_2"))
            elapsed1 = time.perf_counter() - t1
            assert ok1.ok and ok1.output is not None
            pid_2 = ok1.output.claims[0].object_value
            assert pid_2 != pid_1
            assert elapsed1 < 0.05

            c2 = rt.invoke("ext.multi_standby", "seal_time", _sample_input("span_crash"))
            assert not c2.ok and c2.error_code == "execution_failed"
            t2 = time.perf_counter()
            ok2 = rt.invoke("ext.multi_standby", "seal_time", _sample_input("span_3"))
            elapsed2 = time.perf_counter() - t2
            assert ok2.ok and ok2.output is not None
            pid_3 = ok2.output.claims[0].object_value
            assert pid_3 not in {pid_1, pid_2}
            assert elapsed2 < 0.05

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with proc_exec._lock:
                    if len(proc_exec._standby) == 2:
                        break
                time.sleep(0.01)
            assert len(proc_exec._standby) == 2
        finally:
            rt.close()

    assert multiprocessing.active_children() == []


def test_invoke_wave_concurrent_execution_and_deterministic_order(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "wave_conc") as store:
        rt = PluginRuntime(store=store.evidence_axis)
        try:
            # First plugin sleeps longer than later ones, yet result order must follow manifests.
            plugins = [
                _TimedWavePlugin(plugin_id="p.a_slow", sleep_s=0.12),
                _TimedWavePlugin(plugin_id="p.b_mid", sleep_s=0.08),
                _TimedWavePlugin(plugin_id="p.c_fast", sleep_s=0.04),
            ]
            for plugin in plugins:
                rt.register_plugin(plugin)

            assert rt.invoke_wave((), "seal_time", lambda m: _sample_input(m.plugin_id)) == ()

            waves = rt.execution_waves("seal_time")
            assert len(waves) == 1
            wave = waves[0]
            assert [m.plugin_id for m in wave] == ["p.a_slow", "p.b_mid", "p.c_fast"]

            t0 = time.perf_counter()
            results = rt.invoke_wave(
                wave,
                "seal_time",
                lambda manifest: _sample_input(f"span_{manifest.plugin_id}"),
            )
            elapsed = time.perf_counter() - t0
            assert [r.plugin_id for r in results] == ["p.a_slow", "p.b_mid", "p.c_fast"]
            assert all(r.ok and r.output is not None for r in results)
            # Sequential would take >= 0.24s; concurrent finishes near max(0.12s).
            assert elapsed < 0.22

            with pytest.raises(ValidationError, match="max_workers"):
                run_wave_tasks([1, 2], lambda x: x, max_workers=0)
        finally:
            rt.close()


def test_validate_plugin_output_supersedes_claim_ids_tcb_boundary(tmp_path: Path) -> None:
    def _claim(
        claim_id: str,
        *,
        kind: str,
        plugin_id: str,
        status: str = "active",
    ) -> ClaimView:
        return ClaimView(
            claim_id=claim_id,
            kind=kind,
            subject_id="subj_1",
            predicate="pred",
            object_value={"v": 1},
            plugin_id=plugin_id,
            plugin_version="1.0.0",
            confidence=0.9,
            evidence_refs=("span_tcb",),
            valid_from_ns=0,
            valid_until_ns=None,
            known_at_ns=0,
            status=status,  # type: ignore[arg-type]
            epoch=1,
        )

    pin = PluginInput(
        span_id="span_tcb",
        mono_window_ns=(0, 100),
        wall_window_ns=(0, 100),
        channel_slices={},
        existing_claims=(
            _claim("c_own", kind="observation", plugin_id="ext.attacker"),
            _claim("c_mem", kind="memory_record", plugin_id="sensemem.core"),
            _claim("c_other_obs", kind="observation", plugin_id="ext.other"),
            _claim(
                "c_retracted", kind="identity_binding", plugin_id="ext.other", status="retracted"
            ),
            _claim("c_id", kind="identity_binding", plugin_id="ext.other"),
            _claim("c_link", kind="candidate_link", plugin_id="ext.other"),
            _claim("c_label", kind="entity_label", plugin_id="ext.other"),
        ),
    )

    with LocalStore(tmp_path / "tcb") as store:
        rt = PluginRuntime(store=store.evidence_axis)
        try:
            # Reject invalid supersedes_claim_ids shapes, unknown/retracted IDs, and cross-plugin
            # memory_record/observation retractions.
            for idx, bad_val in enumerate(
                [
                    "c_own",
                    [],
                    [""],
                    [123],
                    ["missing_claim"],
                    ["c_retracted"],
                    ["c_mem"],
                    ["c_other_obs"],
                ]
            ):
                pid = f"ext.bad_{idx}"
                rt.register_plugin(_SupersedingPlugin(plugin_id=pid, supersedes=bad_val))
                res = rt.invoke(pid, "seal_time", pin)
                assert not res.ok, f"expected rejection for {bad_val!r}"
                assert res.error_code == "invalid_output"

            # Same-plugin retraction succeeds.
            rt.register_plugin(_SupersedingPlugin(plugin_id="ext.attacker", supersedes=["c_own"]))
            ok_own = rt.invoke("ext.attacker", "seal_time", pin)
            assert ok_own.ok

            # Cross-plugin retraction of identity/link/label claims succeeds.
            rt.register_plugin(
                _SupersedingPlugin(
                    plugin_id="ext.linker",
                    supersedes=["c_id", "c_link", "c_label"],
                )
            )
            ok_shared = rt.invoke("ext.linker", "seal_time", pin)
            assert ok_shared.ok
        finally:
            rt.close()

    # Direct validate_plugin_output with plugin_id=None rejects memory_record even without runtime.
    out_mem = PluginOutput(
        claims=(
            ClaimDraft(
                kind="observation",
                subject_id="subj_1",
                predicate="p",
                object_value={"supersedes_claim_ids": ["c_mem"]},
                confidence=0.9,
                evidence_refs=("span_tcb",),
                valid_from_ns=0,
            ),
        )
    )
    with pytest.raises(ValidationError, match="cannot supersede"):
        validate_plugin_output(out_mem, pin)
    validated_shared = validate_plugin_output(
        PluginOutput(
            claims=(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="subj_1",
                    predicate="same_as",
                    object_value={"supersedes_claim_ids": ["c_id"]},
                    confidence=0.9,
                    evidence_refs=("span_tcb",),
                    valid_from_ns=0,
                ),
            )
        ),
        pin,
    )
    assert len(validated_shared.claims) == 1


def test_streaming_breaker_check_and_record_persistence(tmp_path: Path) -> None:
    db_dir = tmp_path / "stream_breaker"
    with LocalStore(db_dir) as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            failure_threshold=2,
            cooldown_seconds=0.05,
        )
        rt.register_plugin(_StubGenerationPlugin(plugin_id="ext.stream_gen"))
        try:
            assert rt.check_breaker("unregistered.gen") is None
            assert rt.record_breaker_outcome("unregistered.gen", ok=False) is None

            assert rt.check_breaker("ext.stream_gen") is None
            s1 = rt.record_breaker_outcome("ext.stream_gen", ok=False, elapsed_ms=12.0)
            assert s1 is not None and s1.state == "closed"

            s2 = rt.record_breaker_outcome(
                "ext.stream_gen", ok=False, timed_out=True, elapsed_ms=50.0
            )
            assert s2 is not None and s2.state == "open" and s2.total_timeouts == 1

            blocked = rt.check_breaker("ext.stream_gen")
            assert blocked is not None
            assert not blocked.ok
            assert blocked.error_code == "circuit_open"
            assert blocked.breaker_state == "open"
        finally:
            rt.close()

    time.sleep(0.06)
    with LocalStore(db_dir) as store2:
        rt2 = PluginRuntime(
            store=store2.evidence_axis,
            failure_threshold=2,
            cooldown_seconds=0.05,
        )
        rt2.register_plugin(_StubGenerationPlugin(plugin_id="ext.stream_gen"))
        try:
            # Cooldown elapsed -> first check admits half_open probe; concurrent second is blocked.
            assert rt2.check_breaker("ext.stream_gen") is None
            concurrent_blocked = rt2.check_breaker("ext.stream_gen")
            assert concurrent_blocked is not None
            assert concurrent_blocked.error_code == "circuit_open"
            assert concurrent_blocked.breaker_state == "half_open"

            closed = rt2.record_breaker_outcome("ext.stream_gen", ok=True, elapsed_ms=15.0)
            assert closed is not None and closed.state == "closed"
            assert closed.consecutive_failures == 0
            assert rt2.check_breaker("ext.stream_gen") is None
        finally:
            rt2.close()
