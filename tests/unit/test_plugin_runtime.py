"""Unit tests for Stage P1 OmniPluginABI and PluginRuntime."""

from __future__ import annotations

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
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.models.base import EmbedTask, ModelInput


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
    ) as mem:
        imu_manifest = mem.register_plugin(_ImuGpsContextPlugin())
        fv_manifest = mem.register_plugin(_FaceVoicePlugin())
        assert {m.plugin_id for m in mem.list_plugins()} == {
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
        assert len(mem.list_plugins()) == 1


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
