"""Reproducible micro-benchmark lever for SenseMem full-duplex Memory Kernel costs & latency.

Measures five core metrics across multiple trials and reports median, p95, min/max spread,
and concrete counters:
  1. unit_ingest_p50_ms / unit_ingest_p95_ms: 1s AV unit ingest + periodic span seal.
  2. wasted_plugin_calls: discarded hot_path Face/Voice calls + duplicate seal/backfill entries.
  3. estimate_span_bytes_ms: EvidenceAxisStore.estimate_span_bytes() on 400 spans x 1,000 chunks.
  4. claim_span_lookup_ms: single-span lookup latency over 2,000 claims.
  5. duplex_recall_p95_ms / embed_calls_per_recall: sensemem_recall cost and query embeddings.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import math
import statistics
import tempfile
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from sensemem import Memory
from sensemem.builtin_plugins.agentic_identity import AgenticIdentityPlugin
from sensemem.builtin_plugins.doa import DoAPlugin, synthesize_multichannel_tdoa
from sensemem.builtin_plugins.face import FacePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
from sensemem.duplex import (
    DuplexMemorySession,
    DuplexSessionConfig,
    UnitSpanLedger,
    build_duplex_memory_tools,
)
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.models.minicpm_o5_realtime import (
    DuplexServerEvent,
    DuplexUnitInput,
    SessionCreatedEvent,
)
from sensemem.plugin_abi import (
    AgentToolContext,
    ClaimDraft,
    MicArrayGeometry,
    PluginExecutionResult,
    PluginInput,
    StreamFrame,
    TriggerTier,
)
from sensemem.tools import ToolCall, ToolDefinition
from sensemem.types import Modality

_MIN_JPEG = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c"
    b"\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c"
    b"\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01"
    b"\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01"
    b"\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08"
    b"\t\n\x0b\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd2\x8a(\x03\xff\xd9"
)


class _CountingEmbedder:
    def __init__(self, dim: int = 32) -> None:
        self._dim = dim
        self.query_embed_calls = 0
        self.doc_embed_calls = 0

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "bench-hash-32"

    @property
    def embedding_space(self) -> str:
        return "bench:hash:32"

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        if task == EmbedTask.QUERY:
            self.query_embed_calls += 1
        else:
            self.doc_embed_calls += 1
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            vec = np.zeros(self._dim, dtype=np.float32)
            text = (item.text or "").lower()
            for token in text.split():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
                vec[int.from_bytes(digest, "little") % self._dim] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            else:
                vec[0] = 1.0
            vectors.append(tuple(float(v) for v in vec))
        return tuple(vectors)

    def close(self) -> None:
        pass


def _percentile(samples: Sequence[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def _make_sine_pcm(sample_rate: int, duration_s: float, freq_hz: float) -> bytes:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype("<f4")
    return wave.tobytes()


def _wrap_runtime_counter(
    runtime: PluginRuntime, target_ids: frozenset[str], counter: dict[str, int]
) -> None:
    orig_invoke = runtime.invoke

    def _wrapped(
        plugin_id: str, tier: TriggerTier, plugin_input: PluginInput
    ) -> PluginExecutionResult:
        if plugin_id in target_ids:
            if tier == "hot_path":
                counter["hot_path"] += 1
            elif tier == "seal_time":
                counter["seal_time"] += 1
        return orig_invoke(plugin_id, tier, plugin_input)

    runtime.invoke = _wrapped  # type: ignore[method-assign]


def _run_one_trial(seed: int) -> dict[str, float]:
    unit_count = 60
    span_window = 5
    sample_rate = 16_000
    pcm = _make_sine_pcm(sample_rate, 0.25, 180.0 + (seed * 7))

    with tempfile.TemporaryDirectory(prefix="sensemem_bench_") as tmp:
        embedder = _CountingEmbedder()
        memory = Memory(Path(tmp) / "store", embedder=embedder)
        try:
            # Instrument built-in Face & Voiceprint plugins to count wasted hot_path work
            wasted_counter = {"hot_path": 0, "seal_time": 0}
            _wrap_runtime_counter(
                memory._plugin_runtime,
                frozenset({"sensemem.builtin.face", "sensemem.builtin.voiceprint"}),
                wasted_counter,
            )

            # 1. Non-blocking unit ingest + separate seal_span latency
            unit_latencies_ms: list[float] = []
            seal_latencies_ms: list[float] = []
            base_mono = 1_000_000_000
            base_wall = 1_760_000_000_000_000_000
            step_ns = 1_000_000_000
            sealed_span_ids: list[str] = []
            for idx in range(unit_count):
                mono_ns = base_mono + idx * step_ns
                wall_ns = base_wall + idx * step_ns
                t0 = time.perf_counter()
                memory.ingest_frame(
                    StreamFrame(
                        stream_id="bench-stream",
                        channel_id="mic_pcm16k_f32",
                        mono_ns=mono_ns,
                        mono_end_ns=mono_ns + step_ns,
                        wall_utc_ns=wall_ns,
                        media_type="audio/pcm",
                        payload=pcm,
                        sample_count=len(pcm) // 4,
                        axis_count=1,
                        sample_rate_hz=float(sample_rate),
                    ),
                    auto_seal=False,
                )
                memory.ingest_frame(
                    StreamFrame(
                        stream_id="bench-stream",
                        channel_id="cam_jpeg",
                        mono_ns=mono_ns,
                        mono_end_ns=mono_ns + step_ns,
                        wall_utc_ns=wall_ns,
                        media_type="image/jpeg",
                        payload=_MIN_JPEG + bytes([idx & 0xFF]),
                    ),
                    auto_seal=False,
                )
                unit_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if (idx + 1) % span_window == 0:
                    start_ns = base_mono + (idx + 1 - span_window) * step_ns
                    t_seal = time.perf_counter()
                    span = memory.seal_evidence_span(
                        "bench-stream",
                        start_ns,
                        mono_ns + step_ns,
                        run_plugins=True,
                    )
                    seal_latencies_ms.append((time.perf_counter() - t_seal) * 1000.0)
                    sealed_span_ids.append(span.span_id)

            # Check duplicate idle_backfill entries for plugins that already ran on seal_time
            with memory._store._connections.read_transaction() as conn:
                dup_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM backfill_queue
                    WHERE plugin_id IN ('sensemem.builtin.face', 'sensemem.builtin.voiceprint')
                      AND status = 'pending'
                    """
                ).fetchone()
            dup_backfill = int(dup_row["cnt"]) if dup_row is not None else 0
            wasted_plugin_calls = float(wasted_counter["hot_path"] + dup_backfill)

            # 2. Retention estimate_span_bytes() over 400 spans x 1,000 sensor chunks
            axis_store = memory._store.evidence_axis
            stream_ret = "ret-stream"
            chunk_payload = np.zeros(12, dtype="<f4").tobytes()
            wall_blob = np.zeros(4, dtype="<i8").tobytes()
            with memory._store._connections.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO channels (
                        stream_id, channel_id, media_type, sample_rate_hz,
                        axis_count, dtype, backpressure_policy
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stream_ret,
                        "imu",
                        "application/octet-stream",
                        100.0,
                        3,
                        "f32",
                        "drop_oldest",
                    ),
                )
                chunk_rows = [
                    (
                        stream_ret,
                        "imu",
                        i * 1_000_000,
                        i * 1_000_000 + 900_000,
                        base_wall + i * 1_000_000,
                        4,
                        0,
                        chunk_payload,
                        wall_blob,
                    )
                    for i in range(1_000)
                ]
                conn.executemany(
                    """
                    INSERT INTO sensor_chunks (
                        stream_id, channel_id, mono_start_ns, mono_end_ns,
                        wall_start_ns, sample_count, late, payload_blob, wall_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )
                span_rows = [
                    (
                        f"ret_span_{i:04d}",
                        stream_ret,
                        i * 2_500_000,
                        i * 2_500_000 + 2_400_000,
                        base_wall + i * 2_500_000,
                        base_wall + i * 2_500_000 + 2_400_000,
                        "hot",
                        0,
                        base_wall,
                    )
                    for i in range(400)
                ]
                conn.executemany(
                    """
                    INSERT INTO event_spans (
                        span_id, stream_id, mono_start_ns, mono_end_ns,
                        wall_start_ns, wall_end_ns, retention_tier, consolidated, created_at_ns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    span_rows,
                )
            t0 = time.perf_counter()
            byte_map = axis_store.estimate_span_bytes()
            estimate_span_bytes_ms = (time.perf_counter() - t0) * 1000.0
            assert len(byte_map) >= 400

            # 3. Single-span claim lookup over 2,000 claims
            target_span = "bench_claim_span_0100"
            with memory._store._connections.transaction() as conn:
                claim_span_rows = [
                    (
                        f"bench_claim_span_{i:04d}",
                        stream_ret,
                        base_mono + i * 10_000_000,
                        base_mono + i * 10_000_000 + 9_000_000,
                        base_wall + i * 10_000_000,
                        base_wall + i * 10_000_000 + 9_000_000,
                        "hot",
                        0,
                        base_wall,
                    )
                    for i in range(200)
                ]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO event_spans (
                        span_id, stream_id, mono_start_ns, mono_end_ns,
                        wall_start_ns, wall_end_ns, retention_tier, consolidated, created_at_ns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    claim_span_rows,
                )
            drafts = [
                ClaimDraft(
                    kind="observation",
                    subject_id=f"bench_claim_span_{i // 10:04d}",
                    predicate="note",
                    object_value={"text": f"sensor observation {i} in lab room"},
                    confidence=0.9,
                    evidence_refs=(f"bench_claim_span_{i // 10:04d}",),
                    valid_from_ns=base_mono + i * 1_000_000,
                )
                for i in range(2_000)
            ]
            memory._claim_graph.append_claims("bench.plugin", "1.0.0", drafts)
            supports_span_id = "span_id" in inspect.signature(memory.query_claims).parameters
            lookup_samples: list[float] = []
            for _ in range(10):
                t0 = time.perf_counter()
                if supports_span_id:
                    found = memory.query_claims(span_id=target_span)  # type: ignore[call-arg]
                else:
                    found = tuple(
                        c
                        for c in memory.query_claims()
                        if target_span in c.evidence_refs or c.subject_id == target_span
                    )
                lookup_samples.append((time.perf_counter() - t0) * 1000.0)
                assert len(found) == 10
            claim_span_lookup_ms = statistics.median(lookup_samples)

            # 4. Duplex sensemem_recall latency & query embedding count
            for i in range(20):
                memory.add(f"Robot workbench note {i}: blue screwdriver sits on shelf {i % 4}.")
            ledger = UnitSpanLedger("bench-stream")
            registry = build_duplex_memory_tools(memory, ledger)
            recall_latencies_ms: list[float] = []
            embed_before = embedder.query_embed_calls
            n_recalls = 10
            for i in range(n_recalls):
                t0 = time.perf_counter()
                res = registry.execute(
                    ToolCall(
                        id=f"rc_{i}",
                        name="sensemem_recall",
                        arguments={"query": "blue screwdriver shelf", "limit": 5},
                    )
                )
                recall_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert res.error is None
            embed_calls_per_recall = (embedder.query_embed_calls - embed_before) / float(n_recalls)

            return {
                "unit_ingest_p50_ms": _percentile(unit_latencies_ms, 50.0),
                "unit_ingest_p95_ms": _percentile(unit_latencies_ms, 95.0),
                "seal_span_p50_ms": _percentile(seal_latencies_ms, 50.0),
                "seal_span_p95_ms": _percentile(seal_latencies_ms, 95.0),
                "wasted_plugin_calls": wasted_plugin_calls,
                "wasted_hot_path_calls": float(wasted_counter["hot_path"]),
                "duplicate_backfill_entries": float(dup_backfill),
                "estimate_span_bytes_ms": estimate_span_bytes_ms,
                "claim_span_lookup_ms": claim_span_lookup_ms,
                "duplex_recall_p95_ms": _percentile(recall_latencies_ms, 95.0),
                "embed_calls_per_recall": embed_calls_per_recall,
            }
        finally:
            memory.close()


def _summarize(trials: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(trials[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [t[key] for t in trials]
        summary[key] = {
            "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }
    return summary


class _NullDuplexTransport:
    """In-memory DuplexModelTransport capturing standalone events and tool results honestly."""

    def __init__(self) -> None:
        self.standalone_events: list[tuple[str, str]] = []
        self.tool_results: list[tuple[str, str]] = []
        self._closed = asyncio.Event()

    async def connect(
        self,
        *,
        tools: Sequence[ToolDefinition] = (),
        extra_config: Mapping[str, object] | None = None,
    ) -> SessionCreatedEvent:
        del tools, extra_config
        return SessionCreatedEvent(session_id="bench-null")

    async def send_unit(self, unit: DuplexUnitInput) -> None:
        del unit

    async def send_tool_result(self, tool_call_id: str, content: str) -> None:
        self.tool_results.append((tool_call_id, content))

    async def send_standalone_event(self, event_id: str, content: str) -> None:
        self.standalone_events.append((event_id, content))

    async def events(self) -> AsyncIterator[DuplexServerEvent]:
        await self._closed.wait()
        if False:  # pragma: no cover
            yield SessionCreatedEvent(session_id="never")

    async def close(self) -> None:
        self._closed.set()


def _speaker_wave(speaker_idx: int, seed: int, sample_rate: int = 16_000) -> np.ndarray:
    rng = np.random.default_rng(1000 + speaker_idx * 100 + seed)
    n = sample_rate // 4
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    freqs = (
        (180.0, 360.0, 540.0, 900.0),
        (260.0, 780.0, 1560.0, 2340.0),
        (120.0, 240.0, 1200.0, 2800.0),
    )[speaker_idx % 3]
    sig = np.zeros(n, dtype=np.float64)
    for f in freqs:
        sig += 0.14 * np.sin(2.0 * np.pi * f * t)
    sig += 0.04 * rng.standard_normal(n)
    return sig.astype(np.float32)


def _sum_runtime_calls(memory: Memory) -> int:
    total = 0
    for manifest in memory.list_plugins():
        snap = memory.plugin_breaker(manifest.plugin_id)
        if snap is not None:
            total += snap.total_calls
    return total


def _recover_wrench_from_pageouts(mem: Memory, pageout_events: Sequence[str]) -> bool:
    for digest in pageout_events:
        if "torque wrench" not in digest.casefold():
            continue
        for line in digest.splitlines():
            if line.startswith("- ") and ":" in line:
                sid = line[2:].split(":", 1)[0].strip()
                if sid:
                    mem.zoom_evidence_span(sid)
                    return True
    return False


def _score_probe_roster(
    roster: object,
    *,
    who: str,
    is_vis: bool,
    expected_face_map: dict[str, str],
    expected_voice_map: dict[str, str],
) -> tuple[int, int, int, int]:
    """Return `(correct_id, off_screen_correct, off_screen_total, false_merges)` deltas."""
    rows = [r for r in roster if isinstance(r, dict)] if isinstance(roster, list) else []
    if is_vis:
        matched = [r for r in rows if r.get("face_cluster_id") and r.get("voice_cluster_id")]
        if not matched:
            return 0, 0, 0, 0
        fid = str(matched[0]["face_cluster_id"])
        vid = str(matched[0]["voice_cluster_id"])
        prev_fid = expected_face_map.setdefault(who, fid)
        expected_voice_map.setdefault(who, vid)
        return (1, 0, 0, 0) if fid == prev_fid else (0, 0, 0, 1)
    off_rows = [r for r in rows if r.get("in_fov") is False]
    if off_rows and not off_rows[0].get("face_cluster_id"):
        return 1, 1, 1, 0
    false_pos = any(
        r.get("face_cluster_id") and r.get("voice_cluster_id") and r.get("in_fov") is True
        for r in rows
    )
    return 0, 0, 1, (1 if false_pos else 0)


def _run_four_arm_ablation() -> dict[str, dict[str, float]]:
    """Honest end-to-end 4-arm DuplexOmniMem-Bench over real DuplexMemorySession + Memory."""
    geometry = MicArrayGeometry.desktop_circular_4mic(radius_m=0.045, camera_fov_deg=90.0)
    alice_az = geometry.visual_azimuth_deg(0.85)  # ~ -31.5 deg (in-FoV)
    bob_az = geometry.visual_azimuth_deg(0.15)  # ~ +31.5 deg (in-FoV)
    charlie_az = 130.0  # off-screen behind robot
    alice_vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    bob_vec = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    unit_plan = [
        ("alice", 0, alice_az, alice_vec, 0.85, True),
        ("bob", 1, bob_az, bob_vec, 0.15, True),
        ("charlie", 2, charlie_az, None, None, False),
    ] * 4  # 12 real 4-mic duplex units per arm

    def _build_face_frame(
        stream_id: str,
        idx: int,
        mono_ns: int,
        wall_ns: int,
        face_vec: list[float] | None,
        cx: float | None,
        is_vis: bool,
    ) -> StreamFrame:
        if is_vis and face_vec is not None and cx is not None:
            dets: list[dict[str, object]] = [
                {
                    "kind": "face",
                    "embedding": face_vec,
                    "bbox": [cx - 0.06, 0.2, cx + 0.06, 0.6],
                    "mouth_activity": 0.9,
                    "confidence": 0.95,
                }
            ]
        else:
            dets = [
                {
                    "kind": "face",
                    "embedding": alice_vec,
                    "bbox": [0.79, 0.2, 0.91, 0.6],
                    "mouth_activity": 0.05,
                    "confidence": 0.93,
                },
                {
                    "kind": "face",
                    "embedding": bob_vec,
                    "bbox": [0.09, 0.2, 0.21, 0.6],
                    "mouth_activity": 0.04,
                    "confidence": 0.92,
                },
            ]
        return StreamFrame(
            stream_id=stream_id,
            channel_id="face.detections",
            mono_ns=mono_ns,
            mono_end_ns=mono_ns + 250_000_000,
            wall_utc_ns=wall_ns,
            media_type="sensor/face_detections",
            payload=json.dumps({"detections": dets}).encode("utf-8"),
            metadata={"detections": dets, "unit_index": idx},
        )

    async def _run_arm(arm: str) -> dict[str, float]:
        use_eager = arm == "eager_baseline"
        use_pageout = arm in {"agentic_no_doa", "sensemem_full"}
        use_doa = arm == "sensemem_full"
        tiers = frozenset({"seal_time"}) if use_eager else frozenset({"lazy_read_time"})

        with tempfile.TemporaryDirectory(prefix=f"sensemem_arm_{arm}_") as tmp:
            embedder = _CountingEmbedder()
            with Memory(Path(tmp) / "store", embedder=embedder) as mem:
                mem.register_plugin(DoAPlugin(geometry=geometry, trigger_tiers=tiers), replace=True)
                mem.register_plugin(
                    FacePlugin(
                        open_set_clustering=True,
                        camera_fov_deg=geometry.camera_fov_deg,
                        trigger_tiers=tiers,
                    ),
                    replace=True,
                )
                mem.register_plugin(
                    VoiceprintPlugin(open_set_clustering=True, trigger_tiers=tiers),
                    replace=True,
                )
                mem.register_plugin(AgenticIdentityPlugin(), replace=True)

                transport = _NullDuplexTransport()
                cfg = DuplexSessionConfig(
                    stream_id=f"bench-{arm}",
                    span_window_units=2,
                    run_seal_plugins=use_eager,
                    enable_idle_backfill=False,
                    enable_kv_paging_digest=use_pageout,
                    kv_context_max_tokens=360,
                    kv_context_low_tokens=180,
                    kv_audio_tokens_per_unit=60,
                    kv_tokens_per_video_unit=60,
                    kv_system_prompt_tokens=20,
                )
                push_latencies: list[float] = []
                correct_id = off_screen_correct = off_screen_total = false_merges = 0
                expected_face_map: dict[str, str] = {}
                expected_voice_map: dict[str, str] = {}

                async with DuplexMemorySession(mem, transport, config=cfg) as session:
                    base_mono = 1_000_000_000
                    base_wall = 1_760_000_000_000_000_000
                    cues = ["face", "voice", "doa"] if use_doa else ["face", "voice"]
                    for idx, (who, spk_idx, az, face_vec, cx, is_vis) in enumerate(unit_plan):
                        mc = synthesize_multichannel_tdoa(
                            _speaker_wave(spk_idx, idx), geometry, az, noise_std=0.002, seed=idx
                        )
                        mono_ns = base_mono + idx * 1_000_000_000
                        wall_ns = base_wall + idx * 1_000_000_000
                        face_frame = _build_face_frame(
                            cfg.stream_id, idx, mono_ns, wall_ns, face_vec, cx, is_vis
                        )
                        t_push = time.perf_counter()
                        await session.push_unit(
                            DuplexUnitInput(
                                unit_index=idx,
                                audio_pcm_f32=mc[:, 0].astype("<f4").tobytes(),
                                multichannel_audio_pcm_f32=mc.astype("<f4").tobytes(),
                                audio_channels=4,
                                mic_geometry=geometry,
                                video_frames_jpeg=(_MIN_JPEG + bytes([idx & 0xFF]),),
                                sensor_frames=(face_frame,),
                                mono_ns=mono_ns,
                                wall_utc_ns=wall_ns,
                            )
                        )
                        if idx == 0:
                            session.ledger.record_unit_note(
                                0, "Alice placed the torque wrench on rack B2."
                            )
                        push_latencies.append((time.perf_counter() - t_push) * 1000.0)

                        ctx = AgentToolContext(
                            memory=mem,
                            stream_id=cfg.stream_id,
                            active_unit_index=idx,
                            metadata={
                                "load_slices": session._load_slices_for_units,
                                "unit_window_ns": session._resolve_unit_window,
                            },
                        )
                        ok_probe, probe, _ = mem._plugin_runtime.invoke_tool(
                            "sensemem.builtin.agentic_identity",
                            "identity_probe",
                            {"unit_start": idx, "unit_end": idx, "cues": cues},
                            ctx,
                        )
                        dc, doc, dot, dfm = _score_probe_roster(
                            probe.get("roster", []) if ok_probe and probe is not None else [],
                            who=who,
                            is_vis=is_vis,
                            expected_face_map=expected_face_map,
                            expected_voice_map=expected_voice_map,
                        )
                        correct_id += dc
                        off_screen_correct += doc
                        off_screen_total += dot
                        false_merges += dfm

                    await asyncio.sleep(0.2)
                    await session.seal_pending_span()

                    t_rec = time.perf_counter()
                    pageout_events = [
                        ev
                        for eid, ev in transport.standalone_events
                        if eid.startswith("kv_pageout_")
                    ]
                    recovered_wrench = _recover_wrench_from_pageouts(mem, pageout_events)
                    recall_ms = (time.perf_counter() - t_rec) * 1000.0

                    anchor_spans = mem._all_evidence_spans()
                    assert anchor_spans
                    ctx = AgentToolContext(memory=mem, stream_id=cfg.stream_id)
                    ok_bind, bound, _ = mem._plugin_runtime.invoke_tool(
                        "sensemem.builtin.agentic_identity",
                        "identity_bind",
                        {
                            "target_id": "face_0",
                            "display_name": "Wrong",
                            "confidence": 0.9,
                            "evidence_span_id": anchor_spans[0].span_id,
                        },
                        ctx,
                    )
                    assert ok_bind and bound is not None
                    wrong_ids = bound["claim_ids"]
                    assert isinstance(wrong_ids, list)
                    ok_corr, corr, _ = mem._plugin_runtime.invoke_tool(
                        "sensemem.builtin.agentic_identity",
                        "identity_correct",
                        {
                            "target_id": "face_0",
                            "wrong_claim_ids": wrong_ids,
                            "replacement_name": "Alice",
                        },
                        ctx,
                    )
                    rollback_ok = (
                        1.0
                        if ok_corr and corr is not None and corr["retracted_claim_ids"] == wrong_ids
                        else 0.0
                    )

                return {
                    "plugin_ops": round(float(_sum_runtime_calls(mem)), 1),
                    "embed_calls": round(
                        float(embedder.query_embed_calls + embedder.doc_embed_calls), 1
                    ),
                    "push_p95_ms": _percentile(push_latencies, 95.0),
                    "recall_ms": round(recall_ms, 3),
                    "kv_evictions": float(session.metrics().kv_evictions_triggered),
                    "pageout_digests": float(len(pageout_events)),
                    "post_eviction_recall": 1.0 if recovered_wrench else 0.0,
                    "identity_acc": round(correct_id / float(len(unit_plan)), 3),
                    "off_screen_acc": round(
                        off_screen_correct / float(max(1, off_screen_total)), 3
                    ),
                    "false_merge_rate": round(false_merges / float(len(unit_plan)), 3),
                    "rollback_acc": rollback_ok,
                }

    return {
        arm: asyncio.run(_run_arm(arm))
        for arm in ("eager_baseline", "lazy_no_pageout", "agentic_no_doa", "sensemem_full")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SenseMem duplex kernel benchmark lever")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args()

    trials = [_run_one_trial(seed=i) for i in range(max(1, args.runs))]
    ablation = _run_four_arm_ablation()
    report = {
        "runs": len(trials),
        "summary": _summarize(trials),
        "trials": trials,
        "ablation": ablation,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== SenseMem Duplex Kernel Bench ({len(trials)} runs) ===")
    baseline = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    for metric, stats in report["summary"].items():
        line = f"  {metric:28s}: median={stats['median']:8.3f}  [{stats['min']:.3f}, {stats['max']:.3f}]"
        if baseline is not None and metric in baseline.get("summary", {}):
            base_med = float(baseline["summary"][metric]["median"])
            if base_med > 0.0:
                speedup = base_med / stats["median"] if stats["median"] > 0.0 else float("inf")
                line += f"  (base={base_med:.3f}, ratio={speedup:.2f}x)"
            else:
                line += f"  (base={base_med:.3f})"
        print(line)

    print("\n=== DuplexOmniMem-Bench 4-Arm Ablation (12-unit real 4-mic DuplexMemorySession) ===")
    for arm, metrics in ablation.items():
        print(
            f"  {arm:16s} | ops={metrics['plugin_ops']:4.0f} | emb={metrics['embed_calls']:3.0f} "
            f"| push_p95={metrics['push_p95_ms']:5.2f}ms | evict={metrics['kv_evictions']:2.0f} "
            f"| pgout={metrics['pageout_digests']:2.0f} | recall={metrics['recall_ms']:5.2f}ms "
            f"| post_evict={metrics['post_eviction_recall']:.2f} "
            f"| id_acc={metrics['identity_acc']:.2f} | off_scr={metrics['off_screen_acc']:.2f} "
            f"| fmr={metrics['false_merge_rate']:.2f} | rollback={metrics['rollback_acc']:.2f}"
        )


if __name__ == "__main__":
    main()
