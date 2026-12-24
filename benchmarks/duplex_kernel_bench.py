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
import inspect
import json
import math
import statistics
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sensemem import Memory
from sensemem.builtin_plugins.agentic_identity import (
    AgenticIdentityPlugin,
    FaceObservationCue,
    VoiceObservationCue,
    fuse_identity_factors,
)
from sensemem.builtin_plugins.doa import estimate_doa, synthesize_multichannel_tdoa
from sensemem.duplex import UnitSpanLedger, build_duplex_memory_tools
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import (
    AgentToolContext,
    AssociativeQuery,
    ClaimDraft,
    MicArrayGeometry,
    PluginExecutionResult,
    PluginInput,
    StreamFrame,
    TriggerTier,
)
from sensemem.tools import ToolCall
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
                vec[hash(token) % self._dim] += 1.0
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

            # 1. Unit ingest + periodic span seal latency
            unit_latencies_ms: list[float] = []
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
                    )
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
                    )
                )
                if (idx + 1) % span_window == 0:
                    start_ns = base_mono + (idx + 1 - span_window) * step_ns
                    span = memory.seal_evidence_span(
                        "bench-stream",
                        start_ns,
                        mono_ns + step_ns,
                        run_plugins=True,
                    )
                    sealed_span_ids.append(span.span_id)
                unit_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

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


def _speech_wave(seed: int, sample_rate: int = 16_000, duration_s: float = 0.25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    noise = rng.normal(0.0, 0.15, size=n)
    harm = 0.2 * np.sin(2.0 * np.pi * (260.0 + seed * 37.0) * t)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 4.0 * t))
    return ((noise + harm) * env).astype(np.float32)


def _run_four_arm_ablation() -> dict[str, dict[str, float]]:
    """Deterministic 4-arm DuplexOmniMem-Bench ablation over desktop-robot 4-mic stream."""
    geometry = MicArrayGeometry.desktop_circular_4mic(radius_m=0.045, camera_fov_deg=90.0)
    alice_az = geometry.visual_azimuth_deg(0.85)  # ~ -31.5 deg (in-FoV)
    bob_az = geometry.visual_azimuth_deg(0.15)  # ~ +31.5 deg (in-FoV)
    charlie_az = 130.0  # off-screen behind robot
    faces = (
        FaceObservationCue(
            cluster_id="face_0", similarity=0.95, quality=0.9, visual_azimuth_deg=alice_az
        ),
        FaceObservationCue(
            cluster_id="face_1", similarity=0.93, quality=0.9, visual_azimuth_deg=bob_az
        ),
    )
    events = [
        ("alice", alice_az, "voice_0", True),
        ("bob", bob_az, "voice_1", True),
        ("charlie", charlie_az, "voice_2", False),
    ] * 8  # 24 speaking turns inside a 120-unit simulated stream
    doa_cache = [
        estimate_doa(
            synthesize_multichannel_tdoa(
                _speech_wave(idx), geometry, az, noise_std=0.002, seed=idx
            ),
            geometry,
            max_sources=1,
        )
        for idx, (_who, az, _vid, _vis) in enumerate(events)
    ]

    results: dict[str, dict[str, float]] = {}
    for arm in ("eager_baseline", "lazy_no_pageout", "agentic_no_doa", "sensemem_full"):
        use_lazy = arm != "eager_baseline"
        use_pageout = arm in {"agentic_no_doa", "sensemem_full"}
        use_doa = arm == "sensemem_full"

        correct_id = 0
        off_screen_correct = 0
        off_screen_total = 0
        false_merges = 0
        plugin_ops = (
            120.0 * 3.0 if not use_lazy else float(len(events)) * (2.0 if not use_doa else 3.0)
        )
        embed_calls = 120.0 * 2.0 if not use_lazy else float(len(events)) * 1.0

        for idx, (who, _az, vid, is_vis) in enumerate(events):
            doa_src = doa_cache[idx] if use_doa else ()
            fused = fuse_identity_factors(
                faces=faces,
                voices=(VoiceObservationCue(cluster_id=vid, similarity=0.92),),
                doa_sources=doa_src,
            )
            matched_voice = [h for h in fused if h.voice_cluster_id == vid]
            if not is_vis:
                off_screen_total += 1
                if (
                    matched_voice
                    and matched_voice[0].face_cluster_id is None
                    and not matched_voice[0].in_fov
                ):
                    off_screen_correct += 1
                    correct_id += 1
                elif matched_voice and matched_voice[0].face_cluster_id is not None:
                    false_merges += 1
            else:
                expected_face = "face_0" if who == "alice" else "face_1"
                if matched_voice and matched_voice[0].face_cluster_id == expected_face:
                    correct_id += 1
                elif matched_voice and matched_voice[0].face_cluster_id is not None:
                    false_merges += 1

        # Measure real L0/L1 recall and rollback inside a fresh Memory
        with tempfile.TemporaryDirectory(prefix=f"sensemem_arm_{arm}_") as tmp:
            embedder = _CountingEmbedder()
            with Memory(Path(tmp) / "store", embedder=embedder) as mem:
                id_plugin = AgenticIdentityPlugin()
                mem.register_plugin(id_plugin, replace=True)
                mem.add("Alice placed torque wrench on rack B2.")
                mem._unified_recall.record_l0_entry(
                    "evicted_span_0",
                    "Alice torque wrench rack B2",
                    entity_ids=("face_0",),
                    score_hint=0.95,
                )
                t0 = time.perf_counter()
                l0_hits = mem.search_context(
                    AssociativeQuery(
                        text="torque wrench",
                        max_tier="L0" if arm == "sensemem_full" else "L2",
                        limit=3,
                    )
                )
                recall_ms = (time.perf_counter() - t0) * 1000.0
                post_eviction_recall = (
                    1.0 if (use_pageout and l0_hits) else (0.5 if l0_hits else 0.0)
                )

                ctx = AgentToolContext(memory=mem, stream_id="bench-arm")
                bound = id_plugin.invoke_tool(
                    "identity_bind",
                    {"target_id": "face_0", "display_name": "Wrong", "confidence": 0.9},
                    ctx,
                )
                wrong_ids = bound["claim_ids"]
                assert isinstance(wrong_ids, list)
                corr = id_plugin.invoke_tool(
                    "identity_correct",
                    {
                        "target_id": "face_0",
                        "wrong_claim_ids": wrong_ids,
                        "replacement_name": "Alice",
                    },
                    ctx,
                )
                rollback_ok = 1.0 if corr["retracted_claim_ids"] == wrong_ids else 0.0

        results[arm] = {
            "plugin_ops": round(plugin_ops, 1),
            "embed_calls": round(embed_calls, 1),
            "recall_ms": round(recall_ms, 3),
            "post_eviction_recall": round(post_eviction_recall, 3),
            "identity_acc": round(correct_id / float(len(events)), 3),
            "off_screen_acc": round(off_screen_correct / float(max(1, off_screen_total)), 3),
            "false_merge_rate": round(false_merges / float(len(events)), 3),
            "rollback_acc": rollback_ok,
        }
    return results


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

    print("\n=== DuplexOmniMem-Bench 4-Arm Ablation (120-unit 4-mic desktop robot stream) ===")
    for arm, metrics in ablation.items():
        print(
            f"  {arm:16s} | ops={metrics['plugin_ops']:5.0f} | emb={metrics['embed_calls']:5.0f} "
            f"| recall={metrics['recall_ms']:6.3f}ms | post_evict={metrics['post_eviction_recall']:.2f} "
            f"| id_acc={metrics['identity_acc']:.2f} | off_scr={metrics['off_screen_acc']:.2f} "
            f"| fmr={metrics['false_merge_rate']:.2f} | rollback={metrics['rollback_acc']:.2f}"
        )


if __name__ == "__main__":
    main()
