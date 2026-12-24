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
from typing import Any

import numpy as np

from sensemem import Memory
from sensemem.duplex import UnitSpanLedger, build_duplex_memory_tools
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import ClaimDraft, PluginInput, PluginOutput, StreamFrame, TriggerTier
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
    runtime: Any, target_ids: frozenset[str], counter: dict[str, int]
) -> None:
    orig_invoke = runtime.invoke

    def _wrapped(plugin_id: str, tier: TriggerTier, plugin_input: PluginInput) -> Any:
        if plugin_id in target_ids:
            if tier == "hot_path":
                counter["hot_path"] += 1
            elif tier == "seal_time":
                counter["seal_time"] += 1
        return orig_invoke(plugin_id, tier, plugin_input)

    runtime.invoke = _wrapped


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
                memory._plugin_runtime,  # noqa: SLF001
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
            with memory._store._connections.read_transaction() as conn:  # noqa: SLF001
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
            axis_store = memory._store.evidence_axis  # noqa: SLF001
            stream_ret = "ret-stream"
            chunk_payload = np.zeros(12, dtype="<f4").tobytes()
            wall_blob = np.zeros(4, dtype="<i8").tobytes()
            with memory._store._connections.transaction() as conn:  # noqa: SLF001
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
            memory._claim_graph.append_claims("bench.plugin", "1.0.0", drafts)  # noqa: SLF001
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


def main() -> None:
    parser = argparse.ArgumentParser(description="SenseMem duplex kernel benchmark lever")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args()

    trials = [_run_one_trial(seed=i) for i in range(max(1, args.runs))]
    report = {
        "runs": len(trials),
        "summary": _summarize(trials),
        "trials": trials,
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


if __name__ == "__main__":
    main()
