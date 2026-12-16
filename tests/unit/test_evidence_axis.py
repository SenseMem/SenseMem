"""Unit tests for Stage P1 EvidenceAxis: open MIME, dual-clock sensor packing, and WAL SIGKILL."""

from __future__ import annotations

import multiprocessing
import os
import signal
import sqlite3
import threading
import time
from collections.abc import Sequence
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import pytest

from sensemem import (
    Blob,
    ChannelSlice,
    EventSpan,
    Memory,
    MemoryPlugins,
    Modality,
    StreamFrame,
)
from sensemem.exceptions import StorageError, ValidationError
from sensemem.infrastructure.local import DataDirectoryInUseError, LocalStore
from sensemem.infrastructure.local.store.evidence_axis import StoredEvidenceBlob
from sensemem.kernel.evidence_axis import AdaptiveSpanCutter, EvidenceAxis
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.types import RetentionTier


class _TinyEmbedder:
    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "tiny-test"

    @property
    def embedding_space(self) -> str:
        return "tiny-test-v1"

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


def _sigkill_writer(data_dir: str, ack_conn: Connection) -> None:
    store = LocalStore(data_dir)
    axis = EvidenceAxis(store=store.evidence_axis, batch_window_ns=200_000_000)
    base_wall = 1_700_000_000_000_000_000
    for idx in range(100):
        mono_ns = idx * 200_000_000
        samples = np.full((10, 6), float(idx), dtype=np.float32)
        frame = StreamFrame.from_samples(
            stream_id="s1",
            channel_id="imu.accel_gyro",
            mono_ns=mono_ns,
            wall_utc_ns=base_wall + mono_ns,
            media_type="sensor/imu",
            samples=samples,
            sample_rate_hz=50.0,
        )
        axis.ingest(frame)
        if idx % 10 == 9:
            axis.ingest(
                StreamFrame(
                    stream_id="s1",
                    channel_id="cam0",
                    mono_ns=mono_ns,
                    wall_utc_ns=base_wall + mono_ns,
                    media_type="image/jpeg",
                    payload=f"frame-{idx}".encode(),
                )
            )
            report = axis.flush("s1")
            ack_conn.send(report.durable_watermarks_ns["s1"])
    ack_conn.close()
    time.sleep(5.0)


def test_blob_accepts_open_mime_and_rejects_wildcards() -> None:
    imu_blob = Blob(b"\x01\x02\x03\x04", "sensor/imu", name="imu.bin")
    gps_blob = Blob(b'{"lat":37.7,"lon":-122.4}', "application/vnd.sensemem.gps+json")
    assert imu_blob.media_type == "sensor/imu"
    assert gps_blob.media_type == "application/vnd.sensemem.gps+json"

    with pytest.raises(ValidationError, match="media_type"):
        Blob(b"bad", "sensor/*")
    with pytest.raises(ValidationError, match="media_type"):
        Blob(b"bad", "not_a_mime")


def test_evidence_axis_monotonic_under_ntp_jump_and_point_events(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "store") as store:
        axis = EvidenceAxis(store=store.evidence_axis, batch_window_ns=1_000_000_000)
        base_wall = 1_700_000_000_000_000_000

        # Stream 10s of 50Hz IMU + 1Hz GPS with a -3.5s backward NTP step at t=5s and late frames.
        for sec in range(10):
            ntp_shift = -3_500_000_000 if sec >= 5 else 0
            # Emit GPS as instantaneous point event (mono_end_ns == mono_ns).
            gps_mono = sec * 1_000_000_000
            gps_samples = np.array([[37.77 + sec * 0.001, -122.41]], dtype=np.float32)
            axis.ingest(
                StreamFrame.from_samples(
                    stream_id="wearable",
                    channel_id="gps.fix",
                    mono_ns=gps_mono,
                    wall_utc_ns=base_wall + gps_mono + ntp_shift,
                    media_type="sensor/gps",
                    samples=gps_samples,
                    sample_rate_hz=1.0,
                )
            )
            for step in range(5):
                sub_mono = gps_mono + step * 200_000_000
                imu_samples = np.full((10, 6), float(sec * 5 + step), dtype=np.float32)
                axis.ingest(
                    StreamFrame.from_samples(
                        stream_id="wearable",
                        channel_id="imu.accel_gyro",
                        mono_ns=sub_mono,
                        wall_utc_ns=base_wall + sub_mono + ntp_shift,
                        media_type="sensor/imu",
                        samples=imu_samples,
                        sample_rate_hz=50.0,
                    )
                )

        # Late out-of-order IMU frame inside sealed past window.
        axis.ingest(
            StreamFrame.from_samples(
                stream_id="wearable",
                channel_id="imu.accel_gyro",
                mono_ns=100_000_000,
                wall_utc_ns=base_wall + 100_000_000,
                media_type="sensor/imu",
                samples=np.full((5, 6), 99.0, dtype=np.float32),
                sample_rate_hz=50.0,
            )
        )

        span = axis.seal_span("wearable", 0, 9_980_000_000, span_id="span_10s")
        assert isinstance(span, EventSpan)
        assert span.mono_start_ns == 0
        assert span.mono_end_ns == 9_980_000_000

        window: dict[str, ChannelSlice] = axis.load_window("wearable", 0, 9_980_000_000)
        imu_slice = window["imu.accel_gyro"]
        gps_slice = window["gps.fix"]
        assert imu_slice.sample_count == 505
        assert imu_slice.axis_count == 6
        assert gps_slice.sample_count == 10
        assert gps_slice.axis_count == 2
        assert imu_slice.rollup is not None
        assert gps_slice.rollup is not None

        # Verify wall_blob has zero backward regressions despite -3.5s NTP jump.
        walls = imu_slice.wall_ns_array()
        assert walls.shape == (505,)
        assert bool(np.all(np.diff(walls) >= 0))

        report = axis.clock_report()["wearable"]
        assert report.clock_jumps >= 1
        assert report.late_frames >= 1

        # Also verify point event blob sealing via Memory facade.
        axis.close()


def test_memory_facade_evidence_axis_and_directory_isolation(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    embedder = _TinyEmbedder()
    with Memory.from_plugins(dir_a, plugins=MemoryPlugins(embedder=embedder)) as mem_a:
        with pytest.raises(DataDirectoryInUseError):
            LocalStore(dir_a)

        with Memory.from_plugins(dir_b, plugins=MemoryPlugins(embedder=_TinyEmbedder())) as mem_b:
            mem_a.ingest_frame(
                StreamFrame(
                    stream_id="s1",
                    channel_id="gps.point",
                    mono_ns=1_000_000,
                    wall_utc_ns=1_700_000_000_001_000_000,
                    media_type="sensor/gps",
                    payload=b"point",
                )
            )
            mem_b.ingest_frame(
                StreamFrame(
                    stream_id="s2",
                    channel_id="imu.point",
                    mono_ns=2_000_000,
                    wall_utc_ns=1_700_000_000_002_000_000,
                    media_type="sensor/imu",
                    payload=b"other",
                )
            )
            span_a = mem_a.seal_evidence_span("s1", 1_000_000, 1_000_000, span_id="pt_a")
            span_b = mem_b.seal_evidence_span("s2", 2_000_000, 2_000_000, span_id="pt_b")
            assert span_a.mono_start_ns == span_a.mono_end_ns == 1_000_000
            assert span_b.mono_start_ns == span_b.mono_end_ns == 2_000_000
            win_a = mem_a.load_evidence_window("s1", 0, 2_000_000)
            assert "gps.point" in win_a
            assert win_a["gps.point"].channel_id == "gps.point"
            assert win_a["gps.point"].wall_start_ns == 1_700_000_000_001_000_000
            assert win_a["gps.point"].wall_end_ns == 1_700_000_000_001_000_000


def test_evidence_axis_wal_sigkill_durability(tmp_path: Path) -> None:
    db_dir = tmp_path / "sigkill_db"
    ctx = multiprocessing.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_sigkill_writer, args=(str(db_dir), send_conn))
    proc.start()
    send_conn.close()

    acked_watermarks: list[int] = []
    try:
        for _ in range(4):
            assert recv_conn.poll(15.0)
            acked_watermarks.append(int(recv_conn.recv()))
        assert proc.pid is not None
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(timeout=5.0)
    finally:
        recv_conn.close()
        if proc.is_alive() and proc.pid is not None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=2.0)

    assert proc.exitcode == -signal.SIGKILL
    last_acked_mono = max(acked_watermarks)

    with LocalStore(db_dir) as reopened:
        assert reopened.evidence_axis.integrity_ok() is True
        axis = EvidenceAxis(store=reopened.evidence_axis)
        loaded = axis.load_window("s1", 0, last_acked_mono)
        imu = loaded["imu.accel_gyro"]
        expected_frames = (last_acked_mono // 200_000_000) + 1
        assert imu.sample_count >= expected_frames * 10


def test_evidence_axis_multi_stream_shared_channel_isolation(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "multi_stream") as store:
        axis = EvidenceAxis(store=store.evidence_axis, batch_window_ns=500_000_000)
        base_wall = 1_700_000_000_000_000_000

        # Both stream_a (3-axis) and stream_b (6-axis) use channel_id="imu".
        axis.ingest(
            StreamFrame.from_samples(
                stream_id="stream_a",
                channel_id="imu",
                mono_ns=0,
                wall_utc_ns=base_wall,
                media_type="sensor/imu",
                samples=np.full((10, 3), 1.5, dtype=np.float32),
                sample_rate_hz=50.0,
            )
        )
        axis.ingest(
            StreamFrame.from_samples(
                stream_id="stream_b",
                channel_id="imu",
                mono_ns=0,
                wall_utc_ns=base_wall + 10_000_000,
                media_type="sensor/imu",
                samples=np.full((8, 6), -4.25, dtype=np.float32),
                sample_rate_hz=100.0,
            )
        )

        span_a = axis.seal_span("stream_a", 0, 500_000_000, span_id="span_a")
        span_b = axis.seal_span("stream_b", 0, 500_000_000, span_id="span_b")
        assert span_a.stream_id == "stream_a"
        assert span_b.stream_id == "stream_b"

        meta_a = store.evidence_axis.load_channel_metadata("stream_a")
        meta_b = store.evidence_axis.load_channel_metadata("stream_b")
        assert meta_a == {"imu": ("sensor/imu", 3)}
        assert meta_b == {"imu": ("sensor/imu", 6)}

        win_a = axis.load_window("stream_a", 0, 500_000_000)
        win_b = axis.load_window("stream_b", 0, 500_000_000)
        assert win_a["imu"].axis_count == 3
        assert win_a["imu"].sample_count == 10
        assert np.allclose(win_a["imu"].samples_array(), 1.5)
        assert win_b["imu"].axis_count == 6
        assert win_b["imu"].sample_count == 8
        assert np.allclose(win_b["imu"].samples_array(), -4.25)


def test_evidence_axis_out_of_order_heap_drain_preserves_wall_time(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "ooo_clock") as store:
        axis = EvidenceAxis(
            store=store.evidence_axis,
            allowed_lateness_ns=2_000_000_000,
            batch_window_ns=500_000_000,
        )
        base_wall = 1_700_000_000_000_000_000

        # Out-of-order arrivals within allowed_lateness_ns: t=2.5s, then t=1.0s, then t=3.5s.
        for t_ns, val in (
            (2_500_000_000, 2.5),
            (1_000_000_000, 1.0),
            (3_500_000_000, 3.5),
        ):
            axis.ingest(
                StreamFrame.from_samples(
                    stream_id="s1",
                    channel_id="imu",
                    mono_ns=t_ns,
                    wall_utc_ns=base_wall + t_ns,
                    media_type="sensor/imu",
                    samples=np.full((5, 3), val, dtype=np.float32),
                    sample_rate_hz=50.0,
                )
            )
        axis.flush("s1")

        win = axis.load_window("s1", 900_000_000, 3_600_000_000)
        imu = win["imu"]
        walls = imu.wall_ns_array()
        samples = imu.samples_array()
        assert samples.shape == (15, 3)
        assert bool(np.all(np.diff(walls) >= 0))

        # The t=1.0s frame (first 5 samples) must stay within < 5 ms of base_wall + 1.0s.
        truth_1s = base_wall + 1_000_000_000
        assert abs(int(walls[0]) - truth_1s) < 5_000_000
        assert abs(int(walls[5]) - (base_wall + 2_500_000_000)) < 5_000_000
        assert abs(int(walls[10]) - (base_wall + 3_500_000_000)) < 5_000_000


def test_evidence_axis_blob_channel_id_and_wall_timestamps_preserved(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "blob_channels") as store:
        axis = EvidenceAxis(store=store.evidence_axis)
        base_wall = 1_700_000_000_000_000_000

        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="audio.transcript",
                mono_ns=100_000_000,
                wall_utc_ns=base_wall + 100_000_000,
                media_type="text/plain",
                payload=b"hello world",
            )
        )
        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="vision.ocr",
                mono_ns=200_000_000,
                wall_utc_ns=base_wall + 200_000_000,
                media_type="text/plain",
                payload=b"EXIT 42",
            )
        )
        span = axis.seal_span("s1", 0, 500_000_000, span_id="span_blobs")
        assert len(span.blob_ids) == 2

        links = store.evidence_axis.load_span_blobs("span_blobs")
        assert [(link.channel_id, link.media_type) for link in links] == [
            ("audio.transcript", "text/plain"),
            ("vision.ocr", "text/plain"),
        ]

        window = axis.load_window("s1", 0, 500_000_000)
        assert set(window) == {"audio.transcript", "vision.ocr"}
        assert window["audio.transcript"].channel_id == "audio.transcript"
        assert window["audio.transcript"].wall_start_ns == base_wall + 100_000_000
        assert window["audio.transcript"].wall_end_ns == base_wall + 100_000_000
        assert window["vision.ocr"].channel_id == "vision.ocr"
        assert window["vision.ocr"].wall_start_ns == base_wall + 200_000_000
        assert window["vision.ocr"].wall_end_ns == base_wall + 200_000_000


def test_seal_span_flushes_overlapping_buffer_and_preserves_blobs_on_error(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "seal_safety") as store:
        axis = EvidenceAxis(store=store.evidence_axis, batch_window_ns=2_000_000_000)
        base_wall = 1_700_000_000_000_000_000

        # Buffer IMU spanning [0.0s, 1.38s] (exceeds 1.0s seal end, under 2.0s batch_window_ns).
        axis.ingest(
            StreamFrame.from_samples(
                stream_id="s1",
                channel_id="imu",
                mono_ns=0,
                wall_utc_ns=base_wall,
                media_type="sensor/imu",
                samples=np.full((10, 3), 1.0, dtype=np.float32),
                sample_rate_hz=10.0,
            )
        )
        axis.ingest(
            StreamFrame.from_samples(
                stream_id="s1",
                channel_id="imu",
                mono_ns=1_000_000_000,
                wall_utc_ns=base_wall + 1_000_000_000,
                media_type="sensor/imu",
                samples=np.full((5, 3), 2.0, dtype=np.float32),
                sample_rate_hz=10.0,
            )
        )
        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="cam0",
                mono_ns=500_000_000,
                wall_utc_ns=base_wall + 500_000_000,
                media_type="image/jpeg",
                payload=b"jpeg-bytes",
            )
        )

        # Pre-seed a conflicting span_id so the first write_span fails with IntegrityError.
        dup = axis.seal_span("s1", 0, 100_000_000, span_id="dup_span")
        assert dup.span_id == "dup_span"
        assert "imu" in axis.load_window("s1", 0, 100_000_000)
        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="cam0",
                mono_ns=600_000_000,
                wall_utc_ns=base_wall + 600_000_000,
                media_type="image/jpeg",
                payload=b"jpeg-bytes-2",
            )
        )
        with pytest.raises(sqlite3.IntegrityError):
            axis.seal_span("s1", 550_000_000, 1_000_000_000, span_id="dup_span")

        # Pending blob must NOT be dropped after write_span failure; retrying with fresh ID succeeds.
        retried = axis.seal_span("s1", 550_000_000, 1_000_000_000, span_id="fresh_span")
        assert len(retried.blob_ids) == 1

        # Multi-span rollup query returns rollups for all intersecting spans without overwriting.
        rollups = store.evidence_axis.load_rollups_for_window("s1", 0, 1_000_000_000)
        assert [r.span_id for r in rollups["imu"]] == ["dup_span", "fresh_span"]


def _gate_worker_blob_writes(
    store: LocalStore,
) -> tuple[threading.Event, threading.Event]:
    worker_entered = threading.Event()
    release_worker = threading.Event()
    orig_store_blob = store.evidence_axis.store_blob

    def gated_store_blob(
        payload: bytes,
        *,
        media_type: str,
        created_at_ns: int,
        retention_tier: RetentionTier = RetentionTier.HOT,
        parent_blob_id: str | None = None,
    ) -> StoredEvidenceBlob:
        if threading.current_thread().name == "sensemem-evidence-wal":
            worker_entered.set()
            assert release_worker.wait(timeout=5.0)
        return orig_store_blob(
            payload,
            media_type=media_type,
            created_at_ns=created_at_ns,
            retention_tier=retention_tier,
            parent_blob_id=parent_blob_id,
        )

    store.evidence_axis.store_blob = gated_store_blob  # type: ignore[method-assign]
    return worker_entered, release_worker


def _gate_worker_chunk_writes(
    store: LocalStore,
) -> tuple[threading.Event, threading.Event]:
    worker_entered = threading.Event()
    release_worker = threading.Event()
    orig_append = store.evidence_axis.append_sensor_chunks_batch

    def gated_append(
        chunks: Sequence[object],
        *,
        channels_meta: object = None,
    ) -> tuple[int, ...]:
        if threading.current_thread().name == "sensemem-evidence-wal":
            worker_entered.set()
            assert release_worker.wait(timeout=5.0)
        return orig_append(chunks, channels_meta=channels_meta)  # type: ignore[arg-type]

    store.evidence_axis.append_sensor_chunks_batch = gated_append  # type: ignore[method-assign]
    return worker_entered, release_worker


def test_evidence_axis_backpressure_policy_inference_and_channel_persistence(
    tmp_path: Path,
) -> None:
    with LocalStore(tmp_path / "policy_infer") as store:
        axis = EvidenceAxis(store=store.evidence_axis, allowed_lateness_ns=0)
        base_wall = 1_700_000_000_000_000_000

        axis.configure_channel_backpressure("s1", "custom.reject", "reject")
        with pytest.raises(ValidationError, match="backpressure policy"):
            axis.configure_channel_backpressure("s1", "bad", "unknown")  # type: ignore[arg-type]

        axis.ingest(
            StreamFrame.from_samples(
                stream_id="s1",
                channel_id="imu.main",
                mono_ns=0,
                wall_utc_ns=base_wall,
                media_type="sensor/imu",
                samples=np.ones((4, 3), dtype=np.float32),
                sample_rate_hz=50.0,
            )
        )
        axis.ingest(
            StreamFrame.from_samples(
                stream_id="s1",
                channel_id="gps.fix",
                mono_ns=10_000_000,
                wall_utc_ns=base_wall + 10_000_000,
                media_type="sensor/gps",
                samples=np.array([[37.7, -122.4]], dtype=np.float32),
                sample_rate_hz=1.0,
            )
        )
        for idx, (cid, mtype) in enumerate(
            (
                ("cam.jpg", "image/jpeg"),
                ("cam.h264", "video/h264"),
                ("cam.patch", "sensor/visual_patch"),
                ("mic.raw", "audio/wav"),
                ("ocr.txt", "text/plain"),
                ("custom.reject", "application/x-telemetry"),
            ),
            start=2,
        ):
            axis.ingest(
                StreamFrame(
                    stream_id="s1",
                    channel_id=cid,
                    mono_ns=idx * 10_000_000,
                    wall_utc_ns=base_wall + idx * 10_000_000,
                    media_type=mtype,
                    payload=f"p-{idx}".encode(),
                )
            )
        axis.close()

        with store._connections.read_transaction() as conn:
            rows = conn.execute(
                "SELECT channel_id, backpressure_policy FROM channels WHERE stream_id = ?",
                ("s1",),
            ).fetchall()
        policies = {str(r["channel_id"]): str(r["backpressure_policy"]) for r in rows}
        assert policies == {
            "imu.main": "drop_oldest",
            "gps.fix": "spill_wal",
            "cam.jpg": "drop_non_keyframe",
            "cam.h264": "drop_non_keyframe",
            "cam.patch": "drop_non_keyframe",
            "mic.raw": "spill_wal",
            "ocr.txt": "spill_wal",
            "custom.reject": "reject",
        }


def test_evidence_axis_backpressure_drop_oldest_for_imu(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "bp_drop_oldest") as store:
        entered, release = _gate_worker_chunk_writes(store)
        axis = EvidenceAxis(
            store=store.evidence_axis,
            allowed_lateness_ns=0,
            batch_window_ns=1_000_000,
            max_pending_writes=2,
        )
        base_wall = 1_700_000_000_000_000_000
        try:
            for idx in range(5):
                mono = idx * 10_000_000
                axis.ingest(
                    StreamFrame.from_samples(
                        stream_id="s1",
                        channel_id="imu0",
                        mono_ns=mono,
                        wall_utc_ns=base_wall + mono,
                        media_type="sensor/imu",
                        samples=np.full((2, 3), float(idx), dtype=np.float32),
                        sample_rate_hz=100.0,
                    )
                )
                if idx == 0:
                    assert entered.wait(timeout=2.0)

            stats = axis.backpressure_stats()
            assert stats["dropped_frames"] == 2
            assert stats["spilled_frames"] == 0
            assert stats["pending_writes"] == 3
        finally:
            release.set()

        span = axis.seal_span("s1", 0, 100_000_000, span_id="s_drop")
        assert span.span_id == "s_drop"
        win = axis.load_window("s1", 0, 100_000_000)
        vals = sorted({round(float(x), 1) for x in win["imu0"].samples_array()[:, 0]})
        # Chunk 0 was in-flight, chunks 1 & 2 were evicted, chunks 3 & 4 were kept.
        assert vals == [0.0, 3.0, 4.0]
        axis.close()


def test_evidence_axis_backpressure_drop_non_keyframe(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "bp_non_kf") as store:
        entered, release = _gate_worker_blob_writes(store)
        axis = EvidenceAxis(
            store=store.evidence_axis,
            allowed_lateness_ns=0,
            max_pending_writes=2,
        )
        base_wall = 1_700_000_000_000_000_000
        try:
            # Frame 0 blocks worker; queue holds [KF1, P1]; KF2 evicts P1; P2 is dropped incoming.
            frames: tuple[tuple[int, bytes, dict[str, object]], ...] = (
                (0, b"in-flight", {"keyframe": True}),
                (10_000_000, b"kf1", {"keyframe": True}),
                (20_000_000, b"p1", {"keyframe": False}),
                (30_000_000, b"kf2", {"is_keyframe": True}),
                (40_000_000, b"p2", {}),
            )
            for idx, (mono, payload, meta) in enumerate(frames):
                axis.ingest(
                    StreamFrame(
                        stream_id="s1",
                        channel_id="cam0",
                        mono_ns=mono,
                        wall_utc_ns=base_wall + mono,
                        media_type="image/jpeg",
                        payload=payload,
                        metadata=meta,
                    )
                )
                if idx == 0:
                    assert entered.wait(timeout=2.0)

            stats = axis.backpressure_stats()
            assert stats["dropped_frames"] == 2
            assert stats["spilled_frames"] == 0
        finally:
            release.set()

        span = axis.seal_span("s1", 0, 50_000_000, span_id="s_kf")
        kept_payloads = {store.evidence_axis.read_blob_bytes(bid) for bid in span.blob_ids}
        assert kept_payloads == {b"in-flight", b"kf1", b"kf2"}
        axis.close()


def test_evidence_axis_backpressure_spill_wal_and_reject(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "bp_spill_reject") as store:
        entered, release = _gate_worker_blob_writes(store)
        axis = EvidenceAxis(
            store=store.evidence_axis,
            allowed_lateness_ns=0,
            max_pending_writes=2,
        )
        axis.configure_channel_backpressure("s1", "alerts.reject", "reject")
        base_wall = 1_700_000_000_000_000_000
        try:
            for idx in range(4):
                mono = idx * 10_000_000
                axis.ingest(
                    StreamFrame(
                        stream_id="s1",
                        channel_id="gps.events",
                        mono_ns=mono,
                        wall_utc_ns=base_wall + mono,
                        media_type="sensor/gps",
                        payload=f"gps-{idx}".encode(),
                    )
                )
                if idx == 0:
                    assert entered.wait(timeout=2.0)

            stats = axis.backpressure_stats()
            assert stats["spilled_frames"] == 1
            assert stats["dropped_frames"] == 0

            # Refill queue to hit reject on alerts.reject.
            for idx in range(4, 6):
                mono = idx * 10_000_000
                axis.ingest(
                    StreamFrame(
                        stream_id="s1",
                        channel_id="alerts.reject",
                        mono_ns=mono,
                        wall_utc_ns=base_wall + mono,
                        media_type="text/plain",
                        payload=f"alert-{idx}".encode(),
                    )
                )
            with pytest.raises(StorageError) as exc_info:
                axis.ingest(
                    StreamFrame(
                        stream_id="s1",
                        channel_id="alerts.reject",
                        mono_ns=60_000_000,
                        wall_utc_ns=base_wall + 60_000_000,
                        media_type="text/plain",
                        payload=b"alert-overflow",
                    )
                )
            assert exc_info.value.reason == "capacity_exceeded"
            assert exc_info.value.stage == "admission"
            assert exc_info.value.retryable is True
        finally:
            release.set()

        span = axis.seal_span("s1", 0, 100_000_000, span_id="s_spill")
        assert len(span.blob_ids) == 6
        gps_links = [
            link
            for link in store.evidence_axis.load_span_blobs("s_spill")
            if link.channel_id == "gps.events"
        ]
        assert [link.mono_start_ns for link in gps_links] == [0, 10_000_000, 20_000_000, 30_000_000]
        axis.close()


def test_evidence_axis_async_wal_barriers_and_close(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "async_barriers") as store:
        entered, release = _gate_worker_blob_writes(store)
        axis = EvidenceAxis(
            store=store.evidence_axis,
            allowed_lateness_ns=0,
            max_pending_writes=16,
            async_wal=True,
        )
        base_wall = 1_700_000_000_000_000_000
        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="txt",
                mono_ns=1_000_000,
                wall_utc_ns=base_wall + 1_000_000,
                media_type="text/plain",
                payload=b"first",
            )
        )
        assert entered.wait(timeout=2.0)
        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="txt",
                mono_ns=2_000_000,
                wall_utc_ns=base_wall + 2_000_000,
                media_type="text/plain",
                payload=b"second",
            )
        )
        # clock_report() is synchronous in RAM even while WAL worker is blocked.
        assert axis.clock_report()["s1"].max_mono_ns == 2_000_000
        assert axis.backpressure_stats()["pending_writes"] == 2

        # Release worker slightly after raw_digest() enters to prove raw_digest() blocks to drain.
        timer = threading.Timer(0.05, release.set)
        timer.start()
        try:
            blob_count, chunk_count, digest = axis.raw_digest()
        finally:
            timer.cancel()
            release.set()
        assert blob_count == 2
        assert chunk_count == 0
        assert len(digest) == 64
        assert axis.backpressure_stats()["pending_writes"] == 0

        # Verify load_window() barrier drains pending async writes too.
        axis.ingest(
            StreamFrame(
                stream_id="s1",
                channel_id="txt",
                mono_ns=3_000_000,
                wall_utc_ns=base_wall + 3_000_000,
                media_type="text/plain",
                payload=b"third",
            )
        )
        seal_res = axis.seal_span("s1", 0, 5_000_000, span_id="span_barrier")
        assert len(seal_res.blob_ids) == 3
        loaded = axis.load_window("s1", 0, 5_000_000)
        assert len(loaded["txt"].blob_ids) == 3

        worker = axis._worker_thread
        axis.close()
        axis.close()  # Idempotent.
        assert worker is not None and not worker.is_alive()


def test_adaptive_span_cutter_visual_imu_and_max_window() -> None:
    cutter = AdaptiveSpanCutter(
        min_window_ns=2_000_000_000,
        max_window_ns=15_000_000_000,
        soft_cut_min_ns=5_000_000_000,
        visual_z_threshold=8.0,
    )
    base_wall = 1_700_000_000_000_000_000

    # 1) Surprise signal below min_window_ns does NOT cut; at/above min_window_ns DOES cut.
    for t_ns, signal_val in (
        (0, 0.0),
        (1_000_000_000, 9.5),
        (2_500_000_000, 6.0),
    ):
        cut = cutter.observe(
            StreamFrame(
                stream_id="s1",
                channel_id="cam0",
                mono_ns=t_ns,
                wall_utc_ns=base_wall + t_ns,
                media_type="image/jpeg",
                payload=b"img",
            ),
            surprise_signal=signal_val,
        )
        if t_ns < 2_000_000_000:
            assert cut is None
        else:
            assert cut == (0, 2_500_000_000)

    # 2) Visual patch z-score ignores global brightness flicker, cuts on localized patch spike.
    bg = np.arange(64, dtype=np.float32).reshape(8, 8) + 10.0
    flicker = bg * 2.0 + 25.0
    localized = flicker.copy()
    localized[3, 3] += 250.0

    assert (
        cutter.observe(
            StreamFrame.from_samples(
                stream_id="s2",
                channel_id="patch",
                mono_ns=0,
                wall_utc_ns=base_wall,
                media_type="sensor/visual_patch",
                samples=bg,
                sample_rate_hz=10.0,
            )
        )
        is None
    )
    assert (
        cutter.observe(
            StreamFrame.from_samples(
                stream_id="s2",
                channel_id="patch",
                mono_ns=3_000_000_000,
                wall_utc_ns=base_wall + 3_000_000_000,
                media_type="sensor/visual_patch",
                samples=flicker,
                sample_rate_hz=10.0,
            )
        )
        is None
    )
    z_cut = cutter.observe(
        StreamFrame.from_samples(
            stream_id="s2",
            channel_id="patch",
            mono_ns=4_000_000_000,
            wall_utc_ns=base_wall + 4_000_000_000,
            media_type="sensor/visual_patch",
            samples=localized,
            sample_rate_hz=10.0,
        )
    )
    assert z_cut is not None and z_cut[0] == 0 and z_cut[1] >= 4_000_000_000

    # 3) IMU activity mode change cuts at soft_cut_min_ns, but gyro_peak >= 2.5 suppresses cut.
    still = np.zeros((20, 6), dtype=np.float32)
    still[:, 2] = 9.81
    walking = np.zeros((20, 6), dtype=np.float32)
    t_arr = np.arange(20, dtype=np.float64) / 20.0
    walking[:, 0] = (0.5 * np.sin(2.0 * np.pi * 1.8 * t_arr)).astype(np.float32)
    walking[:, 2] = (9.81 + 0.8 * np.sin(2.0 * np.pi * 1.8 * t_arr)).astype(np.float32)
    walking[:, 3] = 0.2
    shake = walking.copy()
    shake[:, 3] = 3.0  # gyro_peak >= 2.5

    assert (
        cutter.observe(
            StreamFrame.from_samples(
                stream_id="s3",
                channel_id="imu",
                mono_ns=0,
                wall_utc_ns=base_wall,
                media_type="sensor/imu",
                samples=still,
                sample_rate_hz=20.0,
            )
        )
        is None
    )
    assert (
        cutter.observe(
            StreamFrame.from_samples(
                stream_id="s3",
                channel_id="imu",
                mono_ns=6_000_000_000,
                wall_utc_ns=base_wall + 6_000_000_000,
                media_type="sensor/imu",
                samples=shake,
                sample_rate_hz=20.0,
            )
        )
        is None
    )
    imu_cut = cutter.observe(
        StreamFrame.from_samples(
            stream_id="s3",
            channel_id="imu",
            mono_ns=7_000_000_000,
            wall_utc_ns=base_wall + 7_000_000_000,
            media_type="sensor/imu",
            samples=walking,
            sample_rate_hz=20.0,
        )
    )
    assert imu_cut is not None and imu_cut[0] == 0 and imu_cut[1] >= 7_000_000_000

    # 4) Steady state eventually cuts on max_window_ns.
    assert (
        cutter.observe(
            StreamFrame.from_samples(
                stream_id="s3",
                channel_id="imu",
                mono_ns=8_000_000_000,
                wall_utc_ns=base_wall + 8_000_000_000,
                media_type="sensor/imu",
                samples=walking,
                sample_rate_hz=20.0,
            )
        )
        is None
    )
    max_cut = cutter.observe(
        StreamFrame.from_samples(
            stream_id="s3",
            channel_id="imu",
            mono_ns=23_000_000_000,
            wall_utc_ns=base_wall + 23_000_000_000,
            media_type="sensor/imu",
            samples=walking,
            sample_rate_hz=20.0,
        )
    )
    assert max_cut is not None and max_cut[0] == 8_000_000_000 and max_cut[1] >= 23_000_000_000
