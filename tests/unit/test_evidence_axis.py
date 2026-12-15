"""Unit tests for Stage P1 EvidenceAxis: open MIME, dual-clock sensor packing, and WAL SIGKILL."""

from __future__ import annotations

import multiprocessing
import os
import signal
import sqlite3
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
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local import DataDirectoryInUseError, LocalStore
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.models.base import EmbedTask, ModelInput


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
