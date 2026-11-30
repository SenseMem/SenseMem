"""Unit tests for the zero-blocking LiveWindow ring buffer."""

from __future__ import annotations

import io
import wave
from datetime import datetime, timedelta, timezone

import av
import numpy as np

from sensemem.content import Blob
from sensemem.kernel.live_window import LiveWindow
from sensemem.stream_values import StreamChunk
from sensemem.types import EventLevel, RetentionTier, ZoomResolution

T0 = datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc)


def _synthetic_wav_bytes(*, duration_seconds: float = 0.5) -> bytes:
    buf = io.BytesIO()
    n_samples = int(16_000 * duration_seconds)
    samples = np.full(n_samples, 1000, dtype="<i2")
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(samples.tobytes())
    return buf.getvalue()


def _synthetic_mp4_bytes(*, fps: int = 5, duration_seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = 32
        vstream.height = 32
        vstream.pix_fmt = "yuv420p"
        for idx in range(int(fps * duration_seconds)):
            frame_arr = np.full((32, 32, 3), (idx * 40) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
    return buf.getvalue()


def test_live_window_append_snapshot_and_capacity_eviction() -> None:
    window = LiveWindow(max_chunks_per_stream=2, max_bytes_per_stream=100, max_streams=2)

    snap1 = window.append(
        StreamChunk(
            stream_id="cam-a",
            occurred_at=T0,
            occurred_end=T0 + timedelta(seconds=1),
            text="a" * 30,
        )
    )
    assert snap1.chunk_count == 1
    assert window.accumulated_bytes("cam-a") == 30

    window.append(
        StreamChunk(
            stream_id="cam-a",
            occurred_at=T0 + timedelta(seconds=1),
            occurred_end=T0 + timedelta(seconds=2),
            text="b" * 30,
        )
    )
    snap3 = window.append(
        StreamChunk(
            stream_id="cam-a",
            occurred_at=T0 + timedelta(seconds=2),
            occurred_end=T0 + timedelta(seconds=3),
            text="c" * 80,
        )
    )
    # Byte cap (100B) evicts both 30B chunks, leaving only the latest 80B chunk.
    assert snap3.chunk_count == 1
    assert snap3.recent_text == "c" * 80
    assert window.accumulated_bytes("cam-a") == 80

    # Adding two more streams evicts the LRU stream ("cam-a").
    window.append(
        StreamChunk(
            stream_id="cam-b",
            occurred_at=T0 + timedelta(seconds=3),
            occurred_end=T0 + timedelta(seconds=4),
            text="stream b",
        )
    )
    window.append(
        StreamChunk(
            stream_id="cam-c",
            occurred_at=T0 + timedelta(seconds=4),
            occurred_end=T0 + timedelta(seconds=5),
            text="stream c",
        )
    )
    assert window.snapshot("cam-a") == ()
    assert {snap.stream_id for snap in window.snapshot()} == {"cam-b", "cam-c"}


def test_live_window_browse_search_zoom_and_seal() -> None:
    window = LiveWindow()
    video_blob = Blob(_synthetic_mp4_bytes(), "video/mp4", "clip.mp4")
    audio_blob = Blob(_synthetic_wav_bytes(), "audio/wav", "clip.wav")

    snap = window.append(
        StreamChunk(
            stream_id="desk",
            occurred_at=T0,
            occurred_end=T0 + timedelta(seconds=2),
            text="Alice placed the blue mug on the desk",
            media=(video_blob, audio_blob),
            embedding=(1.0, 0.0, 0.0, 0.0),
        )
    )
    window.append(
        StreamChunk(
            stream_id="kitchen",
            occurred_at=T0 + timedelta(seconds=5),
            occurred_end=T0 + timedelta(seconds=7),
            text="Bob brewed espresso",
            embedding=(0.0, 1.0, 0.0, 0.0),
        )
    )

    entries = window.browse_live(
        start=T0,
        end=T0 + timedelta(seconds=3),
        stream_id="desk",
    )
    assert len(entries) == 1
    assert entries[0].id == snap.open_event_id
    assert entries[0].level is EventLevel.ATOMIC
    assert entries[0].is_live is True
    assert entries[0].retention_tier is RetentionTier.HOT

    hits = window.search_live("blue mug", (1.0, 0.0, 0.0, 0.0), limit=5)
    assert hits
    assert hits[0].id == snap.open_event_id
    assert hits[0].is_live is True

    zoom_clip = window.zoom_live(snap.open_event_id, resolution=ZoomResolution.CLIP)
    assert zoom_clip is not None
    assert zoom_clip.degraded is False
    assert any(
        isinstance(item, Blob) and item.media_type == "video/mp4" for item in zoom_clip.assets
    )
    assert "blue mug" in zoom_clip.transcript

    zoom_audio = window.zoom_live(snap.open_event_id, resolution=ZoomResolution.AUDIO)
    assert zoom_audio is not None
    assert any(
        isinstance(item, Blob) and item.media_type == "audio/wav" for item in zoom_audio.assets
    )

    sealed = window.seal_open_event("desk")
    assert sealed is not None
    sealed_id, sealed_chunks = sealed
    assert sealed_id == snap.open_event_id
    assert len(sealed_chunks) == 1
    assert window.snapshot("desk") == ()
    assert window.seal_open_event("desk") is None
