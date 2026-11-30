"""Unit tests for embedded PyAV media probing, GOP segmentation, and zoom extraction."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import av
import numpy as np
from PIL import Image

from sensemem.infrastructure.local.media_codec import (
    GopSegment,
    MediaProbe,
    extract_audio_wav,
    extract_sparse_keyframes,
    extract_zoom_media,
    inspect_media_keyframes,
    segment_video_by_gop,
)
from sensemem.types import ZoomResolution


def _write_synthetic_mp4(
    path: Path,
    *,
    fps: int = 10,
    duration_seconds: float = 2.0,
    gop_size: int = 5,
    with_audio: bool = True,
) -> Path:
    total_frames = round(fps * duration_seconds)
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = 64
        vstream.height = 48
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"g": str(gop_size), "keyint_min": str(gop_size)}

        astream = container.add_stream("aac", rate=16_000) if with_audio else None

        for idx in range(total_frames):
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            rgb[:, :, 0] = (idx * 25) % 255
            rgb[:, :, 1] = 120
            rgb[:, :, 2] = 200
            vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in vstream.encode(vframe):
                container.mux(pkt)

        if astream is not None:
            sample_rate = 16_000
            total_samples = round(sample_rate * duration_seconds)
            t = np.arange(total_samples, dtype=np.float32) / sample_rate
            tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).reshape(1, -1)
            chunk = 1024
            for offset in range(0, total_samples, chunk):
                aframe = av.AudioFrame.from_ndarray(
                    tone[:, offset : offset + chunk], format="fltp", layout="mono"
                )
                aframe.sample_rate = sample_rate
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)

        for pkt in vstream.encode():
            container.mux(pkt)
    return path


def _write_synthetic_wav(
    path: Path, *, duration_seconds: float = 1.0, freq_hz: float = 330.0
) -> Path:
    sample_rate = 16_000
    n_samples = round(sample_rate * duration_seconds)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    pcm = np.clip(np.sin(2.0 * np.pi * freq_hz * t) * 16_000.0, -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm.tobytes())
    return path


def test_inspect_media_keyframes_reports_video_audio_and_keyframes(tmp_path: Path) -> None:
    mp4 = _write_synthetic_mp4(tmp_path / "sample.mp4", duration_seconds=2.0, gop_size=5)
    probe = inspect_media_keyframes(mp4)
    assert isinstance(probe, MediaProbe)
    assert probe.has_video is True
    assert probe.has_audio is True
    assert probe.duration_ms >= 1500
    assert len(probe.keyframe_timestamps_ms) >= 2
    assert probe.keyframe_timestamps_ms[0] == 0

    wav = _write_synthetic_wav(tmp_path / "audio.wav", duration_seconds=1.0)
    audio_probe = inspect_media_keyframes(wav)
    assert audio_probe.has_video is False
    assert audio_probe.has_audio is True
    assert audio_probe.keyframe_timestamps_ms == ()
    assert 900 <= audio_probe.duration_ms <= 1100


def test_segment_video_by_gop_splits_path_and_bytes_into_decodable_mp4s(tmp_path: Path) -> None:
    mp4 = _write_synthetic_mp4(tmp_path / "multi_gop.mp4", duration_seconds=2.0, gop_size=5)
    segments = segment_video_by_gop(mp4, target_segment_ms=600)
    assert len(segments) >= 2
    for segment in segments:
        assert isinstance(segment, GopSegment)
        assert segment.media_type == "video/mp4"
        assert segment.keyframe_count >= 1
        assert segment.end_ms >= segment.start_ms
        with av.open(io.BytesIO(segment.data), mode="r") as container:
            assert container.streams.video
            decoded = next(container.decode(video=0), None)
            assert decoded is not None

    by_bytes = segment_video_by_gop(mp4.read_bytes(), target_segment_ms=600)
    assert len(by_bytes) == len(segments)


def test_extract_zoom_media_supports_clip_audio_and_high_fps_frames(tmp_path: Path) -> None:
    mp4 = _write_synthetic_mp4(tmp_path / "zoom.mp4", duration_seconds=2.0, gop_size=5)

    clips = extract_zoom_media(mp4, start_ms=200, end_ms=1_200, resolution=ZoomResolution.CLIP)
    assert len(clips) == 1
    assert clips[0].media_type == "video/mp4"
    with av.open(io.BytesIO(clips[0].data), mode="r") as container:
        assert container.streams.video

    audio_blobs = extract_zoom_media(
        mp4, start_ms=250, end_ms=1_250, resolution=ZoomResolution.AUDIO
    )
    assert len(audio_blobs) == 1
    assert audio_blobs[0].media_type == "audio/wav"
    with wave.open(io.BytesIO(audio_blobs[0].data), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 16_000
        assert reader.getnframes() > 0

    frames = extract_zoom_media(
        mp4,
        start_ms=0,
        end_ms=1_500,
        resolution=ZoomResolution.HIGH_FPS_FRAMES,
        fps=4.0,
        max_frames=3,
    )
    assert 1 <= len(frames) <= 3
    for frame in frames:
        assert frame.media_type == "image/jpeg"
        with Image.open(io.BytesIO(frame.data)) as opened:
            assert opened.size == (64, 48)


def test_extract_sparse_keyframes_and_audio_wav(tmp_path: Path) -> None:
    mp4 = _write_synthetic_mp4(tmp_path / "sparse.mp4", duration_seconds=2.0, gop_size=5)
    keyframes = extract_sparse_keyframes(mp4, max_frames=2)
    assert 1 <= len(keyframes) <= 2
    for blob in keyframes:
        assert blob.media_type == "image/jpeg"
        with Image.open(io.BytesIO(blob.data)) as opened:
            assert opened.width > 0 and opened.height > 0

    wav_blob = extract_audio_wav(mp4)
    assert wav_blob is not None
    assert wav_blob.media_type == "audio/wav"
