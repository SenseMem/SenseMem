"""Embedded PyAV media probing, GOP segmentation, and multi-resolution extraction."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

import numpy as np

from sensemem._validation import positive_int
from sensemem.content import Blob
from sensemem.types import ZoomResolution

if TYPE_CHECKING:
    from av.audio.resampler import AudioResampler
    from av.audio.stream import AudioStream
    from av.container import InputContainer, OutputContainer
    from av.packet import Packet
    from av.stream import Stream
    from av.video.frame import VideoFrame
    from av.video.stream import VideoStream

_StreamT = TypeVar("_StreamT", bound="Stream")
_ASR_SAMPLE_RATE = 16_000
_MP4_REMUX_VIDEO_CODECS = frozenset({"h264", "hevc", "mpeg4", "mpeg2video", "mpeg1video", "av1"})
_MP4_REMUX_AUDIO_CODECS = frozenset({"aac", "mp3", "ac3", "eac3", "alac", "flac"})
_FRAME_TIMESTAMP_RE = re.compile(r"_t(\d+)ms_(?:f|kf_)\d+\.jpe?g\Z", re.IGNORECASE)


def parse_frame_timestamp_ms(name: str | None) -> int | None:
    """Extract the embedded millisecond PTS anchor from a sampled frame filename, if present."""
    if not name:
        return None
    match = _FRAME_TIMESTAMP_RE.search(name)
    return int(match.group(1)) if match is not None else None


@dataclass(frozen=True, slots=True)
class MediaProbe:
    """Container duration, stream presence, and video keyframe offsets in milliseconds."""

    duration_ms: int
    keyframe_timestamps_ms: tuple[int, ...]
    has_video: bool
    has_audio: bool


@dataclass(frozen=True, slots=True)
class GopSegment:
    """Standalone GOP-aligned MP4 segment buffer produced by lossless remuxing."""

    data: bytes = field(repr=False)
    start_ms: int
    end_ms: int
    keyframe_count: int
    media_type: str = "video/mp4"


def inspect_media_keyframes(path: Path) -> MediaProbe:
    """Inspect container streams, total duration, and video keyframe timestamps."""
    import av

    with av.open(str(path), "r") as container:
        has_video = bool(container.streams.video)
        has_audio = bool(container.streams.audio)
        keyframes: list[int] = []
        fallback_end_ms = 0
        primary: Stream | None = None
        if has_video:
            video_stream = container.streams.video[0]
            primary = video_stream
            keyframes, fallback_end_ms = _scan_keyframes(container, video_stream)
        elif has_audio:
            audio_stream = container.streams.audio[0]
            primary = audio_stream
            if _stream_duration_ms(audio_stream) is None and container.duration is None:
                fallback_end_ms = _scan_packet_end_ms(container, audio_stream)
        duration_ms = _container_duration_ms(container, primary, fallback_end_ms)
    return MediaProbe(
        duration_ms=duration_ms,
        keyframe_timestamps_ms=tuple(keyframes),
        has_video=has_video,
        has_audio=has_audio,
    )


def probe_video_metadata(path: Path) -> tuple[int | None, str | None]:
    """Return ``(duration_ms, keyframe_index_json)`` for a media file, or ``(None, None)``."""
    import av

    try:
        probe = inspect_media_keyframes(path)
    except (av.FFmpegError, OSError, ValueError):
        return None, None
    duration_ms = probe.duration_ms if probe.duration_ms > 0 else None
    keyframe_index_json = (
        json.dumps(list(probe.keyframe_timestamps_ms), separators=(",", ":"))
        if probe.keyframe_timestamps_ms
        else None
    )
    return duration_ms, keyframe_index_json


def _parse_keyframe_index_ms(keyframe_index_json: str | None) -> tuple[int, ...]:
    if not keyframe_index_json:
        return ()
    try:
        decoded: object = json.loads(keyframe_index_json)
    except ValueError:
        return ()
    raw_items: object
    if isinstance(decoded, list):
        raw_items = decoded
    elif isinstance(decoded, dict):
        raw_items = decoded.get("keyframes_ms") or decoded.get("keyframes")
    else:
        return ()
    if not isinstance(raw_items, list):
        return ()
    values = sorted(
        {
            int(item)
            for item in raw_items
            if not isinstance(item, bool) and isinstance(item, int | float) and item >= 0
        }
    )
    return tuple(values)


def segment_video_by_gop(
    source: Path | bytes,
    *,
    target_segment_ms: int = 10_000,
) -> tuple[GopSegment, ...]:
    """Split video at IDR/keyframe boundaries into standalone MP4 byte buffers."""
    import av

    target_ms = positive_int(target_segment_ms, "target_segment_ms")
    target = _open_source_arg(source)
    with av.open(target, "r") as container:
        if not container.streams.video:
            return ()
        v_in = container.streams.video[0]
        a_in = container.streams.audio[0] if container.streams.audio else None
        v_pkts, a_pkts = _collect_packets(container, v_in, a_in)
        if not v_pkts:
            return ()
        v_base = _stream_origin_sec(v_in, v_pkts[0])
        a_base = v_base if a_in is None else _stream_origin_sec(a_in, a_pkts[0] if a_pkts else None)
        ranges = _partition_gop_ranges(v_pkts, v_base, target_ms)
        return tuple(
            _build_gop_segment(
                v_in=v_in,
                a_in=a_in,
                v_pkts=v_pkts[start_idx:end_idx],
                a_pkts=a_pkts,
                v_base=v_base,
                a_base=a_base,
                start_ms=seg_start_ms,
                end_ms=seg_end_ms,
                is_last=(index == len(ranges) - 1),
            )
            for index, (start_idx, end_idx, seg_start_ms, seg_end_ms) in enumerate(ranges)
        )


def extract_zoom_media(
    path: Path,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    resolution: ZoomResolution,
    fps: float = 2.0,
    max_frames: int = 16,
    keyframe_index_json: str | None = None,
) -> tuple[Blob, ...]:
    """Extract clip, 16kHz mono WAV audio, or high-FPS JPEG frames for a time slice."""
    if resolution is ZoomResolution.CLIP:
        return _extract_clip_mp4(
            path,
            start_ms=start_ms,
            end_ms=end_ms,
            keyframe_index_json=keyframe_index_json,
        )
    if resolution is ZoomResolution.AUDIO:
        audio_blob = _extract_audio_wav_slice(path, start_ms=start_ms, end_ms=end_ms)
        return () if audio_blob is None else (audio_blob,)
    return _extract_high_fps_frames(
        path,
        start_ms=start_ms,
        end_ms=end_ms,
        fps=fps,
        max_frames=max_frames,
        keyframe_index_json=keyframe_index_json,
    )


def extract_sparse_keyframes(path: Path, *, max_frames: int = 4) -> tuple[Blob, ...]:
    """Sample up to max_frames representative JPEG keyframes for Warm tier proxies."""
    import av

    frame_limit = positive_int(max_frames, "max_frames")
    with av.open(str(path), "r") as container:
        if not container.streams.video:
            return ()
        video_stream = container.streams.video[0]
        keyframe_count = sum(
            1
            for packet in container.demux(video_stream)
            if packet.is_keyframe and (packet.pts is not None or packet.dts is not None)
        )
    if keyframe_count == 0:
        return ()
    frames = _decode_sampled_frames(
        path,
        max_frames=frame_limit,
        keyframes_only=keyframe_count >= frame_limit,
    )
    return tuple(
        _encode_jpeg_blob(image, name=f"{path.stem}_t{ts_ms}ms_kf_{idx}.jpg")
        for idx, (ts_ms, image) in enumerate(frames)
    )


def extract_audio_wav(path: Path) -> Blob | None:
    """Extract the full audio track as 16kHz mono PCM WAV, or None if no audio exists."""
    return _extract_audio_wav_slice(path, start_ms=None, end_ms=None)


def try_extract_sparse_keyframes(path: Path, *, max_frames: int = 4) -> tuple[Blob, ...]:
    """Best-effort sparse keyframe extraction; returns () for unreadable/synthetic video bytes."""
    import av

    try:
        return extract_sparse_keyframes(path, max_frames=max_frames)
    except (av.FFmpegError, OSError, ValueError):
        return ()


def try_extract_audio_wav(path: Path) -> Blob | None:
    """Best-effort 16kHz mono WAV extraction; returns None for unreadable/audio-less media."""
    import av

    try:
        return extract_audio_wav(path)
    except (av.FFmpegError, OSError, ValueError):
        return None


def _open_source_arg(source: Path | bytes) -> str | BytesIO:
    return BytesIO(source) if isinstance(source, bytes) else str(source)


def _scan_keyframes(container: InputContainer, stream: VideoStream) -> tuple[list[int], int]:
    base_sec = _stream_base_seconds(stream)
    keyframes: list[int] = []
    max_end_ms = 0
    for packet in container.demux(stream):
        if packet.pts is None and packet.dts is None:
            continue
        rel_sec = _packet_rel_seconds(packet, base_sec)
        ts_ms = round(rel_sec * 1000.0)
        if packet.is_keyframe and (not keyframes or keyframes[-1] != ts_ms):
            keyframes.append(ts_ms)
        dur_sec = _packet_duration_seconds(packet)
        max_end_ms = max(max_end_ms, round((rel_sec + dur_sec) * 1000.0))
    return keyframes, max_end_ms


def _scan_packet_end_ms(container: InputContainer, stream: Stream) -> int:
    base_sec = _stream_base_seconds(stream)
    max_end_ms = 0
    for packet in container.demux(stream):
        if packet.pts is None and packet.dts is None:
            continue
        rel_sec = _packet_rel_seconds(packet, base_sec)
        dur_sec = _packet_duration_seconds(packet)
        max_end_ms = max(max_end_ms, round((rel_sec + dur_sec) * 1000.0))
    return max_end_ms


def _stream_duration_ms(stream: Stream) -> int | None:
    if stream.duration is not None and stream.time_base is not None:
        duration_sec = float(stream.duration * stream.time_base)
        if math.isfinite(duration_sec) and duration_sec > 0:
            return round(duration_sec * 1000.0)
    return None


def _container_duration_ms(
    container: InputContainer,
    primary: Stream | None,
    fallback_end_ms: int,
) -> int:
    import av

    if primary is not None:
        stream_ms = _stream_duration_ms(primary)
        if stream_ms is not None:
            return max(stream_ms, fallback_end_ms)
    if container.duration is not None:
        duration_sec = float(container.duration / av.time_base)
        if math.isfinite(duration_sec) and duration_sec > 0:
            return max(round(duration_sec * 1000.0), fallback_end_ms)
    return max(0, fallback_end_ms)


def _stream_base_seconds(stream: Stream) -> float:
    if stream.start_time is not None and stream.time_base is not None:
        return float(stream.start_time * stream.time_base)
    return 0.0


def _stream_origin_sec(stream: Stream, first_packet: Packet[_StreamT] | None) -> float:
    if stream.start_time is not None and stream.time_base is not None:
        return float(stream.start_time * stream.time_base)
    if first_packet is not None:
        ts = first_packet.pts if first_packet.pts is not None else first_packet.dts
        if ts is not None and first_packet.time_base is not None:
            return float(ts * first_packet.time_base)
    return 0.0


def _packet_abs_seconds(packet: Packet[_StreamT]) -> float:
    ts = packet.pts if packet.pts is not None else packet.dts
    if ts is None or packet.time_base is None:
        return 0.0
    return float(ts * packet.time_base)


def _packet_rel_seconds(packet: Packet[_StreamT], base_sec: float) -> float:
    return max(0.0, _packet_abs_seconds(packet) - base_sec)


def _packet_duration_seconds(packet: Packet[_StreamT]) -> float:
    if packet.duration is not None and packet.duration > 0 and packet.time_base is not None:
        return float(packet.duration * packet.time_base)
    return 0.0


def _collect_packets(
    container: InputContainer,
    v_in: VideoStream,
    a_in: AudioStream | None,
    *,
    stop_after_abs_sec: float | None = None,
) -> tuple[list[Packet[VideoStream]], list[Packet[AudioStream]]]:
    v_pkts: list[Packet[VideoStream]] = []
    a_pkts: list[Packet[AudioStream]] = []
    streams: tuple[Stream, ...] = (v_in, a_in) if a_in is not None else (v_in,)
    v_done = False
    a_done = a_in is None
    for packet in container.demux(*streams):
        if packet.pts is None and packet.dts is None:
            continue
        abs_sec = _packet_abs_seconds(packet)
        if packet.stream.index == v_in.index:
            if stop_after_abs_sec is not None and abs_sec > stop_after_abs_sec and v_pkts:
                v_done = True
            else:
                v_pkts.append(cast("Packet[VideoStream]", packet))
        elif a_in is not None and packet.stream.index == a_in.index:
            if stop_after_abs_sec is not None and abs_sec > stop_after_abs_sec and a_pkts:
                a_done = True
            else:
                a_pkts.append(cast("Packet[AudioStream]", packet))
        if v_done and a_done:
            break
    return v_pkts, a_pkts


def _partition_gop_ranges(
    v_pkts: list[Packet[VideoStream]],
    v_base: float,
    target_ms: int,
) -> list[tuple[int, int, int, int]]:
    ranges: list[tuple[int, int, int, int]] = []
    seg_start_idx = 0
    seg_start_ms = round(_packet_rel_seconds(v_pkts[0], v_base) * 1000.0)
    for idx in range(1, len(v_pkts)):
        packet = v_pkts[idx]
        if not packet.is_keyframe:
            continue
        kf_ms = round(_packet_rel_seconds(packet, v_base) * 1000.0)
        if kf_ms - seg_start_ms >= target_ms:
            ranges.append((seg_start_idx, idx, seg_start_ms, kf_ms))
            seg_start_idx = idx
            seg_start_ms = kf_ms
    last_end_ms = max(
        round((_packet_rel_seconds(pkt, v_base) + _packet_duration_seconds(pkt)) * 1000.0)
        for pkt in v_pkts[seg_start_idx:]
    )
    ranges.append((seg_start_idx, len(v_pkts), seg_start_ms, max(seg_start_ms, last_end_ms)))
    return ranges


def _slice_audio_packets(
    a_pkts: list[Packet[AudioStream]],
    a_base: float,
    start_ms: int,
    end_ms: int,
    *,
    is_last: bool,
) -> list[Packet[AudioStream]]:
    start_sec = start_ms / 1000.0
    end_sec = end_ms / 1000.0
    selected: list[Packet[AudioStream]] = []
    for packet in a_pkts:
        rel_sec = _packet_rel_seconds(packet, a_base)
        if rel_sec < start_sec - 1e-6:
            continue
        if not is_last and rel_sec >= end_sec - 1e-6:
            continue
        selected.append(packet)
    return selected


def _build_gop_segment(
    *,
    v_in: VideoStream,
    a_in: AudioStream | None,
    v_pkts: list[Packet[VideoStream]],
    a_pkts: list[Packet[AudioStream]],
    v_base: float,
    a_base: float,
    start_ms: int,
    end_ms: int,
    is_last: bool,
) -> GopSegment:
    seg_audio = _slice_audio_packets(a_pkts, a_base, start_ms, end_ms, is_last=is_last)
    offset_sec = v_base + start_ms / 1000.0
    audio_offset_sec = a_base + start_ms / 1000.0
    data = _mux_packets_to_mp4(
        v_in=v_in,
        a_in=a_in,
        v_pkts=v_pkts,
        a_pkts=seg_audio,
        v_offset_sec=offset_sec,
        a_offset_sec=audio_offset_sec,
    )
    kf_count = sum(1 for packet in v_pkts if packet.is_keyframe)
    return GopSegment(
        data=data,
        start_ms=start_ms,
        end_ms=end_ms,
        keyframe_count=kf_count,
    )


def _mux_packets_to_mp4(
    *,
    v_in: VideoStream,
    a_in: AudioStream | None,
    v_pkts: list[Packet[VideoStream]],
    a_pkts: list[Packet[AudioStream]],
    v_offset_sec: float,
    a_offset_sec: float,
) -> bytes:
    import av

    video_codec = v_in.codec_context.name
    if video_codec not in _MP4_REMUX_VIDEO_CODECS:
        return _transcode_video_packets_to_mp4(v_in, a_in, v_pkts, a_pkts, v_offset_sec)
    encoded = BytesIO()
    with av.open(encoded, "w", format="mp4") as dst:
        v_out = dst.add_stream_from_template(v_in)
        audio_state = _prepare_mp4_audio_output(dst, a_in) if a_in is not None and a_pkts else None
        _mux_shifted_packets(dst, v_out, v_pkts, v_offset_sec)
        if audio_state is not None:
            a_out, resampler = audio_state
            if resampler is None:
                _mux_shifted_packets(dst, a_out, a_pkts, a_offset_sec)
            else:
                _transcode_audio_packets(dst, a_out, resampler, a_pkts, a_offset_sec)
    return encoded.getvalue()


def _prepare_mp4_audio_output(
    dst: OutputContainer,
    a_in: AudioStream,
) -> tuple[AudioStream, AudioResampler | None]:
    import av

    if a_in.codec_context.name in _MP4_REMUX_AUDIO_CODECS:
        return dst.add_stream_from_template(a_in), None
    sample_rate = a_in.rate or _ASR_SAMPLE_RATE
    a_out = dst.add_stream("aac", rate=sample_rate, layout=a_in.layout)
    resampler = av.AudioResampler(format="fltp", layout=a_out.layout, rate=sample_rate)
    return a_out, resampler


def _mux_shifted_packets(
    dst: OutputContainer,
    out_stream: _StreamT,
    packets: Sequence[Packet[_StreamT]],
    offset_sec: float,
) -> None:
    last_dts: int | None = None
    for packet in packets:
        in_tb = packet.time_base
        if in_tb is None:
            continue
        offset_ticks = round(offset_sec / float(in_tb))
        pts = None if packet.pts is None else packet.pts - offset_ticks
        dts = None if packet.dts is None else packet.dts - offset_ticks
        if last_dts is None and dts is not None and dts < 0:
            shift = -dts
            dts += shift
            if pts is not None:
                pts += shift
        if dts is not None and last_dts is not None and dts <= last_dts:
            shift = (last_dts + 1) - dts
            dts += shift
            if pts is not None:
                pts += shift
        if dts is not None:
            last_dts = dts
        packet.pts = pts
        packet.dts = dts
        packet.stream = out_stream
        packet.time_base = in_tb
        dst.mux(packet)


def _transcode_audio_packets(
    dst: OutputContainer,
    a_out: AudioStream,
    resampler: AudioResampler,
    packets: list[Packet[AudioStream]],
    offset_sec: float,
) -> None:
    sample_rate = a_out.rate or _ASR_SAMPLE_RATE
    next_pts = 0
    for packet in packets:
        for audio_frame in packet.decode():
            if audio_frame.time is not None and audio_frame.time < offset_sec - 1e-3:
                continue
            for chunk in resampler.resample(audio_frame):
                chunk.pts = next_pts
                chunk.time_base = Fraction(1, sample_rate)
                next_pts += chunk.samples
                for out_pkt in a_out.encode(chunk):
                    dst.mux(out_pkt)
    for chunk in resampler.resample(None):
        chunk.pts = next_pts
        chunk.time_base = Fraction(1, sample_rate)
        next_pts += chunk.samples
        for out_pkt in a_out.encode(chunk):
            dst.mux(out_pkt)
    for out_pkt in a_out.encode(None):
        dst.mux(out_pkt)


def _transcode_video_packets_to_mp4(
    v_in: VideoStream,
    a_in: AudioStream | None,
    v_pkts: list[Packet[VideoStream]],
    a_pkts: list[Packet[AudioStream]],
    offset_sec: float,
) -> bytes:
    import av

    encoded = BytesIO()
    with av.open(encoded, "w", format="mp4") as dst:
        rate = v_in.average_rate or v_in.guessed_rate or Fraction(30, 1)
        v_out = dst.add_stream("mpeg4", rate=rate)
        v_out.width = v_in.width
        v_out.height = v_in.height
        v_out.pix_fmt = "yuv420p"
        audio_state = _prepare_mp4_audio_output(dst, a_in) if a_in is not None and a_pkts else None
        _encode_decoded_video(dst, v_out, v_pkts, offset_sec)
        if audio_state is not None:
            a_out, resampler = audio_state
            if resampler is None:
                _mux_shifted_packets(dst, a_out, a_pkts, offset_sec)
            else:
                _transcode_audio_packets(dst, a_out, resampler, a_pkts, offset_sec)
    return encoded.getvalue()


def _encode_decoded_video(
    dst: OutputContainer,
    v_out: VideoStream,
    v_pkts: list[Packet[VideoStream]],
    offset_sec: float,
) -> None:
    tb = Fraction(1, 10_000)
    v_out.time_base = tb
    for packet in v_pkts:
        for video_frame in packet.decode():
            rel_sec = max(0.0, (video_frame.time or 0.0) - offset_sec)
            video_frame.pts = round(rel_sec * 10_000)
            video_frame.time_base = tb
            for out_pkt in v_out.encode(video_frame):
                dst.mux(out_pkt)
    for out_pkt in v_out.encode(None):
        dst.mux(out_pkt)


def _target_keyframe_ms(
    start_ms: int | None,
    keyframe_index_json: str | None,
) -> int | None:
    if start_ms is None or start_ms <= 0:
        return None
    keyframes_ms = _parse_keyframe_index_ms(keyframe_index_json)
    if not keyframes_ms:
        return start_ms
    prior = [kf for kf in keyframes_ms if kf <= start_ms]
    return prior[-1] if prior else 0


def _extract_clip_mp4(
    path: Path,
    *,
    start_ms: int | None,
    end_ms: int | None,
    keyframe_index_json: str | None = None,
) -> tuple[Blob, ...]:
    import av

    with av.open(str(path), "r") as container:
        if not container.streams.video:
            return _extract_audio_only_mp4(container, path, start_ms=start_ms, end_ms=end_ms)
        v_in = container.streams.video[0]
        a_in = container.streams.audio[0] if container.streams.audio else None
        base_hint = _stream_base_seconds(v_in)
        seek_ms = _target_keyframe_ms(start_ms, keyframe_index_json)
        stop_abs_sec = None if end_ms is None else base_hint + (end_ms / 1000.0) + 0.5
        seeked = False
        if seek_ms is not None and seek_ms > 0:
            container.seek(
                round((base_hint + seek_ms / 1000.0) * av.time_base),
                backward=True,
                any_frame=False,
            )
            seeked = True
        v_pkts, a_pkts = _collect_packets(
            container,
            v_in,
            a_in,
            stop_after_abs_sec=stop_abs_sec,
        )
        if seeked and (
            not v_pkts
            or (
                start_ms is not None
                and _packet_rel_seconds(v_pkts[0], base_hint) * 1000.0 > start_ms + 1.0
            )
        ):
            container.seek(0, backward=True, any_frame=False)
            seeked = False
            v_pkts, a_pkts = _collect_packets(
                container,
                v_in,
                a_in,
                stop_after_abs_sec=stop_abs_sec,
            )
        if not v_pkts:
            return ()
        v_base = base_hint if seeked else _stream_origin_sec(v_in, v_pkts[0])
        a_base = (
            v_base
            if a_in is None
            else (
                _stream_base_seconds(a_in)
                if seeked
                else _stream_origin_sec(a_in, a_pkts[0] if a_pkts else None)
            )
        )
        slice_v, clip_start_ms = _slice_video_for_clip(v_pkts, v_base, start_ms, end_ms)
        if not slice_v:
            return ()
        slice_a = _slice_audio_for_clip(a_pkts, a_base, clip_start_ms, end_ms)
        data = _mux_packets_to_mp4(
            v_in=v_in,
            a_in=a_in,
            v_pkts=slice_v,
            a_pkts=slice_a,
            v_offset_sec=v_base + clip_start_ms / 1000.0,
            a_offset_sec=a_base + clip_start_ms / 1000.0,
        )
    return (Blob(data=data, media_type="video/mp4", name=f"{path.stem}_clip.mp4"),)


def _extract_audio_only_mp4(
    container: InputContainer,
    path: Path,
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[Blob, ...]:
    import av

    if not container.streams.audio:
        return ()
    a_in = container.streams.audio[0]
    a_pkts = [p for p in container.demux(a_in) if p.pts is not None or p.dts is not None]
    if not a_pkts:
        return ()
    a_base = _stream_origin_sec(a_in, a_pkts[0])
    clip_start_ms = 0 if start_ms is None else start_ms
    slice_a = _slice_audio_for_clip(a_pkts, a_base, clip_start_ms, end_ms)
    if not slice_a:
        return ()
    encoded = BytesIO()
    with av.open(encoded, "w", format="mp4") as dst:
        a_out, resampler = _prepare_mp4_audio_output(dst, a_in)
        offset_sec = a_base + clip_start_ms / 1000.0
        if resampler is None:
            _mux_shifted_packets(dst, a_out, slice_a, offset_sec)
        else:
            _transcode_audio_packets(dst, a_out, resampler, slice_a, offset_sec)
    return (Blob(data=encoded.getvalue(), media_type="audio/mp4", name=f"{path.stem}_clip.mp4"),)


def _slice_video_for_clip(
    v_pkts: list[Packet[VideoStream]],
    v_base: float,
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[list[Packet[VideoStream]], int]:
    start_sec = 0.0 if start_ms is None else start_ms / 1000.0
    end_sec = None if end_ms is None else end_ms / 1000.0
    start_idx = 0
    for idx, packet in enumerate(v_pkts):
        rel_sec = _packet_rel_seconds(packet, v_base)
        if packet.is_keyframe and rel_sec <= start_sec + 1e-6:
            start_idx = idx
    clip_start_ms = round(_packet_rel_seconds(v_pkts[start_idx], v_base) * 1000.0)
    selected: list[Packet[VideoStream]] = []
    for packet in v_pkts[start_idx:]:
        rel_sec = _packet_rel_seconds(packet, v_base)
        if end_sec is not None and rel_sec >= end_sec - 1e-6 and selected:
            break
        selected.append(packet)
    return selected, clip_start_ms


def _slice_audio_for_clip(
    a_pkts: list[Packet[AudioStream]],
    a_base: float,
    start_ms: int,
    end_ms: int | None,
) -> list[Packet[AudioStream]]:
    start_sec = start_ms / 1000.0
    end_sec = None if end_ms is None else end_ms / 1000.0
    selected: list[Packet[AudioStream]] = []
    for packet in a_pkts:
        rel_sec = _packet_rel_seconds(packet, a_base)
        if rel_sec < start_sec - 1e-6:
            continue
        if end_sec is not None and rel_sec >= end_sec - 1e-6:
            continue
        selected.append(packet)
    return selected


def _extract_audio_wav_slice(
    path: Path,
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> Blob | None:
    import av

    with av.open(str(path), "r") as container:
        if not container.streams.audio:
            return None
        pcm = _decode_mono_16k_s16(container, container.streams.audio[0])
    if pcm.size == 0:
        return None
    start_idx = (
        0 if start_ms is None else min(pcm.size, round((start_ms / 1000.0) * _ASR_SAMPLE_RATE))
    )
    end_idx = (
        pcm.size if end_ms is None else min(pcm.size, round((end_ms / 1000.0) * _ASR_SAMPLE_RATE))
    )
    sliced = pcm[start_idx:end_idx]
    if sliced.size == 0:
        return None
    encoded = BytesIO()
    with av.open(encoded, "w", format="wav") as target:
        out_stream = target.add_stream("pcm_s16le", rate=_ASR_SAMPLE_RATE, layout="mono")
        frame = av.AudioFrame.from_ndarray(sliced.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = _ASR_SAMPLE_RATE
        frame.pts = 0
        for packet in out_stream.encode(frame):
            target.mux(packet)
        for packet in out_stream.encode(None):
            target.mux(packet)
    return Blob(data=encoded.getvalue(), media_type="audio/wav", name=f"{path.stem}.wav")


def _decode_mono_16k_s16(
    container: InputContainer, stream: AudioStream
) -> np.ndarray[tuple[int], np.dtype[np.int16]]:
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=_ASR_SAMPLE_RATE)
    chunks: list[np.ndarray[tuple[int], np.dtype[np.int16]]] = []
    for frame in chain(container.decode(stream), (None,)):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray().reshape(-1).astype(np.int16, copy=False)
            if arr.size:
                chunks.append(arr)
    if not chunks:
        return np.empty(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16, copy=False)


def _extract_high_fps_frames(
    path: Path,
    *,
    start_ms: int | None,
    end_ms: int | None,
    fps: float,
    max_frames: int,
    keyframe_index_json: str | None = None,
) -> tuple[Blob, ...]:
    import av

    win_start = 0.0 if start_ms is None else start_ms / 1000.0
    win_end = None if end_ms is None else end_ms / 1000.0
    seek_ms = _target_keyframe_ms(start_ms, keyframe_index_json)
    with av.open(str(path), "r") as container:
        if not container.streams.video:
            return ()
        stream = container.streams.video[0]
        base_sec = _stream_base_seconds(stream)
        if seek_ms is not None and seek_ms > 0:
            container.seek(
                round((base_sec + seek_ms / 1000.0) * av.time_base),
                backward=True,
                any_frame=False,
            )
        elif win_start > 0.0:
            container.seek(round((base_sec + win_start) * av.time_base))
        return _sample_decoded_window(
            container,
            stream,
            stem=path.stem,
            base_sec=base_sec,
            win_start=win_start,
            win_end=win_end,
            fps=fps,
            max_frames=max_frames,
        )


def _sample_decoded_window(
    container: InputContainer,
    stream: VideoStream,
    *,
    stem: str,
    base_sec: float,
    win_start: float,
    win_end: float | None,
    fps: float,
    max_frames: int,
) -> tuple[Blob, ...]:
    step = 1.0 / fps
    next_target = win_start
    sampled: list[Blob] = []
    fallback_blob: Blob | None = None
    for index, frame in enumerate(container.decode(stream)):
        rel_sec = _frame_rel_seconds(frame, stream, base_sec, index)
        if rel_sec < win_start - 1e-6:
            continue
        if win_end is not None and rel_sec > win_end + 1e-6:
            break
        ts_ms = round(rel_sec * 1000.0)
        if fallback_blob is None:
            fallback_blob = _encode_video_frame_jpeg(frame, name=f"{stem}_t{ts_ms}ms_f0.jpg")
        if rel_sec + 1e-6 >= next_target:
            sampled.append(
                _encode_video_frame_jpeg(frame, name=f"{stem}_t{ts_ms}ms_f{len(sampled)}.jpg")
            )
            next_target += step * (int((rel_sec + 1e-6 - next_target) / step) + 1)
            if len(sampled) >= max_frames:
                break
    return tuple(sampled) if sampled else (() if fallback_blob is None else (fallback_blob,))


def _decode_sampled_frames(
    path: Path,
    *,
    max_frames: int,
    keyframes_only: bool,
) -> tuple[tuple[int, np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]], ...]:
    import av

    frames: list[tuple[int, np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]]] = []
    with av.open(str(path), "r") as container:
        stream = container.streams.video[0]
        base_sec = _stream_base_seconds(stream)
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        for idx, frame in enumerate(container.decode(stream)):
            ts_ms = round(_frame_rel_seconds(frame, stream, base_sec, idx) * 1000.0)
            rgb = np.asarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
            frames.append((ts_ms, rgb))
    if len(frames) <= max_frames:
        return tuple(frames)
    if max_frames == 1:
        return (frames[0],)
    indices = [round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
    deduped = tuple(dict.fromkeys(indices))
    return tuple(frames[idx] for idx in deduped)


def _frame_rel_seconds(
    frame: VideoFrame,
    stream: VideoStream,
    base_sec: float,
    index: int,
) -> float:
    if frame.time is not None:
        return max(0.0, float(frame.time) - base_sec)
    rate = stream.average_rate or stream.guessed_rate
    if rate:
        return index / float(rate)
    return 0.0


def _encode_video_frame_jpeg(frame: VideoFrame, *, name: str) -> Blob:
    rgb = np.asarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
    return _encode_jpeg_blob(rgb, name=name)


def _encode_jpeg_blob(
    rgb: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
    *,
    name: str,
) -> Blob:
    from PIL import Image

    pil_image = Image.fromarray(rgb, mode="RGB")
    encoded = BytesIO()
    pil_image.save(encoded, format="JPEG", quality=85)
    return Blob(data=encoded.getvalue(), media_type="image/jpeg", name=name)
