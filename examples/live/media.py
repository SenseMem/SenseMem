"""PyAV video clip normalization: turn browser WebM/Opus clips into clean H264/AAC MP4."""

from __future__ import annotations

import logging
from io import BytesIO
from typing import cast

LOGGER = logging.getLogger(__name__)


def normalize_video_to_mp4(raw_bytes: bytes, media_type: str = "video/mp4") -> tuple[bytes, str]:
    """Ensure a browser-recorded clip is a clean H264 + AAC MP4 playable by vLLM, Qwen, and browsers.

    - If the clip is already an MP4 with H264 video and no Opus audio, returns it unchanged.
    - Otherwise remuxes/transcodes to H264 + AAC MP4 via PyAV (takes ~40-80ms for a 3s 480p clip).
    - Falls back to original bytes if PyAV cannot decode (e.g. synthetic test bytes).
    """
    if not raw_bytes:
        return raw_bytes, "video/mp4"
    try:
        import av
    except ImportError:
        return raw_bytes, _clean_mime(media_type)

    clean_mime = _clean_mime(media_type)
    try:
        with av.open(BytesIO(raw_bytes), "r") as source:
            v_streams = list(source.streams.video)
            a_streams = list(source.streams.audio)
            if not v_streams:
                return raw_bytes, clean_mime

            v_codec = v_streams[0].codec_context.name
            a_codec = a_streams[0].codec_context.name if a_streams else None
            if clean_mime == "video/mp4" and v_codec == "h264" and a_codec in {None, "aac"}:
                return raw_bytes, "video/mp4"

            return _transcode_to_mp4(source, v_streams[0], a_streams[0] if a_streams else None), (
                "video/mp4"
            )
    except Exception as exc:
        LOGGER.debug("Video normalization skipped (%s); keeping original bytes", exc)
        return raw_bytes, clean_mime


def _mux_encoded(target: object, packets: object) -> None:
    import av

    out = cast("av.container.OutputContainer", target)
    for out_pkt in cast("list[av.packet.Packet[av.stream.Stream]]", packets):
        out.mux(out_pkt)


def _transcode_to_mp4(
    source: object,
    v_in: object,
    a_in: object | None,
) -> bytes:
    import av

    src = cast("av.container.InputContainer", source)
    video_in = cast("av.video.stream.VideoStream", v_in)
    audio_in = cast("av.audio.stream.AudioStream | None", a_in)

    out_buf = BytesIO()
    with av.open(out_buf, "w", format="mp4") as target:
        fps = max(8, min(round(float(video_in.average_rate or 15)), 30))
        v_out = target.add_stream("libx264", rate=fps)
        v_out.width = max(2, (video_in.codec_context.width or 480) // 2 * 2)
        v_out.height = max(2, (video_in.codec_context.height or 270) // 2 * 2)
        v_out.pix_fmt = "yuv420p"
        v_out.options = {"preset": "ultrafast", "crf": "28", "tune": "zerolatency"}

        a_out: av.audio.stream.AudioStream | None = None
        resampler: av.AudioResampler | None = None
        if audio_in is not None:
            rate = audio_in.rate or 16_000
            a_out = target.add_stream("aac", rate=rate)
            a_out.layout = "mono"
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=rate)

        streams_to_demux: list[av.stream.Stream] = [video_in]
        if audio_in is not None:
            streams_to_demux.append(audio_in)

        for packet in src.demux(streams_to_demux):
            if packet.dts is None:
                continue
            _transcode_packet(target, packet, v_out, a_out, resampler)

        _mux_encoded(target, v_out.encode(None))
        if a_out is not None and resampler is not None:
            for resampled in resampler.resample(None):
                resampled.pts = None
                _mux_encoded(target, a_out.encode(resampled))
            _mux_encoded(target, a_out.encode(None))

    return out_buf.getvalue()


def _transcode_packet(
    target: object,
    packet: object,
    v_out: object,
    a_out: object | None,
    resampler: object | None,
) -> None:
    import av

    pkt = cast("av.packet.Packet[av.stream.Stream]", packet)
    video_out = cast("av.video.stream.VideoStream", v_out)
    audio_out = cast("av.audio.stream.AudioStream | None", a_out)
    audio_resampler = cast("av.AudioResampler | None", resampler)

    if pkt.stream.type == "video":
        for frame in pkt.decode():
            vframe = frame.reformat(  # type: ignore[union-attr]
                width=video_out.width,
                height=video_out.height,
                format="yuv420p",
            )
            vframe.pts = None
            _mux_encoded(target, video_out.encode(vframe))
    elif pkt.stream.type == "audio" and audio_out is not None and audio_resampler is not None:
        for frame in pkt.decode():
            for resampled in audio_resampler.resample(cast("av.AudioFrame", frame)):
                resampled.pts = None
                _mux_encoded(target, audio_out.encode(resampled))


def extract_audio_wav(raw_bytes: bytes) -> bytes | None:
    """Demux and resample the audio track of a clip (MP4/WebM/audio) to 16 kHz mono PCM16 WAV.

    vLLM's video_url path decodes visual frames only; passing an explicit audio/wav Blob lets
    google/embeddinggemma-2 encode the audio track alongside video and text.
    """
    if not raw_bytes:
        return None
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(BytesIO(raw_bytes), "r") as source:
            if not source.streams.audio:
                return None
            audio_in = source.streams.audio[0]
            out_buf = BytesIO()
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
            has_samples = False
            with av.open(out_buf, "w", format="wav") as target:
                a_out = target.add_stream("pcm_s16le", rate=16_000)
                a_out.layout = "mono"
                for frame in source.decode(audio_in):
                    for resampled in resampler.resample(frame):
                        has_samples = True
                        _mux_encoded(target, a_out.encode(resampled))
                for resampled in resampler.resample(None):
                    has_samples = True
                    _mux_encoded(target, a_out.encode(resampled))
                _mux_encoded(target, a_out.encode(None))
            return out_buf.getvalue() if has_samples else None
    except Exception as exc:
        LOGGER.debug("Audio WAV extraction skipped (%s)", exc)
        return None


def _clean_mime(media_type: str) -> str:
    base = media_type.split(";", 1)[0].strip().casefold()
    if base in {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska"}:
        return base
    return "video/mp4"
