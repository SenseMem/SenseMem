"""Stage-1 zero-LLM fast boundary detection for streaming media and text chunks."""

from __future__ import annotations

import io
import wave
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import cast

import numpy as np
from numpy.typing import NDArray

from sensemem._validation import (
    non_negative_int,
    nonempty_text,
    positive_finite,
    positive_int,
    require_aware,
    strict_bool,
    unit_interval,
)
from sensemem.content import Blob
from sensemem.events import BoundaryDecision
from sensemem.exceptions import ValidationError
from sensemem.kernel.content import media_hint
from sensemem.stream_values import StreamChunk
from sensemem.types import Modality

_THUMBNAIL_SIZE = (16, 16)
_MIN_VISUAL_NORM = 1e-8


@dataclass(slots=True)
class _StreamState:
    open_started_at: datetime | None = None
    last_visual_vec: NDArray[np.float32] | None = None
    last_audio_rms: float | None = None
    embedding_centroid: NDArray[np.float32] | None = None
    embedding_count: int = 0


class FastBoundaryDetector:
    """Zero-LLM stage-1 detector combining visual, audio, embedding, and cap triggers."""

    def __init__(
        self,
        *,
        min_event_seconds: float = 5.0,
        max_event_seconds: float = 60.0,
        max_event_bytes: int = 16 * 1024 * 1024,
        visual_threshold: float = 0.25,
        audio_jump_threshold: float = 0.5,
        embedding_threshold: float = 0.35,
        silence_rms_threshold: float = 0.01,
    ) -> None:
        self._min_event_seconds = positive_finite(min_event_seconds, "min_event_seconds")
        self._max_event_seconds = positive_finite(max_event_seconds, "max_event_seconds")
        if self._max_event_seconds < self._min_event_seconds:
            raise ValidationError("max_event_seconds must be >= min_event_seconds")
        self._max_event_bytes = positive_int(max_event_bytes, "max_event_bytes")
        self._visual_threshold = unit_interval(visual_threshold, "visual_threshold")
        self._audio_jump_threshold = unit_interval(audio_jump_threshold, "audio_jump_threshold")
        self._embedding_threshold = unit_interval(embedding_threshold, "embedding_threshold")
        self._silence_rms_threshold = unit_interval(silence_rms_threshold, "silence_rms_threshold")
        self._lock = RLock()
        self._streams: dict[str, _StreamState] = {}

    def reset(self, stream_id: str) -> None:
        """Clear accumulated stage-1 fingerprint state for ``stream_id``."""
        normalized = nonempty_text(stream_id, "stream_id")
        with self._lock:
            self._streams.pop(normalized, None)

    def observe(
        self,
        stream_id: str,
        chunk: StreamChunk,
        *,
        open_started_at: datetime,
        accumulated_bytes: int,
        force: bool = False,
    ) -> BoundaryDecision:
        """Evaluate whether ``chunk`` should seal the currently open event for ``stream_id``."""
        normalized_stream = nonempty_text(stream_id, "stream_id")
        require_aware(open_started_at, "open_started_at")
        total_bytes = non_negative_int(accumulated_bytes, "accumulated_bytes")
        strict_bool(force, "force")

        with self._lock:
            state = self._streams.get(normalized_stream)
            if state is None or (
                state.open_started_at is not None and state.open_started_at != open_started_at
            ):
                state = _StreamState(open_started_at=open_started_at)
                self._streams[normalized_stream] = state
            elif state.open_started_at is None:
                state.open_started_at = open_started_at

            visual_delta = self._update_visual_delta(state, chunk)
            audio_jump = self._update_audio_jump(state, chunk)
            embedding_jump = self._update_embedding_jump(state, chunk)

        elapsed_seconds = max(0.0, (chunk.occurred_end - open_started_at).total_seconds())
        return self._decide(
            elapsed_seconds=elapsed_seconds,
            total_bytes=total_bytes,
            force=force,
            visual_delta=visual_delta,
            audio_jump=audio_jump,
            embedding_jump=embedding_jump,
        )

    def _decide(
        self,
        *,
        elapsed_seconds: float,
        total_bytes: int,
        force: bool,
        visual_delta: float | None,
        audio_jump: float | None,
        embedding_jump: float | None,
    ) -> BoundaryDecision:
        if force:
            return BoundaryDecision(should_seal=True, score=1.0, reason="forced")
        if total_bytes >= self._max_event_bytes:
            return BoundaryDecision(should_seal=True, score=1.0, reason="max_bytes")

        max_signal = max(
            (value for value in (visual_delta, audio_jump, embedding_jump) if value is not None),
            default=0.0,
        )
        if elapsed_seconds < self._min_event_seconds:
            return BoundaryDecision(
                should_seal=False, score=max_signal, reason="below_min_duration"
            )
        if elapsed_seconds >= self._max_event_seconds:
            return BoundaryDecision(should_seal=True, score=1.0, reason="max_duration")

        triggers = [
            (value / threshold, value, reason)
            for value, threshold, reason in (
                (visual_delta, self._visual_threshold, "visual_delta"),
                (audio_jump, self._audio_jump_threshold, "audio_jump"),
                (embedding_jump, self._embedding_threshold, "embedding_jump"),
            )
            if value is not None and value >= threshold
        ]
        if triggers:
            _ratio, score, reason = max(triggers, key=lambda item: (item[0], item[1]))
            return BoundaryDecision(should_seal=True, score=score, reason=reason)
        return BoundaryDecision(should_seal=False, score=max_signal, reason="continuous")

    def _update_visual_delta(self, state: _StreamState, chunk: StreamChunk) -> float | None:
        vec = _first_visual_fingerprint(chunk.media)
        if vec is None:
            return None
        previous = state.last_visual_vec
        state.last_visual_vec = vec
        if previous is None:
            return 0.0
        return _cosine_distance(previous, vec)

    def _update_audio_jump(self, state: _StreamState, chunk: StreamChunk) -> float | None:
        rms = _first_audio_rms(chunk.media)
        if rms is None:
            return None
        previous = state.last_audio_rms
        state.last_audio_rms = rms
        if previous is None:
            return 0.0
        denom = max(rms, previous, self._silence_rms_threshold)
        return min(1.0, abs(rms - previous) / denom)

    def _update_embedding_jump(self, state: _StreamState, chunk: StreamChunk) -> float | None:
        if chunk.embedding is None:
            return None
        vec = _l2_normalize_embedding(np.asarray(chunk.embedding, dtype=np.float32))
        if vec is None:
            return None
        centroid = state.embedding_centroid
        if centroid is None or centroid.shape != vec.shape:
            state.embedding_centroid = vec
            state.embedding_count = 1
            return 0.0
        distance = _cosine_distance(centroid, vec)
        updated = centroid * float(state.embedding_count) + vec
        normed = _l2_normalize_embedding(updated)
        if normed is not None:
            state.embedding_centroid = normed
            state.embedding_count += 1
        return distance


def _first_visual_fingerprint(media: tuple[Blob | Path, ...]) -> NDArray[np.float32] | None:
    for item in media:
        kind = _visual_kind(item)
        if kind is Modality.IMAGE:
            vec = _thumbnail_from_image(item.data if isinstance(item, Blob) else item)
            if vec is not None:
                return vec
        elif kind is Modality.VIDEO:
            vec = _thumbnail_from_video(item.data if isinstance(item, Blob) else item)
            if vec is not None:
                return vec
    return None


def _visual_kind(item: Blob | Path) -> Modality | None:
    if isinstance(item, Blob):
        if item.media_type.startswith("image/"):
            return Modality.IMAGE
        if item.media_type.startswith("video/"):
            return Modality.VIDEO
        return None
    try:
        modality, _ = media_hint(item.name, None)
    except ValidationError:
        return None
    return modality if modality in {Modality.IMAGE, Modality.VIDEO} else None


def _thumbnail_from_image(source: bytes | Path) -> NDArray[np.float32] | None:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        return None
    try:
        target: io.BytesIO | Path = io.BytesIO(source) if isinstance(source, bytes) else source
        with Image.open(target) as opened:
            gray = opened.convert("L").resize(_THUMBNAIL_SIZE, Image.Resampling.BILINEAR)
            return _normalize_thumbnail(np.asarray(gray, dtype=np.float32).reshape(-1))
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def _thumbnail_from_video(source: bytes | Path) -> NDArray[np.float32] | None:
    try:
        import av
        from PIL import Image
    except ImportError:
        return None
    try:
        target: io.BytesIO | str = io.BytesIO(source) if isinstance(source, bytes) else str(source)
        with av.open(target, mode="r") as container:
            if not container.streams.video:
                return None
            frame = next(container.decode(video=0), None)
            if frame is None:
                return None
            pil_frame = cast(Callable[[], Image.Image], frame.to_image)()
            gray = pil_frame.convert("L").resize(_THUMBNAIL_SIZE, Image.Resampling.BILINEAR)
            return _normalize_thumbnail(np.asarray(gray, dtype=np.float32).reshape(-1))
    except (av.FFmpegError, OSError, ValueError):
        return None


def _normalize_thumbnail(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vec))
    if norm <= _MIN_VISUAL_NORM:
        return np.zeros_like(vec)
    return (vec / norm).astype(np.float32, copy=False)


def _first_audio_rms(media: tuple[Blob | Path, ...]) -> float | None:
    for item in media:
        loaded = _audio_payload(item)
        if loaded is None:
            continue
        mime_type, data = loaded
        rms = _pcm_rms(mime_type, data)
        if rms is not None:
            return rms
    return None


def _audio_payload(item: Blob | Path) -> tuple[str, bytes] | None:
    if isinstance(item, Blob):
        return (item.media_type, item.data) if item.media_type.startswith("audio/") else None
    try:
        modality, mime_type = media_hint(item.name, None)
    except ValidationError:
        return None
    if modality is not Modality.AUDIO:
        return None
    try:
        return mime_type, item.read_bytes()
    except OSError:
        return None


def _pcm_rms(mime_type: str, data: bytes) -> float | None:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(data), "rb") as reader:
                width = reader.getsampwidth()
                frames = reader.readframes(reader.getnframes())
        except (wave.Error, EOFError, OSError):
            return None
        return _samples_rms(frames, width)
    if mime_type in {"audio/pcm", "audio/l16"}:
        return _samples_rms(data, 2)
    return None


def _samples_rms(frames: bytes, sample_width: int) -> float | None:
    if sample_width == 1:
        if not frames:
            return None
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        usable = len(frames) - (len(frames) % 2)
        if usable <= 0:
            return None
        samples = np.frombuffer(frames[:usable], dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        usable = len(frames) - (len(frames) % 4)
        if usable <= 0:
            return None
        samples = np.frombuffer(frames[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None
    if samples.size == 0:
        return None
    return float(np.sqrt(np.mean(samples * samples)))


def _l2_normalize_embedding(vec: NDArray[np.float32]) -> NDArray[np.float32] | None:
    if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
        return None
    norm = float(np.linalg.norm(vec))
    if norm <= _MIN_VISUAL_NORM:
        return None
    return (vec / norm).astype(np.float32, copy=False)


def _cosine_distance(left: NDArray[np.float32], right: NDArray[np.float32]) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= _MIN_VISUAL_NORM and right_norm <= _MIN_VISUAL_NORM:
        return 0.0
    if left_norm <= _MIN_VISUAL_NORM or right_norm <= _MIN_VISUAL_NORM:
        return 1.0
    dot = float(np.dot(left, right)) / (left_norm * right_norm)
    return max(0.0, 1.0 - max(-1.0, min(1.0, dot)))
