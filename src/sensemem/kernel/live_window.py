"""Zero-blocking thread-safe live ring buffer for in-flight streaming observations."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import unicodedata
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np

from sensemem.content import Blob
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local import media_codec
from sensemem.records import LiveWindowSnapshot, SearchHit, TimelineEntry, ZoomResult
from sensemem.stream_values import StreamChunk
from sensemem.types import EventLevel, MemoryCategory, Modality, RetentionTier, ZoomResolution

_SUMMARY_MAX_CHARS = 512
_RECENT_TEXT_MAX_CHARS = 2_048
_WORD_RE = re.compile(r"\w+")
_UNSEGMENTED_RE = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
_MIME_EXTENSION = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/webm": ".webm",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".mp4",
    "audio/ogg": ".ogg",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


@dataclass(slots=True)
class _StreamBuffer:
    stream_id: str
    open_event_id: str
    chunks: deque[StreamChunk] = field(default_factory=deque)
    chunk_bytes: deque[int] = field(default_factory=deque)
    total_bytes: int = 0
    touch_seq: int = 0


class LiveWindow:
    """Bounded per-stream ring buffer holding working open events before boundary sealing."""

    def __init__(
        self,
        *,
        max_chunks_per_stream: int = 128,
        max_bytes_per_stream: int = 64 * 1024 * 1024,
        max_streams: int = 16,
    ) -> None:
        self._max_chunks_per_stream = max_chunks_per_stream
        self._max_bytes_per_stream = max_bytes_per_stream
        self._max_streams = max_streams
        self._lock = RLock()
        self._streams: dict[str, _StreamBuffer] = {}
        self._sealing: dict[str, tuple[str, tuple[StreamChunk, ...]]] = {}
        self._touch_counter = 0

    def append(self, chunk: StreamChunk) -> LiveWindowSnapshot:
        """Append one chunk to its stream ring buffer without blocking on any model."""
        size_bytes = _chunk_size_bytes(chunk)
        with self._lock:
            self._touch_counter += 1
            state = self._streams.get(chunk.stream_id)
            if state is None:
                self._evict_lru_stream_if_full()
                state = _StreamBuffer(
                    stream_id=chunk.stream_id,
                    open_event_id=_new_event_id(chunk.stream_id),
                )
                self._streams[chunk.stream_id] = state
            state.touch_seq = self._touch_counter
            state.chunks.append(chunk)
            state.chunk_bytes.append(size_bytes)
            state.total_bytes += size_bytes
            self._enforce_stream_bounds(state)
            return _build_snapshot(state)

    def snapshot(self, stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]:
        """Return live window snapshots for one stream or all active streams."""
        with self._lock:
            if stream_id is not None:
                state = self._streams.get(stream_id)
                return (_build_snapshot(state),) if state is not None and state.chunks else ()
            return tuple(_build_snapshot(state) for state in self._streams.values() if state.chunks)

    def accumulated_bytes(self, stream_id: str) -> int:
        """Return current buffered byte footprint for one stream."""
        with self._lock:
            state = self._streams.get(stream_id)
            return 0 if state is None else state.total_bytes

    def open_event_chunks(self, stream_id: str) -> tuple[str, tuple[StreamChunk, ...]] | None:
        """Return the current open_event_id and buffered chunks for one stream, if non-empty."""
        with self._lock:
            state = self._streams.get(stream_id)
            if state is None or not state.chunks:
                return None
            return state.open_event_id, tuple(state.chunks)

    def seal_open_event(self, stream_id: str) -> tuple[str, tuple[StreamChunk, ...]] | None:
        """Atomically drain the active open window and advance to a new open_event_id."""
        with self._lock:
            state = self._streams.get(stream_id)
            if state is None or not state.chunks:
                return None
            sealed_id = state.open_event_id
            drained = tuple(state.chunks)
            state.chunks.clear()
            state.chunk_bytes.clear()
            state.total_bytes = 0
            state.open_event_id = _new_event_id(stream_id)
            return sealed_id, drained

    def begin_seal(self, stream_id: str) -> tuple[str, tuple[StreamChunk, ...]] | None:
        """Begin two-phase sealing so chunks stay searchable/zoomable until SQLite+Zvec commit."""
        with self._lock:
            sealed = self.seal_open_event(stream_id)
            if sealed is None:
                return None
            sealed_id, drained = sealed
            self._sealing[sealed_id] = (stream_id, drained)
            return sealed_id, drained

    def complete_seal(self, event_id: str) -> None:
        """Drop an in-flight seal snapshot after durable SQLite and index commit succeed."""
        with self._lock:
            self._sealing.pop(event_id, None)

    def abort_seal(self, event_id: str) -> None:
        """Roll back a failed seal, restoring chunks if the stream remained empty."""
        with self._lock:
            entry = self._sealing.pop(event_id, None)
            if entry is None:
                return
            stream_id, chunks = entry
            state = self._streams.get(stream_id)
            if state is not None and not state.chunks:
                state.open_event_id = event_id
                for chunk in chunks:
                    size_bytes = _chunk_size_bytes(chunk)
                    state.chunks.append(chunk)
                    state.chunk_bytes.append(size_bytes)
                    state.total_bytes += size_bytes
                self._enforce_stream_bounds(state)

    def search_live(
        self,
        query_text: str,
        query_vector: Sequence[float] | None = None,
        *,
        query_vectors: Sequence[Sequence[float]] = (),
        stream_id: str | None = None,
        limit: int = 5,
    ) -> tuple[SearchHit, ...]:
        """Score active open events in memory by cosine similarity and token overlap."""
        query_tokens = _tokenize(query_text)
        raw_vectors: list[Sequence[float]] = []
        if query_vector is not None:
            raw_vectors.append(query_vector)
        raw_vectors.extend(query_vectors)
        query_units = tuple(_normalize_vector(vector) for vector in raw_vectors)
        if not query_tokens and not query_units:
            return ()
        candidates = self._snapshot_candidates(stream_id)
        hits = [
            hit
            for open_id, sid, chunks in candidates
            if (hit := _score_open_event(open_id, sid, chunks, query_tokens, query_units))
            is not None
        ]
        hits.sort(
            key=lambda item: (
                -item.score,
                -(item.occurred_end or item.created_at).timestamp(),
                item.stream_id or "",
            )
        )
        return tuple(hits[:limit])

    def browse_live(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        stream_id: str | None = None,
    ) -> tuple[TimelineEntry, ...]:
        """Return active open events as live TimelineEntry values."""
        entries: list[TimelineEntry] = []
        for open_id, sid, chunks in self._snapshot_candidates(stream_id):
            started_at, updated_at = _window_bounds(chunks)
            if start is not None and updated_at < start:
                continue
            if end is not None and started_at >= end:
                continue
            summary = _summarize_chunks(chunks, max_chars=_SUMMARY_MAX_CHARS)
            entries.append(
                TimelineEntry(
                    id=open_id,
                    level=EventLevel.ATOMIC,
                    stream_id=sid,
                    occurred_at=started_at,
                    occurred_end=updated_at,
                    summary=summary,
                    thumbnail_asset_id=None,
                    retention_tier=RetentionTier.HOT,
                    source_event_ids=(),
                    is_live=True,
                )
            )
        entries.sort(key=lambda item: (item.occurred_at, item.stream_id or ""))
        return tuple(entries)

    def zoom_live(
        self,
        event_id: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        resolution: ZoomResolution = ZoomResolution.CLIP,
        fps: float = 2.0,
        max_frames: int = 16,
    ) -> ZoomResult | None:
        """Serve high-fidelity media/transcript slices from an active open event."""
        located = self._locate_open_event(event_id)
        if located is None:
            return None
        stream_id, chunks = located
        started_at, _updated_at = _window_bounds(chunks)
        selected = _chunks_in_ms_range(chunks, started_at, start_ms, end_ms)
        transcript = "\n".join(text for chunk in selected if (text := chunk.text.strip()))
        assets, degraded = _extract_live_zoom_assets(
            selected,
            started_at=started_at,
            start_ms=start_ms,
            end_ms=end_ms,
            resolution=resolution,
            fps=fps,
            max_frames=max_frames,
        )
        metadata: dict[str, object] = {
            "stream_id": stream_id,
            "is_live": True,
            "chunk_count": len(selected),
        }
        frame_timestamps = [
            ts
            for item in assets
            if (ts := media_codec.parse_frame_timestamp_ms(item.name)) is not None
        ]
        if frame_timestamps:
            metadata["frame_timestamps_ms"] = frame_timestamps
        return ZoomResult(
            event_id=event_id,
            resolution=resolution,
            start_ms=start_ms,
            end_ms=end_ms,
            retention_tier=RetentionTier.HOT,
            degraded=degraded,
            assets=assets,
            transcript=transcript,
            metadata=metadata,
        )

    def _evict_lru_stream_if_full(self) -> None:
        if len(self._streams) < self._max_streams:
            return
        victim = min(self._streams.values(), key=lambda item: item.touch_seq)
        del self._streams[victim.stream_id]

    def _enforce_stream_bounds(self, state: _StreamBuffer) -> None:
        while len(state.chunks) > 1 and (
            len(state.chunks) > self._max_chunks_per_stream
            or state.total_bytes > self._max_bytes_per_stream
        ):
            state.chunks.popleft()
            state.total_bytes -= state.chunk_bytes.popleft()

    def _snapshot_candidates(
        self,
        stream_id: str | None,
    ) -> tuple[tuple[str, str, tuple[StreamChunk, ...]], ...]:
        with self._lock:
            sealing = tuple(
                (event_id, sid, chunks)
                for event_id, (sid, chunks) in self._sealing.items()
                if stream_id is None or sid == stream_id
            )
            if stream_id is not None:
                state = self._streams.get(stream_id)
                if state is None or not state.chunks:
                    return sealing
                return (*sealing, (state.open_event_id, state.stream_id, tuple(state.chunks)))
            active = tuple(
                (state.open_event_id, state.stream_id, tuple(state.chunks))
                for state in self._streams.values()
                if state.chunks
            )
            return (*sealing, *active)

    def _locate_open_event(
        self,
        event_id: str,
    ) -> tuple[str, tuple[StreamChunk, ...]] | None:
        with self._lock:
            sealing = self._sealing.get(event_id)
            if sealing is not None:
                return sealing
            for state in self._streams.values():
                if state.open_event_id == event_id and state.chunks:
                    return state.stream_id, tuple(state.chunks)
        return None


def _new_event_id(stream_id: str) -> str:
    return f"live-{stream_id}-{uuid4().hex[:12]}"


def _chunk_size_bytes(chunk: StreamChunk) -> int:
    size = len(chunk.text.encode("utf-8"))
    for item in chunk.media:
        if isinstance(item, Blob):
            size += len(item.data)
        else:
            with suppress(OSError):
                size += item.stat().st_size
    return size


def _chunk_asset_ids(chunks: Sequence[StreamChunk]) -> tuple[str, ...]:
    ids: list[str] = []
    for chunk in chunks:
        for item in chunk.media:
            if isinstance(item, Blob):
                ids.append(hashlib.sha256(item.data).hexdigest())
            else:
                ids.append(item.name or str(item))
    return tuple(dict.fromkeys(ids))


def _window_bounds(chunks: Sequence[StreamChunk]) -> tuple[datetime, datetime]:
    started_at = min(chunk.occurred_at for chunk in chunks)
    updated_at = max(chunk.occurred_end for chunk in chunks)
    return started_at, updated_at


def _summarize_chunks(chunks: Sequence[StreamChunk], *, max_chars: int) -> str:
    joined = " ".join(text for chunk in chunks if (text := chunk.text.strip()))
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 3].rstrip() + "..."


def _tail_text(chunks: Sequence[StreamChunk], *, max_chars: int) -> str:
    joined = " ".join(text for chunk in chunks if (text := chunk.text.strip()))
    if len(joined) <= max_chars:
        return joined
    return joined[-max_chars:]


def _build_snapshot(state: _StreamBuffer) -> LiveWindowSnapshot:
    chunks = tuple(state.chunks)
    started_at, updated_at = _window_bounds(chunks)
    duration_ms = round((updated_at - started_at).total_seconds() * 1000.0)
    return LiveWindowSnapshot(
        stream_id=state.stream_id,
        open_event_id=state.open_event_id,
        started_at=started_at,
        updated_at=updated_at,
        chunk_count=len(chunks),
        summary=_summarize_chunks(chunks, max_chars=_SUMMARY_MAX_CHARS),
        recent_text=_tail_text(chunks, max_chars=_RECENT_TEXT_MAX_CHARS),
        asset_ids=_chunk_asset_ids(chunks),
        duration_ms=duration_ms,
    )


def _tokenize(text: str) -> frozenset[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = set(_WORD_RE.findall(_UNSEGMENTED_RE.sub(" ", normalized)))
    for run in _UNSEGMENTED_RE.findall(normalized):
        if len(run) == 1:
            words.add(run)
        else:
            words.update(run[idx : idx + 2] for idx in range(len(run) - 1))
    return frozenset(words)


def _normalize_vector(vector: Sequence[float]) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValidationError("query_vector must be a non-empty finite 1D sequence")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValidationError("query_vector must be non-zero")
    return np.asarray(arr / norm, dtype=np.float64)


def _max_cosine_for_chunks(
    chunks: Sequence[StreamChunk],
    query_unit: np.ndarray[tuple[int], np.dtype[np.float64]],
) -> float:
    best = 0.0
    dim = int(query_unit.size)
    for chunk in chunks:
        if chunk.embedding is None or len(chunk.embedding) != dim:
            continue
        vec = np.asarray(chunk.embedding, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0 or not math.isfinite(norm):
            continue
        cosine = float(np.dot(query_unit, vec / norm))
        best = max(best, min(1.0, max(0.0, cosine)))
    return best


def _score_open_event(
    open_event_id: str,
    stream_id: str,
    chunks: tuple[StreamChunk, ...],
    query_tokens: frozenset[str],
    query_units: tuple[np.ndarray[tuple[int], np.dtype[np.float64]], ...],
) -> SearchHit | None:
    recent_text = " ".join(text for chunk in chunks if (text := chunk.text.strip()))
    lexical = 0.0
    if query_tokens and recent_text:
        doc_tokens = _tokenize(recent_text)
        lexical = len(query_tokens & doc_tokens) / len(query_tokens)
    cosine = (
        max((_max_cosine_for_chunks(chunks, unit) for unit in query_units), default=0.0)
        if query_units
        else 0.0
    )
    if query_tokens and query_units:
        score = min(1.0, max(cosine, lexical) + 0.1 * min(cosine, lexical))
    else:
        score = max(cosine, lexical)
    if score <= 0.0:
        return None
    started_at, updated_at = _window_bounds(chunks)
    content = recent_text if recent_text else f"[live stream {stream_id}: {len(chunks)} chunk(s)]"
    metadata: dict[str, object] = {"stream_id": stream_id, "chunk_count": len(chunks)}
    live_modalities = _chunks_media_modalities(chunks)
    if live_modalities:
        metadata["live_modalities"] = live_modalities
    return SearchHit(
        id=open_event_id,
        content=content,
        score=score,
        created_at=started_at,
        occurred_at=started_at,
        occurred_end=updated_at,
        metadata=metadata,
        assets=(),
        modality=Modality.TEXT,
        memory_type=MemoryCategory.EPISODIC,
        event_level=EventLevel.ATOMIC,
        stream_id=stream_id,
        retention_tier=RetentionTier.HOT,
        is_live=True,
    )


def _chunks_media_modalities(chunks: Sequence[StreamChunk]) -> list[str]:
    kinds: set[str] = set()
    for chunk in chunks:
        for item in chunk.media:
            media_type = item.media_type if isinstance(item, Blob) else _guess_media_type(item)
            if media_type.startswith("image/"):
                kinds.add(Modality.IMAGE.value)
            elif media_type.startswith("video/"):
                kinds.add(Modality.VIDEO.value)
            elif media_type.startswith("audio/"):
                kinds.add(Modality.AUDIO.value)
    return sorted(kinds)


def _chunks_in_ms_range(
    chunks: Sequence[StreamChunk],
    started_at: datetime,
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[StreamChunk, ...]:
    selected: list[StreamChunk] = []
    for chunk in chunks:
        c_start = max(0, round((chunk.occurred_at - started_at).total_seconds() * 1000.0))
        c_end = max(c_start + 1, round((chunk.occurred_end - started_at).total_seconds() * 1000.0))
        if start_ms is not None and c_end <= start_ms:
            continue
        if end_ms is not None and c_start >= end_ms:
            continue
        selected.append(chunk)
    return tuple(selected)


def _extract_live_zoom_assets(
    chunks: Sequence[StreamChunk],
    *,
    started_at: datetime,
    start_ms: int | None,
    end_ms: int | None,
    resolution: ZoomResolution,
    fps: float,
    max_frames: int,
) -> tuple[tuple[Blob, ...], bool]:
    if not any(chunk.media for chunk in chunks):
        return (), False
    collected: list[Blob] = []
    degraded = False
    with tempfile.TemporaryDirectory(prefix="sensemem-live-zoom-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for chunk_idx, chunk in enumerate(chunks):
            c_start = max(0, round((chunk.occurred_at - started_at).total_seconds() * 1000.0))
            c_end = max(
                c_start + 1, round((chunk.occurred_end - started_at).total_seconds() * 1000.0)
            )
            local_start, local_end = _local_ms_slice(c_start, c_end, start_ms, end_ms)
            for media_idx, item in enumerate(chunk.media):
                remaining = max_frames - len(collected)
                if resolution is ZoomResolution.HIGH_FPS_FRAMES and remaining <= 0:
                    break
                blobs, item_degraded = _extract_media_item(
                    item,
                    tmp_root=tmp_root,
                    tag=f"{chunk_idx}_{media_idx}",
                    local_start=local_start,
                    local_end=local_end,
                    resolution=resolution,
                    fps=fps,
                    max_frames=max(1, remaining),
                )
                collected.extend(blobs)
                degraded = degraded or item_degraded
    return tuple(collected), degraded


def _local_ms_slice(
    chunk_start_ms: int,
    chunk_end_ms: int,
    req_start_ms: int | None,
    req_end_ms: int | None,
) -> tuple[int | None, int | None]:
    if req_start_ms is None and req_end_ms is None:
        return None, None
    duration_ms = max(1, chunk_end_ms - chunk_start_ms)
    local_start = None if req_start_ms is None else max(0, req_start_ms - chunk_start_ms)
    local_end = None if req_end_ms is None else min(duration_ms, req_end_ms - chunk_start_ms)
    if local_start is not None and local_end is not None and local_end <= local_start:
        return 0, duration_ms
    return local_start, local_end


def _extract_media_item(
    item: Blob | Path,
    *,
    tmp_root: Path,
    tag: str,
    local_start: int | None,
    local_end: int | None,
    resolution: ZoomResolution,
    fps: float,
    max_frames: int,
) -> tuple[tuple[Blob, ...], bool]:
    media_type = item.media_type if isinstance(item, Blob) else _guess_media_type(item)
    if media_type.startswith("image/"):
        return _extract_image_item(item, media_type=media_type, resolution=resolution)
    path = _materialize_temp_if_blob(item, tmp_root=tmp_root, tag=tag)
    if not path.is_file():
        return (), True
    if media_type.startswith("audio/") and resolution is ZoomResolution.HIGH_FPS_FRAMES:
        return (), True
    target_res = (
        ZoomResolution.AUDIO
        if media_type.startswith("audio/") and resolution is ZoomResolution.CLIP
        else resolution
    )
    blobs = media_codec.extract_zoom_media(
        path,
        start_ms=local_start,
        end_ms=local_end,
        resolution=target_res,
        fps=fps,
        max_frames=max_frames,
    )
    return blobs, False


def _extract_image_item(
    item: Blob | Path,
    *,
    media_type: str,
    resolution: ZoomResolution,
) -> tuple[tuple[Blob, ...], bool]:
    if resolution is ZoomResolution.AUDIO:
        return (), True
    if isinstance(item, Blob):
        return (item,), False
    try:
        data = item.read_bytes()
    except OSError:
        return (), True
    return (Blob(data=data, media_type=media_type, name=item.name),), False


def _materialize_temp_if_blob(item: Blob | Path, *, tmp_root: Path, tag: str) -> Path:
    if isinstance(item, Path):
        return item
    suffix = _MIME_EXTENSION.get(item.media_type, ".bin")
    target = tmp_root / f"live_{tag}{suffix}"
    target.write_bytes(item.data)
    return target


def _guess_media_type(path: Path) -> str:
    suffix = path.suffix.casefold()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    if suffix in {".wav", ".mp3", ".ogg", ".flac", ".m4a"}:
        return "audio/wav" if suffix == ".wav" else "audio/mpeg"
    return "video/mp4"
