"""EvidenceAxis kernel plane: immutable open-MIME storage and dual-clock sensor axis."""

from __future__ import annotations

import hashlib
import heapq
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from sensemem._validation import non_negative_int, nonempty_text, positive_finite, positive_int
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store.evidence_axis import (
    ChannelRollupRow,
    EvidenceAxisStore,
    PendingSensorChunk,
    SpanBlobLink,
    StoredSensorChunk,
)
from sensemem.plugin_abi import (
    ChannelSlice,
    ClockReport,
    EventSpan,
    EvidenceFlushReport,
    StreamFrame,
)
from sensemem.types import RetentionTier


@dataclass(slots=True)
class _StreamClock:
    max_mono_ns: int = -1
    watermark_ns: int = 0
    offset_cur_ns: int | None = None
    offset_target_ns: int | None = None
    offset_history: list[tuple[int, int]] = field(default_factory=list)
    slew_history: list[tuple[int, int]] = field(default_factory=list)
    clock_jumps: int = 0
    late_frames: int = 0
    last_arrival_wall_ns: int = 0
    last_drained_wall_ns: int = 0
    durable_mono_ns: int = -1


@dataclass(slots=True)
class _PendingBlobRef:
    blob_id: str
    channel_id: str
    media_type: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    wall_end_ns: int


@dataclass(slots=True)
class _ChannelBuffer:
    stream_id: str
    channel_id: str
    media_type: str
    sample_rate_hz: float
    axis_count: int
    frames: list[tuple[StreamFrame, int, bool]] = field(default_factory=list)
    sample_count: int = 0
    last_wall_ns: int = 0

    @property
    def first_mono_ns(self) -> int:
        return self.frames[0][0].mono_ns

    @property
    def last_mono_ns(self) -> int:
        frame, _, _ = self.frames[-1]
        return frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns


def _step_wall_ns(frame: StreamFrame, rate_hz: float) -> NDArray[np.int64]:
    n = frame.sample_count
    step = round(1_000_000_000 / rate_hz)
    return np.arange(n, dtype=np.int64) * step


def _record_offset_point(history: list[tuple[int, int]], mono_ns: int, offset_ns: int) -> None:
    if not history or mono_ns > history[-1][0]:
        history.append((mono_ns, offset_ns))
        return
    idx = bisect_left(history, mono_ns, key=lambda item: item[0])
    if idx < len(history) and history[idx][0] == mono_ns:
        history[idx] = (mono_ns, offset_ns)
    else:
        history.insert(idx, (mono_ns, offset_ns))


def _lookup_offset(history: Sequence[tuple[int, int]], mono_ns: int) -> int:
    if not history:
        return 0
    idx = bisect_right(history, mono_ns, key=lambda item: item[0])
    if idx == 0:
        return history[0][1]
    return history[idx - 1][1]


def _merge_rollups(rows: Sequence[ChannelRollupRow]) -> dict[str, object] | None:
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0].document()
    merged = rows[-1].document()
    merged["span_rollups"] = [{"span_id": row.span_id, **row.document()} for row in rows]
    return merged


def _slice_from_chunks(
    *,
    channel_id: str,
    media_type: str,
    axis_count: int,
    chunks: Sequence[StoredSensorChunk],
    mono_start_ns: int,
    mono_end_ns: int,
    rollup: dict[str, object] | None,
) -> ChannelSlice:
    sample_parts: list[NDArray[np.float32]] = []
    wall_parts: list[NDArray[np.int64]] = []
    mono_parts: list[NDArray[np.int64]] = []
    for chunk in chunks:
        arr = np.frombuffer(chunk.payload_blob, dtype="<f4").reshape(chunk.sample_count, axis_count)
        walls = np.frombuffer(chunk.wall_blob, dtype="<i8")
        if chunk.sample_count == 1:
            sample_parts.append(arr)
            wall_parts.append(walls)
            mono_parts.append(np.array([chunk.mono_start_ns], dtype=np.int64))
            continue
        span = max(1, chunk.mono_end_ns - chunk.mono_start_ns)
        monos = chunk.mono_start_ns + (np.arange(chunk.sample_count, dtype=np.int64) * span) // max(
            1, chunk.sample_count - 1
        )
        mask = (monos >= mono_start_ns) & (monos <= mono_end_ns)
        if np.any(mask):
            sample_parts.append(arr[mask])
            wall_parts.append(walls[mask])
            mono_parts.append(monos[mask])
    if not sample_parts:
        return ChannelSlice(
            channel_id=channel_id,
            media_type=media_type,
            mono_start_ns=mono_start_ns,
            mono_end_ns=mono_end_ns,
            wall_start_ns=0,
            wall_end_ns=0,
            axis_count=axis_count,
            rollup=rollup,
        )
    merged = np.ascontiguousarray(np.vstack(sample_parts), dtype="<f4")
    merged_walls = np.ascontiguousarray(np.concatenate(wall_parts), dtype="<i8")
    merged_monos = np.concatenate(mono_parts)
    if merged_monos.shape[0] > 1 and not bool(np.all(np.diff(merged_monos) >= 0)):
        order = np.argsort(merged_monos, kind="stable")
        merged = np.ascontiguousarray(merged[order], dtype="<f4")
        merged_walls = np.ascontiguousarray(merged_walls[order], dtype="<i8")
    merged_walls = np.ascontiguousarray(np.maximum.accumulate(merged_walls), dtype="<i8")
    return ChannelSlice(
        channel_id=channel_id,
        media_type=media_type,
        mono_start_ns=mono_start_ns,
        mono_end_ns=mono_end_ns,
        wall_start_ns=int(merged_walls[0]),
        wall_end_ns=int(merged_walls[-1]),
        sample_count=int(merged.shape[0]),
        axis_count=int(merged.shape[1]),
        samples_bytes=merged.tobytes(),
        wall_ns_bytes=merged_walls.tobytes(),
        rollup=rollup,
    )


def _compute_rollup(span_id: str, channel_id: str, sl: ChannelSlice) -> ChannelRollupRow | None:
    if sl.sample_count == 0 or sl.axis_count == 0:
        return None
    arr = sl.samples_array().astype(np.float64, copy=False)
    mean = [round(float(x), 6) for x in np.mean(arr, axis=0)]
    std = [round(float(x), 6) for x in np.std(arr, axis=0)]
    minimum = [round(float(x), 6) for x in np.min(arr, axis=0)]
    maximum = [round(float(x), 6) for x in np.max(arr, axis=0)]
    p95 = [round(float(x), 6) for x in np.percentile(arr, 95.0, axis=0)]
    return ChannelRollupRow(
        span_id=span_id,
        channel_id=channel_id,
        mean=tuple(mean),
        std=tuple(std),
        minimum=tuple(minimum),
        maximum=tuple(maximum),
        p95=tuple(p95),
        summary={"sample_count": sl.sample_count, "axis_count": sl.axis_count},
    )


class EvidenceAxis:
    """Immutable raw evidence & dual-clock multi-rate time-series kernel primitive."""

    def __init__(
        self,
        *,
        store: EvidenceAxisStore,
        allowed_lateness_ns: int = 2_000_000_000,
        batch_window_ns: int = 1_000_000_000,
        max_buffered_samples: int = 4_096,
        slew_rate: float = 0.1,
        jump_threshold_ns: int = 500_000_000,
    ) -> None:
        non_negative_int(allowed_lateness_ns, "allowed_lateness_ns")
        positive_int(batch_window_ns, "batch_window_ns")
        positive_int(max_buffered_samples, "max_buffered_samples")
        positive_finite(slew_rate, "slew_rate")
        positive_int(jump_threshold_ns, "jump_threshold_ns")
        self._store = store
        self._allowed_lateness_ns = allowed_lateness_ns
        self._batch_window_ns = batch_window_ns
        self._max_buffered_samples = max_buffered_samples
        self._slew_rate = min(1.0, slew_rate)
        self._jump_threshold_ns = jump_threshold_ns
        self._lock = threading.RLock()
        self._clocks: dict[str, _StreamClock] = {}
        self._heaps: dict[str, list[tuple[int, int, StreamFrame]]] = {}
        self._seq_counter = 0
        self._sensor_buffers: dict[tuple[str, str], _ChannelBuffer] = {}
        self._pending_blobs: dict[str, list[_PendingBlobRef]] = {}

    def ingest(self, frame: StreamFrame) -> None:
        """Accept one dual-clock StreamFrame and buffer or commit under watermark rules."""
        if not isinstance(frame, StreamFrame):
            raise ValidationError("frame must be a StreamFrame instance")
        with self._lock:
            clock = self._clocks.setdefault(frame.stream_id, _StreamClock())
            if frame.mono_ns < clock.watermark_ns and clock.max_mono_ns >= 0:
                clock.late_frames += 1
                late_wall = self._estimate_late_wall(clock, frame)
                self._commit_single_frame(frame, late_wall, late=True)
                return
            self._update_clock(clock, frame)
            if frame.mono_ns > clock.max_mono_ns:
                clock.max_mono_ns = frame.mono_ns
                clock.watermark_ns = max(0, clock.max_mono_ns - self._allowed_lateness_ns)
            heap = self._heaps.setdefault(frame.stream_id, [])
            self._seq_counter += 1
            heapq.heappush(heap, (frame.mono_ns, self._seq_counter, frame))
            self._drain_heap(frame.stream_id, clock.watermark_ns)

    def _estimate_late_wall(self, clock: _StreamClock, frame: StreamFrame) -> int:
        if not clock.offset_history:
            return frame.wall_utc_ns
        return max(0, frame.mono_ns + _lookup_offset(clock.offset_history, frame.mono_ns))

    def _estimate_offset_at(self, clock: _StreamClock, mono_ns: int) -> int:
        if clock.slew_history:
            return _lookup_offset(clock.slew_history, mono_ns)
        if clock.offset_history:
            return _lookup_offset(clock.offset_history, mono_ns)
        return 0 if clock.offset_cur_ns is None else clock.offset_cur_ns

    def _update_clock(self, clock: _StreamClock, frame: StreamFrame) -> int:
        observed_offset = frame.wall_utc_ns - frame.mono_ns
        if clock.offset_cur_ns is None:
            clock.offset_cur_ns = observed_offset
            clock.offset_target_ns = observed_offset
            _record_offset_point(clock.offset_history, frame.mono_ns, observed_offset)
            _record_offset_point(clock.slew_history, frame.mono_ns, clock.offset_cur_ns)
            self._store.record_clock_offset(frame.stream_id, frame.mono_ns, observed_offset)
        elif frame.mono_ns >= clock.max_mono_ns:
            target = (
                clock.offset_target_ns if clock.offset_target_ns is not None else observed_offset
            )
            if abs(observed_offset - target) >= self._jump_threshold_ns:
                clock.clock_jumps += 1
                clock.offset_target_ns = observed_offset
                _record_offset_point(clock.offset_history, frame.mono_ns, observed_offset)
                self._store.record_clock_offset(frame.stream_id, frame.mono_ns, observed_offset)
            target_now = (
                clock.offset_target_ns if clock.offset_target_ns is not None else observed_offset
            )
            clock.offset_cur_ns += round(self._slew_rate * (target_now - clock.offset_cur_ns))
            if not clock.slew_history or clock.slew_history[-1][1] != clock.offset_cur_ns:
                _record_offset_point(clock.slew_history, frame.mono_ns, clock.offset_cur_ns)
        wall_estimate = max(0, frame.mono_ns + self._estimate_offset_at(clock, frame.mono_ns))
        clock.last_arrival_wall_ns = max(clock.last_arrival_wall_ns, wall_estimate)
        return wall_estimate

    def _drain_heap(self, stream_id: str, upto_mono_ns: int) -> int:
        heap = self._heaps.get(stream_id)
        if not heap:
            return 0
        clock = self._clocks[stream_id]
        blobs_committed = 0
        while heap and heap[0][0] <= upto_mono_ns:
            _, _, frame = heapq.heappop(heap)
            offset = self._estimate_offset_at(clock, frame.mono_ns)
            wall_corrected = max(clock.last_drained_wall_ns, max(0, frame.mono_ns + offset))
            clock.last_drained_wall_ns = wall_corrected
            blobs_committed += self._enqueue_released_frame(frame, wall_corrected, late=False)
        prune_idx = bisect_right(clock.slew_history, clock.watermark_ns, key=lambda item: item[0])
        if prune_idx > 1:
            del clock.slew_history[: prune_idx - 1]
        return blobs_committed

    def _enqueue_released_frame(
        self, frame: StreamFrame, wall_corrected: int, *, late: bool
    ) -> int:
        if frame.sample_count > 0:
            self._buffer_sensor_frame(frame, wall_corrected, late=late)
            return 0
        self._store.ensure_channel(
            channel_id=frame.channel_id,
            stream_id=frame.stream_id,
            media_type=frame.media_type,
        )
        stored = self._store.store_blob(
            frame.payload,
            media_type=frame.media_type,
            created_at_ns=wall_corrected,
        )
        end_ns = frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns
        self._pending_blobs.setdefault(frame.stream_id, []).append(
            _PendingBlobRef(
                blob_id=stored.blob_id,
                channel_id=frame.channel_id,
                media_type=frame.media_type,
                mono_start_ns=frame.mono_ns,
                mono_end_ns=end_ns,
                wall_start_ns=wall_corrected,
                wall_end_ns=wall_corrected,
            )
        )
        clock = self._clocks[frame.stream_id]
        clock.durable_mono_ns = max(clock.durable_mono_ns, end_ns)
        return 1

    def _commit_single_frame(self, frame: StreamFrame, wall_corrected: int, *, late: bool) -> None:
        if frame.sample_count == 0:
            self._enqueue_released_frame(frame, wall_corrected, late=late)
            return
        rate = 1.0 if frame.sample_rate_hz is None else frame.sample_rate_hz
        wall_arr = wall_corrected + _step_wall_ns(frame, rate)
        wall_arr = np.maximum.accumulate(wall_arr)
        end_ns = frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns
        chunk = PendingSensorChunk(
            stream_id=frame.stream_id,
            channel_id=frame.channel_id,
            mono_start_ns=frame.mono_ns,
            mono_end_ns=end_ns,
            wall_start_ns=int(wall_arr[0]),
            sample_count=frame.sample_count,
            late=late,
            payload_blob=frame.payload,
            wall_blob=np.ascontiguousarray(wall_arr, dtype="<i8").tobytes(),
        )
        self._store.append_sensor_chunks_batch(
            (chunk,),
            channels_meta={
                (frame.stream_id, frame.channel_id): (
                    frame.media_type,
                    frame.sample_rate_hz,
                    frame.axis_count,
                    "float32",
                )
            },
        )
        clock = self._clocks[frame.stream_id]
        clock.durable_mono_ns = max(clock.durable_mono_ns, end_ns)

    def _buffer_sensor_frame(self, frame: StreamFrame, wall_corrected: int, *, late: bool) -> None:
        key = (frame.stream_id, frame.channel_id)
        buf = self._sensor_buffers.get(key)
        rate = 1.0 if frame.sample_rate_hz is None else frame.sample_rate_hz
        if buf is None:
            buf = _ChannelBuffer(
                stream_id=frame.stream_id,
                channel_id=frame.channel_id,
                media_type=frame.media_type,
                sample_rate_hz=rate,
                axis_count=frame.axis_count,
            )
            self._sensor_buffers[key] = buf
        buf.frames.append((frame, wall_corrected, late))
        buf.sample_count += frame.sample_count
        end_ns = frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns
        if (
            end_ns - buf.first_mono_ns >= self._batch_window_ns
            or buf.sample_count >= self._max_buffered_samples
        ):
            self._flush_channel_buffer(buf)

    def _flush_channel_buffer(self, buf: _ChannelBuffer) -> int:
        if not buf.frames:
            return 0
        payloads: list[bytes] = []
        wall_parts: list[NDArray[np.int64]] = []
        prev_wall = buf.last_wall_ns
        any_late = False
        for frame, wall_corrected, late in buf.frames:
            payloads.append(frame.payload)
            raw_walls = wall_corrected + _step_wall_ns(frame, buf.sample_rate_hz)
            if prev_wall > 0 and raw_walls[0] < prev_wall:
                raw_walls[0] = prev_wall
            clamped = np.maximum.accumulate(raw_walls)
            prev_wall = int(clamped[-1])
            wall_parts.append(clamped)
            any_late = any_late or late
        buf.last_wall_ns = prev_wall
        merged_walls = np.ascontiguousarray(np.concatenate(wall_parts), dtype="<i8")
        first_frame = buf.frames[0][0]
        last_mono = buf.last_mono_ns
        chunk = PendingSensorChunk(
            stream_id=buf.stream_id,
            channel_id=buf.channel_id,
            mono_start_ns=first_frame.mono_ns,
            mono_end_ns=last_mono,
            wall_start_ns=int(merged_walls[0]),
            sample_count=buf.sample_count,
            late=any_late,
            payload_blob=b"".join(payloads),
            wall_blob=merged_walls.tobytes(),
        )
        self._store.append_sensor_chunks_batch(
            (chunk,),
            channels_meta={
                (buf.stream_id, buf.channel_id): (
                    buf.media_type,
                    buf.sample_rate_hz,
                    buf.axis_count,
                    "float32",
                )
            },
        )
        clock = self._clocks[buf.stream_id]
        clock.durable_mono_ns = max(clock.durable_mono_ns, last_mono)
        buf.frames.clear()
        buf.sample_count = 0
        return 1

    def flush(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> EvidenceFlushReport:
        """Drain reorder heaps and flush buffered sensor chunks to SQLite WAL."""
        with self._lock:
            target_streams = (
                (nonempty_text(stream_id, "stream_id"),)
                if stream_id is not None
                else tuple(self._clocks)
            )
            committed_chunks = 0
            committed_blobs = 0
            for sid in target_streams:
                if sid not in self._clocks:
                    continue
                upto = self._clocks[sid].max_mono_ns if before_mono_ns is None else before_mono_ns
                if upto >= 0:
                    committed_blobs += self._drain_heap(sid, upto)
            for (sid, _cid), buf in list(self._sensor_buffers.items()):
                if sid not in target_streams or not buf.frames:
                    continue
                if before_mono_ns is None or buf.first_mono_ns <= before_mono_ns:
                    committed_chunks += self._flush_channel_buffer(buf)
            watermarks = {
                sid: self._clocks[sid].durable_mono_ns
                for sid in target_streams
                if sid in self._clocks and self._clocks[sid].durable_mono_ns >= 0
            }
            return EvidenceFlushReport(
                sensor_chunks_committed=committed_chunks,
                blobs_committed=committed_blobs,
                durable_watermarks_ns=watermarks,
            )

    def seal_span(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        span_id: str | None = None,
    ) -> EventSpan:
        """Seal an immutable EventSpan and compute channel_rollups over `[mono_start_ns, mono_end_ns]`."""
        sid = nonempty_text(stream_id, "stream_id")
        non_negative_int(mono_start_ns, "mono_start_ns")
        non_negative_int(mono_end_ns, "mono_end_ns")
        if mono_end_ns < mono_start_ns:
            raise ValidationError("mono_end_ns must be >= mono_start_ns")
        resolved_id = (
            nonempty_text(span_id, "span_id")
            if span_id is not None
            else f"span_{hashlib.sha256(f'{sid}:{mono_start_ns}:{mono_end_ns}'.encode()).hexdigest()[:16]}"
        )
        with self._lock:
            self.flush(sid, before_mono_ns=mono_end_ns)
            pending = self._pending_blobs.get(sid, [])
            kept: list[_PendingBlobRef] = []
            matched: list[_PendingBlobRef] = []
            for ref in pending:
                if ref.mono_end_ns >= mono_start_ns and ref.mono_start_ns <= mono_end_ns:
                    matched.append(ref)
                else:
                    kept.append(ref)

            window = self.load_window(sid, mono_start_ns, mono_end_ns)
            wall_starts = [item.wall_start_ns for item in matched] + [
                sl.wall_start_ns for sl in window.values() if sl.wall_start_ns > 0
            ]
            wall_ends = [item.wall_end_ns for item in matched] + [
                sl.wall_end_ns for sl in window.values() if sl.wall_end_ns > 0
            ]
            wall_start = min(wall_starts) if wall_starts else mono_start_ns
            wall_end = max(wall_ends) if wall_ends else mono_end_ns
            rollups = tuple(
                rollup
                for cid, sl in window.items()
                if (rollup := _compute_rollup(resolved_id, cid, sl)) is not None
            )
            blob_links = tuple(
                SpanBlobLink(
                    blob_id=item.blob_id,
                    channel_id=item.channel_id,
                    media_type=item.media_type,
                    mono_start_ns=item.mono_start_ns,
                    mono_end_ns=item.mono_end_ns,
                    wall_start_ns=item.wall_start_ns,
                    wall_end_ns=item.wall_end_ns,
                    span_id=resolved_id,
                )
                for item in matched
            )
            span = EventSpan(
                span_id=resolved_id,
                stream_id=sid,
                mono_start_ns=mono_start_ns,
                mono_end_ns=mono_end_ns,
                wall_start_ns=wall_start,
                wall_end_ns=wall_end,
                retention_tier=RetentionTier.HOT,
                consolidated=False,
                created_at_ns=wall_end,
                blob_ids=tuple(item.blob_id for item in matched),
            )
            written = self._store.write_span(span, blob_links=blob_links, rollups=rollups)
            if sid in self._pending_blobs:
                self._pending_blobs[sid] = kept
            return written

    def load_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        channels: Sequence[str] | None = None,
    ) -> dict[str, ChannelSlice]:
        """Load aligned sensor slices, blob references, and rollups for a monotonic window."""
        sid = nonempty_text(stream_id, "stream_id")
        channel_meta = self._store.load_channel_metadata(sid)
        chunks = self._store.load_sensor_chunks(sid, mono_start_ns, mono_end_ns, channels=channels)
        rollups = self._store.load_rollups_for_window(sid, mono_start_ns, mono_end_ns)
        blob_rows = self._store.load_blobs_for_window(sid, mono_start_ns, mono_end_ns)

        by_channel: dict[str, list[StoredSensorChunk]] = {}
        for chunk in chunks:
            by_channel.setdefault(chunk.channel_id, []).append(chunk)

        result: dict[str, ChannelSlice] = {}
        for channel_id, group in by_channel.items():
            media_type, axis_count = channel_meta.get(channel_id, ("sensor/unknown", 1))
            axes = 1 if axis_count is None else axis_count
            result[channel_id] = _slice_from_chunks(
                channel_id=channel_id,
                media_type=media_type,
                axis_count=axes,
                chunks=group,
                mono_start_ns=mono_start_ns,
                mono_end_ns=mono_end_ns,
                rollup=_merge_rollups(rollups.get(channel_id, ())),
            )
        if blob_rows:
            blobs_by_channel: dict[str, list[SpanBlobLink]] = {}
            for link in blob_rows:
                key = link.channel_id if link.channel_id else f"blobs:{link.media_type}"
                blobs_by_channel.setdefault(key, []).append(link)
            for key, links in blobs_by_channel.items():
                if channels is not None and key not in channels:
                    continue
                bids = tuple(item.blob_id for item in links)
                b_wall_start = min(item.wall_start_ns for item in links)
                b_wall_end = max(item.wall_end_ns for item in links)
                existing = result.get(key)
                if existing is not None:
                    merged_wall_start = (
                        min(existing.wall_start_ns, b_wall_start)
                        if existing.wall_start_ns > 0
                        else b_wall_start
                    )
                    result[key] = replace(
                        existing,
                        wall_start_ns=merged_wall_start,
                        wall_end_ns=max(existing.wall_end_ns, b_wall_end),
                        blob_ids=existing.blob_ids + bids,
                    )
                else:
                    result[key] = ChannelSlice(
                        channel_id=key,
                        media_type=links[0].media_type,
                        mono_start_ns=mono_start_ns,
                        mono_end_ns=mono_end_ns,
                        wall_start_ns=b_wall_start,
                        wall_end_ns=b_wall_end,
                        blob_ids=bids,
                        rollup=_merge_rollups(rollups.get(key, ())),
                    )
        return result

    def get_span(self, span_id: str) -> EventSpan | None:
        """Fetch one sealed EventSpan by ID."""
        return self._store.get_span(span_id)

    def list_spans(
        self, *, stream_id: str | None = None, limit: int = 1000
    ) -> tuple[EventSpan, ...]:
        """List sealed EventSpans in monotonic order."""
        return self._store.list_spans(stream_id=stream_id, limit=limit)

    def mark_span_consolidated(self, span_id: str) -> None:
        """Mark one sealed EventSpan as consolidated."""
        self._store.mark_span_consolidated(span_id)

    def span_byte_sizes(self) -> dict[str, int]:
        """Estimate stored raw bytes per sealed EventSpan."""
        return self._store.estimate_span_bytes()

    def apply_span_retention(self, demote_warm_ids: Sequence[str]) -> int:
        """Demote selected spans to RetentionTier.WARM without deleting raw bytes."""
        return self._store.update_span_tiers(demote_warm_ids, RetentionTier.WARM)

    def raw_digest(self) -> tuple[int, int, str]:
        """Return `(blob_count, sensor_chunk_count, sha256_digest)` over immutable raw tables."""
        return self._store.raw_digest()

    def clock_report(self) -> dict[str, ClockReport]:
        """Return dual-clock telemetry for every active stream."""
        with self._lock:
            return {
                sid: ClockReport(
                    stream_id=sid,
                    max_mono_ns=clock.max_mono_ns,
                    watermark_ns=clock.watermark_ns,
                    clock_jumps=clock.clock_jumps,
                    late_frames=clock.late_frames,
                )
                for sid, clock in self._clocks.items()
            }

    def close(self) -> None:
        """Flush all pending buffered frames before closing the store."""
        self.flush()
