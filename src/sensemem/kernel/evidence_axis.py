"""EvidenceAxis kernel plane: immutable open-MIME storage and dual-clock sensor axis."""

from __future__ import annotations

import hashlib
import heapq
import threading
import time
from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from sensemem._validation import (
    non_negative_int,
    nonempty_text,
    positive_finite,
    positive_int,
    strict_bool,
)
from sensemem.exceptions import StorageError, ValidationError
from sensemem.infrastructure.local.store.evidence_axis import (
    ChannelRollupRow,
    EvidenceAxisStore,
    PendingSensorChunk,
    SpanBlobLink,
    StoredEvidenceBlob,
    StoredSensorChunk,
)
from sensemem.plugin_abi import (
    BackpressurePolicy,
    ChannelSlice,
    ClockReport,
    EventSpan,
    EvidenceFlushReport,
    StreamFrame,
)
from sensemem.types import RetentionTier

_KEYFRAME_FRAME_TYPES: frozenset[str] = frozenset(
    {"i", "i-frame", "iframe", "key", "keyframe", "idr"}
)
_WAL_BATCH_LIMIT = 64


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


@dataclass(slots=True)
class _PendingBlobRef:
    blob_id: str
    channel_id: str
    media_type: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    wall_end_ns: int


@dataclass(frozen=True, slots=True)
class _WalBlobItem:
    stream_id: str
    channel_id: str
    media_type: str
    payload: bytes
    mono_start_ns: int
    mono_end_ns: int
    wall_corrected: int
    backpressure_policy: BackpressurePolicy
    is_keyframe: bool
    is_visual: bool
    frame_count: int = 1


@dataclass(frozen=True, slots=True)
class _WalChunkItem:
    stream_id: str
    channel_id: str
    media_type: str
    sample_rate_hz: float | None
    axis_count: int
    chunk: PendingSensorChunk
    backpressure_policy: BackpressurePolicy
    is_keyframe: bool
    is_visual: bool
    frame_count: int = 1


@dataclass(frozen=True, slots=True)
class _WalClockOffsetItem:
    stream_id: str
    mono_ns: int
    offset_ns: int


_WalDataItem: TypeAlias = _WalBlobItem | _WalChunkItem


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


def _validate_backpressure_policy(policy: object) -> BackpressurePolicy:
    if policy == "drop_oldest":
        return "drop_oldest"
    if policy == "drop_non_keyframe":
        return "drop_non_keyframe"
    if policy == "spill_wal":
        return "spill_wal"
    if policy == "reject":
        return "reject"
    raise ValidationError(
        "backpressure policy must be drop_oldest, drop_non_keyframe, spill_wal, or reject"
    )


def _is_visual_media(media_type: str) -> bool:
    normalized = media_type.strip().lower()
    return normalized.startswith(("image/", "video/"))


def _default_backpressure_policy(media_type: str, channel_id: str) -> BackpressurePolicy:
    del channel_id
    normalized = media_type.strip().lower()
    if normalized == "sensor/imu":
        return "drop_oldest"
    if _is_visual_media(normalized) or normalized in {
        "sensor/visual_patch",
        "sensor/patch",
        "application/x-patch",
    }:
        return "drop_non_keyframe"
    return "spill_wal"


def _frame_is_keyframe(frame: StreamFrame) -> bool:
    for key in ("keyframe", "is_keyframe"):
        if key in frame.metadata:
            raw = frame.metadata[key]
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, int) and raw in (0, 1):
                return bool(raw)
    frame_type = frame.metadata.get("frame_type")
    if isinstance(frame_type, str):
        return frame_type.strip().lower() in _KEYFRAME_FRAME_TYPES
    return False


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


def _merge_rollup_metadata(
    rows: Sequence[ChannelRollupRow],
    extra: Mapping[str, object] | None,
) -> dict[str, object] | None:
    merged = _merge_rollups(rows)
    if merged is None and not extra:
        return None
    out: dict[str, object] = dict(merged) if merged is not None else {}
    summary_obj = out.get("summary")
    if extra:
        summary_map: dict[str, object] = (
            dict(summary_obj) if isinstance(summary_obj, Mapping) else {}
        )
        for k, v in extra.items():
            summary_map.setdefault(k, v)
            out.setdefault(k, v)
        out["summary"] = summary_map
    elif isinstance(summary_obj, Mapping):
        for k, v in summary_obj.items():
            out.setdefault(k, v)
    return out


def _merge_blob_slices(
    blob_rows: Sequence[SpanBlobLink],
    result: dict[str, ChannelSlice],
    mono_start_ns: int,
    mono_end_ns: int,
    channels: Sequence[str] | None,
    rollup_fn: Callable[[str], dict[str, object] | None],
) -> None:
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
                rollup=rollup_fn(key),
            )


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


def _compute_rollup(
    span_id: str,
    channel_id: str,
    sl: ChannelSlice,
    *,
    extra_metadata: Mapping[str, object] | None = None,
) -> ChannelRollupRow | None:
    if sl.sample_count == 0 or sl.axis_count == 0:
        return None
    arr = sl.samples_array().astype(np.float64, copy=False)
    mean = [round(float(x), 6) for x in np.mean(arr, axis=0)]
    std = [round(float(x), 6) for x in np.std(arr, axis=0)]
    minimum = [round(float(x), 6) for x in np.min(arr, axis=0)]
    maximum = [round(float(x), 6) for x in np.max(arr, axis=0)]
    p95 = [round(float(x), 6) for x in np.percentile(arr, 95.0, axis=0)]
    summary: dict[str, object] = {"sample_count": sl.sample_count, "axis_count": sl.axis_count}
    if extra_metadata:
        for k, v in extra_metadata.items():
            summary[k] = v
    return ChannelRollupRow(
        span_id=span_id,
        channel_id=channel_id,
        mean=tuple(mean),
        std=tuple(std),
        minimum=tuple(minimum),
        maximum=tuple(maximum),
        p95=tuple(p95),
        summary=summary,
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
        async_wal: bool = True,
        max_pending_writes: int = 1024,
    ) -> None:
        non_negative_int(allowed_lateness_ns, "allowed_lateness_ns")
        positive_int(batch_window_ns, "batch_window_ns")
        positive_int(max_buffered_samples, "max_buffered_samples")
        positive_finite(slew_rate, "slew_rate")
        positive_int(jump_threshold_ns, "jump_threshold_ns")
        strict_bool(async_wal, "async_wal")
        positive_int(max_pending_writes, "max_pending_writes")
        self._store = store
        self._allowed_lateness_ns = allowed_lateness_ns
        self._batch_window_ns = batch_window_ns
        self._max_buffered_samples = max_buffered_samples
        self._slew_rate = min(1.0, slew_rate)
        self._jump_threshold_ns = jump_threshold_ns
        self._async_wal = async_wal
        self._max_pending_writes = max_pending_writes
        self._lock = threading.RLock()
        self._clocks: dict[str, _StreamClock] = {}
        load_offsets = getattr(store, "load_all_clock_offsets", None)
        if callable(load_offsets):
            for sid, pairs in load_offsets().items():
                if not pairs:
                    continue
                last_mono, last_offset = pairs[-1]
                self._clocks[sid] = _StreamClock(
                    max_mono_ns=last_mono,
                    offset_cur_ns=last_offset,
                    offset_target_ns=last_offset,
                    offset_history=list(pairs),
                    slew_history=list(pairs),
                )
        self._heaps: dict[str, list[tuple[int, int, StreamFrame]]] = {}
        self._seq_counter = 0
        self._sensor_buffers: dict[tuple[str, str], _ChannelBuffer] = {}
        self._pending_blobs: dict[str, list[_PendingBlobRef]] = {}
        self._channel_metadata: dict[tuple[str, str], dict[str, object]] = {}
        self._channel_policies: dict[tuple[str, str], BackpressurePolicy] = {
            key: _validate_backpressure_policy(policy)
            for key, policy in store.load_channel_policies().items()
        }
        self._configured_policies_wal: dict[tuple[str, str], BackpressurePolicy] = dict(
            self._channel_policies
        )
        self._ensured_channels: dict[tuple[str, str], BackpressurePolicy] = {}
        self._wal_cond = threading.Condition()
        self._wal_queue: deque[_WalDataItem] = deque()
        self._control_queue: deque[_WalClockOffsetItem] = deque()
        self._in_flight_writes = 0
        self._in_flight_control = 0
        self._pending_spill_waiters = 0
        self._next_spill_ticket = 0
        self._spill_tickets: deque[int] = deque()
        self._worker_stopping = False
        self._closed = False
        self._wal_error: Exception | None = None
        self._dropped_frames = 0
        self._spilled_frames = 0
        self._committed_blobs_total = 0
        self._committed_chunks_total = 0
        self._durable_watermarks: dict[str, int] = {}
        self._worker_thread: threading.Thread | None = None
        if self._async_wal:
            self._worker_thread = threading.Thread(
                target=self._wal_worker_loop,
                name="sensemem-evidence-wal",
                daemon=True,
            )
            self._worker_thread.start()

    def configure_channel_backpressure(
        self, stream_id: str, channel_id: str, policy: BackpressurePolicy
    ) -> None:
        """Configure the backpressure policy enforced for `(stream_id, channel_id)`."""
        sid = nonempty_text(stream_id, "stream_id")
        cid = nonempty_text(channel_id, "channel_id")
        validated = _validate_backpressure_policy(policy)
        with self._lock:
            self._channel_policies[(sid, cid)] = validated
            with self._wal_cond:
                self._configured_policies_wal[(sid, cid)] = validated
                self._ensured_channels.pop((sid, cid), None)
            self._store.update_channel_backpressure(sid, cid, validated)

    def backpressure_stats(self) -> dict[str, int]:
        """Return backpressure drop, spill, and pending async WAL write counts."""
        with self._wal_cond:
            return {
                "dropped_frames": self._dropped_frames,
                "spilled_frames": self._spilled_frames,
                "pending_writes": len(self._wal_queue) + self._in_flight_writes,
            }

    def _resolve_policy(
        self,
        stream_id: str,
        channel_id: str,
        media_type: str,
        metadata: Mapping[str, object] | None = None,
    ) -> BackpressurePolicy:
        if metadata is not None and metadata.get("durable") is True:
            return "spill_wal"
        configured = self._channel_policies.get((stream_id, channel_id))
        if configured is not None:
            return configured
        return _default_backpressure_policy(media_type, channel_id)

    def _commit_wal_batch(
        self,
        batch: Sequence[_WalDataItem | _WalClockOffsetItem],
    ) -> tuple[list[tuple[_PendingBlobRef | None, str | None, int, bool, bool]], Exception | None]:
        outcomes: list[tuple[_PendingBlobRef | None, str | None, int, bool, bool]] = []
        clock_items: list[_WalClockOffsetItem] = []
        blob_items: list[_WalBlobItem] = []
        chunk_items: list[_WalChunkItem] = []
        for item in batch:
            if isinstance(item, _WalClockOffsetItem):
                clock_items.append(item)
            elif isinstance(item, _WalBlobItem):
                blob_items.append(item)
            else:
                chunk_items.append(item)
        try:
            for clock_item in clock_items:
                self._store.record_clock_offset(
                    clock_item.stream_id, clock_item.mono_ns, clock_item.offset_ns
                )
                outcomes.append((None, None, -1, False, False))
            if blob_items:
                if "store_blob" in self._store.__dict__:
                    for b in blob_items:
                        blob_ref = self._write_blob_item(b)
                        outcomes.append((blob_ref, b.stream_id, b.mono_end_ns, True, False))
                else:
                    blob_refs = self._write_blob_batch(blob_items)
                    outcomes.extend(
                        (ref, b.stream_id, b.mono_end_ns, True, False)
                        for b, ref in zip(blob_items, blob_refs, strict=True)
                    )
            if chunk_items:
                self._write_chunk_batch(chunk_items)
                outcomes.extend(
                    (None, c.stream_id, c.chunk.mono_end_ns, False, True) for c in chunk_items
                )
        except Exception as exc:
            return outcomes, exc
        return outcomes, None

    def _record_commit_locked(
        self,
        *,
        blob_ref: _PendingBlobRef | None,
        stream_id: str | None,
        mono_end_ns: int,
        is_blob: bool,
        is_chunk: bool,
    ) -> None:
        if blob_ref is not None and stream_id is not None:
            self._pending_blobs.setdefault(stream_id, []).append(blob_ref)
        if stream_id is not None and mono_end_ns >= 0:
            prev = self._durable_watermarks.get(stream_id, -1)
            if mono_end_ns > prev:
                self._durable_watermarks[stream_id] = mono_end_ns
        if is_blob:
            self._committed_blobs_total += 1
        elif is_chunk:
            self._committed_chunks_total += 1

    def _wal_worker_loop(self) -> None:
        while True:
            batch: list[_WalDataItem | _WalClockOffsetItem] = []
            with self._wal_cond:
                while not self._control_queue and not self._wal_queue and not self._worker_stopping:
                    self._wal_cond.wait()
                while len(batch) < _WAL_BATCH_LIMIT and self._control_queue:
                    batch.append(self._control_queue.popleft())
                while len(batch) < _WAL_BATCH_LIMIT and self._wal_queue:
                    batch.append(self._wal_queue.popleft())
                if not batch:
                    return
                data_count = sum(1 for item in batch if not isinstance(item, _WalClockOffsetItem))
                control_count = len(batch) - data_count
                self._in_flight_writes += data_count
                self._in_flight_control += control_count

            outcomes, error = self._commit_wal_batch(batch)
            with self._wal_cond:
                for blob_ref, stream_id, mono_end_ns, is_blob, is_chunk in outcomes:
                    self._record_commit_locked(
                        blob_ref=blob_ref,
                        stream_id=stream_id,
                        mono_end_ns=mono_end_ns,
                        is_blob=is_blob,
                        is_chunk=is_chunk,
                    )
                if error is not None and self._wal_error is None:
                    self._wal_error = error
                self._in_flight_writes -= data_count
                self._in_flight_control -= control_count
                self._wal_cond.notify_all()

    def _write_blob_batch(self, items: Sequence[_WalBlobItem]) -> tuple[_PendingBlobRef, ...]:
        to_ensure: dict[tuple[str, str], tuple[str, BackpressurePolicy]] = {}
        with self._wal_cond:
            for item in items:
                key = (item.stream_id, item.channel_id)
                policy = self._configured_policies_wal.get(key, item.backpressure_policy)
                if self._ensured_channels.get(key) != policy:
                    to_ensure[key] = (item.media_type, policy)
        for (stream_id, channel_id), (media_type, policy) in to_ensure.items():
            self._store.ensure_channel(
                channel_id=channel_id,
                stream_id=stream_id,
                media_type=media_type,
                backpressure_policy=policy,
            )
            with self._wal_cond:
                self._ensured_channels[(stream_id, channel_id)] = policy
        blob_ids = self._store.store_blob_batch(
            [(item.payload, item.media_type, item.wall_corrected) for item in items],
        )
        self._store.record_stream_blobs(
            [
                (
                    item.stream_id,
                    item.channel_id,
                    blob_id,
                    item.media_type,
                    item.mono_start_ns,
                    item.mono_end_ns,
                    item.wall_corrected,
                    item.wall_corrected + max(0, item.mono_end_ns - item.mono_start_ns),
                )
                for item, blob_id in zip(items, blob_ids, strict=True)
            ]
        )
        return tuple(
            _PendingBlobRef(
                blob_id=blob_id,
                channel_id=item.channel_id,
                media_type=item.media_type,
                mono_start_ns=item.mono_start_ns,
                mono_end_ns=item.mono_end_ns,
                wall_start_ns=item.wall_corrected,
                wall_end_ns=item.wall_corrected + max(0, item.mono_end_ns - item.mono_start_ns),
            )
            for item, blob_id in zip(items, blob_ids, strict=True)
        )

    def _write_blob_item(self, item: _WalBlobItem) -> _PendingBlobRef:
        key = (item.stream_id, item.channel_id)
        with self._wal_cond:
            policy = self._configured_policies_wal.get(key, item.backpressure_policy)
            need_ensure = self._ensured_channels.get(key) != policy
        if need_ensure:
            self._store.ensure_channel(
                channel_id=item.channel_id,
                stream_id=item.stream_id,
                media_type=item.media_type,
                backpressure_policy=policy,
            )
            with self._wal_cond:
                self._ensured_channels[key] = policy
        stored: StoredEvidenceBlob = self._store.store_blob(
            item.payload,
            media_type=item.media_type,
            created_at_ns=item.wall_corrected,
        )
        record_sb = getattr(self._store, "record_stream_blobs", None)
        if record_sb is not None:
            record_sb(
                [
                    (
                        item.stream_id,
                        item.channel_id,
                        stored.blob_id,
                        item.media_type,
                        item.mono_start_ns,
                        item.mono_end_ns,
                        item.wall_corrected,
                        item.wall_corrected + max(0, item.mono_end_ns - item.mono_start_ns),
                    )
                ]
            )
        return _PendingBlobRef(
            blob_id=stored.blob_id,
            channel_id=item.channel_id,
            media_type=item.media_type,
            mono_start_ns=item.mono_start_ns,
            mono_end_ns=item.mono_end_ns,
            wall_start_ns=item.wall_corrected,
            wall_end_ns=item.wall_corrected + max(0, item.mono_end_ns - item.mono_start_ns),
        )

    def _write_chunk_batch(self, items: Sequence[_WalChunkItem]) -> None:
        channels_meta: dict[
            tuple[str, str], tuple[str, float | None, int | None, str | None, str]
        ] = {}
        ensured_updates: dict[tuple[str, str], BackpressurePolicy] = {}
        with self._wal_cond:
            for item in items:
                key = (item.stream_id, item.channel_id)
                policy = self._configured_policies_wal.get(key, item.backpressure_policy)
                if self._ensured_channels.get(key) != policy:
                    channels_meta[key] = (
                        item.media_type,
                        item.sample_rate_hz,
                        item.axis_count,
                        "float32",
                        policy,
                    )
                    ensured_updates[key] = policy
        self._store.append_sensor_chunks_batch(
            tuple(item.chunk for item in items),
            channels_meta=channels_meta or None,
        )
        if ensured_updates:
            with self._wal_cond:
                self._ensured_channels.update(ensured_updates)

    def _commit_data_item_sync(self, item: _WalDataItem) -> None:
        outcomes, error = self._commit_wal_batch((item,))
        with self._wal_cond:
            for blob_ref, stream_id, mono_end_ns, is_blob, is_chunk in outcomes:
                self._record_commit_locked(
                    blob_ref=blob_ref,
                    stream_id=stream_id,
                    mono_end_ns=mono_end_ns,
                    is_blob=is_blob,
                    is_chunk=is_chunk,
                )
        if error is not None:
            raise error

    def _enqueue_clock_offset(self, stream_id: str, mono_ns: int, offset_ns: int) -> None:
        if not self._async_wal:
            self._store.record_clock_offset(stream_id, mono_ns, offset_ns)
            return
        with self._wal_cond:
            self._control_queue.append(
                _WalClockOffsetItem(stream_id=stream_id, mono_ns=mono_ns, offset_ns=offset_ns)
            )
            self._wal_cond.notify_all()

    def _drop_oldest_for_channel_locked(self, stream_id: str, channel_id: str) -> int:
        for idx, queued in enumerate(self._wal_queue):
            if queued.stream_id == stream_id and queued.channel_id == channel_id:
                del self._wal_queue[idx]
                return queued.frame_count
        return 0

    def _drop_non_keyframe_locked(self, item: _WalDataItem) -> int:
        for idx, queued in enumerate(self._wal_queue):
            if (
                queued.stream_id == item.stream_id
                and queued.channel_id == item.channel_id
                and (queued.is_visual or queued.backpressure_policy == "drop_non_keyframe")
                and not queued.is_keyframe
            ):
                del self._wal_queue[idx]
                return queued.frame_count
        if item.is_keyframe:
            for idx, queued in enumerate(self._wal_queue):
                if (
                    queued.is_visual or queued.backpressure_policy == "drop_non_keyframe"
                ) and not queued.is_keyframe:
                    del self._wal_queue[idx]
                    return queued.frame_count
        return 0

    def _raise_pending_wal_error_locked(self) -> None:
        if self._wal_error is not None:
            err = self._wal_error
            self._wal_error = None
            raise err

    def _try_backpressure_drop_locked(self, item: _WalDataItem) -> bool:
        policy = item.backpressure_policy
        if policy == "reject":
            raise StorageError(
                f"evidence WAL queue full for ({item.stream_id}, {item.channel_id})",
                reason="capacity_exceeded",
                stage="admission",
                subject=f"{item.stream_id}:{item.channel_id}",
            )
        if policy == "drop_oldest":
            dropped = self._drop_oldest_for_channel_locked(item.stream_id, item.channel_id)
            if dropped > 0:
                self._wal_queue.append(item)
                self._wal_cond.notify_all()
                self._dropped_frames += dropped
            else:
                self._dropped_frames += item.frame_count
            return True
        if policy == "drop_non_keyframe":
            dropped = self._drop_non_keyframe_locked(item)
            if dropped > 0:
                self._wal_queue.append(item)
                self._wal_cond.notify_all()
                self._dropped_frames += dropped
                return True
            if not item.is_keyframe:
                self._dropped_frames += item.frame_count
                return True
        return False

    def _wait_and_enqueue_wal_locked(
        self, item: _WalDataItem, *, ticket: int | None = None
    ) -> None:
        while (
            len(self._wal_queue) >= self._max_pending_writes
            or (ticket is not None and self._spill_tickets[0] != ticket)
            or (ticket is None and self._pending_spill_waiters > 0)
        ):
            self._raise_pending_wal_error_locked()
            if self._closed or self._worker_stopping:
                raise StorageError(
                    "evidence axis is closed",
                    reason="closed",
                    stage="admission",
                )
            self._wal_cond.wait()
        self._raise_pending_wal_error_locked()
        if self._closed or self._worker_stopping:
            raise StorageError(
                "evidence axis is closed",
                reason="closed",
                stage="admission",
            )
        self._wal_queue.append(item)
        self._wal_cond.notify_all()

    def _enqueue_or_commit(self, item: _WalDataItem, *, enforce_backpressure: bool) -> None:
        if not self._async_wal:
            self._commit_data_item_sync(item)
            return
        with self._wal_cond:
            self._raise_pending_wal_error_locked()
            if self._closed or self._worker_stopping:
                raise StorageError(
                    "evidence axis is closed",
                    reason="closed",
                    stage="admission",
                )
            if len(self._wal_queue) + self._pending_spill_waiters < self._max_pending_writes:
                self._wal_queue.append(item)
                self._wal_cond.notify_all()
                return
            if not enforce_backpressure:
                self._wait_and_enqueue_wal_locked(item)
                return
            if (
                len(self._wal_queue) >= self._max_pending_writes
                or item.backpressure_policy in ("drop_oldest", "reject")
                or (item.backpressure_policy == "drop_non_keyframe" and not item.is_keyframe)
            ) and self._try_backpressure_drop_locked(item):
                return
            self._spilled_frames += item.frame_count
            ticket = self._next_spill_ticket
            self._next_spill_ticket += 1
            self._spill_tickets.append(ticket)
            self._pending_spill_waiters += 1

        # Release self._lock before waiting so flush/close/clock_report/other channels do not block.
        self._lock.release()
        try:
            with self._wal_cond:
                try:
                    self._wait_and_enqueue_wal_locked(item, ticket=ticket)
                finally:
                    self._spill_tickets.remove(ticket)
                    self._pending_spill_waiters -= 1
                    self._wal_cond.notify_all()
        finally:
            self._lock.acquire()
        if self._closed:
            raise StorageError("evidence axis is closed", reason="closed", stage="admission")

    def _wait_wal_drained(self) -> None:
        if not self._async_wal:
            return
        with self._wal_cond:
            while (
                self._control_queue
                or self._wal_queue
                or self._in_flight_writes > 0
                or self._in_flight_control > 0
                or self._pending_spill_waiters > 0
            ):
                self._wal_cond.wait()
            self._raise_pending_wal_error_locked()

    def ingest(self, frame: StreamFrame) -> None:
        """Accept one dual-clock StreamFrame and buffer or commit under watermark rules."""
        if not isinstance(frame, StreamFrame):
            raise ValidationError("frame must be a StreamFrame instance")
        with self._lock:
            if self._closed:
                raise StorageError("evidence axis is closed", reason="closed", stage="admission")
            if frame.metadata:
                ch_key = (frame.stream_id, frame.channel_id)
                merged_meta = self._channel_metadata.setdefault(ch_key, {})
                for k, v in frame.metadata.items():
                    merged_meta[k] = v
            clock = self._clocks.setdefault(frame.stream_id, _StreamClock())
            if frame.mono_ns < clock.watermark_ns and clock.max_mono_ns >= 0:
                clock.late_frames += 1
                late_wall = self._estimate_late_wall(clock, frame)
                self._commit_single_frame(frame, late_wall, late=True, enforce_backpressure=True)
                return
            self._update_clock(clock, frame)
            if frame.mono_ns > clock.max_mono_ns:
                clock.max_mono_ns = frame.mono_ns
                clock.watermark_ns = max(0, clock.max_mono_ns - self._allowed_lateness_ns)
            heap = self._heaps.setdefault(frame.stream_id, [])
            self._seq_counter += 1
            heapq.heappush(heap, (frame.mono_ns, self._seq_counter, frame))
            self._drain_heap(frame.stream_id, clock.watermark_ns, enforce_backpressure=True)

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
            self._enqueue_clock_offset(frame.stream_id, frame.mono_ns, observed_offset)
        elif frame.mono_ns >= clock.max_mono_ns:
            target = (
                clock.offset_target_ns if clock.offset_target_ns is not None else observed_offset
            )
            if abs(observed_offset - target) >= self._jump_threshold_ns:
                clock.clock_jumps += 1
                clock.offset_target_ns = observed_offset
                _record_offset_point(clock.offset_history, frame.mono_ns, observed_offset)
                self._enqueue_clock_offset(frame.stream_id, frame.mono_ns, observed_offset)
            target_now = (
                clock.offset_target_ns if clock.offset_target_ns is not None else observed_offset
            )
            clock.offset_cur_ns += round(self._slew_rate * (target_now - clock.offset_cur_ns))
            if not clock.slew_history or clock.slew_history[-1][1] != clock.offset_cur_ns:
                _record_offset_point(clock.slew_history, frame.mono_ns, clock.offset_cur_ns)
        wall_estimate = max(0, frame.mono_ns + self._estimate_offset_at(clock, frame.mono_ns))
        clock.last_arrival_wall_ns = max(clock.last_arrival_wall_ns, wall_estimate)
        return wall_estimate

    def _drain_heap(self, stream_id: str, upto_mono_ns: int, *, enforce_backpressure: bool) -> int:
        heap = self._heaps.get(stream_id)
        if not heap:
            return 0
        clock = self._clocks[stream_id]
        blobs_enqueued = 0
        while heap and heap[0][0] <= upto_mono_ns:
            _, _, frame = heapq.heappop(heap)
            offset = self._estimate_offset_at(clock, frame.mono_ns)
            wall_corrected = max(clock.last_drained_wall_ns, max(0, frame.mono_ns + offset))
            clock.last_drained_wall_ns = wall_corrected
            blobs_enqueued += self._enqueue_released_frame(
                frame, wall_corrected, late=False, enforce_backpressure=enforce_backpressure
            )
        prune_idx = bisect_right(clock.slew_history, clock.watermark_ns, key=lambda item: item[0])
        if prune_idx > 1:
            del clock.slew_history[: prune_idx - 1]
        return blobs_enqueued

    def _enqueue_released_frame(
        self,
        frame: StreamFrame,
        wall_corrected: int,
        *,
        late: bool,
        enforce_backpressure: bool,
    ) -> int:
        if frame.sample_count > 0:
            self._buffer_sensor_frame(
                frame, wall_corrected, late=late, enforce_backpressure=enforce_backpressure
            )
            return 0
        end_ns = frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns
        policy = self._resolve_policy(
            frame.stream_id, frame.channel_id, frame.media_type, frame.metadata
        )
        item = _WalBlobItem(
            stream_id=frame.stream_id,
            channel_id=frame.channel_id,
            media_type=frame.media_type,
            payload=frame.payload,
            mono_start_ns=frame.mono_ns,
            mono_end_ns=end_ns,
            wall_corrected=wall_corrected,
            backpressure_policy=policy,
            is_keyframe=_frame_is_keyframe(frame),
            is_visual=_is_visual_media(frame.media_type),
        )
        self._enqueue_or_commit(item, enforce_backpressure=enforce_backpressure)
        return 1

    def _commit_single_frame(
        self,
        frame: StreamFrame,
        wall_corrected: int,
        *,
        late: bool,
        enforce_backpressure: bool,
    ) -> None:
        if frame.sample_count == 0:
            self._enqueue_released_frame(
                frame, wall_corrected, late=late, enforce_backpressure=enforce_backpressure
            )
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
        policy = self._resolve_policy(
            frame.stream_id, frame.channel_id, frame.media_type, frame.metadata
        )
        item = _WalChunkItem(
            stream_id=frame.stream_id,
            channel_id=frame.channel_id,
            media_type=frame.media_type,
            sample_rate_hz=frame.sample_rate_hz,
            axis_count=frame.axis_count,
            chunk=chunk,
            backpressure_policy=policy,
            is_keyframe=_frame_is_keyframe(frame),
            is_visual=_is_visual_media(frame.media_type),
        )
        self._enqueue_or_commit(item, enforce_backpressure=enforce_backpressure)

    def _buffer_sensor_frame(
        self,
        frame: StreamFrame,
        wall_corrected: int,
        *,
        late: bool,
        enforce_backpressure: bool,
    ) -> None:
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
            self._flush_channel_buffer(buf, enforce_backpressure=enforce_backpressure)

    def _flush_channel_buffer(self, buf: _ChannelBuffer, *, enforce_backpressure: bool) -> int:
        if not buf.frames:
            return 0
        payloads: list[bytes] = []
        wall_parts: list[NDArray[np.int64]] = []
        prev_wall = buf.last_wall_ns
        any_late = False
        any_keyframe = False
        for frame, wall_corrected, late in buf.frames:
            payloads.append(frame.payload)
            raw_walls = wall_corrected + _step_wall_ns(frame, buf.sample_rate_hz)
            if prev_wall > 0 and raw_walls[0] < prev_wall:
                raw_walls[0] = prev_wall
            clamped = np.maximum.accumulate(raw_walls)
            prev_wall = int(clamped[-1])
            wall_parts.append(clamped)
            any_late = any_late or late
            any_keyframe = any_keyframe or _frame_is_keyframe(frame)
        buf.last_wall_ns = prev_wall
        merged_walls = np.ascontiguousarray(np.concatenate(wall_parts), dtype="<i8")
        first_frame = buf.frames[0][0]
        last_mono = buf.last_mono_ns
        frame_count = len(buf.frames)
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
        policy = self._resolve_policy(buf.stream_id, buf.channel_id, buf.media_type)
        item = _WalChunkItem(
            stream_id=buf.stream_id,
            channel_id=buf.channel_id,
            media_type=buf.media_type,
            sample_rate_hz=buf.sample_rate_hz,
            axis_count=buf.axis_count,
            chunk=chunk,
            backpressure_policy=policy,
            is_keyframe=any_keyframe,
            is_visual=_is_visual_media(buf.media_type),
            frame_count=frame_count,
        )
        buf.frames.clear()
        buf.sample_count = 0
        self._enqueue_or_commit(item, enforce_backpressure=enforce_backpressure)
        return 1

    def _enqueue_flush_locked(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> tuple[tuple[str, ...], int, int]:
        target_streams = (
            (nonempty_text(stream_id, "stream_id"),)
            if stream_id is not None
            else tuple(self._clocks)
        )
        with self._wal_cond:
            blobs_before = self._committed_blobs_total
            chunks_before = self._committed_chunks_total
        for sid in target_streams:
            if sid not in self._clocks:
                continue
            upto = self._clocks[sid].max_mono_ns if before_mono_ns is None else before_mono_ns
            if upto >= 0:
                self._drain_heap(sid, upto, enforce_backpressure=False)
        for (sid, _cid), buf in list(self._sensor_buffers.items()):
            if sid not in target_streams or not buf.frames:
                continue
            if before_mono_ns is None or buf.first_mono_ns <= before_mono_ns:
                self._flush_channel_buffer(buf, enforce_backpressure=False)
        return target_streams, blobs_before, chunks_before

    def _finish_flush_report(
        self, target_streams: tuple[str, ...], blobs_before: int, chunks_before: int
    ) -> EvidenceFlushReport:
        self._wait_wal_drained()
        with self._wal_cond:
            blobs_after = self._committed_blobs_total
            chunks_after = self._committed_chunks_total
            watermarks = {
                sid: self._durable_watermarks[sid]
                for sid in target_streams
                if sid in self._durable_watermarks and self._durable_watermarks[sid] >= 0
            }
        return EvidenceFlushReport(
            sensor_chunks_committed=chunks_after - chunks_before,
            blobs_committed=blobs_after - blobs_before,
            durable_watermarks_ns=watermarks,
        )

    def flush(
        self,
        stream_id: str | None = None,
        *,
        before_mono_ns: int | None = None,
    ) -> EvidenceFlushReport:
        """Drain reorder heaps, flush buffered sensor chunks, and drain async WAL writes."""
        with self._lock:
            if self._closed:
                raise StorageError("evidence axis is closed", reason="closed", stage="flush")
            target_streams, blobs_before, chunks_before = self._enqueue_flush_locked(
                stream_id, before_mono_ns=before_mono_ns
            )
        return self._finish_flush_report(target_streams, blobs_before, chunks_before)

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
            if self._closed:
                raise StorageError("evidence axis is closed", reason="closed", stage="seal")
            self._enqueue_flush_locked(sid, before_mono_ns=mono_end_ns)
            chan_meta_snapshot = {
                cid: dict(meta)
                for (m_sid, cid), meta in self._channel_metadata.items()
                if m_sid == sid
            }
        # Wait for WAL durability outside self._lock so concurrent ingest() stays unblocked.
        self._wait_wal_drained()
        # Load durable stream_blobs so blob links survive process restarts & overlapping spans.
        durable_rows = self._store.load_stream_blobs(sid, mono_start_ns, mono_end_ns)
        matched_by_key: dict[tuple[str, str, int], _PendingBlobRef] = {
            (bid, ch_id, m_s): _PendingBlobRef(
                blob_id=bid,
                channel_id=ch_id,
                media_type=mtype,
                mono_start_ns=m_s,
                mono_end_ns=m_e,
                wall_start_ns=w_s,
                wall_end_ns=w_e,
            )
            for bid, ch_id, mtype, m_s, m_e, w_s, w_e in durable_rows
        }
        with self._wal_cond:
            pending = list(self._pending_blobs.get(sid, ()))
        for ref in pending:
            if ref.mono_end_ns >= mono_start_ns and ref.mono_start_ns <= mono_end_ns:
                matched_by_key.setdefault((ref.blob_id, ref.channel_id, ref.mono_start_ns), ref)
        matched = list(matched_by_key.values())

        matched.sort(key=lambda item: (item.mono_start_ns, item.mono_end_ns, item.channel_id))
        window = self.load_window(sid, mono_start_ns, mono_end_ns)
        wall_starts = [item.wall_start_ns for item in matched] + [
            sl.wall_start_ns for sl in window.values() if sl.wall_start_ns > 0
        ]
        wall_ends = [item.wall_end_ns for item in matched] + [
            sl.wall_end_ns for sl in window.values() if sl.wall_end_ns > 0
        ]
        wall_start, wall_end = self._resolve_span_wall_window(
            sid, mono_start_ns, mono_end_ns, wall_starts, wall_ends
        )
        rollups_list: list[ChannelRollupRow] = []
        for cid, sl in window.items():
            meta = chan_meta_snapshot.get(cid)
            rollup = _compute_rollup(resolved_id, cid, sl, extra_metadata=meta)
            if rollup is not None:
                rollups_list.append(rollup)
            elif meta:
                rollups_list.append(
                    ChannelRollupRow(
                        span_id=resolved_id,
                        channel_id=cid,
                        mean=(),
                        std=(),
                        minimum=(),
                        maximum=(),
                        p95=(),
                        summary=dict(meta),
                    )
                )
        rollups = tuple(rollups_list)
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
        if matched:
            matched_ids = {id(r) for r in matched}
            with self._wal_cond:
                if sid in self._pending_blobs:
                    self._pending_blobs[sid] = [
                        r for r in self._pending_blobs[sid] if id(r) not in matched_ids
                    ]
        return written

    def _resolve_span_wall_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        wall_starts: Sequence[int],
        wall_ends: Sequence[int],
    ) -> tuple[int, int]:
        if wall_starts:
            start = min(wall_starts)
            return start, (max(wall_ends) if wall_ends else start)
        offset_ns: int | None = None
        with self._lock:
            clock_state = self._clocks.get(stream_id)
            if clock_state is not None:
                offset_ns = clock_state.offset_cur_ns
        if offset_ns is not None:
            start = max(0, mono_start_ns + offset_ns)
            return start, max(start, mono_end_ns + offset_ns)
        now_wall = time.time_ns()
        return now_wall, now_wall + max(0, mono_end_ns - mono_start_ns)

    def _attach_resolved_blob_paths(self, result: dict[str, ChannelSlice]) -> None:
        for cid, sl in list(result.items()):
            if not sl.blob_ids:
                continue
            resolved_paths = {
                bid: str(p) for bid in sl.blob_ids if (p := self._store.blob_path(bid)) is not None
            }
            if not resolved_paths:
                continue
            merged_rollup = dict(sl.rollup) if isinstance(sl.rollup, Mapping) else {}
            existing_paths = merged_rollup.get("asset_paths")
            if isinstance(existing_paths, Mapping):
                combined_paths = dict(existing_paths)
                combined_paths.update(resolved_paths)
            else:
                combined_paths = resolved_paths
            merged_rollup["asset_paths"] = combined_paths
            result[cid] = replace(sl, rollup=merged_rollup)

    def _load_window_blobs_merged(
        self, sid: str, mono_start_ns: int, mono_end_ns: int
    ) -> list[SpanBlobLink]:
        sealed_blob_rows = self._store.load_blobs_for_window(sid, mono_start_ns, mono_end_ns)
        merged_links: dict[tuple[str, str, int], SpanBlobLink] = {
            (link.blob_id, link.channel_id, link.mono_start_ns): link for link in sealed_blob_rows
        }
        load_sb = getattr(self._store, "load_stream_blobs", None)
        if callable(load_sb):
            for bid, ch_id, mtype, m_s, m_e, w_s, w_e in load_sb(sid, mono_start_ns, mono_end_ns):
                merged_links.setdefault(
                    (bid, ch_id, m_s),
                    SpanBlobLink(
                        blob_id=bid,
                        channel_id=ch_id,
                        media_type=mtype,
                        mono_start_ns=m_s,
                        mono_end_ns=m_e,
                        wall_start_ns=w_s,
                        wall_end_ns=w_e,
                        span_id="",
                    ),
                )
        with self._wal_cond:
            pending_refs = list(self._pending_blobs.get(sid, ()))
        for ref in pending_refs:
            if ref.mono_end_ns >= mono_start_ns and ref.mono_start_ns <= mono_end_ns:
                merged_links.setdefault(
                    (ref.blob_id, ref.channel_id, ref.mono_start_ns),
                    SpanBlobLink(
                        blob_id=ref.blob_id,
                        channel_id=ref.channel_id,
                        media_type=ref.media_type,
                        mono_start_ns=ref.mono_start_ns,
                        mono_end_ns=ref.mono_end_ns,
                        wall_start_ns=ref.wall_start_ns,
                        wall_end_ns=ref.wall_end_ns,
                        span_id="",
                    ),
                )
        return sorted(
            merged_links.values(),
            key=lambda item: (item.mono_start_ns, item.mono_end_ns, item.channel_id, item.blob_id),
        )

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
        with self._lock:
            if not self._closed:
                # Drain any reorder-heap or buffered sensor frames overlapping this live window.
                self._enqueue_flush_locked(sid, before_mono_ns=mono_end_ns)
        self._wait_wal_drained()
        channel_meta = self._store.load_channel_metadata(sid)
        chunks = self._store.load_sensor_chunks(sid, mono_start_ns, mono_end_ns, channels=channels)
        rollups = self._store.load_rollups_for_window(sid, mono_start_ns, mono_end_ns)
        blob_rows = self._load_window_blobs_merged(sid, mono_start_ns, mono_end_ns)

        by_channel: dict[str, list[StoredSensorChunk]] = {}
        for chunk in chunks:
            by_channel.setdefault(chunk.channel_id, []).append(chunk)
        with self._lock:
            live_meta = {
                cid: dict(meta)
                for (m_sid, cid), meta in self._channel_metadata.items()
                if m_sid == sid
            }

        def _rollup_with_meta(cid: str) -> dict[str, object] | None:
            return _merge_rollup_metadata(rollups.get(cid, ()), live_meta.get(cid))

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
                rollup=_rollup_with_meta(channel_id),
            )
        if blob_rows:
            _merge_blob_slices(
                blob_rows,
                result,
                mono_start_ns,
                mono_end_ns,
                channels,
                _rollup_with_meta,
            )
        self._attach_resolved_blob_paths(result)
        # Expose live unsealed metadata-only channels (e.g., face.detections) before span seal.
        for cid in live_meta:
            if cid in result or (channels is not None and cid not in channels):
                continue
            media_type, axis_count = channel_meta.get(cid, ("sensor/metadata", 1))
            meta_wall_s, meta_wall_e = self._resolve_span_wall_window(
                sid, mono_start_ns, mono_end_ns, (), ()
            )
            result[cid] = ChannelSlice(
                channel_id=cid,
                media_type=media_type,
                mono_start_ns=mono_start_ns,
                mono_end_ns=mono_end_ns,
                wall_start_ns=meta_wall_s,
                wall_end_ns=meta_wall_e,
                axis_count=1 if axis_count is None else axis_count,
                rollup=_rollup_with_meta(cid),
            )
        return result

    def get_span(self, span_id: str) -> EventSpan | None:
        """Fetch one sealed EventSpan by ID."""
        return self._store.get_span(span_id)

    def list_spans(
        self,
        *,
        stream_id: str | None = None,
        limit: int = 1000,
        newest_first: bool = False,
    ) -> tuple[EventSpan, ...]:
        """List sealed EventSpans in monotonic order (or newest-first when requested)."""
        strict_bool(newest_first, "newest_first")
        return self._store.list_spans(
            stream_id=stream_id,
            limit=limit,
            newest_first=newest_first,
        )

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
        self._wait_wal_drained()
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
        """Flush all pending buffered frames and stop the async WAL writer thread."""
        flush_error: Exception | None = None
        should_wait = False
        with self._lock:
            if self._closed:
                return
            try:
                self._enqueue_flush_locked()
                should_wait = True
            except Exception as exc:
                flush_error = exc
            finally:
                self._closed = True
                with self._wal_cond:
                    self._worker_stopping = True
                    self._wal_cond.notify_all()
        if should_wait:
            try:
                self._wait_wal_drained()
            except Exception as exc:
                if flush_error is None:
                    flush_error = exc
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join()
        if flush_error is not None:
            raise flush_error
