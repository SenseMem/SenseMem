"""Observation and event streams: live chunks, capture, audio, and vision."""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
)
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

from sensemem._resources import _CoalescingWorker
from sensemem._validation import positive_int, strict_bool
from sensemem.content import Blob, ContentAtom, ContentInput, content_atoms, snapshot_content
from sensemem.events import EventChunk
from sensemem.exceptions import SenseMemError, ValidationError
from sensemem.kernel.content import declared_atom_modality
from sensemem.kernel.temporal import resolved_reference_at
from sensemem.kernel.validation import optional_memory_type, validate_limit
from sensemem.memory import AsyncMemory, Memory
from sensemem.models.base import EventSegmentationBackend
from sensemem.records import LiveWindowSnapshot, MemoryRecord, SearchResult
from sensemem.spatial import ObservationContext
from sensemem.stream_values import (
    AcousticBoundary,
    ASRPartial,
    AudioBoundary,
    AudioStreamPacket,
    PCMChunk,
    SceneBoundary,
    StreamChunk,
    StreamCommit,
    StreamEvent,
    StreamInput,
    StreamPhase,
    VADPacket,
    VisionBoundary,
    VisionFrame,
    VisionPartial,
    VisionStreamPacket,
)
from sensemem.types import EventLevel, MemoryCategory, Modality

_T = TypeVar("_T")


@runtime_checkable
class StreamSink(Protocol):
    """Minimal synchronous target for live chunk ingestion and flushing."""

    def ingest_chunk(
        self, chunk: StreamChunk
    ) -> tuple[LiveWindowSnapshot, MemoryRecord | None]: ...

    def flush_stream(self, stream_id: str) -> MemoryRecord | None: ...


async def _await_uninterruptible(operation: Awaitable[_T]) -> _T:
    """Drain an already-started worker operation before letting cancellation propagate."""
    task = asyncio.ensure_future(operation)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not cancelled:
                raise
    if cancelled:
        if not task.cancelled():
            task.exception()
        raise asyncio.CancelledError
    return task.result()


def _safe_sync_prefetch(
    memory: Memory,
    query: ContentInput | None,
    *,
    limit: int,
    stream_id: str,
    level: EventLevel | None,
) -> tuple[SearchResult | None, str | None]:
    if query is None or (isinstance(query, str) and not query.strip()):
        return SearchResult(hits=()), None
    try:
        result = memory.search_events(
            query,
            limit=limit,
            level=level,
            stream_id=stream_id,
            include_live=True,
        )
    except SenseMemError as error:
        return None, error.code
    except Exception:
        return None, "retrieval_failed"
    return result, None


async def _safe_async_prefetch(
    memory: AsyncMemory,
    query: ContentInput | None,
    *,
    limit: int,
    stream_id: str,
    level: EventLevel | None,
) -> tuple[SearchResult | None, str | None]:
    if query is None or (isinstance(query, str) and not query.strip()):
        return SearchResult(hits=()), None
    try:
        result = await memory.search_events(
            query,
            limit=limit,
            level=level,
            stream_id=stream_id,
            include_live=True,
        )
    except SenseMemError as error:
        return None, error.code
    except Exception:
        return None, "retrieval_failed"
    return result, None


def ingest_live_stream(
    memory: Memory,
    chunks: Iterable[StreamChunk],
    *,
    prefetch: bool = False,
    prefetch_limit: int = 10,
    prefetch_level: EventLevel | None = None,
    flush: bool = True,
) -> Iterator[StreamCommit]:
    """Ingest a synchronous stream of StreamChunk values through ingest_chunk and flush_stream."""
    if not isinstance(memory, Memory):
        raise ValidationError("memory must be a Memory")
    if isinstance(chunks, (str, bytes, StreamChunk)):
        raise ValidationError("chunks must be an iterable of StreamChunk values")
    strict_bool(prefetch, "prefetch")
    strict_bool(flush, "flush")
    validate_limit(prefetch_limit, maximum=100)
    seen_streams: list[str] = []
    for chunk in chunks:
        if not isinstance(chunk, StreamChunk):
            raise ValidationError("chunks must contain StreamChunk values")
        if chunk.stream_id not in seen_streams:
            seen_streams.append(chunk.stream_id)
        snapshot, sealed = memory.ingest_chunk(chunk)
        if sealed is None:
            continue
        query = chunk.text.strip() or snapshot.summary or None
        found, error = (
            _safe_sync_prefetch(
                memory,
                query,
                limit=prefetch_limit,
                stream_id=chunk.stream_id,
                level=prefetch_level,
            )
            if prefetch
            else (SearchResult(hits=()), None)
        )
        yield StreamCommit(
            record=sealed,
            prefetch=found,
            retrieval_error=error,
            stream_id=chunk.stream_id,
        )
    if flush:
        for stream_id in seen_streams:
            flushed = memory.flush_stream(stream_id)
            if flushed is None:
                continue
            found, error = (
                _safe_sync_prefetch(
                    memory,
                    flushed.content,
                    limit=prefetch_limit,
                    stream_id=stream_id,
                    level=prefetch_level,
                )
                if prefetch
                else (SearchResult(hits=()), None)
            )
            yield StreamCommit(
                record=flushed,
                prefetch=found,
                retrieval_error=error,
                stream_id=stream_id,
            )


async def ingest_live_async_stream(
    memory: AsyncMemory,
    chunks: AsyncIterable[StreamChunk],
    *,
    prefetch: bool = False,
    prefetch_limit: int = 10,
    prefetch_level: EventLevel | None = None,
    flush: bool = True,
) -> AsyncIterator[StreamCommit]:
    """Ingest an async stream of StreamChunk values through ingest_chunk and flush_stream."""
    if not isinstance(memory, AsyncMemory):
        raise ValidationError("memory must be an AsyncMemory")
    if not isinstance(chunks, AsyncIterable):
        raise ValidationError("chunks must be an async iterable of StreamChunk values")
    strict_bool(prefetch, "prefetch")
    strict_bool(flush, "flush")
    validate_limit(prefetch_limit, maximum=100)
    seen_streams: list[str] = []
    async for chunk in chunks:
        if not isinstance(chunk, StreamChunk):
            raise ValidationError("chunks must contain StreamChunk values")
        if chunk.stream_id not in seen_streams:
            seen_streams.append(chunk.stream_id)
        snapshot, sealed = await memory.ingest_chunk(chunk)
        if sealed is None:
            continue
        query = chunk.text.strip() or snapshot.summary or None
        found, error = (
            await _safe_async_prefetch(
                memory,
                query,
                limit=prefetch_limit,
                stream_id=chunk.stream_id,
                level=prefetch_level,
            )
            if prefetch
            else (SearchResult(hits=()), None)
        )
        yield StreamCommit(
            record=sealed,
            prefetch=found,
            retrieval_error=error,
            stream_id=chunk.stream_id,
        )
    if flush:
        for stream_id in seen_streams:
            flushed = await memory.flush_stream(stream_id)
            if flushed is None:
                continue
            found, error = (
                await _safe_async_prefetch(
                    memory,
                    flushed.content,
                    limit=prefetch_limit,
                    stream_id=stream_id,
                    level=prefetch_level,
                )
                if prefetch
                else (SearchResult(hits=()), None)
            )
            yield StreamCommit(
                record=flushed,
                prefetch=found,
                retrieval_error=error,
                stream_id=stream_id,
            )


@dataclass(slots=True)
class _AudioStreamState:
    pcm: bytearray
    sample_rate_hz: int | None = None
    channels: int | None = None
    sample_width_bytes: int | None = None
    transcript: str = ""
    occurred_at: datetime | None = None


@dataclass(slots=True)
class _VisionStreamState:
    image: Blob | None = None
    description: str = ""
    occurred_at: datetime | None = None
    last_occurred_at: datetime | None = None


class _LiveSearchPrefetch:
    """Coalesce evolving omni query snapshots into one in-flight search_events call."""

    def __init__(
        self,
        memory: AsyncMemory,
        *,
        limit: int = 10,
        stream_id: str | None = None,
    ) -> None:
        self._memory = memory
        self._limit = limit
        self._stream_id = stream_id
        self._coalescer: _CoalescingWorker[ContentInput, SearchResult] = _CoalescingWorker(
            self._retrieve,
            name="prefetch",
            snapshot=snapshot_content,
            cancel_on_close=False,
            discard_stale_results=False,
            shield_finalize=True,
        )

    def submit(self, query: ContentInput) -> int:
        return self._coalescer.submit(query)

    async def finalize(self, query: ContentInput | None = None) -> SearchResult:
        return await self._coalescer.finalize(query)

    async def close(self) -> None:
        await self._coalescer.close()

    async def _retrieve(self, _revision: int, query: ContentInput) -> SearchResult:
        return await self._memory.search_events(
            query,
            limit=self._limit,
            stream_id=self._stream_id,
            include_live=True,
        )


class AsyncCaptureStream:
    """Reduce associated capture streams into retrieval and durable memories."""

    def __init__(
        self,
        memory: AsyncMemory,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        max_streams: int = 32,
        capture: bool = False,
    ) -> None:
        if not isinstance(memory, AsyncMemory):
            raise ValidationError("memory must be an AsyncMemory")
        validate_limit(limit, maximum=100)
        if not isinstance(capture, bool):
            raise ValidationError("capture must be a boolean")
        self._memory = memory
        self._limit = limit
        self._memory_type = optional_memory_type(memory_type)
        self._reference_at = resolved_reference_at(reference_at)
        self._max_streams = positive_int(max_streams, "max_streams")
        self._capture = capture

    async def consume(
        self,
        events: AsyncIterable[StreamEvent],
    ) -> AsyncGenerator[StreamCommit, None]:
        """Yield only final observations; partials, cancellation, and EOF never write."""
        if not isinstance(events, AsyncIterable):
            raise ValidationError("events must be an async iterable of StreamEvent values")
        prefetches: dict[str, _LiveSearchPrefetch] = {}
        try:
            async for event in events:
                if not isinstance(event, StreamEvent):
                    raise ValidationError("events must contain StreamEvent values")
                commit = await self._handle_event(prefetches, event)
                if commit is not None:
                    yield commit
        finally:
            for prefetch in tuple(prefetches.values()):
                await prefetch.close()

    async def _handle_event(
        self,
        prefetches: dict[str, _LiveSearchPrefetch],
        event: StreamEvent,
    ) -> StreamCommit | None:
        stream_id = event.stream_id
        if event.phase is StreamPhase.UPDATE:
            prefetch = self._prefetch_for(prefetches, stream_id)
            assert event.item is not None and not isinstance(event.item, StreamInput)
            if not self._capture:
                prefetch.submit(event.item)
            return None
        if event.phase is StreamPhase.CANCEL:
            cancelled = prefetches.pop(stream_id, None)
            if cancelled is not None:
                await cancelled.close()
            return None
        assert event.item is not None
        prefetch = self._prefetch_for(prefetches, stream_id)
        item = event.item
        retrieval_error: Exception | None = None
        retrieval: SearchResult | None = None
        if not self._capture:
            try:
                retrieval = await prefetch.finalize(self._final_query(item))
            except Exception as error:
                retrieval_error = error
                await prefetch.close()
        prefetches.pop(stream_id, None)
        record = await _await_uninterruptible(
            self._memory._write_stream_item(item, capture=self._capture)
        )
        if retrieval_error is not None:
            return StreamCommit(
                record=record,
                prefetch=None,
                retrieval_error=(
                    retrieval_error.code
                    if isinstance(retrieval_error, SenseMemError)
                    else "retrieval_failed"
                ),
                stream_id=stream_id,
                pending_settlement=self._capture,
            )
        return StreamCommit(
            record=record,
            prefetch=retrieval,
            stream_id=stream_id,
            pending_settlement=self._capture,
        )

    def _prefetch_for(
        self,
        prefetches: dict[str, _LiveSearchPrefetch],
        stream_id: str,
    ) -> _LiveSearchPrefetch:
        prefetch = prefetches.get(stream_id)
        if prefetch is not None:
            return prefetch
        if len(prefetches) >= self._max_streams:
            raise ValidationError("capture stream exceeds max_streams")
        prefetch = _LiveSearchPrefetch(self._memory, limit=self._limit)
        prefetches[stream_id] = prefetch
        return prefetch

    def _final_query(self, entry: ContentInput | StreamInput) -> ContentInput:
        if not isinstance(entry, StreamInput) or (
            entry.transcript is None and entry.description is None
        ):
            return entry.content if isinstance(entry, StreamInput) else entry
        capabilities = self._memory.capabilities.embedding
        if Modality.TEXT not in capabilities:
            return entry.content
        routed: list[ContentAtom] = [
            value for value in (entry.transcript, entry.description) if value is not None
        ]
        for atom in content_atoms(entry.content):
            modality = declared_atom_modality(atom)
            if (
                modality is Modality.AUDIO
                and entry.transcript is not None
                and modality not in capabilities
            ):
                continue
            if (
                modality in {Modality.IMAGE, Modality.VIDEO}
                and entry.description is not None
                and modality not in capabilities
            ):
                continue
            routed.append(atom)
        return routed[0] if len(routed) == 1 else tuple(routed)


StreamContext = ObservationContext | Callable[[], ObservationContext | None] | None


class AsyncEventStream:
    """Route timed EventChunk windows through the SenseMem 2.0 dual-rate event engine."""

    def __init__(
        self,
        memory: AsyncMemory,
        *,
        segmenter: EventSegmentationBackend | None = None,
        limit: int = 10,
        context: StreamContext = None,
        reference_at: datetime | None = None,
        max_streams: int = 32,
        max_chunks: int = 32,
        max_buffer_bytes: int = 64 * 1024 * 1024,
        max_pending_bytes: int = 64 * 1024 * 1024,
        capture: bool = False,
        checkpoint_path: Path | None = None,
    ) -> None:
        if not isinstance(memory, AsyncMemory):
            raise ValidationError("memory must be an AsyncMemory")
        validate_limit(limit, maximum=100)
        if segmenter is not None and not isinstance(segmenter, EventSegmentationBackend):
            raise ValidationError("segmenter must be an EventSegmentationBackend")
        if checkpoint_path is not None and not isinstance(checkpoint_path, Path):
            raise ValidationError("checkpoint_path must be a Path")
        positive_int(max_streams, "max_streams")
        positive_int(max_chunks, "max_chunks")
        positive_int(max_buffer_bytes, "max_buffer_bytes")
        positive_int(max_pending_bytes, "max_pending_bytes")
        self._memory = memory
        self._limit = limit
        self._capture = strict_bool(capture, "capture")
        self._seen_streams: list[str] = []
        self._queued: list[EventChunk] = []
        self._positions: dict[str, datetime] = {}

    @property
    def positions(self) -> dict[str, datetime]:
        return dict(self._positions)

    async def append(self, chunk: EventChunk) -> None:
        if not isinstance(chunk, EventChunk):
            raise ValidationError("chunks must contain EventChunk values")
        self._queued.append(chunk)
        self._positions[chunk.stream_id] = chunk.occurred_end
        if chunk.stream_id not in self._seen_streams:
            self._seen_streams.append(chunk.stream_id)

    async def process(self, *, end_of_stream: bool = False) -> AsyncIterator[StreamCommit]:
        strict_bool(end_of_stream, "end_of_stream")
        while self._queued:
            chunk = self._queued.pop(0)
            stream_chunk = StreamChunk(
                stream_id=chunk.stream_id,
                occurred_at=chunk.occurred_at,
                occurred_end=chunk.occurred_end,
                media=chunk.media,
            )
            _snapshot, sealed = await self._memory.ingest_chunk(stream_chunk)
            if sealed is not None:
                yield await self._commit_for(sealed, chunk.stream_id)
        if end_of_stream:
            for stream_id in tuple(self._seen_streams):
                flushed = await self._memory.flush_stream(stream_id)
                if flushed is not None:
                    yield await self._commit_for(flushed, stream_id)

    async def consume(self, chunks: AsyncIterable[EventChunk]) -> AsyncIterator[StreamCommit]:
        if not isinstance(chunks, AsyncIterable):
            raise ValidationError("chunks must be an async iterable of EventChunk values")
        async for chunk in chunks:
            await self.append(chunk)
            async for commit in self.process(end_of_stream=False):
                yield commit
        async for commit in self.process(end_of_stream=True):
            yield commit

    async def _commit_for(self, record: MemoryRecord, stream_id: str) -> StreamCommit:
        if self._capture:
            return StreamCommit(
                record=record,
                prefetch=None,
                stream_id=stream_id,
                pending_settlement=True,
            )
        found, error = await _safe_async_prefetch(
            self._memory,
            record.content,
            limit=self._limit,
            stream_id=stream_id,
            level=None,
        )
        return StreamCommit(
            record=record,
            prefetch=found,
            retrieval_error=error,
            stream_id=stream_id,
        )


def _stream_context(context: StreamContext) -> Callable[[], ObservationContext | None]:
    if context is None:
        return lambda: None
    if isinstance(context, ObservationContext):
        return lambda: context
    if not callable(context):
        raise ValidationError("context must be an ObservationContext or a callable returning one")
    return context


class AsyncAudioStream:
    """Normalize PCM, VAD, ASR, and acoustic boundaries into associated capture events."""

    def __init__(
        self,
        memory: AsyncMemory,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        context: StreamContext = None,
        reference_at: datetime | None = None,
        max_streams: int = 32,
        capture: bool = False,
    ) -> None:
        if not isinstance(memory, AsyncMemory):
            raise ValidationError("memory must be an AsyncMemory")
        self._max_streams = positive_int(max_streams, "max_streams")
        self._written_type = optional_memory_type(memory_type) or MemoryCategory.SEMANTIC
        self._context = _stream_context(context)
        capabilities = memory.capabilities.embedding
        self._native_audio = Modality.AUDIO in capabilities
        self._native_text = Modality.TEXT in capabilities
        self._max_pcm_bytes = memory._max_asset_bytes - 44
        self._capture = AsyncCaptureStream(
            memory,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            max_streams=max_streams,
            capture=capture,
        )

    async def consume(
        self,
        packets: AsyncIterable[AudioStreamPacket],
    ) -> AsyncIterator[StreamCommit]:
        """Yield one associated commit for each VAD or acoustic end boundary."""
        if not isinstance(packets, AsyncIterable):
            raise ValidationError("packets must be an async iterable of audio stream values")
        async for commit in self._capture.consume(self._events(packets)):
            yield commit

    async def _events(
        self,
        packets: AsyncIterable[AudioStreamPacket],
    ) -> AsyncIterator[StreamEvent]:
        states: dict[str, _AudioStreamState] = {}
        async for packet in packets:
            event = self._handle_packet(states, packet)
            if event is not None:
                yield event

    def _handle_packet(
        self,
        states: dict[str, _AudioStreamState],
        packet: AudioStreamPacket,
    ) -> StreamEvent | None:
        if not isinstance(packet, (PCMChunk, VADPacket, ASRPartial, AcousticBoundary)):
            raise ValidationError("packets contain an invalid audio stream value")
        stream_id = packet.stream_id
        if isinstance(packet, AcousticBoundary):
            return self._handle_boundary(states, packet)
        if isinstance(packet, VADPacket):
            if not packet.active:
                return self._finish(states, stream_id, packet.occurred_at)
            self._state_for(states, stream_id, packet.occurred_at)
            return None
        state = self._state_for(states, stream_id, packet.occurred_at)
        if isinstance(packet, ASRPartial):
            state.transcript = packet.text
        else:
            self._append_pcm(state, packet)
        query = self._query(state)
        return None if query is None else StreamEvent(StreamPhase.UPDATE, query, stream_id)

    def _handle_boundary(
        self,
        states: dict[str, _AudioStreamState],
        packet: AcousticBoundary,
    ) -> StreamEvent | None:
        stream_id = packet.stream_id
        if packet.boundary is AudioBoundary.CANCEL:
            states.pop(stream_id, None)
            return StreamEvent(StreamPhase.CANCEL, stream_id=stream_id)
        if packet.boundary is AudioBoundary.END:
            return self._finish(states, stream_id, packet.occurred_at)
        current = states.get(stream_id)
        if current is not None and (current.pcm or current.transcript):
            raise ValidationError("audio stream started before its prior boundary")
        if current is None:
            self._state_for(states, stream_id, packet.occurred_at)
        else:
            current.occurred_at = packet.occurred_at
        return None

    def _state_for(
        self,
        states: dict[str, _AudioStreamState],
        stream_id: str,
        occurred_at: datetime | None,
    ) -> _AudioStreamState:
        state = states.get(stream_id)
        if state is not None:
            if state.occurred_at is None:
                state.occurred_at = occurred_at
            return state
        if len(states) >= self._max_streams:
            raise ValidationError("audio stream exceeds max_streams")
        state = _AudioStreamState(bytearray(), occurred_at=occurred_at)
        states[stream_id] = state
        return state

    def _append_pcm(self, state: _AudioStreamState, packet: PCMChunk) -> None:
        sample_format = (
            packet.sample_rate_hz,
            packet.channels,
            packet.sample_width_bytes,
        )
        current_format = (
            state.sample_rate_hz,
            state.channels,
            state.sample_width_bytes,
        )
        if state.sample_rate_hz is None:
            state.sample_rate_hz, state.channels, state.sample_width_bytes = sample_format
        elif current_format != sample_format:
            raise ValidationError("PCM format changed before an audio boundary")
        if len(state.pcm) + len(packet.data) > self._max_pcm_bytes:
            raise ValidationError("PCM stream exceeds the local asset size limit")
        state.pcm.extend(packet.data)

    def _query(self, state: _AudioStreamState) -> ContentInput | None:
        if self._native_audio and state.pcm:
            audio = _pcm_blob(state)
            if self._native_text and state.transcript:
                return (state.transcript, audio)
            return audio
        return state.transcript or None

    def _finish(
        self,
        states: dict[str, _AudioStreamState],
        stream_id: str,
        occurred_end: datetime | None,
    ) -> StreamEvent | None:
        state = states.pop(stream_id, None)
        if state is None:
            return None
        occurred_at, occurred_end = _audio_interval(state, occurred_end)
        context = self._context()
        if state.pcm:
            item = StreamInput(
                _pcm_blob(state),
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                memory_type=self._written_type,
                context=context,
                transcript=state.transcript or None,
            )
        elif state.transcript:
            item = StreamInput(
                state.transcript,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                memory_type=self._written_type,
                context=context,
            )
        else:
            return StreamEvent(StreamPhase.CANCEL, stream_id=stream_id)
        return StreamEvent(StreamPhase.FINAL, item, stream_id)


class AsyncVisionStream:
    """Normalize image frames, visual descriptions, and scene boundaries."""

    def __init__(
        self,
        memory: AsyncMemory,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        context: StreamContext = None,
        reference_at: datetime | None = None,
        max_streams: int = 32,
        capture: bool = False,
    ) -> None:
        if not isinstance(memory, AsyncMemory):
            raise ValidationError("memory must be an AsyncMemory")
        self._memory = memory
        self._max_streams = positive_int(max_streams, "max_streams")
        self._written_type = optional_memory_type(memory_type) or MemoryCategory.SEMANTIC
        self._context = _stream_context(context)
        capabilities = memory.capabilities.embedding
        self._native_image = Modality.IMAGE in capabilities
        self._native_text = Modality.TEXT in capabilities
        self._capture = AsyncCaptureStream(
            memory,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            max_streams=max_streams,
            capture=capture,
        )
        self._capture_mode = capture

    async def consume(
        self,
        packets: AsyncIterable[VisionStreamPacket],
    ) -> AsyncIterator[StreamCommit]:
        """Yield one associated commit for each completed visual scene."""
        if not isinstance(packets, AsyncIterable):
            raise ValidationError("packets must be an async iterable of vision stream values")
        async for commit in self._capture.consume(self._events(packets)):
            yield commit

    async def _events(
        self,
        packets: AsyncIterable[VisionStreamPacket],
    ) -> AsyncIterator[StreamEvent]:
        states: dict[str, _VisionStreamState] = {}
        async for packet in packets:
            event = await self._handle_packet(states, packet)
            if event is not None:
                yield event

    async def _handle_packet(
        self,
        states: dict[str, _VisionStreamState],
        packet: VisionStreamPacket,
    ) -> StreamEvent | None:
        if not isinstance(packet, (VisionFrame, VisionPartial, SceneBoundary)):
            raise ValidationError("packets contain an invalid vision stream value")
        stream_id = packet.stream_id
        if isinstance(packet, SceneBoundary):
            return await self._handle_boundary(states, packet)
        state = self._state_for(states, stream_id, packet.occurred_at)
        if isinstance(packet, VisionPartial):
            state.description = packet.text
        else:
            state.image = packet.image
        query = self._query(state)
        return None if query is None else StreamEvent(StreamPhase.UPDATE, query, stream_id)

    async def _handle_boundary(
        self,
        states: dict[str, _VisionStreamState],
        packet: SceneBoundary,
    ) -> StreamEvent | None:
        stream_id = packet.stream_id
        if packet.boundary is VisionBoundary.CANCEL:
            states.pop(stream_id, None)
            return StreamEvent(StreamPhase.CANCEL, stream_id=stream_id)
        if packet.boundary is VisionBoundary.END:
            return await self._finish(states, stream_id, packet.occurred_at)
        current = states.get(stream_id)
        if current is not None and (current.image is not None or current.description):
            raise ValidationError("vision stream started before its prior boundary")
        if current is None:
            self._state_for(states, stream_id, packet.occurred_at)
        else:
            current.occurred_at = packet.occurred_at
            current.last_occurred_at = packet.occurred_at
        return None

    def _state_for(
        self,
        states: dict[str, _VisionStreamState],
        stream_id: str,
        occurred_at: datetime | None,
    ) -> _VisionStreamState:
        state = states.get(stream_id)
        if state is None:
            if len(states) >= self._max_streams:
                raise ValidationError("vision stream exceeds max_streams")
            state = _VisionStreamState(occurred_at=occurred_at)
            states[stream_id] = state
        elif state.occurred_at is None:
            state.occurred_at = occurred_at
        if occurred_at is not None:
            state.last_occurred_at = occurred_at
        return state

    def _query(self, state: _VisionStreamState) -> ContentInput | None:
        if self._native_image and state.image is not None:
            if self._native_text and state.description:
                return (state.description, state.image)
            return state.image
        return state.description or None

    async def _finish(
        self,
        states: dict[str, _VisionStreamState],
        stream_id: str,
        occurred_end: datetime | None,
    ) -> StreamEvent | None:
        state = states.pop(stream_id, None)
        if state is None:
            return None
        occurred_end = occurred_end or state.last_occurred_at
        if (
            not self._capture_mode
            and state.image is not None
            and not state.description
            and not self._native_image
            and self._native_text
        ):
            description = await self._memory._describe_image_if_configured(state.image)
            if description is not None:
                state.description = description
        context = self._context()
        if state.image is not None:
            item = StreamInput(
                state.image,
                occurred_at=state.occurred_at,
                occurred_end=occurred_end,
                memory_type=self._written_type,
                context=context,
                description=state.description or None,
            )
        elif state.description:
            item = StreamInput(
                state.description,
                occurred_at=state.occurred_at,
                occurred_end=occurred_end,
                memory_type=self._written_type,
                context=context,
            )
        else:
            return StreamEvent(StreamPhase.CANCEL, stream_id=stream_id)
        return StreamEvent(StreamPhase.FINAL, item, stream_id)


def _pcm_blob(state: _AudioStreamState) -> Blob:
    assert (
        state.sample_rate_hz is not None
        and state.channels is not None
        and state.sample_width_bytes is not None
    )
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(state.channels)
        audio.setsampwidth(state.sample_width_bytes)
        audio.setframerate(state.sample_rate_hz)
        audio.writeframes(state.pcm)
    return Blob(output.getvalue(), "audio/wav", "capture.wav")


def _audio_interval(
    state: _AudioStreamState,
    occurred_end: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    occurred_at = state.occurred_at
    if not state.pcm:
        return occurred_at, occurred_end
    assert (
        state.sample_rate_hz is not None
        and state.channels is not None
        and state.sample_width_bytes is not None
    )
    frames = len(state.pcm) // (state.channels * state.sample_width_bytes)
    duration = timedelta(seconds=frames / state.sample_rate_hz)
    if occurred_at is None and occurred_end is not None:
        occurred_at = occurred_end - duration
    elif occurred_at is not None and occurred_end is None:
        occurred_end = occurred_at + duration
    return occurred_at, occurred_end


__all__ = [
    "AsyncAudioStream",
    "AsyncCaptureStream",
    "AsyncEventStream",
    "AsyncVisionStream",
    "StreamCommit",
    "StreamContext",
    "StreamInput",
    "StreamSink",
    "ingest_live_async_stream",
    "ingest_live_stream",
]
