"""Route continuous stream chunks through SenseMem 2.0 ingest_chunk and flush_stream."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable

from sensemem import (
    AsyncMemory,
    EventChunk,
    MemoryRecord,
    SearchResult,
    SenseMemError,
    StreamChunk,
    StreamCommit,
    ValidationError,
)


class EventCapture:
    """One native stream routed through non-blocking live-window ingestion and flushing."""

    def __init__(
        self,
        memory: AsyncMemory,
        stream_id: str,
        work: asyncio.Event,
        observe: Callable[[StreamCommit], None] | None = None,
        changed: Callable[[], None] | None = None,
    ) -> None:
        self.memory = memory
        self.stream_id = stream_id
        self.work = work
        self.observe = observe
        self.state_changed = changed
        self.lock = asyncio.Lock()
        self.changed = asyncio.Event()
        self.pending: deque[StreamChunk] = deque()
        self.closed = False
        self.processing = False
        self.failure: SenseMemError | None = None
        self.task: asyncio.Task[None] | None = None

    async def _consume(self) -> None:
        while True:
            await self.changed.wait()
            self.changed.clear()
            ending = self.closed
            self.processing = True
            if self.state_changed is not None:
                self.state_changed()
            try:
                await self._drain_pending(ending=ending)
            except SenseMemError as error:
                self.failure = error
                return
            else:
                self.failure = None
            finally:
                self.processing = False
                if self.state_changed is not None:
                    self.state_changed()
            if ending:
                return

    async def _drain_pending(self, *, ending: bool) -> None:
        while self.pending:
            chunk = self.pending.popleft()
            _snapshot, sealed = await self.memory.ingest_chunk(chunk)
            if sealed is not None:
                self._emit(sealed)
        if ending:
            flushed = await self.memory.flush_stream(self.stream_id)
            if flushed is not None:
                self._emit(flushed)

    def _emit(self, record: MemoryRecord) -> None:
        self.work.set()
        if self.observe is not None:
            self.observe(
                StreamCommit(
                    record=record,
                    prefetch=SearchResult(hits=()),
                    stream_id=self.stream_id,
                )
            )

    def _start(self) -> None:
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._consume())

    async def push(self, chunk: EventChunk | StreamChunk) -> None:
        async with self.lock:
            if self.closed:
                raise ValidationError("the capture source is closed")
            stream_chunk = (
                chunk
                if isinstance(chunk, StreamChunk)
                else StreamChunk(
                    stream_id=self.stream_id,
                    occurred_at=chunk.occurred_at,
                    occurred_end=chunk.occurred_end,
                    media=chunk.media,
                )
            )
            self.pending.append(stream_chunk)
            self.changed.set()
            self._start()

    async def finish(self) -> None:
        """Close input promptly and flush open live-window state."""
        async with self.lock:
            self.closed = True
            self.changed.set()
            self._start()

    async def wait(self) -> None:
        if self.task is not None:
            await self.task
        if self.failure is not None:
            raise self.failure
