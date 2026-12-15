"""Instance admission over process-owned workers, independent of transports and event loops."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Generator
from concurrent.futures import Future
from contextvars import ContextVar, copy_context
from threading import Condition, Lock
from time import perf_counter
from typing import ParamSpec, Protocol, TypeVar

from sensemem._capacity import Capacity
from sensemem._executors import ProcessStreamWorker, _shared_process_workers, overloaded
from sensemem.exceptions import StorageError
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.records import AnswerChunk, AnswerResult

_P = ParamSpec("_P")
_T = TypeVar("_T")
_PROCESS_SUBMISSIONS = Capacity(128)
_PROCESS_REQUESTS = Capacity(128)


class _StreamExhausted:
    pass


_STREAM_EXHAUSTED = _StreamExhausted()
ASYNC_QUEUE_TIME_MS: ContextVar[float | None] = ContextVar(
    "sensemem_async_queue_time_ms", default=None
)


class _OpenGuard(Protocol):
    def __call__(self) -> None: ...


class StreamWorkers:
    """At most eight pinned workers, shared by all wrappers around one Memory."""

    def __init__(self, *, require_open: _OpenGuard) -> None:
        self._require_open = require_open
        self._lock = Lock()
        self._borrowed = 0
        self._closed = False

    def borrow(self) -> ProcessStreamWorker:
        self._require_open()
        with self._lock:
            if self._closed:
                raise StorageError("Memory is closed", reason="instance_unusable")
            if self._borrowed >= 8:
                raise overloaded()
            pool = _shared_process_workers()
            worker = pool.borrow_stream()
            self._borrowed += 1

        def release() -> None:
            with self._lock:
                self._borrowed -= 1
            pool.release_stream(worker)

        return ProcessStreamWorker(worker, release)

    def close(self) -> None:
        with self._lock:
            self._closed = True


class Execution:
    """Bounded worker pool execution for AsyncMemory and streaming answers."""

    def __init__(self, *, lifecycle: Lifecycle) -> None:
        self._lifecycle = lifecycle
        self.streams = StreamWorkers(require_open=lifecycle.require_open)
        workers = _shared_process_workers()
        self._async = workers.async_calls
        self._async_slots = Capacity(32, parent=_PROCESS_SUBMISSIONS)
        self.requests = Capacity(32, parent=_PROCESS_REQUESTS)
        self._pending = 0
        self._lock = Condition()
        self._closed = False

    async def run_in_worker(
        self, operation: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T:
        """Run a synchronous operation off-thread with admission and context propagation."""
        queued_at = perf_counter()

        def invoke() -> _T:
            token = ASYNC_QUEUE_TIME_MS.set((perf_counter() - queued_at) * 1_000.0)
            try:
                return operation(*args, **kwargs)
            finally:
                ASYNC_QUEUE_TIME_MS.reset(token)

        self._lifecycle.require_open()
        with self._lock:
            if self._closed:
                raise StorageError("Memory is closed", reason="instance_unusable")
            if not self._async_slots.acquire():
                raise overloaded()
            try:
                future = self._async.submit(copy_context().run, invoke)
                self._pending += 1
            except BaseException:
                self._async_slots.release()
                raise
        future.add_done_callback(self._completed)
        return await asyncio.wrap_future(future)

    async def pump(
        self,
        stream: Generator[AnswerChunk, None, AnswerResult],
    ) -> AsyncGenerator[AnswerChunk, None]:
        """Advance an answer on one pinned worker and release it after terminal cleanup."""
        loop = asyncio.get_running_loop()
        context = copy_context()
        worker = self.streams.borrow()
        first_advance = True
        closed = False

        def advance(queued_at: float, record_queue: bool) -> AnswerChunk | _StreamExhausted:
            token = None
            if record_queue:
                token = ASYNC_QUEUE_TIME_MS.set((perf_counter() - queued_at) * 1_000.0)
            try:
                return next(stream, _STREAM_EXHAUSTED)
            finally:
                if token is not None:
                    ASYNC_QUEUE_TIME_MS.reset(token)

        async def close_stream() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            try:
                closing = loop.run_in_executor(worker, context.run, stream.close)
                closing.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                await asyncio.shield(closing)
            finally:
                released = asyncio.wrap_future(worker.release())
                await asyncio.shield(released)

        try:
            while True:
                queued_at = perf_counter()
                record_queue = first_advance
                first_advance = False
                chunk = await loop.run_in_executor(
                    worker,
                    context.run,
                    advance,
                    queued_at,
                    record_queue,
                )
                if isinstance(chunk, _StreamExhausted):
                    return
                if chunk.result is not None:
                    await close_stream()
                    yield chunk
                    return
                yield chunk
        finally:
            await close_stream()

    def _completed(self, _future: Future[_T]) -> None:
        with self._lock:
            self._pending -= 1
            self._lock.notify_all()
        self._async_slots.release()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            while self._pending:
                self._lock.wait()
        self.streams.close()
