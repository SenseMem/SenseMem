"""Process-owned worker pools: the only place SenseMem creates threads for pooled work."""

from __future__ import annotations

import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from threading import Lock
from typing import ParamSpec, TypeVar

from sensemem.exceptions import StorageError

_P = ParamSpec("_P")
_T = TypeVar("_T")
_MAX_STREAM_WORKERS = 32
_MODEL_WORKER = threading.local()


def _mark_model_worker() -> None:
    _MODEL_WORKER.active = True


class _ProcessWorkers:
    """Bounded executors separated by work type so nested operations cannot starve each other."""

    def __init__(self) -> None:
        self.async_calls = ThreadPoolExecutor(max_workers=64, thread_name_prefix="sensemem-async")
        self.index = ThreadPoolExecutor(max_workers=16, thread_name_prefix="sensemem-index")
        self.speech = ThreadPoolExecutor(max_workers=8, thread_name_prefix="sensemem-speech")
        self.perception = ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="sensemem-perception"
        )
        self.seal = ThreadPoolExecutor(max_workers=8, thread_name_prefix="sensemem-seal")
        self.live_id = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sensemem-live-id")
        self.boundary = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sensemem-boundary")
        self.model_work = ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="sensemem-model", initializer=_mark_model_worker
        )
        self.lock = Lock()
        self.streams: list[ThreadPoolExecutor] = []
        self.idle: list[ThreadPoolExecutor] = []

    def borrow_stream(self) -> ThreadPoolExecutor:
        with self.lock:
            if self.idle:
                return self.idle.pop()
            if len(self.streams) >= _MAX_STREAM_WORKERS:
                raise overloaded()
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sensemem-stream")
            self.streams.append(worker)
            return worker

    def release_stream(self, worker: ThreadPoolExecutor) -> None:
        with self.lock:
            self.idle.append(worker)


_PROCESS_WORKER_PID = os.getpid()
_PROCESS_WORKER_LOCK = Lock()
_PROCESS_WORKERS: _ProcessWorkers | None = None


def _shared_process_workers() -> _ProcessWorkers:
    global _PROCESS_WORKERS, _PROCESS_WORKER_PID, _PROCESS_WORKER_LOCK
    # A forked child inherits executor objects whose threads did not survive the fork.
    if os.getpid() != _PROCESS_WORKER_PID:
        _PROCESS_WORKERS = None
        _PROCESS_WORKER_LOCK = Lock()
        _PROCESS_WORKER_PID = os.getpid()
    with _PROCESS_WORKER_LOCK:
        if _PROCESS_WORKERS is None:
            _PROCESS_WORKERS = _ProcessWorkers()
        return _PROCESS_WORKERS


def overloaded() -> StorageError:
    return StorageError(
        "local execution capacity exceeded", reason="capacity_exceeded", stage="admission"
    )


class ProcessStreamWorker(Executor):
    """One exclusive lease on a reusable single-thread executor from the process stream pool."""

    def __init__(self, worker: ThreadPoolExecutor, release: Callable[[], None]) -> None:
        self._worker = worker
        self._release = release
        self._release_future: Future[None] | None = None

    def submit(
        self, operation: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> Future[_T]:
        if self._release_future is not None:
            raise RuntimeError("stream worker is released")
        return self._worker.submit(operation, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        # cancel_futures is part of Executor.shutdown; cleanup queued behind an uncancellable
        # next() must always run.
        released = self.release()
        if wait:
            released.result()

    def release(self) -> Future[None]:
        # The marker follows queued work. A cancelled asyncio waiter cannot return the worker
        # early or let the next borrower enter the stream's Context concurrently.
        if self._release_future is None:
            self._release_future = self._worker.submit(self._release)
        return self._release_future


def borrow_process_stream_worker() -> ProcessStreamWorker:
    """Lease a pinned worker from the bounded process stream pool, or fail as overloaded."""
    workers = _shared_process_workers()
    worker = workers.borrow_stream()
    return ProcessStreamWorker(worker, partial(workers.release_stream, worker))


def submit_model_work(call: Callable[[], _T]) -> Future[_T]:
    """Run ``call`` on the shared model pool, or inline when already on one of its workers."""
    if getattr(_MODEL_WORKER, "active", False):
        # Nested submissions would wait on the pool they occupy and could exhaust it.
        future: Future[_T] = Future()
        future.set_running_or_notify_cancel()
        try:
            future.set_result(call())
        except BaseException as error:
            future.set_exception(error)
        return future
    return _shared_process_workers().model_work.submit(copy_context().run, call)


class SerialLane:
    """FIFO tasks run one at a time, each queued separately on a shared executor for fairness."""

    def __init__(self, submit: Callable[[Callable[[], None]], object]) -> None:
        self._submit = submit
        self._lock = Lock()
        self._jobs: deque[Callable[[BaseException | None], None]] = deque()
        self._running = False

    def submit(self, call: Callable[[], _T]) -> Future[_T]:
        future: Future[_T] = Future()
        context = copy_context()

        def job(abandoned: BaseException | None) -> None:
            if not future.set_running_or_notify_cancel():
                return
            if abandoned is not None:
                future.set_exception(abandoned)
                return
            try:
                result = context.run(call)
            except BaseException as error:
                future.set_exception(error)
            else:
                future.set_result(result)

        with self._lock:
            self._jobs.append(job)
            if self._running:
                return future
            self._running = True
        self._schedule()
        return future

    def _schedule(self) -> None:
        try:
            self._submit(self._run_next)
        except BaseException as error:
            with self._lock:
                self._running = False
                jobs = tuple(self._jobs)
                self._jobs.clear()
            # Waiters observe the failure instead of hanging on futures nobody will run.
            for job in jobs:
                job(error)
            raise

    def _run_next(self) -> None:
        with self._lock:
            job = self._jobs.popleft()
        try:
            job(None)
        finally:
            with self._lock:
                more = bool(self._jobs)
                self._running = more
            if more:
                self._schedule()
