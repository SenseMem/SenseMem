"""Bounded parallel inference preparation, ordered execution, and drain-on-close gates."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from typing import TypeVar

from sensemem.exceptions import ModelError

_T = TypeVar("_T")


def ordered_calls(
    calls: Sequence[Callable[[], _T]],
    *,
    concurrency: int = 4,
    executor: ThreadPoolExecutor | None = None,
) -> tuple[_T, ...]:
    """Run ``calls`` with bounded concurrency, preserving input order and draining on failure."""
    if not calls or (len(calls) < 2 and executor is None):
        return tuple(call() for call in calls)
    pool_ctx = (
        nullcontext(executor)
        if executor is not None
        else ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="sensemem-model")
    )
    with pool_ctx as pool:
        futures: list[Future[_T]] = []
        pending: set[Future[_T]] = set()
        try:
            for call in calls:
                if len(pending) == concurrency:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for completed in done:
                        completed.result()
                future = pool.submit(copy_context().run, call)
                futures.append(future)
                pending.add(future)
            return tuple(future.result() for future in futures)
        finally:
            # Ensure every started worker finishes before the caller releases shared inputs.
            for future in pending:
                future.cancel()
            if pending:
                wait(pending)


class LifecycleGate:
    """Reject new calls once closed, wait for in-flight calls to finish, and serialize close."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self._active = 0
        self._closed = False
        self._closing = False

    @property
    def closed(self) -> bool:
        return self._closed

    def require_open(self, message: str, *, stage: str | None = None) -> None:
        with self.condition:
            if self._closed:
                raise ModelError(message, stage=stage)

    @contextmanager
    def enter(self, message: str, *, stage: str | None = None) -> Iterator[None]:
        with self.condition:
            if self._closed:
                raise ModelError(message, stage=stage)
            self._active += 1
        try:
            yield
        finally:
            with self.condition:
                self._active -= 1
                self.condition.notify_all()

    def close(self, on_close: Callable[[], None]) -> None:
        with self.condition:
            while self._closing:
                self.condition.wait()
            if self._closed:
                return
            self._closed = True
            self._closing = True
            self.condition.notify_all()
            self.condition.wait_for(lambda: self._active == 0)
            try:
                on_close()
            finally:
                self._closing = False
                self.condition.notify_all()
