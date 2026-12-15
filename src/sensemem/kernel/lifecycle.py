"""Operation leases, ownership, and close coordination for one open memory."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Thread
from typing import Protocol

from sensemem._capacity import Capacity
from sensemem.exceptions import StorageError, ValidationError
from sensemem.kernel.runtime import Storage

_PROCESS_OPERATIONS = Capacity(128)
_PROCESS_MODELS = Capacity(28)
_PROCESS_PAYLOAD = Capacity(512 * 1024 * 1024)


class _CloseCallback(Protocol):
    def __call__(self) -> None: ...


@dataclass(slots=True)
class OperationLease:
    """Payload byte budget held for the lifetime of one active operation."""

    payload_bytes: int = 0


class Lifecycle:
    """Operation admission, process ownership, and bounded close coordination."""

    def __init__(
        self,
        *,
        storage: Storage,
    ) -> None:
        self._store = storage.store
        self._write_lock = storage.write_lock
        self._owner_pid = os.getpid()
        self._lifecycle = Condition()
        self._active_operations = 0
        self._model_operations = 0
        self._close_future: Future[None] | None = None
        self._close_reported = False
        self._closing = False
        self._closed = True
        self._allow_drain_ops = False
        self._drain_local = threading.local()

    def mark_open(self) -> None:
        """Admit operations; the owner calls this once every resource is open."""
        with self._lifecycle:
            self._closed = False

    def mark_closed(self) -> None:
        with self._lifecycle:
            self._closed = True
            self._closing = False
            self._lifecycle.notify_all()

    def _close_job(
        self,
        finish: _CloseCallback,
        timeout_seconds: float,
    ) -> Future[None] | None:
        self.require_owner_process()
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValidationError("timeout_seconds must be a positive finite number")
        with self._lifecycle:
            if self._closed and (self._close_future is None or self._close_reported):
                return None
            if self._close_future is None:
                self._closing = True
                self._close_future = Future()
                try:
                    Thread(
                        target=self._finish_close,
                        args=(finish, self._close_future),
                        name="sensemem-close",
                        daemon=True,
                    ).start()
                except BaseException as error:
                    self._close_future = None
                    self._closing = False
                    self._lifecycle.notify_all()
                    if isinstance(error, (RuntimeError, OSError)):
                        raise StorageError(
                            "local close worker capacity exceeded",
                            reason="capacity_exceeded",
                            stage="close",
                        ) from error
                    raise
            return self._close_future

    @staticmethod
    def _close_timeout() -> StorageError:
        return StorageError(
            "Memory is still closing; resources remain owned until active work and cleanup stop",
            reason="timeout",
            stage="close",
        )

    def close(
        self,
        finish: _CloseCallback,
        *,
        timeout_seconds: float,
    ) -> None:
        """Bound the caller's wait while retaining ownership until cleanup actually finishes."""
        future = self._close_job(finish, timeout_seconds)
        if future is None:
            return
        try:
            future.result(timeout=timeout_seconds)
        except FutureTimeoutError as error:
            raise self._close_timeout() from error
        except BaseException:
            with self._lifecycle:
                self._close_reported = True
            raise
        else:
            with self._lifecycle:
                self._close_reported = True

    def _finish_close(
        self,
        finish: _CloseCallback,
        future: Future[None],
    ) -> None:
        with self._lifecycle:
            while self._active_operations:
                self._lifecycle.wait()
        try:
            finish()
        except BaseException as error:
            future.set_exception(error)
        else:
            future.set_result(None)

    @contextmanager
    def drain_context(self) -> Iterator[None]:
        """Allow internal close-drain work on this thread while rejecting external callers."""
        previous = getattr(self._drain_local, "active", False)
        self._drain_local.active = True
        try:
            yield
        finally:
            self._drain_local.active = previous

    @contextmanager
    def close_drain_scope(self) -> Iterator[None]:
        """Enable internal close-drain operations on the close coordinator and worker threads."""
        with self._lifecycle:
            self._allow_drain_ops = True
        try:
            with self.drain_context():
                yield
        finally:
            with self._lifecycle:
                self._allow_drain_ops = False
                self._lifecycle.notify_all()

    def _can_enter_locked(self) -> bool:
        if self._closed:
            return False
        if not self._closing:
            return True
        return self._allow_drain_ops and bool(getattr(self._drain_local, "active", False))

    @contextmanager
    def operation(self, *, model_work: bool = False) -> Iterator[OperationLease]:
        self.require_owner_process()
        with self._lifecycle:
            if not self._can_enter_locked():
                raise StorageError("Memory is closed", reason="instance_unusable")
            if (
                self._active_operations >= 32
                or (model_work and self._model_operations >= 28)
                or not _PROCESS_OPERATIONS.acquire()
            ):
                raise StorageError(
                    "local operation capacity exceeded",
                    reason="capacity_exceeded",
                    stage="admission",
                )
            if model_work and not _PROCESS_MODELS.acquire():
                _PROCESS_OPERATIONS.release()
                raise StorageError(
                    "process model operation capacity exceeded",
                    reason="capacity_exceeded",
                    stage="admission",
                )
            self._active_operations += 1
            self._model_operations += int(model_work)
        lease = OperationLease()
        try:
            yield lease
        finally:
            with self._lifecycle:
                self._active_operations -= 1
                self._model_operations -= int(model_work)
                if model_work:
                    _PROCESS_MODELS.release()
                _PROCESS_OPERATIONS.release()
                _PROCESS_PAYLOAD.release(lease.payload_bytes)
                self._lifecycle.notify_all()

    def reserve_payload(self, operation: OperationLease, size: int) -> None:
        if operation.payload_bytes + size > _PROCESS_PAYLOAD.limit:
            raise ValidationError(
                f"operation inputs must not exceed {_PROCESS_PAYLOAD.limit} bytes"
            )
        if not _PROCESS_PAYLOAD.acquire(size):
            raise StorageError(
                "in-flight content byte capacity exceeded",
                reason="capacity_exceeded",
                stage="admission",
            )
        operation.payload_bytes += size

    def require_owner_process(self) -> None:
        if os.getpid() != self._owner_pid:
            raise StorageError(
                "Memory cannot be used after fork; create a new instance with a different data_dir",
                reason="instance_unusable",
            )

    def require_open(self) -> None:
        self.require_owner_process()
        with self._lifecycle:
            if not self._can_enter_locked():
                raise StorageError("Memory is closed", reason="instance_unusable")
