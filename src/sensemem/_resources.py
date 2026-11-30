"""Ownership, cleanup, and coalescing async work shared by public facades."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import suppress
from typing import Generic, Protocol, TypeAlias, TypeVar, runtime_checkable

from sensemem.exceptions import ValidationError

_InputT = TypeVar("_InputT")
_ResultT = TypeVar("_ResultT")


class Closable(Protocol):
    def close(self) -> None: ...


@runtime_checkable
class ResourceGroup(Protocol):
    def resources(self) -> Sequence[Closable]: ...


Resource: TypeAlias = Closable | ResourceGroup
_ResourceT = TypeVar("_ResourceT", bound=Resource)


def unique_resources(resources: Sequence[Resource]) -> tuple[Closable, ...]:
    seen: set[int] = set()
    unique: list[Closable] = []
    pending = list(reversed(resources))
    while pending:
        resource = pending.pop()
        identity = id(resource)
        if identity in seen:
            continue
        seen.add(identity)
        if isinstance(resource, ResourceGroup):
            pending.extend(reversed(resource.resources()))
            continue
        unique.append(resource)
    return tuple(unique)


def present_resources(*resources: _ResourceT | None) -> tuple[_ResourceT, ...]:
    return tuple(resource for resource in resources if resource is not None)


def close_quietly(*resources: Resource | None) -> None:
    """Close each distinct present resource once, swallowing whatever `close()` raises."""
    for resource in unique_resources(present_resources(*resources)):
        with suppress(Exception):
            resource.close()


class _CoalescingWorker(Generic[_InputT, _ResultT]):
    """Single-worker revision-tracked async queue that coalesces intermediate snapshots."""

    def __init__(
        self,
        runner: Callable[[int, _InputT], Awaitable[_ResultT]],
        *,
        name: str,
        snapshot: Callable[[_InputT], _InputT] | None = None,
        cancel_on_close: bool = True,
        discard_stale_results: bool = True,
        shield_finalize: bool = False,
    ) -> None:
        self._runner = runner
        self._name = name
        self._snapshot = snapshot
        self._cancel_on_close = cancel_on_close
        self._discard_stale_results = discard_stale_results
        self._shield_finalize = shield_finalize
        self._revision = 0
        self._submitted: tuple[int, _InputT] | None = None
        self._pending: tuple[int, _InputT] | None = None
        self._latest: tuple[int, _ResultT] | None = None
        self._failure: tuple[int, Exception] | None = None
        self._worker: asyncio.Task[None] | None = None
        self._closed = False
        self._discard_results = False
        self._changed = asyncio.Event()

    @property
    def latest(self) -> tuple[int, _ResultT] | None:
        return self._latest

    def submit(self, item: _InputT) -> int:
        if self._closed:
            raise ValidationError(f"{self._name} is closed")
        loop = asyncio.get_running_loop()
        snapshot = item if self._snapshot is None else self._snapshot(item)
        if (
            self._submitted is not None
            and self._submitted[1] == snapshot
            and (self._failure is None or self._failure[0] != self._submitted[0])
        ):
            return self._submitted[0]
        self._revision += 1
        self._submitted = (self._revision, snapshot)
        self._pending = self._submitted
        self._failure = None
        if self._worker is None:
            self._worker = loop.create_task(self._run())
        return self._revision

    async def updates(self) -> AsyncIterator[tuple[int, _ResultT]]:
        seen = 0
        while True:
            if (
                self._latest is not None
                and self._latest[0] > seen
                and self._submitted is not None
                and self._latest[0] == self._submitted[0]
            ):
                seen = self._latest[0]
                yield self._latest
            elif self._closed and self._worker is None:
                return
            else:
                self._changed.clear()
                await self._changed.wait()

    async def finalize(self, snapshot: _InputT | None = None) -> _ResultT:
        if self._closed:
            raise ValidationError(f"{self._name} is closed")
        if snapshot is not None:
            self.submit(snapshot)
        if self._submitted is None:
            raise ValidationError(f"{self._name} has no submitted query")
        target = self._submitted[0]
        self._closed = True
        self._changed.set()
        worker = self._worker
        if worker is not None:
            if self._shield_finalize:
                await asyncio.shield(worker)
            else:
                try:
                    await worker
                except asyncio.CancelledError:
                    self._pending = None
                    self._discard_results = True
                    raise
        if self._failure is not None and self._failure[0] == target:
            raise self._failure[1]
        if self._latest is not None and self._latest[0] == target:
            return self._latest[1]
        raise ValidationError(f"{self._name} was closed before the final result arrived")

    async def close(self) -> None:
        self._closed = True
        self._pending = None
        if self._cancel_on_close:
            self._discard_results = True
        self._changed.set()
        worker = self._worker
        if worker is not None:
            if self._cancel_on_close:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
            else:
                await asyncio.shield(worker)

    async def _run(self) -> None:
        try:
            while self._pending is not None:
                revision, query = self._pending
                self._pending = None
                try:
                    result = await self._runner(revision, query)
                except Exception as error:
                    if not self._discard_stale_results or (
                        self._submitted is not None and revision == self._submitted[0]
                    ):
                        self._failure = (revision, error)
                    self._changed.set()
                    continue
                if not self._discard_results and (
                    not self._discard_stale_results
                    or (self._submitted is not None and revision == self._submitted[0])
                ):
                    self._latest = (revision, result)
                self._changed.set()
        finally:
            self._worker = None
            self._changed.set()
