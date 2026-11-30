"""Request-local delivery from a caller-owned async context supplier."""

from __future__ import annotations

from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Protocol

from sensemem._resources import _CoalescingWorker
from sensemem._validation import positive_int
from sensemem.content import ContentInput, snapshot_content
from sensemem.context_values import ContextSupplement
from sensemem.exceptions import ValidationError


class ContextSupplementProvider(Protocol):
    def __call__(self, query: ContentInput, /) -> Awaitable[Sequence[ContextSupplement]]: ...


@dataclass(frozen=True, slots=True)
class ContextSourceResult:
    """Temporary context tied to the input revision returned by submit."""

    revision: int
    supplements: tuple[ContextSupplement, ...]

    def __post_init__(self) -> None:
        positive_int(self.revision, "context source revision")
        try:
            supplements = tuple(self.supplements)
        except TypeError:
            raise ValidationError("context source must return ContextSupplement values") from None
        if any(not isinstance(item, ContextSupplement) for item in supplements):
            raise ValidationError("context source must return ContextSupplement values")
        object.__setattr__(self, "supplements", supplements)


class AsyncContextSource:
    """Coalesce snapshots for an async supplier without writing to memory or starting an agent."""

    def __init__(
        self,
        provider: ContextSupplementProvider,
    ) -> None:
        if not callable(provider):
            raise ValidationError("context provider must be an async callable")
        self._provider = provider
        self._worker: _CoalescingWorker[ContentInput, ContextSourceResult] = _CoalescingWorker(
            self._supply,
            name="context source",
            snapshot=snapshot_content,
            cancel_on_close=True,
            discard_stale_results=True,
            shield_finalize=False,
        )

    @property
    def latest(self) -> ContextSourceResult | None:
        """Read the last matching completion without waiting; inspect its revision before use."""
        latest = self._worker.latest
        return None if latest is None else latest[1]

    def submit(self, query: ContentInput) -> int:
        """Submit an immutable input snapshot and return its request-local revision."""
        return self._worker.submit(query)

    async def finalize(self, query: ContentInput | None = None) -> ContextSourceResult:
        """Return only the final snapshot's result; supplier failures remain explicit."""
        return await self._worker.finalize(query)

    async def close(self) -> None:
        """Discard queued input and cancel and drain the supplier already running."""
        await self._worker.close()

    async def _supply(self, revision: int, query: ContentInput) -> ContextSourceResult:
        return ContextSourceResult(revision, tuple(await self._provider(query)))
