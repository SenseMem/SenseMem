"""Temporary, revision-bound event recall while the speech service is still transcribing."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Literal

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError

from sensemem import (
    AsyncMemory,
    Blob,
    ContentInput,
    SearchResult,
    SenseMemError,
    ValidationError,
)
from sensemem._resources import _CoalescingWorker
from sensemem.content import snapshot_content

Presenter = Callable[[SearchResult], Awaitable[dict[str, object]]]
Sender = Callable[[dict[str, object]], Awaitable[None]]


class _EventPrefetch:
    """Coalesce evolving omni query snapshots into one search_events call per turn."""

    def __init__(self, memory: AsyncMemory, *, limit: int = 4) -> None:
        self._memory = memory
        self._limit = limit
        self._coalescer: _CoalescingWorker[ContentInput, SearchResult] = _CoalescingWorker(
            self._search,
            name="live-recall",
            snapshot=snapshot_content,
            cancel_on_close=False,
            discard_stale_results=False,
            shield_finalize=True,
        )

    def submit(self, query: ContentInput) -> int:
        return self._coalescer.submit(query)

    async def updates(self) -> AsyncIterator[tuple[int, SearchResult]]:
        async for revision, result in self._coalescer.updates():
            yield revision, result

    async def finalize(self, query: ContentInput | None = None) -> SearchResult:
        return await self._coalescer.finalize(query)

    async def close(self) -> None:
        await self._coalescer.close()

    async def _search(self, _revision: int, query: ContentInput) -> SearchResult:
        return await self._memory.search_events(query, limit=self._limit, include_live=True)


class RecallInput(BaseModel):
    """A complete current hypothesis; final replaces all earlier ASR hypotheses."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["update", "final"]
    turn_id: str = Field(strict=True, min_length=1, max_length=128)
    text: str = Field(strict=True, max_length=2000)
    image: str | None = Field(default=None, strict=True, max_length=350_000)

    def snapshot(self) -> ContentInput:
        text = self.text.strip()
        if self.image is None:
            if not text:
                raise ValidationError("recall needs text or an image")
            return text
        header, separator, encoded = self.image.partition(",")
        if not separator or header not in {"data:image/jpeg;base64", "data:image/png;base64"}:
            raise ValidationError("recall image must be an encoded JPEG or PNG")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ValidationError("recall image encoding is invalid") from None
        if not data or len(data) > 256 * 1024:
            raise ValidationError("recall image exceeds the demo size limit")
        image = Blob(data, header[5:-7])
        return (text, image) if text else (image,)


@dataclass(slots=True)
class _Turn:
    prefetch: _EventPrefetch
    watcher: asyncio.Task[None]
    offset: int = 0
    revision: int = 0
    final_text: str | None = None
    text: str = ""
    snapshot: ContentInput = ""
    finalization: asyncio.Task[SearchResult] | None = None
    completion: asyncio.Task[None] | None = None
    delivered: bool = False


@dataclass(frozen=True, slots=True)
class _Refresh:
    turn_id: str
    text: str
    snapshot: ContentInput
    final_text: str | None
    finalized: bool


class LiveRecall:
    """One call's native speculative helpers, never a durable observation writer."""

    def __init__(self, memory: AsyncMemory) -> None:
        self.memory = memory
        self.turns: dict[str, _Turn] = {}
        self.current_turn: str | None = None
        self.sender: Sender | None = None
        self.presenter: Presenter | None = None
        self.observer: Callable[[dict[str, object]], None] | None = None
        self.send_lock = asyncio.Lock()
        self.retiring: set[asyncio.Task[None]] = set()
        self.highest_revision = 0
        self.closed = False
        self.refreshing: asyncio.Task[None] | None = None
        self._refresh: _Refresh | None = None
        self._refresh_wait: asyncio.Task[None] | None = None

    @property
    def latest_text(self) -> str:
        current = self.turns.get(self.current_turn or "")
        if current is not None:
            return current.text
        return "" if self._refresh is None else self._refresh.text

    async def _send(
        self, message: dict[str, object], *, owner: tuple[str, _Turn] | None = None
    ) -> None:
        async with self.send_lock:
            if owner is not None and (
                self.turns.get(owner[0]) is not owner[1] or owner[0] != self.current_turn
            ):
                return
            if self.sender is not None:
                try:
                    await self.sender(message)
                except WebSocketDisconnect:
                    self.sender = None

    async def publish(self, message: dict[str, object]) -> None:
        if not self.closed:
            if self.observer is not None:
                self.observer(message)
            await self._send(message)

    async def serve(self, socket: WebSocket, present: Presenter) -> None:
        await socket.accept()
        if self.closed or self.sender is not None:
            await socket.close(code=1008)
            return
        self.sender = socket.send_json
        self.presenter = present
        try:
            while True:
                supplied = RecallInput.model_validate_json(await socket.receive_text())
                await self.update(supplied)
        except WebSocketDisconnect:
            pass
        except (PydanticValidationError, ValidationError):
            await self._send({"type": "error", "code": "invalid_recall_input"})
            self.sender = None
            await socket.close(code=1008)
        finally:
            self.sender = None

    async def update(self, supplied: RecallInput) -> None:
        if self.closed:
            raise ValidationError("live recall is closed")
        if not supplied.text.strip() and supplied.image is None:
            if supplied.type == "final":
                await self._retract(supplied.turn_id)
            return
        snapshot = supplied.snapshot()
        self._refresh = None
        turn = self.turns.get(supplied.turn_id)
        if turn is not None and turn.finalization is not None:
            if supplied.type != "final" or snapshot == turn.snapshot:
                return
            self.turns.pop(supplied.turn_id)
            self._retire_later(turn)
            turn = None
        if turn is None:
            if len(self.turns) == 8:
                oldest = self.turns.pop(next(iter(self.turns)))
                self._retire_later(oldest)
            turn = self._new_turn(supplied.turn_id)
        revision = turn.prefetch.submit(snapshot)
        changed = revision != turn.revision
        turn.revision = revision
        self.highest_revision = max(self.highest_revision, turn.offset + revision)
        turn.snapshot = snapshot
        turn.text = supplied.text
        turn.final_text = supplied.text if supplied.type == "final" else turn.final_text
        if changed:
            await self._send(
                {
                    "type": "pending",
                    "turn_id": supplied.turn_id,
                    "revision": turn.offset + revision,
                    "query": supplied.text,
                    "input_final": supplied.type == "final",
                    "final": False,
                },
                owner=(supplied.turn_id, turn),
            )
        if supplied.type == "final" and turn.completion is None:
            turn.completion = asyncio.create_task(self._complete(supplied.turn_id, turn))

    async def _retract(self, turn_id: str) -> None:
        pending = self._refresh is not None and self._refresh.turn_id == turn_id
        if pending:
            self._refresh = None
        retracted = self.turns.pop(turn_id, None)
        if retracted is not None:
            self._retire_later(retracted)
        if turn_id == self.current_turn:
            self.current_turn = None
        if pending or retracted is not None:
            await self._send({"type": "cleared", "turn_id": turn_id})

    def _new_turn(self, turn_id: str) -> _Turn:
        helper = _EventPrefetch(self.memory, limit=4)
        turn = _Turn(
            helper,
            asyncio.create_task(self._watch(turn_id, helper)),
            offset=self.highest_revision,
        )
        self.turns[turn_id] = turn
        self.current_turn = turn_id
        return turn

    async def _complete(self, turn_id: str, turn: _Turn) -> None:
        if self.turns.get(turn_id) is not turn:
            return
        with suppress(SenseMemError):
            await self.finalize(turn_id, turn.text)

    async def _watch(self, turn_id: str, prefetch: _EventPrefetch) -> None:
        async for revision, result in prefetch.updates():
            turn = self.turns.get(turn_id)
            if (
                turn is None
                or turn.prefetch is not prefetch
                or turn_id != self.current_turn
                or turn.finalization is not None
                or self.presenter is None
            ):
                continue
            try:
                rendered = await self.presenter(result)
            except SenseMemError:
                await self._send(
                    {"type": "error", "turn_id": turn_id, "code": "recall_failed", "final": False},
                    owner=(turn_id, turn),
                )
                continue
            if (
                turn.revision != revision
                or turn_id != self.current_turn
                or turn.finalization is not None
            ):
                continue
            await self._send(
                {
                    **rendered,
                    "type": "result",
                    "turn_id": turn_id,
                    "revision": turn.offset + revision,
                    "query": turn.text,
                    "input_final": turn.final_text is not None,
                    "final": False,
                },
                owner=(turn_id, turn),
            )

    async def finalize(
        self,
        turn_id: str,
        fallback_query: str,
        *,
        transcript: str | None = None,
    ) -> SearchResult | None:
        """Deliver exact authoritative input, reusing a matching search_events completion."""
        turn = self.turns.get(turn_id)
        if turn is None or self.closed:
            return None
        if transcript is not None:
            if turn.finalization is not None and transcript != turn.text:
                self.turns.pop(turn_id)
                self._retire_later(turn)
                await self._send({"type": "cleared", "turn_id": turn_id})
                return None
            turn.final_text = transcript
        if turn.finalization is None:
            text = turn.final_text if turn.final_text is not None else fallback_query
            if not text.strip():
                raise ValidationError("the final transcript is empty")
            query: ContentInput = (
                (text, *turn.snapshot[-1:]) if isinstance(turn.snapshot, tuple) else text
            )
            turn.text = text
            if query != turn.snapshot:
                turn.revision = turn.prefetch.submit(query)
                turn.snapshot = query
            self.highest_revision = max(self.highest_revision, turn.offset + turn.revision)
            turn.finalization = asyncio.create_task(turn.prefetch.finalize())
        try:
            result = await asyncio.shield(turn.finalization)
        except SenseMemError:
            if self.turns.get(turn_id) is not turn:
                return None
            if not turn.delivered:
                turn.delivered = True
                await self._send(
                    {"type": "error", "turn_id": turn_id, "code": "recall_failed", "final": True},
                    owner=(turn_id, turn),
                )
            raise
        await self._deliver_final(turn_id, turn, result)
        return result if self.turns.get(turn_id) is turn else None

    async def _deliver_final(self, turn_id: str, turn: _Turn, result: SearchResult) -> None:
        if (
            self.turns.get(turn_id) is turn
            and turn_id == self.current_turn
            and self.presenter is not None
            and not turn.delivered
        ):
            rendered = await self.presenter(result)
            if not turn.delivered:
                turn.delivered = True
                await self._send(
                    {
                        **rendered,
                        "type": "result",
                        "turn_id": turn_id,
                        "revision": turn.offset + turn.revision,
                        "query": turn.text,
                        "input_final": turn.final_text is not None,
                        "final": True,
                    },
                    owner=(turn_id, turn),
                )

    def invalidate(self, *, refresh: bool = False) -> None:
        turn_id = self.current_turn
        latest = self.turns.get(turn_id) if turn_id is not None else None
        for previous_id, turn in self.turns.items():
            retired = self._retire_later(turn)
            if previous_id == turn_id:
                self._refresh_wait = retired
        self.turns.clear()
        self.current_turn = None
        if not refresh or self.closed:
            self._refresh = None
            return
        if turn_id is not None and latest is not None:
            self._refresh = _Refresh(
                turn_id,
                latest.text,
                latest.snapshot,
                latest.final_text,
                latest.finalization is not None,
            )
        if self.refreshing is None or self.refreshing.done():
            self.refreshing = asyncio.create_task(self._refresh_latest())

    async def _refresh_latest(self) -> None:
        while (supplied := self._refresh) is not None and not self.closed:
            if self._refresh_wait is not None:
                await asyncio.shield(self._refresh_wait)
            if self._refresh is not supplied:
                continue
            self._refresh = None
            fresh = self._new_turn(supplied.turn_id)
            fresh.text = supplied.text
            fresh.snapshot = supplied.snapshot
            fresh.final_text = supplied.final_text
            fresh.revision = fresh.prefetch.submit(fresh.snapshot)
            self.highest_revision = fresh.offset + fresh.revision
            if supplied.finalized or supplied.final_text is not None:
                fresh.completion = asyncio.create_task(self._complete(supplied.turn_id, fresh))

    def _retire_later(self, turn: _Turn) -> asyncio.Task[None]:
        task = asyncio.create_task(self._retire(turn))
        self.retiring.add(task)
        task.add_done_callback(self.retiring.discard)
        return task

    async def _retire(self, turn: _Turn) -> None:
        await turn.prefetch.close()
        if turn.finalization is not None:
            with suppress(SenseMemError):
                await turn.finalization
        if turn.completion is not None:
            await turn.completion
        await turn.watcher

    async def close(self) -> None:
        self.closed = True
        self.sender = None
        self.invalidate()
        if self.refreshing is not None:
            await self.refreshing
        await asyncio.gather(*self.retiring)
        self.retiring.clear()
