"""Present SenseMem 2.0 memory cards, hierarchical event lineage, and progressive zoom."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from datetime import datetime
from typing import Literal, Self
from urllib.parse import quote

from fastapi import APIRouter
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from pydantic import ValidationError as PydanticValidationError

from sensemem import (
    AsyncMemory,
    MemoryNotFoundError,
    MemoryRecord,
    PendingCapture,
    SearchHit,
    ZoomResolution,
)
from sensemem.api.responses import ZoomResponse, zoom_response

from .dialogue import DialogueAssistant, DialogueUser


class AssetCard(BaseModel):
    id: str
    modality: str | None
    media_type: str | None
    size_bytes: int | None
    sha256: str | None
    name: str | None
    url: str


class PartCard(BaseModel):
    kind: str
    value: str


class ProcessingError(BaseModel):
    code: Literal["processing_failed"] = "processing_failed"
    attempts: int
    awaiting: str


class EventSummary(BaseModel):
    """Read the native metadata boundary; prose markers are never a presentation schema."""

    model_config = ConfigDict(extra="ignore")
    summary: str = Field(strict=True, min_length=1, max_length=16_384)
    summary_coverage: Literal["unverified"]
    event_id: str = Field(strict=True, min_length=1)
    part_index: int = Field(strict=True, ge=0)
    part_count: int = Field(strict=True, ge=1)
    occurred_at: AwareDatetime
    occurred_end: AwareDatetime

    @model_validator(mode="after")
    def valid_event(self) -> Self:
        if not self.summary.strip() or self.part_index >= self.part_count:
            raise ValueError("event summary or part position is invalid")
        if self.occurred_end <= self.occurred_at:
            raise ValueError("event summary interval is invalid")
        return self


class DialogueCard(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user: DialogueUser | None = None
    assistant: DialogueAssistant
    completion: Literal["generated", "text_only", "completed", "interrupted", "stopped"]


class MemoryCard(BaseModel):
    id: str
    content: str
    created_at: datetime
    occurred_at: datetime | None
    occurred_end: datetime | None
    pending: bool
    awaiting: str | None
    error: ProcessingError | None
    assets: list[AssetCard]
    parts: list[PartCard]
    dialogue: DialogueCard | None
    modality: str
    memory_type: str
    event_level: str
    retention_tier: str
    kind: str
    basis: str
    visible: bool
    forgotten_at: datetime | None
    source_id: str | None
    evidence_ids: tuple[str, ...]
    event_summary: str | None
    event_summary_scope: Literal["local", "event"] | None
    event_summary_verified: Literal[False] = False
    event_summary_shared: bool
    event_summary_event_id: str | None
    event_summary_part_index: int | None
    event_summary_part_count: int | None
    event_summary_occurred_at: datetime | None
    event_summary_occurred_end: datetime | None


class MemoryDetail(BaseModel):
    item: MemoryCard
    evidence: list[MemoryCard]


class ZoomInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    resolution: ZoomResolution = ZoomResolution.CLIP
    fps: float = Field(default=2.0, gt=0.0)
    max_frames: int = Field(default=16, ge=1, le=64)


async def _cards(
    memory: AsyncMemory, records: Sequence[MemoryRecord | SearchHit]
) -> list[MemoryCard]:
    waiting: dict[str, PendingCapture] = {}
    for offset in range(0, len(records), 100):
        pending = await memory.pending_captures(
            limit=100, memory_ids=tuple(record.id for record in records[offset : offset + 100])
        )
        waiting.update((item.memory_id, item) for item in pending)
    cards: list[MemoryCard] = []
    for record in records:
        item = waiting.get(record.id)
        summary = None
        if (metadata := record.metadata.get("event_segmentation")) is not None:
            with suppress(PydanticValidationError):
                summary = EventSummary.model_validate(metadata)
        dialogue = None
        if (metadata := record.metadata.get("dialogue")) is not None:
            with suppress(PydanticValidationError):
                dialogue = DialogueCard.model_validate(metadata)
        cards.append(
            MemoryCard(
                id=record.id,
                content=record.content,
                created_at=record.created_at,
                occurred_at=record.occurred_at,
                occurred_end=record.occurred_end,
                pending=item is not None and item.awaiting == "enrichment",
                awaiting=None if item is None else item.awaiting,
                error=None
                if item is None or item.last_error is None
                else ProcessingError(attempts=item.attempts, awaiting=item.awaiting),
                assets=[
                    AssetCard(
                        id=asset.id,
                        modality=None if asset.modality is None else asset.modality.value,
                        media_type=asset.media_type,
                        size_bytes=asset.size_bytes,
                        sha256=asset.sha256,
                        name=asset.name,
                        url=f"/api/memories/{quote(record.id, safe='')}/assets/"
                        f"{quote(asset.id, safe='')}",
                    )
                    for asset in record.assets
                ],
                parts=[PartCard(kind=part.kind, value=part.value) for part in record.parts],
                dialogue=dialogue,
                modality=record.modality.value,
                memory_type=record.memory_type.value,
                event_level=record.event_level.value,
                retention_tier=record.retention_tier.value,
                kind=record.event_level.value,
                basis="observation",
                visible=record.forgotten_at is None,
                forgotten_at=record.forgotten_at,
                source_id=record.stream_id,
                evidence_ids=record.source_event_ids,
                event_summary=None if summary is None else summary.summary,
                event_summary_scope=None
                if summary is None
                else "event"
                if summary.part_count > 1
                else "local",
                event_summary_shared=summary is not None and summary.part_count > 1,
                event_summary_event_id=None if summary is None else summary.event_id,
                event_summary_part_index=None if summary is None else summary.part_index,
                event_summary_part_count=None if summary is None else summary.part_count,
                event_summary_occurred_at=None if summary is None else summary.occurred_at,
                event_summary_occurred_end=None if summary is None else summary.occurred_end,
            )
        )
    return cards


async def memory_cards(
    memory: AsyncMemory, records: Sequence[MemoryRecord | SearchHit]
) -> list[dict[str, object]]:
    """Keep list and recall cards faithful to the same native state as the detail view."""
    return [card.model_dump(mode="json") for card in await _cards(memory, records)]


async def memory_detail(memory: AsyncMemory, memory_id: str) -> MemoryDetail:
    selected = await memory.get(memory_id)
    evidence: list[MemoryRecord] = []
    for source_id in selected.source_event_ids:
        with suppress(MemoryNotFoundError):
            evidence.append(await memory.get(source_id))
    evidence.sort(key=lambda record: (record.created_at, record.id))
    return MemoryDetail(
        item=(await _cards(memory, (selected,)))[0],
        evidence=await _cards(memory, evidence),
    )


def memory_router(
    open_memory: Callable[[], Awaitable[AsyncMemory]], on_change: Callable[[], object]
) -> APIRouter:
    """Mount local demo controls; every durable effect is a SenseMem 2.0 SDK operation."""
    router = APIRouter()

    @router.get("/api/memories/{memory_id}")
    async def detail(memory_id: str) -> MemoryDetail:
        return await memory_detail(await open_memory(), memory_id)

    @router.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: str) -> dict[str, bool]:
        deleted = await (await open_memory()).delete(memory_id)
        if deleted:
            on_change()
        return {"deleted": deleted}

    @router.get("/api/timeline")
    async def timeline(limit: int = 50, include_live: bool = True) -> dict[str, object]:
        entries = await (await open_memory()).browse_timeline(
            include_live=include_live, limit=limit
        )
        return {
            "entries": [
                {
                    "id": entry.id,
                    "level": entry.level.value,
                    "stream_id": entry.stream_id,
                    "occurred_at": entry.occurred_at.isoformat(),
                    "occurred_end": None
                    if entry.occurred_end is None
                    else entry.occurred_end.isoformat(),
                    "summary": entry.summary,
                    "thumbnail_asset_id": entry.thumbnail_asset_id,
                    "retention_tier": entry.retention_tier.value,
                    "source_event_ids": list(entry.source_event_ids),
                    "is_live": entry.is_live,
                }
                for entry in entries
            ]
        }

    @router.get("/api/live-window")
    async def live_window(stream_id: str | None = None) -> dict[str, object]:
        snapshots = await (await open_memory()).live_window(stream_id=stream_id)
        return {
            "snapshots": [
                {
                    "stream_id": snap.stream_id,
                    "open_event_id": snap.open_event_id,
                    "started_at": snap.started_at.isoformat(),
                    "updated_at": snap.updated_at.isoformat(),
                    "chunk_count": snap.chunk_count,
                    "summary": snap.summary,
                    "recent_text": snap.recent_text,
                    "asset_ids": list(snap.asset_ids),
                    "duration_ms": snap.duration_ms,
                }
                for snap in snapshots
            ]
        }

    @router.post("/api/events/{event_id}/zoom")
    async def zoom(event_id: str, request: ZoomInput) -> ZoomResponse:
        result = await (await open_memory()).zoom_in(
            event_id,
            start_ms=request.start_ms,
            end_ms=request.end_ms,
            resolution=request.resolution,
            fps=request.fps,
            max_frames=request.max_frames,
        )
        return zoom_response(result)

    return router
