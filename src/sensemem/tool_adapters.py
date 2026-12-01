"""Reusable tools over SenseMem 2.0 progressive recall and existing perception backends."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictStr,
)

from sensemem.content import AssetRef, Blob
from sensemem.exceptions import ModelError, ValidationError
from sensemem.memory import Memory
from sensemem.models.base import SpeechBackend, TranscriptionBackend
from sensemem.prompts import tools as tool_prompts
from sensemem.records import MemoryRecord, SearchHit
from sensemem.tools import MediaToolOutput, RegisteredTool, Tool
from sensemem.types import (
    AbstentionReason,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
    ZoomResolution,
)


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _to_json_metadata(metadata: Mapping[str, object]) -> dict[str, JsonValue]:
    return cast("dict[str, JsonValue]", dict(metadata))


class _BrowseTimeline(_Arguments):
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    level: EventLevel | None = None
    stream_id: StrictStr | None = None
    include_live: StrictBool = True
    limit: Annotated[int, Field(strict=True, ge=1, le=1_000)] = 50


class _TimelineEntryOut(BaseModel):
    id: str
    level: EventLevel
    stream_id: str | None = None
    occurred_at: AwareDatetime
    occurred_end: AwareDatetime | None = None
    summary: str
    thumbnail_asset_id: str | None = None
    retention_tier: RetentionTier
    source_event_ids: tuple[str, ...] = ()
    is_live: bool = False


class _TimelineOut(BaseModel):
    entries: tuple[_TimelineEntryOut, ...]


class _SearchEvents(_Arguments):
    query: StrictStr
    limit: Annotated[int, Field(strict=True, ge=1, le=100)] = 10
    level: EventLevel | None = None
    occurred_from: AwareDatetime | None = None
    occurred_until: AwareDatetime | None = None
    stream_id: StrictStr | None = None
    include_live: StrictBool = True


class _EventHitOut(BaseModel):
    event_id: str
    content: str
    score: float
    level: EventLevel
    stream_id: str | None = None
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    retention_tier: RetentionTier
    asset_ids: tuple[str, ...]
    is_live: bool = False


class _FoundEventsOut(BaseModel):
    hits: tuple[_EventHitOut, ...]


class _LiveWindow(_Arguments):
    stream_id: StrictStr | None = None


class _LiveSnapshotOut(BaseModel):
    stream_id: str
    open_event_id: str
    started_at: AwareDatetime
    updated_at: AwareDatetime
    chunk_count: int
    summary: str
    recent_text: str
    asset_ids: tuple[str, ...]
    duration_ms: int


class _LiveWindowOut(BaseModel):
    snapshots: tuple[_LiveSnapshotOut, ...]


class _ZoomIn(_Arguments):
    event_id: StrictStr
    start_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    end_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    resolution: ZoomResolution = ZoomResolution.CLIP
    fps: Annotated[float, Field(gt=0)] = 2.0
    max_frames: Annotated[int, Field(strict=True, ge=1, le=64)] = 16


class _ZoomAssetOut(BaseModel):
    asset_id: str | None = None
    modality: Modality | None = None
    media_type: str | None = None
    size_bytes: int | None = None
    name: str | None = None
    data_base64: str | None = None


class _ZoomOut(BaseModel):
    event_id: str
    resolution: ZoomResolution
    start_ms: int | None = None
    end_ms: int | None = None
    retention_tier: RetentionTier
    degraded: bool
    assets: tuple[_ZoomAssetOut, ...]
    transcript: str
    metadata: dict[str, JsonValue]


class _Operate(_Arguments):
    operation: StrictStr | dict[str, JsonValue]
    evidence_ids: list[StrictStr] | None = None
    query: StrictStr = ""


class _OperationOut(BaseModel):
    status: Literal["executed", "needs_evidence"]
    answer: str | None = None
    evidence_ids: tuple[str, ...]
    reason: AbstentionReason | None = None
    missing: tuple[str, ...]
    scope_assurance: Literal["model_assessed", "runtime_closed"]


class _AddMemory(_Arguments):
    content: StrictStr
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    metadata: dict[str, JsonValue] | None = None
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC


class _GetMemory(_Arguments):
    memory_id: StrictStr


class _MemoryOut(BaseModel):
    id: str
    content: str
    modality: Modality
    memory_type: MemoryCategory
    event_level: EventLevel
    stream_id: str | None = None
    retention_tier: RetentionTier
    created_at: AwareDatetime
    occurred_at: AwareDatetime | None = None
    occurred_end: AwareDatetime | None = None
    asset_ids: tuple[str, ...]
    source_event_ids: tuple[str, ...]
    metadata: dict[str, JsonValue]


def _memory_out(record: MemoryRecord) -> _MemoryOut:
    return _MemoryOut(
        id=record.id,
        content=record.content,
        modality=record.modality,
        memory_type=record.memory_type,
        event_level=record.event_level,
        stream_id=record.stream_id,
        retention_tier=record.retention_tier,
        created_at=record.created_at,
        occurred_at=record.occurred_at,
        occurred_end=record.occurred_end,
        asset_ids=tuple(asset.id for asset in record.assets),
        source_event_ids=record.source_event_ids,
        metadata=_to_json_metadata(record.metadata),
    )


def _blob_modality(media_type: str) -> Modality | None:
    if media_type.startswith("image/"):
        return Modality.IMAGE
    if media_type.startswith("audio/"):
        return Modality.AUDIO
    if media_type.startswith("video/"):
        return Modality.VIDEO
    return None


def _zoom_asset_out(item: AssetRef | Blob) -> _ZoomAssetOut:
    if isinstance(item, Blob):
        return _ZoomAssetOut(
            modality=_blob_modality(item.media_type),
            media_type=item.media_type,
            size_bytes=len(item.data),
            name=item.name,
            data_base64=base64.b64encode(item.data).decode("ascii"),
        )
    return _ZoomAssetOut(
        asset_id=item.id,
        modality=item.modality,
        media_type=item.media_type,
        size_bytes=item.size_bytes,
        name=item.name,
    )


def _event_hit_out(hit: SearchHit) -> _EventHitOut:
    return _EventHitOut(
        event_id=hit.id,
        content=hit.content,
        score=hit.score,
        level=hit.event_level,
        stream_id=hit.stream_id,
        occurred_at=hit.occurred_at,
        occurred_end=hit.occurred_end,
        retention_tier=hit.retention_tier,
        asset_ids=tuple(asset.id for asset in hit.assets),
        is_live=hit.is_live,
    )


def memory_tools(memory: Memory) -> tuple[RegisteredTool, ...]:
    """Expose SenseMem 2.0 progressive recall, read, and write tools over one Memory."""

    def browse_timeline(arguments: _BrowseTimeline) -> _TimelineOut:
        entries = memory.browse_timeline(
            start=arguments.start,
            end=arguments.end,
            level=arguments.level,
            stream_id=arguments.stream_id,
            include_live=arguments.include_live,
            limit=arguments.limit,
        )
        return _TimelineOut(
            entries=tuple(
                _TimelineEntryOut(
                    id=entry.id,
                    level=entry.level,
                    stream_id=entry.stream_id,
                    occurred_at=entry.occurred_at,
                    occurred_end=entry.occurred_end,
                    summary=entry.summary,
                    thumbnail_asset_id=entry.thumbnail_asset_id,
                    retention_tier=entry.retention_tier,
                    source_event_ids=entry.source_event_ids,
                    is_live=entry.is_live,
                )
                for entry in entries
            )
        )

    def search_events(arguments: _SearchEvents) -> _FoundEventsOut:
        hits: Sequence[SearchHit] = memory.search_events(
            arguments.query,
            limit=arguments.limit,
            level=arguments.level,
            occurred_from=arguments.occurred_from,
            occurred_until=arguments.occurred_until,
            stream_id=arguments.stream_id,
            include_live=arguments.include_live,
        ).hits
        return _FoundEventsOut(hits=tuple(_event_hit_out(hit) for hit in hits))

    def live_window(arguments: _LiveWindow) -> _LiveWindowOut:
        snapshots = memory.live_window(stream_id=arguments.stream_id)
        return _LiveWindowOut(
            snapshots=tuple(
                _LiveSnapshotOut(
                    stream_id=snap.stream_id,
                    open_event_id=snap.open_event_id,
                    started_at=snap.started_at,
                    updated_at=snap.updated_at,
                    chunk_count=snap.chunk_count,
                    summary=snap.summary,
                    recent_text=snap.recent_text,
                    asset_ids=snap.asset_ids,
                    duration_ms=snap.duration_ms,
                )
                for snap in snapshots
            )
        )

    def zoom_in(arguments: _ZoomIn) -> MediaToolOutput[_ZoomOut]:
        result = memory.zoom_in(
            arguments.event_id,
            start_ms=arguments.start_ms,
            end_ms=arguments.end_ms,
            resolution=arguments.resolution,
            fps=arguments.fps,
            max_frames=arguments.max_frames,
        )
        return MediaToolOutput(
            output=_ZoomOut(
                event_id=result.event_id,
                resolution=result.resolution,
                start_ms=result.start_ms,
                end_ms=result.end_ms,
                retention_tier=result.retention_tier,
                degraded=result.degraded,
                assets=tuple(_zoom_asset_out(item) for item in result.assets),
                transcript=result.transcript,
                metadata=_to_json_metadata(result.metadata),
            ),
            media=result.assets,
        )

    def operate(arguments: _Operate) -> _OperationOut:
        outcome = memory.operate(
            arguments.operation,
            evidence_ids=arguments.evidence_ids,
            query=arguments.query,
        )
        return _OperationOut(
            status=outcome.status,
            answer=outcome.answer,
            evidence_ids=tuple(hit.id for hit in outcome.hits),
            reason=outcome.reason,
            missing=outcome.missing,
            scope_assurance=outcome.scope_assurance,
        )

    def add_memory(arguments: _AddMemory) -> _MemoryOut:
        record = memory.add(
            arguments.content,
            occurred_at=arguments.occurred_at,
            occurred_end=arguments.occurred_end,
            metadata=arguments.metadata,
            memory_type=arguments.memory_type,
        )
        return _memory_out(record)

    def get_memory(arguments: _GetMemory) -> _MemoryOut:
        return _memory_out(memory.get(arguments.memory_id))

    return (
        Tool(
            "browse_timeline",
            tool_prompts.BROWSE_TIMELINE,
            _BrowseTimeline,
            _TimelineOut,
            browse_timeline,
        ),
        Tool(
            "search_events",
            tool_prompts.SEARCH_EVENTS,
            _SearchEvents,
            _FoundEventsOut,
            search_events,
        ),
        Tool(
            "live_window",
            tool_prompts.LIVE_WINDOW,
            _LiveWindow,
            _LiveWindowOut,
            live_window,
        ),
        Tool(
            "zoom_in",
            tool_prompts.ZOOM_IN,
            _ZoomIn,
            _ZoomOut,
            zoom_in,
        ),
        Tool(
            "operate",
            tool_prompts.OPERATE,
            _Operate,
            _OperationOut,
            operate,
        ),
        Tool(
            "add_memory",
            tool_prompts.ADD_MEMORY,
            _AddMemory,
            _MemoryOut,
            add_memory,
        ),
        Tool(
            "get_memory",
            tool_prompts.GET_MEMORY,
            _GetMemory,
            _MemoryOut,
            get_memory,
        ),
    )


class _Transcribe(_Arguments):
    memory_id: StrictStr


class _Transcript(BaseModel):
    asset_id: str
    text: str


class _Transcribed(BaseModel):
    model: str
    space: str
    transcripts: tuple[_Transcript, ...]


def transcription_tool(
    memory: Memory,
    backend: SpeechBackend | TranscriptionBackend,
    *,
    name: str = "transcribe",
) -> RegisteredTool:
    """Reuse one ASR implementation as an explicit tool over retained original media.

    Declare the backend as a resource so a registry and the ordinary transcription slot can
    share it under one Memory owner. The result is temporary; this does not write a transcript
    or turn it into a durable fact.
    """
    if not isinstance(backend, SpeechBackend | TranscriptionBackend):
        raise ValidationError("transcription tool requires a speech or transcription backend")

    def transcribe(arguments: _Transcribe) -> _Transcribed:
        record = memory.get(arguments.memory_id)
        assets = tuple(
            asset for asset in record.assets if asset.modality in backend.transcription_capabilities
        )
        if not assets:
            return _Transcribed(
                model=backend.transcription_model,
                space=backend.transcription_space,
                transcripts=(),
            )
        with memory.prepare_input(assets) as prepared:
            if isinstance(backend, TranscriptionBackend):
                texts = backend.transcribe(prepared.assets)
            else:
                texts = tuple(
                    "\n".join(turn.text for turn in analysis.turns)
                    for analysis in backend.analyze(prepared.assets)
                )
            if len(texts) != len(assets):
                raise ModelError(
                    "transcription output count did not match its input",
                    reason="response_invalid",
                    stage="transcription",
                )
        return _Transcribed(
            model=backend.transcription_model,
            space=backend.transcription_space,
            transcripts=tuple(
                _Transcript(asset_id=asset.id, text=text)
                for asset, text in zip(assets, texts, strict=True)
            ),
        )

    return Tool(
        name,
        tool_prompts.TRANSCRIBE,
        _Transcribe,
        _Transcribed,
        transcribe,
        resources=(backend,),
    )
