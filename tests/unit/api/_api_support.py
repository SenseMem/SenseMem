"""Shared values and result fixtures for REST and MCP adapter tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sensemem._capacity import Capacity
from sensemem.content import AssetRef, Blob, ContentInput
from sensemem.events import CompactionReport
from sensemem.evidence_ops import EvidenceOperationOutcome
from sensemem.records import (
    AnswerResult,
    EntityState,
    LiveWindowSnapshot,
    MemoryRecord,
    RetentionPolicy,
    RetentionReport,
    RetrievalCandidateTrace,
    RetrievalRejection,
    RetrievalTrace,
    SearchHit,
    SearchResult,
    TimelineEntry,
    ZoomResult,
)
from sensemem.spatial import RetrievalScope
from sensemem.stream_values import StreamChunk
from sensemem.types import (
    AnswerPolicy,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
    ZoomResolution,
)

NOW = datetime(2026, 8, 27, 12, 0, tzinfo=timezone.utc)
OCCURRED_FROM = datetime(2026, 8, 27, tzinfo=timezone.utc)
OCCURRED_UNTIL = datetime(2026, 8, 28, tzinfo=timezone.utc)
ENVELOPE_FIELDS = {
    "code",
    "reason",
    "retryable",
    "stage",
    "subject",
    "message",
    "trace_id",
    "issues",
}
ASSET = AssetRef(
    id="asset_image",
    modality=Modality.IMAGE,
    media_type="image/png",
    size_bytes=3,
    sha256="a" * 64,
    name="frame.png",
    path=Path("/private/sensemem/assets/frame.png"),
)


class MemoryStub:
    """Record SDK calls shared by the REST and MCP transport fixtures."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.close_count = 0
        self.failure = failure

    def search(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        scope: RetrievalScope | None = None,
        explain: bool = False,
    ) -> SearchResult:
        del scope
        self._fail()
        self.calls.append(
            (
                "search",
                query,
                limit,
                memory_type,
                reference_at,
                occurred_from,
                occurred_until,
            )
        )
        return SearchResult(hits=() if explain else (_hit(),), trace=_trace() if explain else None)

    def ask(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> AnswerResult:
        del scope
        self._fail()
        self.calls.append(("ask", question, limit, memory_type, reference_at, answer_policy))
        return AnswerResult(answer="The toolbox is blue.", hits=(_hit(),))

    def browse_timeline(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        level: EventLevel | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
        limit: int = 50,
    ) -> tuple[TimelineEntry, ...]:
        self._fail()
        self.calls.append(("browse_timeline", start, end, level, stream_id, include_live, limit))
        return (_timeline_entry(),)

    def search_events(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        level: EventLevel | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
    ) -> SearchResult:
        self._fail()
        self.calls.append(
            (
                "search_events",
                query,
                limit,
                level,
                occurred_from,
                occurred_until,
                stream_id,
                include_live,
            )
        )
        return SearchResult(hits=(_hit(),))

    def live_window(self, stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]:
        self._fail()
        self.calls.append(("live_window", stream_id))
        return (_live_snapshot(),)

    def zoom_in(
        self,
        event_id: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        resolution: ZoomResolution = ZoomResolution.CLIP,
        fps: float = 2.0,
        max_frames: int = 16,
    ) -> ZoomResult:
        self._fail()
        self.calls.append(("zoom_in", event_id, start_ms, end_ms, resolution, fps, max_frames))
        return _zoom_result(event_id, resolution=resolution, start_ms=start_ms, end_ms=end_ms)

    def operate(
        self,
        operation: str | Mapping[str, object],
        *,
        evidence_ids: Sequence[str] | None = None,
        query: str = "",
    ) -> EvidenceOperationOutcome:
        self._fail()
        self.calls.append(("operate", operation, tuple(evidence_ids or ()), query))
        return _operate_outcome()

    def ingest_chunk(self, chunk: StreamChunk) -> tuple[LiveWindowSnapshot, MemoryRecord | None]:
        self._fail()
        self.calls.append(("ingest_chunk", chunk))
        return _live_snapshot(stream_id=chunk.stream_id), None

    def flush_stream(self, stream_id: str) -> MemoryRecord | None:
        self._fail()
        self.calls.append(("flush_stream", stream_id))
        return _record(
            memory_id="event_1",
            event_level=EventLevel.ATOMIC,
            stream_id=stream_id,
        )

    def compact_events(
        self,
        *,
        stream_id: str | None = None,
        episode_gap_seconds: float = 300.0,
        min_atomic_per_episode: int = 2,
    ) -> CompactionReport:
        self._fail()
        self.calls.append(
            ("compact_events", stream_id, episode_gap_seconds, min_atomic_per_episode)
        )
        return CompactionReport(
            episodes_created=1,
            days_created=1,
            atomic_compacted=2,
            episodes_compacted=1,
        )

    def apply_retention(
        self,
        policy: RetentionPolicy | None = None,
        *,
        now: datetime | None = None,
    ) -> RetentionReport:
        self._fail()
        self.calls.append(("apply_retention", policy, now))
        return RetentionReport(
            demoted_to_warm=1,
            demoted_to_cold=0,
            bytes_reclaimed=1024,
            hot_bytes=0,
            warm_bytes=256,
        )

    def upsert_entity(
        self,
        entity_id: str,
        *,
        label: str | None = None,
        state: Mapping[str, object] | None = None,
    ) -> EntityState:
        self._fail()
        self.calls.append(("upsert_entity", entity_id, label, dict(state or {})))
        return _entity_state(entity_id, label=label, state=state)

    def get_entity(self, entity_id: str) -> EntityState | None:
        self._fail()
        self.calls.append(("get_entity", entity_id))
        return _entity_state(entity_id)

    def list_entities(self, *, limit: int = 100) -> tuple[EntityState, ...]:
        self._fail()
        self.calls.append(("list_entities", limit))
        return (_entity_state("entity_1"),)

    def delete_entity(self, entity_id: str) -> bool:
        self._fail()
        self.calls.append(("delete_entity", entity_id))
        return True

    def stats(self) -> dict[str, object]:
        self._fail()
        self.calls.append(("stats",))
        return {
            "records": 1,
            "earliest": NOW,
            "latest": NOW,
            "modalities": ["text"],
            "entities": 1,
            "named_entities": 1,
            "hot_bytes": 128,
            "warm_bytes": 0,
            "cold_bytes": 0,
            "live_streams": 1,
            "live_chunks": 2,
        }

    def close(self) -> None:
        self.close_count += 1

    def _request_capacity(self) -> Capacity:
        return Capacity(32)

    def _stream_workers(self) -> None:
        return None

    def _fail(self) -> None:
        if self.failure is not None:
            raise self.failure


def _record(
    memory_id: str = "memory_1",
    content: str = "The toolbox is blue.",
    *,
    occurred_at: datetime | None = None,
    occurred_end: datetime | None = None,
    metadata: Mapping[str, object] | None = None,
    assets: tuple[AssetRef, ...] = (),
    modality: Modality = Modality.TEXT,
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
    event_level: EventLevel = EventLevel.RAW,
    stream_id: str | None = None,
    source_event_ids: tuple[str, ...] = (),
    retention_tier: RetentionTier = RetentionTier.HOT,
) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id,
        content=content,
        modality=modality,
        memory_type=memory_type,
        event_level=event_level,
        stream_id=stream_id,
        source_event_ids=source_event_ids,
        retention_tier=retention_tier,
        assets=assets,
        created_at=NOW,
        occurred_at=occurred_at,
        occurred_end=occurred_end,
        metadata=metadata or {},
    )


def _timeline_entry(event_id: str = "event_1") -> TimelineEntry:
    return TimelineEntry(
        id=event_id,
        level=EventLevel.ATOMIC,
        stream_id="cam-1",
        occurred_at=NOW,
        occurred_end=NOW + timedelta(seconds=2),
        summary="The toolbox is blue.",
        thumbnail_asset_id=None,
        retention_tier=RetentionTier.HOT,
        source_event_ids=(),
        is_live=False,
    )


def _live_snapshot(stream_id: str = "cam-1") -> LiveWindowSnapshot:
    return LiveWindowSnapshot(
        stream_id=stream_id,
        open_event_id=f"live-{stream_id}-1",
        started_at=NOW,
        updated_at=NOW,
        chunk_count=1,
        summary="The toolbox is blue.",
        recent_text="The toolbox is blue.",
        asset_ids=(),
        duration_ms=1000,
    )


def _zoom_result(
    event_id: str = "event_1",
    *,
    resolution: ZoomResolution = ZoomResolution.CLIP,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> ZoomResult:
    return ZoomResult(
        event_id=event_id,
        resolution=resolution,
        start_ms=start_ms,
        end_ms=end_ms,
        retention_tier=RetentionTier.HOT,
        degraded=False,
        assets=(Blob(b"clip", "video/mp4", "clip.mp4"),),
        transcript="The toolbox is blue.",
        metadata={"stream_id": "cam-1"},
    )


def _operate_outcome() -> EvidenceOperationOutcome:
    return EvidenceOperationOutcome(
        status="executed",
        answer="1",
        hits=(_hit(),),
        reason=None,
        missing=(),
        scope_assurance="model_assessed",
    )


def _entity_state(
    entity_id: str = "entity_1",
    *,
    label: str | None = "Ann",
    state: Mapping[str, object] | None = None,
) -> EntityState:
    return EntityState(
        entity_id=entity_id,
        label=label,
        state={"role": "visitor"} if state is None else dict(state),
        created_at=NOW,
        updated_at=NOW,
    )


def _trace() -> RetrievalTrace:
    return RetrievalTrace(
        candidates=(
            RetrievalCandidateTrace(
                memory_id="memory_1",
                index_ids=("index_1",),
                dense_relevance=0.42,
                dense_confidence=None,
                lexical_relevance=None,
                lexical_rerank_bonus=None,
                lexical_match=False,
                gate_relevance=0.31,
                base_relevance=None,
                reinforcement_factor=None,
                temporal_factor=None,
                retention_factor=None,
                final_score=0.4,
                reranking_score=None,
                rank=None,
                rejected_by=RetrievalRejection.MINIMUM_RELEVANCE,
            ),
        ),
        candidate_limit=50,
        exhaustive=True,
        ambiguous=True,
    )


def _hit() -> SearchHit:
    return SearchHit(
        id="memory_1",
        content="The toolbox is blue.",
        score=0.9,
        modality=Modality.TEXT,
        created_at=NOW,
    )
