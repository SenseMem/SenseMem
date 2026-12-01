"""Progressive agentic recall and bounded recall planning over live and persisted events."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from opentelemetry.trace import Tracer

from sensemem._telemetry import (
    RECALL_COMPLETE,
    RECALL_EXHAUSTIVE_ROWS,
    RECALL_FALLBACK,
    RECALL_NON_SELECTIVE_STEPS,
    RECALL_OPS,
    RECALL_REPLAN,
    RECALL_SHAPE,
    mark_model_requests,
)
from sensemem._validation import non_negative_int, positive_finite, positive_int
from sensemem.content import AssetRef, Blob, ContentInput, content_atoms
from sensemem.evidence_ops import EvidenceOperationOutcome, operate_over_hits
from sensemem.exceptions import MemoryNotFoundError, ModelError, ValidationError
from sensemem.infrastructure.local.media_codec import (
    extract_zoom_media,
    parse_frame_timestamp_ms,
)
from sensemem.infrastructure.local.store._codec import datetime_text
from sensemem.infrastructure.local.store.local_store import LocalStore
from sensemem.infrastructure.local.store.rows import RecallRead, StoredAsset, StoredMemory
from sensemem.kernel.content import PreparedContent, decode_metadata
from sensemem.kernel.contracts import generation_model_name
from sensemem.kernel.derived import OperationAssets
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.live_window import LiveWindow
from sensemem.kernel.retrieval import RERANK_CANDIDATES, Retrieval
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.temporal import (
    occurrence_overlaps,
    rows_time_span,
    search_occurrence_range,
)
from sensemem.kernel.tracing import Traced
from sensemem.kernel.validation import (
    pushed_memory_types,
    strict_bool,
    validate_limit,
    validated_identifier,
    validated_memory_ids,
)
from sensemem.models.base import RecallPlanningBackend
from sensemem.prompts import recall as recall_prompts
from sensemem.recall import (
    RecallProgram,
    RecallResult,
    RecallRows,
    execute_recall_program,
    fallback_recall_program,
    parse_recall_program,
)
from sensemem.records import (
    LiveWindowSnapshot,
    SearchHit,
    SearchResult,
    TimelineEntry,
    ZoomResult,
)
from sensemem.spatial import RetrievalScope
from sensemem.types import EventLevel, MemoryCategory, Modality, RetentionTier, ZoomResolution


@dataclass(frozen=True, slots=True)
class RecallRequest:
    """Immutable inputs shared by bounded answering reads."""

    prepared: PreparedContent
    assets: OperationAssets
    ranked: tuple[SearchHit, ...]
    ranked_depth: int
    limit: int
    reference: datetime
    temporal_range: tuple[datetime, datetime] | None
    scope: RetrievalScope | None
    memory_type: MemoryCategory | None


class RecallReads:
    """Run a recall plan's reads against one store, inside the caller's open operation."""

    def __init__(
        self,
        store: LocalStore,
        hydrator: Hydrator,
        context: RecallRequest,
        retrieval: Retrieval | None = None,
        *,
        max_queries: int,
    ) -> None:
        self._store = store
        self._hydrator = hydrator
        self._context = context
        self._retrieval = retrieval
        self._max_queries = max_queries
        original = context.prepared.text.strip()
        self._cache = {original: context.ranked}
        self._depths = {original: context.ranked_depth}
        self._semantic_depths: dict[str, int] = {}
        self._unavailable: set[str] = set()
        self.queries = 0
        self.failures = 0
        self.limited: set[str] = set()

    def similar(self, query: str, *, k: int) -> RecallRows:
        if self._retrieval is None:
            rows = self._context.ranked[:k]
            return RecallRows(rows, len(rows))
        query = query.strip()
        if k > self._depths.get(query, 0):
            if self.queries >= self._max_queries:
                self.limited.add(query)
                self._unavailable.add(query)
                return RecallRows(self._cache.get(query, ())[:k], k)
            self.queries += 1
            prepared = (
                self._context.prepared
                if query == self._context.prepared.text.strip()
                else PreparedContent(query, (), Modality.TEXT, (("text", query),))
            )
            try:
                rows = self._retrieval.search_prepared(
                    prepared,
                    limit=RERANK_CANDIDATES,
                    operation=self._context.assets,
                    memory_types=pushed_memory_types(self._context.memory_type),
                    reference_at=self._context.reference,
                    temporal_range=self._context.temporal_range,
                    occurred_from=None,
                    occurred_until=None,
                    scope=self._context.scope,
                    require_unambiguous=False,
                    capture_trace=False,
                ).hits
            except ModelError:
                self.failures += 1
                self._unavailable.add(query)
                rows = self._cache.get(query, ())
            else:
                self._semantic_depths.setdefault(query, 0)
            self._cache[query] = rows
            self._depths[query] = RERANK_CANDIDATES
        if query in self._semantic_depths:
            self._semantic_depths[query] = max(self._semantic_depths[query], k)
        rows = self._cache[query][:k]
        return RecallRows(rows, len(rows))

    def semantic_routes(self) -> tuple[tuple[SearchHit, ...], ...]:
        """Retain successful reads across rounds, in discovery order at requested depth."""
        return tuple(self._cache[query][:depth] for query, depth in self._semantic_depths.items())

    def mark_unread(self, program: RecallResult) -> RecallResult:
        """A failed anchor cannot make its dependent exhaustive reads complete."""
        if not self._unavailable:
            return program
        unread: set[int] = set()
        executed = list(program.executed)
        for index, step in enumerate(program.plan.steps):
            if (
                (step.op == "similar" and (step.query or "").strip() in self._unavailable)
                or step.of in unread
                or step.time_of in unread
            ):
                unread.add(index)
                executed[index] = replace(executed[index], bounded=True)
        return replace(program, executed=tuple(executed))

    def match(
        self,
        terms: Sequence[str],
        *,
        any_of: bool,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        modality: Modality | None,
        memory_type: MemoryCategory | None,
        max_rows: int,
        entity_id: str | None = None,
    ) -> RecallRows:
        place_id = None if self._context.scope is None else self._context.scope.place_id
        return self._hits(
            self._store.recall.match_memories(
                tuple(terms),
                any_of=any_of,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                modality=None if modality is None else modality.value,
                memory_type=self._memory_type(memory_type),
                max_rows=max_rows,
                place_id=place_id,
                entity_id=entity_id,
            )
        )

    def window(
        self,
        *,
        occurred_from: datetime,
        occurred_until: datetime,
        modality: Modality | None,
        memory_type: MemoryCategory | None,
        max_rows: int,
    ) -> RecallRows:
        place_id = None if self._context.scope is None else self._context.scope.place_id
        return self._hits(
            self._store.recall.memories_in_window(
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                modality=None if modality is None else modality.value,
                memory_type=self._memory_type(memory_type),
                max_rows=max_rows,
                place_id=place_id,
            )
        )

    def neighbors(
        self,
        memory_ids: Sequence[str],
        *,
        before: int,
        after: int,
        max_rows: int,
    ) -> RecallRows:
        place_id = None if self._context.scope is None else self._context.scope.place_id
        return self._hits(
            self._store.recall.neighbor_memories(
                tuple(memory_ids),
                before=before,
                after=after,
                max_rows=max_rows,
                place_id=place_id,
            )
        )

    def entity(self, name: str, *, max_rows: int) -> RecallRows:
        """Read what is known about a labeled entity, degrading to text match when unlabeled."""
        entity_id = next(
            (
                entity.entity_id
                for entity in self._store.entities.list_entities(limit=1_000)
                if entity.label == name
            ),
            None,
        )
        return self.match(
            () if entity_id is not None else (name,),
            any_of=True,
            occurred_from=None,
            occurred_until=None,
            modality=None,
            memory_type=None,
            max_rows=max_rows,
            entity_id=entity_id,
        )

    def time_span(self, rows: Sequence[SearchHit]) -> tuple[datetime, datetime] | None:
        """Bound a later recall read by these rows' event times and stated dates."""
        return rows_time_span(rows, self._context.reference)

    def chronological(self, rows: Sequence[SearchHit]) -> tuple[SearchHit, ...]:
        """Keep SQLite's corpus order when timestamps tie across different reads."""
        by_id = {hit.id: hit for hit in rows}
        return tuple(
            by_id[memory_id] for memory_id in self._store.recall.order_memory_ids(tuple(by_id))
        )

    def _memory_type(self, requested: MemoryCategory | None) -> str | None:
        """The caller's own memory_type wins: a plan may not widen the question's scope."""
        chosen = self._context.memory_type or requested
        return None if chosen is None else chosen.value

    def _hits(self, read: RecallRead) -> RecallRows:
        return RecallRows(
            tuple(
                self._hydrator.search_hit(memory, 0.0)
                for memory in read
                if self._context.memory_type is None
                or memory.memory_type == self._context.memory_type.value
            ),
            read.selected,
        )


class Recall(Traced):
    """Plan and execute bounded reads for answering without generating answers."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        store: LocalStore,
        settings: ResolvedSettings,
        hydrator: Hydrator,
        retrieval: Retrieval,
        planner: RecallPlanningBackend | None,
    ) -> None:
        super().__init__(tracer)
        self._store = store
        self._settings = settings
        self._hydrator = hydrator
        self._retrieval = retrieval
        self._planner = planner

    def reads(self, context: RecallRequest) -> RecallReads:
        return RecallReads(
            self._store,
            self._hydrator,
            context,
            self._retrieval if self._settings.recall_query_expansion else None,
            max_queries=self._settings.recall_max_queries,
        )

    def execute(
        self, context: RecallRequest, reads: RecallReads, *, attempted: str
    ) -> RecallResult | None:
        """Plan and run this question's reads, or None when planning is off."""
        if not self._settings.recall_planning:
            return None
        with self._trace("sensemem.recall", kind="stage") as span:
            question, k = context.prepared.text, context.limit
            plan = self.plan(
                question,
                reference_at=context.reference,
                k=k,
                attempted=attempted,
            )
            program = execute_recall_program(
                plan,
                reads,
                limit=k,
                active_records=self._store.recall.recall_digest().records,
            )
            program = reads.mark_unread(program)
            span.set_attributes(
                {
                    RECALL_SHAPE: plan.shape,
                    RECALL_OPS: tuple(step.op for step in plan.steps),
                    RECALL_EXHAUSTIVE_ROWS: len(program.exhaustive),
                    RECALL_COMPLETE: program.complete,
                    RECALL_NON_SELECTIVE_STEPS: program.non_selective_steps,
                    RECALL_REPLAN: bool(attempted),
                    RECALL_FALLBACK: plan == fallback_recall_program(question, k=k),
                }
            )
            return program

    def plan(
        self,
        question: str,
        *,
        reference_at: datetime,
        k: int,
        attempted: str = "",
    ) -> RecallProgram:
        """Ask the answerer how to read for this question, or keep today's single search."""
        planner = self._planner
        if planner is None or not question.strip():
            return fallback_recall_program(question, k=k)
        model = generation_model_name(planner)
        with self._model_trace(
            "generation",
            "plan",
            model=model,
            batch_size=1,
            modalities=(Modality.TEXT,),
        ):
            mark_model_requests(1)
            digest = self.corpus_digest()
            try:
                payload = planner.plan_recall(
                    question,
                    reference_at=reference_at,
                    corpus_digest=digest,
                    attempted=attempted,
                )
            except ModelError:
                return fallback_recall_program(question, k=k)
        if payload is None:
            return fallback_recall_program(question, k=k)
        return parse_recall_program(payload, reference_at=reference_at) or fallback_recall_program(
            question, k=k
        )

    def corpus_digest(self) -> str:
        """Describe the active corpus in one line, so a plan cannot ask for what is not there."""
        digest = self._store.recall.recall_digest()
        return recall_prompts.corpus_digest(
            digest.records,
            earliest=None if digest.earliest is None else datetime_text(digest.earliest),
            latest=None if digest.latest is None else datetime_text(digest.latest),
            modalities=digest.modalities,
            named_entities=digest.named_entities,
            max_queries=(
                self._settings.recall_max_queries if self._settings.recall_query_expansion else None
            ),
        )


def _optional_event_level(level: EventLevel | None) -> EventLevel | None:
    if level is not None and not isinstance(level, EventLevel):
        raise ValidationError("level must be an EventLevel value")
    return level


def _optional_stream_id(stream_id: str | None) -> str | None:
    return None if stream_id is None else validated_identifier(stream_id, "stream_id")


def _timeline_entry(memory: StoredMemory) -> TimelineEntry:
    thumbnail = next(
        (asset.asset_id for asset in memory.assets if asset.modality == "image"),
        None,
    )
    return TimelineEntry(
        id=memory.memory_id,
        level=EventLevel(memory.event_level),
        stream_id=memory.stream_id,
        occurred_at=memory.occurred_at or memory.created_at,
        occurred_end=memory.occurred_end,
        summary=memory.content,
        thumbnail_asset_id=thumbnail,
        retention_tier=RetentionTier(memory.retention_tier),
        source_event_ids=memory.source_event_ids,
        is_live=False,
    )


def _query_text(query: ContentInput) -> str:
    atoms = content_atoms(query, name="query")
    return " ".join(atom.strip() for atom in atoms if isinstance(atom, str) and atom.strip())


def _validate_zoom_args(
    event_id: str,
    start_ms: int | None,
    end_ms: int | None,
    resolution: ZoomResolution,
    fps: float,
    max_frames: int,
) -> str:
    normalized_id = validated_identifier(event_id, "event_id")
    if not isinstance(resolution, ZoomResolution):
        raise ValidationError("zoom resolution is invalid")
    if start_ms is not None:
        non_negative_int(start_ms, "start_ms")
    if end_ms is not None:
        non_negative_int(end_ms, "end_ms")
    if start_ms is not None and end_ms is not None and end_ms <= start_ms:
        raise ValidationError("end_ms must be greater than start_ms")
    positive_finite(fps, "fps")
    positive_int(max_frames, "max_frames")
    return normalized_id


def _matching_zoom_assets(
    assets: Sequence[StoredAsset], resolution: ZoomResolution
) -> tuple[StoredAsset, ...]:
    if resolution is ZoomResolution.AUDIO:
        audio = tuple(asset for asset in assets if asset.modality == "audio")
        return audio or tuple(asset for asset in assets if asset.modality == "video")
    video = tuple(asset for asset in assets if asset.modality == "video")
    if video or resolution is ZoomResolution.HIGH_FPS_FRAMES:
        return video
    return tuple(asset for asset in assets if asset.modality == "audio")


def _relative_slice_bounds(
    asset: StoredAsset, start_ms: int | None, end_ms: int | None
) -> tuple[bool, int | None, int | None]:
    if asset.start_ms is None and asset.end_ms is None:
        return True, start_ms, end_ms
    seg_start = asset.start_ms or 0
    seg_end = asset.end_ms
    if end_ms is not None and end_ms <= seg_start:
        return False, None, None
    if start_ms is not None and seg_end is not None and start_ms >= seg_end:
        return False, None, None
    rel_start = None if start_ms is None else max(0, start_ms - seg_start)
    if end_ms is None:
        rel_end = None
    elif seg_end is None:
        rel_end = end_ms - seg_start
    else:
        rel_end = min(end_ms, seg_end) - seg_start
    return True, rel_start, rel_end


class ProgressiveRecall(Traced):
    """SenseMem 2.0 progressive agentic recall primitives over live and persisted events."""

    def __init__(
        self,
        tracer: Tracer,
        storage: Storage,
        hydrator: Hydrator,
        live_window: LiveWindow,
        retrieval: Retrieval,
    ) -> None:
        super().__init__(tracer)
        self._store = storage.store
        self._assets = storage.assets
        self._write_lock = storage.write_lock
        self._hydrator = hydrator
        self._live_window = live_window
        self._retrieval = retrieval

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
        """List coarse timeline entries across persisted events and optional live snapshots."""
        validate_limit(limit, maximum=1_000)
        include_live = strict_bool(include_live, "include_live")
        start, end = search_occurrence_range(start, end)
        level = _optional_event_level(level)
        stream_id = _optional_stream_id(stream_id)
        with self._trace("sensemem.browse_timeline", kind="operation"):
            with translate_storage_errors("browse timeline"):
                persisted = self._store.records.list_timeline(
                    start=start,
                    end=end,
                    event_level=None if level is None else level.value,
                    stream_id=stream_id,
                    limit=limit,
                )
            by_id: dict[str, TimelineEntry] = {
                memory.memory_id: _timeline_entry(memory) for memory in persisted
            }
            if include_live:
                for entry in self._live_window.browse_live(
                    start=start, end=end, stream_id=stream_id
                ):
                    if level is None or entry.level is level:
                        by_id.setdefault(entry.id, entry)
            ordered = sorted(
                by_id.values(),
                key=lambda entry: (entry.occurred_at, entry.is_live, entry.id),
            )
            return tuple(ordered[:limit])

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
        """Search closed storage and the live ring buffer, deduplicating and ranking by score."""
        validate_limit(limit, maximum=100)
        include_live = strict_bool(include_live, "include_live")
        level = _optional_event_level(level)
        stream_id = _optional_stream_id(stream_id)
        occurred_from, occurred_until = search_occurrence_range(occurred_from, occurred_until)
        with self._trace("sensemem.search_events", kind="operation"):
            fetch_limit = limit if level is None and stream_id is None else 100
            outcome = self._retrieval.search_with_outcome(
                query,
                limit=fetch_limit,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
            )
            by_id = self._filtered_closed_hits(outcome.hits, level=level, stream_id=stream_id)
            text = _query_text(query)
            if include_live and (text or outcome.query_vectors):
                self._merge_live_hits(
                    by_id,
                    text or outcome.query_text,
                    query_vectors=outcome.query_vectors,
                    level=level,
                    occurred_from=occurred_from,
                    occurred_until=occurred_until,
                    stream_id=stream_id,
                    limit=limit,
                )
            ranked = sorted(by_id.values(), key=lambda hit: (-hit.score, hit.id))
            return SearchResult(hits=tuple(ranked[:limit]), trace=outcome.trace)

    def live_window(self, stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]:
        """Inspect active open-event snapshots in the non-blocking live ring buffer."""
        stream_id = _optional_stream_id(stream_id)
        with self._trace("sensemem.live_window", kind="operation"):
            return self._live_window.snapshot(stream_id=stream_id)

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
        """Fetch high-resolution media slices or tier-degraded fallbacks for one event."""
        normalized_id = _validate_zoom_args(event_id, start_ms, end_ms, resolution, fps, max_frames)
        with self._trace("sensemem.zoom_in", kind="operation"):
            live = self._live_window.zoom_live(
                normalized_id,
                start_ms=start_ms,
                end_ms=end_ms,
                resolution=resolution,
                fps=fps,
                max_frames=max_frames,
            )
            if live is not None:
                return live
            with self._write_lock, translate_storage_errors("zoom into memory"):
                memory = self._store.records.read_memory(normalized_id)
            if memory is None:
                raise MemoryNotFoundError(f"memory does not exist: {normalized_id}")
            return self._zoom_stored_memory(
                memory,
                start_ms=start_ms,
                end_ms=end_ms,
                resolution=resolution,
                fps=fps,
                max_frames=max_frames,
            )

    def operate(
        self,
        operation: str | Mapping[str, object],
        *,
        evidence_ids: Sequence[str] | None = None,
        query: str = "",
    ) -> EvidenceOperationOutcome:
        """Hydrate evidence_ids or search by query and run one deterministic evidence operation."""
        if not isinstance(operation, (str, Mapping)):
            raise ValidationError("operation must be a JSON string or mapping")
        if not isinstance(query, str):
            raise ValidationError("query must be text")
        with self._trace("sensemem.operate", kind="operation"):
            hits = self._operate_hits(evidence_ids=evidence_ids, query=query)
            return operate_over_hits(operation, hits, question=query)

    def _filtered_closed_hits(
        self,
        hits: Sequence[SearchHit],
        *,
        level: EventLevel | None,
        stream_id: str | None,
    ) -> dict[str, SearchHit]:
        by_id: dict[str, SearchHit] = {}
        for hit in hits:
            if (level is None or hit.event_level is level) and (
                stream_id is None or hit.stream_id == stream_id
            ):
                by_id[hit.id] = hit
        return by_id

    def _merge_live_hits(
        self,
        by_id: dict[str, SearchHit],
        query_text: str,
        *,
        query_vectors: tuple[tuple[float, ...], ...] = (),
        level: EventLevel | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        stream_id: str | None,
        limit: int,
    ) -> None:
        for hit in self._live_window.search_live(
            query_text,
            None,
            query_vectors=query_vectors,
            stream_id=stream_id,
            limit=limit,
        ):
            if level is not None and hit.event_level is not level:
                continue
            if not occurrence_overlaps(
                hit.occurred_at, hit.occurred_end, occurred_from, occurred_until
            ):
                continue
            existing = by_id.get(hit.id)
            if existing is None or hit.score > existing.score:
                by_id[hit.id] = hit

    def _zoom_stored_memory(
        self,
        memory: StoredMemory,
        *,
        start_ms: int | None,
        end_ms: int | None,
        resolution: ZoomResolution,
        fps: float,
        max_frames: int,
    ) -> ZoomResult:
        if not memory.assets and memory.source_event_ids:
            return self._zoom_compacted_memory(
                memory,
                start_ms=start_ms,
                end_ms=end_ms,
                resolution=resolution,
                fps=fps,
                max_frames=max_frames,
            )
        tier = RetentionTier(memory.retention_tier)
        metadata = dict(decode_metadata(memory.metadata_json))
        transcript = memory.content or "\n".join(
            asset.transcript for asset in memory.assets if asset.transcript
        )
        if tier is RetentionTier.COLD or not memory.assets:
            return ZoomResult(
                event_id=memory.memory_id,
                resolution=resolution,
                start_ms=start_ms,
                end_ms=end_ms,
                retention_tier=tier,
                degraded=True,
                assets=(),
                transcript=transcript,
                metadata=metadata,
            )
        if tier is RetentionTier.WARM and resolution is ZoomResolution.CLIP:
            return self._warm_clip_fallback(
                memory, tier, start_ms, end_ms, resolution, transcript, metadata
            )
        playable = _matching_zoom_assets(memory.assets, resolution)
        if playable:
            blobs = self._slice_zoom_assets(
                playable,
                start_ms=start_ms,
                end_ms=end_ms,
                resolution=resolution,
                fps=fps,
                max_frames=max_frames,
            )
            _attach_frame_timestamps(metadata, blobs)
            return ZoomResult(
                event_id=memory.memory_id,
                resolution=resolution,
                start_ms=start_ms,
                end_ms=end_ms,
                retention_tier=tier,
                degraded=False,
                assets=blobs,
                transcript=transcript,
                metadata=metadata,
            )
        fallback_refs = (
            ()
            if resolution is ZoomResolution.AUDIO
            else tuple(
                self._hydrator.asset_ref(asset)
                for asset in memory.assets
                if asset.modality == "image"
            )
        )
        _attach_frame_timestamps(metadata, fallback_refs)
        return ZoomResult(
            event_id=memory.memory_id,
            resolution=resolution,
            start_ms=start_ms,
            end_ms=end_ms,
            retention_tier=tier,
            degraded=True,
            assets=fallback_refs,
            transcript=transcript,
            metadata=metadata,
        )

    def _zoom_compacted_memory(
        self,
        memory: StoredMemory,
        *,
        start_ms: int | None,
        end_ms: int | None,
        resolution: ZoomResolution,
        fps: float,
        max_frames: int,
    ) -> ZoomResult:
        """Resolve compacted EPISODE/DAY events down to underlying atomic media slices."""
        parent_start = memory.occurred_at or memory.created_at
        collected_assets: list[AssetRef | Blob] = []
        frame_timestamps: list[int] = []
        transcripts: list[str] = []
        tiers: list[RetentionTier] = []
        any_non_degraded = False
        remaining_frames = max_frames

        for child in self._collect_zoom_descendants(memory):
            bounds = _child_relative_ms_bounds(
                parent_start,
                child.occurred_at or child.created_at,
                child.occurred_end or child.occurred_at or child.created_at,
                start_ms=start_ms,
                end_ms=end_ms,
            )
            if bounds is None:
                continue
            rel_start_ms, child_start, child_end = bounds
            if resolution is ZoomResolution.HIGH_FPS_FRAMES and remaining_frames <= 0:
                break
            child_zoom = self._zoom_stored_memory(
                child,
                start_ms=child_start,
                end_ms=child_end,
                resolution=resolution,
                fps=fps,
                max_frames=max(1, remaining_frames),
            )
            tiers.append(child_zoom.retention_tier)
            if child_zoom.transcript.strip():
                transcripts.append(child_zoom.transcript.strip())
            if child_zoom.assets and not child_zoom.degraded:
                any_non_degraded = True
            _extend_compacted_timestamps(frame_timestamps, child_zoom, rel_start_ms)
            added = _take_zoom_assets(
                collected_assets,
                child_zoom.assets,
                remaining_frames=(
                    remaining_frames if resolution is ZoomResolution.HIGH_FPS_FRAMES else None
                ),
            )
            remaining_frames -= added

        effective_tier = _dominant_retention_tier(tiers)
        metadata = dict(decode_metadata(memory.metadata_json))
        if frame_timestamps:
            metadata["frame_timestamps_ms"] = frame_timestamps[: len(collected_assets)]
        return ZoomResult(
            event_id=memory.memory_id,
            resolution=resolution,
            start_ms=start_ms,
            end_ms=end_ms,
            retention_tier=effective_tier,
            degraded=not any_non_degraded or not collected_assets,
            assets=tuple(collected_assets),
            transcript=memory.content.strip() or "\n".join(transcripts),
            metadata=metadata,
        )

    def _collect_zoom_descendants(self, root: StoredMemory) -> tuple[StoredMemory, ...]:
        visited: set[str] = {root.memory_id}
        frontier: list[StoredMemory] = [root]
        leaves: list[StoredMemory] = []
        for _depth in range(4):
            next_ids: list[str] = []
            for node in frontier:
                for source_id in node.source_event_ids:
                    if source_id not in visited:
                        visited.add(source_id)
                        next_ids.append(source_id)
            if not next_ids:
                break
            with self._write_lock, translate_storage_errors("read descendant zoom events"):
                children = self._store.records.read_memories(next_ids, active_only=True)
            frontier = []
            for child in children:
                if child.assets or not child.source_event_ids:
                    leaves.append(child)
                else:
                    frontier.append(child)
            if not frontier:
                break
        leaves.sort(key=lambda item: (item.occurred_at or item.created_at, item.memory_id))
        return tuple(leaves)

    def _warm_clip_fallback(
        self,
        memory: StoredMemory,
        tier: RetentionTier,
        start_ms: int | None,
        end_ms: int | None,
        resolution: ZoomResolution,
        transcript: str,
        metadata: Mapping[str, object],
    ) -> ZoomResult:
        warm_refs: tuple[AssetRef, ...] = tuple(
            self._hydrator.asset_ref(asset)
            for asset in memory.assets
            if asset.modality in {"image", "audio"}
        )
        if not warm_refs:
            warm_refs = tuple(self._hydrator.asset_ref(asset) for asset in memory.assets)
        out_metadata = dict(metadata)
        _attach_frame_timestamps(out_metadata, warm_refs)
        return ZoomResult(
            event_id=memory.memory_id,
            resolution=resolution,
            start_ms=start_ms,
            end_ms=end_ms,
            retention_tier=tier,
            degraded=True,
            assets=warm_refs,
            transcript=transcript,
            metadata=out_metadata,
        )

    def _slice_zoom_assets(
        self,
        assets: Sequence[StoredAsset],
        *,
        start_ms: int | None,
        end_ms: int | None,
        resolution: ZoomResolution,
        fps: float,
        max_frames: int,
    ) -> tuple[Blob, ...]:
        resolved: list[tuple[Path, int | None, int | None]] = []
        with self._write_lock, translate_storage_errors("resolve zoom media"):
            for asset in assets:
                overlaps, rel_start, rel_end = _relative_slice_bounds(asset, start_ms, end_ms)
                if overlaps:
                    resolved.append((self._assets.resolve(asset), rel_start, rel_end))
        blobs: list[Blob] = []
        for path, rel_start, rel_end in resolved:
            blobs.extend(
                extract_zoom_media(
                    path,
                    start_ms=rel_start,
                    end_ms=rel_end,
                    resolution=resolution,
                    fps=fps,
                    max_frames=max_frames,
                )
            )
            if resolution is ZoomResolution.HIGH_FPS_FRAMES and len(blobs) >= max_frames:
                return tuple(blobs[:max_frames])
        return tuple(blobs)

    def _operate_hits(
        self, *, evidence_ids: Sequence[str] | None, query: str
    ) -> tuple[SearchHit, ...]:
        if evidence_ids is not None:
            ids = validated_memory_ids(evidence_ids, deduplicate=True)
            if not ids:
                return ()
            with self._write_lock, translate_storage_errors("hydrate evidence for operation"):
                memories = self._store.records.read_memories(ids, active_only=True)
            return tuple(self._hydrator.search_hit(memory, 1.0) for memory in memories)
        if query.strip():
            return self.search_events(query).hits
        return ()


def _attach_frame_timestamps(
    metadata: dict[str, object],
    items: Sequence[AssetRef | Blob],
) -> None:
    timestamps = [ts for item in items if (ts := parse_frame_timestamp_ms(item.name)) is not None]
    if timestamps:
        metadata["frame_timestamps_ms"] = timestamps


def _child_relative_ms_bounds(
    parent_start: datetime,
    child_start: datetime,
    child_end: datetime,
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> tuple[int, int | None, int | None] | None:
    rel_start_ms = max(0, round((child_start - parent_start).total_seconds() * 1000.0))
    rel_end_ms = max(rel_start_ms + 1, round((child_end - parent_start).total_seconds() * 1000.0))
    if start_ms is not None and rel_end_ms <= start_ms:
        return None
    if end_ms is not None and rel_start_ms >= end_ms:
        return None
    rel_child_start = None if start_ms is None else max(0, start_ms - rel_start_ms)
    rel_child_end = None if end_ms is None else min(rel_end_ms, end_ms) - rel_start_ms
    if (
        rel_child_start is not None
        and rel_child_end is not None
        and rel_child_end <= rel_child_start
    ):
        return None
    return rel_start_ms, rel_child_start, rel_child_end


def _extend_compacted_timestamps(
    target: list[int],
    child_zoom: ZoomResult,
    rel_start_ms: int,
) -> None:
    child_ts = child_zoom.metadata.get("frame_timestamps_ms")
    if isinstance(child_ts, Sequence) and not isinstance(child_ts, (str, bytes)):
        target.extend(rel_start_ms + ts for ts in child_ts if isinstance(ts, int))


def _take_zoom_assets(
    target: list[AssetRef | Blob],
    assets: Sequence[AssetRef | Blob],
    *,
    remaining_frames: int | None,
) -> int:
    if remaining_frames is None:
        target.extend(assets)
        return 0
    taken = list(assets[:remaining_frames])
    target.extend(taken)
    return len(taken)


def _dominant_retention_tier(tiers: Sequence[RetentionTier]) -> RetentionTier:
    if RetentionTier.HOT in tiers:
        return RetentionTier.HOT
    if RetentionTier.WARM in tiers:
        return RetentionTier.WARM
    return RetentionTier.COLD
