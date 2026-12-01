"""The answer plane: ground evidence, route generation, and validate streamed answers.

Retrieval ranks candidates and Recall owns bounded planning and reads. Answering coordinates
answer attempts and sends their evidence through the selected generation backend.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from time import perf_counter

from opentelemetry import trace
from opentelemetry.trace import Tracer

from sensemem._telemetry import (
    ASYNC_QUEUE_TIME,
    EXPANSION_EDGES,
    EXPANSION_ROWS,
    MODEL_TTFT,
    OPERATION_TTFT,
    RECALL_QUERY_BUDGET_DROPPED,
    RECALL_QUERY_CANDIDATES,
    RECALL_QUERY_COUNT,
    RECALL_QUERY_FAILURES,
    RECALL_QUERY_GROUNDED,
    RECALL_QUERY_LIMITED,
    RECALL_QUERY_NEW_CANDIDATES,
    RECALL_QUERY_OMITTED,
    RECALL_QUERY_SELECTED,
    _record_generation_inputs,
    _record_retrieval_results,
    current_model_request_count,
    mark_model_requests,
)
from sensemem.content import ContentInput
from sensemem.exceptions import ModelError, SenseMemError, StorageError, ValidationError
from sensemem.infrastructure.local.store.rows import StoredAsset
from sensemem.kernel import grounding
from sensemem.kernel.content import PreparedContent, memory_modality, prepared_modalities
from sensemem.kernel.contracts import Backends, generation_model_name
from sensemem.kernel.derived import (
    OperationAssets,
    derived_modalities,
    has_stream_description,
    has_stream_transcript,
    route_input,
)
from sensemem.kernel.execution import ASYNC_QUEUE_TIME_MS, Execution
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.live_window import LiveWindow
from sensemem.kernel.materialization import Materializer
from sensemem.kernel.recall import ProgressiveRecall, Recall, RecallReads, RecallRequest
from sensemem.kernel.retrieval import RERANK_CANDIDATES, Retrieval
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.speech import Speech
from sensemem.kernel.temporal import (
    occurrence_overlaps,
    query_temporal_range,
    resolved_reference_at,
    temporal_context,
)
from sensemem.kernel.tracing import Traced
from sensemem.kernel.validation import (
    optional_memory_type,
    pushed_memory_types,
    validate_answer_policy,
    validate_limit,
    validated_retrieval_scope,
)
from sensemem.kernel.vision import Vision
from sensemem.models.base import (
    GenerationBackend,
    GenerationRoutingBackend,
    ModelInput,
    StreamingGenerationBackend,
)
from sensemem.prompts import recall as recall_prompts
from sensemem.recall import RecallResult, fallback_recall_program
from sensemem.records import AnswerChunk, AnswerResult, SearchHit
from sensemem.spatial import RetrievalScope
from sensemem.types import AnswerPolicy, MemoryCategory, Modality, RetentionTier, ZoomResolution

# How many media rows an exhaustive plan may ground on, as a multiple of the window the caller
# asked for. Media is the one kind of evidence whose grounding costs writes -- face and speech
# recognition run on each row before the answer call, and again on a replan -- so a set read that
# matched every clip in the corpus is bounded here rather than by the character budget alone.
_RECALL_MEDIA_FACTOR = 2
_ANSWER_ZOOM_MAX_TOTAL_FRAMES = 12
_ANSWER_ZOOM_MAX_PER_HIT = 4


@dataclass(frozen=True, slots=True)
class AnswerContext(RecallRequest):
    """Recall inputs plus generation routing and answer policy for one answering round."""

    answerer: GenerationBackend
    routed: ModelInput
    answer_policy: AnswerPolicy


class Answering(Traced):
    """Ground a question, optionally run its recall program, and generate the answer."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        storage: Storage,
        backends: Backends,
        settings: ResolvedSettings,
        lifecycle: Lifecycle,
        hydrator: Hydrator,
        materializer: Materializer,
        speech: Speech,
        vision: Vision,
        retrieval: Retrieval,
        execution: Execution,
        recall: Recall,
        live_window: LiveWindow | None = None,
        progressive_recall: ProgressiveRecall | None = None,
    ) -> None:
        super().__init__(tracer)
        self._store = storage.store
        self._write_lock = storage.write_lock
        self._backends = backends
        self._settings = settings
        self._lifecycle = lifecycle
        self._hydrator = hydrator
        self._materializer = materializer
        self._speech = speech
        self._vision = vision
        self._retrieval = retrieval
        self._execution = execution
        self._recall = recall
        self._live_window = live_window
        self._progressive_recall = progressive_recall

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
        # Draining ask_stream() keeps one implementation of the whole path, so a buffered and
        # a streamed answer cannot drift apart in grounding or abstention.
        stream = self.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )
        while True:
            try:
                next(stream)
            except StopIteration as complete:
                assert isinstance(complete.value, AnswerResult)
                return complete.value

    def ask_stream(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        validate_limit(limit, maximum=100)
        validate_answer_policy(answer_policy)
        answerer = self._backends.answerer
        if answerer is None:
            raise ModelError(
                "answer backend is not configured",
                reason="backend_not_configured",
                stage="generate",
            )
        return self._ask_chunks(
            question,
            answerer=answerer,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )

    def _ask_chunks(
        self,
        question: ContentInput,
        *,
        answerer: GenerationBackend,
        limit: int,
        memory_type: MemoryCategory | None,
        reference_at: datetime | None,
        scope: RetrievalScope | None,
        answer_policy: AnswerPolicy,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        answer = yield from self._ask_operation(
            question,
            answerer=answerer,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )
        # The operation and its span close before the result is handed over. A generator stays
        # suspended at whichever yield the caller stops on, so a terminal chunk yielded inside
        # the operation would pin it open for every caller that reads the result and stops --
        # the ordinary way to consume this -- and close() waits on open operations.
        yield AnswerChunk(result=answer)
        return answer

    def _ask_operation(
        self,
        question: ContentInput,
        *,
        answerer: GenerationBackend,
        limit: int,
        memory_type: MemoryCategory | None,
        reference_at: datetime | None,
        scope: RetrievalScope | None,
        answer_policy: AnswerPolicy,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        started = perf_counter()
        operation_ttft_recorded = False
        with (
            self._trace("sensemem.ask", kind="operation") as span,
            self._lifecycle.operation(model_work=True) as lease,
        ):
            assets = OperationAssets(lease)
            queue_time_ms = ASYNC_QUEUE_TIME_MS.get()
            if queue_time_ms is not None:
                span.set_attribute(ASYNC_QUEUE_TIME, queue_time_ms)
            # search() opens a sensemem.search operation span; ask reaches the same
            # retrieval plane directly. Keep its stage around every prerequisite through ranked
            # hits so the reported leg matches what answering actually waits for.
            with self._trace("sensemem.retrieve", kind="stage"):
                with self._trace("sensemem.content.prepare", kind="stage"):
                    prepared = self._materializer.materialize_content(question, assets.lease)
                explicit_reference = resolved_reference_at(reference_at)
                reference, temporal_text = temporal_context(
                    prepared.text,
                    explicit_reference or datetime.now(timezone.utc),
                    infer_reference=explicit_reference is None,
                )
                temporal_range = query_temporal_range(temporal_text, reference)
                scope = validated_retrieval_scope(scope)
                memory_type = optional_memory_type(memory_type)
                ranked_depth = (
                    RERANK_CANDIDATES
                    if self._settings.evidence_budget is not None
                    else min(100, limit * 3)
                )
                prepared_search = partial(
                    self._retrieval.search_prepared,
                    prepared,
                    # Without a budget the answer grounds on limit hits, so ranking three times
                    # that is enough headroom for the modality round robin. With one, the budget is
                    # what decides depth, so the whole rerank pool has to be ranked for it to spend.
                    limit=ranked_depth,
                    operation=assets,
                    memory_types=pushed_memory_types(memory_type),
                    reference_at=reference,
                    temporal_range=temporal_range,
                    occurred_from=None,
                    occurred_until=None,
                    scope=scope,
                    require_unambiguous=limit == 1,
                    capture_trace=False,
                    capture_visual_matches=True,
                )
                speech_assets = self._speech.answer_speech_assets(prepared.assets)
                if speech_assets and all(
                    Modality(asset.modality) in self._backends.embedding_capabilities
                    for asset in speech_assets
                ):
                    with self._execution.overlap_speech(
                        self._speech.recognize, speech_assets, assets
                    ) as identities:
                        outcome = prepared_search()
                        hits = outcome.hits
                        identities.result()
                else:
                    if speech_assets:
                        self._speech.recognize(speech_assets, assets)
                    outcome = prepared_search()
                    hits = outcome.hits
                if (
                    self._live_window is not None
                    and scope is None
                    and (outcome.query_text or prepared.text or outcome.query_vectors)
                ):
                    live_hits = self._live_window.search_live(
                        outcome.query_text or prepared.text,
                        query_vectors=outcome.query_vectors,
                        limit=limit,
                    )
                    if live_hits:
                        hits = _merge_live_and_closed_hits(
                            hits,
                            live_hits,
                            memory_type=memory_type,
                            temporal_range=temporal_range,
                        )
                _record_retrieval_results(hits)
            routed = self._route_generation(prepared, assets)
            image_ids = {asset.id for asset in routed.assets if asset.modality is Modality.IMAGE}
            round_context = AnswerContext(
                answerer=answerer,
                prepared=prepared,
                # Every question the answerer reads as text gets the reference time, not just the
                # ones whose phrasing a parser recognized. "How long ago did grandpa visit?"
                # narrows no retrieval window and names no date, yet it is exactly the question
                # the reader cannot answer without knowing when it is being asked. Applied after
                # routing, because that is what decides whether the reader gets text at all -- a
                # spoken question becomes text there -- and because routing appends speech
                # identities and transcripts, which would otherwise land after the line
                # documented as final.
                routed=replace(
                    routed,
                    image_retrieval_matches=tuple(
                        match
                        for match in outcome.image_retrieval_matches
                        if match.query_asset_id in image_ids
                    ),
                ),
                assets=assets,
                ranked=hits,
                ranked_depth=ranked_depth,
                limit=limit,
                reference=reference,
                temporal_range=temporal_range,
                scope=scope,
                memory_type=memory_type,
                answer_policy=answer_policy,
            )
            # closing rather than plain iteration: an abandoned stream throws GeneratorExit
            # at the yield below, and without this the inner generator would only be closed when
            # the cleared frame drops its last reference. That defers closing the provider's
            # response and ends sensemem.model.generation after its own parent, which loses
            # the call's model usage and emits a malformed trace.
            with closing(self._answer_rounds(round_context)) as deltas:
                while True:
                    try:
                        delta = next(deltas)
                    except StopIteration as complete:
                        result, hits = complete.value
                        break
                    if delta.strip() and not operation_ttft_recorded:
                        operation_ttft_ms = (perf_counter() - started) * 1_000.0
                        if queue_time_ms is not None:
                            operation_ttft_ms += queue_time_ms
                        span.set_attribute(OPERATION_TTFT, operation_ttft_ms)
                        operation_ttft_recorded = True
                    yield AnswerChunk(text=delta)
            used_ids = {hit.id for hit in result.hits}
            grounding = tuple(hit for hit in hits if hit.id in used_ids)
            return AnswerResult(
                answer=result.answer,
                hits=grounding,
                abstained=result.abstained,
                abstention_reason=result.abstention_reason,
            )

    def _route_generation(
        self,
        prepared: PreparedContent,
        operation: OperationAssets,
        *,
        capabilities: frozenset[Modality] | None = None,
    ) -> ModelInput:
        supported = self._backends.generation_capabilities if capabilities is None else capabilities
        if self._speech.answer_speech_assets(prepared.assets):
            prepared = self._speech.with_speech_identities(prepared, operation)
        missing = prepared_modalities(prepared) - supported
        if missing & self._speech.transcript_fallback(prepared.assets):
            prepared = self._speech.with_audio_transcripts(prepared, operation)
        visuals = tuple(
            asset
            for asset in prepared.assets
            if Modality(asset.modality) in missing & {Modality.IMAGE, Modality.VIDEO}
            and not has_stream_description(prepared.text, (asset,))
        )
        if visuals:
            prepared, _ = self._vision.with_query_descriptions(
                prepared, operation, required_visuals=visuals
            )
        return route_input(prepared, self._hydrator.model_input(prepared), supported, "generation")

    def _route_generation_hits(
        self,
        hits: Sequence[SearchHit],
        operation: OperationAssets,
        *,
        capabilities: frozenset[Modality] | None = None,
    ) -> tuple[SearchHit, ...]:
        supported = self._backends.generation_capabilities if capabilities is None else capabilities
        asset_ids = tuple(asset.id for hit in hits if not hit.is_live for asset in hit.assets)
        with (
            self._trace("sensemem.storage.hydrate", kind="stage"),
            translate_storage_errors("hydrate media for answer generation"),
        ):
            stored = self._store.media.read_assets(asset_ids)
        by_id = {asset.asset_id: asset for asset in stored}
        self._perceive_assets(tuple(stored), operation)
        remaining_frames = _ANSWER_ZOOM_MAX_TOTAL_FRAMES
        prepared_hits: list[PreparedContent] = []
        for hit in hits:
            if hit.is_live:
                prepared, used_frames = self._prepare_live_hit(
                    hit, operation, supported=supported, remaining_frames=remaining_frames
                )
                remaining_frames = max(0, remaining_frames - used_frames)
                prepared_hits.append(prepared)
                continue
            try:
                assets = tuple(by_id[asset.id] for asset in hit.assets)
            except KeyError:
                raise StorageError(
                    "memory references missing media metadata", reason="asset_unavailable"
                ) from None
            text = hit.content
            canonical = tuple((part.kind, part.value) for part in hit.parts)
            if (
                self._progressive_recall is not None
                and remaining_frames > 0
                and hit.retention_tier is not RetentionTier.COLD
                and Modality.IMAGE in supported
                and Modality.VIDEO not in supported
                and any(asset.modality == "video" for asset in assets)
            ):
                zoomed_assets, zoom_note, used_frames = self._zoom_video_hit_frames(
                    hit.id,
                    assets,
                    operation,
                    max_frames=min(_ANSWER_ZOOM_MAX_PER_HIT, remaining_frames),
                )
                if zoomed_assets is not None:
                    assets = zoomed_assets
                    remaining_frames = max(0, remaining_frames - used_frames)
                    if zoom_note:
                        text = f"{text}\n\n{zoom_note}" if text else zoom_note
                        canonical = (*canonical, ("text", zoom_note))
            prepared_hits.append(
                PreparedContent(
                    text=text,
                    assets=assets,
                    modality=memory_modality(assets),
                    canonical_parts=canonical,
                    audio_transcript=has_stream_transcript(text, assets),
                    visual_description=has_stream_description(text, assets),
                )
            )
        routed = []
        for hit, prepared in zip(hits, prepared_hits, strict=True):
            if self._vision.answer_face_assets(prepared.assets):
                prepared = self._vision.with_face_identities(prepared, operation)
            model_input = self._route_generation(prepared, operation, capabilities=capabilities)
            routed.append(
                replace(
                    hit,
                    content=model_input.text,
                    assets=model_input.assets,
                    modality=model_input.modality,
                    parts=model_input.parts,
                )
            )
        return tuple(routed)

    def _prepare_live_hit(
        self,
        hit: SearchHit,
        operation: OperationAssets,
        *,
        supported: frozenset[Modality],
        remaining_frames: int,
    ) -> tuple[PreparedContent, int]:
        text = hit.content
        assets: tuple[StoredAsset, ...] = ()
        used_frames = 0
        if self._progressive_recall is not None and (
            (Modality.IMAGE in supported and remaining_frames > 0) or Modality.AUDIO in supported
        ):
            resolution = (
                ZoomResolution.HIGH_FPS_FRAMES
                if Modality.IMAGE in supported and remaining_frames > 0
                else ZoomResolution.AUDIO
            )
            frame_budget = max(1, min(_ANSWER_ZOOM_MAX_PER_HIT, remaining_frames or 1))
            zoomed = self._progressive_recall.zoom_in(
                hit.id, resolution=resolution, max_frames=frame_budget
            )
            if (
                not zoomed.assets
                and resolution is ZoomResolution.HIGH_FPS_FRAMES
                and Modality.AUDIO in supported
            ):
                zoomed = self._progressive_recall.zoom_in(
                    hit.id, resolution=ZoomResolution.AUDIO, max_frames=1
                )
            if zoomed.assets:
                materialized = self._materializer.materialize_content(
                    zoomed.assets, operation.lease
                )
                assets = tuple(
                    asset for asset in materialized.assets if Modality(asset.modality) in supported
                )
                used_frames = sum(1 for asset in assets if asset.modality == "image")
                anchor = _format_zoom_anchor(zoomed.metadata, zoomed.transcript)
                if anchor:
                    text = f"{text}\n\n{anchor}" if text else anchor
        parts = tuple((part.kind, part.value) for part in hit.parts)
        return (
            PreparedContent(
                text=text,
                assets=assets,
                modality=memory_modality(assets),
                canonical_parts=parts,
                audio_transcript=has_stream_transcript(text, assets),
                visual_description=has_stream_description(text, assets),
            ),
            used_frames,
        )

    def _zoom_video_hit_frames(
        self,
        hit_id: str,
        existing_assets: tuple[StoredAsset, ...],
        operation: OperationAssets,
        *,
        max_frames: int,
    ) -> tuple[tuple[StoredAsset, ...] | None, str, int]:
        assert self._progressive_recall is not None
        zoomed = self._progressive_recall.zoom_in(
            hit_id,
            resolution=ZoomResolution.HIGH_FPS_FRAMES,
            max_frames=max_frames,
        )
        if not zoomed.assets:
            return None, "", 0
        materialized = self._materializer.materialize_content(zoomed.assets, operation.lease)
        frame_assets = tuple(asset for asset in materialized.assets if asset.modality == "image")
        if not frame_assets:
            return None, "", 0
        non_video = tuple(asset for asset in existing_assets if asset.modality != "video")
        anchor = _format_zoom_anchor(zoomed.metadata, "")
        return (*non_video, *frame_assets), anchor, len(frame_assets)

    def _perceive_assets(
        self,
        assets: Sequence[StoredAsset],
        operation: OperationAssets,
    ) -> None:
        """Recognize speech and face entities independently on selected answer assets."""
        speech = self._speech.answer_speech_assets(assets)
        faces = self._vision.answer_face_assets(assets)
        if speech and faces:
            with self._execution.overlap_speech(
                self._speech.recognize, speech, operation
            ) as pending:
                self._vision.recognize(faces, operation)
                pending.result()
        elif speech:
            self._speech.recognize(speech, operation)
        elif faces:
            self._vision.recognize(faces, operation)

    def _answer_rounds(
        self,
        context: AnswerContext,
    ) -> Generator[str, None, tuple[AnswerResult, tuple[SearchHit, ...]]]:
        """Answer this question, replanning after abstention while attempts remain.

        A round another round may replace is held rather than streamed. Two complete answers on
        one wire with no boundary between them is not something a caller can render, and the
        terminal result has to be the text that was streamed -- so the deltas of a replannable
        round are buffered and yielded only if that round is the one that stands. Every other
        round, the common case and always the last one, streams as the provider produces it.
        """
        attempted = ""
        reads = self._recall.reads(context)
        for attempt in range(self._settings.recall_rounds if self._settings.recall_planning else 1):
            held: list[str] = []
            program = self._recall.execute(context, reads, attempted=attempted)
            replannable = (
                program is not None
                and attempt + 1 < self._settings.recall_rounds
                and program.plan != fallback_recall_program(context.prepared.text, k=context.limit)
            )
            with closing(self._recall_round(context, reads, program)) as deltas:
                while True:
                    try:
                        delta = next(deltas)
                    except StopIteration as complete:
                        result, hits = complete.value
                        break
                    if replannable:
                        held.append(delta)
                    else:
                        yield delta
            if not (result.abstained and replannable):
                yield from held
                break
            attempted = grounding.attempt_note(
                hits, result, include_evidence=self._settings.recall_query_expansion
            )
        return result, hits

    def _recall_round(
        self,
        context: AnswerContext,
        reads: RecallReads,
        program: RecallResult | None,
    ) -> Generator[str, None, tuple[AnswerResult, tuple[SearchHit, ...]]]:
        """Ground one attempt at this question and yield its answer deltas.

        With recall_planning off there is exactly one attempt and this is the sequence ask
        has always run: the ranking's own grounding window, the routed question with the
        reference clock last, then the answer.
        """
        semantic = (
            program is not None
            and self._settings.recall_query_expansion
            and any(reads.semantic_routes())
        )
        query_context = (
            self._query_media_context(context, reads) if self._settings.evidence_expansion else ()
        )
        native_grounding = (
            self._ground_query_media_recall(program, reads, context, query_context)
            if query_context
            else None
        )
        if native_grounding is not None:
            hits, note = native_grounding
        else:
            hits, note = self._grounded_recall(program, context, defer_tail=semantic)
            if program is not None and semantic:
                hits, note = self._ground_semantic_recall(program, reads, context, hits, note)
        sequence = program is not None and program.plan.shape == "sequence"
        if sequence:
            # Ordering is a presentation step after every budget/route decision. Predicate
            # rows alone omit ranked anchors and semantic bridges, which may share their event
            # timestamp: SQLite's insertion order must cover the entire selected union.
            hits = reads.chronological(hits)
            order_note = recall_prompts.CHRONOLOGICAL_EVIDENCE_NOTE
            note = recall_prompts.append_note(note, order_note)
        answerer = context.answerer
        if isinstance(answerer, GenerationRoutingBackend):
            convertible = (
                self._backends.vision_capabilities
                | self._backends.transcription_capabilities
                | derived_modalities(
                    (context.routed, *(ModelInput(hit.content, hit.assets) for hit in hits))
                )
            )
            answerer = answerer.select(context.routed, hits, convertible=convertible)
        routed = self._route_generation(
            context.prepared, context.assets, capabilities=answerer.generation_capabilities
        )
        routed = replace(
            routed,
            image_retrieval_matches=tuple(
                match
                for match in context.routed.image_retrieval_matches
                if any(asset.id == match.query_asset_id for asset in routed.assets)
            ),
        )
        question = (
            grounding.with_reference_time(
                grounding.with_recall_note(routed, note), context.reference
            )
            if routed.text
            else routed
        )
        question = replace(question, evidence_sources=tuple(hits))
        routed_hits = (
            self._route_generation_hits(
                hits,
                context.assets,
                capabilities=answerer.generation_capabilities,
            )
            if hits
            else ()
        )
        if question.image_retrieval_matches:
            delivered = {(hit.id, asset.id) for hit in routed_hits for asset in hit.assets}
            question = replace(
                question,
                image_retrieval_matches=tuple(
                    match
                    for match in question.image_retrieval_matches
                    if (match.memory_id, match.source_asset_id) in delivered
                ),
            )
        self._speech.persist_transcripts(context.assets)
        with closing(
            self._answer_chunks(
                question,
                routed_hits,
                answerer=answerer,
                answer_policy=context.answer_policy,
                # This existing backend flag selects the program-order prompt, not a promise
                # of completeness. Sequence hits are ordered even for a pure similarity plan;
                # calling them rank order would contradict the question's chronology note.
                exhaustive=program is not None and (program.plan.exhaustive or sequence),
            )
        ) as deltas:
            result = yield from deltas
        return result, hits

    def _query_media_context(
        self, context: AnswerContext, reads: RecallReads
    ) -> tuple[SearchHit, ...]:
        """Follow exact original query assets only from already scoped, hydrated ranked rows."""
        query_assets = {(asset.asset_id, asset.sha256) for asset in context.prepared.assets}
        if not query_assets:
            return ()
        anchors = tuple(
            hit
            for hit in context.ranked[:RERANK_CANDIDATES]
            if any((asset.id, asset.sha256) in query_assets for asset in hit.assets)
        )[: context.limit]
        if not anchors:
            return ()
        with self._trace("sensemem.expand.query_media", kind="stage") as span:
            neighbors = reads.neighbors(
                tuple(hit.id for hit in anchors),
                before=1,
                after=1,
                max_rows=self._settings.evidence_expansion_max_rows,
            ).rows
            by_id = {hit.id: hit for hit in (*anchors, *neighbors)}
            span.set_attributes(
                {EXPANSION_ROWS: len(by_id), EXPANSION_EDGES: (f"query_asset:{len(anchors)}",)}
            )
            return tuple(by_id.values())

    def _ground_query_media_recall(
        self,
        program: RecallResult | None,
        reads: RecallReads,
        context: AnswerContext,
        query_context: tuple[SearchHit, ...],
    ) -> tuple[tuple[SearchHit, ...], str | None] | None:
        """Give exact-source context budget before semantic additions and replaceable rank tail."""
        floor = grounding.grounding_hits(context.ranked, context.limit)
        floor_ids = {hit.id for hit in floor}
        routes = reads.semantic_routes() if self._settings.recall_query_expansion else ()
        exhaustive = program is not None and program.plan.exhaustive
        budget = grounding.effective_budget(
            self._settings.evidence_budget,
            self._settings.recall_set_budget,
            use_recall_budget=exhaustive or any(routes),
        )
        note = None
        if program is not None and exhaustive:
            assert budget is not None
            required, omitted = grounding.budget_recall(
                replace(program, ranked=()),
                budget,
                media_limit=_RECALL_MEDIA_FACTOR * context.limit,
                max_rows=self._settings.recall_set_max_rows,
                required=floor,
            )
            note = recall_prompts.recall_note(program, omitted=omitted)
        else:
            required = floor
        required_ids = {hit.id for hit in required}
        matched = {hit.id for hit in program.exhaustive} if program is not None else set()
        # Predicate rows keep their existing caps. All further supplemental media share what
        # is left; the original ranked floor is never charged against this supplemental cap.
        media_limit = max(
            0,
            _RECALL_MEDIA_FACTOR * context.limit
            - sum(bool(hit.assets) for hit in required if hit.id not in floor_ids),
        )
        hits, native_added = grounding.pack_grounding(
            required,
            tuple(hit for hit in query_context if hit.id not in matched or hit.id in required_ids),
            (),
            budget,
            media_limit=media_limit,
            max_added=self._settings.evidence_expansion_max_rows,
        )
        if not native_added:
            return None
        media_limit -= sum(bool(hit.assets) for hit in hits if hit.id not in required_ids)
        note = recall_prompts.append_note(note, recall_prompts.query_media_note(native_added))
        offered = grounding.semantic_hits(routes, {hit.id for hit in hits} | matched, context.limit)
        hits, semantic_added = grounding.pack_grounding(
            hits, offered, (), budget, media_limit=media_limit
        )
        if semantic_added:
            note = recall_prompts.append_note(
                note, recall_prompts.semantic_evidence_note(semantic_added, included=True)
            )
        hits = grounding.append_ranked_tail(
            hits,
            context.ranked,
            program,
            evidence_budget=self._settings.evidence_budget,
            budget=budget,
        )
        return hits, note

    def _ground_semantic_recall(
        self,
        program: RecallResult,
        reads: RecallReads,
        context: AnswerContext,
        required: tuple[SearchHit, ...],
        note: str | None,
    ) -> tuple[tuple[SearchHit, ...], str | None]:
        """Pack query-local evidence before the replaceable original ranked tail.

        Scores from distinct queries are not comparable. Each query can add at most one
        limit-sized window, after dedup; the character and media caps may narrow it further.
        The same limits apply to point and exhaustive plans, without licensing set totals.
        """
        routes = reads.semantic_routes()
        candidates = {hit.id for route in routes for hit in route}
        matched = {hit.id for hit in program.exhaustive}
        # Predicate rows keep their own row/media caps and completeness accounting.
        offered = grounding.semantic_hits(
            routes, {hit.id for hit in required} | matched, context.limit
        )
        budget = grounding.effective_budget(
            self._settings.evidence_budget,
            self._settings.recall_set_budget,
            use_recall_budget=True,
        )
        assert budget is not None
        with self._trace("sensemem.recall.ground", kind="stage") as span:
            hits, added = grounding.pack_grounding(
                required, offered, (), budget, media_limit=_RECALL_MEDIA_FACTOR * context.limit
            )
            required_ids = {hit.id for hit in required}
            novel = candidates - required_ids
            span.set_attributes(
                {
                    # Query counts are cumulative per ask; candidate/grounding counts describe
                    # this round. Counts only: no query, evidence or provider failure text.
                    RECALL_QUERY_COUNT: reads.queries,
                    RECALL_QUERY_FAILURES: reads.failures,
                    RECALL_QUERY_LIMITED: len(reads.limited),
                    RECALL_QUERY_CANDIDATES: len(candidates),
                    RECALL_QUERY_NEW_CANDIDATES: len(
                        candidates - {hit.id for hit in context.ranked}
                    ),
                    RECALL_QUERY_GROUNDED: added,
                    RECALL_QUERY_SELECTED: len(offered),
                    RECALL_QUERY_BUDGET_DROPPED: len(offered) - added,
                    RECALL_QUERY_OMITTED: len(novel) - added,
                }
            )
        if not added:
            return self._grounded_recall(program, context)
        note = recall_prompts.append_note(
            note,
            recall_prompts.semantic_evidence_note(added, included=program.plan.shape == "sequence"),
        )
        hits = grounding.append_ranked_tail(
            hits,
            context.ranked,
            program,
            evidence_budget=self._settings.evidence_budget,
            budget=budget,
        )
        return hits, note

    def _grounded_recall(
        self,
        program: RecallResult | None,
        context: AnswerContext,
        *,
        defer_tail: bool = False,
    ) -> tuple[tuple[SearchHit, ...], str | None]:
        """Widen the grounding window by whatever the question's shape asks for beyond it.

        A ranking question keeps the window the ranking earned. A question that asked for every
        matching record adds that set to it, up to recall_set_budget_chars, and carries a line
        saying what the set is -- because a reader cannot see the predicate that produced its
        evidence, and a count over a silently truncated set is a wrong answer stated confidently.

        The set is added to the ranked window, never substituted for it. Grounding a plan on its
        exhaustive rows alone cost every question whose reads returned few rows the window it
        already had: measured on ATM-Hard, 12 grounded records down to 1, 2, 4 and 5, and one
        down to a refusal the unplanned path had answered. A plan says what else is relevant; it
        never says the ranking was wrong.
        """
        if program is not None:
            # A selective predicate must not strand spare budget or hide ranked follow-ups
            # that omit its literal terms. Query-local rows still pass semantic row/media caps.
            program = replace(
                program,
                ranked=(
                    ()
                    if defer_tail
                    else grounding.recall_ranked_tail(
                        program,
                        context.ranked,
                        budgeted=self._settings.evidence_budget is not None,
                    )
                ),
            )
        if program is None or not program.plan.exhaustive:
            return grounding.grounding_hits(
                context.ranked,
                context.limit,
                budget_chars=None if defer_tail else self._settings.evidence_budget,
            ), None
        # Both settings constrain supplemental packing, after charging the mandatory ranked
        # window. A set plan may narrow that allowance, never widen it. Neither setting trims
        # the mandatory window or promises a provider input limit.
        budget = grounding.effective_budget(
            self._settings.evidence_budget,
            self._settings.recall_set_budget,
            use_recall_budget=True,
        )
        assert budget is not None
        hits, omitted = grounding.budget_recall(
            program,
            budget,
            media_limit=_RECALL_MEDIA_FACTOR * context.limit,
            max_rows=self._settings.recall_set_max_rows,
            # Reserve the limit-sized window, including its modality floor, before additions.
            required=grounding.grounding_hits(context.ranked, context.limit),
        )
        note = recall_prompts.recall_note(program, omitted=omitted)
        return hits, note

    def _answer_chunks(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answerer: GenerationBackend,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> Generator[str, None, AnswerResult]:
        """Yield answer deltas in provider order and return the validated grounded result.

        A backend without stream_answer yields its whole answer as one delta, so every caller
        sees the same shape and ask_stream() never requires a streaming provider.
        """
        model = generation_model_name(answerer)
        with self._model_trace(
            "generation",
            "chat",
            model=model,
            batch_size=1,
            modalities=(
                modality
                for value in (question, *(ModelInput(hit.content, hit.assets) for hit in hits))
                for modality in value.modalities
            ),
        ):
            mark_model_requests(1)
            _record_generation_inputs(tuple(hits))
            try:
                if isinstance(answerer, StreamingGenerationBackend):
                    result = yield from self._stream_answer_chunks(
                        question,
                        hits,
                        answerer=answerer,
                        answer_policy=answer_policy,
                        exhaustive=exhaustive,
                    )
                    return result
                result = answerer.answer(
                    question, hits, answer_policy=answer_policy, exhaustive=exhaustive
                )
                if not isinstance(result, AnswerResult):
                    raise ModelError(
                        "generation model returned an invalid answer", reason="response_invalid"
                    )
            except ValidationError as error:
                raise ModelError(
                    "generation model returned an invalid answer", reason="response_invalid"
                ) from error
            except SenseMemError:
                raise
            except Exception as error:
                raise ModelError(
                    "failed to generate a grounded answer", reason="model_failed"
                ) from error
            yield result.answer
            return result

    def _stream_answer_chunks(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answerer: StreamingGenerationBackend,
        answer_policy: AnswerPolicy,
        exhaustive: bool,
    ) -> Generator[str, None, AnswerResult]:
        started = perf_counter()
        parts: list[str] = []
        stream = answerer.stream_answer(
            question, hits, answer_policy=answer_policy, exhaustive=exhaustive
        )
        result: object = None
        try:
            while True:
                try:
                    part = next(stream)
                except StopIteration as completed:
                    result = completed.value
                    break
                if not isinstance(part, str):
                    raise ModelError(
                        "generation model returned an invalid answer chunk",
                        reason="response_invalid",
                    )
                if part:
                    if not parts and current_model_request_count():
                        trace.get_current_span().set_attribute(MODEL_TTFT, perf_counter() - started)
                    parts.append(part)
                    yield part
        finally:
            # This iterator owns the provider's streaming response. An abandoned
            # ask_stream() unwinds to here; close explicitly so releasing the
            # response does not depend on interpreter reference collection.
            stream.close()
        answer = "".join(parts)
        if (
            not answer.strip()
            or not isinstance(result, AnswerResult)
            or (answer_policy == "strict" and result.answer != answer)
        ):
            raise ModelError(
                "generation model returned an invalid answer", reason="response_invalid"
            )
        return result


def _merge_live_and_closed_hits(
    closed_hits: tuple[SearchHit, ...],
    live_hits: tuple[SearchHit, ...],
    *,
    memory_type: MemoryCategory | None,
    temporal_range: tuple[datetime, datetime] | None,
) -> tuple[SearchHit, ...]:
    by_id: dict[str, SearchHit] = {hit.id: hit for hit in closed_hits}
    for hit in live_hits:
        if memory_type is not None and hit.memory_type is not memory_type:
            continue
        if temporal_range is not None and not occurrence_overlaps(
            hit.occurred_at, hit.occurred_end, temporal_range[0], temporal_range[1]
        ):
            continue
        existing = by_id.get(hit.id)
        if existing is None or hit.score > existing.score:
            by_id[hit.id] = hit
    return tuple(sorted(by_id.values(), key=lambda item: (-item.score, item.id)))


def _format_zoom_anchor(metadata: Mapping[str, object], transcript: str) -> str:
    timestamps = metadata.get("frame_timestamps_ms")
    parts: list[str] = []
    if isinstance(timestamps, Sequence) and not isinstance(timestamps, (str, bytes)) and timestamps:
        labels = ", ".join(f"{ts}ms" for ts in timestamps)
        parts.append(f"[zoomed frames at {labels}]")
    if transcript.strip():
        parts.append(transcript.strip())
    return "\n".join(parts)
