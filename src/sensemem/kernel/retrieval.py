"""The retrieval plane: candidates from the index, truth from SQLite, one ranking."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from itertools import chain

from opentelemetry.trace import Tracer

from sensemem._telemetry import mark_model_requests
from sensemem.candidate_sources import CandidateRequest
from sensemem.content import ContentInput
from sensemem.exceptions import ModelError, SenseMemError
from sensemem.infrastructure.local.scoring import max_cosine_part_scores, max_cosine_scores
from sensemem.infrastructure.local.store.rows import IndexCandidate, StoredEmbedding, StoredMemory
from sensemem.kernel.candidates import Candidates
from sensemem.kernel.content import PreparedContent, text_content
from sensemem.kernel.contracts import Backends
from sensemem.kernel.derived import OperationAssets
from sensemem.kernel.embedding import DOCUMENT_TASK, MAX_RETRIEVAL_KEYS, Embedding
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.materialization import Materializer
from sensemem.kernel.projection import Projection
from sensemem.kernel.querying import Querying
from sensemem.kernel.ranking import (
    IndexCandidates,
    SearchOutcome,
    extend_hydration_traces,
    extend_memory_type_traces,
    extend_missing_memory_traces,
    extend_ranked_traces,
    parent_index_ids,
    parent_index_signals,
    qualified_candidates,
    query_evidence_windows,
    rank_memories,
    retrieval_is_ambiguous,
    search_outcome,
)
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.speech import Speech
from sensemem.kernel.temporal import (
    intersect_occurrence_range,
    occurrence_overlaps,
    query_temporal_range,
    resolved_reference_at,
    search_occurrence_range,
    temporal_context,
)
from sensemem.kernel.tracing import Traced
from sensemem.kernel.validation import (
    optional_memory_type,
    pushed_memory_types,
    strict_bool,
    validate_limit,
    validated_retrieval_scope,
)
from sensemem.kernel.vision import Vision
from sensemem.models.base import ModelInput
from sensemem.models.reranking import reranking_scores
from sensemem.query_policy import QueryRequest
from sensemem.ranking_policy import RankingPolicy
from sensemem.records import RetrievalCandidateTrace, SearchResult, VisualRetrievalMatch
from sensemem.spatial import RetrievalScope
from sensemem.types import IndexQuantization, MemoryCategory, Modality, RetrievalMode

RERANK_CANDIDATES = 100

# Depth of every index route, deliberately not a function of the requested limit. Each route
# is truncated to it and a memory's dense relevance is the maximum over the routes that reached
# it, so a limit-derived depth made the score -- and the lexical term weights computed over the
# candidate pool -- properties of the request: at limit 20 against limit 100, 27-39 % of the
# candidates present in both runs reported a different dense relevance and 78-100 % a different
# lexical bonus, over adjacent-rank cosine gaps whose median is 0.0026-0.0077. Every public
# limit is capped at 100. Unquantized routes keep that fixed pool; quantized routes retain
# twice as many parents before authoritative FP32 scoring, without repeating that expansion
# in native grouping. The depth remains independent of the requested result count. Earlier
# widening to limit * 3 cost 2.3x p50 on a common limit-8 query; the loop below widens further
# only when authoritative scope checks leave too few survivors.
_ROUTE_CANDIDATES = RERANK_CANDIDATES
_QUANTIZED_ROUTE_CANDIDATES = RERANK_CANDIDATES * 2


_MAX_QUERY_RETRIEVAL_KEYS = 7


@dataclass(frozen=True, slots=True)
class _QueryRepresentations:
    prepared: PreparedContent
    text: str
    vectors: tuple[tuple[float, ...], ...]
    image_queries: tuple[tuple[str, tuple[float, ...]], ...]
    lexical_queries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _CandidatePool:
    native: IndexCandidates
    index_ids: tuple[str, ...]
    hydrated: tuple[IndexCandidate, ...]
    documents: tuple[IndexCandidate, ...]
    limit: int


class Retrieval(Traced):
    """One shared retrieval plane: index candidates, authoritative hydration, ranking."""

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
        embedding: Embedding,
        projection: Projection,
        ranking_policy: RankingPolicy,
        candidates: Candidates,
        querying: Querying,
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
        self._embedding = embedding
        self._projection = projection
        self._ranking_policy = ranking_policy
        self._candidates = candidates
        self._query_mode = (
            settings.retrieval_mode if candidates.requires_embeddings else RetrievalMode.LEXICAL
        )
        self._querying = querying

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
        outcome = self.search_with_outcome(
            query,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            scope=scope,
            explain=explain,
        )
        return SearchResult(hits=outcome.hits, trace=outcome.trace)

    def search_with_outcome(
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
    ) -> SearchOutcome:
        with (
            self._trace("sensemem.search", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
        ):
            assets = OperationAssets(lease)
            validate_limit(limit, maximum=100)
            explain = strict_bool(explain, "explain")
            occurred_from, occurred_until = search_occurrence_range(
                occurred_from,
                occurred_until,
            )
            scope = validated_retrieval_scope(scope)
            memory_types = pushed_memory_types(optional_memory_type(memory_type))
            with self._trace("sensemem.content.prepare", kind="stage"):
                prepared = self._materializer.materialize_content(query, assets.lease)
            explicit_reference = resolved_reference_at(reference_at)
            reference, temporal_text = temporal_context(
                prepared.text,
                explicit_reference or datetime.now(timezone.utc),
                infer_reference=explicit_reference is None,
            )
            outcome = self.search_prepared(
                prepared,
                limit=limit,
                operation=assets,
                memory_types=memory_types,
                reference_at=reference,
                temporal_range=query_temporal_range(temporal_text, reference),
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                scope=scope,
                require_unambiguous=limit == 1,
                capture_trace=explain,
            )
            self._speech.persist_transcripts(assets)
            return outcome

    def search_prepared(
        self,
        prepared: PreparedContent,
        *,
        limit: int,
        operation: OperationAssets,
        memory_types: frozenset[MemoryCategory] | None,
        reference_at: datetime,
        temporal_range: tuple[datetime, datetime] | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        scope: RetrievalScope | None,
        require_unambiguous: bool,
        capture_trace: bool,
        capture_visual_matches: bool = False,
    ) -> SearchOutcome:
        trace_candidates: list[RetrievalCandidateTrace] | None = [] if capture_trace else None
        query = self._prepare_query(
            prepared, operation, capture_visual_matches=capture_visual_matches
        )
        prepared = query.prepared
        pool = self._candidate_pool(
            query.vectors,
            query_text=query.text,
            lexical_queries=query.lexical_queries,
            limit=limit,
            memory_types=memory_types,
            temporal_range=temporal_range,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            scope=scope,
        )
        candidates, index_ids, candidate_limit = pool.native, pool.index_ids, pool.limit
        if not index_ids:
            return search_outcome(
                (),
                trace_candidates,
                candidate_limit=candidate_limit,
                exhaustive=candidates.exhausted,
                query_vectors=query.vectors,
                query_text=query.text,
            )
        hydrated_documents, documents = pool.hydrated, pool.documents
        index_ids_by_memory = (
            parent_index_ids(hydrated_documents) if trace_candidates is not None else {}
        )
        extend_hydration_traces(
            trace_candidates,
            candidates,
            index_ids,
            hydrated_documents,
            documents,
            index_ids_by_memory,
            retrieval_mode=self._settings.retrieval_mode,
        )
        (
            dense_relevance,
            dense_confidence,
            lexical_relevance_by_rank,
            lexical_matches,
            matched_dense_index_ids,
        ) = parent_index_signals(candidates, documents)
        # Preserve lexical route order so missing-memory traces are stable across hash seeds.
        parent_ids = tuple(dict.fromkeys((*dense_relevance, *lexical_relevance_by_rank)))
        if not parent_ids:
            return search_outcome(
                (),
                trace_candidates,
                candidate_limit=candidate_limit,
                exhaustive=candidates.exhausted,
                query_vectors=query.vectors,
                query_text=query.text,
            )
        return self._hydrate_and_rank(
            prepared=prepared,
            query=query,
            parent_ids=parent_ids,
            limit=limit,
            candidate_limit=candidate_limit,
            exhaustive=candidates.exhausted,
            operation=operation,
            memory_types=memory_types,
            reference_at=reference_at,
            temporal_range=temporal_range,
            scope=scope,
            require_unambiguous=require_unambiguous,
            trace_candidates=trace_candidates,
            index_ids_by_memory=index_ids_by_memory,
            dense_relevance=dense_relevance,
            dense_confidence=dense_confidence,
            lexical_relevance_by_rank=lexical_relevance_by_rank,
            lexical_matches=lexical_matches,
            matched_dense_index_ids=matched_dense_index_ids,
        )

    def _hydrate_and_rank(
        self,
        *,
        prepared: PreparedContent,
        query: _QueryRepresentations,
        parent_ids: tuple[str, ...],
        limit: int,
        candidate_limit: int,
        exhaustive: bool,
        operation: OperationAssets,
        memory_types: frozenset[MemoryCategory] | None,
        reference_at: datetime,
        temporal_range: tuple[datetime, datetime] | None,
        scope: RetrievalScope | None,
        require_unambiguous: bool,
        trace_candidates: list[RetrievalCandidateTrace] | None,
        index_ids_by_memory: dict[str, tuple[str, ...]],
        dense_relevance: dict[str, float],
        dense_confidence: dict[str, float],
        lexical_relevance_by_rank: dict[str, float],
        lexical_matches: set[str],
        matched_dense_index_ids: dict[str, str],
    ) -> SearchOutcome:
        with ExitStack() as candidate_lease, ExitStack() as scoring_snapshot:
            memories, eligible_memories, image_matches, score_ids = self._hydrate_candidates(
                parent_ids=parent_ids,
                scope=scope,
                memory_types=memory_types,
                image_queries=query.image_queries,
                dense_relevance=dense_relevance,
                lexical_matches=lexical_matches,
                candidate_lease=candidate_lease,
            )
            document_parts, document_vectors = self._open_scoring_snapshot(
                score_ids=score_ids,
                vectors=query.vectors,
                scoring_snapshot=scoring_snapshot,
            )
            with self._trace("sensemem.retrieval.rank", kind="stage"):
                self._record_filter_traces(
                    trace_candidates=trace_candidates,
                    parent_ids=parent_ids,
                    memories=memories,
                    memory_types=memory_types,
                    index_ids_by_memory=index_ids_by_memory,
                    dense_relevance=dense_relevance,
                    dense_confidence=dense_confidence,
                    lexical_relevance_by_rank=lexical_relevance_by_rank,
                    lexical_matches=lexical_matches,
                )
                self._complete_scores(
                    vectors=query.vectors,
                    score_ids=score_ids,
                    document_parts=document_parts,
                    document_vectors=document_vectors,
                    dense_relevance=dense_relevance,
                    dense_confidence=dense_confidence,
                    matched_dense_index_ids=matched_dense_index_ids,
                    scoring_snapshot=scoring_snapshot,
                )
                visible, ambiguous = self._rank_eligible(
                    memories=eligible_memories,
                    prepared=prepared,
                    query=query,
                    limit=limit,
                    reference_at=reference_at,
                    temporal_range=temporal_range,
                    require_unambiguous=require_unambiguous,
                    trace_candidates=trace_candidates,
                    index_ids_by_memory=index_ids_by_memory,
                    dense_relevance=dense_relevance,
                    dense_confidence=dense_confidence,
                    lexical_relevance_by_rank=lexical_relevance_by_rank,
                    lexical_matches=lexical_matches,
                )
                self._lease_winners(visible, operation)
        hits = tuple(
            self._hydrator.search_hit(memory, score)
            for memory, score, _confidence, _lexical in visible
        )
        return search_outcome(
            hits,
            trace_candidates,
            candidate_limit=candidate_limit,
            exhaustive=exhaustive,
            ambiguous=ambiguous,
            matched_dense_index_ids={
                hit.id: matched_dense_index_ids[hit.id]
                for hit in hits
                if hit.id in matched_dense_index_ids
            },
            image_retrieval_matches=image_matches,
            query_vectors=query.vectors,
            query_text=query.text,
        )

    def _hydrate_candidates(
        self,
        *,
        parent_ids: tuple[str, ...],
        scope: RetrievalScope | None,
        memory_types: frozenset[MemoryCategory] | None,
        image_queries: tuple[tuple[str, tuple[float, ...]], ...],
        dense_relevance: dict[str, float],
        lexical_matches: set[str],
        candidate_lease: ExitStack,
    ) -> tuple[
        tuple[StoredMemory, ...],
        tuple[StoredMemory, ...],
        tuple[VisualRetrievalMatch, ...],
        tuple[str, ...],
    ]:
        with self._write_lock:
            with (
                self._trace("sensemem.storage.hydrate", kind="stage"),
                translate_storage_errors("hydrate search results"),
            ):
                memories = self._store.records.read_memories(
                    parent_ids,
                    place_id=None if scope is None else scope.place_id,
                    entity_id=None if scope is None else scope.identity_id,
                    active_only=True,
                )
            kept = (
                None
                if memory_types is None
                else frozenset(memory_type.value for memory_type in memory_types)
            )
            eligible = tuple(
                memory for memory in memories if kept is None or memory.memory_type in kept
            )
            image_matches = self._image_matches(image_queries, eligible) if image_queries else ()
            # Deletion must not separate authoritative hydration from media protection.
            # Candidates keep short leases; only winners retain them through the operation.
            candidate_lease.enter_context(
                self._lifecycle.temporary_asset_lease(
                    tuple(asset for memory in eligible for asset in memory.assets)
                )
            )
            score_ids = tuple(
                memory.memory_id
                for memory in eligible
                if self._settings.index_quantization is not IndexQuantization.NONE
                or (memory.memory_id in lexical_matches and memory.memory_id not in dense_relevance)
            )
        return memories, eligible, image_matches, score_ids

    def _open_scoring_snapshot(
        self,
        *,
        score_ids: tuple[str, ...],
        vectors: tuple[tuple[float, ...], ...],
        scoring_snapshot: ExitStack,
    ) -> tuple[
        Iterator[tuple[str, str, bytes]] | None,
        Iterator[tuple[str, tuple[float, ...]]] | None,
    ]:
        if not score_ids or not vectors:
            return None, None
        with self._write_lock, translate_storage_errors("score search candidates"):
            # BEGIN is deferred: consume the first row under the deletion lock to
            # establish the WAL snapshot. Keep the stream bounded across SQL batches
            # and release its reader immediately after scoring, before lexical work.
            if self._settings.index_quantization is not IndexQuantization.NONE:
                parts = scoring_snapshot.enter_context(
                    closing(
                        self._store.index.iter_memory_embedding_parts(
                            score_ids,
                            space_id=self._backends.space_id,
                            task=DOCUMENT_TASK,
                        )
                    )
                )
                first_part = next(parts, None)
                return (iter(()) if first_part is None else chain((first_part,), parts)), None
            stored_vectors = scoring_snapshot.enter_context(
                closing(
                    self._store.index.iter_memory_embedding_vectors(
                        score_ids,
                        space_id=self._backends.space_id,
                        task=DOCUMENT_TASK,
                    )
                )
            )
            first_vector = next(stored_vectors, None)
            return None, (
                iter(()) if first_vector is None else chain((first_vector,), stored_vectors)
            )

    def _record_filter_traces(
        self,
        *,
        trace_candidates: list[RetrievalCandidateTrace] | None,
        parent_ids: tuple[str, ...],
        memories: tuple[StoredMemory, ...],
        memory_types: frozenset[MemoryCategory] | None,
        index_ids_by_memory: dict[str, tuple[str, ...]],
        dense_relevance: dict[str, float],
        dense_confidence: dict[str, float],
        lexical_relevance_by_rank: dict[str, float],
        lexical_matches: set[str],
    ) -> None:
        extend_missing_memory_traces(
            trace_candidates,
            parent_ids,
            memories,
            index_ids_by_memory,
            dense_relevance,
            dense_confidence,
            lexical_relevance_by_rank,
            lexical_matches,
            retrieval_mode=self._settings.retrieval_mode,
        )
        if memory_types is not None:
            extend_memory_type_traces(
                trace_candidates,
                memories,
                frozenset(memory_type.value for memory_type in memory_types),
                index_ids_by_memory,
                dense_relevance,
                dense_confidence,
                lexical_relevance_by_rank,
                lexical_matches,
                retrieval_mode=self._settings.retrieval_mode,
            )

    def _complete_scores(
        self,
        *,
        vectors: tuple[tuple[float, ...], ...],
        score_ids: tuple[str, ...],
        document_parts: Iterator[tuple[str, str, bytes]] | None,
        document_vectors: Iterator[tuple[str, tuple[float, ...]]] | None,
        dense_relevance: dict[str, float],
        dense_confidence: dict[str, float],
        matched_dense_index_ids: dict[str, str],
        scoring_snapshot: ExitStack,
    ) -> None:
        if score_ids and vectors:
            with (
                self._trace("sensemem.retrieval.score_completion", kind="stage"),
                translate_storage_errors("score search candidates"),
            ):
                if document_parts is not None:
                    part_scores = max_cosine_part_scores(
                        vectors,
                        document_parts,
                        preferred_embeddings=matched_dense_index_ids,
                    )
                    for memory_id, (embedding_id, relevance, confidence) in part_scores.items():
                        dense_relevance[memory_id] = relevance
                        dense_confidence[memory_id] = confidence
                        matched_dense_index_ids[memory_id] = embedding_id
                elif document_vectors is not None:
                    completed = max_cosine_scores(vectors, document_vectors)
                    for memory_id, (relevance, confidence) in completed.items():
                        dense_relevance[memory_id] = relevance
                        dense_confidence[memory_id] = confidence
        with translate_storage_errors("score search candidates"):
            scoring_snapshot.close()

    def _rank_eligible(
        self,
        *,
        memories: tuple[StoredMemory, ...],
        prepared: PreparedContent,
        query: _QueryRepresentations,
        limit: int,
        reference_at: datetime,
        temporal_range: tuple[datetime, datetime] | None,
        require_unambiguous: bool,
        trace_candidates: list[RetrievalCandidateTrace] | None,
        index_ids_by_memory: dict[str, tuple[str, ...]],
        dense_relevance: dict[str, float],
        dense_confidence: dict[str, float],
        lexical_relevance_by_rank: dict[str, float],
        lexical_matches: set[str],
    ) -> tuple[Sequence[tuple[StoredMemory, float, float, bool]], bool]:
        ranked, ranked_traces = rank_memories(
            memories,
            policy=self._ranking_policy,
            query=query.text,
            hydrated=tuple(self._hydrator.ranking_memory(memory) for memory in memories),
            dense_relevance=dense_relevance,
            dense_confidence=dense_confidence,
            lexical_relevance_by_rank=lexical_relevance_by_rank,
            lexical_matches=lexical_matches,
            lexical_queries=query.lexical_queries,
            index_ids_by_memory=index_ids_by_memory,
            retrieval_mode=self._settings.retrieval_mode,
            reference_at=reference_at,
            temporal_range=temporal_range,
            decay_half_life=self._settings.decay_half_life,
            capture_trace=trace_candidates is not None,
        )
        ranked = qualified_candidates(
            ranked,
            minimum_relevance=self._settings.minimum_relevance,
            trace_candidates=trace_candidates,
            ranked_traces=ranked_traces,
        )
        ranked.sort(key=lambda item: (-item[1], item[0].memory_id))
        ambiguous = require_unambiguous and retrieval_is_ambiguous(
            ranked,
            margin=self._settings.ambiguity_margin,
            temporal_range=temporal_range,
        )
        ranked, reranking_scores_by_id = self._rerank_candidates(
            query.text, prepared, ranked, ranked_traces
        )
        if ambiguous:
            first, second = (row[0].memory_id for row in ranked[:2])
            if first in reranking_scores_by_id and second in reranking_scores_by_id:
                ambiguous = reranking_scores_by_id[first] <= reranking_scores_by_id[second]
        extend_ranked_traces(
            trace_candidates,
            ranked_traces,
            ranked,
            limit=limit,
            ambiguous=ambiguous,
        )
        return (() if ambiguous else ranked[:limit]), ambiguous

    def _lease_winners(
        self,
        visible: Sequence[tuple[StoredMemory, float, float, bool]],
        operation: OperationAssets,
    ) -> None:
        assets = tuple(
            asset for memory, _score, _confidence, _lexical in visible for asset in memory.assets
        )
        self._lifecycle.lease_assets(assets, operation.leased)
        operation.persisted.update(asset.asset_id for asset in assets)

    def _prepare_query(
        self,
        prepared: PreparedContent,
        operation: OperationAssets,
        *,
        capture_visual_matches: bool,
    ) -> _QueryRepresentations:
        """Resolve required derivations and encode native, atomic and lexical query routes."""
        prepared = (
            self._speech.with_audio_transcripts(prepared, operation)
            if self._query_mode is RetrievalMode.LEXICAL
            else self._embedding.with_transcript_fallback(prepared, operation)
        )
        required_visuals = tuple(
            asset
            for asset in prepared.assets
            if Modality(asset.modality) in {Modality.IMAGE, Modality.VIDEO}
            and (
                self._query_mode is RetrievalMode.LEXICAL
                or Modality(asset.modality) not in self._backends.embedding_capabilities
            )
        )
        prepared, descriptions = self._vision.with_query_descriptions(
            prepared,
            operation,
            required_visuals=required_visuals,
            describe_all=self._settings.query_vision,
        )
        text_parts = tuple(value for kind, value in prepared.canonical_parts if kind == "text")
        focused_text = text_parts[0] if len(text_parts) > 1 else prepared.text
        complete: tuple[ModelInput, ...] = ()
        focused_inputs: tuple[ModelInput, ...] = ()
        aggregate: ModelInput | None = None
        if self._query_mode is not RetrievalMode.LEXICAL:
            complete = self._embedding.build_retrieval_inputs(
                prepared, maximum_keys=_MAX_QUERY_RETRIEVAL_KEYS
            )
            aggregate = self._embedding.route_input(prepared)
            if len(text_parts) > 1:
                focused_inputs = self._embedding.build_retrieval_inputs(
                    text_content(focused_text), maximum_keys=_MAX_QUERY_RETRIEVAL_KEYS
                )
            else:
                focused_inputs = complete
        encoded = self._querying.encode(
            QueryRequest(
                content=self._hydrator.model_input(prepared),
                mode=self._query_mode,
                complete_inputs=complete,
                aggregate=aggregate,
                focused_text=focused_text,
                focused_inputs=focused_inputs,
                descriptions=descriptions,
                embedding_capabilities=self._backends.embedding_capabilities,
            ),
            capture_visual_matches=capture_visual_matches,
        )
        return _QueryRepresentations(
            prepared,
            encoded.text,
            encoded.vectors,
            encoded.image_queries,
            encoded.lexical_queries,
        )

    def _candidate_pool(
        self,
        vectors: tuple[tuple[float, ...], ...],
        *,
        query_text: str,
        lexical_queries: tuple[str, ...],
        limit: int,
        memory_types: frozenset[MemoryCategory] | None,
        temporal_range: tuple[datetime, datetime] | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        scope: RetrievalScope | None,
    ) -> _CandidatePool:
        """Widen native candidates until authoritative scope checks admit enough parents."""
        # Quantized native order can hide a more relevant parent just below the ordinary
        # route window. Keep a wider, request-limit-independent pool for SQLite FP32 scoring.
        candidate_limit = (
            _ROUTE_CANDIDATES
            if self._settings.index_quantization is IndexQuantization.NONE
            else _QUANTIZED_ROUTE_CANDIDATES
        )
        candidate_ceiling = max(candidate_limit, limit * (MAX_RETRIEVAL_KEYS + 1))
        seen_index_ids: set[str] = set()
        # Both are static per document, so the index answers them itself instead of the loop
        # below widening its window until enough survivors of a post-filter turn up. That
        # widening is bounded, and for a one-person or one-room predicate the bound is reached
        # long before the matches are: the pushdown is what makes those scopes recall what the
        # store holds. SQLite still applies the same predicates below and decides.
        scope_place_id = None if scope is None else scope.place_id
        scope_identity_id = self._pushed_identity(scope)
        with self._write_lock:
            # A read asks for the current truth, so it closes an add_stream group that is still
            # open on this thread instead of skipping the drain with it: the consumer that searches
            # between two yields must see the item it was just handed.
            self._projection.drain(force=True)
        while True:
            preferred_range = (
                None
                if temporal_range is None
                else intersect_occurrence_range(
                    temporal_range,
                    occurred_from,
                    occurred_until,
                )
            )
            candidates = self._index_candidates(
                vectors,
                query_text=query_text,
                lexical_queries=lexical_queries,
                limit=candidate_limit,
                memory_types=memory_types,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                place_id=scope_place_id,
                identity_id=scope_identity_id,
                retrieval_mode=self._settings.retrieval_mode,
                preferred_range=preferred_range,
            )
            index_ids = tuple(
                dict.fromkeys(hit.id for hit in (*candidates.dense, *candidates.lexical))
            )
            if not index_ids:
                return _CandidatePool(candidates, index_ids, (), (), candidate_limit)
            with (
                self._trace("sensemem.storage.hydrate", kind="stage"),
                translate_storage_errors("hydrate search candidates"),
            ):
                hydrated_documents = self._store.index.read_index_candidates(index_ids)
            documents = hydrated_documents
            if occurred_from is not None or occurred_until is not None:
                documents = tuple(
                    document
                    for document in documents
                    if occurrence_overlaps(
                        document.occurred_at,
                        document.occurred_end,
                        occurred_from,
                        occurred_until,
                    )
                )
            # The survivor count exists only to decide whether to widen, so neither it nor the
            # slate it counts is built where it can no longer change that decision. Every other
            # reason to stop is already known here, and asking first made a second scope pass
            # over the whole candidate window part of the price of every search that was never
            # going to widen -- which is every search whose routes came back short, and every
            # one that had already reached the ceiling.
            if candidates.exhausted or candidate_limit >= candidate_ceiling:
                break
            current_index_ids = set(index_ids)
            if current_index_ids <= seen_index_ids:
                break
            candidate_parent_ids = tuple(
                dict.fromkeys(document.memory_id for document in documents)
            )
            with translate_storage_errors("apply search scope"):
                active_count = len(
                    self._store.records.read_memories(
                        candidate_parent_ids,
                        place_id=None if scope is None else scope.place_id,
                        entity_id=None if scope is None else scope.identity_id,
                        active_only=True,
                    )
                )
            if active_count >= limit:
                break
            seen_index_ids.update(current_index_ids)
            candidate_limit = min(candidate_limit * 2, candidate_ceiling)
        return _CandidatePool(candidates, index_ids, hydrated_documents, documents, candidate_limit)

    def _rerank_candidates(
        self,
        query: str,
        prepared: PreparedContent,
        ranked: list[tuple[StoredMemory, float, float, bool]],
        traces: dict[str, partial[RetrievalCandidateTrace]] | None,
    ) -> tuple[list[tuple[StoredMemory, float, float, bool]], dict[str, float]]:
        """Order authoritative candidates and return comparable scores for supported inputs."""
        reranker = self._backends.reranker
        if reranker is None:
            return ranked, {}
        capabilities = self._backends.reranking_capabilities
        query_text = query if Modality.TEXT in capabilities else ""
        query_assets = tuple(
            asset for asset in prepared.assets if Modality(asset.modality) in capabilities
        )
        if not query_text.strip() and not query_assets:
            return ranked, {}
        candidates = [
            (index, row)
            for index, row in enumerate(ranked)
            if (Modality.TEXT in capabilities and row[0].content.strip())
            or any(Modality(asset.modality) in capabilities for asset in row[0].assets)
        ]
        if not candidates:
            return ranked, {}
        assets = tuple(
            asset
            for _index, row in candidates
            for asset in row[0].assets
            if Modality(asset.modality) in capabilities
        )
        with self._lifecycle.temporary_asset_lease(assets):
            query_input = ModelInput(
                text=query_text,
                assets=tuple(self._hydrator.asset_ref(asset) for asset in query_assets),
            )
            documents = tuple(
                ModelInput(
                    text="\n\n".join(
                        window.text for window in query_evidence_windows(query, row[0].content)
                    )
                    if Modality.TEXT in capabilities
                    else "",
                    assets=tuple(
                        self._hydrator.asset_ref(asset)
                        for asset in row[0].assets
                        if Modality(asset.modality) in capabilities
                    ),
                )
                for _index, row in candidates
            )
            modalities = set(query_input.modalities)
            modalities.update(kind for document in documents for kind in document.modalities)
            with self._model_trace(
                "reranking",
                "rerank",
                model=reranker.reranking_model,
                batch_size=len(documents),
                modalities=tuple(sorted(modalities, key=lambda value: value.value)),
            ) as span:
                span.set_attribute("sensemem.reranking.scored_candidates", len(documents))
                mark_model_requests(1)
                try:
                    values = reranker.rerank(query_input, documents)
                except SenseMemError:
                    raise
                except Exception:
                    raise ModelError("reranking model failed", reason="model_failed") from None
                scores = reranking_scores(values, len(documents))
        by_id = {
            row[0].memory_id: score for (_index, row), score in zip(candidates, scores, strict=True)
        }
        ordered = sorted(
            (row for _index, row in candidates),
            key=lambda row: (-by_id[row[0].memory_id], -row[1], row[0].memory_id),
        )
        result = list(ranked)
        for (index, _row), replacement in zip(candidates, ordered, strict=True):
            result[index] = replacement
        if traces is not None:
            for memory_id, score in by_id.items():
                traces[memory_id] = partial(traces[memory_id], reranking_score=score)
        return result, by_id

    def _image_matches(
        self,
        queries: Sequence[tuple[str, tuple[float, ...]]],
        memories: Sequence[StoredMemory],
    ) -> tuple[VisualRetrievalMatch, ...]:
        """Preserve image-only provenance within the authoritative, scoped candidate pool."""
        visual = tuple(
            memory
            for memory in memories
            if any(asset.modality == "image" for asset in memory.assets)
        )
        if not visual:
            return ()
        with translate_storage_errors("read image retrieval keys"):
            documents = self._store.index.read_memory_index_documents(
                tuple(memory.memory_id for memory in visual)
            )
        by_memory: dict[str, list[StoredEmbedding]] = {}
        for document in documents:
            embedding = document.embedding
            if embedding.space_id == self._backends.space_id and embedding.task == DOCUMENT_TASK:
                by_memory.setdefault(embedding.memory_id, []).append(embedding)
        parts = tuple(
            (memory.memory_id, asset_id, embedding)
            for memory in visual
            for asset_id, embedding in self._embedding.image_parts(
                memory, by_memory.get(memory.memory_id, ())
            )
        )
        result: list[VisualRetrievalMatch] = []
        for query_id, query in queries:
            scores = max_cosine_scores(
                (query,), ((embedding.embedding_id, embedding.values) for _, _, embedding in parts)
            )
            ordered = sorted(
                parts,
                key=lambda part: (-scores[part[2].embedding_id][1], part[0], part[1]),
            )[:3]
            result.extend(
                VisualRetrievalMatch(
                    query_asset_id=query_id,
                    memory_id=memory_id,
                    source_asset_id=asset_id,
                    rank=rank,
                    cosine_similarity=2.0 * scores[embedding.embedding_id][1] - 1.0,
                )
                for rank, (memory_id, asset_id, embedding) in enumerate(ordered, 1)
            )
        return tuple(result)

    def _pushed_identity(self, scope: RetrievalScope | None) -> str | None:
        """Return the scoped entity identifier pushed down into the index, or None."""
        return None if scope is None else scope.identity_id

    def _index_candidates(
        self,
        vectors: tuple[tuple[float, ...], ...],
        *,
        query_text: str = "",
        lexical_queries: tuple[str, ...],
        limit: int,
        memory_types: frozenset[MemoryCategory] | None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
        preferred_range: tuple[datetime, datetime] | None = None,
    ) -> IndexCandidates:
        request = CandidateRequest(
            query_text=query_text,
            vectors=vectors,
            lexical_queries=lexical_queries,
            limit=limit,
            max_routes=max(
                # Independent sources may split or stage routes without copying the default
                # route count; every pass still has a finite native-read budget.
                32,
                (len(vectors) + len(lexical_queries))
                * (1 if memory_types is None else len(memory_types))
                * (1 if preferred_range is None else 2),
            ),
            mode=retrieval_mode,
            memory_types=memory_types,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            preferred_range=preferred_range,
        )
        return self._candidates.search(
            request,
            place_id=place_id,
            identity_id=identity_id,
        )
