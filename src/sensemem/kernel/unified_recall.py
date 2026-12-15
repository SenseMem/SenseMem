"""UnifiedRecall kernel plane: 4-axis ClaimGraph, FTS5, ZvecIndex, Salience, and ReadPolicy."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from sensemem._validation import nonempty_text, optional_text
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.zvec_index import IndexHit
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.kernel.runtime import Index
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.plugin_abi import (
    AssociativeQuery,
    ClaimView,
    PluginManifest,
    ReadCandidate,
    ReadContext,
    ReadProposal,
    RecallHit,
    TriggerTier,
)

_AXIS_ORDER: tuple[str, ...] = ("semantic", "temporal", "spatiotemporal", "entity")
_SALIENCE_WEIGHT = 0.1


@dataclass(slots=True)
class _MergedCandidate:
    span_id: str
    graph_score: float = 0.0
    dense_score: float = 0.0
    salience: float = 0.0
    policy_score: float | None = None
    matched_axes: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    summary: str = ""

    @property
    def base_score(self) -> float:
        salience_bonus = _SALIENCE_WEIGHT * math.log1p(max(0.0, self.salience))
        return self.graph_score + self.dense_score + salience_bonus

    @property
    def effective_score(self) -> float:
        return self.base_score if self.policy_score is None else self.policy_score


def _validate_embedding(values: Sequence[float], label: str) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, str | bytes | bytearray):
        raise ValidationError(f"{label} must be a sequence of finite floats")
    vec: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int | float) or not math.isfinite(item):
            raise ValidationError(f"{label} must contain only finite numbers")
        vec.append(float(item))
    if not vec:
        raise ValidationError(f"{label} must not be empty")
    return tuple(vec)


def _has_structured_filters(query: AssociativeQuery) -> bool:
    return bool(
        query.mono_from_ns is not None
        or query.mono_until_ns is not None
        or query.place is not None
        or query.trajectory is not None
        or query.activity is not None
        or query.co_present_entities
        or query.entity_ids
    )


def _merge_axes(existing: tuple[str, ...], extra: str) -> tuple[str, ...]:
    axes = set(existing)
    axes.add(extra)
    return tuple(axis for axis in _AXIS_ORDER if axis in axes)


def _claim_summary_text(claim: ClaimView) -> str | None:
    val = claim.object_value
    if claim.kind == "derived_view" and isinstance(val, Mapping):
        text = val.get("text")
        return text.strip() if isinstance(text, str) and text.strip() else None
    if isinstance(val, str) and val.strip():
        return val.strip()
    if not isinstance(val, Mapping):
        return None
    for key in ("text", "place", "activity", "entity_id", "label", "name"):
        item = val.get(key)
        if isinstance(item, str) and item.strip():
            return f"{key}={item.strip()}" if key in {"place", "activity"} else item.strip()
    if "from" in val and "to" in val:
        return f"trajectory={val['from']}->{val['to']}"
    raw_entities = val.get("entities")
    if isinstance(raw_entities, Sequence) and not isinstance(raw_entities, str | bytes | bytearray):
        ents = [str(e) for e in raw_entities if str(e).strip()]
        if ents:
            return "co_presence=" + ",".join(ents)
    return None


def _summarize_claims(claims: Sequence[ClaimView]) -> str:
    parts = [part for claim in claims if (part := _claim_summary_text(claim)) is not None]
    return "; ".join(dict.fromkeys(parts))


def _synthesize_grounded_answer(
    hits: Sequence[RecallHit],
    claims_by_span: Mapping[str, tuple[ClaimView, ...]],
) -> str:
    snippets: list[str] = []
    for hit in hits:
        claims = claims_by_span.get(hit.span_id, ())
        claim_text = _summarize_claims(claims)
        if claim_text:
            snippets.append(claim_text)
        elif hit.summary.strip():
            snippets.append(hit.summary.strip())
    unique = list(dict.fromkeys(part for part in snippets if part))
    return "; ".join(unique)


def _select_policy_tier(manifest: PluginManifest) -> TriggerTier:
    if "lazy_read_time" in manifest.trigger_tiers:
        return "lazy_read_time"
    return next(iter(sorted(manifest.trigger_tiers)))


def _build_read_context(
    query: AssociativeQuery,
    candidates: Sequence[_MergedCandidate],
) -> ReadContext:
    read_candidates = tuple(
        ReadCandidate(
            span_id=cand.span_id,
            dense_score=cand.dense_score,
            lexical_score=cand.graph_score,
            salience=cand.salience,
            matched_axes=cand.matched_axes,
            summary=cand.summary,
            evidence_refs=cand.evidence_refs,
        )
        for cand in candidates
    )
    metadata: dict[str, object] = {}
    if query.place is not None:
        metadata["place"] = query.place
    if query.activity is not None:
        metadata["activity"] = query.activity
    if query.trajectory is not None:
        metadata["trajectory"] = list(query.trajectory)
    if query.mono_from_ns is not None:
        metadata["mono_from_ns"] = query.mono_from_ns
    if query.mono_until_ns is not None:
        metadata["mono_until_ns"] = query.mono_until_ns
    if query.entity_ids:
        metadata["entity_ids"] = sorted(query.entity_ids)
    if query.co_present_entities:
        metadata["co_present_entities"] = sorted(query.co_present_entities)
    return ReadContext(
        query_text=query.text,
        candidates=read_candidates,
        limit=query.limit,
        metadata=metadata,
    )


class UnifiedRecall:
    """Unified 4-axis, FTS5, dense ANN, salience, and ReadPolicyPlugin retrieval plane."""

    def __init__(
        self,
        evidence_axis: EvidenceAxis,
        claim_graph: ClaimGraph,
        salience: SalienceBudgetScheduler,
        plugin_runtime: PluginRuntime,
        zvec_index: Index | None = None,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
        *,
        space_id: str | None = None,
        answer_fn: Callable[[str, tuple[RecallHit, ...]], str] | None = None,
    ) -> None:
        self._evidence_axis = evidence_axis
        self._claim_graph = claim_graph
        self._salience = salience
        self._plugin_runtime = plugin_runtime
        self._zvec_index = zvec_index
        self._embed_fn = embed_fn
        self._space_id = optional_text(space_id, "space_id")
        self._answer_fn = answer_fn

    def search(
        self,
        query: AssociativeQuery,
        *,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
    ) -> tuple[RecallHit, ...]:
        """Combine ClaimGraph 4-axis/FTS5 recall, dense ZvecIndex hits, salience, and ReadPolicyPlugin."""
        if not isinstance(query, AssociativeQuery):
            raise ValidationError("query must be an AssociativeQuery instance")
        explicit_policy = optional_text(read_policy_id, "read_policy_id")
        effective_embedding = self._resolve_query_embedding(query, query_embedding)
        recall_limit = max(query.limit * 4, 40)

        candidates = self._gather_candidates(
            query,
            effective_embedding=effective_embedding,
            recall_limit=recall_limit,
        )
        ordered = self._sort_candidates(candidates.values())

        manifests = {m.plugin_id: m for m in self._plugin_runtime.list_plugins()}
        policy_ids = (
            [explicit_policy]
            if explicit_policy is not None
            else [m.plugin_id for m in manifests.values() if m.role == "read_policy"]
        )
        if policy_ids and (ordered or explicit_policy is not None):
            ordered = self._apply_read_policies(
                query=query,
                candidates=candidates,
                ordered=ordered,
                policy_ids=policy_ids,
                manifests=manifests,
                effective_embedding=effective_embedding,
                recall_limit=recall_limit,
            )

        return tuple(
            RecallHit(
                span_id=cand.span_id,
                score=cand.effective_score,
                matched_axes=cand.matched_axes,
                evidence_refs=cand.evidence_refs,
                summary=cand.summary,
            )
            for cand in ordered[: query.limit]
        )

    def ask(
        self,
        question: str,
        *,
        query: AssociativeQuery | None = None,
        query_embedding: Sequence[float] | None = None,
        answer_fn: Callable[[str, tuple[RecallHit, ...]], str] | None = None,
        read_policy_id: str | None = None,
    ) -> dict[str, object]:
        """Answer strictly from active retrieved RecallHits and active ClaimView evidence."""
        clean_question = nonempty_text(question, "question")
        if query is not None and not isinstance(query, AssociativeQuery):
            raise ValidationError("query must be an AssociativeQuery instance")
        effective_query = AssociativeQuery(text=clean_question) if query is None else query
        hits = self.search(
            effective_query,
            query_embedding=query_embedding,
            read_policy_id=read_policy_id,
        )
        if not hits:
            return {"abstained": True, "answer": "", "hits": ()}

        grounded_hits: list[RecallHit] = []
        claims_by_span: dict[str, tuple[ClaimView, ...]] = {}
        identity_claims: tuple[ClaimView, ...] | None = None
        for hit in hits:
            active_claims = self._claim_graph.query_claims(subject_id=hit.span_id, status="active")
            if not active_claims:
                if identity_claims is None:
                    identity_claims = self._claim_graph.query_claims(
                        kind="identity_binding", status="active"
                    )
                active_claims = tuple(
                    claim
                    for claim in identity_claims
                    if self._claim_references_span(claim, hit.span_id)
                )
            if not active_claims:
                continue
            grounded_hits.append(hit)
            claims_by_span[hit.span_id] = active_claims

        if not grounded_hits:
            return {"abstained": True, "answer": "", "hits": ()}

        final_hits = tuple(grounded_hits)
        effective_answer_fn = answer_fn if answer_fn is not None else self._answer_fn
        if effective_answer_fn is not None:
            raw = effective_answer_fn(clean_question, final_hits)
            answer_text = raw.strip() if isinstance(raw, str) else ""
        else:
            answer_text = _synthesize_grounded_answer(final_hits, claims_by_span)

        if not answer_text:
            return {"abstained": True, "answer": "", "hits": ()}
        return {
            "abstained": False,
            "answer": answer_text,
            "hits": final_hits,
        }

    def _resolve_query_embedding(
        self,
        query: AssociativeQuery,
        query_embedding: Sequence[float] | None,
    ) -> tuple[float, ...] | None:
        if query_embedding is not None:
            return _validate_embedding(query_embedding, "query_embedding")
        if query.embedding is not None:
            return query.embedding
        if self._zvec_index is not None and self._embed_fn is not None and query.text.strip():
            raw = self._embed_fn(query.text)
            if raw:
                return _validate_embedding(raw, "embed_fn output")
        return None

    def _gather_candidates(
        self,
        query: AssociativeQuery,
        *,
        effective_embedding: tuple[float, ...] | None,
        recall_limit: int,
    ) -> dict[str, _MergedCandidate]:
        candidates: dict[str, _MergedCandidate] = {}
        graph_query = replace(query, limit=recall_limit)
        graph_hits = self._claim_graph.recall(graph_query)
        for hit in graph_hits:
            candidates[hit.span_id] = _MergedCandidate(
                span_id=hit.span_id,
                graph_score=hit.score,
                matched_axes=hit.matched_axes,
                evidence_refs=hit.evidence_refs,
                summary=hit.summary,
            )

        if self._zvec_index is not None and effective_embedding is not None:
            dense_hits = self._search_dense(effective_embedding, limit=recall_limit)
            structured = _has_structured_filters(query)
            for dense_hit in dense_hits:
                span_id = self._resolve_dense_span_id(dense_hit.id, candidates)
                if span_id is None:
                    continue
                score = max(0.0, float(dense_hit.relevance))
                existing = candidates.get(span_id)
                if existing is not None:
                    if score > existing.dense_score:
                        existing.dense_score = score
                    existing.matched_axes = _merge_axes(existing.matched_axes, "semantic")
                elif not structured:
                    dense_candidate = self._build_dense_candidate(span_id, score)
                    if dense_candidate is not None:
                        candidates[span_id] = dense_candidate

        for span_id, cand in candidates.items():
            snap = self._salience.get_salience(span_id)
            cand.salience = 0.0 if snap is None else snap.salience
        return candidates

    def _search_dense(
        self,
        embedding: Sequence[float],
        *,
        limit: int,
    ) -> tuple[IndexHit, ...]:
        assert self._zvec_index is not None
        try:
            return self._zvec_index.search(
                embedding,
                limit=limit,
                space_id=self._space_id,
            )
        except ValueError as error:
            raise ValidationError(str(error)) from error

    def _resolve_dense_span_id(
        self,
        doc_id: str,
        candidates: Mapping[str, _MergedCandidate],
    ) -> str | None:
        if doc_id in candidates:
            return doc_id
        if self._evidence_axis.get_span(doc_id) is not None:
            return doc_id
        if ":" in doc_id:
            prefix = doc_id.split(":", 1)[0]
            if prefix in candidates or self._evidence_axis.get_span(prefix) is not None:
                return prefix
        return None

    def _build_dense_candidate(
        self,
        span_id: str,
        dense_score: float,
    ) -> _MergedCandidate | None:
        span = self._evidence_axis.get_span(span_id)
        if span is None:
            return None
        all_claims = self._claim_graph.query_claims(subject_id=span_id)
        active_claims = tuple(c for c in all_claims if c.status == "active")
        if all_claims and not active_claims:
            return None
        refs: list[str] = [span_id, *span.blob_ids]
        for claim in active_claims:
            refs.extend(claim.evidence_refs)
        return _MergedCandidate(
            span_id=span_id,
            dense_score=dense_score,
            matched_axes=("semantic",),
            evidence_refs=tuple(dict.fromkeys(refs)),
            summary=_summarize_claims(active_claims),
        )

    def _apply_read_policies(
        self,
        *,
        query: AssociativeQuery,
        candidates: dict[str, _MergedCandidate],
        ordered: list[_MergedCandidate],
        policy_ids: Sequence[str],
        manifests: Mapping[str, PluginManifest],
        effective_embedding: tuple[float, ...] | None,
        recall_limit: int,
    ) -> list[_MergedCandidate]:
        current_order = ordered
        for pid in policy_ids:
            manifest = manifests.get(pid)
            tier: TriggerTier = (
                _select_policy_tier(manifest) if manifest is not None else "lazy_read_time"
            )
            context = _build_read_context(query, current_order)
            ok, proposal, _res = self._plugin_runtime.invoke_read_policy(pid, context, tier=tier)
            if not ok or proposal is None:
                continue
            if (
                proposal.expanded_query is not None
                and proposal.expanded_query != query.text
                and not proposal.ranked_scores
            ):
                expanded = self._gather_candidates(
                    replace(query, text=proposal.expanded_query),
                    effective_embedding=effective_embedding,
                    recall_limit=recall_limit,
                )
                for sid, cand in expanded.items():
                    if sid not in candidates:
                        candidates[sid] = cand
                current_order = self._sort_candidates(candidates.values())
                continue
            if proposal.ranked_scores:
                self._apply_proposal_scores(candidates, proposal)
                current_order = self._sort_candidates(candidates.values())
        return current_order

    @staticmethod
    def _apply_proposal_scores(
        candidates: Mapping[str, _MergedCandidate],
        proposal: ReadProposal,
    ) -> None:
        seen: set[str] = set()
        for span_id, score in proposal.ranked_scores:
            cand = candidates.get(span_id)
            if cand is None:
                continue
            if span_id not in seen or cand.policy_score is None or score > cand.policy_score:
                cand.policy_score = score
                seen.add(span_id)

    @staticmethod
    def _sort_candidates(items: Iterable[_MergedCandidate]) -> list[_MergedCandidate]:
        candidates_list = list(items)
        candidates_list.sort(
            key=lambda c: (
                0 if c.policy_score is not None else 1,
                -(c.policy_score if c.policy_score is not None else c.base_score),
                -c.base_score,
                c.span_id,
            )
        )
        return candidates_list

    @staticmethod
    def _claim_references_span(claim: ClaimView, span_id: str) -> bool:
        if claim.subject_id == span_id:
            return True
        prefix = f"{span_id}:"
        span_ref = f"span:{span_id}"
        return any(
            ref in (span_id, span_ref) or ref.startswith(prefix) for ref in claim.evidence_refs
        )
