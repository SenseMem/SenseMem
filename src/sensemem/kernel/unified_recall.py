"""UnifiedRecall kernel plane: 4-axis ClaimGraph, FTS5, ZvecIndex, Salience, and ReadPolicy."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Literal

from sensemem._validation import nonempty_text, optional_text
from sensemem.exceptions import ModelError, ValidationError
from sensemem.infrastructure.local.store.claim_graph import tokenize_unicode_text
from sensemem.infrastructure.local.zvec_index import IndexHit
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.kernel.latent_cause import (
    LatentCauseIndex,
    ReinstatedItem,
    linearize_by_cause_threads,
)
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.kernel.runtime import Index
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.plugin_abi import (
    AssociativeQuery,
    ClaimView,
    EventSpan,
    PluginManifest,
    ReadCandidate,
    ReadContext,
    ReadProposal,
    RecallHit,
    TriggerTier,
)
from sensemem.types import RetrievalMode

_AXIS_ORDER: tuple[str, ...] = ("semantic", "temporal", "spatiotemporal", "entity")
_SALIENCE_WEIGHT = 0.1
_LEXICAL_RERANK_BONUS = 0.15
_LEXICAL_ONLY_SCALE = 0.65
_LEXICAL_FULL_COVERAGE_FLOOR = 0.75
_BIOMETRIC_KINDS = frozenset({"identity_binding", "candidate_link", "entity_label"})
_BIOMETRIC_PREDICATES = frozenset(
    {
        "face_observed",
        "face_obs",
        "voice_observed",
        "voice_obs",
        "same_as",
        "observed_as",
        "candidate_same_as",
        "candidate_link",
        "label",
        "name",
    }
)
_BIOMETRIC_OBJECT_KEYS = frozenset(
    {
        "face_embedding",
        "voice_embedding",
        "speaker_embedding",
        "embedding",
        "f0_hz",
        "pitch",
        "biometrics",
        "face_id",
        "voice_id",
        "identity_id",
        "descriptor",
    }
)
_BIOMETRIC_METADATA_KEYS = _BIOMETRIC_OBJECT_KEYS | frozenset(
    {"label", "name", "speaker_name", "person_name"}
)
_BIOMETRIC_TEXT_RE = re.compile(
    r"\b(?:f0_hz|f0|pitch|face_embedding|voice_embedding|speaker_embedding|embedding)\s*[=:]\s*\[?[^;,\]]+\]?",
    re.IGNORECASE,
)
_BIOMETRIC_ENTITY_RE = re.compile(r"\b(?:face|voice|speaker|person)_[A-Za-z0-9_-]+\b")
_REDACTED_PERSON = "[person_redacted]"


def _is_remote_instance(current: object) -> bool:
    cls = type(current)
    if cls.__module__.startswith("sensemem.models.openai_") or cls.__name__.startswith("OpenAI"):
        return True
    if getattr(current, "is_remote", False) is True:
        return True
    base_url = getattr(current, "base_url", None)
    if isinstance(base_url, str) and base_url.strip():
        return True
    sdk = getattr(current, "_sdk", None)
    sdk_url = getattr(sdk, "base_url", None) if sdk is not None else None
    return sdk_url is not None and bool(str(sdk_url).strip())


def _wrapped_backends(current: object) -> list[object]:
    children: list[object] = []
    for attr in ("_backend", "_answerer", "backend", "_plugin"):
        inner = getattr(current, attr, None)
        if inner is not None:
            children.append(inner)
    for attr in ("_backends", "backends"):
        inner_routes = getattr(current, attr, None)
        if isinstance(inner_routes, Sequence) and not isinstance(inner_routes, str | bytes):
            children.extend(inner_routes)
    return children


def _looks_remote_backend(backend: object) -> bool:
    if backend is None:
        return False
    seen: set[int] = set()
    stack: list[object] = [backend]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if _is_remote_instance(current):
            return True
        stack.extend(_wrapped_backends(current))
    return False


def _is_biometric_claim(claim: ClaimView) -> bool:
    if claim.kind in _BIOMETRIC_KINDS or claim.predicate in _BIOMETRIC_PREDICATES:
        return True
    if claim.subject_id.startswith(("face_", "voice_", "speaker_", "person_")):
        return True
    if isinstance(claim.object_value, Mapping):
        return any(k in _BIOMETRIC_OBJECT_KEYS for k in claim.object_value)
    return False


def _extract_alias_from_claim(claim: ClaimView) -> str | None:
    if claim.kind != "entity_label" and claim.predicate not in {"label", "name"}:
        return None
    val = claim.object_value
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, Mapping):
        for key in ("name", "label", "alias", "value"):
            raw = val.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


def _redact_biometric_text(
    text: str,
    aliases: Sequence[str],
    *,
    pseudonym_map: dict[str, str] | None = None,
) -> str:
    redacted = _BIOMETRIC_TEXT_RE.sub(_REDACTED_PERSON, text)
    if pseudonym_map is None:
        redacted = _BIOMETRIC_ENTITY_RE.sub(_REDACTED_PERSON, redacted)
        for alias in sorted((a for a in aliases if len(a) >= 2), key=len, reverse=True):
            pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)")
            redacted = pattern.sub(_REDACTED_PERSON, redacted)
    else:

        def _pseudonym(key: str) -> str:
            folded = key.casefold()
            if folded not in pseudonym_map:
                pseudonym_map[folded] = f"[PERSON_{len(pseudonym_map) + 1}]"
            return pseudonym_map[folded]

        def _replace_entity(match: re.Match[str]) -> str:
            return _pseudonym(match.group(0))

        redacted = _BIOMETRIC_ENTITY_RE.sub(_replace_entity, redacted)
        for alias in sorted((a for a in aliases if len(a) >= 2), key=len, reverse=True):
            token = _pseudonym(alias)
            pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)")
            redacted = pattern.sub(token, redacted)
    # Collapse repeated semicolon/whitespace artifacts left after stripping.
    cleaned = re.sub(r"\s{2,}", " ", redacted).strip()
    return cleaned or _REDACTED_PERSON


def _claim_entity_targets(claim: ClaimView) -> tuple[str, ...]:
    if not isinstance(claim.object_value, Mapping):
        return ()
    targets: list[str] = []
    for key in ("same_as", "target_id", "entity_id", "target", "object_id", "id"):
        val = claim.object_value.get(key)
        if isinstance(val, str) and val.strip():
            targets.append(val.strip())
    return tuple(targets)


def _claim_mentions_span(claim: ClaimView, span_id: str) -> bool:
    span_prefix = f"{span_id}:"
    return claim.subject_id == span_id or any(
        ref in (span_id, f"span:{span_id}") or ref.startswith(span_prefix)
        for ref in claim.evidence_refs
    )


def _collect_linked_biometrics(
    claim_graph: ClaimGraph,
    span_id: str,
    entity_ids: set[str],
) -> bool:
    found = False
    obs_preds = {"face_observed", "face_obs", "voice_observed", "voice_obs"}
    obs_claims = [c for c in claim_graph.query_claims(status="active") if c.predicate in obs_preds]
    for obs_claim in obs_claims:
        if _claim_mentions_span(obs_claim, span_id) or obs_claim.subject_id in entity_ids:
            found = True
            entity_ids.add(obs_claim.subject_id)

    link_claims = [
        *claim_graph.query_claims(kind="identity_binding", status="active"),
        *claim_graph.query_claims(kind="candidate_link", status="active"),
    ]
    changed = True
    while changed:
        changed = False
        for link_claim in link_claims:
            targets = _claim_entity_targets(link_claim)
            if (
                _claim_mentions_span(link_claim, span_id)
                or link_claim.subject_id in entity_ids
                or any(target in entity_ids for target in targets)
            ):
                found = True
                for candidate in (link_claim.subject_id, *targets):
                    if candidate not in entity_ids:
                        entity_ids.add(candidate)
                        changed = True

    for obs_claim in obs_claims:
        if obs_claim.subject_id in entity_ids:
            found = True
    return found


def _collect_span_biometric_context(
    claim_graph: ClaimGraph,
    span_id: str,
    span_claims: Sequence[ClaimView] = (),
) -> tuple[bool, tuple[str, ...]]:
    direct_claims = (
        list(span_claims)
        if span_claims
        else list(claim_graph.query_claims(subject_id=span_id, status="active"))
    )
    has_biometric = False
    entity_ids: set[str] = set()
    aliases: list[str] = []
    for claim in direct_claims:
        if not _is_biometric_claim(claim):
            continue
        has_biometric = True
        entity_ids.add(claim.subject_id)
        entity_ids.update(_claim_entity_targets(claim))
        if alias := _extract_alias_from_claim(claim):
            aliases.append(alias)
    if (
        not has_biometric
        and direct_claims
        and all(c.kind == "memory_record" for c in direct_claims)
    ):
        return False, ()
    if _collect_linked_biometrics(claim_graph, span_id, entity_ids):
        has_biometric = True
    if has_biometric:
        for lbl_claim in claim_graph.query_claims(kind="entity_label", status="active"):
            if (lbl_claim.subject_id == span_id or lbl_claim.subject_id in entity_ids) and (
                alias := _extract_alias_from_claim(lbl_claim)
            ):
                aliases.append(alias)
    return has_biometric, tuple(dict.fromkeys(aliases))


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
    hybrid_dense_active: bool = False
    full_lexical_match: bool = False

    @property
    def base_score(self) -> float:
        salience_bonus = _SALIENCE_WEIGHT * math.log1p(max(0.0, self.salience))
        structured_axis = any(axis != "semantic" for axis in self.matched_axes)
        if self.hybrid_dense_active and not structured_axis:
            graph = min(1.0, max(0.0, self.graph_score))
            if self.dense_score > 0.0:
                base = (
                    max(self.dense_score, _LEXICAL_FULL_COVERAGE_FLOOR * graph)
                    if self.full_lexical_match
                    else self.dense_score
                )
                lexical_bonus = _LEXICAL_RERANK_BONUS * graph
                semantic = base + (1.0 - base) * lexical_bonus
            else:
                semantic = (
                    _LEXICAL_FULL_COVERAGE_FLOOR * graph
                    if self.full_lexical_match
                    else _LEXICAL_ONLY_SCALE * graph
                )
            return semantic + salience_bonus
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


def _first_nonempty_str(mapping: Mapping[object, object], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        item = mapping.get(key)
        if isinstance(item, str) and item.strip():
            return item.strip()
    return None


def _claim_summary_text(claim: ClaimView) -> str | None:
    val = claim.object_value
    if isinstance(val, str):
        return val.strip() or None
    if not isinstance(val, Mapping):
        return None
    if claim.kind == "memory_record":
        return _first_nonempty_str(val, ("content", "text", "summary"))
    if claim.kind == "derived_view":
        return _first_nonempty_str(val, ("text",))
    for key in ("content", "text", "place", "activity", "entity_id", "label", "name"):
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


@dataclass(frozen=True, slots=True)
class _L0Entry:
    span_id: str
    summary: str
    tokens: frozenset[str]
    entity_ids: frozenset[str]
    score_hint: float


@dataclass(frozen=True, slots=True)
class RecallTelemetry:
    """Timing, anytime tier-stop, and epistemic calibration telemetry for UnifiedRecall.search."""

    stopped_at_tier: Literal["L0", "L1", "L2", "L3"]
    l0_hits: int
    total_ms: float
    stage_timings_ms: dict[str, float]
    epistemic_decision: Literal["answer", "disambiguate", "abstain"] = "answer"
    epistemic_margin: float = 0.0
    voi_score: float = 0.0
    l3_zoomed_spans: tuple[str, ...] = ()


class UnifiedRecall:
    """Unified anytime L0-L3 recall plane (L0 working memory, L1 BLCI/FTS/Zvec, L2 ReadPolicy, L3 VoI zoom)."""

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
        zoom_fn: Callable[[str], Sequence[object]] | None = None,
        redact_biometrics_for_remote: bool = True,
        latent_cause: LatentCauseIndex | None = None,
        latent_cause_page_budget: int | None = None,
        latent_cause_thread_chronologically: bool = False,
        l0_capacity: int = 256,
    ) -> None:
        self._evidence_axis = evidence_axis
        self._claim_graph = claim_graph
        self._salience = salience
        self._plugin_runtime = plugin_runtime
        self._zvec_index = zvec_index
        self._embed_fn = embed_fn
        self._space_id = optional_text(space_id, "space_id")
        self._answer_fn = answer_fn
        self._zoom_fn = zoom_fn
        self._redact_biometrics_for_remote = bool(redact_biometrics_for_remote)
        self._latent_cause = latent_cause
        self._latent_cause_page_budget = latent_cause_page_budget
        self._latent_cause_thread_chronologically = bool(latent_cause_thread_chronologically)
        self._l0_lock = threading.Lock()
        self._l0_capacity = max(16, l0_capacity)
        self._l0_entries: OrderedDict[str, _L0Entry] = OrderedDict()
        self.last_search_telemetry: RecallTelemetry | None = None

    def record_l0_entry(
        self,
        span_id: str,
        summary: str,
        *,
        entity_ids: Iterable[str] = (),
        score_hint: float = 0.85,
    ) -> None:
        """Upsert one hot span or active entity summary into the bounded L0 working-memory LRU."""
        clean_id = span_id.strip()
        if not clean_id:
            return
        entry = _L0Entry(
            span_id=clean_id,
            summary=summary.strip(),
            tokens=frozenset(tokenize_unicode_text(summary)),
            entity_ids=frozenset(e.strip() for e in entity_ids if e.strip()),
            score_hint=max(0.0, min(1.0, float(score_hint))),
        )
        with self._l0_lock:
            self._l0_entries[clean_id] = entry
            self._l0_entries.move_to_end(clean_id)
            while len(self._l0_entries) > self._l0_capacity:
                self._l0_entries.popitem(last=False)

    def l0_entries(self) -> tuple[RecallHit, ...]:
        """Snapshot the current L0 working-memory roster newest-first."""
        with self._l0_lock:
            items = list(reversed(self._l0_entries.values()))
        return tuple(
            RecallHit(
                span_id=entry.span_id,
                score=entry.score_hint,
                matched_axes=("l0",),
                evidence_refs=(entry.span_id,),
                summary=entry.summary,
            )
            for entry in items
        )

    def _search_l0(self, query: AssociativeQuery) -> tuple[RecallHit, ...]:
        q_tokens = frozenset(tokenize_unicode_text(query.text))
        q_entities = query.entity_ids | query.co_present_entities
        with self._l0_lock:
            entries = list(reversed(self._l0_entries.values()))
        scored: list[RecallHit] = []
        for recency_rank, entry in enumerate(entries):
            tok_overlap = len(q_tokens & entry.tokens) if q_tokens else 0
            ent_overlap = len(q_entities & entry.entity_ids) if q_entities else 0
            if (q_tokens or q_entities) and tok_overlap == 0 and ent_overlap == 0:
                continue
            cov = (tok_overlap / len(q_tokens)) if q_tokens else 0.0
            ent_cov = (ent_overlap / len(q_entities)) if q_entities else 0.0
            recency_bonus = max(0.0, 0.05 - recency_rank * 0.001)
            score = min(
                1.0, max(0.1, 0.65 * cov + 0.30 * ent_cov + 0.1 * entry.score_hint + recency_bonus)
            )
            axes: list[str] = ["l0"]
            if ent_overlap > 0:
                axes.append("entity")
            if tok_overlap > 0:
                axes.append("semantic")
            scored.append(
                RecallHit(
                    span_id=entry.span_id,
                    score=score,
                    matched_axes=tuple(axes),
                    evidence_refs=(entry.span_id,),
                    summary=entry.summary,
                )
            )
        scored.sort(key=lambda h: (-h.score, h.span_id))
        return tuple(scored[: query.limit])

    def search(
        self,
        query: AssociativeQuery,
        *,
        query_embedding: Sequence[float] | None = None,
        read_policy_id: str | None = None,
        candidate_filter: Callable[[RecallHit], bool] | None = None,
        summary_resolver: Callable[[str], str | None] | None = None,
        raise_reranker_errors: bool = False,
        rerank_span_factory: Callable[[int], AbstractContextManager[object]] | None = None,
        retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
        minimum_relevance: float = 0.0,
    ) -> tuple[RecallHit, ...]:
        """Combine anytime L0 working memory, L1 BLCI/FTS5/Zvec/ClaimGraph, and L2 ReadPolicyPlugin."""
        if not isinstance(query, AssociativeQuery):
            raise ValidationError("query must be an AssociativeQuery instance")
        t0 = time.perf_counter()
        timings: dict[str, float] = {}

        t_l0 = time.perf_counter()
        l0_hits = self._search_l0(query)
        timings["L0"] = round((time.perf_counter() - t_l0) * 1000.0, 3)
        elapsed_l0 = (time.perf_counter() - t0) * 1000.0
        if query.max_tier == "L0" or (
            query.deadline_ms is not None and elapsed_l0 >= query.deadline_ms and l0_hits
        ):
            self.last_search_telemetry = RecallTelemetry(
                stopped_at_tier="L0",
                l0_hits=len(l0_hits),
                total_ms=round(elapsed_l0, 3),
                stage_timings_ms=timings,
            )
            return l0_hits

        t_l1 = time.perf_counter()
        explicit_policy = optional_text(read_policy_id, "read_policy_id")
        effective_embedding = (
            None
            if retrieval_mode is RetrievalMode.LEXICAL
            else self._resolve_query_embedding(query, query_embedding)
        )
        recall_limit = max(query.limit * 4, 40)

        candidates = self._gather_candidates(
            query,
            effective_embedding=effective_embedding,
            recall_limit=recall_limit,
            retrieval_mode=retrieval_mode,
        )
        self._fuse_l0_into_candidates(query, l0_hits, candidates)
        candidates = self._prepare_candidates(
            query,
            candidates,
            candidate_filter=candidate_filter,
            summary_resolver=summary_resolver,
            minimum_relevance=minimum_relevance,
        )
        ordered = self._sort_candidates(candidates.values())
        timings["L1"] = round((time.perf_counter() - t_l1) * 1000.0, 3)
        elapsed_l1 = (time.perf_counter() - t0) * 1000.0

        manifests = {m.plugin_id: m for m in self._plugin_runtime.list_plugins()}
        policy_ids = (
            [explicit_policy]
            if explicit_policy is not None
            else [m.plugin_id for m in manifests.values() if m.role == "read_policy"]
        )
        stopped_tier: Literal["L0", "L1", "L2", "L3"] = "L1"
        budget_allows_l2 = query.max_tier in {"L2", "L3"} and (
            query.deadline_ms is None or elapsed_l1 < query.deadline_ms
        )
        if budget_allows_l2 and policy_ids and (ordered or explicit_policy is not None):
            t_l2 = time.perf_counter()
            ordered = self._apply_read_policies(
                query=query,
                candidates=candidates,
                ordered=ordered,
                policy_ids=policy_ids,
                manifests=manifests,
                effective_embedding=effective_embedding,
                recall_limit=recall_limit,
                candidate_filter=candidate_filter,
                summary_resolver=summary_resolver,
                raise_reranker_errors=raise_reranker_errors,
                rerank_span_factory=rerank_span_factory,
                retrieval_mode=retrieval_mode,
            )
            timings["L2"] = round((time.perf_counter() - t_l2) * 1000.0, 3)
            stopped_tier = "L2"

        epistemic_margin, voi_score, has_contested, l3_zoomed, ordered, l3_ms = (
            self._apply_l3_voi_zoom(query=query, candidates=candidates, ordered=ordered, t0=t0)
        )
        if l3_zoomed:
            stopped_tier = "L3"
            timings["L3"] = l3_ms

        if not ordered or (
            minimum_relevance > 0.0 and ordered[0].effective_score < minimum_relevance
        ):
            epistemic_decision: Literal["answer", "disambiguate", "abstain"] = "abstain"
        elif has_contested:
            epistemic_decision = "disambiguate"
        else:
            epistemic_decision = "answer"

        hits = tuple(
            RecallHit(
                span_id=cand.span_id,
                score=cand.effective_score,
                matched_axes=cand.matched_axes,
                evidence_refs=cand.evidence_refs,
                summary=cand.summary,
            )
            for cand in ordered[: query.limit]
        )
        self.last_search_telemetry = RecallTelemetry(
            stopped_at_tier=stopped_tier,
            l0_hits=len(l0_hits),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            stage_timings_ms=timings,
            epistemic_decision=epistemic_decision,
            epistemic_margin=round(epistemic_margin, 4),
            voi_score=round(voi_score, 4),
            l3_zoomed_spans=l3_zoomed,
        )
        if self._latent_cause is not None and self._latent_cause_thread_chronologically:
            return self._linearize_hits(hits)
        return hits

    def _fuse_l0_into_candidates(
        self,
        query: AssociativeQuery,
        l0_hits: Sequence[RecallHit],
        candidates: dict[str, _MergedCandidate],
    ) -> None:
        if query.temporal_mode != "current":
            return
        for l0_hit in l0_hits:
            existing = candidates.get(l0_hit.span_id)
            if existing is not None:
                if existing.dense_score == 0.0:
                    existing.graph_score = max(existing.graph_score, l0_hit.score * 0.9)
                    existing.matched_axes = _merge_axes(existing.matched_axes, "semantic")
            elif self._evidence_axis.get_span(l0_hit.span_id) is not None:
                all_span_claims = self._claim_graph.query_claims(subject_id=l0_hit.span_id)
                if all_span_claims and not any(c.status == "active" for c in all_span_claims):
                    continue
                candidates[l0_hit.span_id] = _MergedCandidate(
                    span_id=l0_hit.span_id,
                    graph_score=l0_hit.score * 0.85,
                    matched_axes=("semantic",),
                    evidence_refs=l0_hit.evidence_refs,
                    summary=l0_hit.summary,
                )

    def _apply_l3_voi_zoom(
        self,
        *,
        query: AssociativeQuery,
        candidates: Mapping[str, _MergedCandidate],
        ordered: list[_MergedCandidate],
        t0: float,
    ) -> tuple[float, float, bool, tuple[str, ...], list[_MergedCandidate], float]:
        epistemic_margin, voi_score, has_contested = self._compute_epistemic_voi(ordered)
        elapsed_l2 = (time.perf_counter() - t0) * 1000.0
        if (
            query.max_tier != "L3"
            or self._zoom_fn is None
            or voi_score < query.voi_zoom_threshold
            or (query.deadline_ms is not None and elapsed_l2 >= query.deadline_ms)
            or not ordered
        ):
            return epistemic_margin, voi_score, has_contested, (), ordered, 0.0
        t_l3 = time.perf_counter()
        q_toks = frozenset(tokenize_unicode_text(query.text))
        l3_zoomed: list[str] = []
        for target_sid in self._select_l3_zoom_targets(ordered, max_spans=2):
            if (
                query.deadline_ms is not None
                and (time.perf_counter() - t0) * 1000.0 >= query.deadline_ms
            ):
                break
            results = self._zoom_fn(target_sid)
            l3_zoomed.append(target_sid)
            derived_texts = [
                txt
                for res in results
                if getattr(res, "ok", False) and (out := getattr(res, "output", None)) is not None
                for dv in getattr(out, "derived_views", ())
                if (txt := getattr(dv, "text", "").strip())
            ]
            if derived_texts and target_sid in candidates:
                cand = candidates[target_sid]
                merged_summary = "; ".join(
                    dict.fromkeys(
                        part for part in (cand.summary, *derived_texts) if part and part.strip()
                    )
                )
                cand.summary = merged_summary
                if q_toks:
                    hit_toks = len(q_toks & frozenset(tokenize_unicode_text(merged_summary)))
                    if hit_toks > 0:
                        cand.graph_score = max(cand.graph_score, hit_toks / len(q_toks))
        if not l3_zoomed:
            return epistemic_margin, voi_score, has_contested, (), ordered, 0.0
        reordered = self._sort_candidates(candidates.values())
        epistemic_margin, voi_score, has_contested = self._compute_epistemic_voi(reordered)
        l3_ms = round((time.perf_counter() - t_l3) * 1000.0, 3)
        return epistemic_margin, voi_score, has_contested, tuple(l3_zoomed), reordered, l3_ms

    def _span_has_non_text_media(self, span: EventSpan) -> bool:
        if not span.blob_ids:
            return False
        slices = self._evidence_axis.load_window(
            span.stream_id, span.mono_start_ns, span.mono_end_ns
        )
        return any(not sl.media_type.lower().startswith("text/") for sl in slices.values())

    def _compute_epistemic_voi(
        self, ordered: Sequence[_MergedCandidate]
    ) -> tuple[float, float, bool]:
        if not ordered:
            return 0.0, 0.0, False
        top1 = ordered[0]
        margin = (
            max(0.0, min(1.0, top1.effective_score - ordered[1].effective_score))
            if len(ordered) >= 2
            else max(0.0, min(1.0, top1.effective_score))
        )
        top_ids = [cand.span_id for cand in ordered[:3]]
        has_contested = any(
            bool(self._claim_graph.query_claims(subject_id=sid, status="contested"))
            for sid in top_ids
        )
        missing_media_detail = False
        top1_score = top1.effective_score
        for rank, cand in enumerate(ordered[:3]):
            if rank > 0 and (top1_score - cand.effective_score) > 0.12:
                continue
            span = self._evidence_axis.get_span(cand.span_id)
            if span is not None and self._span_has_non_text_media(span):
                active_claims = self._claim_graph.query_claims(
                    subject_id=cand.span_id, status="active"
                )
                if not any(c.kind == "derived_view" for c in active_claims):
                    missing_media_detail = True
                    break
        voi = max(
            0.0,
            min(
                1.0,
                0.45 * (1.0 - margin)
                + (0.35 if missing_media_detail else 0.0)
                + (0.35 if has_contested else 0.0),
            ),
        )
        return margin, voi, has_contested

    def _select_l3_zoom_targets(
        self, ordered: Sequence[_MergedCandidate], *, max_spans: int = 2
    ) -> tuple[str, ...]:
        targets: list[str] = []
        top1_score = ordered[0].effective_score if ordered else 0.0
        for rank, cand in enumerate(ordered):
            if rank > 0 and (top1_score - cand.effective_score) > 0.12:
                continue
            span = self._evidence_axis.get_span(cand.span_id)
            if span is None:
                continue
            active_claims = self._claim_graph.query_claims(subject_id=cand.span_id, status="active")
            needs_media_zoom = self._span_has_non_text_media(span) and not any(
                c.kind == "derived_view" for c in active_claims
            )
            if needs_media_zoom or not cand.summary.strip():
                targets.append(cand.span_id)
            if len(targets) >= max_spans:
                break
        return tuple(targets)

    def _collect_grounded_claims(
        self, hits: Sequence[RecallHit]
    ) -> tuple[list[RecallHit], dict[str, tuple[ClaimView, ...]]]:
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
        return grounded_hits, claims_by_span

    def _redact_recall_hits_for_remote(
        self,
        hits: tuple[RecallHit, ...],
        claims_by_span: Mapping[str, tuple[ClaimView, ...]],
        *,
        preserve_coreference: bool = True,
    ) -> tuple[RecallHit, ...]:
        pseudonym_map: dict[str, str] | None = {} if preserve_coreference else None
        redacted: list[RecallHit] = []
        for hit in hits:
            span_claims = claims_by_span.get(hit.span_id, ())
            has_bio, aliases = _collect_span_biometric_context(
                self._claim_graph, hit.span_id, span_claims
            )
            if not has_bio:
                redacted.append(hit)
                continue
            non_bio_claims = tuple(c for c in span_claims if not _is_biometric_claim(c))
            base_summary = _summarize_claims(non_bio_claims) or hit.summary
            clean_summary = _redact_biometric_text(
                base_summary, aliases, pseudonym_map=pseudonym_map
            )
            redacted.append(replace(hit, summary=clean_summary))
        return tuple(redacted)

    def _generate_answer(
        self,
        question: str,
        final_hits: tuple[RecallHit, ...],
        claims_by_span: Mapping[str, tuple[ClaimView, ...]],
        answer_fn: Callable[[str, tuple[RecallHit, ...]], str] | None,
    ) -> tuple[str, bool]:
        effective_answer_fn = answer_fn if answer_fn is not None else self._answer_fn
        if effective_answer_fn is not None:
            raw = effective_answer_fn(question, final_hits)
            abstained = bool(getattr(raw, "abstained", False))
            raw_ans = getattr(raw, "answer", raw)
            return (raw_ans.strip() if isinstance(raw_ans, str) else ""), abstained
        gen_plugins = self._plugin_runtime.plugins_by_role("generation")
        if gen_plugins:
            pid = gen_plugins[0].plugin_id
            gen_plugin = self._plugin_runtime.get_plugin(pid)
            gen_hits = (
                self._redact_recall_hits_for_remote(final_hits, claims_by_span)
                if self._redact_biometrics_for_remote and _looks_remote_backend(gen_plugin)
                else final_hits
            )
            ok, gen_out, _res = self._plugin_runtime.invoke_generation(
                pid,
                question,
                gen_hits,
            )
            if ok and gen_out is not None:
                abstained = bool(getattr(gen_out, "abstained", False))
                raw_ans = getattr(gen_out, "answer", gen_out)
                return (raw_ans.strip() if isinstance(raw_ans, str) else ""), abstained
        synthesized = _synthesize_grounded_answer(final_hits, claims_by_span)
        return synthesized, not bool(synthesized)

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
        telemetry = self.last_search_telemetry
        epistemic_decision: Literal["answer", "disambiguate", "abstain"] = (
            "abstain" if telemetry is None else telemetry.epistemic_decision
        )
        if not hits:
            return {
                "abstained": True,
                "answer": "",
                "hits": (),
                "epistemic_decision": "abstain",
                "contested_claims": (),
            }
        grounded_hits, claims_by_span = self._collect_grounded_claims(hits)
        contested_claims = tuple(
            claim
            for hit in grounded_hits
            for claim in self._claim_graph.query_claims(subject_id=hit.span_id, status="contested")
        )
        if not grounded_hits:
            return {
                "abstained": True,
                "answer": "",
                "hits": (),
                "epistemic_decision": "abstain",
                "contested_claims": contested_claims,
            }
        final_hits = tuple(grounded_hits)
        if contested_claims:
            epistemic_decision = "disambiguate"
        answer_text, model_abstained = self._generate_answer(
            clean_question, final_hits, claims_by_span, answer_fn
        )
        if model_abstained:
            return {
                "abstained": True,
                "answer": answer_text,
                "hits": final_hits,
                "epistemic_decision": "abstain",
                "contested_claims": contested_claims,
            }
        if not answer_text:
            return {
                "abstained": True,
                "answer": "",
                "hits": (),
                "epistemic_decision": "abstain",
                "contested_claims": contested_claims,
            }
        return {
            "abstained": False,
            "answer": answer_text,
            "hits": final_hits,
            "epistemic_decision": epistemic_decision,
            "contested_claims": contested_claims,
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
        if (
            (self._zvec_index is not None or self._latent_cause is not None)
            and self._embed_fn is not None
            and query.text.strip()
        ):
            raw = self._embed_fn(query.text)
            if raw:
                return _validate_embedding(raw, "embed_fn output")
        return None

    def _merge_dense_hits(
        self,
        candidates: dict[str, _MergedCandidate],
        query: AssociativeQuery,
        effective_embedding: tuple[float, ...],
        recall_limit: int,
    ) -> None:
        dense_hits = self._search_dense(effective_embedding, limit=recall_limit)
        structured = _has_structured_filters(query)
        for dense_hit in dense_hits:
            span_id = self._resolve_dense_span_id(dense_hit.id, candidates)
            if span_id is None:
                continue
            score = max(0.0, float(dense_hit.relevance))
            if score <= 0.0:
                continue
            existing = candidates.get(span_id)
            if existing is not None:
                existing.dense_score = max(existing.dense_score, score)
                existing.matched_axes = _merge_axes(existing.matched_axes, "semantic")
            elif not structured:
                dense_candidate = self._build_dense_candidate(span_id, score)
                if dense_candidate is not None:
                    candidates[span_id] = dense_candidate

    def _gather_candidates(
        self,
        query: AssociativeQuery,
        *,
        effective_embedding: tuple[float, ...] | None,
        recall_limit: int,
        retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
    ) -> dict[str, _MergedCandidate]:
        candidates: dict[str, _MergedCandidate] = {}
        if retrieval_mode is not RetrievalMode.DENSE or _has_structured_filters(query):
            graph_hits = self._claim_graph.recall(replace(query, limit=recall_limit))
            for hit in graph_hits:
                candidates[hit.span_id] = _MergedCandidate(
                    span_id=hit.span_id,
                    graph_score=hit.score,
                    matched_axes=hit.matched_axes,
                    evidence_refs=hit.evidence_refs,
                    summary=hit.summary,
                )

        dense_active = (
            retrieval_mode is not RetrievalMode.LEXICAL
            and (self._zvec_index is not None or self._latent_cause is not None)
            and effective_embedding is not None
        )
        if dense_active and effective_embedding is not None:
            self._merge_dense_hits(candidates, query, effective_embedding, recall_limit)

        hybrid_dense = retrieval_mode is RetrievalMode.HYBRID and dense_active
        for span_id, cand in candidates.items():
            cand.hybrid_dense_active = hybrid_dense
            snap = self._salience.get_salience(span_id)
            cand.salience = 0.0 if snap is None else snap.salience
        return candidates

    @staticmethod
    def _prepare_candidates(
        query: AssociativeQuery,
        candidates: dict[str, _MergedCandidate],
        *,
        candidate_filter: Callable[[RecallHit], bool] | None,
        summary_resolver: Callable[[str], str | None] | None,
        minimum_relevance: float,
    ) -> dict[str, _MergedCandidate]:
        if candidate_filter is not None:
            candidates = {
                sid: cand
                for sid, cand in candidates.items()
                if candidate_filter(
                    RecallHit(
                        span_id=cand.span_id,
                        score=cand.base_score,
                        matched_axes=cand.matched_axes,
                        evidence_refs=cand.evidence_refs,
                        summary=cand.summary,
                    )
                )
            }
        if summary_resolver is not None:
            for cand in candidates.values():
                resolved_summary = summary_resolver(cand.span_id)
                if resolved_summary is not None:
                    cand.summary = resolved_summary
        query_tokens = frozenset(tokenize_unicode_text(query.text))
        if query_tokens:
            for cand in candidates.values():
                if cand.graph_score > 0.0 and cand.summary:
                    cand.full_lexical_match = query_tokens.issubset(
                        frozenset(tokenize_unicode_text(cand.summary))
                    )
        if minimum_relevance <= 0.0:
            return candidates
        return {
            sid: cand
            for sid, cand in candidates.items()
            if max(cand.base_score, cand.graph_score if cand.dense_score <= 0.0 else 0.0)
            >= minimum_relevance
        }

    def _linearize_hits(self, hits: tuple[RecallHit, ...]) -> tuple[RecallHit, ...]:
        assert self._latent_cause is not None
        if len(hits) <= 1:
            return hits
        hit_by_span = {hit.span_id: hit for hit in hits}
        reinstated: list[ReinstatedItem] = []
        cause_scores: dict[int, float] = {}
        for hit in hits:
            cause_id = self._latent_cause.span_cause_of(hit.span_id)
            resolved_cid = -1 if cause_id is None else cause_id
            span = self._evidence_axis.get_span(hit.span_id)
            occurred_at_ns = span.wall_start_ns if span is not None else 0
            reinstated.append(
                ReinstatedItem(
                    item_id=hit.span_id,
                    cause_id=resolved_cid,
                    score=hit.score,
                    occurred_at_ns=occurred_at_ns,
                )
            )
            cause_scores[resolved_cid] = max(cause_scores.get(resolved_cid, 0.0), hit.score)
        # Boost cause affinity along forward BLCI-CMR transitions from the peak cause.
        if cause_scores:
            anchor_cid = max(cause_scores, key=lambda cid: cause_scores[cid])
            if anchor_cid >= 0:
                for cid in list(cause_scores):
                    if cid >= 0 and cid != anchor_cid:
                        aff = self._latent_cause.transition_affinity(anchor_cid, cid)
                        if aff > 0.0:
                            cause_scores[cid] += 0.12 * aff
        ordered = linearize_by_cause_threads(reinstated, cause_scores=cause_scores)
        return tuple(hit_by_span[item.item_id] for item in ordered)

    def _search_dense(
        self,
        embedding: Sequence[float],
        *,
        limit: int,
    ) -> tuple[IndexHit, ...]:
        merged: dict[str, IndexHit] = {}
        if self._latent_cause is not None:
            page_budget = (
                self._latent_cause_page_budget
                if self._latent_cause_page_budget is not None
                else max(limit * 2, 64)
            )
            reinstatement = self._latent_cause.reinstate(
                embedding,
                page_budget=page_budget,
                limit=limit,
                thread_chronologically=False,
            )
            for item in reinstatement.items:
                merged[item.item_id] = IndexHit(
                    id=item.item_id,
                    relevance=max(0.0, min(1.0, item.score)),
                    confidence=max(0.0, min(1.0, 0.5 * (1.0 + item.score))),
                )
        if self._zvec_index is not None:
            try:
                zvec_hits = self._zvec_index.search(
                    embedding,
                    limit=limit,
                    space_id=self._space_id,
                )
            except ValueError as error:
                raise ValidationError(str(error)) from error
            for zhit in zvec_hits:
                prev = merged.get(zhit.id)
                if prev is None or zhit.relevance > prev.relevance:
                    merged[zhit.id] = zhit
        ordered = sorted(merged.values(), key=lambda h: (-h.relevance, h.id))
        return tuple(ordered[:limit])

    def _resolve_dense_span_id(
        self,
        doc_id: str,
        candidates: Mapping[str, _MergedCandidate],
    ) -> str | None:
        if doc_id in candidates:
            return doc_id
        if self._evidence_axis.get_span(doc_id) is not None:
            return doc_id
        if ":dv:" in doc_id:
            prefix = doc_id.split(":dv:", 1)[0]
            if prefix in candidates or self._evidence_axis.get_span(prefix) is not None:
                return prefix
        if ":" in doc_id:
            for prefix in (doc_id.rsplit(":", 1)[0], doc_id.split(":", 1)[0]):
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

    def _merge_expanded_candidates(
        self,
        candidates: dict[str, _MergedCandidate],
        expanded: Mapping[str, _MergedCandidate],
        *,
        candidate_filter: Callable[[RecallHit], bool] | None,
        summary_resolver: Callable[[str], str | None] | None,
    ) -> None:
        for sid, cand in expanded.items():
            if sid in candidates:
                continue
            if candidate_filter is not None:
                probe = RecallHit(
                    span_id=cand.span_id,
                    score=cand.base_score,
                    matched_axes=cand.matched_axes,
                    evidence_refs=cand.evidence_refs,
                    summary=cand.summary,
                )
                if not candidate_filter(probe):
                    continue
            if summary_resolver is not None:
                resolved_summary = summary_resolver(cand.span_id)
                if resolved_summary is not None:
                    cand.summary = resolved_summary
            candidates[sid] = cand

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
        candidate_filter: Callable[[RecallHit], bool] | None = None,
        summary_resolver: Callable[[str], str | None] | None = None,
        raise_reranker_errors: bool = False,
        rerank_span_factory: Callable[[int], AbstractContextManager[object]] | None = None,
        retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
    ) -> list[_MergedCandidate]:
        current_order = ordered
        for pid in policy_ids:
            manifest = manifests.get(pid)
            tier: TriggerTier = (
                _select_policy_tier(manifest) if manifest is not None else "lazy_read_time"
            )
            context = _build_read_context(query, current_order)
            span_ctx: AbstractContextManager[object] = nullcontext()
            if pid == "sensemem.model.reranker" and rerank_span_factory is not None:
                batch_count = sum(1 for cand in current_order if cand.summary.strip())
                if batch_count > 1 and query.text.strip():
                    span_ctx = rerank_span_factory(batch_count)
            with span_ctx:
                ok, proposal, res = self._plugin_runtime.invoke_read_policy(pid, context, tier=tier)
            if not ok or proposal is None:
                if (
                    raise_reranker_errors
                    and pid == "sensemem.model.reranker"
                    and res.error_code in {"execution_failed", "invalid_output", "timeout"}
                ):
                    detail = res.error_detail or ""
                    reason = (
                        "response_invalid"
                        if "returned invalid scores" in detail
                        else "model_failed"
                    )
                    msg = (
                        "reranking model returned invalid scores"
                        if reason == "response_invalid"
                        else "reranking model failed"
                    )
                    raise ModelError(msg, reason=reason, stage="reranking")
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
                    retrieval_mode=retrieval_mode,
                )
                self._merge_expanded_candidates(
                    candidates,
                    expanded,
                    candidate_filter=candidate_filter,
                    summary_resolver=summary_resolver,
                )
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
