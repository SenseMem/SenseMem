"""ClaimGraph kernel plane: append-only beliefs, M3 BFS rollback, and M4_no_spread recall."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

from sensemem._validation import non_negative_int, nonempty_text, optional_text
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store._codec import recall_fold
from sensemem.infrastructure.local.store.claim_graph import (
    STATUS_RANK,
    ClaimGraphStore,
    PendingClaim,
    StoredClaimView,
    tokenize_unicode_text,
)
from sensemem.plugin_abi import (
    AssociativeQuery,
    ClaimDraft,
    ClaimStatus,
    ClaimView,
    ConflictPolicy,
    ConflictPolicyTier,
    RecallHit,
    ReduceStats,
    RevocationReport,
    TemporalQueryMode,
    json_ready_value,
)

_IDENTITY_PREDICATES = frozenset({"same_as", "observed_as"})
_CANDIDATE_IDENTITY_PREDICATES = frozenset({"candidate_link", "candidate_same_as"})
_LABEL_PREDICATES = frozenset({"label", "name"})
_PLACE_PREDICATES = frozenset({"place", "context.place", "at_place", "location"})
_TRAJECTORY_PREDICATES = frozenset({"trajectory", "context.trajectory", "transition", "route"})
_ACTIVITY_PREDICATES = frozenset({"activity", "context.activity", "action"})
_COPRESENCE_PREDICATES = frozenset(
    {"copresence", "co_presence", "context.copresence", "co_present", "entities"}
)
_IDENTITY_TARGET_KEYS = (
    "same_as",
    "target_id",
    "entity_id",
    "target",
    "object_id",
    "id",
    "alias",
    "value",
)
_AXIS_WEIGHTS: dict[str, float] = {
    "semantic": 1.0,
    "temporal": 0.5,
    "spatiotemporal": 1.0,
    "entity": 1.0,
}
_AXIS_ORDER = ("semantic", "temporal", "spatiotemporal", "entity")


@dataclass(slots=True)
class _SpanProfile:
    """Aggregated active-claim evidence for one span during M4_no_spread recall."""

    span_id: str
    places: set[str] = field(default_factory=set)
    trajectories: set[tuple[str, str]] = field(default_factory=set)
    activities: set[str] = field(default_factory=set)
    co_present: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)
    intervals: list[tuple[int, int | None]] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    evidence_refs: set[str] = field(default_factory=set)
    summary_parts: list[str] = field(default_factory=list)


def _is_candidate_identity_claim(kind: str, predicate: str) -> bool:
    return kind in _CANDIDATE_IDENTITY_PREDICATES or predicate in _CANDIDATE_IDENTITY_PREDICATES


def _is_identity_claim(kind: str, predicate: str) -> bool:
    if _is_candidate_identity_claim(kind, predicate):
        return False
    return predicate in _IDENTITY_PREDICATES


def _is_atomic_identity_claim(kind: str, predicate: str) -> bool:
    if _is_candidate_identity_claim(kind, predicate) or _is_identity_claim(kind, predicate):
        return False
    return kind == "identity_binding"


def _is_label_claim(kind: str, predicate: str) -> bool:
    return kind == "entity_label" or predicate in _LABEL_PREDICATES


def _canonical_object_key(value: object) -> str:
    return json.dumps(
        json_ready_value(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _extract_string_field(value: object, keys: tuple[str, ...]) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    if isinstance(value, Mapping):
        for key in keys:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return None


def _extract_string_list(value: object, keys: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(value, str):
        stripped = value.strip()
        return (stripped,) if stripped else ()
    if isinstance(value, list | tuple):
        return tuple(item.strip() for item in value if isinstance(item, str) and item.strip())
    if isinstance(value, Mapping):
        found: list[str] = []
        for key in keys:
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                found.append(item.strip())
            elif isinstance(item, list | tuple):
                found.extend(x.strip() for x in item if isinstance(x, str) and x.strip())
        return tuple(dict.fromkeys(found))
    return ()


def _extract_identity_target(value: object) -> str | None:
    return _extract_string_field(value, _IDENTITY_TARGET_KEYS)


def _extract_label(value: object) -> str | None:
    return _extract_string_field(value, ("name", "label", "value"))


def _extract_trajectory(value: object) -> tuple[str, str] | None:
    if isinstance(value, list | tuple) and len(value) == 2:
        start, end = value[0], value[1]
        if isinstance(start, str) and isinstance(end, str) and start.strip() and end.strip():
            return (start.strip(), end.strip())
        return None
    if isinstance(value, Mapping):
        start_val = _extract_string_field(value, ("from", "from_place", "origin", "start"))
        end_val = _extract_string_field(value, ("to", "to_place", "destination", "end"))
        if start_val is not None and end_val is not None:
            return (start_val, end_val)
    return None


def _make_claim_id(
    *,
    epoch: int,
    index: int,
    plugin_id: str,
    plugin_version: str,
    draft: ClaimDraft,
    known_at_ns: int,
) -> str:
    payload = "|".join(
        (
            str(epoch),
            str(index),
            plugin_id,
            plugin_version,
            draft.kind,
            draft.subject_id,
            draft.predicate,
            _canonical_object_key(draft.object_value),
            str(known_at_ns),
            ",".join(draft.evidence_refs),
        )
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"clm_{digest}"


_CONSERVATIVE_IDENTITY_KINDS = frozenset({"entity_label", "identity_binding"})
_CONSERVATIVE_IDENTITY_PREDICATES = frozenset(
    {"label", "name", "same_as", "observed_as", "identity_binding"}
)
_BOUNDED_EPISODE_KINDS = frozenset({"feeling", "affect", "emotion", "episode_state"})
_BOUNDED_EPISODE_PREDICATES = frozenset(
    {"feeling", "mood", "emotion", "affect", "experienced", "emotional_state"}
)
_EVOLVABLE_SINGLE_KINDS = frozenset({"fact", "state", "skill_plan"})
_EVOLVABLE_SINGLE_PREDICATES = frozenset(
    {
        "lives_in",
        "location",
        "meeting_room",
        "crystallized_mapping",
        "current_place",
        "status",
        "schedule",
        "plan_date",
    }
)
_MULTI_VALUED_PREDICATES = frozenset({"felt", "preference"})
_TEMPORAL_SUPERSEDE_REASONS = frozenset(
    {"temporal_supersede", "temporal_superseded_on_arrival", "dependent:temporal_supersede"}
)
_TEMPORAL_DECAY_HALF_LIFE_NS = 86_400_000_000_000.0  # 1 day smooth proximity half-life


def classify_conflict_policy(kind: str, predicate: str) -> ConflictPolicyTier:
    """Classify a claim `(kind, predicate)` into its bitemporal conflict convergence tier."""
    norm_kind = kind.strip().casefold()
    norm_pred = predicate.strip().casefold()
    if norm_kind in _CONSERVATIVE_IDENTITY_KINDS or norm_pred in _CONSERVATIVE_IDENTITY_PREDICATES:
        return "conservative_identity"
    if norm_kind in _BOUNDED_EPISODE_KINDS or norm_pred in _BOUNDED_EPISODE_PREDICATES:
        return "bounded_episode"
    if norm_kind in _MULTI_VALUED_PREDICATES or norm_pred in _MULTI_VALUED_PREDICATES:
        return "multi_valued"
    if (
        norm_kind in _EVOLVABLE_SINGLE_KINDS
        or norm_pred in _EVOLVABLE_SINGLE_PREDICATES
        or norm_pred.startswith("current_")
    ):
        return "evolvable_single"
    return "multi_valued"


def _reduction_sort_key(claim: ClaimView) -> tuple[int, float, int, str]:
    return (STATUS_RANK[claim.status], -claim.confidence, -claim.known_at_ns, claim.claim_id)


def _evolvable_reduction_sort_key(claim: ClaimView) -> tuple[int, int, int, float, str]:
    return (
        STATUS_RANK[claim.status],
        -claim.valid_from_ns,
        -claim.known_at_ns,
        -claim.confidence,
        claim.claim_id,
    )


def _semantic_label_key(value: object) -> str:
    label = _extract_label(value)
    if label is not None:
        return f"label:{recall_fold(label)}"
    return f"json:{_canonical_object_key(value)}"


def _identity_target_key(value: object) -> str:
    target = _extract_identity_target(value)
    if target is not None:
        return f"target:{target}"
    return f"json:{_canonical_object_key(value)}"


_TRUSTED_SYSTEM_PLUGIN_PREFIXES = ("sensemem.sdk.", "sensemem.system.")


def combine_log_odds(confidences: Sequence[float]) -> float:
    """Combine independent evidence probabilities via additive Bayesian log-odds."""
    if not confidences:
        return 0.0
    total_log_odds = 0.0
    for raw in confidences:
        p = max(1e-4, min(1.0 - 1e-4, float(raw)))
        total_log_odds += math.log(p / (1.0 - p))
    if total_log_odds >= 30.0:
        return 1.0 - 1e-4
    if total_log_odds <= -30.0:
        return 1e-4
    return 1.0 / (1.0 + math.exp(-total_log_odds))


def _can_overwrite_plugin(incoming_plugin_id: str, existing_plugin_id: str) -> bool:
    if incoming_plugin_id == existing_plugin_id:
        return True
    return incoming_plugin_id.startswith(_TRUSTED_SYSTEM_PLUGIN_PREFIXES)


def _is_superseded_by_any(
    *,
    obj_key: str,
    recency: tuple[int, int],
    incoming_items: Sequence[PendingClaim],
    pending_obj_keys: Mapping[str, str],
    existing_plugin_id: str | None = None,
) -> bool:
    return any(
        item.status == "active"
        and pending_obj_keys[item.claim_id] != obj_key
        and (item.valid_from_ns, item.known_at_ns) > recency
        and (
            existing_plugin_id is None or _can_overwrite_plugin(item.plugin_id, existing_plugin_id)
        )
        for item in incoming_items
    )


def _is_superseded_by_existing(
    *,
    item: PendingClaim,
    obj_key: str,
    existing_active: Sequence[ClaimView],
) -> bool:
    item_recency = (item.valid_from_ns, item.known_at_ns)
    item_trusted = item.plugin_id.startswith(_TRUSTED_SYSTEM_PLUGIN_PREFIXES)
    return any(
        _canonical_object_key(existing.object_value) != obj_key
        and (existing.valid_from_ns, existing.known_at_ns) > item_recency
        and (
            not item_trusted
            or existing.plugin_id.startswith(_TRUSTED_SYSTEM_PLUGIN_PREFIXES)
            or existing.plugin_id == item.plugin_id
        )
        for existing in existing_active
    )


def _mark_arrival_superseded_evolvable(
    *,
    pending: Sequence[PendingClaim],
    pending_obj_keys: Mapping[str, str],
    existing_active_by_key: Mapping[tuple[str, str], Sequence[ClaimView]],
    classifier: Callable[[str, str], ConflictPolicyTier] = classify_conflict_policy,
) -> tuple[list[PendingClaim], list[str]]:
    updated: list[PendingClaim] = []
    arrival_retracted_ids: list[str] = []
    for item in pending:
        if classifier(item.kind, item.predicate) == "evolvable_single":
            existing_active = existing_active_by_key.get((item.subject_id, item.predicate), ())
            if _is_superseded_by_existing(
                item=item,
                obj_key=pending_obj_keys[item.claim_id],
                existing_active=existing_active,
            ):
                updated.append(
                    replace(
                        item,
                        status="retracted",
                        status_reason="temporal_superseded_on_arrival",
                    )
                )
                arrival_retracted_ids.append(item.claim_id)
                continue
        updated.append(item)
    return updated, arrival_retracted_ids


def _find_superseded_evolvable_claims(
    *,
    pending: Sequence[PendingClaim],
    pending_obj_keys: Mapping[str, str],
    existing_active_by_key: Mapping[tuple[str, str], Sequence[ClaimView]],
    classifier: Callable[[str, str], ConflictPolicyTier] = classify_conflict_policy,
) -> tuple[dict[str, ClaimView], set[str]]:
    by_key: dict[tuple[str, str], list[PendingClaim]] = {}
    for item in pending:
        if item.status == "active" and classifier(item.kind, item.predicate) == "evolvable_single":
            by_key.setdefault((item.subject_id, item.predicate), []).append(item)

    superseded_existing: dict[str, ClaimView] = {}
    superseded_pending_ids: set[str] = set()
    for key, incoming_items in by_key.items():
        for existing in existing_active_by_key.get(key, ()):
            if _is_superseded_by_any(
                obj_key=_canonical_object_key(existing.object_value),
                recency=(existing.valid_from_ns, existing.known_at_ns),
                incoming_items=incoming_items,
                pending_obj_keys=pending_obj_keys,
                existing_plugin_id=existing.plugin_id,
            ):
                superseded_existing[existing.claim_id] = existing
        if len(incoming_items) > 1:
            for candidate in incoming_items:
                if _is_superseded_by_any(
                    obj_key=pending_obj_keys[candidate.claim_id],
                    recency=(candidate.valid_from_ns, candidate.known_at_ns),
                    incoming_items=incoming_items,
                    pending_obj_keys=pending_obj_keys,
                ):
                    superseded_pending_ids.add(candidate.claim_id)
    return superseded_existing, superseded_pending_ids


def _union_find_components(
    nodes: set[str],
    edges: Sequence[tuple[str, str]],
) -> list[list[str]]:
    parent: dict[str, str] = {node: node for node in nodes}

    def find(item: str) -> str:
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            nxt = parent[item]
            parent[item] = root
            item = nxt
        return root

    for left, right in edges:
        if left == right:
            continue
        parent.setdefault(left, left)
        parent.setdefault(right, right)
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            if root_l < root_r:
                parent[root_r] = root_l
            else:
                parent[root_l] = root_r

    grouped: dict[str, list[str]] = {}
    for node in parent:
        grouped.setdefault(find(node), []).append(node)
    return [sorted(members) for members in grouped.values()]


@dataclass(frozen=True, slots=True, kw_only=True)
class _IdentityCluster:
    """Internal typed representation of one active identity connected component."""

    cluster_id: str
    members: tuple[str, ...]
    label: str | None
    status: str
    claim_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "cluster_id": self.cluster_id,
            "members": list(self.members),
            "label": self.label,
            "status": self.status,
            "claim_ids": list(self.claim_ids),
        }


def _build_cluster(
    members: list[str],
    claim_ids: Sequence[str],
    label_claims: Sequence[ClaimView],
) -> _IdentityCluster:
    by_label: dict[str, list[float]] = {}
    for claim in label_claims:
        label = _extract_label(claim.object_value)
        if label is not None:
            by_label.setdefault(label, []).append(claim.confidence)
    votes = {label: combine_log_odds(confs) for label, confs in by_label.items()}
    ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    top_label: str | None = ranked[0][0] if ranked else None
    status = "unlabeled"
    if ranked:
        status = "pending_confirmation" if len(ranked) > 1 else "resolved"
    return _IdentityCluster(
        cluster_id=members[0],
        members=tuple(members),
        label=top_label,
        status=status,
        claim_ids=tuple(sorted(claim_ids)),
    )


def _tokenize(text: str) -> frozenset[str]:
    return frozenset(tokenize_unicode_text(text))


def _extract_text_fragments(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        parts: list[str] = []
        for item in value.values():
            parts.extend(_extract_text_fragments(item))
        return parts
    if isinstance(value, list | tuple):
        parts = []
        for item in value:
            parts.extend(_extract_text_fragments(item))
        return parts
    return []


def _extract_ref_span_id(ref: str, known_spans: set[str]) -> str | None:
    if ref.startswith("span:"):
        return ref[5:]
    if ":" in ref:
        prefix = ref.split(":", 1)[0]
        if prefix in known_spans or prefix.startswith("span"):
            return prefix
    if ref in known_spans or ref.startswith("span"):
        return ref
    return None


def _claim_span_ids(claim: ClaimView, known_spans: set[str]) -> tuple[str, ...]:
    found: list[str] = []
    for ref in claim.evidence_refs:
        span_id = _extract_ref_span_id(ref, known_spans)
        if span_id is not None and span_id not in found:
            found.append(span_id)
    if found:
        return tuple(found)
    if claim.kind == "context_primitive" or claim.subject_id in known_spans:
        return (claim.subject_id,)
    if claim.evidence_refs:
        first_ref = claim.evidence_refs[0]
        return (first_ref.split(":", 1)[0] if ":" in first_ref else first_ref,)
    return (claim.subject_id,)


def _accumulate_context_fields(profile: _SpanProfile, claim: ClaimView) -> None:
    pred = claim.predicate.strip().casefold()
    if pred in _PLACE_PREDICATES:
        place = _extract_string_field(
            claim.object_value, ("place", "label", "name", "value", "location", "id")
        )
        if place is not None:
            profile.places.add(recall_fold(place))
            profile.summary_parts.append(f"place={place}")
    elif pred in _TRAJECTORY_PREDICATES:
        traj = _extract_trajectory(claim.object_value)
        if traj is not None:
            profile.trajectories.add((recall_fold(traj[0]), recall_fold(traj[1])))
            profile.places.add(recall_fold(traj[1]))
            profile.summary_parts.append(f"trajectory={traj[0]}->{traj[1]}")
    elif pred in _ACTIVITY_PREDICATES:
        activity = _extract_string_field(
            claim.object_value, ("activity", "label", "name", "value", "kind")
        )
        if activity is not None:
            profile.activities.add(recall_fold(activity))
            profile.summary_parts.append(f"activity={activity}")
    elif pred in _COPRESENCE_PREDICATES:
        members = _extract_string_list(
            claim.object_value,
            ("entities", "entity_ids", "members", "people", "co_present", "participants", "entity"),
        )
        for member in members:
            folded = recall_fold(member)
            profile.co_present.add(folded)
            profile.entities.add(folded)
        if members:
            profile.summary_parts.append(f"co_presence={','.join(members)}")


def _accumulate_entity_fields(profile: _SpanProfile, claim: ClaimView) -> None:
    if claim.subject_id != profile.span_id and claim.kind != "context_primitive":
        profile.entities.add(recall_fold(claim.subject_id))
    if _is_identity_claim(claim.kind, claim.predicate):
        target = _extract_identity_target(claim.object_value)
        if target is not None:
            profile.entities.add(recall_fold(target))
    elif _is_atomic_identity_claim(claim.kind, claim.predicate) or (
        claim.kind in ("observation", "state", "relation")
        and not _is_candidate_identity_claim(claim.kind, claim.predicate)
    ):
        entity = _extract_string_field(claim.object_value, ("entity_id", "entity", "person"))
        if entity is not None:
            profile.entities.add(recall_fold(entity))


def _accumulate_claim_into_profile(profile: _SpanProfile, claim: ClaimView) -> None:
    profile.intervals.append((claim.valid_from_ns, claim.valid_until_ns))
    profile.evidence_refs.update(claim.evidence_refs)
    if claim.kind == "memory_record" and isinstance(claim.object_value, Mapping):
        for key in ("content", "text", "summary"):
            raw = claim.object_value.get(key)
            if isinstance(raw, str) and raw.strip():
                clean = raw.strip()
                profile.tokens.update(_tokenize(clean))
                profile.summary_parts.append(clean)
                break
        _accumulate_context_fields(profile, claim)
        _accumulate_entity_fields(profile, claim)
        return
    if claim.kind != "context_primitive":
        profile.tokens.update(_tokenize(claim.subject_id))
    profile.tokens.update(_tokenize(claim.predicate))
    for fragment in _extract_text_fragments(claim.object_value):
        profile.tokens.update(_tokenize(fragment))
        if claim.kind != "context_primitive" and fragment.strip():
            profile.summary_parts.append(fragment.strip())
    _accumulate_context_fields(profile, claim)
    _accumulate_entity_fields(profile, claim)


def _cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    if norm_l <= 0.0 or norm_r <= 0.0:
        return 0.0
    return max(0.0, dot / (norm_l * norm_r))


def _score_semantic(
    query: AssociativeQuery,
    query_tokens: frozenset[str],
    profile: _SpanProfile,
    span_embedding: tuple[float, ...] | None,
    *,
    fts_score: float = 0.0,
    max_fts_score: float = 0.0,
) -> float | None:
    has_text = bool(query_tokens) or fts_score > 0.0
    has_emb = query.embedding is not None
    if not has_text and not has_emb:
        return None
    parts: list[float] = []
    if has_text:
        token_score = (
            len(query_tokens & profile.tokens) / len(query_tokens) if query_tokens else 0.0
        )
        if fts_score > 0.0 and max_fts_score > 0.0:
            parts.append(max(fts_score / max_fts_score, token_score))
        else:
            parts.append(token_score)
    if has_emb and query.embedding is not None:
        if span_embedding is not None:
            parts.append(_cosine_similarity(query.embedding, span_embedding))
        elif not has_text:
            parts.append(0.0)
    return sum(parts) / len(parts) if parts else 0.0


def _interval_overlaps(
    c_start: int,
    c_end: int | None,
    q_start: int | None,
    q_end: int | None,
) -> bool:
    after_start = q_start is None or c_end is None or c_end >= q_start
    before_end = q_end is None or c_start <= q_end
    return after_start and before_end


def _interval_gap_ns(
    c_start: int, c_end: int | None, q_start: int | None, q_end: int | None
) -> float:
    if q_start is not None and c_end is not None and c_end < q_start:
        return float(q_start - c_end)
    if q_end is not None and c_start > q_end:
        return float(c_start - q_end)
    return float("inf")


def _score_temporal(query: AssociativeQuery, profile: _SpanProfile) -> float | None:
    is_as_of = query.temporal_mode == "as_of_valid" and query.valid_at_ns is not None
    q_start = query.valid_at_ns if is_as_of else query.mono_from_ns
    q_end = query.valid_at_ns if is_as_of else query.mono_until_ns
    if q_start is None and q_end is None:
        return None
    if any(_interval_overlaps(cs, ce, q_start, q_end) for cs, ce in profile.intervals):
        return 1.0
    if query.temporal_mode == "current":
        return 0.0
    best = max(
        (
            0.5 ** (gap / _TEMPORAL_DECAY_HALF_LIFE_NS)
            for cs, ce in profile.intervals
            if math.isfinite(gap := _interval_gap_ns(cs, ce, q_start, q_end))
        ),
        default=0.0,
    )
    return best if best >= 0.05 else 0.0


def _score_spatiotemporal(query: AssociativeQuery, profile: _SpanProfile) -> float | None:
    cues: list[float] = []
    if query.place is not None:
        cues.append(1.0 if recall_fold(query.place) in profile.places else 0.0)
    if query.trajectory is not None:
        pair = (recall_fold(query.trajectory[0]), recall_fold(query.trajectory[1]))
        cues.append(1.0 if pair in profile.trajectories else 0.0)
    if query.activity is not None:
        cues.append(1.0 if recall_fold(query.activity) in profile.activities else 0.0)
    if not cues:
        return None
    return sum(cues) / len(cues)


def _score_entity(
    query: AssociativeQuery,
    profile: _SpanProfile,
    expanded_entities: Mapping[str, frozenset[str]],
) -> float | None:
    if not query.entity_ids and not query.co_present_entities:
        return None
    sub_scores: list[float] = []
    if query.entity_ids:
        matched = sum(
            1 for entity in query.entity_ids if bool(expanded_entities[entity] & profile.entities)
        )
        sub_scores.append(matched / len(query.entity_ids))
    if query.co_present_entities:
        present = profile.co_present | profile.entities
        matched_co = sum(
            1 for entity in query.co_present_entities if bool(expanded_entities[entity] & present)
        )
        sub_scores.append(matched_co / len(query.co_present_entities))
    return sum(sub_scores) / len(sub_scores)


def _has_non_text_cues(query: AssociativeQuery) -> bool:
    return bool(
        query.embedding is not None
        or query.mono_from_ns is not None
        or query.mono_until_ns is not None
        or query.place is not None
        or query.trajectory is not None
        or query.activity is not None
        or query.co_present_entities
        or query.entity_ids
    )


def _score_span_profile(
    query: AssociativeQuery,
    query_tokens: frozenset[str],
    profile: _SpanProfile,
    *,
    span_embedding: tuple[float, ...] | None,
    span_text: str | None,
    expanded_entities: Mapping[str, frozenset[str]],
    fts_score: float = 0.0,
    max_fts_score: float = 0.0,
) -> RecallHit | None:
    axis_scores: dict[str, float] = {}
    sem = _score_semantic(
        query,
        query_tokens,
        profile,
        span_embedding,
        fts_score=fts_score,
        max_fts_score=max_fts_score,
    )
    if sem is not None:
        axis_scores["semantic"] = sem
    temp = _score_temporal(query, profile)
    if temp is not None:
        axis_scores["temporal"] = temp
    spat = _score_spatiotemporal(query, profile)
    if spat is not None:
        axis_scores["spatiotemporal"] = spat
    ent = _score_entity(query, profile, expanded_entities)
    if ent is not None:
        axis_scores["entity"] = ent

    total_weight = sum(_AXIS_WEIGHTS[axis] for axis in axis_scores)
    if total_weight <= 0.0:
        return None
    score = sum(_AXIS_WEIGHTS[axis] * val for axis, val in axis_scores.items()) / total_weight
    matched_axes = tuple(axis for axis in _AXIS_ORDER if axis_scores.get(axis, 0.0) > 0.0)
    if score <= 0.0 or not matched_axes:
        return None
    refs = tuple(sorted(profile.evidence_refs)) if profile.evidence_refs else (profile.span_id,)
    summary = (
        span_text if span_text is not None else "; ".join(dict.fromkeys(profile.summary_parts))
    )
    return RecallHit(
        span_id=profile.span_id,
        score=score,
        matched_axes=matched_axes,
        evidence_refs=refs,
        summary=summary,
    )


class ClaimGraph:
    """Append-only bitemporal claim graph with deterministic local reduction and 4-axis recall."""

    def __init__(
        self,
        store: ClaimGraphStore,
        *,
        conflict_policy: ConflictPolicy | None = None,
        conflict_classifier: Callable[[str, str], ConflictPolicyTier] | None = None,
        verify_evidence_refs: bool = True,
        on_invalidate_spans: Callable[[frozenset[str]], None] | None = None,
        identity_authority_check: Callable[[str], bool] | None = None,
    ) -> None:
        self._store = store
        self._conflict_policy: ConflictPolicy | None = conflict_policy
        self._conflict_classifier: Callable[[str, str], ConflictPolicyTier] | None = (
            conflict_classifier
        )
        self._verify_evidence_refs = verify_evidence_refs
        self._on_invalidate_spans: Callable[[frozenset[str]], None] | None = on_invalidate_spans
        self._identity_authority_check: Callable[[str], bool] | None = identity_authority_check
        self._lock = threading.RLock()
        self._identity_epoch: int = -1
        self._identity_edges: dict[str, tuple[str, str]] = {}
        self._atomic_identity_claims: dict[str, str] = {}
        self._identity_node_claims: dict[str, set[str]] = {}
        self._clusters_by_id: dict[str, _IdentityCluster] = {}
        self._member_cluster_id: dict[str, str] = {}

    def set_invalidation_callback(self, callback: Callable[[frozenset[str]], None] | None) -> None:
        """Register a hook notified with affected span IDs on revocation or retraction."""
        self._on_invalidate_spans = callback

    def _notify_invalidated_claims(
        self, claim_ids: Sequence[str], claims: Sequence[ClaimView] = ()
    ) -> None:
        callback = self._on_invalidate_spans
        if callback is None:
            return
        span_ids: set[str] = set()
        for claim in claims:
            if claim.subject_id:
                span_ids.add(claim.subject_id)
            for ref in claim.evidence_refs:
                stripped = ref[5:] if ref.startswith("span:") else ref
                span_ids.add(stripped.split(":", 1)[0] if ":" in stripped else stripped)
        if claim_ids and not claims:
            for claim in self._store.fetch_claims(claim_ids):
                if claim.subject_id:
                    span_ids.add(claim.subject_id)
                for ref in claim.evidence_refs:
                    stripped = ref[5:] if ref.startswith("span:") else ref
                    span_ids.add(stripped.split(":", 1)[0] if ":" in stripped else stripped)
        if span_ids:
            callback(frozenset(span_ids))

    def _validate_evidence_refs_conn(
        self,
        conn: sqlite3.Connection,
        drafts: Sequence[ClaimDraft],
        batch_ids: set[str],
    ) -> None:
        if not self._verify_evidence_refs or not drafts:
            return
        all_refs = tuple(
            dict.fromkeys(
                ref for draft in drafts for ref in draft.evidence_refs if ref not in batch_ids
            )
        )
        if not all_refs:
            return
        existing = self._store.evidence_refs_exist(all_refs, connection=conn)
        missing = [ref for ref in all_refs if ref not in existing]
        if missing:
            raise ValidationError(
                f"claim evidence_refs do not exist in EvidenceAxis or ClaimGraph: {missing}"
            )

    def append_claims(
        self,
        plugin_id: str,
        plugin_version: str,
        drafts: Sequence[ClaimDraft],
        *,
        known_at_ns: int | None = None,
    ) -> tuple[ClaimView, ...]:
        """Validate evidence independence, append claims & edges, and locally reduce views."""
        clean_plugin = nonempty_text(plugin_id, "plugin_id")
        clean_version = nonempty_text(plugin_version, "plugin_version")
        timestamp_ns = (
            time.time_ns() if known_at_ns is None else non_negative_int(known_at_ns, "known_at_ns")
        )
        if not drafts:
            return ()
        with self._lock:
            try:
                with self._store.transaction() as conn:
                    self._ensure_identity_index_conn(conn)
                    epoch = self._store.next_epoch(conn)
                    inserted, _stats = self._append_drafts_conn(
                        conn,
                        plugin_id=clean_plugin,
                        plugin_version=clean_version,
                        drafts=drafts,
                        known_at_ns=timestamp_ns,
                        epoch=epoch,
                        reason="appended",
                    )
                    if inserted:
                        self._identity_epoch = epoch
                    return inserted
            except BaseException:
                self._invalidate_identity_cache()
                raise

    def revoke_plugin(
        self,
        plugin_id: str,
        *,
        plugin_version: str | None = None,
        reason: str = "plugin_unloaded",
    ) -> RevocationReport:
        """Revoke plugin claims, run local BFS over `claim_edges`, and re-reduce locally."""
        clean_plugin = nonempty_text(plugin_id, "plugin_id")
        clean_version = optional_text(plugin_version, "plugin_version")
        clean_reason = nonempty_text(reason, "reason")
        with self._lock:
            try:
                with self._store.transaction() as conn:
                    self._ensure_identity_index_conn(conn)
                    matching = self._store.fetch_claims_by_plugin(
                        clean_plugin,
                        plugin_version=clean_version,
                        exclude_statuses=("plugin_revoked",),
                        connection=conn,
                    )
                    if not matching:
                        current = self._store.current_epoch(connection=conn)
                        return RevocationReport(
                            revoked_claim_ids=(),
                            contested_claim_ids=(),
                            retracted_claim_ids=(),
                            reduce_stats=ReduceStats(
                                keys_reduced=0,
                                clusters_reduced=0,
                                claims_read=0,
                                epoch=current,
                            ),
                        )
                    epoch = self._store.next_epoch(conn)
                    root_updates: dict[str, ClaimStatus] = {
                        claim.claim_id: "plugin_revoked" for claim in matching
                    }
                    changed_roots = self._store.update_statuses(
                        root_updates, reason=clean_reason, epoch=epoch, connection=conn
                    )
                    revoked_ids = tuple(cid for cid, _ in changed_roots)
                    contested_ids, retracted_ids = self._bfs_propagate_conn(
                        conn, revoked_ids, epoch=epoch, reason=f"dependent:{clean_reason}"
                    )
                    affected_claims = self._collect_affected_claims_conn(
                        conn, matching, contested_ids, retracted_ids
                    )
                    stats = self._re_reduce_after_invalidation_conn(
                        conn, affected_claims, epoch=epoch
                    )
                    self._identity_epoch = epoch
                    report = RevocationReport(
                        revoked_claim_ids=revoked_ids,
                        contested_claim_ids=contested_ids,
                        retracted_claim_ids=retracted_ids,
                        reduce_stats=stats,
                    )
                    invalidated_claims = affected_claims
                self._notify_invalidated_claims((), invalidated_claims)
                return report
            except BaseException:
                self._invalidate_identity_cache()
                raise

    def inject_counter_evidence(
        self,
        source_id: str,
        target_claim_ids: Sequence[str],
        replacement_drafts: Sequence[ClaimDraft] = (),
        *,
        plugin_version: str = "1.0.0",
        reason: str = "counter_evidence",
        known_at_ns: int | None = None,
        trusted_authority: bool = False,
    ) -> RevocationReport:
        """Contest or retract targeted claims, propagate BFS, append replacements, and reduce."""
        clean_source = nonempty_text(source_id, "source_id")
        clean_version = nonempty_text(plugin_version, "plugin_version")
        clean_reason = nonempty_text(reason, "reason")
        timestamp_ns = (
            time.time_ns() if known_at_ns is None else non_negative_int(known_at_ns, "known_at_ns")
        )
        with self._lock:
            try:
                with self._store.transaction() as conn:
                    self._ensure_identity_index_conn(conn)
                    targets = self._store.fetch_claims(target_claim_ids, connection=conn)
                    if not trusted_authority:
                        can_counter_identity = (
                            clean_source == "user"
                            or clean_source.startswith(_TRUSTED_SYSTEM_PLUGIN_PREFIXES)
                            or (
                                self._identity_authority_check is not None
                                and self._identity_authority_check(clean_source)
                            )
                        )
                        for target in targets:
                            allowed_identity = can_counter_identity and target.kind in {
                                "identity_binding",
                                "candidate_link",
                                "entity_label",
                            }
                            if (
                                not _can_overwrite_plugin(clean_source, target.plugin_id)
                                and not allowed_identity
                            ):
                                raise ValidationError(
                                    f"plugin {clean_source!r} cannot counter claim "
                                    f"{target.claim_id!r} of kind {target.kind!r} "
                                    f"authored by {target.plugin_id!r}"
                                )
                    if not targets and not replacement_drafts:
                        current = self._store.current_epoch(connection=conn)
                        return RevocationReport(
                            revoked_claim_ids=(),
                            contested_claim_ids=(),
                            retracted_claim_ids=(),
                            reduce_stats=ReduceStats(
                                keys_reduced=0,
                                clusters_reduced=0,
                                claims_read=0,
                                epoch=current,
                            ),
                        )
                    epoch = self._store.next_epoch(conn)
                    root_status: ClaimStatus = "retracted" if replacement_drafts else "contested"
                    changed_roots = self._store.update_statuses(
                        {claim.claim_id: root_status for claim in targets},
                        reason=clean_reason,
                        epoch=epoch,
                        connection=conn,
                    )
                    changed_root_ids = tuple(cid for cid, _ in changed_roots)
                    dep_contested, dep_retracted = self._bfs_propagate_conn(
                        conn, changed_root_ids, epoch=epoch, reason=f"dependent:{clean_reason}"
                    )
                    affected_claims = self._collect_affected_claims_conn(
                        conn, targets, dep_contested, dep_retracted
                    )
                    keys, handles = self._drop_invalidated_identity_edges(affected_claims)
                    inserted: tuple[ClaimView, ...] = ()
                    if replacement_drafts:
                        inserted, rep_keys, rep_handles = self._insert_drafts_only_conn(
                            conn,
                            plugin_id=clean_source,
                            plugin_version=clean_version,
                            drafts=replacement_drafts,
                            known_at_ns=timestamp_ns,
                            epoch=epoch,
                            reason=clean_reason,
                        )
                        keys.update(rep_keys)
                        handles.update(rep_handles)
                    stats = self._reduce_local_conn(conn, keys, handles, epoch=epoch)
                    if changed_roots or dep_contested or dep_retracted or inserted:
                        self._identity_epoch = epoch
                    contested_all = tuple(
                        sorted(
                            set(dep_contested)
                            | (set(changed_root_ids) if root_status == "contested" else set())
                        )
                    )
                    retracted_all = tuple(
                        sorted(
                            set(dep_retracted)
                            | (set(changed_root_ids) if root_status == "retracted" else set())
                        )
                    )
                    report = RevocationReport(
                        revoked_claim_ids=(),
                        contested_claim_ids=contested_all,
                        retracted_claim_ids=retracted_all,
                        reduce_stats=stats,
                    )
                    invalidated_claims = affected_claims
                self._notify_invalidated_claims((), invalidated_claims)
                return report
            except BaseException:
                self._invalidate_identity_cache()
                raise

    def retire_claims(
        self,
        claim_ids: Sequence[str],
        *,
        reason: str = "deleted",
    ) -> RevocationReport:
        """Retract explicit claim_ids, propagate BFS dependency closure, and re-reduce locally."""
        clean_reason = nonempty_text(reason, "reason")
        clean_ids = tuple(dict.fromkeys(nonempty_text(cid, "claim_id") for cid in claim_ids))
        with self._lock:
            try:
                with self._store.transaction() as conn:
                    self._ensure_identity_index_conn(conn)
                    targets = [
                        claim
                        for claim in self._store.fetch_claims(clean_ids, connection=conn)
                        if claim.status != "retracted"
                    ]
                    if not targets:
                        current = self._store.current_epoch(connection=conn)
                        return RevocationReport(
                            revoked_claim_ids=(),
                            contested_claim_ids=(),
                            retracted_claim_ids=(),
                            reduce_stats=ReduceStats(
                                keys_reduced=0,
                                clusters_reduced=0,
                                claims_read=0,
                                epoch=current,
                            ),
                        )
                    epoch = self._store.next_epoch(conn)
                    changed_roots = self._store.update_statuses(
                        {claim.claim_id: "retracted" for claim in targets},
                        reason=clean_reason,
                        epoch=epoch,
                        connection=conn,
                    )
                    changed_root_ids = tuple(cid for cid, _ in changed_roots)
                    dep_contested, dep_retracted = self._bfs_propagate_conn(
                        conn, changed_root_ids, epoch=epoch, reason=f"dependent:{clean_reason}"
                    )
                    affected_claims = self._collect_affected_claims_conn(
                        conn, targets, dep_contested, dep_retracted
                    )
                    stats = self._re_reduce_after_invalidation_conn(
                        conn, affected_claims, epoch=epoch
                    )
                    self._identity_epoch = epoch
                    retracted_all = tuple(sorted(set(changed_root_ids) | set(dep_retracted)))
                    report = RevocationReport(
                        revoked_claim_ids=(),
                        contested_claim_ids=dep_contested,
                        retracted_claim_ids=retracted_all,
                        reduce_stats=stats,
                    )
                    invalidated_claims = affected_claims
                self._notify_invalidated_claims((), invalidated_claims)
                return report
            except BaseException:
                self._invalidate_identity_cache()
                raise

    def views_for_key(
        self,
        subject_id: str,
        predicate: str,
        *,
        include_contested: bool = False,
    ) -> tuple[ClaimView, ...]:
        """Return all active (and optionally contested) claims for `(subject_id, predicate)`."""
        clean_subject = nonempty_text(subject_id, "subject_id")
        clean_predicate = nonempty_text(predicate, "predicate")
        allowed = {"active", "contested"} if include_contested else {"active"}
        fetched = self._store.fetch_claims_for_keys([(clean_subject, clean_predicate)])
        return tuple(claim for claim in fetched if claim.status in allowed)

    def fetch_latest_prior_place_claim(self, span_id: str, mono_start_ns: int) -> ClaimView | None:
        """Return the most recent active Place claim at or before ``mono_start_ns``."""
        return self._store.fetch_latest_prior_place_claim(span_id, mono_start_ns)

    def view(
        self,
        subject_id: str,
        predicate: str,
        *,
        include_contested: bool = False,
    ) -> object | None:
        """Return the materialized value for `(subject_id, predicate)` if active."""
        clean_subject = nonempty_text(subject_id, "subject_id")
        clean_predicate = nonempty_text(predicate, "predicate")
        stored = self._store.read_claim_view(clean_subject, clean_predicate)
        if stored is None:
            return None
        if stored.status == "active":
            return stored.value
        if include_contested and stored.status in {"contested", "pending_confirmation"}:
            return stored.value
        return None

    def entity_clusters(self) -> tuple[dict[str, object], ...]:
        """Return all active identity connected-component clusters in deterministic order."""
        with self._lock, self._store.read_transaction() as conn:
            self._ensure_identity_index_conn(conn)
            ordered = sorted(self._clusters_by_id.values(), key=lambda c: c.cluster_id)
            return tuple(cluster.to_dict() for cluster in ordered)

    def cluster_for(self, subject_id: str) -> dict[str, object] | None:
        """Return the active identity cluster containing `subject_id`, or `None`."""
        clean_subject = nonempty_text(subject_id, "subject_id")
        with self._lock, self._store.read_transaction() as conn:
            self._ensure_identity_index_conn(conn)
            cluster_id = self._member_cluster_id.get(clean_subject)
            if cluster_id is None:
                return None
            cluster = self._clusters_by_id.get(cluster_id)
            return None if cluster is None else cluster.to_dict()

    def query_claims(
        self,
        *,
        kind: str | None = None,
        subject_id: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
        span_id: str | None = None,
        since_epoch: int | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query claims with optional exact filters."""
        return self._store.query_claims(
            kind=optional_text(kind, "kind"),
            subject_id=optional_text(subject_id, "subject_id"),
            plugin_id=optional_text(plugin_id, "plugin_id"),
            status=status,
            span_id=optional_text(span_id, "span_id"),
            since_epoch=since_epoch,
        )

    def query_claims_for_subjects(
        self,
        subject_ids: Sequence[str],
        *,
        kind: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query claims for many subjects in one bounded store operation."""
        ids = tuple(
            dict.fromkeys(nonempty_text(subject_id, "subject_id") for subject_id in subject_ids)
        )
        if not ids:
            return ()
        return self._store.query_claims_for_subjects(
            ids,
            kind=optional_text(kind, "kind"),
            plugin_id=optional_text(plugin_id, "plugin_id"),
            status=status,
        )

    def get_claims_by_ids(self, claim_ids: Sequence[str]) -> tuple[ClaimView, ...]:
        """Fetch claims by primary key without scanning the claims table."""
        return self._store.get_claims_by_ids(claim_ids)

    def list_active_identity_claims(self) -> tuple[ClaimView, ...]:
        """Fetch active identity claims via indexed UNION queries."""
        return self._store.list_active_identity_claims()

    def _query_as_of_known(
        self,
        all_rows: Sequence[ClaimView],
        known_at_ns: int | None,
    ) -> tuple[ClaimView, ...]:
        if known_at_ns is None:
            raise ValidationError("known_at_ns is required for temporal_mode='as_of_known'")
        t_k = non_negative_int(known_at_ns, "known_at_ns")
        eligible = [c for c in all_rows if c.known_at_ns <= t_k]
        if not eligible:
            return ()
        logs_by_id = {
            claim.claim_id: self._store.list_status_log(claim_id=claim.claim_id)
            for claim in eligible
        }
        max_known_epoch = max(
            entries[0].epoch if (entries := logs_by_id[claim.claim_id]) else claim.epoch
            for claim in eligible
        )
        out_known: list[ClaimView] = []
        for claim in eligible:
            st_at_k: ClaimStatus = "active"
            for entry in logs_by_id[claim.claim_id]:
                if entry.epoch <= max_known_epoch:
                    st_at_k = entry.status
            if st_at_k == "active":
                out_known.append(replace(claim, status="active"))
        out_known.sort(key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id))
        return tuple(out_known)

    def _query_valid_or_trajectory(
        self,
        all_rows: Sequence[ClaimView],
        *,
        mode: TemporalQueryMode,
        valid_at_ns: int | None,
    ) -> tuple[ClaimView, ...]:
        t_v: int | None = None
        if mode == "as_of_valid":
            if valid_at_ns is None:
                raise ValidationError("valid_at_ns is required for temporal_mode='as_of_valid'")
            t_v = non_negative_int(valid_at_ns, "valid_at_ns")
        reasons = self._store.latest_status_reasons([c.claim_id for c in all_rows])
        kept: list[ClaimView] = []
        for claim in all_rows:
            if claim.status in {"plugin_revoked", "contested"}:
                continue
            if (
                claim.status == "retracted"
                and reasons.get(claim.claim_id) not in _TEMPORAL_SUPERSEDE_REASONS
            ):
                continue
            if t_v is not None and (
                claim.valid_from_ns > t_v
                or (claim.valid_until_ns is not None and t_v >= claim.valid_until_ns)
            ):
                continue
            kept.append(claim)
        kept.sort(key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id))
        return tuple(kept)

    def query_bitemporal(
        self,
        *,
        mode: TemporalQueryMode = "current",
        subject_id: str | None = None,
        predicate: str | None = None,
        kind: str | None = None,
        valid_at_ns: int | None = None,
        known_at_ns: int | None = None,
        span_id: str | None = None,
    ) -> tuple[ClaimView, ...]:
        """Execute one of the 5 PC-DBTM bitemporal query operators over immutable history."""
        clean_predicate = optional_text(predicate, "predicate")
        status_filter: ClaimStatus | None = (
            "active" if mode == "current" else "contested" if mode == "contested" else None
        )
        rows = self._store.query_claims(
            kind=optional_text(kind, "kind"),
            subject_id=optional_text(subject_id, "subject_id"),
            status=status_filter,
            span_id=optional_text(span_id, "span_id"),
        )
        if clean_predicate is not None:
            rows = tuple(c for c in rows if c.predicate == clean_predicate)
        if not rows:
            return ()
        if mode == "current":
            now_ns = (
                time.time_ns()
                if valid_at_ns is None
                else non_negative_int(valid_at_ns, "valid_at_ns")
            )
            # Closed bounded_episode affective states remain in trajectory history, not current.
            filtered = [
                c
                for c in rows
                if not (
                    self._classify(c.kind, c.predicate) == "bounded_episode"
                    and c.valid_until_ns is not None
                    and c.valid_until_ns < now_ns
                )
            ]
            return tuple(
                sorted(filtered, key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id))
            )
        if mode == "contested":
            return tuple(sorted(rows, key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id)))
        if mode == "as_of_known":
            return self._query_as_of_known(rows, known_at_ns)
        return self._query_valid_or_trajectory(rows, mode=mode, valid_at_ns=valid_at_ns)

    def _recall_bitemporal(
        self,
        query: AssociativeQuery,
        *,
        embeddings: Mapping[str, tuple[float, ...]],
        texts: Mapping[str, str],
    ) -> tuple[RecallHit, ...]:
        bitemporal_claims = self.query_bitemporal(
            mode=query.temporal_mode,
            valid_at_ns=query.valid_at_ns,
            known_at_ns=query.known_at_ns,
        )
        expanded_entities = self._expand_query_entities(query)
        known_spans = set(embeddings) | set(texts)
        profiles: dict[str, _SpanProfile] = {
            span_id: _SpanProfile(span_id=span_id) for span_id in known_spans
        }
        for claim in bitemporal_claims:
            for span_id in _claim_span_ids(claim, known_spans):
                profile = profiles.setdefault(span_id, _SpanProfile(span_id=span_id))
                _accumulate_claim_into_profile(profile, claim)
        query_tokens = _tokenize(query.text)
        no_extra_cues = not query_tokens and not _has_non_text_cues(query)
        bt_hits: list[RecallHit] = []
        for span_id, profile in profiles.items():
            if no_extra_cues:
                refs = tuple(sorted(profile.evidence_refs)) if profile.evidence_refs else (span_id,)
                bt_hits.append(
                    RecallHit(
                        span_id=span_id,
                        score=1.0,
                        matched_axes=("temporal",),
                        evidence_refs=refs,
                        summary="; ".join(dict.fromkeys(profile.summary_parts)),
                    )
                )
                continue
            hit = _score_span_profile(
                query,
                query_tokens,
                profile,
                span_embedding=embeddings.get(span_id),
                span_text=texts.get(span_id),
                expanded_entities=expanded_entities,
            )
            if hit is not None:
                bt_hits.append(hit)
        bt_hits.sort(key=lambda item: (-item.score, -len(item.matched_axes), item.span_id))
        return tuple(bt_hits[: query.limit])

    def recall(
        self,
        query: AssociativeQuery,
        *,
        span_embeddings: Mapping[str, tuple[float, ...]] | None = None,
        span_texts: Mapping[str, str] | None = None,
        include_history: bool = False,
        valid_at_ns: int | None = None,
    ) -> tuple[RecallHit, ...]:
        """Run four-axis associative recall supporting all 5 PC-DBTM bitemporal modes.

        When ``include_history=True`` or ``valid_at_ns`` is specified, superseded
        ``evolvable_single`` claims retained in ``claims_fts`` are also eligible.
        """
        embeddings = {} if span_embeddings is None else span_embeddings
        texts = {} if span_texts is None else span_texts
        if query.temporal_mode != "current":
            return self._recall_bitemporal(query, embeddings=embeddings, texts=texts)

        use_fts_only = (
            bool(query.text.strip())
            and not _has_non_text_cues(query)
            and not embeddings
            and not texts
        )
        active_claims, expanded_entities, fts_scores_by_span = self._load_recall_inputs(
            query,
            use_fts_only=use_fts_only,
            span_embeddings=embeddings,
            include_history=include_history,
            valid_at_ns=valid_at_ns,
        )
        max_fts_score = max(fts_scores_by_span.values(), default=0.0)
        known_spans: set[str] = set(embeddings) | set(texts) | set(fts_scores_by_span)
        known_spans.update(
            claim.subject_id for claim in active_claims if claim.kind == "context_primitive"
        )

        profiles: dict[str, _SpanProfile] = {
            span_id: _SpanProfile(span_id=span_id) for span_id in known_spans
        }
        for span_id, text in texts.items():
            profiles[span_id].tokens.update(_tokenize(text))
        for claim in active_claims:
            for span_id in _claim_span_ids(claim, known_spans):
                profile = profiles.setdefault(span_id, _SpanProfile(span_id=span_id))
                _accumulate_claim_into_profile(profile, claim)

        query_tokens = _tokenize(query.text)
        hits: list[RecallHit] = []
        for span_id, profile in profiles.items():
            hit = _score_span_profile(
                query,
                query_tokens,
                profile,
                span_embedding=embeddings.get(span_id),
                span_text=texts.get(span_id),
                expanded_entities=expanded_entities,
                fts_score=fts_scores_by_span.get(span_id, 0.0),
                max_fts_score=max_fts_score,
            )
            if hit is not None:
                hits.append(hit)
        hits.sort(key=lambda item: (-item.score, -len(item.matched_axes), item.span_id))
        return tuple(hits[: query.limit])

    def _recall_subjects_and_kinds(
        self,
        query: AssociativeQuery,
        *,
        fts_hits: Sequence[tuple[str, str, float]],
        expanded_entities: Mapping[str, frozenset[str]],
        span_embeddings: Mapping[str, tuple[float, ...]] | None,
    ) -> tuple[list[str], list[str]]:
        subjects: set[str] = {sid for _cid, sid, _score in fts_hits}
        if query.embedding is not None and span_embeddings:
            subjects.update(span_embeddings.keys())
        for entity in query.entity_ids | query.co_present_entities:
            subjects.add(entity)
            if entity in expanded_entities:
                subjects.update(expanded_entities[entity])
            cluster_id = self._member_cluster_id.get(entity)
            if (
                cluster_id is not None
                and (cluster := self._clusters_by_id.get(cluster_id)) is not None
            ):
                subjects.update(cluster.members)
                continue
            folded = recall_fold(entity)
            for cluster in self._clusters_by_id.values():
                if any(recall_fold(member) == folded for member in cluster.members):
                    subjects.update(cluster.members)
        kinds: list[str] = []
        if (
            query.place is not None
            or query.trajectory is not None
            or query.activity is not None
            or query.entity_ids
            or query.co_present_entities
        ):
            kinds = ["context_primitive", "observation", "state"]
        return sorted(subjects), kinds

    def _load_history_claims_conn(
        self,
        conn: sqlite3.Connection,
        query: AssociativeQuery,
        *,
        fts_hits: Sequence[tuple[str, str, float]],
        fts_claim_ids: Sequence[str],
        expanded_entities: Mapping[str, frozenset[str]],
        span_embeddings: Mapping[str, tuple[float, ...]] | None,
        valid_at_ns: int | None,
    ) -> tuple[ClaimView, ...]:
        if fts_claim_ids:
            fetched = self._store.fetch_claims(fts_claim_ids, connection=conn)
        else:
            subjects, kinds = self._recall_subjects_and_kinds(
                query,
                fts_hits=fts_hits,
                expanded_entities=expanded_entities,
                span_embeddings=span_embeddings,
            )
            fetched_list: list[ClaimView] = []
            for subj in subjects:
                fetched_list.extend(self._store.query_claims(subject_id=subj, connection=conn))
            for k in kinds:
                fetched_list.extend(self._store.query_claims(kind=k, connection=conn))
            if not fetched_list and not subjects and not kinds:
                fetched_list.extend(self._store.query_claims(connection=conn))
            fetched = tuple({c.claim_id: c for c in fetched_list}.values())
        allowed_statuses = {"active", "retracted", "contested", "pending_confirmation"}
        if valid_at_ns is not None:
            return tuple(
                c
                for c in fetched
                if c.status in allowed_statuses
                and c.valid_from_ns <= valid_at_ns
                and (c.valid_until_ns is None or valid_at_ns <= c.valid_until_ns)
            )
        return tuple(c for c in fetched if c.status in allowed_statuses)

    def _load_recall_inputs(
        self,
        query: AssociativeQuery,
        *,
        use_fts_only: bool,
        span_embeddings: Mapping[str, tuple[float, ...]] | None = None,
        include_history: bool = False,
        valid_at_ns: int | None = None,
    ) -> tuple[tuple[ClaimView, ...], dict[str, frozenset[str]], dict[str, float]]:
        query_text_present = bool(query.text.strip())
        want_history = include_history or valid_at_ns is not None
        with self._lock, self._store.read_transaction() as conn:
            self._ensure_identity_index_conn(conn)
            expanded_entities = self._expand_query_entities(query)
            fts_hits = (
                self._store.search_fts(
                    query.text,
                    limit=max(query.limit * 20, 200),
                    include_history=want_history,
                    connection=conn,
                )
                if query_text_present
                else []
            )
            fts_claim_ids = [cid for cid, _sid, _score in fts_hits]
            if want_history:
                active_claims = self._load_history_claims_conn(
                    conn,
                    query,
                    fts_hits=fts_hits,
                    fts_claim_ids=fts_claim_ids,
                    expanded_entities=expanded_entities,
                    span_embeddings=span_embeddings,
                    valid_at_ns=valid_at_ns,
                )
            elif use_fts_only:
                active_claims = self._store.fetch_active_claims_for_recall(
                    fts_claim_ids=fts_claim_ids,
                    connection=conn,
                )
            else:
                subjects, kinds = self._recall_subjects_and_kinds(
                    query,
                    fts_hits=fts_hits,
                    expanded_entities=expanded_entities,
                    span_embeddings=span_embeddings,
                )
                active_claims = self._store.fetch_active_claims_for_recall(
                    mono_from_ns=query.mono_from_ns,
                    mono_until_ns=query.mono_until_ns,
                    subjects=subjects,
                    kinds=kinds,
                    fts_claim_ids=fts_claim_ids,
                    connection=conn,
                )
        eligible_ids = {claim.claim_id for claim in active_claims}
        fts_scores_by_span: dict[str, float] = {}
        for cid, fts_span_id, fts_score in fts_hits:
            if not want_history and cid not in eligible_ids:
                continue
            if want_history and cid not in eligible_ids:
                continue
            if fts_score > fts_scores_by_span.get(fts_span_id, 0.0):
                fts_scores_by_span[fts_span_id] = fts_score
        return active_claims, expanded_entities, fts_scores_by_span

    # ---- internal write & local reduction helpers ----

    def _invalidate_identity_cache(self) -> None:
        with self._lock:
            self._identity_epoch = -1
            self._identity_edges.clear()
            self._atomic_identity_claims.clear()
            self._identity_node_claims.clear()
            self._clusters_by_id.clear()
            self._member_cluster_id.clear()

    def _ensure_identity_index_conn(self, conn: sqlite3.Connection) -> None:
        db_epoch = self._store.current_epoch(connection=conn)
        if self._identity_epoch == db_epoch:
            return
        self._identity_edges.clear()
        self._atomic_identity_claims.clear()
        self._identity_node_claims.clear()
        self._clusters_by_id.clear()
        self._member_cluster_id.clear()
        identity_claims = self._store.list_active_identity_claims(connection=conn)
        all_nodes: set[str] = set()
        for claim in identity_claims:
            if _is_atomic_identity_claim(claim.kind, claim.predicate):
                self._register_atomic_identity_claim(claim.claim_id, claim.subject_id)
                all_nodes.add(claim.subject_id)
                continue
            if not _is_identity_claim(claim.kind, claim.predicate):
                continue
            target = _extract_identity_target(claim.object_value)
            if target is None or target == claim.subject_id:
                continue
            self._register_identity_edge(claim.claim_id, claim.subject_id, target)
            all_nodes.add(claim.subject_id)
            all_nodes.add(target)
        if all_nodes:
            self._reduce_identity_components_conn(conn, all_nodes)
        self._identity_epoch = db_epoch

    def _register_identity_edge(self, claim_id: str, left: str, right: str) -> None:
        self._identity_edges[claim_id] = (left, right)
        self._identity_node_claims.setdefault(left, set()).add(claim_id)
        self._identity_node_claims.setdefault(right, set()).add(claim_id)

    def _register_atomic_identity_claim(self, claim_id: str, subject_id: str) -> None:
        self._atomic_identity_claims[claim_id] = subject_id
        self._identity_node_claims.setdefault(subject_id, set()).add(claim_id)

    def _unregister_identity_claim(self, claim_id: str) -> tuple[str, ...] | None:
        pair = self._identity_edges.pop(claim_id, None)
        if pair is not None:
            for node in pair:
                claim_set = self._identity_node_claims.get(node)
                if claim_set is not None:
                    claim_set.discard(claim_id)
                    if not claim_set:
                        self._identity_node_claims.pop(node, None)
            return pair
        subject_id = self._atomic_identity_claims.pop(claim_id, None)
        if subject_id is not None:
            claim_set = self._identity_node_claims.get(subject_id)
            if claim_set is not None:
                claim_set.discard(claim_id)
                if not claim_set:
                    self._identity_node_claims.pop(subject_id, None)
            return (subject_id,)
        return None

    def _append_drafts_conn(
        self,
        conn: sqlite3.Connection,
        *,
        plugin_id: str,
        plugin_version: str,
        drafts: Sequence[ClaimDraft],
        known_at_ns: int,
        epoch: int,
        reason: str,
    ) -> tuple[tuple[ClaimView, ...], ReduceStats]:
        inserted, keys, handles = self._insert_drafts_only_conn(
            conn,
            plugin_id=plugin_id,
            plugin_version=plugin_version,
            drafts=drafts,
            known_at_ns=known_at_ns,
            epoch=epoch,
            reason=reason,
        )
        if not inserted:
            return (), ReduceStats(keys_reduced=0, clusters_reduced=0, claims_read=0, epoch=epoch)
        stats = self._reduce_local_conn(conn, keys, handles, epoch=epoch)
        return inserted, stats

    def _insert_drafts_only_conn(
        self,
        conn: sqlite3.Connection,
        *,
        plugin_id: str,
        plugin_version: str,
        drafts: Sequence[ClaimDraft],
        known_at_ns: int,
        epoch: int,
        reason: str,
    ) -> tuple[tuple[ClaimView, ...], set[tuple[str, str]], set[str]]:
        keys = {(draft.subject_id, draft.predicate) for draft in drafts}
        existing_refs_by_key_val, existing_active_by_key = self._index_existing_active_conn(
            conn, keys
        )
        pending, pending_obj_keys, edges, batch_ids, external_deps = self._build_pending_claims(
            drafts=drafts,
            existing_refs_by_key_val=existing_refs_by_key_val,
            plugin_id=plugin_id,
            plugin_version=plugin_version,
            known_at_ns=known_at_ns,
            epoch=epoch,
        )
        if not pending:
            return (), set(), set()

        self._validate_dependencies_conn(conn, external_deps, set(batch_ids))
        self._validate_evidence_refs_conn(conn, drafts, set(batch_ids))
        pending, arrival_retracted_ids = _mark_arrival_superseded_evolvable(
            pending=pending,
            pending_obj_keys=pending_obj_keys,
            existing_active_by_key=existing_active_by_key,
            classifier=self._classify,
        )
        superseded_existing, superseded_pending_ids = _find_superseded_evolvable_claims(
            pending=pending,
            pending_obj_keys=pending_obj_keys,
            existing_active_by_key=existing_active_by_key,
            classifier=self._classify,
        )
        inserted = self._store.insert_claims(
            pending, edges=edges, reason=reason, epoch=epoch, connection=conn
        )
        affected_keys, affected_handles = self._apply_temporal_supersede_conn(
            conn,
            inserted=inserted,
            superseded_existing=superseded_existing,
            superseded_pending_ids=superseded_pending_ids,
            arrival_retracted_ids=arrival_retracted_ids,
            epoch=epoch,
        )
        self._close_bounded_episodes_conn(
            conn,
            inserted=inserted,
            existing_active_by_key=existing_active_by_key,
        )
        final_inserted = self._register_inserted_claims(
            inserted=inserted,
            superseded_pending_ids=superseded_pending_ids,
            affected_keys=affected_keys,
            affected_handles=affected_handles,
        )
        return final_inserted, affected_keys, affected_handles

    def _index_existing_active_conn(
        self,
        conn: sqlite3.Connection,
        keys: set[tuple[str, str]],
    ) -> tuple[dict[tuple[str, str, str], set[str]], dict[tuple[str, str], list[ClaimView]]]:
        existing = self._store.fetch_claims_for_keys(sorted(keys), connection=conn)
        refs_by_key_val: dict[tuple[str, str, str], set[str]] = {}
        active_by_key: dict[tuple[str, str], list[ClaimView]] = {}
        for claim in existing:
            if claim.status != "active":
                continue
            active_by_key.setdefault((claim.subject_id, claim.predicate), []).append(claim)
            key_val = (
                claim.subject_id,
                claim.predicate,
                _canonical_object_key(claim.object_value),
            )
            refs_by_key_val.setdefault(key_val, set()).update(claim.evidence_refs)
        return refs_by_key_val, active_by_key

    @staticmethod
    def _build_pending_claims(
        *,
        drafts: Sequence[ClaimDraft],
        existing_refs_by_key_val: dict[tuple[str, str, str], set[str]],
        plugin_id: str,
        plugin_version: str,
        known_at_ns: int,
        epoch: int,
    ) -> tuple[
        list[PendingClaim],
        dict[str, str],
        list[tuple[str, str]],
        list[str],
        set[str],
    ]:
        pending: list[PendingClaim] = []
        pending_obj_keys: dict[str, str] = {}
        edges: list[tuple[str, str]] = []
        batch_ids: list[str] = []
        external_deps: set[str] = set()
        for index, draft in enumerate(drafts):
            if (
                draft.kind == "memory_record" or draft.predicate == "memory.record"
            ) and not plugin_id.startswith(_TRUSTED_SYSTEM_PLUGIN_PREFIXES):
                raise ValidationError(
                    f"plugin {plugin_id!r} cannot emit reserved memory_record claim"
                )
            obj_key = _canonical_object_key(draft.object_value)
            key_val = (draft.subject_id, draft.predicate, obj_key)
            incoming_refs = frozenset(draft.evidence_refs)
            existing_refs = existing_refs_by_key_val.get(key_val)
            if existing_refs is not None and incoming_refs <= existing_refs:
                continue
            claim_id = _make_claim_id(
                epoch=epoch,
                index=index,
                plugin_id=plugin_id,
                plugin_version=plugin_version,
                draft=draft,
                known_at_ns=known_at_ns,
            )
            batch_ids.append(claim_id)
            existing_refs_by_key_val.setdefault(key_val, set()).update(incoming_refs)
            pending.append(
                PendingClaim(
                    claim_id=claim_id,
                    kind=draft.kind,
                    subject_id=draft.subject_id,
                    predicate=draft.predicate,
                    object_value=draft.object_value,
                    plugin_id=plugin_id,
                    plugin_version=plugin_version,
                    confidence=draft.confidence,
                    evidence_refs=draft.evidence_refs,
                    event_time_ns=draft.event_time_ns,
                    valid_from_ns=draft.valid_from_ns,
                    valid_until_ns=draft.valid_until_ns,
                    known_at_ns=known_at_ns,
                )
            )
            pending_obj_keys[claim_id] = obj_key
            for dep in draft.depends_on:
                edges.append((dep, claim_id))
                external_deps.add(dep)
        return pending, pending_obj_keys, edges, batch_ids, external_deps

    @staticmethod
    def _build_superseded_until_map(
        inserted: Sequence[ClaimView],
        superseded_existing: Mapping[str, ClaimView],
        superseded_pending_ids: set[str],
    ) -> dict[str, int]:
        winning_by_key: dict[tuple[str, str], int] = {}
        for claim in inserted:
            if claim.claim_id not in superseded_pending_ids and claim.status == "active":
                key = (claim.subject_id, claim.predicate)
                prev = winning_by_key.get(key)
                if prev is None or claim.valid_from_ns < prev:
                    winning_by_key[key] = claim.valid_from_ns
        until_map: dict[str, int] = {}
        for cid, existing in superseded_existing.items():
            win_from = winning_by_key.get((existing.subject_id, existing.predicate))
            if win_from is not None:
                until_map[cid] = max(existing.valid_from_ns, win_from - 1)
        for claim in inserted:
            if claim.claim_id in superseded_pending_ids:
                win_from = winning_by_key.get((claim.subject_id, claim.predicate))
                if win_from is not None:
                    until_map[claim.claim_id] = max(claim.valid_from_ns, win_from - 1)
        return until_map

    def _close_bounded_episodes_conn(
        self,
        conn: sqlite3.Connection,
        *,
        inserted: Sequence[ClaimView],
        existing_active_by_key: Mapping[tuple[str, str], Sequence[ClaimView]],
    ) -> None:
        """Close open `valid_until_ns` bounds on prior `bounded_episode` claims without retracting."""
        updates: dict[str, int] = {}
        grouped_new: dict[tuple[str, str], list[ClaimView]] = {}
        for claim in inserted:
            if (
                claim.status == "active"
                and self._classify(claim.kind, claim.predicate) == "bounded_episode"
            ):
                grouped_new.setdefault((claim.subject_id, claim.predicate), []).append(claim)
        for key, new_claims in grouped_new.items():
            ordered_new = sorted(new_claims, key=lambda c: (c.valid_from_ns, c.known_at_ns))
            earliest_new_ns = ordered_new[0].valid_from_ns
            for existing in existing_active_by_key.get(key, ()):
                if (
                    existing.status == "active"
                    and existing.valid_until_ns is None
                    and existing.valid_from_ns < earliest_new_ns
                ):
                    updates[existing.claim_id] = earliest_new_ns
            for prev_claim, next_claim in pairwise(ordered_new):
                if (
                    prev_claim.valid_until_ns is None
                    and prev_claim.valid_from_ns < next_claim.valid_from_ns
                ):
                    updates[prev_claim.claim_id] = next_claim.valid_from_ns
        if updates:
            self._store.close_valid_until(updates, connection=conn)

    def _apply_temporal_supersede_conn(
        self,
        conn: sqlite3.Connection,
        *,
        inserted: Sequence[ClaimView],
        superseded_existing: Mapping[str, ClaimView],
        superseded_pending_ids: set[str],
        arrival_retracted_ids: Sequence[str] = (),
        epoch: int,
    ) -> tuple[set[tuple[str, str]], set[str]]:
        all_superseded_ids = set(superseded_existing) | superseded_pending_ids
        retracted_root_ids: list[str] = []
        if all_superseded_ids:
            # Close world-time validity bounds for bitemporal `as_of_valid` replay.
            close_updates: dict[str, int] = {}
            by_key_new: dict[tuple[str, str], list[ClaimView]] = {}
            for claim in inserted:
                if claim.claim_id not in superseded_pending_ids and claim.status == "active":
                    by_key_new.setdefault((claim.subject_id, claim.predicate), []).append(claim)
            for cid in all_superseded_ids:
                old_claim = superseded_existing.get(cid)
                if old_claim is None:
                    old_claim = next((c for c in inserted if c.claim_id == cid), None)
                if old_claim is None:
                    continue
                later = [
                    nc.valid_from_ns
                    for nc in by_key_new.get((old_claim.subject_id, old_claim.predicate), ())
                    if nc.valid_from_ns > old_claim.valid_from_ns
                ]
                if later:
                    close_updates[cid] = min(later)
            if close_updates:
                self._store.close_valid_until(close_updates, connection=conn)
            changed_superseded = self._store.update_statuses(
                dict.fromkeys(all_superseded_ids, "retracted"),
                reason="temporal_supersede",
                epoch=epoch,
                connection=conn,
            )
            retracted_root_ids.extend(cid for cid, _ in changed_superseded)
        retracted_root_ids.extend(arrival_retracted_ids)
        if not retracted_root_ids:
            return set(), set()
        dep_contested, dep_retracted = self._bfs_propagate_conn(
            conn,
            retracted_root_ids,
            epoch=epoch,
            reason="dependent:temporal_supersede",
        )
        superseded_roots = list(superseded_existing.values())
        superseded_roots.extend(
            replace(claim, status="retracted")
            for claim in inserted
            if claim.claim_id in superseded_pending_ids
        )
        affected_dep_claims = self._collect_affected_claims_conn(
            conn, superseded_roots, dep_contested, dep_retracted
        )
        self._notify_invalidated_claims((), affected_dep_claims)
        return self._drop_invalidated_identity_edges(affected_dep_claims)

    def _register_inserted_claims(
        self,
        *,
        inserted: Sequence[ClaimView],
        superseded_pending_ids: set[str],
        affected_keys: set[tuple[str, str]],
        affected_handles: set[str],
    ) -> tuple[ClaimView, ...]:
        final_inserted: list[ClaimView] = []
        for claim in inserted:
            final_claim = (
                replace(claim, status="retracted")
                if claim.claim_id in superseded_pending_ids
                else claim
            )
            final_inserted.append(final_claim)
            affected_keys.add((final_claim.subject_id, final_claim.predicate))
            if final_claim.status != "active":
                continue
            self._register_active_identity_handle(final_claim, affected_handles)
        return tuple(final_inserted)

    def _register_active_identity_handle(
        self,
        claim: ClaimView,
        affected_handles: set[str],
    ) -> None:
        if _is_atomic_identity_claim(claim.kind, claim.predicate):
            self._register_atomic_identity_claim(claim.claim_id, claim.subject_id)
            affected_handles.add(claim.subject_id)
        elif _is_identity_claim(claim.kind, claim.predicate):
            target = _extract_identity_target(claim.object_value)
            if target is not None and target != claim.subject_id:
                self._register_identity_edge(claim.claim_id, claim.subject_id, target)
                affected_handles.add(claim.subject_id)
                affected_handles.add(target)
        elif _is_label_claim(claim.kind, claim.predicate):
            affected_handles.add(claim.subject_id)

    def _validate_dependencies_conn(
        self,
        conn: sqlite3.Connection,
        dep_ids: set[str],
        batch_ids: set[str],
    ) -> None:
        external = sorted(dep_ids - batch_ids)
        if not external:
            return
        found = self._store.fetch_claims(external, connection=conn)
        found_by_id = {claim.claim_id: claim for claim in found}
        missing = [dep for dep in external if dep not in found_by_id]
        if missing:
            raise ValidationError(f"claim depends_on unknown claim_ids: {missing}")
        inactive = [dep for dep in external if found_by_id[dep].status != "active"]
        if inactive:
            raise ValidationError(f"claim depends_on non-active claim_ids: {inactive}")

    def _bfs_propagate_conn(
        self,
        conn: sqlite3.Connection,
        root_ids: Sequence[str],
        *,
        epoch: int,
        reason: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Lattice-monotone BFS over `claim_edges` that terminates cleanly even on cycles."""
        if not root_ids:
            return (), ()
        visited_rank: dict[str, int] = dict.fromkeys(root_ids, STATUS_RANK["plugin_revoked"])
        final_status: dict[str, ClaimStatus] = {}
        frontier: list[str] = list(root_ids)

        while frontier:
            children_map = self._store.fetch_children_edges(frontier, connection=conn)
            candidates = sorted({cid for children in children_map.values() for cid in children})
            if not candidates:
                break
            parent_statuses = self._store.fetch_parent_statuses(candidates, connection=conn)
            updates: dict[str, ClaimStatus] = {}
            for child_id in candidates:
                parents = parent_statuses.get(child_id, {})
                if not parents:
                    continue
                has_active_parent = any(st == "active" for st in parents.values())
                target: ClaimStatus = "contested" if has_active_parent else "retracted"
                prev_rank = visited_rank.get(child_id, -1)
                if STATUS_RANK[target] > prev_rank:
                    updates[child_id] = target
            if not updates:
                break
            changed = self._store.update_statuses(
                updates, reason=reason, epoch=epoch, connection=conn
            )
            if not changed:
                break
            next_frontier: list[str] = []
            for cid, new_status in changed:
                visited_rank[cid] = STATUS_RANK[new_status]
                final_status[cid] = new_status
                next_frontier.append(cid)
            frontier = next_frontier

        contested = tuple(sorted(cid for cid, st in final_status.items() if st == "contested"))
        retracted = tuple(sorted(cid for cid, st in final_status.items() if st == "retracted"))
        return contested, retracted

    def _collect_affected_claims_conn(
        self,
        conn: sqlite3.Connection,
        root_claims: Sequence[ClaimView],
        contested_ids: Sequence[str],
        retracted_ids: Sequence[str],
    ) -> list[ClaimView]:
        by_id: dict[str, ClaimView] = {claim.claim_id: claim for claim in root_claims}
        missing_ids = sorted((set(contested_ids) | set(retracted_ids)) - set(by_id))
        if missing_ids:
            for claim in self._store.fetch_claims(missing_ids, connection=conn):
                by_id[claim.claim_id] = claim
        return list(by_id.values())

    def _drop_invalidated_identity_edges(
        self,
        affected_claims: Sequence[ClaimView],
    ) -> tuple[set[tuple[str, str]], set[str]]:
        keys: set[tuple[str, str]] = set()
        handles: set[str] = set()
        for claim in affected_claims:
            keys.add((claim.subject_id, claim.predicate))
            nodes = self._unregister_identity_claim(claim.claim_id)
            if nodes is not None:
                handles.update(nodes)
            elif _is_atomic_identity_claim(claim.kind, claim.predicate):
                handles.add(claim.subject_id)
            elif _is_identity_claim(claim.kind, claim.predicate):
                target = _extract_identity_target(claim.object_value)
                if target is not None and target != claim.subject_id:
                    handles.add(claim.subject_id)
                    handles.add(target)
            elif _is_label_claim(claim.kind, claim.predicate):
                handles.add(claim.subject_id)
        return keys, handles

    def _restore_dependent_children_conn(
        self,
        conn: sqlite3.Connection,
        restored: Sequence[str],
        *,
        epoch: int,
        reason: str,
    ) -> set[tuple[str, str]]:
        touched_keys: set[tuple[str, str]] = set()
        frontier = list(restored)
        while frontier:
            children_map = self._store.fetch_children_edges(frontier, connection=conn)
            candidates_child = sorted({cid for kids in children_map.values() for cid in kids})
            if not candidates_child:
                break
            parent_statuses = self._store.fetch_parent_statuses(candidates_child, connection=conn)
            ready = [
                cid
                for cid in candidates_child
                if parent_statuses.get(cid)
                and all(st == "active" for st in parent_statuses[cid].values())
            ]
            if not ready:
                break
            newly_restored = self._store.restore_claims(
                ready,
                reason=f"dependent:{reason}",
                epoch=epoch,
                allowed_prior_reasons=frozenset({"dependent:temporal_supersede"}),
                connection=conn,
            )
            if not newly_restored:
                break
            for claim in self._store.fetch_claims(newly_restored, connection=conn):
                touched_keys.add((claim.subject_id, claim.predicate))
            frontier = list(newly_restored)
        return touched_keys

    def _restore_superseded_evolvable_conn(
        self,
        conn: sqlite3.Connection,
        keys: set[tuple[str, str]],
        *,
        epoch: int,
        reason: str = "restored_after_revocation",
    ) -> set[tuple[str, str]]:
        """Non-monotonic restorative rollback: restore prior temporal-superseded claims if needed."""
        by_key: dict[tuple[str, str], list[ClaimView]] = {}
        for claim in self._store.fetch_claims_for_keys(sorted(keys), connection=conn):
            by_key.setdefault((claim.subject_id, claim.predicate), []).append(claim)
        to_restore: list[str] = []
        touched_keys: set[tuple[str, str]] = set()
        for key, claims in by_key.items():
            if any(c.status == "active" for c in claims):
                continue
            reasons = self._store.latest_status_reasons(
                [c.claim_id for c in claims], connection=conn
            )
            candidates = [
                c
                for c in claims
                if c.status == "retracted"
                and reasons.get(c.claim_id)
                in {"temporal_supersede", "temporal_superseded_on_arrival"}
                and self._classify(c.kind, key[1]) == "evolvable_single"
            ]
            if not candidates:
                continue
            candidates.sort(
                key=lambda c: (-c.valid_from_ns, -c.known_at_ns, -c.confidence, c.claim_id)
            )
            to_restore.append(candidates[0].claim_id)
            touched_keys.add(key)
        if not to_restore:
            return set()
        self._store.reopen_valid_until(to_restore, connection=conn)
        restored = self._store.restore_claims(
            to_restore, reason=reason, epoch=epoch, connection=conn
        )
        touched_keys.update(
            self._restore_dependent_children_conn(conn, restored, epoch=epoch, reason=reason)
        )
        return touched_keys

    def _re_reduce_after_invalidation_conn(
        self,
        conn: sqlite3.Connection,
        affected_claims: Sequence[ClaimView],
        *,
        epoch: int,
    ) -> ReduceStats:
        keys, handles = self._drop_invalidated_identity_edges(affected_claims)
        restored_keys = self._restore_superseded_evolvable_conn(conn, keys, epoch=epoch)
        keys.update(restored_keys)
        return self._reduce_local_conn(conn, keys, handles, epoch=epoch)

    def _reduce_local_conn(
        self,
        conn: sqlite3.Connection,
        keys: set[tuple[str, str]],
        handles: set[str],
        *,
        epoch: int,
    ) -> ReduceStats:
        keys_reduced, key_claims_read = self._reduce_keys_conn(conn, keys, epoch=epoch)
        clusters_reduced, id_claims_read = self._reduce_identity_components_conn(conn, handles)
        return ReduceStats(
            keys_reduced=keys_reduced,
            clusters_reduced=clusters_reduced,
            claims_read=key_claims_read + id_claims_read,
            epoch=epoch,
        )

    def set_conflict_policy(self, policy: ConflictPolicy | None) -> None:
        """Install or clear a pluggable ConflictPolicy classifier."""
        with self._lock:
            self._conflict_policy = policy

    def set_conflict_classifier(
        self, classifier: Callable[[str, str], ConflictPolicyTier] | None
    ) -> None:
        """Install or clear a runtime-governed conflict policy classifier callable."""
        with self._lock:
            self._conflict_classifier = classifier

    def _classify(self, kind: str, predicate: str) -> ConflictPolicyTier:
        classifier = self._conflict_classifier
        if classifier is not None:
            return classifier(kind, predicate)
        policy = self._conflict_policy
        if policy is not None:
            return policy.classify(kind, predicate)
        return classify_conflict_policy(kind, predicate)

    @staticmethod
    def _select_evolvable_winner(ordered: Sequence[ClaimView]) -> ClaimView:
        winner = ordered[0]
        if winner.status != "active":
            return winner
        active_claims = [claim for claim in ordered if claim.status == "active"]
        earliest_owner = min(
            active_claims, key=lambda c: (c.valid_from_ns, c.known_at_ns, c.claim_id)
        )
        authorized = [
            claim
            for claim in active_claims
            if _can_overwrite_plugin(claim.plugin_id, earliest_owner.plugin_id)
        ]
        return authorized[0] if authorized else winner

    @staticmethod
    def _reduce_single_key(
        key: tuple[str, str],
        claims_for_key: Sequence[ClaimView],
        *,
        epoch: int,
        classifier: Callable[[str, str], ConflictPolicyTier] = classify_conflict_policy,
    ) -> StoredClaimView:
        tiers = {classifier(claim.kind, key[1]) for claim in claims_for_key}
        if "conservative_identity" in tiers:
            tier: ConflictPolicyTier = "conservative_identity"
        elif "bounded_episode" in tiers:
            tier = "bounded_episode"
        elif "evolvable_single" in tiers:
            tier = "evolvable_single"
        else:
            tier = "multi_valued"
        ordered = sorted(
            claims_for_key,
            key=_evolvable_reduction_sort_key
            if tier in {"evolvable_single", "bounded_episode"}
            else _reduction_sort_key,
        )
        winner = (
            ClaimGraph._select_evolvable_winner(ordered)
            if tier == "evolvable_single"
            else ordered[0]
        )
        status = winner.status
        if status == "active" and tier == "conservative_identity":
            active_claims = [claim for claim in ordered if claim.status == "active"]
            norm_pred = key[1].strip().casefold()
            if norm_pred in _LABEL_PREDICATES or any(
                claim.kind == "entity_label" for claim in active_claims
            ):
                if len({_semantic_label_key(claim.object_value) for claim in active_claims}) > 1:
                    status = "pending_confirmation"
            elif norm_pred in {"same_as", "observed_as", "identity_binding"} or any(
                _is_identity_claim(claim.kind, claim.predicate) for claim in active_claims
            ):
                if len({_identity_target_key(claim.object_value) for claim in active_claims}) > 1:
                    status = "pending_confirmation"
            elif len({_semantic_label_key(claim.object_value) for claim in active_claims}) > 1:
                status = "pending_confirmation"
        return StoredClaimView(
            subject_id=key[0],
            predicate=key[1],
            kind=winner.kind,
            value=winner.object_value,
            winning_claim_id=winner.claim_id,
            status=status,
            epoch=epoch,
        )

    def _reduce_keys_conn(
        self,
        conn: sqlite3.Connection,
        keys: set[tuple[str, str]],
        *,
        epoch: int,
    ) -> tuple[int, int]:
        if not keys:
            return 0, 0
        fetched = self._store.fetch_claims_for_keys(sorted(keys), connection=conn)
        grouped: dict[tuple[str, str], list[ClaimView]] = {}
        for claim in fetched:
            grouped.setdefault((claim.subject_id, claim.predicate), []).append(claim)
        views = [
            self._reduce_single_key(key, grouped[key], epoch=epoch, classifier=self._classify)
            for key in sorted(grouped)
        ]
        self._store.upsert_claim_views(views, connection=conn)
        return len(views), len(fetched)

    def _collect_touched_identity_scope(
        self,
        seed_handles: set[str],
    ) -> tuple[set[str], set[str], set[str]]:
        """Expand seed handles across both old clusters and active identity edges locally."""
        visited_nodes: set[str] = set()
        touched_clusters: set[str] = set()
        touched_claim_ids: set[str] = set()
        queue: deque[str] = deque(sorted(seed_handles))
        while queue:
            node = queue.popleft()
            if node in visited_nodes:
                continue
            visited_nodes.add(node)
            self._enqueue_old_cluster_members(node, visited_nodes, touched_clusters, queue)
            for claim_id in self._identity_node_claims.get(node, ()):
                touched_claim_ids.add(claim_id)
                edge = self._identity_edges.get(claim_id)
                if edge is not None:
                    for neighbor in edge:
                        if neighbor not in visited_nodes:
                            queue.append(neighbor)
        return visited_nodes, touched_clusters, touched_claim_ids

    def _enqueue_old_cluster_members(
        self,
        node: str,
        visited_nodes: set[str],
        touched_clusters: set[str],
        queue: deque[str],
    ) -> None:
        old_cluster_id = self._member_cluster_id.get(node)
        if old_cluster_id is None or old_cluster_id in touched_clusters:
            return
        touched_clusters.add(old_cluster_id)
        old_cluster = self._clusters_by_id.get(old_cluster_id)
        if old_cluster is None:
            return
        for member in old_cluster.members:
            if member not in visited_nodes:
                queue.append(member)

    def _evict_clusters(self, cluster_ids: set[str]) -> None:
        for cluster_id in cluster_ids:
            removed = self._clusters_by_id.pop(cluster_id, None)
            if removed is None:
                continue
            for member in removed.members:
                self._member_cluster_id.pop(member, None)

    def _reduce_identity_components_conn(
        self,
        conn: sqlite3.Connection,
        seed_handles: set[str],
    ) -> tuple[int, int]:
        if not seed_handles:
            return 0, 0
        nodes, old_clusters, claim_ids = self._collect_touched_identity_scope(seed_handles)
        self._evict_clusters(old_clusters)

        active_edges = [
            self._identity_edges[cid] for cid in sorted(claim_ids) if cid in self._identity_edges
        ]
        components = _union_find_components(nodes, active_edges)
        subject_claims = self._store.fetch_claims_for_subjects(
            sorted(nodes), status="active", connection=conn
        )
        labels_by_subject: dict[str, list[ClaimView]] = {}
        for claim in subject_claims:
            if _is_label_claim(claim.kind, claim.predicate):
                labels_by_subject.setdefault(claim.subject_id, []).append(claim)

        clusters_written = 0
        for members in components:
            member_set = set(members)
            comp_claim_ids = [cid for cid in claim_ids if self._claim_in_component(cid, member_set)]
            comp_labels = [
                claim for member in members for claim in labels_by_subject.get(member, ())
            ]
            if not comp_claim_ids and not comp_labels:
                continue
            cluster = _build_cluster(members, comp_claim_ids, comp_labels)
            self._clusters_by_id[cluster.cluster_id] = cluster
            for member in cluster.members:
                self._member_cluster_id[member] = cluster.cluster_id
            clusters_written += 1
        return clusters_written, len(subject_claims)

    def _claim_in_component(self, claim_id: str, member_set: set[str]) -> bool:
        edge = self._identity_edges.get(claim_id)
        if edge is not None:
            return edge[0] in member_set or edge[1] in member_set
        subj = self._atomic_identity_claims.get(claim_id)
        return subj is not None and subj in member_set

    def _expand_query_entities(self, query: AssociativeQuery) -> dict[str, frozenset[str]]:
        requested = set(query.entity_ids) | set(query.co_present_entities)
        if not requested:
            return {}
        by_folded_member: dict[str, frozenset[str]] = {}
        for cluster in self._clusters_by_id.values():
            folded = frozenset(recall_fold(member) for member in cluster.members)
            for item in folded:
                by_folded_member[item] = folded
            if cluster.label is not None and cluster.label.strip():
                by_folded_member[recall_fold(cluster.label)] = folded
        return {
            entity: by_folded_member.get(recall_fold(entity), frozenset({recall_fold(entity)}))
            for entity in requested
        }
