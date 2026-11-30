"""Bounded, capture-grounded AND/OR evidence proofs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import combinations
from math import isfinite

from sensemem._naming_conditions import is_naming_condition

_Footprint = frozenset[tuple[str, str]]
_ProofKey = tuple[tuple[str, ...], _Footprint, _Footprint]


def _validate_confidence(confidence: float) -> None:
    if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be finite and between zero and one")


@dataclass(frozen=True)
class Assessment:
    """One AND clause; repeated and reordered source IDs describe the same clause."""

    sources: tuple[str, ...]
    confidence: float

    def __post_init__(self) -> None:
        _validate_confidence(self.confidence)


@dataclass(frozen=True)
class EvidenceNode:
    """A raw capture or OR clauses; confidence applies only to raw captures."""

    root_group: str | None
    confidence: float = 1.0
    assessments: tuple[Assessment, ...] = ()
    kind: str | None = None
    predicate: str | None = None
    basis: str | None = None
    identity_id: str | None = None
    source_group_id: str | None = None

    def __post_init__(self) -> None:
        _validate_confidence(self.confidence)


@dataclass(frozen=True)
class SupportSummary:
    """Independent support saturated at two, with a conservative policy score.

    Count and confidence maximize separately: the two count witnesses may differ
    from the single or paired witnesses yielding the strongest confidence.
    A truncated result is only a lower bound on the complete evidence graph.
    """

    count: int
    confidence: float
    truncated: bool


def naming_conditions(nodes: Mapping[str, EvidenceNode], memory_id: str) -> frozenset[str]:
    target = nodes.get(memory_id)
    return frozenset(
        source_id
        for source_id, source in nodes.items()
        if target is not None
        and is_naming_condition(
            source.kind,
            source.predicate,
            source.basis,
            source.identity_id,
            target.kind,
            target.identity_id,
            target.basis,
        )
    )


@dataclass
class _Budget:
    remaining: int
    max_proofs: int
    truncated: bool = False

    def spend(self) -> bool:
        if self.remaining == 0:
            self.truncated = True
            return False
        self.remaining -= 1
        return True


@dataclass
class _ProofCache:
    """Bounded proofs with constant-time admission for a previously unseen OR clause.

    One top clause's alternatives must not occupy every slot before another top clause is
    considered. The secondary indexes contain only retained keys; rejected proofs accumulate
    no state. Eviction never changes the validity of previously propagated complete proofs.
    """

    entries: dict[_ProofKey, float] = field(default_factory=dict)
    clauses: dict[tuple[str, ...], dict[_ProofKey, None]] = field(default_factory=dict)
    redundant: dict[tuple[str, ...], None] = field(default_factory=dict)


def _clauses(node: EvidenceNode) -> dict[tuple[str, ...], float]:
    clauses: dict[tuple[str, ...], float] = {}
    for assessment in node.assessments:
        sources = tuple(sorted(set(assessment.sources)))
        clauses[sources] = max(clauses.get(sources, 0.0), assessment.confidence)
    return dict(sorted(clauses.items()))


def _graph(
    nodes: Mapping[str, EvidenceNode], memory_id: str
) -> tuple[dict[str, dict[tuple[str, ...], float]], dict[str, set[str]]]:
    clauses: dict[str, dict[tuple[str, ...], float]] = {}
    parents: dict[str, set[str]] = {}
    pending = [memory_id]
    visited: set[str] = set()
    while pending:
        node_id = pending.pop()
        if node_id in visited or node_id not in nodes:
            continue
        visited.add(node_id)
        clauses[node_id] = _clauses(nodes[node_id])
        for sources in clauses[node_id]:
            for source in sources:
                parents.setdefault(source, set()).add(node_id)
                pending.append(source)
    return clauses, parents


def _retain(proofs: _ProofCache, proof_key: _ProofKey, confidence: float, budget: _Budget) -> bool:
    if confidence <= proofs.entries.get(proof_key, 0.0):
        return False
    sources = proof_key[0]
    if proof_key not in proofs.entries and len(proofs.entries) >= budget.max_proofs:
        budget.truncated = True
        if sources in proofs.clauses or not proofs.redundant:
            return False
        redundant = next(iter(proofs.redundant))
        group = proofs.clauses[redundant]
        victim = next(reversed(group))
        proofs.entries.pop(victim)
        group.pop(victim)
        if len(group) == 1:
            proofs.redundant.pop(redundant)
    proofs.entries[proof_key] = confidence
    group = proofs.clauses.setdefault(sources, {})
    group[proof_key] = None
    if len(group) > 1:
        proofs.redundant[sources] = None
    return True


def _join(
    partials: _ProofCache,
    antecedents: _ProofCache,
    node_id: str,
    budget: _Budget,
) -> _ProofCache:
    joined = _ProofCache()
    for (_, footprint, experience), confidence in partials.entries.items():
        for (_, other, other_experience), other_confidence in antecedents.entries.items():
            if not budget.spend():
                return joined
            if ("node", node_id) in other:
                continue
            _retain(
                joined,
                ((), footprint | other, experience | other_experience),
                min(confidence, other_confidence),
                budget,
            )
    return joined


def _derive(
    node_id: str,
    clauses: dict[tuple[str, ...], float],
    proofs: dict[str, _ProofCache],
    budget: _Budget,
    conditions: frozenset[str],
) -> bool:
    changed = False
    for sources, confidence in clauses.items():
        if not budget.spend():
            break
        if (
            not sources
            or confidence == 0.0
            or any(s not in proofs or not proofs[s].entries for s in sources)
        ):
            continue
        partials = _ProofCache()
        own = frozenset({("node", node_id)})
        _retain(partials, ((), own, own), confidence, budget)
        for source in sources:
            partials = _join(partials, proofs[source], node_id, budget)
            if not partials.entries:
                break
        for (_, footprint, experience), score in partials.entries.items():
            changed |= _retain(
                proofs[node_id],
                (sources, footprint, frozenset() if node_id in conditions else experience),
                score,
                budget,
            )
    return changed


def _summarize(proofs: _ProofCache, memory_id: str, budget: _Budget) -> SupportSummary:
    count = 0
    confidence = 0.0
    groups: dict[tuple[str, ...], list[tuple[_Footprint, float]]] = {}
    for (sources, _full, experience), score in proofs.entries.items():
        if any(kind == "capture" for kind, _ in experience):
            count = 1
            confidence = max(confidence, score)
            groups.setdefault(sources, []).append((experience - {("node", memory_id)}, score))
    # Alternative proofs of the same top-level AND clause can never corroborate it. Group
    # first, so they neither spend the pair budget nor hide a different clause behind it.
    for group, other_group in combinations(groups.values(), 2):
        for footprint, score in group:
            for other, other_score in other_group:
                if not budget.spend():
                    return SupportSummary(count, confidence, budget.truncated)
                if footprint.isdisjoint(other):
                    count = 2
                    confidence = max(confidence, 1.0 - (1.0 - score) * (1.0 - other_score))
    return SupportSummary(count, confidence, budget.truncated)


def independent_support(
    nodes: Mapping[str, EvidenceNode],
    memory_id: str,
    *,
    max_proofs: int = 64,
    max_steps: int = 4096,
) -> SupportSummary:
    """Propagate complete acyclic AND proofs while retaining OR alternatives.

    Every proof carries namespaced raw capture IDs and intermediate derived IDs.
    Only the queried target's ID is omitted for independence comparisons. A root
    group is authoritative only when the node has no assessments. Missing roots,
    empty clauses, cycles, and zero confidence cannot manufacture support.

    Input graph preparation visits the supplied reachable graph and sorts clauses and IDs. Thereafter
    at most max_steps clause visits, proof joins, and pair comparisons occur;
    each node and intermediate join retains at most max_proofs proofs. Constant-time
    cache indexes admit a new top clause by replacing a redundant alternative when possible;
    this still sets truncated and does not guarantee complete support or best confidence.
    Each join manipulates footprints bounded by the reachable graph size. The
    caller must separately bound graph loading. Deterministic worklist order and
    clause normalization make input permutations and duplicates equivalent.
    """
    if max_proofs < 1 or max_steps < 1:
        raise ValueError("proof and work limits must be positive")
    budget = _Budget(max_steps, max_proofs)
    conditions = naming_conditions(nodes, memory_id)
    clauses, parents = _graph(nodes, memory_id)
    proofs: dict[str, _ProofCache] = {node_id: _ProofCache() for node_id in clauses}
    pending: list[str] = []
    queued: set[str] = set()
    for node_id in sorted(clauses):
        node = nodes[node_id]
        if node.root_group is not None and not node.assessments and node.confidence > 0.0:
            _retain(
                proofs[node_id],
                (
                    (),
                    frozenset({("capture", node.root_group)}),
                    frozenset()
                    if node_id in conditions
                    else frozenset({("capture", node.root_group)}),
                ),
                node.confidence,
                budget,
            )
            queued.update(parents.get(node_id, ()))
    for node_id in sorted(queued):
        heappush(pending, node_id)
    while pending:
        node_id = heappop(pending)
        queued.remove(node_id)
        if _derive(node_id, clauses[node_id], proofs, budget, conditions):
            for parent in sorted(parents.get(node_id, ())):
                if parent not in queued:
                    heappush(pending, parent)
                    queued.add(parent)
        if budget.remaining == 0:
            budget.truncated |= bool(pending)
            break
    return _summarize(proofs.get(memory_id, _ProofCache()), memory_id, budget)
