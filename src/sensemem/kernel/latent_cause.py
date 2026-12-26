"""Streaming Fan-Balanced Bayesian Latent-Cause Context Maintenance & Retrieval (`BLCI-CMR`).

Implements pure cognitive-kernel primitives without external I/O or model calls:
- Write consolidation: single-pass Anderson (1991) / Gershman-Blei-Niv (2010) latent-cause
  inference with Anderson (1974) / Cowan (2001) square-root fan-regularized spherical Ward
  marginal-likelihood consolidation (`mode="fan_ward"`), enforcing strict bounded HOT capacity.
- Temporal context factor: Howard & Kahana (2002) / Polyn-Norman-Kahana (2009) online causal
  drifting temporal context vectors + asymmetric forward-biased inter-cause transition binding.
- Read reinstatement: Brainerd & Reyna (1990) Fuzzy-Trace dual-trace paging (HOT gist + context
  activation -> bounded COLD verbatim + forward-biased contiguity jump) paired with optional
  Zwaan & Radvansky (1998) Event-Indexing chronological thread linearization.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sensemem._validation import (
    non_negative_finite,
    non_negative_int,
    nonempty_text,
    positive_int,
    strict_bool,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.types import ConsolidationMode

_VALID_MODES: frozenset[str] = frozenset({"fan_ward", "ward", "cosine"})
_NORM_EPS = 1e-9
_INF_COST = np.float32(1e9)
_SOFTMAX_TEMP = 0.05
_TOP_SPREAD_K = 5


@dataclass(frozen=True, slots=True)
class LatentCauseSummary:
    """Immutable view of one consolidated HOT latent cause."""

    cause_id: int
    count: int
    member_ids: tuple[str, ...]
    centroid: tuple[float, ...]
    earliest_occurred_at_ns: int
    latest_occurred_at_ns: int


@dataclass(frozen=True, slots=True)
class ReinstatedItem:
    """One reinstated verbatim item attributed to its latent cause."""

    item_id: str
    cause_id: int
    score: float
    occurred_at_ns: int


@dataclass(frozen=True, slots=True)
class ReinstatementResult:
    """Output of dual-trace reinstatement within bounded HOT and cold-page budgets."""

    items: tuple[ReinstatedItem, ...]
    activated_cause_ids: tuple[int, ...]
    paged_count: int
    hot_cause_count: int
    hot_capacity: int


def _signed_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer")
    return value


def _normalize_vector(
    vector: Sequence[float] | NDArray[np.float32] | NDArray[np.float64],
    expected_dim: int,
) -> NDArray[np.float32]:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValidationError(f"vector must be 1-D with dimension {expected_dim}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValidationError("vector values must be finite")
    norm = float(np.linalg.norm(arr))
    if norm <= _NORM_EPS or not math.isfinite(norm):
        raise ValidationError("vector norm must be positive")
    return (arr / norm).astype(np.float32)


def _pair_weight(
    count_u: float | NDArray[np.float32], count_other: NDArray[np.float32], mode: ConsolidationMode
) -> NDArray[np.float32]:
    if mode == "fan_ward":
        return np.asarray(
            (count_u * count_other) / np.sqrt(count_u + count_other), dtype=np.float32
        )
    if mode == "ward":
        return np.asarray((count_u * count_other) / (count_u + count_other), dtype=np.float32)
    return np.ones_like(count_other, dtype=np.float32)


def _l2_normalize_vec(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > _NORM_EPS else vec


def _contiguity_deltas(radius: int) -> tuple[int, ...]:
    deltas: list[int] = []
    for step in range(1, radius + 1):
        deltas.append(step)
        deltas.append(-step)
    return tuple(deltas)


def linearize_by_cause_threads(
    items: Sequence[ReinstatedItem],
    *,
    cause_scores: Mapping[int, float] | None = None,
) -> tuple[ReinstatedItem, ...]:
    """Order reinstated items chronologically within each latent-cause thread,
    ranking threads by descending peak verbatim relevance (ties broken by cause score)."""
    if len(items) <= 1:
        return tuple(items)

    grouped: dict[int, list[tuple[int, ReinstatedItem]]] = defaultdict(list)
    for pos, item in enumerate(items):
        grouped[item.cause_id].append((pos, item))

    ranked_threads: list[tuple[float, float, int, list[ReinstatedItem]]] = []
    for cid, entries in grouped.items():
        peak_score = max(entry[1].score for entry in entries)
        c_score = (
            float(cause_scores.get(cid, peak_score)) if cause_scores is not None else peak_score
        )
        first_pos = min(entry[0] for entry in entries)
        ordered = [
            entry[1]
            for entry in sorted(entries, key=lambda pair: (pair[1].occurred_at_ns, pair[0]))
        ]
        ranked_threads.append((peak_score, c_score, -first_pos, ordered))

    ranked_threads.sort(key=lambda key: (-key[0], -key[1], -key[2]))
    return tuple(item for _, _, _, thread_items in ranked_threads for item in thread_items)


class LatentCauseIndex:
    """Single-pass bounded-memory latent-cause store with factorized BLCI-CMR reinstatement."""

    def __init__(
        self,
        *,
        max_causes: int,
        dimension: int,
        mode: ConsolidationMode = "fan_ward",
        context_rho: float = 0.65,
        context_weight: float = 0.20,
        transition_weight: float = 0.12,
        contiguity_radius: int = 1,
        contiguity_anchors: int = 6,
        lag_window: int = 5,
        lag_decay: float = 0.7,
        backward_ratio: float = 0.6,
        cold_store_path: Path | None = None,
    ) -> None:
        self._max_causes = positive_int(max_causes, "max_causes")
        self._dimension = positive_int(dimension, "dimension")
        if mode not in _VALID_MODES:
            raise ValidationError("mode must be one of 'fan_ward', 'ward', 'cosine'")
        self._mode: ConsolidationMode = mode
        self._context_rho = unit_interval(context_rho, "context_rho")
        self._context_weight = unit_interval(context_weight, "context_weight")
        self._transition_weight = non_negative_finite(transition_weight, "transition_weight")
        self._contiguity_radius = non_negative_int(contiguity_radius, "contiguity_radius")
        self._contiguity_anchors = positive_int(contiguity_anchors, "contiguity_anchors")
        self._lag_window = non_negative_int(lag_window, "lag_window")
        self._lag_decay = unit_interval(lag_decay, "lag_decay")
        self._backward_ratio = unit_interval(backward_ratio, "backward_ratio")
        self._cold_store_path = cold_store_path

        self._lock = threading.RLock()
        self._item_vecs: NDArray[np.float16] | None = None
        self._reset_state()

    def _close_cold_vecs_locked(self) -> None:
        vecs = self._item_vecs
        if isinstance(vecs, np.memmap):
            mm = getattr(vecs, "_mmap", None)
            if mm is not None:
                mm.close()
        self._item_vecs = None

    def _alloc_cold_vecs(self, rows: int) -> NDArray[np.float16]:
        if self._cold_store_path is None:
            return np.zeros((rows, self._dimension), dtype=np.float16)
        self._cold_store_path.parent.mkdir(parents=True, exist_ok=True)
        mm: NDArray[np.float16] = np.memmap(
            self._cold_store_path,
            dtype=np.float16,
            mode="w+",
            shape=(rows, self._dimension),
        )
        return mm

    def _reset_state(self) -> None:
        self._close_cold_vecs_locked()
        cap = self._max_causes
        dim = self._dimension
        self._cause_sum: NDArray[np.float32] = np.zeros((cap, dim), dtype=np.float32)
        self._cause_mu: NDArray[np.float32] = np.zeros((cap, dim), dtype=np.float32)
        self._ctx_sum: NDArray[np.float32] = np.zeros((cap, dim), dtype=np.float32)
        self._ctx_mu: NDArray[np.float32] = np.zeros((cap, dim), dtype=np.float32)
        self._cause_cnt: NDArray[np.float32] = np.zeros(cap, dtype=np.float32)
        self._cause_members: list[list[int]] = []
        self._cause_earliest_ns: list[int] = []
        self._cause_latest_ns: list[int] = []

        self._sim_mat: NDArray[np.float32] = np.full((cap, cap), -2.0, dtype=np.float32)
        self._best_partner: NDArray[np.int32] = np.full(cap, -1, dtype=np.int32)
        self._best_cost: NDArray[np.float32] = np.full(cap, _INF_COST, dtype=np.float32)
        self._trans_mat: NDArray[np.float32] = np.zeros((cap, cap), dtype=np.float32)
        self._m = 0

        self._tcm_ctx: NDArray[np.float32] = np.zeros(dim, dtype=np.float32)
        self._recent_items: list[int] = []

        init_cap = max(64, cap)
        self._item_vecs = self._alloc_cold_vecs(init_cap)
        self._item_ctxs: NDArray[np.float16] = np.zeros((init_cap, dim), dtype=np.float16)
        self._item_ids: list[str] = []
        self._item_times: list[int] = []
        self._item_causes: list[int] = []
        self._item_trans_edges: list[list[tuple[int, float]]] = []
        self._item_trans_in: list[list[tuple[int, float]]] = []
        self._id_to_idx: dict[str, int] = {}
        self._tombstone_count = 0

    @property
    def max_causes(self) -> int:
        return self._max_causes

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def mode(self) -> ConsolidationMode:
        return self._mode

    @property
    def hot_cause_count(self) -> int:
        with self._lock:
            return self._m

    @property
    def total_items(self) -> int:
        with self._lock:
            return len(self._id_to_idx)

    @property
    def max_cause_size(self) -> int:
        with self._lock:
            assert self._item_vecs is not None
            if self._m == 0:
                return 0
            return max(len(members) for members in self._cause_members)

    def cause_of(self, item_id: str) -> int | None:
        key = nonempty_text(item_id, "item_id")
        with self._lock:
            idx = self._id_to_idx.get(key)
            if idx is None and not key.endswith(":0"):
                idx = self._id_to_idx.get(f"{key}:0")
            if idx is None:
                return None
            cid = self._item_causes[idx]
            return None if cid < 0 else cid

    def span_cause_of(self, span_id: str) -> int | None:
        """Resolve the latent cause ID for `span_id`, `span_id:0`, or any `span_id:*` item."""
        key = nonempty_text(span_id, "span_id")
        prefix = f"{key}:"
        with self._lock:
            for probe in (key, f"{key}:0"):
                idx = self._id_to_idx.get(probe)
                if idx is not None and self._item_causes[idx] >= 0:
                    return self._item_causes[idx]
            for item_id, idx in self._id_to_idx.items():
                if item_id.startswith(prefix) and self._item_causes[idx] >= 0:
                    return self._item_causes[idx]
            return None

    def transition_affinity(self, from_cause: int, to_cause: int) -> float:
        """Return row-normalized causal transition probability from `from_cause` to `to_cause`."""
        with self._lock:
            if not (0 <= from_cause < self._m and 0 <= to_cause < self._m):
                return 0.0
            row_sum = float(self._trans_mat[from_cause, : self._m].sum())
            if row_sum <= 0.0:
                return 0.0
            return float(self._trans_mat[from_cause, to_cause]) / row_sum

    def cause_similarity(self, span_a: str, span_b: str) -> float:
        """Return cosine similarity between the latent-cause centroids of two spans in [0, 1]."""
        ca = self.span_cause_of(span_a)
        cb = self.span_cause_of(span_b)
        if ca is None or cb is None:
            return 0.0
        if ca == cb:
            return 1.0
        with self._lock:
            if not (0 <= ca < self._m and 0 <= cb < self._m):
                return 0.0
            raw = float(self._cause_mu[ca] @ self._cause_mu[cb])
            return max(0.0, min(1.0, raw))

    def update_affect(
        self, valence: float, arousal: float, *, decay: float = 0.85, rate: float = 0.35
    ) -> tuple[float, float]:
        """Drift optional eCMR affective context state (valence, arousal) with geometric decay."""
        rho = max(0.0, min(1.0, float(decay)))
        beta = max(0.0, min(1.0, float(rate)))
        with self._lock:
            prev_v, prev_a = getattr(self, "_affect_state", (0.0, 0.0))
            nv = max(-1.0, min(1.0, rho * prev_v + beta * float(valence)))
            na = max(0.0, min(1.0, rho * prev_a + beta * float(arousal)))
            self._affect_state: tuple[float, float] = (round(nv, 4), round(na, 4))
            return self._affect_state

    @property
    def affect_state(self) -> tuple[float, float]:
        """Current drifting eCMR affective context `(valence, arousal)`."""
        with self._lock:
            return getattr(self, "_affect_state", (0.0, 0.0))

    def causes(self) -> tuple[LatentCauseSummary, ...]:
        with self._lock:
            summaries: list[LatentCauseSummary] = []
            for cid in range(self._m):
                m_idxs = self._cause_members[cid]
                summaries.append(
                    LatentCauseSummary(
                        cause_id=cid,
                        count=len(m_idxs),
                        member_ids=tuple(self._item_ids[idx] for idx in m_idxs),
                        centroid=tuple(float(x) for x in self._cause_mu[cid]),
                        earliest_occurred_at_ns=self._cause_earliest_ns[cid],
                        latest_occurred_at_ns=self._cause_latest_ns[cid],
                    )
                )
            return tuple(summaries)

    def clear(self) -> None:
        """Reset all HOT latent causes and cold-stream pointers."""
        with self._lock:
            self._reset_state()

    def close(self) -> None:
        """Close any open memmap handle backing cold vectors."""
        with self._lock:
            self._close_cold_vecs_locked()

    def rebuild(
        self,
        items: Iterable[
            tuple[str, Sequence[float] | NDArray[np.float32] | NDArray[np.float64], int]
        ],
    ) -> int:
        """Reset and stream a batch of `(item_id, vector, occurred_at_ns)` entries."""
        validated: list[tuple[str, NDArray[np.float32], int]] = [
            (
                nonempty_text(item_id, "item_id"),
                _normalize_vector(vector, self._dimension),
                _signed_int(occurred_at_ns, "occurred_at_ns"),
            )
            for item_id, vector, occurred_at_ns in items
        ]
        with self._lock:
            self._reset_state()
            seen: set[str] = set()
            for clean_id, unit_vec, ts_ns in validated:
                if clean_id in seen:
                    raise ValidationError(f"duplicate item_id: {clean_id}")
                seen.add(clean_id)
                self._ingest_normalized(clean_id, unit_vec, ts_ns)
            return len(validated)

    def _compact_live_items_locked(self, excluded: set[int] | frozenset[int] = frozenset()) -> None:
        assert self._item_vecs is not None
        kept = [
            (
                self._item_ids[idx],
                self._item_vecs[idx].astype(np.float32),
                self._item_times[idx],
            )
            for idx in range(len(self._item_ids))
            if idx not in excluded and self._item_causes[idx] >= 0
        ]
        self._reset_state()
        for clean_id, unit_vec, ts_ns in kept:
            self._ingest_normalized(clean_id, unit_vec, ts_ns)

    def _downdate_item_transitions(self, idx: int, cid: int) -> None:
        for prev_idx, weight in self._item_trans_edges[idx]:
            prev_cid = self._item_causes[prev_idx]
            if prev_cid < 0 or prev_cid == cid:
                continue
            self._trans_mat[prev_cid, cid] = max(
                0.0, float(self._trans_mat[prev_cid, cid] - weight)
            )
            self._trans_mat[cid, prev_cid] = max(
                0.0, float(self._trans_mat[cid, prev_cid] - self._backward_ratio * weight)
            )
        for next_idx, weight in self._item_trans_in[idx]:
            next_cid = self._item_causes[next_idx]
            if next_cid < 0 or next_cid == cid:
                continue
            self._trans_mat[cid, next_cid] = max(
                0.0, float(self._trans_mat[cid, next_cid] - weight)
            )
            self._trans_mat[next_cid, cid] = max(
                0.0, float(self._trans_mat[next_cid, cid] - self._backward_ratio * weight)
            )
        self._item_trans_edges[idx].clear()
        self._item_trans_in[idx].clear()

    def _swap_retire_slot(self, slot: int) -> None:
        """Retire an empty cause slot in O(K) by swapping with slot `m - 1`."""
        last = self._m - 1
        if slot != last:
            self._cause_sum[slot] = self._cause_sum[last]
            self._cause_mu[slot] = self._cause_mu[last]
            self._ctx_sum[slot] = self._ctx_sum[last]
            self._ctx_mu[slot] = self._ctx_mu[last]
            self._cause_cnt[slot] = self._cause_cnt[last]
            self._cause_members[slot] = self._cause_members[last]
            self._cause_earliest_ns[slot] = self._cause_earliest_ns[last]
            self._cause_latest_ns[slot] = self._cause_latest_ns[last]
            for m_idx in self._cause_members[slot]:
                self._item_causes[m_idx] = slot
            self._sim_mat[slot, : self._m] = self._sim_mat[last, : self._m]
            self._sim_mat[: self._m, slot] = self._sim_mat[: self._m, last]
            self._sim_mat[slot, slot] = -2.0
            self._trans_mat[slot, : self._m] = self._trans_mat[last, : self._m]
            self._trans_mat[: self._m, slot] = self._trans_mat[: self._m, last]
            self._trans_mat[slot, slot] = 0.0
            moved = np.where(self._best_partner[: self._m] == last)[0]
            for raw_row in moved:
                self._best_partner[int(raw_row)] = slot
            self._best_partner[slot] = self._best_partner[last]
            self._best_cost[slot] = self._best_cost[last]
            if self._best_partner[slot] == slot:
                self._best_partner[slot] = -1
                self._best_cost[slot] = _INF_COST
        self._cause_sum[last] = 0.0
        self._cause_mu[last] = 0.0
        self._ctx_sum[last] = 0.0
        self._ctx_mu[last] = 0.0
        self._cause_cnt[last] = 0.0
        self._cause_members.pop()
        self._cause_earliest_ns.pop()
        self._cause_latest_ns.pop()
        self._sim_mat[last, : self._m] = -2.0
        self._sim_mat[: self._m, last] = -2.0
        self._trans_mat[last, : self._m] = 0.0
        self._trans_mat[: self._m, last] = 0.0
        self._best_partner[last] = -1
        self._best_cost[last] = _INF_COST
        self._m -= 1

    def _refresh_after_remove(
        self, non_empty_causes: Sequence[int], empty_causes: Sequence[int]
    ) -> None:
        for slot in sorted(empty_causes, reverse=True):
            self._swap_retire_slot(slot)
        if self._m <= 1:
            self._best_partner[: self._m] = -1
            self._best_cost[: self._m] = _INF_COST
            return
        live_affected = [cid for cid in non_empty_causes if cid < self._m]
        for cid in live_affected:
            self._refresh_similarity_row(cid)
        for cid in sorted(set(live_affected) | {min(s, self._m - 1) for s in empty_causes}):
            if cid < self._m:
                self._refresh_stale_partners(cid)
                self._update_row_costs(cid)
        if empty_causes:
            for row in range(self._m):
                if self._best_partner[row] < 0 or self._best_partner[row] >= self._m:
                    costs = self._row_costs(row)
                    partner = int(np.argmin(costs))
                    self._best_partner[row] = partner
                    self._best_cost[row] = costs[partner]

    def remove(self, item_ids: Iterable[str]) -> int:
        """Remove items incrementally in O(K) with exact TCM/transition downdate & swap-retirement."""
        targets = {nonempty_text(item_id, "item_id") for item_id in item_ids}
        if not targets:
            return 0
        with self._lock:
            hit_indices = [self._id_to_idx[tid] for tid in targets if tid in self._id_to_idx]
            if not hit_indices:
                return 0
            hit_set = set(hit_indices)
            affected_causes = {
                self._item_causes[idx] for idx in hit_indices if self._item_causes[idx] >= 0
            }
            for idx in hit_indices:
                assert self._item_vecs is not None
                cid = self._item_causes[idx]
                if cid >= 0:
                    self._downdate_item_transitions(idx, cid)
                    self._cause_sum[cid] -= self._item_vecs[idx].astype(np.float32)
                    self._ctx_sum[cid] -= self._item_ctxs[idx].astype(np.float32)
                    self._cause_cnt[cid] = max(0.0, float(self._cause_cnt[cid] - 1.0))
                self._id_to_idx.pop(self._item_ids[idx], None)
                self._item_causes[idx] = -1
                self._tombstone_count += 1
            if self._recent_items:
                self._recent_items = [r for r in self._recent_items if r not in hit_set]

            empty_causes: list[int] = []
            non_empty_causes: list[int] = []
            for cid in affected_causes:
                remaining = [m_idx for m_idx in self._cause_members[cid] if m_idx not in hit_set]
                self._cause_members[cid] = remaining
                if not remaining:
                    empty_causes.append(cid)
                    continue
                non_empty_causes.append(cid)
                self._cause_mu[cid] = _l2_normalize_vec(self._cause_sum[cid])
                self._ctx_mu[cid] = _l2_normalize_vec(self._ctx_sum[cid])
                times = [self._item_times[m_idx] for m_idx in remaining]
                self._cause_earliest_ns[cid] = min(times)
                self._cause_latest_ns[cid] = max(times)

            self._refresh_after_remove(non_empty_causes, empty_causes)
            if self._tombstone_count > max(64, len(self._item_ids) // 4):
                self._compact_live_items_locked()
            return len(hit_indices)

    def ingest(
        self,
        item_id: str,
        vector: Sequence[float] | NDArray[np.float32] | NDArray[np.float64],
        *,
        occurred_at_ns: int,
        upsert: bool = False,
    ) -> int:
        """Stream one normalized observation into bounded HOT causes and return its cause ID."""
        clean_id = nonempty_text(item_id, "item_id")
        ts_ns = _signed_int(occurred_at_ns, "occurred_at_ns")
        allow_upsert = strict_bool(upsert, "upsert")
        unit_vec = _normalize_vector(vector, self._dimension)
        with self._lock:
            if clean_id in self._id_to_idx:
                if not allow_upsert:
                    raise ValidationError(f"duplicate item_id: {clean_id}")
                return self._upsert_existing(clean_id, unit_vec, ts_ns)
            return self._ingest_normalized(clean_id, unit_vec, ts_ns)

    def _upsert_existing(
        self,
        clean_id: str,
        unit_vec: NDArray[np.float32],
        ts_ns: int,
    ) -> int:
        assert self._item_vecs is not None
        idx = self._id_to_idx[clean_id]
        cid = self._item_causes[idx]
        old_vec = self._item_vecs[idx].astype(np.float32)
        old_ctx = self._item_ctxs[idx].astype(np.float32)
        self._item_vecs[idx] = unit_vec.astype(np.float16)
        self._item_times[idx] = ts_ns
        if cid >= 0:
            blend_weight = 1.0 if idx == 0 else (1.0 - self._context_rho)
            new_ctx = _l2_normalize_vec(old_ctx + blend_weight * (unit_vec - old_vec))
            self._item_ctxs[idx] = new_ctx.astype(np.float16)
            self._cause_sum[cid] += unit_vec - old_vec
            self._cause_mu[cid] = _l2_normalize_vec(self._cause_sum[cid])
            self._ctx_sum[cid] += new_ctx - old_ctx
            self._ctx_mu[cid] = _l2_normalize_vec(self._ctx_sum[cid])
            times = [self._item_times[m_idx] for m_idx in self._cause_members[cid]]
            self._cause_earliest_ns[cid] = min(times)
            self._cause_latest_ns[cid] = max(times)
            self._cause_members[cid].sort(key=lambda m_idx: (self._item_times[m_idx], m_idx))
            self._refresh_similarity_row(cid)
            self._refresh_stale_partners(cid)
            self._update_row_costs(cid)
            return cid
        rebuilt_stream = [
            (clean_id, unit_vec, ts_ns)
            if self._item_ids[pos] == clean_id
            else (
                self._item_ids[pos],
                self._item_vecs[pos].astype(np.float32),
                self._item_times[pos],
            )
            for pos in range(len(self._item_ids))
            if self._item_causes[pos] >= 0 or self._item_ids[pos] == clean_id
        ]
        self._reset_state()
        for entry_id, entry_vec, entry_ts in rebuilt_stream:
            self._ingest_normalized(entry_id, entry_vec, entry_ts)
        return self._item_causes[self._id_to_idx[clean_id]]

    def _ingest_normalized(
        self,
        clean_id: str,
        unit_vec: NDArray[np.float32],
        ts_ns: int,
    ) -> int:
        item_idx = self._append_item(clean_id, unit_vec, ts_ns)
        ctx_vec = self._advance_tcm_context(item_idx, unit_vec)
        self._item_ctxs[item_idx] = ctx_vec.astype(np.float16)
        cid = self._assign_slot(item_idx, unit_vec, ctx_vec, ts_ns)
        self._item_causes[item_idx] = cid
        self._record_transitions(item_idx, cid)
        return cid

    def _advance_tcm_context(
        self, item_idx: int, unit_vec: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        if item_idx == 0:
            self._tcm_ctx = unit_vec.copy()
        else:
            blended = self._context_rho * self._tcm_ctx + (1.0 - self._context_rho) * unit_vec
            self._tcm_ctx = _l2_normalize_vec(blended)
        return self._tcm_ctx.copy()

    def _assign_slot(
        self,
        item_idx: int,
        unit_vec: NDArray[np.float32],
        ctx_vec: NDArray[np.float32],
        ts_ns: int,
    ) -> int:
        if self._m < self._max_causes:
            return self._spawn_open_slot(item_idx, unit_vec, ctx_vec, ts_ns)
        if self._max_causes == 1:
            self._absorb_into_slot(0, item_idx, unit_vec, ctx_vec, ts_ns, update_cache=False)
            return 0

        sims = self._cause_mu @ unit_vec
        absorb_costs = self._absorb_costs(sims)
        best_k = int(np.argmin(absorb_costs))
        min_absorb = float(absorb_costs[best_k])

        merge_a = int(np.argmin(self._best_cost))
        min_merge = float(self._best_cost[merge_a])
        merge_b = int(self._best_partner[merge_a])

        if min_merge < min_absorb:
            target, freed = (merge_a, merge_b) if merge_a < merge_b else (merge_b, merge_a)
            self._merge_and_replace_slot(target, freed, item_idx, unit_vec, ctx_vec, ts_ns)
            return freed
        self._absorb_into_slot(best_k, item_idx, unit_vec, ctx_vec, ts_ns, update_cache=True)
        return best_k

    def _record_transitions(self, item_idx: int, cid: int) -> None:
        if self._lag_window > 0:
            for dist_back, prev_idx in enumerate(reversed(self._recent_items), 1):
                prev_cid = self._item_causes[prev_idx]
                if prev_cid < 0 or prev_cid == cid:
                    continue
                weight = float(self._lag_decay ** (dist_back - 1))
                self._trans_mat[prev_cid, cid] += weight
                self._trans_mat[cid, prev_cid] += self._backward_ratio * weight
                self._item_trans_edges[item_idx].append((prev_idx, weight))
                self._item_trans_in[prev_idx].append((item_idx, weight))
            self._recent_items.append(item_idx)
            if len(self._recent_items) > self._lag_window:
                self._recent_items.pop(0)

    def reinstate(
        self,
        query_vector: Sequence[float] | NDArray[np.float32] | NDArray[np.float64],
        *,
        page_budget: int,
        limit: int,
        thread_chronologically: bool = True,
    ) -> ReinstatementResult:
        """Reconstruct a dual-trace working context within `page_budget` and `limit`."""
        p_budget = positive_int(page_budget, "page_budget")
        k_limit = positive_int(limit, "limit")
        use_threads = strict_bool(thread_chronologically, "thread_chronologically")
        q_vec = _normalize_vector(query_vector, self._dimension)

        with self._lock:
            assert self._item_vecs is not None
            if self._m == 0:
                return ReinstatementResult(
                    items=(),
                    activated_cause_ids=(),
                    paged_count=0,
                    hot_cause_count=0,
                    hot_capacity=self._max_causes,
                )

            c_scores = self._score_causes(q_vec)
            paged, activated = self._page_candidates(c_scores, q_vec, p_budget)
            v_scores = self._item_vecs[paged].astype(np.float32) @ q_vec
            selected_ord = np.argsort(-v_scores, kind="mergesort")[: min(len(paged), k_limit)]

            raw_items = [
                ReinstatedItem(
                    item_id=self._item_ids[paged[int(pos)]],
                    cause_id=self._item_causes[paged[int(pos)]],
                    score=float(v_scores[int(pos)]),
                    occurred_at_ns=self._item_times[paged[int(pos)]],
                )
                for pos in selected_ord
            ]
            if use_threads:
                c_map = {cid: float(c_scores[cid]) for cid in activated}
                delivered = linearize_by_cause_threads(raw_items, cause_scores=c_map)
            else:
                delivered = tuple(raw_items)

            return ReinstatementResult(
                items=delivered,
                activated_cause_ids=tuple(activated),
                paged_count=len(paged),
                hot_cause_count=self._m,
                hot_capacity=self._max_causes,
            )

    def _score_causes(self, q_vec: NDArray[np.float32]) -> NDArray[np.float32]:
        m = self._m
        s_sem = self._cause_mu[:m] @ q_vec
        sc = (1.0 - self._context_weight) * s_sem
        if self._context_weight > 0.0:
            sc = sc + self._context_weight * (self._ctx_mu[:m] @ q_vec)
        if self._transition_weight > 0.0 and m > 1:
            k_top = min(_TOP_SPREAD_K, m)
            top_k = np.argpartition(-s_sem, k_top - 1)[:k_top]
            tr_sub = self._trans_mat[top_k, :m]
            row_sums = tr_sub.sum(axis=1, keepdims=True)
            if bool(np.any(row_sums > 0.0)):
                tr_norm = np.divide(
                    tr_sub, row_sums, out=np.zeros_like(tr_sub), where=row_sums > 0.0
                )
                logits = np.exp((s_sem[top_k] - s_sem[top_k].max()) / _SOFTMAX_TEMP)
                weights = logits / np.maximum(logits.sum(), np.float32(1e-9))
                sc = sc + self._transition_weight * (weights @ tr_norm)
        return np.asarray(sc, dtype=np.float32)

    def _page_candidates(
        self,
        c_scores: NDArray[np.float32],
        q_vec: NDArray[np.float32],
        page_budget: int,
    ) -> tuple[list[int], list[int]]:
        ord_c = np.argsort(-c_scores, kind="mergesort")
        cause_order = [int(raw_cid) for raw_cid in ord_c]
        if self._contiguity_radius == 0:
            base_budget = page_budget
        else:
            reserved = min(page_budget // 4, 2 * self._contiguity_radius * self._contiguity_anchors)
            base_budget = max(1, page_budget - reserved)

        paged: list[int] = []
        seen: set[int] = set()
        self._fill_from_causes(cause_order, base_budget, paged, seen)

        if self._contiguity_radius > 0 and paged and len(paged) < page_budget:
            self._expand_temporal_contiguity(paged, seen, q_vec, page_budget)
            self._fill_from_causes(cause_order, page_budget, paged, seen)

        activated: list[int] = []
        seen_c: set[int] = set()
        for item_idx in paged:
            cid = self._item_causes[item_idx]
            if cid not in seen_c:
                seen_c.add(cid)
                activated.append(cid)
        return paged, activated

    def _fill_from_causes(
        self,
        cause_order: Sequence[int],
        budget: int,
        paged: list[int],
        seen: set[int],
    ) -> None:
        if len(paged) >= budget or not cause_order:
            return
        # Cause-proportional round-robin sampling so secondary causes aren't starved.
        cursors: list[int] = [0] * len(cause_order)
        active = True
        while active and len(paged) < budget:
            active = False
            for pos, cid in enumerate(cause_order):
                members = self._cause_members[cid]
                idx_pos = cursors[pos]
                while idx_pos < len(members) and members[idx_pos] in seen:
                    idx_pos += 1
                cursors[pos] = idx_pos
                if idx_pos < len(members):
                    item_idx = members[idx_pos]
                    cursors[pos] = idx_pos + 1
                    paged.append(item_idx)
                    seen.add(item_idx)
                    active = True
                    if len(paged) >= budget:
                        return

    def _expand_temporal_contiguity(
        self,
        paged: list[int],
        seen: set[int],
        q_vec: NDArray[np.float32],
        page_budget: int,
    ) -> None:
        assert self._item_vecs is not None
        v_scores = self._item_vecs[paged].astype(np.float32) @ q_vec
        anchor_ord = np.argsort(-v_scores, kind="mergesort")[: self._contiguity_anchors]
        anchors = [paged[int(pos)] for pos in anchor_ord]
        deltas = _contiguity_deltas(self._contiguity_radius)
        # Chronologically order active items by occurred_at_ns so temporal contiguity
        # reflects real event time rather than insertion order.
        active_indices = [i for i in range(len(self._item_ids)) if self._item_causes[i] >= 0]
        active_indices.sort(key=lambda i: (self._item_times[i], i))
        pos_of = {idx: pos for pos, idx in enumerate(active_indices)}
        n_total = len(active_indices)
        for anchor_idx in anchors:
            anchor_pos = pos_of.get(anchor_idx)
            if anchor_pos is None:
                continue
            for delta in deltas:
                neighbor_pos = anchor_pos + delta
                if 0 <= neighbor_pos < n_total:
                    neighbor = active_indices[neighbor_pos]
                    if neighbor not in seen:
                        paged.append(neighbor)
                        seen.add(neighbor)
                        if len(paged) >= page_budget:
                            return

    def _append_item(self, item_id: str, unit_vec: NDArray[np.float32], ts_ns: int) -> int:
        assert self._item_vecs is not None
        idx = len(self._item_ids)
        if idx >= self._item_vecs.shape[0]:
            new_rows = self._item_vecs.shape[0] * 2
            if self._cold_store_path is None:
                grown: NDArray[np.float16] = np.zeros((new_rows, self._dimension), dtype=np.float16)
                grown[:idx] = self._item_vecs[:idx]
                self._item_vecs = grown
            else:
                existing = np.array(self._item_vecs[:idx], dtype=np.float16, copy=True)
                self._close_cold_vecs_locked()
                self._item_vecs = self._alloc_cold_vecs(new_rows)
                self._item_vecs[:idx] = existing
            grown_ctxs: NDArray[np.float16] = np.zeros(
                (new_rows, self._dimension), dtype=np.float16
            )
            grown_ctxs[:idx] = self._item_ctxs[:idx]
            self._item_ctxs = grown_ctxs
        self._item_vecs[idx] = unit_vec.astype(np.float16)
        self._item_ids.append(item_id)
        self._item_times.append(ts_ns)
        self._item_causes.append(-1)
        self._item_trans_edges.append([])
        self._item_trans_in.append([])
        self._id_to_idx[item_id] = idx
        return idx

    def _spawn_open_slot(
        self,
        item_idx: int,
        unit_vec: NDArray[np.float32],
        ctx_vec: NDArray[np.float32],
        ts_ns: int,
    ) -> int:
        slot = self._m
        self._cause_sum[slot] = unit_vec
        self._cause_mu[slot] = unit_vec
        self._ctx_sum[slot] = ctx_vec
        self._ctx_mu[slot] = ctx_vec
        self._cause_cnt[slot] = 1.0
        self._cause_members.append([item_idx])
        self._cause_earliest_ns.append(ts_ns)
        self._cause_latest_ns.append(ts_ns)
        if slot > 0:
            sims = self._cause_mu[:slot] @ unit_vec
            self._sim_mat[slot, :slot] = sims
            self._sim_mat[:slot, slot] = sims
        self._sim_mat[slot, slot] = -2.0
        self._m += 1
        if self._m > 1:
            self._update_row_costs(slot)
        return slot

    def _absorb_costs(self, sims: NDArray[np.float32]) -> NDArray[np.float32]:
        dist = 1.0 - sims
        if self._mode == "fan_ward":
            return np.asarray(
                (self._cause_cnt / np.sqrt(self._cause_cnt + 1.0)) * dist, dtype=np.float32
            )
        if self._mode == "ward":
            return np.asarray((self._cause_cnt / (self._cause_cnt + 1.0)) * dist, dtype=np.float32)
        return np.asarray(dist, dtype=np.float32)

    def _absorb_into_slot(
        self,
        slot: int,
        item_idx: int,
        unit_vec: NDArray[np.float32],
        ctx_vec: NDArray[np.float32],
        ts_ns: int,
        *,
        update_cache: bool,
    ) -> None:
        self._cause_sum[slot] += unit_vec
        self._cause_mu[slot] = _l2_normalize_vec(self._cause_sum[slot])
        self._ctx_sum[slot] += ctx_vec
        self._ctx_mu[slot] = _l2_normalize_vec(self._ctx_sum[slot])
        self._cause_cnt[slot] += 1.0
        self._insert_sorted_member(slot, item_idx, ts_ns)
        if update_cache:
            self._refresh_similarity_row(slot)
            self._refresh_stale_partners(slot)
            self._update_row_costs(slot)

    def _merge_and_replace_slot(
        self,
        target: int,
        freed: int,
        new_item_idx: int,
        unit_vec: NDArray[np.float32],
        ctx_vec: NDArray[np.float32],
        ts_ns: int,
    ) -> None:
        self._cause_sum[target] += self._cause_sum[freed]
        self._cause_mu[target] = _l2_normalize_vec(self._cause_sum[target])
        self._ctx_sum[target] += self._ctx_sum[freed]
        self._ctx_mu[target] = _l2_normalize_vec(self._ctx_sum[target])
        self._cause_cnt[target] += self._cause_cnt[freed]
        for idx in self._cause_members[freed]:
            self._item_causes[idx] = target
        merged = self._cause_members[target] + self._cause_members[freed]
        merged.sort(key=lambda idx: (self._item_times[idx], idx))
        self._cause_members[target] = merged
        self._cause_earliest_ns[target] = min(
            self._cause_earliest_ns[target], self._cause_earliest_ns[freed]
        )
        self._cause_latest_ns[target] = max(
            self._cause_latest_ns[target], self._cause_latest_ns[freed]
        )

        self._trans_mat[target, :] += self._trans_mat[freed, :]
        self._trans_mat[:, target] += self._trans_mat[:, freed]
        self._trans_mat[target, target] = 0.0
        self._trans_mat[freed, :] = 0.0
        self._trans_mat[:, freed] = 0.0

        self._cause_sum[freed] = unit_vec
        self._cause_mu[freed] = unit_vec
        self._ctx_sum[freed] = ctx_vec
        self._ctx_mu[freed] = ctx_vec
        self._cause_cnt[freed] = 1.0
        self._cause_members[freed] = [new_item_idx]
        self._cause_earliest_ns[freed] = ts_ns
        self._cause_latest_ns[freed] = ts_ns

        self._refresh_similarity_row(target)
        self._refresh_similarity_row(freed)
        self._refresh_stale_partners(target)
        self._refresh_stale_partners(freed)
        self._update_row_costs(target)
        self._update_row_costs(freed)

    def _insert_sorted_member(self, slot: int, item_idx: int, ts_ns: int) -> None:
        members = self._cause_members[slot]
        if not members or ts_ns >= self._cause_latest_ns[slot]:
            members.append(item_idx)
        else:
            members.append(item_idx)
            members.sort(key=lambda idx: (self._item_times[idx], idx))
        if ts_ns < self._cause_earliest_ns[slot]:
            self._cause_earliest_ns[slot] = ts_ns
        if ts_ns > self._cause_latest_ns[slot]:
            self._cause_latest_ns[slot] = ts_ns

    def _refresh_similarity_row(self, slot: int) -> None:
        sims = self._cause_mu[: self._m] @ self._cause_mu[slot]
        self._sim_mat[slot, : self._m] = sims
        self._sim_mat[: self._m, slot] = sims
        self._sim_mat[slot, slot] = -2.0

    def _row_costs(self, row: int) -> NDArray[np.float32]:
        dist = 1.0 - self._sim_mat[row, : self._m]
        weights = _pair_weight(self._cause_cnt[row], self._cause_cnt[: self._m], self._mode)
        costs = weights * dist
        costs[row] = _INF_COST
        return costs

    def _update_row_costs(self, row: int) -> None:
        costs = self._row_costs(row)
        partner = int(np.argmin(costs))
        self._best_partner[row] = partner
        self._best_cost[row] = costs[partner]
        better = costs < self._best_cost[: self._m]
        better[row] = False
        if bool(np.any(better)):
            self._best_cost[: self._m] = np.where(better, costs, self._best_cost[: self._m])
            self._best_partner[: self._m] = np.where(better, row, self._best_partner[: self._m])

    def _refresh_stale_partners(self, stale_id: int) -> None:
        affected = np.where(self._best_partner[: self._m] == stale_id)[0]
        for raw_row in affected:
            row = int(raw_row)
            costs = self._row_costs(row)
            partner = int(np.argmin(costs))
            self._best_partner[row] = partner
            self._best_cost[row] = costs[partner]
