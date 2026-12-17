"""Unit tests for the pure `LatentCauseIndex` (`BLCI-DT`) cognitive kernel."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sensemem.exceptions import ValidationError
from sensemem.kernel.latent_cause import (
    LatentCauseIndex,
    ReinstatedItem,
    linearize_by_cause_threads,
)


def _basis(dim: int, idx: int, scale: float = 1.0) -> list[float]:
    vec = [0.0] * dim
    vec[idx] = scale
    return vec


def test_bounded_hot_capacity_and_validation() -> None:
    index = LatentCauseIndex(max_causes=15, dimension=8, mode="fan_ward")
    rng = np.random.default_rng(7)
    for i in range(300):
        vec = rng.normal(size=8).astype(np.float32)
        cid = index.ingest(f"item_{i}", vec, occurred_at_ns=1_000 + i * 10)
        assert 0 <= cid < 15
        assert index.hot_cause_count <= 15

    assert index.hot_cause_count == 15
    assert index.total_items == 300
    assert sum(cause.count for cause in index.causes()) == 300

    with pytest.raises(ValidationError, match="duplicate"):
        index.ingest("item_0", _basis(8, 0), occurred_at_ns=9_999)
    with pytest.raises(ValidationError, match="dimension"):
        index.ingest("bad_dim", [1.0, 0.0], occurred_at_ns=9_999)
    with pytest.raises(ValidationError, match="finite"):
        index.ingest("bad_nan", [float("nan")] + [0.0] * 7, occurred_at_ns=9_999)
    with pytest.raises(ValidationError, match="norm"):
        index.ingest("bad_zero", [0.0] * 8, occurred_at_ns=9_999)
    with pytest.raises(ValidationError, match="mode"):
        LatentCauseIndex(max_causes=4, dimension=8, mode="invalid")  # type: ignore[arg-type]


def test_single_cause_capacity_and_empty_reinstate() -> None:
    index = LatentCauseIndex(max_causes=1, dimension=4, mode="fan_ward")
    empty_res = index.reinstate(_basis(4, 0), page_budget=8, limit=4)
    assert empty_res.items == ()
    assert empty_res.paged_count == 0
    assert empty_res.hot_cause_count == 0
    assert empty_res.hot_capacity == 1

    assert index.ingest("a", _basis(4, 0), occurred_at_ns=10) == 0
    assert index.ingest("b", _basis(4, 1), occurred_at_ns=20) == 0
    assert index.ingest("c", _basis(4, 2), occurred_at_ns=30) == 0
    assert index.hot_cause_count == 1
    assert index.max_cause_size == 3
    assert index.cause_of("b") == 0
    assert index.cause_of("missing") is None

    res = index.reinstate(_basis(4, 1), page_budget=3, limit=2, thread_chronologically=False)
    assert res.items[0].item_id == "b"


def test_fan_ward_prevents_cosine_hub_collapse_and_retains_novel_events() -> None:
    dim = 16
    cap = 6
    rng = np.random.default_rng(42)

    fan_idx = LatentCauseIndex(max_causes=cap, dimension=dim, mode="fan_ward")
    cos_idx = LatentCauseIndex(max_causes=cap, dimension=dim, mode="cosine")

    # 80 observations from a drifting noisy hub + 4 distinct orthogonal topical episodes at the tail
    hub_center = np.zeros(dim, dtype=np.float64)
    hub_center[0] = 1.0
    for i in range(80):
        noisy = hub_center + 0.15 * rng.normal(size=dim)
        fan_idx.ingest(f"hub_{i}", noisy, occurred_at_ns=i * 100)
        cos_idx.ingest(f"hub_{i}", noisy, occurred_at_ns=i * 100)

    novel_ids = []
    for j in range(4):
        vec = _basis(dim, 1 + j)
        item_id = f"novel_{j}"
        novel_ids.append((item_id, vec))
        ts = (100 + j) * 100
        fan_idx.ingest(item_id, vec, occurred_at_ns=ts)
        cos_idx.ingest(item_id, vec, occurred_at_ns=ts)

    assert fan_idx.max_cause_size < cos_idx.max_cause_size

    fan_hits = sum(
        1
        for nid, qvec in novel_ids
        if any(
            item.item_id == nid for item in fan_idx.reinstate(qvec, page_budget=6, limit=4).items
        )
    )
    cos_hits = sum(
        1
        for nid, qvec in novel_ids
        if any(
            item.item_id == nid for item in cos_idx.reinstate(qvec, page_budget=6, limit=4).items
        )
    )
    assert fan_hits == 4
    assert fan_hits >= cos_hits


def test_chronological_cause_thread_linearization_fixes_update_scrambling() -> None:
    dim = 4
    index = LatentCauseIndex(max_causes=2, dimension=dim, mode="fan_ward")

    # Thread A (knowledge update along dim 0): old state at t=10, new state at t=100
    old_vec = [math.cos(0.35), math.sin(0.35), 0.0, 0.0]
    new_vec = [1.0, 0.0, 0.0, 0.0]
    # Thread B (unrelated distractor happening BETWEEN t=10 and t=100 along dim 2)
    dist_vec = [0.25, 0.0, math.sqrt(1.0 - 0.25 * 0.25), 0.0]

    c_old = index.ingest("atlas_old", old_vec, occurred_at_ns=10)
    c_dist = index.ingest("cooking_distractor", dist_vec, occurred_at_ns=50)
    c_new = index.ingest("atlas_new", new_vec, occurred_at_ns=100)

    assert c_old == c_new
    assert c_dist != c_old

    query = [0.98, 0.15, 0.10, 0.0]
    flat = index.reinstate(query, page_budget=3, limit=3, thread_chronologically=False)
    assert [it.item_id for it in flat.items] == [
        "atlas_new",
        "atlas_old",
        "cooking_distractor",
    ]

    threaded = index.reinstate(query, page_budget=3, limit=3, thread_chronologically=True)
    assert [it.item_id for it in threaded.items] == [
        "atlas_old",
        "atlas_new",
        "cooking_distractor",
    ]


def test_linearize_by_cause_threads_ranks_threads_by_peak_and_sorts_within() -> None:
    items = [
        ReinstatedItem(item_id="t2_new", cause_id=2, score=0.95, occurred_at_ns=300),
        ReinstatedItem(item_id="t1_only", cause_id=1, score=0.80, occurred_at_ns=200),
        ReinstatedItem(item_id="t2_old", cause_id=2, score=0.60, occurred_at_ns=100),
    ]
    out = linearize_by_cause_threads(items, cause_scores={1: 0.90, 2: 0.70})
    assert [it.item_id for it in out] == ["t2_old", "t2_new", "t1_only"]
