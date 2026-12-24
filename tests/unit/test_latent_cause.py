"""Unit tests for the pure `LatentCauseIndex` (`BLCI-DT`) cognitive kernel."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from sensemem import (
    EmbedTask,
    Memory,
    MemorySettings,
    Modality,
    ModelInput,
    RetrievalMode,
)
from sensemem.exceptions import StorageError, ValidationError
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


def test_cmr_temporal_context_and_contiguity_rescue_orthogonal_neighbor() -> None:
    dim = 16
    base_idx = LatentCauseIndex(
        max_causes=7,
        dimension=dim,
        mode="fan_ward",
        context_weight=0.0,
        transition_weight=0.0,
        contiguity_radius=0,
    )
    cmr_idx = LatentCauseIndex(
        max_causes=7,
        dimension=dim,
        mode="fan_ward",
        context_rho=0.65,
        context_weight=0.20,
        transition_weight=0.12,
        contiguity_radius=1,
        contiguity_anchors=4,
    )

    stream: list[tuple[str, list[float], int]] = [
        ("anchor_event", _basis(dim, 0), 100),
        ("adjacent_cross_modal", _basis(dim, 15), 200),
    ]
    # Add 5 large distractor clusters (8 items each) on orthogonal dims 1..5 so capacity 7 is tight.
    for i in range(40):
        d = 1 + (i % 5)
        vec = _basis(dim, d)
        vec[6] = 0.05 * ((i % 3) + 1)
        stream.append((f"dist_{i}", vec, 300 + i * 100))

    for item_id, vec, ts in stream:
        base_idx.ingest(item_id, vec, occurred_at_ns=ts)
        cmr_idx.ingest(item_id, vec, occurred_at_ns=ts)

    query = _basis(dim, 0)
    query[1] = 0.35
    base_res = base_idx.reinstate(query, page_budget=8, limit=8, thread_chronologically=False)
    cmr_res = cmr_idx.reinstate(query, page_budget=8, limit=8, thread_chronologically=False)

    assert "anchor_event" in {it.item_id for it in cmr_res.items}
    assert "adjacent_cross_modal" in {it.item_id for it in cmr_res.items}
    assert "adjacent_cross_modal" not in {it.item_id for it in base_res.items}


def test_upsert_remove_rebuild_signed_timestamps_and_concurrency() -> None:
    index = LatentCauseIndex(max_causes=4, dimension=4, mode="fan_ward")
    index.ingest("old_hist", _basis(4, 0), occurred_at_ns=-86_400_000_000_000)
    index.ingest("mid", _basis(4, 1), occurred_at_ns=10)
    index.ingest("mid", _basis(4, 2), occurred_at_ns=20, upsert=True)
    assert index.total_items == 2
    assert index.remove(["old_hist", "nonexistent"]) == 1
    assert index.total_items == 1
    assert index.cause_of("old_hist") is None

    rebuilt = index.rebuild(
        [
            ("k0", _basis(4, 0), 100),
            ("k1", _basis(4, 1), 200),
            ("k2", _basis(4, 2), 300),
        ]
    )
    assert rebuilt == 3

    def _worker(tid: int) -> list[str]:
        for step in range(10):
            vec = _basis(4, (tid + step) % 4)
            index.ingest(f"w_{tid}_{step}", vec, occurred_at_ns=1_000 + tid * 50 + step)
        res = index.reinstate(_basis(4, tid % 4), page_budget=8, limit=4)
        return [item.item_id for item in res.items]

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(_worker, range(4)))
    assert all(out for out in outputs)
    assert index.total_items == 43
    index.clear()
    assert index.total_items == 0
    assert index.hot_cause_count == 0


class _TopicEmbedder:
    embedding_model = "latent-cause-test-v1"
    embedding_space = "latent-cause-test-v1:8"
    embedding_dimension = 8
    embedding_capabilities = frozenset({Modality.TEXT})

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        del task
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            text = (item.text or "").lower()
            vec = [0.0] * 8
            if "atlas" in text:
                vec[0] = 1.0
                if "old" in text:
                    vec[1] = 0.35
            elif "cooking" in text:
                vec[2] = 1.0
            else:
                vec[3] = 1.0
            vectors.append(tuple(vec))
        return tuple(vectors)

    def close(self) -> None:
        pass


def test_memory_runtime_wiring_add_search_delete_reopen_and_threading(tmp_path: Path) -> None:
    store_dir = tmp_path / "lci_store"
    settings = MemorySettings(
        retrieval_mode=RetrievalMode.DENSE,
        minimum_relevance=0.0,
        enable_default_plugins=False,
        latent_cause_max_causes=2,
        latent_cause_page_budget=8,
        latent_cause_thread_chronologically=True,
    )
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 2, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 3, tzinfo=timezone.utc)

    with Memory(data_dir=store_dir, embedder=_TopicEmbedder(), settings=settings) as mem:
        rec_old = mem.add("Atlas launch old draft", occurred_at=t0)
        rec_cook = mem.add("Cooking recipe distractor", occurred_at=t1)
        rec_keep = mem.add("Cooking pasta keep", occurred_at=t1)
        rec_new = mem.add("Atlas launch new plan", occurred_at=t2)

        with pytest.raises(StorageError):
            Memory(data_dir=store_dir, embedder=_TopicEmbedder(), settings=settings)

        page = mem.search("Atlas", limit=4)
        hit_ids = [hit.id for hit in page.hits]
        assert rec_old.id in hit_ids
        assert rec_new.id in hit_ids
        # Thread A chronological linearization places old state before new state.
        assert hit_ids.index(rec_old.id) < hit_ids.index(rec_new.id)

        assert mem.delete(rec_cook.id) is True

    # Reopen on same directory must hydrate LatentCauseIndex cleanly from SQLite embeddings.
    with Memory(data_dir=store_dir, embedder=_TopicEmbedder(), settings=settings) as reopened:
        page_reopened = reopened.search("Atlas", limit=4)
        reopened_ids = [hit.id for hit in page_reopened.hits]
        assert rec_cook.id not in reopened_ids
        assert rec_keep.id in reopened_ids or len(reopened_ids) >= 2
        assert reopened._latent_cause is not None
        assert reopened._latent_cause.cause_of(rec_old.id) == reopened._latent_cause.cause_of(
            rec_new.id
        )
        assert [rec_old.id, rec_new.id] == [
            mid for mid in reopened_ids if mid in {rec_old.id, rec_new.id}
        ]


def test_incremental_remove_no_tombstone_resurrection_or_trans_mat_corruption(
    tmp_path: Path,
) -> None:
    idx = LatentCauseIndex(
        max_causes=6,
        dimension=4,
        lag_window=3,
        cold_store_path=tmp_path / "cold_vecs.mmap",
    )
    idx.ingest("a1", [1.0, 0.0, 0.0, 0.0], occurred_at_ns=1)
    idx.ingest("a2", [0.99, 0.05, 0.0, 0.0], occurred_at_ns=2)
    idx.ingest("b1", [0.0, 1.0, 0.0, 0.0], occurred_at_ns=3)
    idx.ingest("c1", [0.0, 0.0, 1.0, 0.0], occurred_at_ns=4)
    idx.ingest("a3", [0.98, 0.08, 0.0, 0.0], occurred_at_ns=5)
    a3_idx = idx._id_to_idx["a3"]

    assert idx.remove(["a3"]) == 1
    assert idx.cause_of("a3") is None
    assert idx.total_items == 4
    assert a3_idx not in idx._recent_items

    # Slot -1 is unused (max_causes=6), so removing a3 must never corrupt row -1 via tombstone -1.
    before_last_row = idx._trans_mat[-1].copy()
    assert np.all(before_last_row == 0.0)
    idx.ingest("d1", [0.0, 0.0, 0.0, 1.0], occurred_at_ns=6)
    assert np.allclose(idx._trans_mat[-1], before_last_row)

    singleton = next(
        key
        for key in ("a1", "a2", "b1", "c1", "d1")
        if (cid := idx.cause_of(key)) is not None and len(idx._cause_members[cid]) == 1
    )
    idx.remove([singleton])
    assert idx.cause_of("a3") is None
    assert idx.total_items == 4
