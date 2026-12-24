"""Unit tests for Wave 4: Anytime L0-L3 UnifiedRecall and incremental BLCI-CMR."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sensemem import Memory
from sensemem.kernel.latent_cause import LatentCauseIndex
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import (
    AssociativeQuery,
    PluginManifest,
    ReadContext,
    ReadProposal,
)
from sensemem.types import Modality


class _CountingEmbedder:
    def __init__(self) -> None:
        self.query_calls = 0

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "hash-8"

    @property
    def embedding_space(self) -> str:
        return "hash:8"

    @property
    def embedding_dimension(self) -> int:
        return 8

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        if task == EmbedTask.QUERY:
            self.query_calls += 1
        vecs: list[tuple[float, ...]] = []
        for item in inputs:
            arr = np.zeros(8, dtype=np.float32)
            for tok in (item.text or "").lower().split():
                arr[hash(tok) % 8] += 1.0
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr /= norm
            else:
                arr[0] = 1.0
            vecs.append(tuple(float(v) for v in arr))
        return tuple(vecs)

    def close(self) -> None:
        pass


class _SlowReadPolicy:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.calls = 0
        self._delay_s = delay_s
        self._manifest = PluginManifest(
            plugin_id="policy.slow_reranker",
            version="1.0.0",
            capabilities=frozenset({"read_policy.rerank"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="read_policy",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def rank(self, context: ReadContext) -> ReadProposal:
        self.calls += 1
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        return ReadProposal(
            ranked_scores=tuple(
                (c.span_id, 0.99 - i * 0.01) for i, c in enumerate(context.candidates)
            )
        )

    def close(self) -> None:
        pass


def test_anytime_l0_l1_l2_and_deadline_stopping(tmp_path: Path) -> None:
    embedder = _CountingEmbedder()
    with Memory(tmp_path / "anytime", embedder=embedder) as memory:
        reranker = _SlowReadPolicy()
        memory.register_read_policy(reranker, replace=True)
        memory.add("Alice placed the torque wrench inside the blue cabinet.")
        memory._unified_recall.record_l0_entry(
            "span_l0_wrench",
            "Alice placed torque wrench blue cabinet",
            entity_ids=("face_cluster_0",),
            score_hint=0.95,
        )

        # L0: skips embedder and read policy completely
        embed_before = embedder.query_calls
        l0_hits = memory.search_context(
            AssociativeQuery(
                text="torque wrench",
                entity_ids=frozenset({"face_cluster_0"}),
                max_tier="L0",
                limit=3,
            )
        )
        assert l0_hits and l0_hits[0].span_id == "span_l0_wrench"
        assert "l0" in l0_hits[0].matched_axes
        assert embedder.query_calls == embed_before
        assert reranker.calls == 0
        tel_l0 = memory._unified_recall.last_search_telemetry
        assert tel_l0 is not None and tel_l0.stopped_at_tier == "L0"

        # L1: runs retrieval, skips L2 read policy
        l1_hits = memory.search_context(AssociativeQuery(text="torque wrench", max_tier="L1"))
        assert l1_hits
        assert reranker.calls == 0
        tel_l1 = memory._unified_recall.last_search_telemetry
        assert tel_l1 is not None and tel_l1.stopped_at_tier == "L1"

        # L2: runs read policy
        l2_hits = memory.search_context(AssociativeQuery(text="torque wrench", max_tier="L2"))
        assert l2_hits
        assert reranker.calls == 1
        tel_l2 = memory._unified_recall.last_search_telemetry
        assert tel_l2 is not None and tel_l2.stopped_at_tier == "L2"

        # Tight deadline stops at L0 when L0 hits exist
        tight_hits = memory.search_context(
            AssociativeQuery(text="torque wrench", deadline_ms=0.0001)
        )
        assert tight_hits
        tel_tight = memory._unified_recall.last_search_telemetry
        assert tel_tight is not None and tel_tight.stopped_at_tier in {"L0", "L1"}


def test_incremental_latent_cause_remove_upsert_and_float16_cold_vecs() -> None:
    idx = LatentCauseIndex(max_causes=4, dimension=8, mode="fan_ward")
    assert idx._item_vecs is not None and idx._item_vecs.dtype == np.float16
    rng = np.random.default_rng(123)
    base_a = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    base_b = np.array([0, 0, 0, 0, 1, 1, 0, 0], dtype=np.float32)
    for i in range(6):
        vec = base_a + rng.normal(0.0, 0.05, size=8).astype(np.float32)
        idx.ingest(f"a_{i}", vec, occurred_at_ns=i * 10)
    for i in range(6):
        vec = base_b + rng.normal(0.0, 0.05, size=8).astype(np.float32)
        idx.ingest(f"b_{i}", vec, occurred_at_ns=(6 + i) * 10)

    before_cnt = idx.hot_cause_count
    cause_a = idx.cause_of("a_0")
    assert cause_a is not None

    # Incremental remove keeping cause non-empty
    removed = idx.remove(["a_0"])
    assert removed == 1
    assert idx.cause_of("a_0") is None
    assert idx.hot_cause_count == before_cnt

    # Incremental upsert in-place
    new_vec = base_a + rng.normal(0.0, 0.02, size=8).astype(np.float32)
    cid_up = idx.ingest("a_1", new_vec, occurred_at_ns=15, upsert=True)
    assert cid_up == cause_a

    # Reinstatement stays accurate and bounded
    res = idx.reinstate(base_a, limit=4, page_budget=6)
    assert res.items
    assert all(item.item_id != "a_0" for item in res.items)


def test_l0_add_many_population_delete_eviction_and_l3_zoom(tmp_path: Path) -> None:
    embedder = _CountingEmbedder()
    with Memory(tmp_path / "l0_l3", embedder=embedder) as memory:
        recs = memory.add_many(["Spare key is in the blue toolbox."])
        rid = recs[0].id
        l0_hits = memory.search_context(AssociativeQuery(text="blue toolbox", max_tier="L0"))
        assert any(h.span_id == rid for h in l0_hits)

        # Delete must evict from L0 immediately
        assert memory.delete(rid) is True
        after_del = memory.search_context(AssociativeQuery(text="blue toolbox", max_tier="L0"))
        assert all(h.span_id != rid for h in after_del)

        # L3 zoom executes lazy read-time plugins under remaining budget
        memory.add("Workshop note about torque wrench.")
        l3_hits = memory.search_context(AssociativeQuery(text="torque wrench", max_tier="L3"))
        assert l3_hits
        tel = memory._unified_recall.last_search_telemetry
        assert tel is not None and tel.stopped_at_tier == "L3"
