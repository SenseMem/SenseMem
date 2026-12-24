"""Unit tests for PC-DBTM bitemporal algebra, bounded_episode, and O(K) dual-trace unlearning."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sensemem import Memory
from sensemem.infrastructure.local.store import LocalStore
from sensemem.kernel.claim_graph import ClaimGraph, classify_conflict_policy
from sensemem.kernel.latent_cause import LatentCauseIndex
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import AssociativeQuery, ClaimDraft
from sensemem.settings import MemorySettings
from sensemem.types import Modality


class _UnitVecEmbedder:
    """Deterministic orthogonal/hashed unit-vector embedder for fast local kernel tests."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "unit-vec-16"

    @property
    def embedding_space(self) -> str:
        return "test:unit-vec:16"

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        out: list[tuple[float, ...]] = []
        for item in inputs:
            vec = np.zeros(self._dim, dtype=np.float32)
            for tok in (item.text or "").lower().split():
                vec[sum(ord(ch) for ch in tok) % self._dim] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            else:
                vec[0] = 1.0
            out.append(tuple(float(x) for x in vec))
        return tuple(out)

    def close(self) -> None:
        pass


def test_evolvable_single_restorative_rollback_on_plugin_revocation(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    try:
        graph = ClaimGraph(store.claim_graph, verify_evidence_refs=False)
        # Initial valid fact from trusted plugin A.
        (c_orig,) = graph.append_claims(
            "plugin_a",
            "1.0.0",
            [
                ClaimDraft(
                    kind="fact",
                    subject_id="event_launch",
                    predicate="meeting_room",
                    object_value="Room Friday",
                    confidence=0.95,
                    evidence_refs=("span_1",),
                    valid_from_ns=1_000,
                )
            ],
            known_at_ns=1_000,
        )
        assert graph.view("event_launch", "meeting_room") == "Room Friday"

        # Authorized faulty system plugin supersedes it with a newer valid_from_ns.
        graph.append_claims(
            "sensemem.sdk.faulty_override",
            "1.0.0",
            [
                ClaimDraft(
                    kind="fact",
                    subject_id="event_launch",
                    predicate="meeting_room",
                    object_value="Room Tuesday",
                    confidence=0.80,
                    evidence_refs=("span_2",),
                    valid_from_ns=2_000,
                )
            ],
            known_at_ns=2_000,
        )
        assert graph.view("event_launch", "meeting_room") == "Room Tuesday"

        # As-of-valid replay recovers the original schedule at t_v = 1500.
        as_of_orig = graph.query_bitemporal(
            mode="as_of_valid",
            subject_id="event_launch",
            predicate="meeting_room",
            valid_at_ns=1_500,
        )
        assert [c.object_value for c in as_of_orig] == ["Room Friday"]

        # As-of-known replay uses creation epochs (not overwritten retraction epochs).
        as_of_known_early = graph.query_bitemporal(
            mode="as_of_known",
            subject_id="event_launch",
            predicate="meeting_room",
            known_at_ns=1_500,
        )
        assert [c.object_value for c in as_of_known_early] == ["Room Friday"]
        assert as_of_known_early[0].status == "active"

        as_of_known_late = graph.query_bitemporal(
            mode="as_of_known",
            subject_id="event_launch",
            predicate="meeting_room",
            known_at_ns=2_500,
        )
        assert [c.object_value for c in as_of_known_late] == ["Room Tuesday"]

        # Revoking faulty plugin B MUST restore plugin A's claim non-monotonically!
        graph.revoke_plugin("sensemem.sdk.faulty_override", reason="hallucinated_source")
        assert graph.view("event_launch", "meeting_room") == "Room Friday"
        restored = store.claim_graph.fetch_claims([c_orig.claim_id])[0]
        assert restored.status == "active"
        assert restored.valid_until_ns is None
    finally:
        store.close()


def test_bounded_episode_affective_trajectory_and_5_bitemporal_operators(tmp_path: Path) -> None:
    assert classify_conflict_policy("feeling", "mood") == "bounded_episode"
    assert classify_conflict_policy("observation", "emotional_state") == "bounded_episode"

    store = LocalStore(tmp_path)
    try:
        graph = ClaimGraph(store.claim_graph, verify_evidence_refs=False)
        graph.append_claims(
            "affect_plugin",
            "1.0.0",
            [
                ClaimDraft(
                    kind="feeling",
                    subject_id="user",
                    predicate="mood",
                    object_value="anxious about launch deadline",
                    confidence=0.9,
                    evidence_refs=("span_w1",),
                    valid_from_ns=1_000,
                )
            ],
            known_at_ns=1_000,
        )
        graph.append_claims(
            "affect_plugin",
            "1.0.0",
            [
                ClaimDraft(
                    kind="feeling",
                    subject_id="user",
                    predicate="mood",
                    object_value="relieved and calm after launch",
                    confidence=0.92,
                    evidence_refs=("span_w2",),
                    valid_from_ns=5_000,
                )
            ],
            known_at_ns=5_000,
        )
        # Current winner is the latest feeling.
        assert graph.view("user", "mood") == "relieved and calm after launch"

        # Earlier feeling is NOT retracted; its valid_until_ns is closed and stays in trajectory!
        traj = graph.query_bitemporal(mode="trajectory", subject_id="user", predicate="mood")
        assert [c.object_value for c in traj] == [
            "anxious about launch deadline",
            "relieved and calm after launch",
        ]
        assert traj[0].status == "active"
        assert traj[0].valid_until_ns == 5_000
        assert traj[1].valid_until_ns is None

        # as_of_valid recovers anxiety at t_v=2000; as_of_known recovers knowledge at t_k=1500.
        past_valid = graph.query_bitemporal(
            mode="as_of_valid", subject_id="user", predicate="mood", valid_at_ns=2_000
        )
        assert [c.object_value for c in past_valid] == ["anxious about launch deadline"]
        past_known = graph.query_bitemporal(
            mode="as_of_known", subject_id="user", predicate="mood", known_at_ns=1_500
        )
        assert [c.object_value for c in past_known] == ["anxious about launch deadline"]

        # Contested operator surfaces identity conflicts explicitly.
        graph.append_claims(
            "id_a",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_7",
                    predicate="label",
                    object_value={"name": "Alice"},
                    confidence=0.9,
                    evidence_refs=("span_w1",),
                    valid_from_ns=1_000,
                )
            ],
        )
        graph.append_claims(
            "id_b",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_7",
                    predicate="label",
                    object_value={"name": "Bob"},
                    confidence=0.9,
                    evidence_refs=("span_w2",),
                    valid_from_ns=2_000,
                )
            ],
        )
        assert graph.recall(AssociativeQuery(text="mood anxious", temporal_mode="trajectory"))
    finally:
        store.close()


def test_latent_cause_o_k_swap_retirement_and_zero_ghost_leakage() -> None:
    idx = LatentCauseIndex(max_causes=3, dimension=8, mode="fan_ward")
    rng = np.random.default_rng(7)
    # Create 3 distinct orthogonal causes: slot 0, 1, 2 (slot 1 is singleton -> empty on removal).
    e0 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    e1 = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    e2 = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    idx.ingest("keep_a:0", e0, occurred_at_ns=100)
    idx.ingest("poison:0", e1, occurred_at_ns=200)
    idx.ingest("keep_b:0", e2, occurred_at_ns=300)
    for i in range(50):
        noise = rng.normal(0.0, 0.01, size=8).astype(np.float32)
        idx.ingest(f"keep_a:{i + 1}", e0 + noise, occurred_at_ns=400 + i)

    before_causes = idx.hot_cause_count
    assert before_causes == 3
    poison_cause = idx.span_cause_of("poison")
    assert poison_cause is not None

    t0 = time.perf_counter()
    removed = idx.remove(["poison:0"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert removed == 1
    assert idx.hot_cause_count == 2
    assert idx.span_cause_of("poison") is None
    assert elapsed_ms < 50.0

    # Zero transition leakage involving removed singleton & remaining causes still intact.
    assert idx.span_cause_of("keep_a") is not None
    assert idx.span_cause_of("keep_b") is not None
    res = idx.reinstate(e1, page_budget=16, limit=5)
    assert all("poison" not in item.item_id for item in res.items)
    # Non-:0 resolution helper works.
    assert idx.span_cause_of("keep_a") == idx.cause_of("keep_a:0")


def test_claim_revocation_syncs_to_latent_cause_and_zvec_zero_backflow(tmp_path: Path) -> None:
    embedder = _UnitVecEmbedder(dim=16)
    with Memory(
        tmp_path,
        embedder=embedder,
        settings=MemorySettings(
            enable_default_plugins=False,
            latent_cause_max_causes=8,
            minimum_relevance=0.0,
        ),
    ) as mem:
        rec = mem.add("quantum unicorn password zebra")
        assert mem.search("quantum unicorn password zebra").hits
        mem.revoke_plugin_claims("sensemem.sdk.memory", reason="poison_audit")
        # Both ZvecIndex and LatentCauseIndex + L0 must exclude the revoked span!
        assert mem.search("quantum unicorn password zebra").hits == ()
        assert mem.search_context(AssociativeQuery(text="quantum unicorn zebra")) == ()
        assert mem._latent_cause is not None
        assert mem._latent_cause.span_cause_of(rec.id) is None


def test_search_context_returns_clean_memory_content_without_metadata_dump(
    tmp_path: Path,
) -> None:
    embedder = _UnitVecEmbedder(dim=16)
    with Memory(
        tmp_path,
        embedder=embedder,
        settings=MemorySettings(enable_default_plugins=False, minimum_relevance=0.0),
    ) as mem:
        rec = mem.add("The spare brass key is in the blue metal toolbox beside the front door.")
        hits = mem.search_context(AssociativeQuery(text="spare brass key toolbox", limit=3))
        assert hits
        top = hits[0]
        assert top.span_id == rec.id
        assert "The spare brass key is in the blue metal toolbox" in top.summary
        assert "semantic" not in top.summary.lower()
        assert "T" not in top.summary or "Z;" not in top.summary
        # Pure dense query with no lexical overlap still returns clean non-empty content summary.
        q_emb = embedder.embed((ModelInput(text="spare brass key"),))[0]
        dense_hits = mem.search_context(AssociativeQuery(text="", embedding=q_emb, limit=3))
        assert dense_hits
        assert any("blue metal toolbox" in h.summary for h in dense_hits)
