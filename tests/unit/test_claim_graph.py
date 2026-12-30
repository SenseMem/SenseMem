"""Unit tests for Stage P2 ClaimGraphStore, ClaimGraph, M3 BFS rollback, and M4_no_spread recall."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import pytest

from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.claim_graph import (
    STATUS_RANK,
    ClaimGraphStore,
)
from sensemem.kernel.claim_graph import ClaimGraph, classify_conflict_policy
from sensemem.plugin_abi import AssociativeQuery, ClaimDraft


@contextmanager
def _open_graph(tmp_path: Path) -> Iterator[tuple[Connections, ClaimGraphStore, ClaimGraph]]:
    connections = Connections(tmp_path)
    try:
        store = ClaimGraphStore(connections)
        graph = ClaimGraph(store, verify_evidence_refs=False)
        yield connections, store, graph
    finally:
        connections.close()


def _draft(
    *,
    kind: str = "state",
    subject_id: str,
    predicate: str,
    object_value: object,
    confidence: float = 0.8,
    evidence_refs: tuple[str, ...] = ("span_1",),
    valid_from_ns: int = 100,
    valid_until_ns: int | None = 200,
    depends_on: tuple[str, ...] = (),
) -> ClaimDraft:
    return ClaimDraft(
        kind=kind,
        subject_id=subject_id,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        evidence_refs=evidence_refs,
        valid_from_ns=valid_from_ns,
        valid_until_ns=valid_until_ns,
        depends_on=depends_on,
    )


# ---- Store primitives, deterministic reduction, and evidence independence ----


def test_append_deterministic_reduction_and_evidence_independence(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        first = graph.append_claims(
            "plugin.a",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="alice",
                    predicate="observed_place",
                    object_value={"place": "home"},
                    confidence=0.70,
                    evidence_refs=("span_1", "blob_1"),
                )
            ],
            known_at_ns=1_000,
        )
        assert len(first) == 1
        assert first[0].epoch == 1
        assert graph.view("alice", "observed_place") == {"place": "home"}

        # Duplicate / subset evidence_refs for the same (subject, predicate, object) must NOT inflate.
        dup_exact = graph.append_claims(
            "plugin.b",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="alice",
                    predicate="observed_place",
                    object_value={"place": "home"},
                    confidence=0.99,
                    evidence_refs=("span_1",),
                )
            ],
            known_at_ns=2_000,
        )
        assert dup_exact == ()
        assert store.count_claims() == 1
        assert store.read_claim_view("alice", "observed_place") is not None
        assert graph.query_claims(subject_id="alice")[0].confidence == pytest.approx(0.70)

        # Independent evidence_refs IS accepted and wins by higher confidence.
        independent = graph.append_claims(
            "plugin.b",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="alice",
                    predicate="observed_place",
                    object_value={"place": "home"},
                    confidence=0.85,
                    evidence_refs=("span_2",),
                )
            ],
            known_at_ns=2_500,
        )
        assert len(independent) == 1
        assert store.count_claims() == 2

        # Competing value with higher confidence wins deterministically.
        competing = graph.append_claims(
            "plugin.c",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="alice",
                    predicate="observed_place",
                    object_value={"place": "cafe"},
                    confidence=0.90,
                    evidence_refs=("span_2",),
                )
            ],
            known_at_ns=3_000,
        )
        assert len(competing) == 1
        assert graph.view("alice", "observed_place") == {"place": "cafe"}

        # Equal confidence breaks tie by newer known_at_ns.
        newer_tie = graph.append_claims(
            "plugin.d",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="alice",
                    predicate="observed_place",
                    object_value={"place": "lab"},
                    confidence=0.90,
                    evidence_refs=("span_3",),
                )
            ],
            known_at_ns=4_000,
        )
        assert len(newer_tie) == 1
        assert graph.view("alice", "observed_place") == {"place": "lab"}

        # Monotonic epoch and append-only status log.
        append_epochs = [
            first[0].epoch,
            independent[0].epoch,
            competing[0].epoch,
            newer_tie[0].epoch,
        ]
        assert append_epochs == [1, 2, 3, 4]
        assert [entry.epoch for entry in store.list_status_log()] == [1, 2, 3, 4]


def test_query_claims_for_subjects_preserves_per_subject_order_and_filters(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        graph.append_claims(
            "sensemem.sdk.memory",
            "1.0.0",
            [
                _draft(
                    kind="memory_record",
                    subject_id=subject_id,
                    predicate="memory",
                    object_value={"text": subject_id},
                    evidence_refs=(subject_id,),
                )
                for subject_id in ("a", "b", "c")
            ],
            known_at_ns=1_000,
        )
        graph.append_claims(
            "plugin.other",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="a",
                    predicate="observed",
                    object_value={"text": "ignored"},
                    evidence_refs=("a",),
                )
            ],
            known_at_ns=2_000,
        )

        expected = sorted(
            (
                claim
                for subject_id in ("missing", "b", "a")
                for claim in graph.query_claims(
                    subject_id=subject_id,
                    kind="memory_record",
                    plugin_id="sensemem.sdk.memory",
                    status="active",
                )
            ),
            key=lambda claim: claim.claim_id,
        )
        actual = graph.query_claims_for_subjects(
            ("missing", "b", "a", "b"),
            kind="memory_record",
            plugin_id="sensemem.sdk.memory",
            status="active",
        )

        assert actual == tuple(expected)
        assert {claim.subject_id for claim in actual} == {"a", "b"}


def test_store_status_lattice_forbids_downgrade(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        (claim,) = graph.append_claims(
            "plugin.a",
            "1.0.0",
            [_draft(subject_id="s1", predicate="p1", object_value="v1", evidence_refs=("e1",))],
            known_at_ns=100,
        )
        assert STATUS_RANK == {
            "active": 0,
            "pending_confirmation": 1,
            "contested": 1,
            "retracted": 2,
            "plugin_revoked": 3,
        }

        step1 = store.update_statuses({claim.claim_id: "contested"}, reason="disputed")
        assert step1 == ((claim.claim_id, "contested"),)

        # Downgrade contested -> active must be ignored.
        downgrade1 = store.update_statuses({claim.claim_id: "active"}, reason="illegal")
        assert downgrade1 == ()

        step2 = store.update_statuses({claim.claim_id: "plugin_revoked"}, reason="revoked")
        assert step2 == ((claim.claim_id, "plugin_revoked"),)

        # Downgrade plugin_revoked -> retracted or contested must be ignored.
        downgrade2 = store.update_statuses({claim.claim_id: "retracted"}, reason="illegal")
        downgrade3 = store.update_statuses({claim.claim_id: "contested"}, reason="illegal")
        assert downgrade2 == ()
        assert downgrade3 == ()

        reloaded = store.fetch_claims([claim.claim_id])[0]
        assert reloaded.status == "plugin_revoked"
        log_statuses = [entry.status for entry in store.list_status_log(claim_id=claim.claim_id)]
        assert log_statuses == ["active", "contested", "plugin_revoked"]


def test_append_rejects_unknown_or_inactive_dependency(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        with pytest.raises(ValidationError, match="unknown"):
            graph.append_claims(
                "plugin.a",
                "1.0.0",
                [
                    _draft(
                        subject_id="s1",
                        predicate="p1",
                        object_value="v1",
                        depends_on=("clm_does_not_exist",),
                    )
                ],
            )

        (parent,) = graph.append_claims(
            "plugin.bad",
            "1.0.0",
            [_draft(subject_id="s1", predicate="p1", object_value="v1")],
        )
        graph.revoke_plugin("plugin.bad")

        with pytest.raises(ValidationError, match="non-active"):
            graph.append_claims(
                "plugin.derived",
                "1.0.0",
                [
                    _draft(
                        subject_id="s2",
                        predicate="p2",
                        object_value="v2",
                        depends_on=(parent.claim_id,),
                    )
                ],
            )


def test_persistence_across_reopen(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        graph.append_claims(
            "plugin.face",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="obs_alice",
                    predicate="same_as",
                    object_value={"same_as": "alice"},
                    evidence_refs=("span_1",),
                ),
                _draft(
                    kind="entity_label",
                    subject_id="alice",
                    predicate="label",
                    object_value={"name": "Alice"},
                    evidence_refs=("span_1",),
                ),
            ],
            known_at_ns=500,
        )

    # Fresh Connections + Store + ClaimGraph over the same SQLite directory.
    with _open_graph(tmp_path) as (_conns2, _store2, graph2):
        assert graph2.view("obs_alice", "same_as") == {"same_as": "alice"}
        cluster = graph2.cluster_for("obs_alice")
        assert cluster is not None
        assert cluster["members"] == ["alice", "obs_alice"]
        assert cluster["label"] == "Alice"
        assert cluster["status"] == "resolved"


# ---- Slice C: Poisoning, Counter-Evidence, Plugin Revocation, Cycles, and O(|component|) ----


def test_slice_c_poisoned_bad_face_counter_evidence_and_revoke(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        # Clean ground-truth claims for Alice and Bob.
        (clean_alice, clean_bob, clean_state) = graph.append_claims(
            "clean_face",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="obs_alice_1",
                    predicate="same_as",
                    object_value="alice",
                    confidence=0.90,
                    evidence_refs=("span_a",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="obs_bob_1",
                    predicate="same_as",
                    object_value="bob",
                    confidence=0.90,
                    evidence_refs=("span_b",),
                ),
                _draft(
                    kind="state",
                    subject_id="alice",
                    predicate="home_city",
                    object_value="Seattle",
                    confidence=0.95,
                    evidence_refs=("span_a",),
                ),
            ],
            known_at_ns=1_000,
        )
        assert clean_alice.status == "active"
        assert clean_bob.status == "active"
        assert clean_state.status == "active"

        # Poisoned bad_face merges Alice & Bob and misidentifies obs_span3 as Alice.
        (poison_merge, poison_obs) = graph.append_claims(
            "bad_face",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="alice",
                    predicate="same_as",
                    object_value="bob",
                    confidence=0.88,
                    evidence_refs=("span_poison_1",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="obs_span3",
                    predicate="same_as",
                    object_value="alice",
                    confidence=0.85,
                    evidence_refs=("span_3",),
                ),
            ],
            known_at_ns=2_000,
        )

        # Derived state claims:
        # 1) Single-parent derived claim depending only on poison_obs -> must become retracted.
        # 2) Dual-parent derived claim depending on poison_merge AND clean_alice -> contested.
        (derived_only_poison, derived_mixed) = graph.append_claims(
            "state_reasoner",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="span_3",
                    predicate="speaker_identity",
                    object_value="alice",
                    confidence=0.80,
                    evidence_refs=("span_3",),
                    depends_on=(poison_obs.claim_id,),
                ),
                _draft(
                    kind="state",
                    subject_id="meeting_1",
                    predicate="attendee_summary",
                    object_value={"attendees": ["alice", "bob"]},
                    confidence=0.75,
                    evidence_refs=("span_poison_1", "span_a"),
                    depends_on=(poison_merge.claim_id, clean_alice.claim_id),
                ),
            ],
            known_at_ns=3_000,
        )

        # Before rollback: Alice and Bob are erroneously merged into one cluster.
        merged_cluster = graph.cluster_for("alice")
        assert merged_cluster is not None
        assert merged_cluster["members"] == [
            "alice",
            "bob",
            "obs_alice_1",
            "obs_bob_1",
            "obs_span3",
        ]
        assert graph.view("span_3", "speaker_identity") == "alice"

        # C1: Third-person counter-evidence ("That was Bob, not Alice") replaces poison_obs.
        c1_report = graph.inject_counter_evidence(
            "user",
            [poison_obs.claim_id],
            replacement_drafts=[
                _draft(
                    kind="identity_binding",
                    subject_id="obs_span3",
                    predicate="same_as",
                    object_value="bob",
                    confidence=0.98,
                    evidence_refs=("span_3",),
                )
            ],
            reason="user_correction",
            known_at_ns=4_000,
        )
        assert poison_obs.claim_id in c1_report.retracted_claim_ids
        assert derived_only_poison.claim_id in c1_report.retracted_claim_ids
        # Poisoned derived state is gone (0% residual); obs_span3 now points cleanly to bob.
        assert graph.view("span_3", "speaker_identity") is None
        assert graph.view("obs_span3", "same_as") == "bob"

        # C2: Revoke bad_face plugin completely.
        c2_report = graph.revoke_plugin("bad_face", reason="poisoned_model")
        assert poison_merge.claim_id in c2_report.revoked_claim_ids
        assert derived_mixed.claim_id in c2_report.contested_claim_ids
        assert derived_mixed.claim_id not in c2_report.retracted_claim_ids

        # 0% poisoned residual: Alice and Bob clusters are completely separated again.
        alice_cluster = graph.cluster_for("alice")
        bob_cluster = graph.cluster_for("bob")
        assert alice_cluster is not None
        assert bob_cluster is not None
        assert alice_cluster["members"] == ["alice", "obs_alice_1"]
        assert bob_cluster["members"] == ["bob", "obs_bob_1", "obs_span3"]
        assert graph.view("alice", "same_as") is None
        assert graph.view("meeting_1", "attendee_summary") is None
        assert graph.view("meeting_1", "attendee_summary", include_contested=True) == {
            "attendees": ["alice", "bob"]
        }

        # 100% clean preservation.
        assert graph.view("obs_alice_1", "same_as") == "alice"
        assert graph.view("obs_bob_1", "same_as") == "bob"
        assert graph.view("alice", "home_city") == "Seattle"
        assert len(graph.query_claims(plugin_id="clean_face", status="active")) == 3


def test_slice_c_counter_evidence_without_replacement_contests_and_retracts_children(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        (root,) = graph.append_claims(
            "bad_gps",
            "1.0.0",
            [
                _draft(
                    kind="context_primitive",
                    subject_id="span_9",
                    predicate="Place",
                    object_value={"place": "WrongTown"},
                    evidence_refs=("span_9:gps",),
                )
            ],
        )
        (child,) = graph.append_claims(
            "state_reasoner",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="user",
                    predicate="last_city",
                    object_value="WrongTown",
                    evidence_refs=("span_9",),
                    depends_on=(root.claim_id,),
                )
            ],
        )
        report = graph.inject_counter_evidence(
            "user", [root.claim_id], reason="gps_drift", trusted_authority=True
        )
        assert report.contested_claim_ids == (root.claim_id,)
        assert report.retracted_claim_ids == (child.claim_id,)
        assert graph.view("span_9", "Place") is None
        assert graph.view("user", "last_city") is None


def test_slice_c_three_node_cycle_bfs_terminates_without_oscillation(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        # Cycle 1: Root is part of the 3-node cycle (A -> B -> C -> A).
        (a,) = graph.append_claims(
            "bad_plugin",
            "1.0.0",
            [_draft(subject_id="cyc1", predicate="a", object_value=1, evidence_refs=("e_a",))],
        )
        (b,) = graph.append_claims(
            "reasoner",
            "1.0.0",
            [
                _draft(
                    subject_id="cyc1",
                    predicate="b",
                    object_value=2,
                    evidence_refs=("e_b",),
                    depends_on=(a.claim_id,),
                )
            ],
        )
        (c,) = graph.append_claims(
            "reasoner",
            "1.0.0",
            [
                _draft(
                    subject_id="cyc1",
                    predicate="c",
                    object_value=3,
                    evidence_refs=("e_c",),
                    depends_on=(b.claim_id,),
                )
            ],
        )
        # Close the 3-node cycle C -> A.
        store.insert_edges([(c.claim_id, a.claim_id)])

        report1 = graph.revoke_plugin("bad_plugin", reason="cycle_test")
        assert report1.revoked_claim_ids == (a.claim_id,)
        assert report1.retracted_claim_ids == tuple(sorted((b.claim_id, c.claim_id)))
        assert report1.contested_claim_ids == ()
        assert graph.view("cyc1", "a") is None
        assert graph.view("cyc1", "b") is None
        assert graph.view("cyc1", "c") is None

        # Verify 0 oscillations in status log (each node transitioned once from active).
        for cid, expected in (
            (a.claim_id, ["active", "plugin_revoked"]),
            (b.claim_id, ["active", "retracted"]),
            (c.claim_id, ["active", "retracted"]),
        ):
            statuses = [entry.status for entry in store.list_status_log(claim_id=cid)]
            assert statuses == expected

        # Cycle 2: Downstream 3-node cycle fed by a revoked root (R -> X -> Y -> Z -> X).
        (r,) = graph.append_claims(
            "bad_root",
            "1.0.0",
            [_draft(subject_id="cyc2", predicate="r", object_value=0, evidence_refs=("e_r",))],
        )
        (x,) = graph.append_claims(
            "reasoner",
            "1.0.0",
            [
                _draft(
                    subject_id="cyc2",
                    predicate="x",
                    object_value=1,
                    evidence_refs=("e_x",),
                    depends_on=(r.claim_id,),
                )
            ],
        )
        (y,) = graph.append_claims(
            "reasoner",
            "1.0.0",
            [
                _draft(
                    subject_id="cyc2",
                    predicate="y",
                    object_value=2,
                    evidence_refs=("e_y",),
                    depends_on=(x.claim_id,),
                )
            ],
        )
        (z,) = graph.append_claims(
            "reasoner",
            "1.0.0",
            [
                _draft(
                    subject_id="cyc2",
                    predicate="z",
                    object_value=3,
                    evidence_refs=("e_z",),
                    depends_on=(y.claim_id,),
                )
            ],
        )
        store.insert_edges([(z.claim_id, x.claim_id)])

        report2 = graph.revoke_plugin("bad_root", reason="downstream_cycle_test")
        assert report2.revoked_claim_ids == (r.claim_id,)
        assert report2.retracted_claim_ids == tuple(sorted((x.claim_id, y.claim_id, z.claim_id)))
        assert report2.contested_claim_ids == ()
        # Monotone climb only: every status transition strictly increases rank (zero oscillations).
        for cid in (x.claim_id, y.claim_id, z.claim_id):
            ranks = [STATUS_RANK[entry.status] for entry in store.list_status_log(claim_id=cid)]
            assert all(left < right for left, right in pairwise(ranks))


def test_revoke_plugin_version_scoped_and_entity_clusters_listing(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        (v1_claim,) = graph.append_claims(
            "face_model",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="obs_v1",
                    predicate="same_as",
                    object_value="alice",
                    evidence_refs=("span_v1",),
                )
            ],
        )
        (v2_claim,) = graph.append_claims(
            "face_model",
            "2.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="obs_v2",
                    predicate="same_as",
                    object_value="alice",
                    evidence_refs=("span_v2",),
                )
            ],
        )
        report = graph.revoke_plugin("face_model", plugin_version="1.0.0", reason="upgrade")
        assert report.revoked_claim_ids == (v1_claim.claim_id,)
        assert store.count_claims(status="plugin_revoked") == 1
        assert store.count_claims(status="active") == 1
        assert len(store.list_active_claims(plugin_id="face_model")) == 1
        assert len(store.list_claim_views(status="active")) == 1

        clusters = graph.entity_clusters()
        assert len(clusters) == 1
        assert clusters[0]["members"] == ["alice", "obs_v2"]
        assert clusters[0]["claim_ids"] == [v2_claim.claim_id]


def _measure_revoke_claims_read(tmp_path: Path, background_count: int) -> int:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        bg_drafts = [
            _draft(
                kind="identity_binding" if i % 2 == 0 else "state",
                subject_id=f"bg_subj_{i}",
                predicate="same_as" if i % 2 == 0 else "status",
                object_value=f"bg_ent_{i}" if i % 2 == 0 else f"val_{i}",
                evidence_refs=(f"bg_span_{i}",),
            )
            for i in range(background_count)
        ]
        graph.append_claims("clean_bg", "1.0.0", bg_drafts, known_at_ns=1_000)

        (poison,) = graph.append_claims(
            "bad_face",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="target_obs",
                    predicate="same_as",
                    object_value="target_alice",
                    evidence_refs=("target_span",),
                )
            ],
            known_at_ns=2_000,
        )
        graph.append_claims(
            "state_reasoner",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="target_alice",
                    predicate="room",
                    object_value="kitchen",
                    evidence_refs=("target_span",),
                    depends_on=(poison.claim_id,),
                )
            ],
            known_at_ns=3_000,
        )

        report = graph.revoke_plugin("bad_face", reason="scaling_test")
        assert len(report.revoked_claim_ids) == 1
        assert len(report.retracted_claim_ids) == 1
        return report.reduce_stats.claims_read


def test_slice_c_local_rollback_scales_o_component_independent_of_n500(tmp_path: Path) -> None:
    reads_small = _measure_revoke_claims_read(tmp_path / "n10", background_count=10)
    reads_large = _measure_revoke_claims_read(tmp_path / "n500", background_count=500)
    assert reads_small == reads_large
    assert reads_large <= 10


# ---- Slice D: M4_no_spread 4-Axis Associative Recall ----


def test_slice_d_zero_keyword_and_regular_semantic_recall(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        # Episode 1 (target for zero-keyword query): Home -> Cafe, walking, Alice & Bob co-present.
        graph.append_claims(
            "context_plugin",
            "1.0.0",
            [
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep1",
                    predicate="Trajectory",
                    object_value={"from": "home", "to": "cafe"},
                    evidence_refs=("span_ep1:gps",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep1",
                    predicate="Activity",
                    object_value={"label": "walking"},
                    evidence_refs=("span_ep1:imu",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep1",
                    predicate="CoPresence",
                    object_value={"entities": ["obs_alice", "bob"]},
                    evidence_refs=("span_ep1:cam",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                ),
            ],
        )
        # Bind obs_alice -> alice so identity cluster expansion resolves "alice".
        graph.append_claims(
            "face_plugin",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="obs_alice",
                    predicate="same_as",
                    object_value="alice",
                    evidence_refs=("span_ep1:cam",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                )
            ],
        )

        # Episode 2 (distractor): Cafe -> Lab, walking, Charlie only.
        graph.append_claims(
            "context_plugin",
            "1.0.0",
            [
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep2",
                    predicate="Trajectory",
                    object_value={"from": "cafe", "to": "lab"},
                    evidence_refs=("span_ep2:gps",),
                    valid_from_ns=3_000,
                    valid_until_ns=4_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep2",
                    predicate="Activity",
                    object_value={"label": "walking"},
                    evidence_refs=("span_ep2:imu",),
                    valid_from_ns=3_000,
                    valid_until_ns=4_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep2",
                    predicate="CoPresence",
                    object_value={"entities": ["charlie"]},
                    evidence_refs=("span_ep2:cam",),
                    valid_from_ns=3_000,
                    valid_until_ns=4_000,
                ),
            ],
        )

        # Episode 3 (distractor): Home -> Office, sitting, Alice & Dave.
        graph.append_claims(
            "context_plugin",
            "1.0.0",
            [
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep3",
                    predicate="Place",
                    object_value={"place": "office"},
                    evidence_refs=("span_ep3:gps",),
                    valid_from_ns=5_000,
                    valid_until_ns=6_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep3",
                    predicate="Activity",
                    object_value={"label": "sitting"},
                    evidence_refs=("span_ep3:imu",),
                    valid_from_ns=5_000,
                    valid_until_ns=6_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_ep3",
                    predicate="CoPresence",
                    object_value={"entities": ["alice", "dave"]},
                    evidence_refs=("span_ep3:cam",),
                    valid_from_ns=5_000,
                    valid_until_ns=6_000,
                ),
            ],
        )

        span_texts = {
            "span_ep1": "discussing quarterly budget over espresso",
            "span_ep2": "whiteboard compiler optimization notes",
            "span_ep3": "reviewing sprint backlog tickets",
        }
        span_embeddings = {
            "span_ep1": (1.0, 0.0, 0.0, 0.0),
            "span_ep2": (0.0, 1.0, 0.0, 0.0),
            "span_ep3": (0.0, 0.0, 1.0, 0.0),
        }

        # 1) Pure zero-keyword spatiotemporal + co-presence query (text == "" and embedding is None).
        zero_kw_query = AssociativeQuery(
            trajectory=("home", "cafe"),
            activity="walking",
            co_present_entities=frozenset({"alice", "bob"}),
            limit=5,
        )
        zero_kw_hits = graph.recall(
            zero_kw_query,
            span_embeddings=span_embeddings,
            span_texts=span_texts,
        )
        assert len(zero_kw_hits) >= 1
        assert zero_kw_hits[0].span_id == "span_ep1"
        assert zero_kw_hits[0].score == pytest.approx(1.0)
        assert zero_kw_hits[0].matched_axes == ("spatiotemporal", "entity")
        assert zero_kw_hits[0].score > zero_kw_hits[1].score

        # 2) Regular semantic query (text + embedding) preserves clean Precision@1.
        sem_query = AssociativeQuery(
            text="compiler optimization whiteboard",
            embedding=(0.0, 1.0, 0.0, 0.0),
            limit=3,
        )
        sem_hits = graph.recall(
            sem_query,
            span_embeddings=span_embeddings,
            span_texts=span_texts,
        )
        assert len(sem_hits) == 1
        assert sem_hits[0].span_id == "span_ep2"
        assert sem_hits[0].score == pytest.approx(1.0)
        assert sem_hits[0].matched_axes == ("semantic",)

        # 3) Temporal overlap + place query hits exact episode window.
        temp_query = AssociativeQuery(
            mono_from_ns=4_800,
            mono_until_ns=5_500,
            place="office",
            limit=3,
        )
        temp_hits = graph.recall(temp_query, span_texts=span_texts)
        assert len(temp_hits) == 1
        assert temp_hits[0].span_id == "span_ep3"
        assert temp_hits[0].matched_axes == ("temporal", "spatiotemporal")

        # 4) Revoked plugin claims are excluded from recall immediately.
        graph.revoke_plugin("context_plugin", reason="plugin_unloaded")
        after_revoke = graph.recall(zero_kw_query, span_texts=span_texts)
        assert all("spatiotemporal" not in hit.matched_axes for hit in after_revoke)


def _concurrent_writer(
    graph: ClaimGraph,
    worker_id: int,
    barrier: threading.Barrier,
    stop: threading.Event,
    errors: list[BaseException],
) -> None:
    try:
        barrier.wait(timeout=5.0)
        for idx in range(25):
            plugin = f"writer_{worker_id}_{idx % 3}"
            graph.append_claims(
                plugin,
                "1.0.0",
                [
                    _draft(
                        kind="identity_binding",
                        subject_id=f"obs_{worker_id}_{idx}",
                        predicate="same_as",
                        object_value=f"person_{idx % 4}",
                        evidence_refs=(f"span_{worker_id}_{idx}",),
                    ),
                    _draft(
                        kind="observation",
                        subject_id=f"span_{worker_id}_{idx}",
                        predicate="speech_transcript",
                        object_value={"text": f"讨论项目进度 topic_{idx}"},
                        evidence_refs=(f"span_{worker_id}_{idx}",),
                    ),
                ],
                known_at_ns=10_000 + idx,
            )
            if idx % 5 == 4:
                graph.revoke_plugin(plugin, reason="rotation")
    except BaseException as exc:  # pragma: no cover - captured for assertion
        errors.append(exc)
    finally:
        stop.set()


def _concurrent_cluster_reader(
    graph: ClaimGraph,
    barrier: threading.Barrier,
    stop: threading.Event,
    errors: list[BaseException],
) -> None:
    try:
        barrier.wait(timeout=5.0)
        while not stop.is_set():
            clusters = graph.entity_clusters()
            for cluster in clusters:
                assert isinstance(cluster["members"], list)
            graph.cluster_for("person_0")
    except BaseException as exc:  # pragma: no cover - captured for assertion
        errors.append(exc)


def _concurrent_recall_reader(
    graph: ClaimGraph,
    barrier: threading.Barrier,
    stop: threading.Event,
    errors: list[BaseException],
) -> None:
    try:
        barrier.wait(timeout=5.0)
        q_en = AssociativeQuery(text="topic_1", limit=5)
        q_zh = AssociativeQuery(text="项目进度", limit=5)
        while not stop.is_set():
            graph.recall(q_en)
            graph.recall(q_zh)
    except BaseException as exc:  # pragma: no cover - captured for assertion
        errors.append(exc)


def test_concurrent_readers_and_writers_run_cleanly(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        errors: list[BaseException] = []
        stop = threading.Event()
        barrier = threading.Barrier(4)
        threads = [
            threading.Thread(target=_concurrent_writer, args=(graph, 0, barrier, stop, errors)),
            threading.Thread(target=_concurrent_writer, args=(graph, 1, barrier, stop, errors)),
            threading.Thread(
                target=_concurrent_cluster_reader, args=(graph, barrier, stop, errors)
            ),
            threading.Thread(target=_concurrent_recall_reader, args=(graph, barrier, stop, errors)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive()
        assert errors == []


def test_claim_edges_child_lookup_uses_index_not_scan(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (connections, store, graph):
        (p1,) = graph.append_claims(
            "plg.a",
            "1.0.0",
            [_draft(subject_id="s1", predicate="p1", object_value="v1", evidence_refs=("span_1",))],
        )
        (c1,) = graph.append_claims(
            "plg.b",
            "1.0.0",
            [
                _draft(
                    subject_id="s2",
                    predicate="p2",
                    object_value="v2",
                    evidence_refs=("span_2",),
                    depends_on=(p1.claim_id,),
                )
            ],
        )
        assert store.fetch_parent_statuses([c1.claim_id]) == {c1.claim_id: {p1.claim_id: "active"}}

        with connections.read_transaction() as conn:
            plan_rows = conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT e.child_claim_id, e.parent_claim_id, c.status
                FROM claim_edges AS e
                JOIN claims AS c ON c.claim_id = e.parent_claim_id
                WHERE e.child_claim_id IN (?, ?)
                ORDER BY e.child_claim_id, e.parent_claim_id
                """,
                (c1.claim_id, "missing_child"),
            ).fetchall()
        details = [str(row["detail"]) for row in plan_rows]
        assert any("claim_edges_child_idx" in detail for detail in details)
        assert not any(
            "SCAN" in detail and ("claim_edges" in detail or "AS e" in detail or " e " in detail)
            for detail in details
        )


def test_fts5_cjk_and_english_recall_without_span_texts_and_revocation(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        graph.append_claims(
            "asr_plugin",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="span_zh",
                    predicate="speech_transcript",
                    object_value={"text": "今天在北京喝冰美式咖啡并讨论架构"},
                    evidence_refs=("span_zh:audio",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                ),
                _draft(
                    kind="observation",
                    subject_id="span_en",
                    predicate="speech_transcript",
                    object_value={"text": "Compiler optimization notes on the whiteboard"},
                    evidence_refs=("span_en:audio",),
                    valid_from_ns=2_000,
                    valid_until_ns=3_000,
                ),
            ],
            known_at_ns=1_000,
        )

        # CJK substring recall works natively via claims_fts without caller-supplied span_texts.
        zh_hits = graph.recall(AssociativeQuery(text="北京咖啡", limit=5))
        assert len(zh_hits) == 1
        assert zh_hits[0].span_id == "span_zh"
        assert zh_hits[0].matched_axes == ("semantic",)

        # English recall works natively without caller-supplied span_texts.
        en_hits = graph.recall(AssociativeQuery(text="whiteboard compiler", limit=5))
        assert len(en_hits) == 1
        assert en_hits[0].span_id == "span_en"
        assert en_hits[0].matched_axes == ("semantic",)

        # FTS5 syntax characters and empty/punctuation queries never raise OperationalError.
        assert store.search_fts('AND OR NOT NEAR * : " ( ) - ??!!') == []
        syntax_hits = store.search_fts('("compiler" OR foo:bar*) -bad')
        assert any(span_id == "span_en" for _cid, span_id, _score in syntax_hits)

        # Revocation removes entries from claims_fts in the same transaction.
        graph.revoke_plugin("asr_plugin", reason="plugin_unloaded")
        assert store.search_fts("咖啡") == []
        assert store.search_fts("compiler") == []
        assert graph.recall(AssociativeQuery(text="咖啡", limit=5)) == ()
        assert graph.recall(AssociativeQuery(text="compiler", limit=5)) == ()


def test_label_conflict_marks_contested_and_candidate_link_does_not_merge(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        # Conflicting entity_label / label claims transition claim_views.status to "contested".
        (label_a,) = graph.append_claims(
            "namer_a",
            "1.0.0",
            [
                _draft(
                    kind="entity_label",
                    subject_id="ent_1",
                    predicate="label",
                    object_value={"name": "Alice"},
                    confidence=0.80,
                    evidence_refs=("span_1",),
                )
            ],
            known_at_ns=1_000,
        )
        initial_view = store.read_claim_view("ent_1", "label")
        assert initial_view is not None
        assert initial_view.status == "active"
        assert graph.view("ent_1", "label") == {"name": "Alice"}

        (label_b,) = graph.append_claims(
            "namer_b",
            "1.0.0",
            [
                _draft(
                    kind="entity_label",
                    subject_id="ent_1",
                    predicate="label",
                    object_value={"name": "Alicia"},
                    confidence=0.95,
                    evidence_refs=("span_2",),
                )
            ],
            known_at_ns=2_000,
        )
        contested_view = store.read_claim_view("ent_1", "label")
        assert contested_view is not None
        assert contested_view.status == "pending_confirmation"
        assert graph.view("ent_1", "label") is None
        assert graph.view("ent_1", "label", include_contested=True) == {"name": "Alicia"}

        # Retracting one conflicting label restores the remaining active label view.
        graph.inject_counter_evidence("user", [label_b.claim_id], reason="not_alicia")
        resolved_view = store.read_claim_view("ent_1", "label")
        assert resolved_view is not None
        assert resolved_view.status == "active"
        assert resolved_view.winning_claim_id == label_a.claim_id
        assert graph.view("ent_1", "label") == {"name": "Alice"}

        # Atomic face_obs / voice_obs stay as atomic nodes; self-loop same_as is ignored;
        # candidate_link and candidate_same_as are strictly non-merging.
        graph.append_claims(
            "identity_plugin",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="face_obs_1",
                    predicate="face_obs",
                    object_value={"entity_id": "face_obs_1", "score": 0.9},
                    evidence_refs=("span_10",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="voice_obs_2",
                    predicate="voice_obs",
                    object_value={"entity_id": "voice_obs_2", "score": 0.85},
                    evidence_refs=("span_10",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="self_only",
                    predicate="same_as",
                    object_value="self_only",
                    evidence_refs=("span_10",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="face_obs_1",
                    predicate="candidate_link",
                    object_value={"target": "voice_obs_2"},
                    evidence_refs=("span_10",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="face_obs_1",
                    predicate="candidate_same_as",
                    object_value="voice_obs_2",
                    evidence_refs=("span_10",),
                ),
            ],
            known_at_ns=3_000,
        )
        c_face = graph.cluster_for("face_obs_1")
        c_voice = graph.cluster_for("voice_obs_2")
        assert c_face is not None and c_face["members"] == ["face_obs_1"]
        assert c_voice is not None and c_voice["members"] == ["voice_obs_2"]
        assert graph.cluster_for("self_only") is None


def test_classify_conflict_policy_tiers() -> None:
    assert classify_conflict_policy("entity_label", "display") == "conservative_identity"
    assert classify_conflict_policy("identity_binding", "custom") == "conservative_identity"
    assert classify_conflict_policy("state", " Label ") == "conservative_identity"
    assert classify_conflict_policy("fact", "NAME") == "conservative_identity"
    assert classify_conflict_policy("observation", "same_as") == "conservative_identity"
    assert classify_conflict_policy("observation", "observed_as") == "conservative_identity"

    assert classify_conflict_policy("fact", "favorite_color") == "evolvable_single"
    assert classify_conflict_policy("state", "mood") == "bounded_episode"
    assert classify_conflict_policy("feeling", "mood") == "bounded_episode"
    assert classify_conflict_policy("skill_plan", "step_1") == "evolvable_single"
    assert classify_conflict_policy("preference", "drink") == "multi_valued"
    assert classify_conflict_policy("observation", "lives_in") == "evolvable_single"
    assert classify_conflict_policy("observation", "location") == "evolvable_single"
    assert classify_conflict_policy("observation", "meeting_room") == "evolvable_single"
    assert classify_conflict_policy("observation", "crystallized_mapping") == "evolvable_single"
    assert classify_conflict_policy("observation", "current_place") == "evolvable_single"
    assert classify_conflict_policy("observation", "status") == "evolvable_single"
    assert classify_conflict_policy("observation", "preference") == "multi_valued"
    assert classify_conflict_policy("observation", "Current_Project") == "evolvable_single"

    assert classify_conflict_policy("observation", "speech_transcript") == "multi_valued"
    assert classify_conflict_policy("derived_view", "summary") == "multi_valued"
    assert classify_conflict_policy("candidate_link", "candidate_same_as") == "multi_valued"
    assert classify_conflict_policy("context_primitive", "Place") == "multi_valued"
    assert classify_conflict_policy("memory_record", "episode") == "multi_valued"


def test_option_c_evolvable_single_auto_supersedes_higher_confidence_stale_fact(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        (stale,) = graph.append_claims(
            "fact_extractor",
            "1.0.0",
            [
                _draft(
                    kind="fact",
                    subject_id="alice",
                    predicate="lives_in",
                    object_value="Seattle",
                    confidence=0.96,
                    evidence_refs=("span_1",),
                    valid_from_ns=1_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=1_000,
        )
        (dependent,) = graph.append_claims(
            "state_reasoner",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="alice",
                    predicate="timezone",
                    object_value="America/Los_Angeles",
                    confidence=0.90,
                    evidence_refs=("span_1",),
                    valid_from_ns=1_000,
                    valid_until_ns=None,
                    depends_on=(stale.claim_id,),
                )
            ],
            known_at_ns=1_500,
        )
        assert graph.view("alice", "lives_in") == "Seattle"
        assert graph.view("alice", "timezone") == "America/Los_Angeles"

        # Strictly newer fact with LOWER confidence (0.88 < 0.96) supersedes & retracts stale fact.
        (newer,) = graph.append_claims(
            "fact_extractor",
            "1.0.0",
            [
                _draft(
                    kind="fact",
                    subject_id="alice",
                    predicate="lives_in",
                    object_value="Tokyo",
                    confidence=0.88,
                    evidence_refs=("span_2",),
                    valid_from_ns=2_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=2_000,
        )
        assert newer.status == "active"
        assert graph.view("alice", "lives_in") == "Tokyo"
        assert graph.view("alice", "timezone") is None

        reloaded_stale = store.fetch_claims([stale.claim_id])[0]
        reloaded_dep = store.fetch_claims([dependent.claim_id])[0]
        assert reloaded_stale.status == "retracted"
        assert reloaded_dep.status == "retracted"
        assert store.list_status_log(claim_id=stale.claim_id)[-1].reason == "temporal_supersede"
        assert (
            store.list_status_log(claim_id=dependent.claim_id)[-1].reason
            == "dependent:temporal_supersede"
        )

        # Idempotent re-append of Tokyo is a no-op; same-value independent evidence coexists.
        assert (
            graph.append_claims(
                "fact_extractor",
                "1.0.0",
                [
                    _draft(
                        kind="fact",
                        subject_id="alice",
                        predicate="lives_in",
                        object_value="Tokyo",
                        confidence=0.88,
                        evidence_refs=("span_2",),
                        valid_from_ns=2_000,
                        valid_until_ns=None,
                    )
                ],
                known_at_ns=2_500,
            )
            == ()
        )
        (corroborating,) = graph.append_claims(
            "fact_extractor_b",
            "1.0.0",
            [
                _draft(
                    kind="fact",
                    subject_id="alice",
                    predicate="lives_in",
                    object_value="Tokyo",
                    confidence=0.91,
                    evidence_refs=("span_3",),
                    valid_from_ns=2_100,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=2_600,
        )
        assert store.fetch_claims([newer.claim_id])[0].status == "active"
        assert store.fetch_claims([corroborating.claim_id])[0].status == "active"

        # Older incoming draft must NOT retract already-active newer Tokyo claims,
        # and is marked retracted on arrival so it never leaks into active/FTS recall.
        (late_old,) = graph.append_claims(
            "backfill_plugin",
            "1.0.0",
            [
                _draft(
                    kind="fact",
                    subject_id="alice",
                    predicate="lives_in",
                    object_value="Berlin",
                    confidence=0.99,
                    evidence_refs=("span_0",),
                    valid_from_ns=500,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=3_000,
        )
        assert late_old.status == "retracted"
        assert (
            store.list_status_log(claim_id=late_old.claim_id)[-1].reason
            == "temporal_superseded_on_arrival"
        )
        assert store.search_fts("Berlin") == []
        assert late_old.claim_id not in {
            claim.claim_id for claim in graph.query_claims(subject_id="alice", status="active")
        }
        assert store.fetch_claims([newer.claim_id])[0].status == "active"
        assert store.fetch_claims([corroborating.claim_id])[0].status == "active"
        assert graph.view("alice", "lives_in") == "Tokyo"

        # Batch-internal superseding works regardless of order within the batch.
        batch_forward = graph.append_claims(
            "fact_extractor",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="bob",
                    predicate="current_place",
                    object_value="London",
                    confidence=0.95,
                    evidence_refs=("span_b1",),
                    valid_from_ns=1_000,
                    valid_until_ns=None,
                ),
                _draft(
                    kind="state",
                    subject_id="bob",
                    predicate="current_place",
                    object_value="Paris",
                    confidence=0.80,
                    evidence_refs=("span_b2",),
                    valid_from_ns=2_000,
                    valid_until_ns=None,
                ),
            ],
            known_at_ns=4_000,
        )
        assert [claim.status for claim in batch_forward] == ["retracted", "active"]
        assert graph.view("bob", "current_place") == "Paris"

        batch_reverse = graph.append_claims(
            "fact_extractor",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="carol",
                    predicate="current_place",
                    object_value="Zurich",
                    confidence=0.75,
                    evidence_refs=("span_c2",),
                    valid_from_ns=5_000,
                    valid_until_ns=None,
                ),
                _draft(
                    kind="state",
                    subject_id="carol",
                    predicate="current_place",
                    object_value="Madrid",
                    confidence=0.99,
                    evidence_refs=("span_c1",),
                    valid_from_ns=4_000,
                    valid_until_ns=None,
                ),
            ],
            known_at_ns=4_500,
        )
        assert [claim.status for claim in batch_reverse] == ["active", "retracted"]
        assert graph.view("carol", "current_place") == "Zurich"


def test_option_c_conservative_identity_contests_and_multi_valued_coexists(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        # Conservative identity marks conflicting labels as contested without retracting.
        (label_1,) = graph.append_claims(
            "namer_1",
            "1.0.0",
            [
                _draft(
                    kind="entity_label",
                    subject_id="person_x",
                    predicate="label",
                    object_value="Alex",
                    confidence=0.92,
                    evidence_refs=("span_1",),
                    valid_from_ns=1_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=1_000,
        )
        (label_2,) = graph.append_claims(
            "namer_2",
            "1.0.0",
            [
                _draft(
                    kind="entity_label",
                    subject_id="person_x",
                    predicate="label",
                    object_value="Alexander",
                    confidence=0.85,
                    evidence_refs=("span_2",),
                    valid_from_ns=2_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=2_000,
        )
        assert store.fetch_claims([label_1.claim_id])[0].status == "active"
        assert store.fetch_claims([label_2.claim_id])[0].status == "active"
        label_view = store.read_claim_view("person_x", "label")
        assert label_view is not None and label_view.status == "pending_confirmation"
        assert graph.view("person_x", "label") is None
        assert graph.view("person_x", "label", include_contested=True) == "Alex"

        # Multi-valued observations coexist without retraction; confidence ordering applies.
        (obs_1,) = graph.append_claims(
            "asr",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="span_10",
                    predicate="speech_transcript",
                    object_value={"text": "morning standup"},
                    confidence=0.95,
                    evidence_refs=("span_10:audio_1",),
                    valid_from_ns=1_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=1_000,
        )
        (obs_2,) = graph.append_claims(
            "asr",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="span_10",
                    predicate="speech_transcript",
                    object_value={"text": "afternoon review"},
                    confidence=0.80,
                    evidence_refs=("span_10:audio_2",),
                    valid_from_ns=2_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=2_000,
        )
        assert store.fetch_claims([obs_1.claim_id])[0].status == "active"
        assert store.fetch_claims([obs_2.claim_id])[0].status == "active"
        assert graph.view("span_10", "speech_transcript") == {"text": "morning standup"}


def test_indexed_recall_avoids_full_table_scan_with_500_unrelated_claims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _open_graph(tmp_path) as (connections, store, graph):
        bg_drafts: list[ClaimDraft] = []
        for idx in range(500):
            if idx % 2 == 0:
                bg_drafts.append(
                    _draft(
                        kind="state",
                        subject_id=f"bg_subj_{idx}",
                        predicate="status",
                        object_value=f"idle_{idx}",
                        evidence_refs=(f"bg_span_{idx}",),
                        valid_from_ns=1_000 + idx,
                        valid_until_ns=1_500 + idx,
                    )
                )
            else:
                bg_drafts.append(
                    _draft(
                        kind="observation",
                        subject_id=f"bg_span_{idx}",
                        predicate="speech_transcript",
                        object_value={"text": f"unrelated background chatter {idx}"},
                        evidence_refs=(f"bg_span_{idx}:audio",),
                        valid_from_ns=1_000 + idx,
                        valid_until_ns=1_500 + idx,
                    )
                )
        graph.append_claims("bg_plugin", "1.0.0", bg_drafts, known_at_ns=1_000)

        graph.append_claims(
            "target_plugins",
            "1.0.0",
            [
                _draft(
                    kind="context_primitive",
                    subject_id="span_target",
                    predicate="Place",
                    object_value={"place": "tea_house"},
                    evidence_refs=("span_target:gps",),
                    valid_from_ns=10_000,
                    valid_until_ns=12_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_target",
                    predicate="Activity",
                    object_value={"label": "reading"},
                    evidence_refs=("span_target:imu",),
                    valid_from_ns=10_000,
                    valid_until_ns=12_000,
                ),
                _draft(
                    kind="context_primitive",
                    subject_id="span_target",
                    predicate="CoPresence",
                    object_value={"entities": ["obs_taro"]},
                    evidence_refs=("span_target:cam",),
                    valid_from_ns=10_000,
                    valid_until_ns=12_000,
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="obs_taro",
                    predicate="same_as",
                    object_value="taro",
                    evidence_refs=("span_target:cam",),
                    valid_from_ns=10_000,
                    valid_until_ns=12_000,
                ),
                _draft(
                    kind="observation",
                    subject_id="span_target",
                    predicate="speech_transcript",
                    object_value={"text": "matcha latte architecture notes"},
                    evidence_refs=("span_target:audio",),
                    valid_from_ns=10_000,
                    valid_until_ns=12_000,
                ),
            ],
            known_at_ns=10_000,
        )

        def _forbid_full_scan(*_args: object, **_kwargs: object) -> tuple[object, ...]:
            raise AssertionError("list_active_claims full-table scan must not be called in recall")

        monkeypatch.setattr(store, "list_active_claims", _forbid_full_scan)

        fts_hits = graph.recall(AssociativeQuery(text="matcha latte", limit=5))
        assert len(fts_hits) == 1
        assert fts_hits[0].span_id == "span_target"
        assert fts_hits[0].matched_axes == ("semantic",)

        ctx_hits = graph.recall(
            AssociativeQuery(
                place="tea_house",
                activity="reading",
                entity_ids=frozenset({"taro"}),
                limit=5,
            )
        )
        assert len(ctx_hits) == 1
        assert ctx_hits[0].span_id == "span_target"
        assert ctx_hits[0].matched_axes == ("spatiotemporal", "entity")

        combined_hits = graph.recall(
            AssociativeQuery(
                text="matcha",
                place="tea_house",
                mono_from_ns=10_500,
                mono_until_ns=11_500,
                limit=5,
            )
        )
        assert len(combined_hits) == 1
        assert combined_hits[0].span_id == "span_target"
        assert combined_hits[0].matched_axes == ("semantic", "temporal", "spatiotemporal")

        temporal_hits = graph.recall(
            AssociativeQuery(mono_from_ns=10_500, mono_until_ns=11_500, limit=5)
        )
        assert len(temporal_hits) == 1
        assert temporal_hits[0].span_id == "span_target"
        assert temporal_hits[0].matched_axes == ("temporal",)

        fetched = store.fetch_active_claims_for_recall(
            mono_from_ns=10_500,
            mono_until_ns=11_500,
            subjects=("taro", "obs_taro"),
            kinds=("context_primitive",),
        )
        assert len(fetched) == 5

        with connections.read_transaction() as conn:
            kind_plan = [
                str(row["detail"])
                for row in conn.execute(
                    """
                    EXPLAIN QUERY PLAN
                    SELECT claim_id FROM claims
                    WHERE kind IN (?) AND status = 'active'
                      AND (valid_until_ns IS NULL OR valid_until_ns >= ?)
                      AND valid_from_ns <= ?
                    """,
                    ("context_primitive", 10_500, 11_500),
                ).fetchall()
            ]
            subj_plan = [
                str(row["detail"])
                for row in conn.execute(
                    """
                    EXPLAIN QUERY PLAN
                    SELECT claim_id FROM claims INDEXED BY claims_key_idx
                    WHERE subject_id IN (?, ?) AND status = 'active'
                    """,
                    ("taro", "obs_taro"),
                ).fetchall()
            ]
        assert any("claims_kind_valid_idx" in detail for detail in kind_plan)
        assert not any("SCAN claims" in detail for detail in kind_plan)
        assert any("claims_key_idx" in detail for detail in subj_plan)
        assert not any("SCAN claims" in detail for detail in subj_plan)


def test_temporal_and_predicate_window_queries_use_indexes_not_scan(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (connections, store, graph):
        (c_place, c_cand_1, c_cand_2, c_cand_retract) = graph.append_claims(
            "indexer_test",
            "1.0.0",
            [
                _draft(
                    kind="state",
                    subject_id="span_1",
                    predicate="place",
                    object_value={"place": "cafe"},
                    evidence_refs=("span_1:gps",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                ),
                _draft(
                    kind="candidate_link",
                    subject_id="face_1",
                    predicate="candidate_same_as",
                    object_value={"target": "voice_1", "span_id": "span_1"},
                    evidence_refs=("span_1",),
                    valid_from_ns=1_000,
                    valid_until_ns=2_000,
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="face_2",
                    predicate="candidate_link",
                    object_value="voice_2",
                    evidence_refs=("span_2",),
                    valid_from_ns=3_000,
                    valid_until_ns=4_000,
                ),
                _draft(
                    kind="candidate_link",
                    subject_id="face_1",
                    predicate="candidate_same_as",
                    object_value={"target": "voice_old", "span_id": "span_0"},
                    evidence_refs=("span_0",),
                    valid_from_ns=500,
                    valid_until_ns=600,
                ),
            ],
            known_at_ns=1_000,
        )
        graph.retire_claims([c_cand_retract.claim_id], reason="stale_candidate")

        pred_window = store.fetch_claims_by_predicate_window(
            ("place",), mono_from_ns=1_500, mono_until_ns=2_500
        )
        assert [claim.claim_id for claim in pred_window] == [c_place.claim_id]
        assert (
            store.fetch_claims_by_predicate_window(
                ("place",), mono_from_ns=5_000, mono_until_ns=6_000
            )
            == ()
        )

        # list_active_candidate_links matches either subject_id or target in object_value.
        for_voice_1 = store.list_active_candidate_links(["voice_1"])
        assert [claim.claim_id for claim in for_voice_1] == [c_cand_1.claim_id]
        for_face_2 = store.list_active_candidate_links(["face_2"])
        assert [claim.claim_id for claim in for_face_2] == [c_cand_2.claim_id]
        assert store.list_active_candidate_links(["voice_old"]) == ()

        with connections.read_transaction() as conn:
            temporal_plan = [
                str(row["detail"])
                for row in conn.execute(
                    """
                    EXPLAIN QUERY PLAN
                    SELECT claim_id FROM claims
                    WHERE status = 'active'
                      AND (valid_until_ns IS NULL OR valid_until_ns >= ?)
                      AND valid_from_ns <= ?
                    """,
                    (1_500, 2_500),
                ).fetchall()
            ]
            predicate_plan = [
                str(row["detail"])
                for row in conn.execute(
                    """
                    EXPLAIN QUERY PLAN
                    SELECT claim_id FROM claims
                    WHERE predicate IN (?, ?) AND status = 'active'
                      AND (valid_until_ns IS NULL OR valid_until_ns >= ?)
                      AND valid_from_ns <= ?
                    """,
                    ("place", "candidate_same_as", 1_500, 2_500),
                ).fetchall()
            ]
            cand_plan = [
                str(row["detail"])
                for row in conn.execute(
                    """
                    EXPLAIN QUERY PLAN
                    SELECT claim_id FROM claims
                    WHERE predicate IN ('candidate_link', 'candidate_same_as')
                      AND status = 'active'
                    """
                ).fetchall()
            ]

        assert any("claims_status_valid_idx" in detail for detail in temporal_plan)
        assert not any("SCAN claims" in detail for detail in temporal_plan)
        assert any("claims_predicate_status_valid_idx" in detail for detail in predicate_plan)
        assert not any("SCAN claims" in detail for detail in predicate_plan)
        assert any("claims_predicate_status_valid_idx" in detail for detail in cand_plan)
        assert not any("SCAN claims" in detail for detail in cand_plan)


def test_mixed_text_temporal_entity_and_embedding_only_recall(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, _store, graph):
        graph.append_claims(
            "recall_fixtures",
            "1.0.0",
            [
                _draft(
                    kind="observation",
                    subject_id="span_old_text",
                    predicate="speech_transcript",
                    object_value={"text": "espresso machine calibration"},
                    evidence_refs=("span_old_text:audio",),
                    valid_from_ns=100,
                    valid_until_ns=200,
                ),
                _draft(
                    kind="state",
                    subject_id="span_win_only",
                    predicate="place",
                    object_value={"place": "library"},
                    evidence_refs=("span_win_only:gps",),
                    valid_from_ns=5_000,
                    valid_until_ns=6_000,
                ),
                _draft(
                    kind="observation",
                    subject_id="span_both",
                    predicate="activity",
                    object_value={"label": "studying", "note": "espresso break"},
                    evidence_refs=("span_both:imu",),
                    valid_from_ns=5_000,
                    valid_until_ns=6_000,
                ),
                _draft(
                    kind="observation",
                    subject_id="alice",
                    predicate="face_obs",
                    object_value={"entity_id": "alice"},
                    evidence_refs=("span_old_text:cam",),
                    valid_from_ns=100,
                    valid_until_ns=200,
                ),
            ],
            known_at_ns=1_000,
        )

        # Mixed text + temporal merges both semantic-only and temporal-only matches.
        mixed_text_temp = graph.recall(
            AssociativeQuery(
                text="espresso",
                mono_from_ns=5_100,
                mono_until_ns=5_500,
                limit=5,
            )
        )
        by_span = {hit.span_id: hit for hit in mixed_text_temp}
        assert set(by_span) == {"span_both", "span_old_text", "span_win_only"}
        assert mixed_text_temp[0].span_id == "span_both"
        assert mixed_text_temp[0].matched_axes == ("semantic", "temporal")
        assert by_span["span_old_text"].matched_axes == ("semantic",)
        assert by_span["span_old_text"].evidence_refs == ("span_old_text:audio",)
        assert "espresso" in by_span["span_old_text"].summary
        assert by_span["span_win_only"].matched_axes == ("temporal",)

        # Mixed entity + temporal merges entity-only and temporal-only matches.
        mixed_ent_temp = graph.recall(
            AssociativeQuery(
                entity_ids=frozenset({"alice"}),
                mono_from_ns=5_100,
                mono_until_ns=5_500,
                limit=5,
            )
        )
        ent_spans = {hit.span_id: hit for hit in mixed_ent_temp}
        assert "span_old_text" in ent_spans
        assert "span_win_only" in ent_spans
        assert "span_both" in ent_spans
        assert "entity" in ent_spans["span_old_text"].matched_axes

        # Spatiotemporal recall includes state & observation kinds, not just context_primitive.
        spatio_hits = graph.recall(AssociativeQuery(place="library", activity="studying", limit=5))
        assert {hit.span_id for hit in spatio_hits} == {"span_win_only", "span_both"}

        # Embedding-only recall populates evidence_refs and summary from span_embeddings keys.
        emb_hits = graph.recall(
            AssociativeQuery(embedding=(1.0, 0.0), limit=5),
            span_embeddings={"span_old_text": (1.0, 0.0), "span_win_only": (0.0, 1.0)},
        )
        assert len(emb_hits) == 1
        assert emb_hits[0].span_id == "span_old_text"
        assert emb_hits[0].matched_axes == ("semantic",)
        assert emb_hits[0].evidence_refs == ("span_old_text:audio",)
        assert "espresso machine calibration" in emb_hits[0].summary


def test_duplicate_span_entity_label_stays_active_and_identity_conflict_contests(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        # Confirming the same semantic label across two different spans must stay active.
        graph.append_claims(
            "identity_linker",
            "1.0.0",
            [
                _draft(
                    kind="entity_label",
                    subject_id="ent_alice",
                    predicate="label",
                    object_value={"name": "Alice", "span_id": "span_1", "role": "self_intro"},
                    confidence=0.85,
                    evidence_refs=("span_1",),
                ),
                _draft(
                    kind="entity_label",
                    subject_id="ent_alice",
                    predicate="label",
                    object_value={"name": "Alice", "span_id": "span_2", "role": "direct_address"},
                    confidence=0.90,
                    evidence_refs=("span_2",),
                ),
            ],
            known_at_ns=1_000,
        )
        alice_view = store.read_claim_view("ent_alice", "label")
        assert alice_view is not None
        assert alice_view.status == "active"
        assert graph.view("ent_alice", "label") is not None

        # Different label ("Bob") on the same key marks claim_views contested.
        graph.append_claims(
            "identity_linker",
            "1.0.0",
            [
                _draft(
                    kind="entity_label",
                    subject_id="ent_alice",
                    predicate="label",
                    object_value={"name": "Bob", "span_id": "span_3"},
                    confidence=0.95,
                    evidence_refs=("span_3",),
                )
            ],
            known_at_ns=2_000,
        )
        contested_label = store.read_claim_view("ent_alice", "label")
        assert contested_label is not None
        assert contested_label.status == "pending_confirmation"
        assert graph.view("ent_alice", "label") is None

        # Disagreeing active target IDs on same_as or identity_binding contest; agreeing ones stay active.
        graph.append_claims(
            "identity_linker",
            "1.0.0",
            [
                _draft(
                    kind="identity_binding",
                    subject_id="obs_agree",
                    predicate="same_as",
                    object_value={"target": "alice", "span_id": "span_1"},
                    evidence_refs=("span_1",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="obs_agree",
                    predicate="same_as",
                    object_value={"target": "alice", "span_id": "span_2"},
                    evidence_refs=("span_2",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="obs_conflict_same",
                    predicate="same_as",
                    object_value={"target": "alice", "span_id": "span_1"},
                    evidence_refs=("span_1",),
                ),
                _draft(
                    kind="identity_binding",
                    subject_id="obs_conflict_same",
                    predicate="same_as",
                    object_value={"target": "bob", "span_id": "span_2"},
                    evidence_refs=("span_2",),
                ),
                _draft(
                    kind="observation",
                    subject_id="obs_conflict_bind",
                    predicate="identity_binding",
                    object_value={"target_id": "alice"},
                    evidence_refs=("span_1",),
                ),
                _draft(
                    kind="observation",
                    subject_id="obs_conflict_bind",
                    predicate="identity_binding",
                    object_value={"target_id": "bob"},
                    evidence_refs=("span_2",),
                ),
            ],
            known_at_ns=3_000,
        )
        agree_view = store.read_claim_view("obs_agree", "same_as")
        assert agree_view is not None and agree_view.status == "active"
        conflict_same_view = store.read_claim_view("obs_conflict_same", "same_as")
        assert (
            conflict_same_view is not None and conflict_same_view.status == "pending_confirmation"
        )
        conflict_bind_view = store.read_claim_view("obs_conflict_bind", "identity_binding")
        assert (
            conflict_bind_view is not None and conflict_bind_view.status == "pending_confirmation"
        )


def test_late_older_evolvable_single_does_not_leak_into_fts_or_active_claims(
    tmp_path: Path,
) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        (newer,) = graph.append_claims(
            "fact_extractor",
            "1.0.0",
            [
                _draft(
                    kind="fact",
                    subject_id="bob",
                    predicate="lives_in",
                    object_value="Osaka",
                    confidence=0.80,
                    evidence_refs=("span_new",),
                    valid_from_ns=2_000,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=2_000,
        )
        (late_old,) = graph.append_claims(
            "backfill_extractor",
            "1.0.0",
            [
                _draft(
                    kind="fact",
                    subject_id="bob",
                    predicate="lives_in",
                    object_value="Reykjavik",
                    confidence=0.99,
                    evidence_refs=("span_old",),
                    valid_from_ns=500,
                    valid_until_ns=None,
                )
            ],
            known_at_ns=5_000,
        )

        assert newer.status == "active"
        assert late_old.status == "retracted"
        assert (
            store.list_status_log(claim_id=late_old.claim_id)[-1].reason
            == "temporal_superseded_on_arrival"
        )
        assert store.search_fts("Reykjavik") == []
        assert graph.recall(AssociativeQuery(text="Reykjavik", limit=5)) == ()
        active_bob = graph.query_claims(subject_id="bob", status="active")
        assert [claim.claim_id for claim in active_bob] == [newer.claim_id]
        assert graph.view("bob", "lives_in") == "Osaka"
