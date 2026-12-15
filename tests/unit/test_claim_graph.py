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
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.plugin_abi import AssociativeQuery, ClaimDraft


@contextmanager
def _open_graph(tmp_path: Path) -> Iterator[tuple[Connections, ClaimGraphStore, ClaimGraph]]:
    connections = Connections(tmp_path)
    try:
        store = ClaimGraphStore(connections)
        graph = ClaimGraph(store)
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
                    subject_id="alice",
                    predicate="location",
                    object_value={"place": "home"},
                    confidence=0.70,
                    evidence_refs=("span_1", "blob_1"),
                )
            ],
            known_at_ns=1_000,
        )
        assert len(first) == 1
        assert first[0].epoch == 1
        assert graph.view("alice", "location") == {"place": "home"}

        # Duplicate / subset evidence_refs for the same (subject, predicate, object) must NOT inflate.
        dup_exact = graph.append_claims(
            "plugin.b",
            "1.0.0",
            [
                _draft(
                    subject_id="alice",
                    predicate="location",
                    object_value={"place": "home"},
                    confidence=0.99,
                    evidence_refs=("span_1",),
                )
            ],
            known_at_ns=2_000,
        )
        assert dup_exact == ()
        assert store.count_claims() == 1
        assert store.read_claim_view("alice", "location") is not None
        assert graph.query_claims(subject_id="alice")[0].confidence == pytest.approx(0.70)

        # Independent evidence_refs IS accepted and wins by higher confidence.
        independent = graph.append_claims(
            "plugin.b",
            "1.0.0",
            [
                _draft(
                    subject_id="alice",
                    predicate="location",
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
                    subject_id="alice",
                    predicate="location",
                    object_value={"place": "cafe"},
                    confidence=0.90,
                    evidence_refs=("span_2",),
                )
            ],
            known_at_ns=3_000,
        )
        assert len(competing) == 1
        assert graph.view("alice", "location") == {"place": "cafe"}

        # Equal confidence breaks tie by newer known_at_ns.
        newer_tie = graph.append_claims(
            "plugin.d",
            "1.0.0",
            [
                _draft(
                    subject_id="alice",
                    predicate="location",
                    object_value={"place": "lab"},
                    confidence=0.90,
                    evidence_refs=("span_3",),
                )
            ],
            known_at_ns=4_000,
        )
        assert len(newer_tie) == 1
        assert graph.view("alice", "location") == {"place": "lab"}

        # Monotonic epoch and append-only status log.
        append_epochs = [
            first[0].epoch,
            independent[0].epoch,
            competing[0].epoch,
            newer_tie[0].epoch,
        ]
        assert append_epochs == [1, 2, 3, 4]
        assert [entry.epoch for entry in store.list_status_log()] == [1, 2, 3, 4]


def test_store_status_lattice_forbids_downgrade(tmp_path: Path) -> None:
    with _open_graph(tmp_path) as (_conns, store, graph):
        (claim,) = graph.append_claims(
            "plugin.a",
            "1.0.0",
            [_draft(subject_id="s1", predicate="p1", object_value="v1", evidence_refs=("e1",))],
            known_at_ns=100,
        )
        assert STATUS_RANK == {"active": 0, "contested": 1, "retracted": 2, "plugin_revoked": 3}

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
        report = graph.inject_counter_evidence("user", [root.claim_id], reason="gps_drift")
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
        assert contested_view.status == "contested"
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
