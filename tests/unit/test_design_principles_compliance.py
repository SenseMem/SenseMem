"""End-to-end compliance tests for SenseMem's 6 Feishu design principles."""

from __future__ import annotations

import asyncio
import pathlib
import shutil
import sqlite3
import time
from collections.abc import Sequence

import numpy as np
import pytest

from sensemem import AssociativeQuery, Memory, MemoryPlugins, MemorySettings, Modality
from sensemem.api.schemas import AssociativeQueryRequest
from sensemem.builtin_plugins import default_builtin_plugins
from sensemem.builtin_plugins.agentic_identity import (
    AgenticIdentityPlugin,
    FaceObservationCue,
    VoiceObservationCue,
    fuse_identity_factors,
)
from sensemem.builtin_plugins.doa import DoASourceEstimate
from sensemem.builtin_plugins.mcp_adapter import MCPToolDescriptor
from sensemem.builtin_plugins.policies import (
    AdaptiveSpanCutterPolicyPlugin,
    BLCICMRConsolidationPlugin,
    PhaseVoIGatePolicyPlugin,
    PredicateTieredConflictPolicyPlugin,
    SalienceKVPagerPolicyPlugin,
)
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
from sensemem.capabilities import MemoryCapabilities
from sensemem.duplex import DuplexMemorySession, DuplexSessionConfig
from sensemem.exceptions import MemoryNotFoundError, StorageError, ValidationError
from sensemem.infrastructure.local.store._schema import REQUIRED_TABLES, SCHEMA_VERSION
from sensemem.infrastructure.local.store.local_store import LocalStore
from sensemem.kernel.claim_graph import combine_log_odds
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.kernel.tool_projector import PluginToolProjector
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.models.minicpm_o5_realtime import MiniCPMO5RealtimeClient, SessionCreatedEvent
from sensemem.plugin_abi import (
    AgentToolContext,
    AgentToolMemoryView,
    ClaimDraft,
    DeviceProfileConfig,
    PluginInput,
    PluginManifest,
    PluginOutput,
    StreamFrame,
    ToolSpec,
    TriggerTier,
)
from sensemem.redaction import (
    REDACTED_PERSON,
    is_remote_endpoint,
    is_remote_plugin,
    redact_biometric_mapping,
    redact_biometric_text,
)


class _CountingEmbedder:
    embedding_capabilities = frozenset({Modality.TEXT})
    embedding_model = "compliance-embed"
    embedding_space = "compliance:4"
    embedding_dimension = 4

    def __init__(self) -> None:
        self.query_calls = 0
        self.doc_calls = 0

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        if task == EmbedTask.QUERY:
            self.query_calls += 1
        else:
            self.doc_calls += 1
        return tuple((1.0, 0.0, 0.0, 0.0) for _ in inputs)

    def close(self) -> None:
        pass


class _StubToolPlugin:
    def __init__(
        self,
        plugin_id: str,
        tool_name: str,
        allowed_phases: frozenset[str],
        *,
        fail: bool = False,
    ) -> None:
        self._fail = fail
        self._manifest = PluginManifest(
            plugin_id=plugin_id,
            version="1.0.0",
            role="agent_tool",
            capabilities=frozenset({f"test.{tool_name}"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            tool_specs=(
                ToolSpec(
                    name=tool_name,
                    description=f"Stub {tool_name}",
                    input_schema={"type": "object", "properties": {}},
                    allowed_phases=frozenset(allowed_phases),  # type: ignore[arg-type]
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def invoke_tool(
        self, tool_name: str, arguments: object, context: AgentToolContext
    ) -> dict[str, object]:
        del arguments, context
        if self._fail:
            raise RuntimeError("boom")
        return {"tool": tool_name}

    def close(self) -> None:
        pass


class _IdleBackfillProbePlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.idle_probe",
            version="1.0.0",
            capabilities=frozenset({"test.idle"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"idle_backfill"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        return PluginOutput()

    def close(self) -> None:
        pass


def test_p1_immutable_evidence_three_clocks_pending_confirmation_and_rollback(
    tmp_path: pathlib.Path,
) -> None:
    assert SCHEMA_VERSION == 33
    assert len(REQUIRED_TABLES) == 19
    assert "stream_blobs" in REQUIRED_TABLES

    with Memory(tmp_path / "p1", embedder=_CountingEmbedder()) as memory:
        rec = memory.add("keys are inside the blue box")
        claims = memory.query_claims(subject_id=rec.id)
        assert claims
        assert claims[0].event_time_ns is not None
        assert claims[0].valid_from_ns >= 0
        assert claims[0].known_at_ns >= 0

        assert memory.delete(rec.id) is True
        assert memory.delete(rec.id) is False
        with pytest.raises(MemoryNotFoundError):
            memory.get(rec.id)

        # Immutable EventSpan survives logical delete and re-add reuses it.
        readded = memory.add("keys are inside the blue box")
        assert readded.id == rec.id

        conn = sqlite3.connect(tmp_path / "p1" / "state.sqlite3")
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM event_spans WHERE span_id = ?", (rec.id,)
            ).fetchone()
            assert row is not None and row[0] == 1
        finally:
            conn.close()

        # Sensor CAS bytes & stream_blobs recorded without conflating mono into wall clock.
        samples = np.ones((4, 3), dtype=np.float32) * 2.5
        memory.ingest_frame(
            StreamFrame.from_samples(
                stream_id="s_sensor",
                channel_id="imu.0",
                mono_ns=1_000,
                wall_utc_ns=0,
                media_type="sensor/imu",
                samples=samples,
                sample_rate_hz=100.0,
            ),
            auto_seal=False,
        )
        memory.ingest_frame(
            StreamFrame(
                stream_id="s_sensor",
                channel_id="cam.0",
                mono_ns=2_000,
                wall_utc_ns=1_700_000_000_000_000_000,
                media_type="image/jpeg",
                payload=b"\xff\xd8\xff\xe0sensor\xff\xd9",
            ),
            auto_seal=False,
        )
        span = memory.seal_evidence_span("s_sensor", 0, 2_000_000_000, run_plugins=False)
        assert span.wall_start_ns != span.mono_start_ns
        blob_files = list((tmp_path / "p1" / "evidence_blobs").rglob("*"))
        assert any(p.is_file() for p in blob_files)
        conn = sqlite3.connect(tmp_path / "p1" / "state.sqlite3")
        try:
            sb_row = conn.execute("SELECT COUNT(*) FROM stream_blobs").fetchone()
            assert sb_row is not None and sb_row[0] >= 1
        finally:
            conn.close()

        # Conflicting entity_label claims mark the identity cluster pending_confirmation;
        # revoking id.plugin rolls back the dependent child claim via BFS.
        (c1, c2) = memory._claim_graph.append_claims(
            "id.plugin",
            "1.0.0",
            (
                ClaimDraft(
                    kind="entity_label",
                    subject_id="speaker_x",
                    predicate="name",
                    object_value="alice",
                    confidence=0.8,
                    evidence_refs=(span.span_id,),
                    valid_from_ns=10,
                ),
                ClaimDraft(
                    kind="entity_label",
                    subject_id="speaker_x",
                    predicate="name",
                    object_value="bob",
                    confidence=0.75,
                    evidence_refs=(span.span_id,),
                    valid_from_ns=20,
                ),
            ),
        )
        clusters = [
            c
            for c in memory.entity_clusters()
            if isinstance((members := c["members"]), list | tuple) and "speaker_x" in members
        ]
        assert clusters and clusters[0]["status"] == "pending_confirmation"
        (child,) = memory._claim_graph.append_claims(
            "reasoner.plugin",
            "1.0.0",
            (
                ClaimDraft(
                    kind="state",
                    subject_id="speaker_x",
                    predicate="location",
                    object_value="kitchen",
                    confidence=0.9,
                    evidence_refs=(span.span_id,),
                    valid_from_ns=25,
                    depends_on=(c1.claim_id,),
                ),
            ),
        )
        rev = memory.revoke_plugin_claims("id.plugin")
        assert c1.claim_id in rev.revoked_claim_ids
        assert c2.claim_id in rev.revoked_claim_ids
        assert child.claim_id in rev.retracted_claim_ids


def test_p2_five_policy_families_and_device_profiles(tmp_path: pathlib.Path) -> None:
    assert (
        DeviceProfileConfig.for_profile("glasses").max_concurrency
        < DeviceProfileConfig.for_profile("mobile").max_concurrency
        < DeviceProfileConfig.for_profile("edge_host").max_concurrency
    )
    assert DeviceProfileConfig.for_profile("glasses").backfill_rate_ms_per_s == 0.0
    assert DeviceProfileConfig.for_profile("glasses").default_isolation == "thread"

    policy_plugins = (
        AdaptiveSpanCutterPolicyPlugin(),
        BLCICMRConsolidationPlugin(max_causes=8),
        PredicateTieredConflictPolicyPlugin(),
        PhaseVoIGatePolicyPlugin(),
        SalienceKVPagerPolicyPlugin(),
    )
    with Memory.from_plugins(
        tmp_path / "p2",
        plugins=MemoryPlugins(embedder=_CountingEmbedder(), plugins=policy_plugins),
    ) as memory:
        by_kind = {m.policy_kind: m.plugin_id for m in memory.list_plugins() if m.role == "policy"}
        assert {
            "span_cutter",
            "consolidation",
            "conflict_resolution",
            "proactive_gate",
            "kv_paging",
        } <= set(by_kind)


def test_p3_zero_sensor_default_voice_only_projection_and_breaker_hiding(
    tmp_path: pathlib.Path,
) -> None:
    assert MemorySettings().enable_default_plugins is False
    with Memory(tmp_path / "p3_zero", embedder=_CountingEmbedder()) as memory:
        ids = {m.plugin_id for m in memory.list_plugins()}
        assert "sensemem.builtin.face" not in ids
        assert "sensemem.builtin.doa" not in ids
        assert "sensemem.builtin.agentic_identity" not in ids

    # Voice-only companion degrades cleanly with no face or DoA tools projected.
    with Memory(tmp_path / "p3_voice", embedder=_CountingEmbedder()) as memory:
        memory.register_plugin(VoiceprintPlugin(open_set_clustering=True))
        memory.register_plugin(AgenticIdentityPlugin())
        session = DuplexMemorySession(memory, MiniCPMO5RealtimeClient(api_key="sk-local"))
        tool_names = {d["name"] for d in session._projector.project_definitions()}
        assert "doa_localize" not in tool_names
        assert "identity_probe" in tool_names

    # Stable projection ordering, phase deferral, and open breaker hiding broken tools.
    with LocalStore(tmp_path / "proj_a") as store_a, LocalStore(tmp_path / "proj_b") as store_b:
        rt_a = PluginRuntime(store=store_a.evidence_axis)
        rt_b = PluginRuntime(store=store_b.evidence_axis)
        p1 = _StubToolPlugin("plug.alpha", "alpha_tool", frozenset({"listening"}))
        p2 = _StubToolPlugin("plug.beta", "beta_tool", frozenset({"listening", "speaking"}))
        rt_a.register_plugin(p1)
        rt_a.register_plugin(p2)
        rt_b.register_plugin(p2)
        rt_b.register_plugin(p1)

        proj_a = PluginToolProjector(rt_a)
        proj_b = PluginToolProjector(rt_b)
        assert proj_a.project_definitions() == proj_b.project_definitions()

        ctx_speak = AgentToolContext(memory=object(), stream_id="s1", phase="speaking")
        ok, payload = proj_a.execute_tool("alpha_tool", {}, ctx_speak)
        assert ok is False
        assert payload["status"] == "deferred"
        assert payload["code"] == "phase_deferred"

        flaky = _StubToolPlugin("plug.flaky", "flaky_tool", frozenset({"listening"}), fail=True)
        rt_a.register_plugin(flaky)
        ctx_listen = AgentToolContext(memory=object(), stream_id="s1", phase="listening")
        for _ in range(5):
            rt_a.invoke_tool("plug.flaky", "flaky_tool", {}, ctx_listen)
        visible = {d["name"] for d in proj_a.project_definitions()}
        assert "flaky_tool" not in visible
        rt_a.close()
        rt_b.close()


def test_p4_lazy_hot_path_l0_budget_and_explain_query_plan_no_scan(
    tmp_path: pathlib.Path,
) -> None:
    req = AssociativeQueryRequest(text="keys", max_tier="L0", deadline_ms=5.0)
    assert req.to_query().max_tier == "L0"
    assert req.to_query().deadline_ms == 5.0

    emb = _CountingEmbedder()
    with Memory(tmp_path / "p4", embedder=emb) as memory:
        memory.register_plugin(_IdleBackfillProbePlugin())
        emb.doc_calls = 0
        emb.query_calls = 0
        memory.ingest_frame(
            StreamFrame(
                stream_id="s_lazy",
                channel_id="cam0",
                mono_ns=0,
                wall_utc_ns=1_700_000_000_000_000_000,
                media_type="image/jpeg",
                payload=b"\xff\xd8\xff\xd9",
            ),
            auto_seal=False,
        )
        memory.seal_evidence_span("s_lazy", 0, 1_000_000_000, run_plugins=False)
        assert emb.doc_calls == 0
        assert memory._salience.pending_count() > 0

        memory.add("spare bicycle key on top shelf")
        emb.query_calls = 0
        res = memory.search("spare bicycle key", max_tier="L0", deadline_ms=5.0)
        assert emb.query_calls == 0
        assert res.hits

        conn = sqlite3.connect(tmp_path / "p4" / "state.sqlite3")
        try:
            indexed_queries = [
                (
                    "event_spans_window",
                    "SELECT span_id FROM event_spans "
                    "WHERE stream_id = 's_lazy' AND mono_end_ns >= 0 AND mono_start_ns <= 10",
                ),
                (
                    "event_spans_mono_start",
                    "SELECT span_id FROM event_spans WHERE mono_start_ns >= 0 ORDER BY mono_start_ns",
                ),
                (
                    "stream_blobs_window",
                    "SELECT blob_id FROM stream_blobs "
                    "WHERE stream_id = 's_lazy' AND mono_end_ns >= 0 AND mono_start_ns <= 10",
                ),
                (
                    "sensor_chunks_window",
                    "SELECT chunk_id FROM sensor_chunks "
                    "WHERE stream_id = 's_lazy' AND channel_id = 'imu' "
                    "AND mono_end_ns >= 0 AND mono_start_ns <= 10",
                ),
                (
                    "claims_subject_status_kind",
                    "SELECT claim_id FROM claims "
                    "WHERE subject_id = 's_lazy' AND status = 'active' AND kind = 'memory_record'",
                ),
                (
                    "claim_status_log_epoch",
                    "SELECT claim_id FROM claim_status_log WHERE epoch > 0",
                ),
                (
                    "embeddings_plugin",
                    "SELECT embedding_id FROM embeddings WHERE plugin_id = 'sensemem.model.embedding'",
                ),
                (
                    "backfill_queue_plugin",
                    "SELECT span_id FROM backfill_queue "
                    "WHERE plugin_id = 'ext.idle_probe' AND status = 'pending'",
                ),
            ]
            for label, sql in indexed_queries:
                plan_lines = [row[3] for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}")]
                joined = " | ".join(plan_lines)
                assert "SCAN " not in joined, f"{label} did full table scan: {joined}"
        finally:
            conn.close()


def test_p5_zero_enrollment_identity_defaults_and_factor_fusion(
    tmp_path: pathlib.Path,
) -> None:
    plugins = default_builtin_plugins()
    by_id = {p.manifest.plugin_id: p for p in plugins}
    assert "sensemem.builtin.identity_linker" not in by_id
    assert "sensemem.builtin.doa" in by_id
    assert "sensemem.builtin.agentic_identity" in by_id
    for heavy_id in (
        "sensemem.builtin.face",
        "sensemem.builtin.voiceprint",
        "sensemem.builtin.asr",
    ):
        assert "seal_time" not in by_id[heavy_id].manifest.trigger_tiers
    assert DuplexSessionConfig().run_seal_plugins is False

    # 3-cue factor fusion separates two speakers cleanly.
    fused = fuse_identity_factors(
        faces=(
            FaceObservationCue("face_0", similarity=0.95, quality=0.9, visual_azimuth_deg=-20.0),
            FaceObservationCue("face_1", similarity=0.94, quality=0.9, visual_azimuth_deg=20.0),
        ),
        voices=(
            VoiceObservationCue("voice_0", similarity=0.92, azimuth_deg=-20.0),
            VoiceObservationCue("voice_1", similarity=0.91, azimuth_deg=20.0),
        ),
        doa_sources=(
            DoASourceEstimate(azimuth_deg=-20.0, confidence=0.95, in_fov=True, power_ratio=1.0),
            DoASourceEstimate(azimuth_deg=20.0, confidence=0.94, in_fov=True, power_ratio=1.0),
        ),
    )
    assert len({h.face_cluster_id for h in fused if h.face_cluster_id}) == 2
    assert {h.voice_cluster_id for h in fused} == {"voice_0", "voice_1"}

    # Voice-only mode preserves all voices without requiring face or DoA cues.
    voice_only = fuse_identity_factors(
        faces=(),
        voices=(
            VoiceObservationCue("voice_0", similarity=0.9),
            VoiceObservationCue("voice_1", similarity=0.88),
        ),
        doa_sources=(),
    )
    assert {h.voice_cluster_id for h in voice_only} == {"voice_0", "voice_1"}

    # Full zero-enrollment lifecycle via AgenticIdentityPlugin through PluginRuntime.
    with Memory(tmp_path / "p5", embedder=_CountingEmbedder()) as memory:
        memory.register_plugin(VoiceprintPlugin(open_set_clustering=True))
        memory.register_plugin(AgenticIdentityPlugin())
        rec = memory.add("Hello, I am Alice.")
        ctx = AgentToolContext(memory=memory, stream_id="s_voice")
        ok_bind, bound, _ = memory._plugin_runtime.invoke_tool(
            "sensemem.builtin.agentic_identity",
            "identity_bind",
            {
                "target_id": "voice_0",
                "display_name": "WrongName",
                "confidence": 0.9,
                "evidence_span_id": rec.id,
            },
            ctx,
        )
        assert ok_bind and bound is not None
        wrong_ids = bound["claim_ids"]
        assert isinstance(wrong_ids, list) and wrong_ids
        ok_corr, corr, _ = memory._plugin_runtime.invoke_tool(
            "sensemem.builtin.agentic_identity",
            "identity_correct",
            {
                "target_id": "voice_0",
                "wrong_claim_ids": wrong_ids,
                "replacement_name": "Alice",
            },
            ctx,
        )
        assert ok_corr and corr is not None and corr["retracted_claim_ids"] == wrong_ids


def test_p6_isolation_acl_redaction_and_zvec_rebuild(tmp_path: pathlib.Path) -> None:
    assert combine_log_odds((0.7, 0.7)) > 0.7
    assert combine_log_odds((0.3, 0.3)) < 0.3

    # Exclusive physical data_dir lock rejects a second owner immediately.
    shared_dir = tmp_path / "p6_lock"
    with Memory(shared_dir, embedder=_CountingEmbedder()) as memory:
        with pytest.raises(StorageError) as raised:
            Memory(shared_dir, embedder=_CountingEmbedder())
        assert raised.value.reason == "data_dir_in_use"

        # Untrusted AgentToolMemoryView blocks policy mutation and cross-plugin counter-evidence.
        rec = memory.add("alice owns the wrench")
        rec_claim = memory.query_claims(subject_id=rec.id)[0]
        view = AgentToolMemoryView(memory, caller_plugin_id="untrusted.agent")
        with pytest.raises(AttributeError):
            _ = view.register_plugin
        with pytest.raises(AttributeError):
            _ = view._claim_graph
        with pytest.raises(ValidationError):
            view.inject_counter_evidence(
                "sensemem.trusted.spoof",
                (rec_claim.claim_id,),
                reason="spoofed_overwrite",
            )

        # Forged evidence_refs rejected at ClaimGraph commit boundary.
        with pytest.raises(ValidationError):
            memory._claim_graph.append_claims(
                "untrusted.plugin",
                "1.0.0",
                (
                    ClaimDraft(
                        kind="fact",
                        subject_id="alice",
                        predicate="note",
                        object_value="forged",
                        confidence=0.9,
                        evidence_refs=("nonexistent_span_xyz",),
                        valid_from_ns=time.time_ns(),
                    ),
                ),
            )

    # Centralized biometric redaction detects remote clients/routers and scrubs fields.
    assert is_remote_endpoint("http://localhost:8000/v1") is False
    assert is_remote_endpoint("wss://api.modelbest.cn/v1/realtime") is True
    assert is_remote_plugin(MiniCPMO5RealtimeClient(api_key="sk-test")) is True
    # Default redaction is strictly opt-in; even when enabled, spatial/DoA/prosody survive.
    redacted = redact_biometric_mapping(
        {
            "pitch_hz": 215.0,
            "bbox": [1, 2, 3, 4],
            "embedding": [0.1, 0.2],
            "azimuth_deg": 32.0,
            "note": "face_cluster_0 spoke",
        }
    )
    assert redacted["pitch_hz"] == 215.0
    assert redacted["bbox"] == [1, 2, 3, 4]
    assert redacted["embedding"] == REDACTED_PERSON
    assert redacted["azimuth_deg"] == 32.0
    assert REDACTED_PERSON in str(redacted["note"])
    assert REDACTED_PERSON in redact_biometric_text("Alice said hi", aliases=("Alice",))

    # Obsolete legacy operations absent from MemoryCapabilities.
    caps = MemoryCapabilities(
        embedding=frozenset({Modality.TEXT}),
        embedding_model="m",
        embedding_space="s",
        embedding_dimension=4,
    )
    assert "perceive" not in caps.operations
    assert "transcribe" not in caps.operations
    assert "describe_vision" not in caps.operations

    # Deleted AND corrupted zvec/ auto-rebuild directly from SQLite embeddings.
    emb = _CountingEmbedder()
    data_dir = tmp_path / "p6_rebuild"
    with Memory(data_dir, embedder=emb, settings=MemorySettings(minimum_relevance=0)) as memory:
        rec = memory.add("golden compass inside drawer")
    shutil.rmtree(data_dir / "zvec")
    with Memory(data_dir, embedder=emb, settings=MemorySettings(minimum_relevance=0)) as memory:
        assert memory.search("golden compass").hits[0].id == rec.id
    # Corrupt zvec/ metadata and confirm wipe+rebuild succeeds on reopen.
    zvec_dir = data_dir / "zvec"
    shutil.rmtree(zvec_dir)
    zvec_dir.mkdir()
    (zvec_dir / "corrupt.bin").write_bytes(b"not-a-valid-zvec-index")
    with Memory(data_dir, embedder=emb, settings=MemorySettings(minimum_relevance=0)) as memory:
        assert memory.search("golden compass").hits[0].id == rec.id


def test_p0_audit_regressions(tmp_path: pathlib.Path) -> None:
    # 1. CJK alias redaction without ASCII word-boundary loss.
    assert REDACTED_PERSON in redact_biometric_text("张三说他拿了钥匙", aliases=("张三",))

    # 2. MCPToolDescriptor defaults include lazy_read_time.
    desc = MCPToolDescriptor(
        tool_id="mcp.sensor",
        accepted_media_types=frozenset({"sensor/temp"}),
        capabilities=frozenset({"perception.temp"}),
        input_schema={"type": "object", "properties": {}},
    )
    assert "lazy_read_time" in desc.trigger_tiers

    # 3. Glasses profile preserves OCRPlugin while skipping DoA/biometric plugins.
    with Memory(
        tmp_path / "glasses",
        embedder=_CountingEmbedder(),
        settings=MemorySettings(device_profile="glasses", enable_default_plugins=True),
    ) as mem_g:
        g_ids = {m.plugin_id for m in mem_g.list_plugins()}
        assert "sensemem.builtin.ocr" in g_ids
        assert "sensemem.builtin.doa" not in g_ids
        assert "sensemem.builtin.face" not in g_ids
        assert "sensemem.builtin.voiceprint" not in g_ids

    # 4. AgentToolMemoryView blocks _memory bypass, tri-temporal schedule evolution works,
    #    and EXPLAIN QUERY PLAN verifies indexed FTS5 rowid delete and backfill_queue lookup.
    with Memory(
        tmp_path / "regress",
        embedder=_CountingEmbedder(),
        settings=MemorySettings(enable_default_plugins=False, minimum_relevance=0.0),
    ) as mem_r:
        rec = mem_r.add("release review moved from Friday to Tuesday")
        view = AgentToolMemoryView(mem_r, caller_plugin_id="untrusted.tool")
        with pytest.raises(AttributeError):
            _ = view._memory

        mem_r._claim_graph.append_claims(
            "planner.plugin",
            "1.0.0",
            (
                ClaimDraft(
                    kind="state",
                    subject_id="release_review",
                    predicate="schedule",
                    object_value="Friday",
                    confidence=0.95,
                    evidence_refs=(rec.id,),
                    valid_from_ns=100,
                ),
            ),
        )
        mem_r._claim_graph.append_claims(
            "planner.plugin",
            "1.0.0",
            (
                ClaimDraft(
                    kind="state",
                    subject_id="release_review",
                    predicate="schedule",
                    object_value="Tuesday",
                    confidence=0.95,
                    evidence_refs=(rec.id,),
                    valid_from_ns=200,
                ),
            ),
        )
        assert mem_r.claim_view("release_review", "schedule") == "Tuesday"
        at_150 = [
            c
            for c in mem_r.claim_views_for_key("release_review", "schedule", include_history=True)
            if c.valid_from_ns <= 150 and (c.valid_until_ns is None or c.valid_until_ns >= 150)
        ]
        assert len(at_150) == 1 and at_150[0].object_value == "Friday"
        assert mem_r.associative_recall(AssociativeQuery(text="release", valid_at_ns=150))

        conn = sqlite3.connect(tmp_path / "regress" / "state.sqlite3")
        try:
            fts_plan = " | ".join(
                row[3]
                for row in conn.execute("EXPLAIN QUERY PLAN DELETE FROM claims_fts WHERE rowid = 1")
            )
            assert "INDEX 0:=" in fts_plan, f"claims_fts delete lacked rowid lookup: {fts_plan}"
            bq_plan = " | ".join(
                row[3]
                for row in conn.execute(
                    "EXPLAIN QUERY PLAN SELECT plugin_id FROM backfill_queue "
                    "WHERE span_id = 's1' AND status = 'pending'"
                )
            )
            assert "SCAN " not in bq_plan and "backfill_queue_span_status_idx" in bq_plan
        finally:
            conn.close()

    # 5. PluginToolProjector recovers cleanly after breaker cooldown (half-open probe).
    with LocalStore(tmp_path / "half_open") as store:
        rt = PluginRuntime(store=store.evidence_axis)
        flaky = _StubToolPlugin("plug.recover", "recover_tool", frozenset({"listening"}), fail=True)
        rt.register_plugin(flaky)
        proj = PluginToolProjector(rt)
        ctx = AgentToolContext(memory=object(), stream_id="s1", phase="listening")
        for _ in range(5):
            ok, _ = proj.execute_tool("recover_tool", {}, ctx)
            assert ok is False
        assert "recover_tool" not in {d["name"] for d in proj.project_definitions()}
        flaky._fail = False
        rt._plugins["plug.recover"].breaker._cooldown_ns = 10_000_000
        time.sleep(0.03)
        ok_rec, payload_rec = proj.execute_tool("recover_tool", {}, ctx)
        assert ok_rec is True and payload_rec["tool"] == "recover_tool"
        rt.close()

    # 6. DuplexMemorySession sends dynamic instructions even after config.system_prompt is stripped.
    class _PromptCaptureClient(MiniCPMO5RealtimeClient):
        def __init__(self) -> None:
            super().__init__(api_key="sk-local")
            self.captured_prompt: str | None = None

        async def connect(
            self,
            *,
            tools: Sequence[object] = (),
            system_prompt: str | None = None,
        ) -> SessionCreatedEvent:
            del tools
            self.captured_prompt = system_prompt
            return SessionCreatedEvent(session_id="s-cap")

    with Memory(
        tmp_path / "prompt_strip",
        embedder=_CountingEmbedder(),
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem_p:
        cap_client = _PromptCaptureClient()
        sess = DuplexMemorySession(mem_p, cap_client)
        asyncio.run(sess._connect_transport((), ("sensemem_recall",)))
        assert cap_client.captured_prompt is not None
        assert "sensemem_recall" in cap_client.captured_prompt
        assert "doa_localize" not in cap_client.captured_prompt
