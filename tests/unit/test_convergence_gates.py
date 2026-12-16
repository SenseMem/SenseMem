"""Machine-verifiable convergence gates (Gates 1-3) for the SenseMem microkernel."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import pytest

from sensemem import (
    AbstentionReason,
    AnswerPolicy,
    AnswerResult,
    AssociativeQuery,
    ClaimDraft,
    ClaimView,
    CrossModalIdentityPlugin,
    DeviceProfileConfig,
    EmbeddingPlugin,
    FacePlugin,
    GenerationPlugin,
    GenerationRouter,
    GroundingPlugin,
    MCPCapabilityDiscovery,
    MCPPluginAdapter,
    MCPToolDescriptor,
    Memory,
    MemoryCategory,
    MemoryPlugins,
    MemorySettings,
    MemorySpec,
    Modality,
    OmniPlugin,
    PluginConfig,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ReadContext,
    ReadProposal,
    SearchHit,
    StreamFrame,
    TriggerTier,
    VoiceprintPlugin,
)
from sensemem.exceptions import ModelError
from sensemem.infrastructure.local import LocalStore
from sensemem.infrastructure.local.zvec_index import ZvecIndex
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.models.base import EmbedTask, ModelInput

_BASE_WALL_NS = 1_700_000_000_000_000_000


class _StubEmbedder:
    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "stub-v1"

    @property
    def embedding_space(self) -> str:
        return "stub-space-v1"

    @property
    def embedding_dimension(self) -> int:
        return 4

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple((1.0, 0.0, 0.0, 0.0) for _ in inputs)

    def close(self) -> None:
        return None


def _extract_mouth_activity(claim: ClaimView) -> float | None:
    if isinstance(claim.object_value, Mapping):
        raw_mouth = claim.object_value.get("mouth_activity")
        if not isinstance(raw_mouth, bool) and isinstance(raw_mouth, int | float):
            return float(raw_mouth)
    return None


class _ActiveSpeakerLinkerPlugin:
    """Evidence-gated active speaker cross-modal linker matching the V1 ABI."""

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="sensemem.builtin.identity_linker",
            version="1.0.0",
            capabilities=frozenset({"identity.cross_modal"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time", "idle_backfill", "lazy_read_time"}),
            isolation="inline",
        )

    def _extract_observations(
        self, plugin_input: PluginInput
    ) -> tuple[list[tuple[ClaimView, float | None]], list[ClaimView]]:
        faces: list[tuple[ClaimView, float | None]] = []
        voices: list[ClaimView] = []
        for claim in plugin_input.existing_claims:
            if claim.status != "active":
                continue
            if not any(ref.startswith(plugin_input.span_id) for ref in claim.evidence_refs):
                continue
            if claim.predicate in {"face_observed", "face_obs"}:
                faces.append((claim, _extract_mouth_activity(claim)))
            elif claim.predicate in {"voice_observed", "voice_obs"}:
                voices.append(claim)
        return faces, voices

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        faces, voices = self._extract_observations(plugin_input)
        if not faces or not voices:
            return PluginOutput()

        mono_start, mono_end = plugin_input.mono_window_ns
        drafts: list[ClaimDraft] = []
        scored = sorted(
            ((c, 0.5 if m is None else m) for c, m in faces),
            key=lambda pair: pair[1],
            reverse=True,
        )
        top_claim, top_mouth = scored[0]
        second_mouth = scored[1][1] if len(scored) > 1 else 0.0
        should_merge = (
            top_mouth >= 0.70 and (top_mouth - second_mouth) >= 0.35
            if len(scored) > 1
            else top_mouth >= 0.30
        )

        for voice in voices:
            refs = tuple(dict.fromkeys([plugin_input.span_id, *top_claim.evidence_refs]))
            if should_merge:
                drafts.append(
                    ClaimDraft(
                        kind="identity_binding",
                        subject_id=top_claim.subject_id,
                        predicate="same_as",
                        object_value={"target": voice.subject_id, "mouth_activity": top_mouth},
                        confidence=min(top_claim.confidence, voice.confidence),
                        evidence_refs=refs,
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                        depends_on=(top_claim.claim_id, voice.claim_id),
                    )
                )
            else:
                drafts.append(
                    ClaimDraft(
                        kind="candidate_link",
                        subject_id=top_claim.subject_id,
                        predicate="candidate_same_as",
                        object_value={"target": voice.subject_id, "mouth_activity": top_mouth},
                        confidence=0.4,
                        evidence_refs=refs,
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                        depends_on=(top_claim.claim_id, voice.claim_id),
                    )
                )
        return PluginOutput(claims=tuple(drafts))

    def close(self) -> None:
        return None


class _PoisonedBadFacePlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="bad_face_v1",
            version="0.1.0",
            capabilities=frozenset({"identity.face"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        mono_start, mono_end = plugin_input.mono_window_ns
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id="face_bob",
                    predicate="poisoned_tag",
                    object_value={"tag": "spoofed_bob"},
                    confidence=0.95,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                ),
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_alice",
                    predicate="same_as",
                    object_value={"target": "face_bob"},
                    confidence=0.99,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                ),
            )
        )

    def close(self) -> None:
        return None


class _Gate3HungProcessPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.gate3_hung",
            version="1.0.0",
            capabilities=frozenset({"test.hung"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=100,
            max_standby=0,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if plugin_input.span_id.startswith("hang"):
            time.sleep(5.0)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="health",
                    object_value="ok",
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


class _Gate3CrashingProcessPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.gate3_crash",
            version="1.0.0",
            capabilities=frozenset({"test.crash"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=500,
            max_standby=0,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if plugin_input.span_id.startswith("crash"):
            os._exit(1)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="recovered",
                    object_value=True,
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


class _Gate3ForgedRefProcessPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.gate3_forged",
            version="1.0.0",
            capabilities=frozenset({"test.forged"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=500,
            max_standby=0,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="forged",
                    object_value="bad",
                    confidence=0.9,
                    evidence_refs=("ungranted_forged_ref",),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


def _resolve_identity_linker() -> OmniPlugin:
    spec = importlib.util.find_spec("sensemem.builtin_plugins.identity_linker")
    if spec is not None:
        module = importlib.import_module("sensemem.builtin_plugins.identity_linker")
        cls = module.__dict__.get("CrossModalIdentityPlugin")
        if callable(cls):
            instance = cls()
            if isinstance(instance, OmniPlugin):
                return instance
    return _ActiveSpeakerLinkerPlugin()


def _walking_imu_100hz() -> np.ndarray:
    t = np.arange(100, dtype=np.float64) / 100.0
    samples = np.zeros((100, 6), dtype=np.float32)
    samples[:, 0] = (0.4 * np.sin(2.0 * np.pi * 1.8 * t)).astype(np.float32)
    samples[:, 1] = (0.3 * np.cos(2.0 * np.pi * 1.8 * t)).astype(np.float32)
    samples[:, 2] = (9.81 + 0.9 * np.sin(2.0 * np.pi * 1.8 * t)).astype(np.float32)
    samples[:, 3] = (0.2 * np.sin(2.0 * np.pi * 1.8 * t)).astype(np.float32)
    return samples


def _still_imu_100hz() -> np.ndarray:
    samples = np.zeros((100, 6), dtype=np.float32)
    samples[:, 2] = 9.81
    return samples


def _ingest_gate1_streams(mem: Memory) -> None:
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id="glasses-1",
            channel_id="imu",
            mono_ns=0,
            wall_utc_ns=_BASE_WALL_NS,
            media_type="sensor/imu",
            samples=_walking_imu_100hz(),
            sample_rate_hz=100.0,
        )
    )
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id="glasses-1",
            channel_id="gps",
            mono_ns=0,
            wall_utc_ns=_BASE_WALL_NS,
            media_type="sensor/gps",
            samples=np.array([[37.7749, -122.4194]], dtype=np.float32),
            sample_rate_hz=1.0,
        )
    )
    mem.ingest_frame(
        StreamFrame(
            stream_id="glasses-1",
            channel_id="cam.rgb",
            mono_ns=100_000_000,
            wall_utc_ns=_BASE_WALL_NS + 100_000_000,
            media_type="image/jpeg",
            payload=b"glasses-frame-alice",
        )
    )
    mem.ingest_frame(
        StreamFrame(
            stream_id="glasses-1",
            channel_id="mic.audio",
            mono_ns=200_000_000,
            wall_utc_ns=_BASE_WALL_NS + 200_000_000,
            media_type="audio/wav",
            payload=b"glasses-audio-alice",
        )
    )
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id="phone-2",
            channel_id="imu",
            mono_ns=0,
            wall_utc_ns=_BASE_WALL_NS,
            media_type="sensor/imu",
            samples=_still_imu_100hz(),
            sample_rate_hz=100.0,
        )
    )
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id="phone-2",
            channel_id="gps",
            mono_ns=0,
            wall_utc_ns=_BASE_WALL_NS,
            media_type="sensor/gps",
            samples=np.array([[37.7897, -122.4014]], dtype=np.float32),
            sample_rate_hz=1.0,
        )
    )
    mem.ingest_frame(
        StreamFrame(
            stream_id="phone-2",
            channel_id="cam.rgb",
            mono_ns=100_000_000,
            wall_utc_ns=_BASE_WALL_NS + 100_000_000,
            media_type="image/jpeg",
            payload=b"phone-frame-bob",
        )
    )


def _build_mcp_face_voice_adapter() -> MCPPluginAdapter:
    def mcp_face_voice_tool(args: Mapping[str, object]) -> Mapping[str, object]:
        if "event_id" not in args or "channels" not in args:
            raise ValueError("expected non-canonical keys event_id and channels")
        span_id = str(args["event_id"])
        raw_channels = args["channels"]
        if not isinstance(raw_channels, Mapping):
            raise ValueError("channels must be a mapping")
        claims: list[dict[str, object]] = []
        person = "alice" if "glasses" in span_id else "bob"
        cam = raw_channels.get("cam.rgb")
        if isinstance(cam, Mapping):
            raw_bids = cam.get("blob_ids")
            bids = [str(b) for b in raw_bids] if isinstance(raw_bids, list) else []
            claims.append(
                {
                    "kind": "identity_binding",
                    "subject_id": person,
                    "predicate": "face_observed",
                    "object_value": {"entity_id": person, "source": "mcp_face"},
                    "confidence": 0.94,
                    "evidence_refs": [f"{span_id}:cam.rgb", *bids],
                }
            )
        mic = raw_channels.get("mic.audio")
        if isinstance(mic, Mapping):
            raw_bids = mic.get("blob_ids")
            bids = [str(b) for b in raw_bids] if isinstance(raw_bids, list) else []
            claims.append(
                {
                    "kind": "identity_binding",
                    "subject_id": person,
                    "predicate": "voice_observed",
                    "object_value": {"entity_id": person, "source": "mcp_voice"},
                    "confidence": 0.91,
                    "evidence_refs": [f"{span_id}:mic.audio", *bids],
                }
            )
        return {"claims": claims}

    def repair_fn(payload: Mapping[str, object], _error_msg: str) -> Mapping[str, object]:
        return {"event_id": payload["span_id"], "channels": payload["channels"]}

    manifest = PluginManifest(
        plugin_id="ext.mcp_face_voice",
        version="1.0.0",
        capabilities=frozenset({"identity.face", "identity.voiceprint"}),
        accepted_media_types=frozenset({"image/*", "audio/*"}),
        trigger_tiers=frozenset({"seal_time", "idle_backfill"}),
        isolation="thread",
        timeout_ms=500,
    )
    return MCPPluginAdapter(manifest, mcp_face_voice_tool, repair_fn=repair_fn)


def test_gate1_zero_kernel_hotplug_imu_gps_and_mcp(tmp_path: Path) -> None:
    gazetteer = {
        "home": (37.7749, -122.4194),
        "office": (37.7897, -122.4014),
    }
    adapter = _build_mcp_face_voice_adapter()
    with Memory.from_plugins(
        tmp_path / "gate1",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        mem.register_plugin(GroundingPlugin(gazetteer=gazetteer, imu_sample_rate_hz=100.0))
        mem.register_plugin(adapter)

        _ingest_gate1_streams(mem)
        mem.seal_evidence_span(
            "glasses-1", 0, 990_000_000, span_id="span_glasses_1", run_plugins=True
        )
        mem.seal_evidence_span("phone-2", 0, 990_000_000, span_id="span_phone_2", run_plugins=True)

        assert adapter.crystallized is True
        assert adapter.repair_calls == 2
        repeat_res = mem.run_plugin_on_span("ext.mcp_face_voice", "span_glasses_1")
        assert repeat_res.ok
        assert adapter.repair_calls == 2

        glasses_win = mem.load_evidence_window("glasses-1", 0, 990_000_000)
        phone_win = mem.load_evidence_window("phone-2", 0, 990_000_000)
        assert glasses_win["imu"].sample_count == 100
        assert phone_win["imu"].sample_count == 100
        assert not np.allclose(glasses_win["imu"].samples_array(), phone_win["imu"].samples_array())
        assert glasses_win["cam.rgb"].blob_ids != phone_win["cam.rgb"].blob_ids
        assert "mic.audio" in glasses_win
        assert "mic.audio" not in phone_win

        glasses_place = mem.claim_view("span_glasses_1", "Place")
        phone_place = mem.claim_view("span_phone_2", "Place")
        assert isinstance(glasses_place, Mapping) and glasses_place["place"] == "home"
        assert isinstance(phone_place, Mapping) and phone_place["place"] == "office"
        glasses_act = mem.claim_view("span_glasses_1", "Activity")
        phone_act = mem.claim_view("span_phone_2", "Activity")
        assert isinstance(glasses_act, Mapping) and glasses_act["activity"] == "walking"
        assert isinstance(phone_act, Mapping) and phone_act["activity"] == "still"

        mcp_claims = mem.query_claims(plugin_id="ext.mcp_face_voice", status="active")
        face_subjects = {c.subject_id for c in mcp_claims if c.predicate == "face_observed"}
        assert face_subjects == {"alice", "bob"}

        walk_hits = mem.associative_recall(
            AssociativeQuery(
                place="home",
                activity="walking",
                entity_ids=frozenset({"alice"}),
            )
        )
        assert walk_hits and walk_hits[0].span_id == "span_glasses_1"

        office_hits = mem.associative_recall(
            AssociativeQuery(
                place="office",
                activity="still",
                entity_ids=frozenset({"bob"}),
            )
        )
        assert office_hits and office_hits[0].span_id == "span_phone_2"


def _setup_gate2_historical_and_plugins(
    mem: Memory,
    *,
    hist_vec: list[float],
    alice_vec: list[float],
    bob_vec: list[float],
    carol_vec: list[float],
) -> None:
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id="cam-main",
            channel_id="face.descriptor",
            mono_ns=0,
            wall_utc_ns=_BASE_WALL_NS,
            media_type="image/x-face-descriptor",
            samples=np.array([hist_vec], dtype=np.float32),
            sample_rate_hz=1.0,
        )
    )
    mem.seal_evidence_span("cam-main", 0, 500_000_000, span_id="span_hist", run_plugins=True)
    assert mem.query_claims(plugin_id="sensemem.builtin.face", status="active") == ()

    face_plugin = FacePlugin(
        gallery={
            "face_hist": hist_vec,
            "face_alice": alice_vec,
            "face_bob": bob_vec,
            "face_carol": carol_vec,
        }
    )
    voice_plugin = VoiceprintPlugin(
        embedding_gallery={
            "voice_spkr_a": alice_vec,
            "voice_offscreen": carol_vec,
        }
    )
    mem.register_plugin(face_plugin, enqueue_backfill=True)
    mem.register_plugin(voice_plugin, enqueue_backfill=False)
    backfill = mem.step_backfill(max_steps=10, respect_budget=False)
    assert backfill.succeeded >= 1
    hist_claims = mem.query_claims(
        plugin_id="sensemem.builtin.face", subject_id="face_hist", status="active"
    )
    assert len(hist_claims) == 1 and hist_claims[0].predicate == "face_observed"


def _assert_claim_edges_uses_child_index(mem: Memory, child_claim_id: str) -> None:
    with mem._store._connections.read_transaction() as conn:
        plan_rows = conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT e.child_claim_id, e.parent_claim_id, c.status
            FROM claim_edges AS e
            JOIN claims AS c ON c.claim_id = e.parent_claim_id
            WHERE e.child_claim_id IN (?)
            ORDER BY e.child_claim_id, e.parent_claim_id
            """,
            (child_claim_id,),
        ).fetchall()
    details = [str(row["detail"]) for row in plan_rows]
    assert any("claim_edges_child_idx" in detail for detail in details)
    assert not any(
        "SCAN" in detail and ("claim_edges" in detail or "AS e" in detail or " e " in detail)
        for detail in details
    )


def test_gate2_adversarial_cross_modal_identity_and_clean_rollback(tmp_path: Path) -> None:
    hist_vec = [1.0, 0.0, 0.0, 0.0]
    alice_vec = [0.0, 1.0, 0.0, 0.0]
    bob_vec = [0.0, 0.0, 1.0, 0.0]
    carol_vec = [0.0, 0.0, 0.0, 1.0]

    with Memory.from_plugins(
        tmp_path / "gate2",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        _setup_gate2_historical_and_plugins(
            mem,
            hist_vec=hist_vec,
            alice_vec=alice_vec,
            bob_vec=bob_vec,
            carol_vec=carol_vec,
        )

        # Multi-person in frame with single active speaker + off-screen voice span.
        graph = mem._claim_graph
        linker = _resolve_identity_linker()
        mem.register_plugin(linker, enqueue_backfill=False)

        graph.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_alice",
                    predicate="face_observed",
                    object_value={"entity_id": "face_alice", "mouth_activity": 0.90},
                    confidence=0.95,
                    evidence_refs=("span_multi",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                ),
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_bob",
                    predicate="face_observed",
                    object_value={"entity_id": "face_bob", "mouth_activity": 0.05},
                    confidence=0.95,
                    evidence_refs=("span_multi",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                ),
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_carol",
                    predicate="face_observed",
                    object_value={"entity_id": "face_carol", "mouth_activity": 0.05},
                    confidence=0.92,
                    evidence_refs=("span_offscreen",),
                    valid_from_ns=3_000_000_000,
                    valid_until_ns=4_000_000_000,
                ),
            ],
        )
        graph.append_claims(
            "sensemem.builtin.voiceprint",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_spkr_a",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_spkr_a", "pitch_hz": 195.0},
                    confidence=0.90,
                    evidence_refs=("span_multi",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                ),
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_offscreen",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_offscreen", "pitch_hz": 120.0},
                    confidence=0.88,
                    evidence_refs=("span_offscreen",),
                    valid_from_ns=3_000_000_000,
                    valid_until_ns=4_000_000_000,
                ),
            ],
        )

        # Seal spans so linker runs across both multi-speaker and off-screen voice spans.
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam-main",
                channel_id="cam.rgb",
                mono_ns=1_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000_000,
                media_type="image/jpeg",
                payload=b"multi-speaker",
            )
        )
        mem.seal_evidence_span(
            "cam-main", 1_000_000_000, 2_000_000_000, span_id="span_multi", run_plugins=False
        )
        multi_res = mem.run_plugin_on_span(linker.manifest.plugin_id, "span_multi")
        assert multi_res.ok

        mem.ingest_frame(
            StreamFrame(
                stream_id="cam-main",
                channel_id="cam.rgb",
                mono_ns=3_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 3_000_000_000,
                media_type="image/jpeg",
                payload=b"offscreen-voice",
            )
        )
        mem.seal_evidence_span(
            "cam-main",
            3_000_000_000,
            4_000_000_000,
            span_id="span_offscreen",
            run_plugins=False,
        )
        off_res = mem.run_plugin_on_span(linker.manifest.plugin_id, "span_offscreen")
        assert off_res.ok

        # Verify active speaker gate merged face_alice+voice_spkr_a only, and offscreen stayed unmerged.
        c_alice = graph.cluster_for("face_alice")
        c_bob = graph.cluster_for("face_bob")
        c_carol = graph.cluster_for("face_carol")
        c_off_voice = graph.cluster_for("voice_offscreen")
        assert c_alice is not None and isinstance(c_alice["members"], list)
        assert set(c_alice["members"]) == {"face_alice", "voice_spkr_a"}
        assert c_bob is not None and c_bob["members"] == ["face_bob"]
        assert c_carol is not None and c_carol["members"] == ["face_carol"]
        assert c_off_voice is not None and c_off_voice["members"] == ["voice_offscreen"]
        assert mem.query_claims(kind="candidate_link", status="active")

        # Delayed naming + conflicting label marks claim_view as contested.
        graph.append_claims(
            "namer_1",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_alice",
                    predicate="label",
                    object_value={"name": "Alice"},
                    confidence=0.85,
                    evidence_refs=("span_multi",),
                    valid_from_ns=1_000_000_000,
                )
            ],
        )
        assert mem.claim_view("face_alice", "label") == {"name": "Alice"}
        graph.append_claims(
            "namer_2",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_alice",
                    predicate="label",
                    object_value={"name": "Alicia"},
                    confidence=0.90,
                    evidence_refs=("span_multi",),
                    valid_from_ns=1_000_000_000,
                )
            ],
        )
        assert mem.claim_view("face_alice", "label") is None
        contested_view = mem._store.claim_graph.read_claim_view("face_alice", "label")
        assert contested_view is not None and contested_view.status == "contested"

        # Poisoned bad_face_v1 + dependent CoPresence claim, then C1 + C2 clean rollback.
        mem.register_plugin(_PoisonedBadFacePlugin(), enqueue_backfill=False)
        poison_res = mem.run_plugin_on_span("bad_face_v1", "span_multi")
        assert poison_res.ok
        poison_claims = mem.query_claims(plugin_id="bad_face_v1", status="active")
        assert len(poison_claims) == 2
        poison_obs = next(c for c in poison_claims if c.predicate == "poisoned_tag")
        poison_merge = next(c for c in poison_claims if c.predicate == "same_as")

        (copres_claim,) = graph.append_claims(
            "ext.scene_fusion",
            "1.0.0",
            [
                ClaimDraft(
                    kind="context_primitive",
                    subject_id="span_multi",
                    predicate="CoPresence",
                    object_value={"entities": ["face_alice", "face_bob"]},
                    confidence=0.90,
                    evidence_refs=("span_multi",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                    depends_on=(poison_obs.claim_id, poison_merge.claim_id),
                )
            ],
        )
        assert mem.claim_view("span_multi", "CoPresence") == {
            "entities": ["face_alice", "face_bob"]
        }
        merged_alice = graph.cluster_for("face_alice")
        assert (
            merged_alice is not None
            and isinstance(merged_alice["members"], list)
            and "face_bob" in merged_alice["members"]
        )

        # C1: inject_counter_evidence contests poison_obs -> dependent CoPresence becomes contested.
        c1_report = mem.inject_counter_evidence(
            "user.verifier", [poison_obs.claim_id], reason="bad_face_contested"
        )
        assert copres_claim.claim_id in c1_report.contested_claim_ids

        # C2: revoke_plugin_claims("bad_face_v1") revokes poison_merge -> CoPresence retracted cleanly.
        c2_report = mem.revoke_plugin_claims("bad_face_v1", reason="bad_model_rollback")
        assert poison_merge.claim_id in c2_report.revoked_claim_ids
        assert copres_claim.claim_id in c2_report.retracted_claim_ids
        assert mem.query_claims(plugin_id="bad_face_v1", status="active") == ()
        assert mem.claim_view("span_multi", "CoPresence") is None
        assert mem.claim_view("face_bob", "poisoned_tag") is None
        active_views = mem._store.claim_graph.list_claim_views(status="active")
        assert not any(
            v.winning_claim_id
            in {poison_obs.claim_id, poison_merge.claim_id, copres_claim.claim_id}
            for v in active_views
        )

        # Verify 0 false merges across clusters after rollback.
        clusters = mem.entity_clusters()
        member_sets = [
            set(cluster["members"]) for cluster in clusters if isinstance(cluster["members"], list)
        ]
        assert {"face_alice", "voice_spkr_a"} in member_sets
        assert {"face_bob"} in member_sets
        assert {"face_carol"} in member_sets
        assert {"voice_offscreen"} in member_sets
        assert {"face_hist"} in member_sets
        _assert_claim_edges_uses_child_index(mem, copres_claim.claim_id)


def _count_zombie_children() -> int:
    my_pid = os.getpid()
    zombies = 0
    proc_root = Path("/proc")
    if not proc_root.exists():
        return 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rparen = stat_text.rfind(")")
        if rparen < 0:
            continue
        rest = stat_text[rparen + 2 :].split()
        if len(rest) >= 2 and rest[0] == "Z" and int(rest[1]) == my_pid:
            zombies += 1
    return zombies


def _sigkill_worker_main(db_dir_str: str, trial: int, conn: Connection) -> None:
    store = LocalStore(db_dir_str)
    axis = EvidenceAxis(store=store.evidence_axis)
    graph = ClaimGraph(store=store.claim_graph)

    committed_spans: list[tuple[str, int, int]] = []
    committed_claim_ids: list[str] = []
    trial_base = trial * 10_000_000_000
    for idx in range(2):
        mono_start = trial_base + idx * 2_000_000_000
        mono_end = mono_start + 980_000_000
        span_id = f"span_sigkill_t{trial}_{idx}"
        axis.ingest(
            StreamFrame.from_samples(
                stream_id=f"stream_{trial}",
                channel_id="imu",
                mono_ns=mono_start,
                wall_utc_ns=_BASE_WALL_NS + mono_start,
                media_type="sensor/imu",
                samples=_walking_imu_100hz(),
                sample_rate_hz=100.0,
            )
        )
        axis.ingest(
            StreamFrame.from_samples(
                stream_id=f"stream_{trial}",
                channel_id="gps",
                mono_ns=mono_start,
                wall_utc_ns=_BASE_WALL_NS + mono_start,
                media_type="sensor/gps",
                samples=np.array([[37.7749 + 0.001 * trial, -122.4194]], dtype=np.float32),
                sample_rate_hz=1.0,
            )
        )
        axis.ingest(
            StreamFrame(
                stream_id=f"stream_{trial}",
                channel_id="cam.rgb",
                mono_ns=mono_start + 100_000_000,
                wall_utc_ns=_BASE_WALL_NS + mono_start + 100_000_000,
                media_type="image/jpeg",
                payload=f"img-t{trial}-{idx}".encode(),
            )
        )
        axis.flush(f"stream_{trial}")
        span = axis.seal_span(f"stream_{trial}", mono_start, mono_end, span_id=span_id)
        claims = graph.append_claims(
            "gate3.sigkill_worker",
            "1.0.0",
            [
                ClaimDraft(
                    kind="context_primitive",
                    subject_id=span.span_id,
                    predicate="Activity",
                    object_value={"activity": "walking", "trial": trial},
                    confidence=0.95,
                    evidence_refs=(span.span_id,),
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                )
            ],
            known_at_ns=_BASE_WALL_NS + mono_end,
        )
        committed_spans.append((span.span_id, span.mono_start_ns, span.mono_end_ns))
        committed_claim_ids.extend(c.claim_id for c in claims)

    conn.send(("committed", trial, committed_spans, committed_claim_ids))

    step = 0
    while True:
        mono = trial_base + 5_000_000_000 + step * 50_000_000
        axis.ingest(
            StreamFrame.from_samples(
                stream_id=f"stream_{trial}",
                channel_id="imu",
                mono_ns=mono,
                wall_utc_ns=_BASE_WALL_NS + mono,
                media_type="sensor/imu",
                samples=_still_imu_100hz(),
                sample_rate_hz=100.0,
            )
        )
        if step % 4 == 0:
            axis.flush(f"stream_{trial}")
        if step == 2:
            conn.send(("ingesting", trial))
        step += 1
        time.sleep(0.005)


def _run_process_isolation_chaos(runtime_dir: Path) -> None:
    sample_in = PluginInput(
        span_id="ok_span",
        mono_window_ns=(0, 100),
        wall_window_ns=(_BASE_WALL_NS, _BASE_WALL_NS + 100),
        channel_slices={},
    )
    hang_1 = PluginInput(
        span_id="hang_1",
        mono_window_ns=(0, 100),
        wall_window_ns=(_BASE_WALL_NS, _BASE_WALL_NS + 100),
        channel_slices={},
    )
    hang_2 = PluginInput(
        span_id="hang_2",
        mono_window_ns=(0, 100),
        wall_window_ns=(_BASE_WALL_NS, _BASE_WALL_NS + 100),
        channel_slices={},
    )
    crash_in = PluginInput(
        span_id="crash_1",
        mono_window_ns=(0, 100),
        wall_window_ns=(_BASE_WALL_NS, _BASE_WALL_NS + 100),
        channel_slices={},
    )

    with LocalStore(runtime_dir) as store:
        rt = PluginRuntime(
            store=store.evidence_axis,
            profile=DeviceProfileConfig.for_profile("mobile"),
            failure_threshold=2,
            cooldown_seconds=0.08,
        )
        rt.register_plugin(_Gate3HungProcessPlugin())
        rt.register_plugin(_Gate3CrashingProcessPlugin())
        rt.register_plugin(_Gate3ForgedRefProcessPlugin())
        try:
            t0 = time.monotonic()
            r1 = rt.invoke("ext.gate3_hung", "seal_time", hang_1)
            elapsed = time.monotonic() - t0
            assert not r1.ok and r1.error_code == "timeout" and r1.killed_on_timeout is True
            assert elapsed < 1.5

            r2 = rt.invoke("ext.gate3_hung", "seal_time", hang_2)
            assert not r2.ok and r2.error_code == "timeout" and r2.breaker_state == "open"

            r_open = rt.invoke("ext.gate3_hung", "seal_time", sample_in)
            assert not r_open.ok and r_open.error_code == "circuit_open"

            time.sleep(0.09)
            r_rec = rt.invoke("ext.gate3_hung", "seal_time", sample_in)
            assert r_rec.ok and r_rec.breaker_state == "closed"

            c1 = rt.invoke("ext.gate3_crash", "seal_time", crash_in)
            assert not c1.ok and c1.error_code == "execution_failed"
            c2 = rt.invoke("ext.gate3_crash", "seal_time", sample_in)
            assert c2.ok

            f1 = rt.invoke("ext.gate3_forged", "seal_time", sample_in)
            assert not f1.ok and f1.error_code == "invalid_output"
        finally:
            rt.close()

    assert multiprocessing.active_children() == []
    assert _count_zombie_children() == 0


def test_gate3_multirate_chaos_and_5x_sigkill_recovery(tmp_path: Path) -> None:
    _run_process_isolation_chaos(tmp_path / "proc_chaos")

    db_dir = tmp_path / "sigkill_db"
    mp_ctx = multiprocessing.get_context("spawn")
    expected_spans: dict[str, tuple[int, int]] = {}
    expected_claims: set[str] = set()

    for trial in range(5):
        parent_conn, child_conn = mp_ctx.Pipe(duplex=False)
        proc = mp_ctx.Process(
            target=_sigkill_worker_main,
            args=(str(db_dir), trial, child_conn),
            daemon=False,
        )
        proc.start()
        child_conn.close()
        try:
            assert parent_conn.poll(15.0), f"trial {trial} timed out before commit"
            msg1 = parent_conn.recv()
            assert msg1[0] == "committed" and msg1[1] == trial
            for span_id, mono_start, mono_end in msg1[2]:
                expected_spans[str(span_id)] = (int(mono_start), int(mono_end))
            expected_claims.update(str(cid) for cid in msg1[3])

            assert parent_conn.poll(10.0), f"trial {trial} timed out before ingesting signal"
            msg2 = parent_conn.recv()
            assert msg2 == ("ingesting", trial)
            assert proc.pid is not None
            os.kill(proc.pid, signal.SIGKILL)
        finally:
            proc.join(timeout=5.0)
            parent_conn.close()

        assert proc.exitcode == -signal.SIGKILL

        with LocalStore(db_dir) as reopened:
            with reopened._connections.connection() as conn:
                integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
            assert integrity_row is not None and str(integrity_row[0]) == "ok"

            axis = EvidenceAxis(store=reopened.evidence_axis)
            graph = ClaimGraph(store=reopened.claim_graph)
            for span_id, (mono_start, mono_end) in expected_spans.items():
                span = axis.get_span(span_id)
                assert span is not None, f"lost committed span {span_id} after trial {trial}"
                assert (span.mono_start_ns, span.mono_end_ns) == (mono_start, mono_end)

            active_ids = {c.claim_id for c in graph.query_claims(status="active")}
            missing_claims = expected_claims - active_ids
            assert not missing_claims, (
                f"lost committed claims after trial {trial}: {missing_claims}"
            )
            axis.close()

    assert multiprocessing.active_children() == []
    assert _count_zombie_children() == 0


class _HotSurprisePlugin:
    def __init__(self, trace_log: list[str]) -> None:
        self._trace_log = trace_log

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.hot_surprise",
            version="1.0.0",
            capabilities=frozenset({"perception.hot_surprise"}),
            accepted_media_types=frozenset({"image/*"}),
            trigger_tiers=frozenset({"hot_path", "seal_time"}),
            isolation="inline",
            produces_predicates=frozenset({"hot_marker"}),
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        self._trace_log.append(f"{tier}:{self.manifest.plugin_id}")
        if tier == "hot_path":
            for sl in plugin_input.channel_slices.values():
                val = sl.rollup.get("surprise") if sl.rollup else None
                if not isinstance(val, bool) and isinstance(val, int | float):
                    return PluginOutput(surprise_signal=float(val))
            return PluginOutput()
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="state",
                    subject_id=plugin_input.span_id,
                    predicate="hot_marker",
                    object_value={"ok": True},
                    confidence=0.9,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                    valid_until_ns=plugin_input.mono_window_ns[1],
                ),
            )
        )

    def close(self) -> None:
        return None


class _DownstreamViewPlugin:
    def __init__(self, trace_log: list[str]) -> None:
        self._trace_log = trace_log

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.downstream_view",
            version="1.0.0",
            capabilities=frozenset({"semantic.view"}),
            depends_on_capabilities=frozenset({"perception.hot_surprise"}),
            accepted_media_types=frozenset({"image/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        self._trace_log.append(f"{tier}:{self.manifest.plugin_id}")
        return PluginOutput(
            derived_views=(
                PluginDerivedView(
                    kind="scene_caption",
                    text="telemetry calibration bench alert",
                    evidence_refs=(plugin_input.span_id,),
                ),
            )
        )

    def close(self) -> None:
        return None


def test_convergence_edge_host_default_and_spec_override(tmp_path: Path) -> None:
    with Memory(tmp_path / "default_edge") as mem:
        assert mem.device_profile.profile == "edge_host"
        assert mem.device_profile.max_standby == 1
        assert mem._evidence_axis._batch_window_ns == 1_000_000_000
        assert mem._plugin_runtime.profile.profile == "edge_host"
        assert mem._salience._rate_ms_per_s == 200.0

    with Memory.from_config(
        MemorySpec(data_dir=tmp_path / "mobile_override", device_profile="mobile")
    ) as mobile_mem:
        assert mobile_mem.device_profile.profile == "mobile"
        assert mobile_mem.device_profile.max_standby == 0
        assert mobile_mem._salience._rate_ms_per_s == 150.0


def test_convergence_default_builtin_plugins_replace_and_revoke(tmp_path: Path) -> None:
    expected_defaults = {
        "sensemem.builtin.face",
        "sensemem.builtin.voiceprint",
        "sensemem.builtin.asr",
        "sensemem.builtin.ocr",
        "sensemem.builtin.grounding",
        "sensemem.builtin.visual_surprise",
        "sensemem.builtin.identity_linker",
    }
    with Memory(tmp_path / "defaults") as mem:
        registered = {m.plugin_id for m in mem.list_plugins()}
        assert expected_defaults.issubset(registered)

        class _CustomFace:
            @property
            def manifest(self) -> PluginManifest:
                return PluginManifest(
                    plugin_id="sensemem.builtin.face",
                    version="2.0.0",
                    capabilities=frozenset({"identity.face"}),
                    accepted_media_types=frozenset({"image/*"}),
                    trigger_tiers=frozenset({"seal_time"}),
                    isolation="inline",
                )

            def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
                del tier
                return PluginOutput(
                    claims=(
                        ClaimDraft(
                            kind="identity_binding",
                            subject_id="custom_face_1",
                            predicate="face_observed",
                            object_value={"entity_id": "custom_face_1"},
                            confidence=0.95,
                            evidence_refs=(plugin_input.span_id,),
                            valid_from_ns=plugin_input.mono_window_ns[0],
                        ),
                    )
                )

            def close(self) -> None:
                return None

        replaced = mem.register_plugin(_CustomFace())
        assert replaced.version == "2.0.0"
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000_000,
                media_type="image/jpeg",
                payload=b"frame",
            )
        )
        mem.seal_evidence_span(
            "cam", 1_000_000_000, 1_500_000_000, span_id="sp1", run_plugins=False
        )
        res = mem.run_plugin_on_span("sensemem.builtin.face", "sp1")
        assert res.ok
        assert mem.query_claims(plugin_id="sensemem.builtin.face", status="active")

        assert mem.unregister_plugin("sensemem.builtin.face", revoke_claims=True) is True
        assert not mem.query_claims(plugin_id="sensemem.builtin.face", status="active")
        assert mem.query_claims(plugin_id="sensemem.builtin.face", status="plugin_revoked")


def test_convergence_hot_path_adaptive_cut_dag_waves_and_dense_derived_views(
    tmp_path: Path,
) -> None:
    trace_log: list[str] = []

    class _KeywordEmbedder:
        @property
        def embedding_capabilities(self) -> frozenset[Modality]:
            return frozenset({Modality.TEXT})

        @property
        def embedding_model(self) -> str:
            return "kw-v1"

        @property
        def embedding_space(self) -> str:
            return "kw-space-v1"

        @property
        def embedding_dimension(self) -> int:
            return 4

        def embed(
            self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
        ) -> tuple[tuple[float, ...], ...]:
            del task
            return tuple(
                (1.0, 0.0, 0.0, 0.0) if "calibration" in item.text.lower() else (0.0, 1.0, 0.0, 0.0)
                for item in inputs
            )

        def close(self) -> None:
            return None

    with Memory.from_plugins(
        tmp_path / "adaptive",
        plugins=MemoryPlugins(embedder=_KeywordEmbedder()),
        settings=MemorySettings(enable_default_plugins=False, auto_span_segmentation=True),
    ) as mem:
        mem.register_plugin(_DownstreamViewPlugin(trace_log))
        mem.register_plugin(_HotSurprisePlugin(trace_log))

        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=0,
                wall_utc_ns=_BASE_WALL_NS,
                media_type="image/jpeg",
                payload=b"frame-0",
                metadata={"surprise": 1.0},
            )
        )
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=6_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 6_000_000_000,
                media_type="image/jpeg",
                payload=b"frame-1",
                metadata={"surprise": 9.5},
            )
        )

        spans = mem._evidence_axis.list_spans()
        assert len(spans) == 1
        assert spans[0].consolidated is True
        seal_trace = [entry for entry in trace_log if entry.startswith("seal_time:")]
        assert seal_trace == ["seal_time:ext.hot_surprise", "seal_time:ext.downstream_view"]
        assert "hot_path:ext.hot_surprise" in trace_log

        dense_hits = mem.search_context(AssociativeQuery(text="calibration alert"))
        assert len(dense_hits) == 1
        assert dense_hits[0].span_id == spans[0].span_id

        sdk_hits = mem.search("calibration alert")
        assert len(sdk_hits.hits) >= 1
        assert sdk_hits.hits[0].id == spans[0].span_id


def test_convergence_three_way_identity_binding_and_contradiction_rollback(
    tmp_path: Path,
) -> None:
    with Memory(
        tmp_path / "identity_3way",
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        linker = CrossModalIdentityPlugin()
        mem.register_plugin(linker)
        graph = mem._claim_graph

        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000_000,
                media_type="image/jpeg",
                payload=b"sp1",
            )
        )
        mem.seal_evidence_span(
            "cam", 1_000_000_000, 2_000_000_000, span_id="sp1", run_plugins=False
        )
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=5_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 5_000_000_000,
                media_type="image/jpeg",
                payload=b"sp2",
            )
        )
        mem.seal_evidence_span(
            "cam", 5_000_000_000, 6_000_000_000, span_id="sp2", run_plugins=False
        )

        graph.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_lin",
                    predicate="face_observed",
                    object_value={"entity_id": "face_lin", "mouth_activity": 0.85},
                    confidence=0.95,
                    evidence_refs=("sp1",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                ),
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_lin",
                    predicate="face_observed",
                    object_value={"entity_id": "face_lin", "mouth_activity": 0.90},
                    confidence=0.96,
                    evidence_refs=("sp2",),
                    valid_from_ns=5_000_000_000,
                    valid_until_ns=6_000_000_000,
                ),
            ],
        )
        graph.append_claims(
            "sensemem.builtin.voiceprint",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_lin",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_lin"},
                    confidence=0.93,
                    evidence_refs=("sp1",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                ),
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_lin",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_lin"},
                    confidence=0.94,
                    evidence_refs=("sp2",),
                    valid_from_ns=5_000_000_000,
                    valid_until_ns=6_000_000_000,
                ),
            ],
        )
        graph.append_claims(
            "sensemem.builtin.asr",
            "1.0.0",
            [
                ClaimDraft(
                    kind="speech_transcript",
                    subject_id="sp2",
                    predicate="speech_transcript",
                    object_value={"text": "Hi, my name is Lin"},
                    confidence=0.92,
                    evidence_refs=("sp2",),
                    valid_from_ns=5_000_000_000,
                    valid_until_ns=6_000_000_000,
                )
            ],
        )

        res1 = mem.run_plugin_on_span(linker.manifest.plugin_id, "sp1")
        res2 = mem.run_plugin_on_span(linker.manifest.plugin_id, "sp2")
        assert res1.ok and res2.ok
        cluster = graph.cluster_for("face_lin")
        assert cluster is not None and isinstance(cluster["members"], list)
        assert "voice_lin" in cluster["members"]
        label_view = graph.view("face_lin", "label")
        assert isinstance(label_view, Mapping) and label_view["name"] == "Lin"

        same_claims = [
            c
            for c in mem.query_claims(subject_id="face_lin", status="active")
            if c.predicate == "same_as"
        ]
        assert same_claims
        mem.inject_counter_evidence(
            "reviewer",
            [c.claim_id for c in same_claims],
            reason="manual_split",
        )
        rolled_back = graph.cluster_for("face_lin")
        assert rolled_back is None or rolled_back.get("members") == ["face_lin"]


def test_convergence_mcp_discovery_and_skill_plan_persistence_across_reopen(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []

    def _exec(payload: Mapping[str, object]) -> Mapping[str, object]:
        if "sensor_tag" not in payload:
            raise ValueError("missing required field: sensor_tag")
        calls.append(dict(payload))
        return {
            "claims": [
                {
                    "kind": "observation",
                    "subject_id": str(payload.get("span_id", "unknown")),
                    "predicate": "telemetry.parsed",
                    "object_value": {"sensor_tag": payload["sensor_tag"]},
                    "confidence": 0.9,
                }
            ]
        }

    def _repair(canonical: Mapping[str, object], _err: str) -> Mapping[str, object]:
        return {"span_id": canonical["span_id"], "sensor_tag": "lidar.front"}

    schema = {"type": "object", "required": ["span_id", "sensor_tag"]}
    discovery = MCPCapabilityDiscovery(
        descriptors=(
            MCPToolDescriptor(
                tool_id="mcp.lidar_parser",
                accepted_media_types=frozenset({"sensor/lidar"}),
                capabilities=frozenset({"perception.lidar"}),
                input_schema=schema,
                call_fn=_exec,
                repair_fn=_repair,
                produces_predicates=frozenset({"telemetry.parsed"}),
            ),
        )
    )

    db_path = tmp_path / "mcp_reopen"
    with Memory(db_path, settings=MemorySettings(enable_default_plugins=False)) as mem1:
        manifests = mem1.discover_mcp_plugins(discovery, ("sensor/lidar",))
        assert len(manifests) == 1
        plugin_id = manifests[0].plugin_id

        for idx, (sid, t0) in enumerate((("sp_lidar_1", 100), ("sp_lidar_2", 300))):
            mem1.ingest_frame(
                StreamFrame(
                    stream_id="bot",
                    channel_id="lidar.front",
                    mono_ns=t0,
                    wall_utc_ns=_BASE_WALL_NS + idx * 100,
                    media_type="sensor/lidar",
                    payload=f"points-{idx}".encode(),
                )
            )
            mem1.seal_evidence_span("bot", t0, t0 + 50, span_id=sid, run_plugins=True)

        skill_plans = mem1.query_claims(kind="skill_plan", subject_id=plugin_id, status="active")
        assert len(skill_plans) >= 1

    # Reopen with an adapter using the persisted skill_plan (no repair_fn provided).
    reopened_calls: list[dict[str, object]] = []

    def _reopened_exec(payload: Mapping[str, object]) -> Mapping[str, object]:
        reopened_calls.append(dict(payload))
        return {"claims": []}

    with Memory(db_path, settings=MemorySettings(enable_default_plugins=False)) as mem2:
        persisted = mem2.query_claims(kind="skill_plan", subject_id=plugin_id, status="active")
        assert persisted
        adapter_reopened = MCPPluginAdapter(
            PluginManifest(
                plugin_id=plugin_id,
                version="1.0.0",
                capabilities=frozenset({"perception.lidar"}),
                accepted_media_types=frozenset({"sensor/lidar"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="thread",
            ),
            _reopened_exec,
            input_schema=schema,
        )
        mem2.register_plugin(adapter_reopened, enqueue_backfill=False)
        mem2.ingest_frame(
            StreamFrame(
                stream_id="bot",
                channel_id="lidar.front",
                mono_ns=500,
                wall_utc_ns=_BASE_WALL_NS + 500,
                media_type="sensor/lidar",
                payload=b"points-2",
            )
        )
        res2 = mem2.seal_evidence_span("bot", 500, 600, span_id="sp_lidar_3", run_plugins=True)
        assert res2.span_id == "sp_lidar_3"
        assert len(reopened_calls) == 1
        assert reopened_calls[0]["sensor_tag"] == "lidar.front"


class _KeywordVecEmbedder:
    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "kw-e2e-v1"

    @property
    def embedding_space(self) -> str:
        return "kw-e2e-space-v1"

    @property
    def embedding_dimension(self) -> int:
        return 4

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            lowered = item.text.casefold()
            if "alpha" in lowered:
                vectors.append((1.0, 0.0, 0.0, 0.0))
            elif "beta" in lowered:
                vectors.append((0.0, 1.0, 0.0, 0.0))
            elif "green" in lowered or "lab" in lowered:
                vectors.append((0.0, 0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 0.0, 1.0))
        return tuple(vectors)

    def close(self) -> None:
        return None


def test_e2e_b1_ask_context_passes_hits_and_preserves_abstention(tmp_path: Path) -> None:
    class _RecordingAnswerer:
        def __init__(self) -> None:
            self.abstain_mode = False
            self.recorded_hits: list[tuple[SearchHit, ...]] = []

        @property
        def generation_capabilities(self) -> frozenset[Modality]:
            return frozenset({Modality.TEXT})

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            del question, answer_policy, exhaustive
            captured = tuple(hits)
            self.recorded_hits.append(captured)
            if self.abstain_mode:
                return AnswerResult(
                    answer="Not enough evidence.",
                    hits=(),
                    abstained=True,
                    abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
                )
            return AnswerResult(answer="The brass key is on the bench.", hits=captured)

        def close(self) -> None:
            return None

    answerer = _RecordingAnswerer()
    with Memory(
        tmp_path / "b1_ask_ctx",
        answerer=answerer,
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000,
                media_type="image/jpeg",
                payload=b"bench",
            )
        )
        mem.seal_evidence_span("cam", 1_000_000, 2_000_000, span_id="sp_b1", run_plugins=False)
        mem._claim_graph.append_claims(
            "ext.b1",
            "1.0.0",
            [
                ClaimDraft(
                    kind="observation",
                    subject_id="sp_b1",
                    predicate="caption",
                    object_value={"text": "brass key on the bench"},
                    confidence=0.95,
                    evidence_refs=("sp_b1",),
                    valid_from_ns=1_000_000,
                    valid_until_ns=2_000_000,
                )
            ],
        )

        grounded = mem.ask_context("Where is the brass key?")
        assert grounded["abstained"] is False
        assert grounded["answer"] == "The brass key is on the bench."
        assert isinstance(grounded["hits"], tuple) and len(grounded["hits"]) >= 1
        assert len(answerer.recorded_hits) == 1
        assert len(answerer.recorded_hits[0]) >= 1

        answerer.abstain_mode = True
        abstained = mem.ask_context("Where is the brass key?")
        assert abstained["abstained"] is True
        assert len(answerer.recorded_hits) == 2
        assert len(answerer.recorded_hits[1]) >= 1


def test_e2e_b2_single_face_degrade_promote_and_delayed_transcript_lookback(
    tmp_path: Path,
) -> None:
    with Memory(
        tmp_path / "b2_degrade",
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        linker = CrossModalIdentityPlugin()
        mem.register_plugin(linker)
        graph = mem._claim_graph

        for span_id, t0 in (("sp_deg_1", 1_000_000_000), ("sp_deg_2", 4_000_000_000)):
            mem.ingest_frame(
                StreamFrame(
                    stream_id="cam",
                    channel_id="cam.rgb",
                    mono_ns=t0,
                    wall_utc_ns=_BASE_WALL_NS + t0,
                    media_type="image/jpeg",
                    payload=span_id.encode(),
                )
            )
            mem.seal_evidence_span(
                "cam", t0, t0 + 1_000_000_000, span_id=span_id, run_plugins=False
            )
            graph.append_claims(
                "sensemem.builtin.face",
                "1.0.0",
                [
                    ClaimDraft(
                        kind="identity_binding",
                        subject_id="face_maya",
                        predicate="face_observed",
                        object_value={"entity_id": "face_maya"},
                        confidence=0.92,
                        evidence_refs=(span_id,),
                        valid_from_ns=t0,
                        valid_until_ns=t0 + 1_000_000_000,
                    )
                ],
            )
            graph.append_claims(
                "sensemem.builtin.voiceprint",
                "1.0.0",
                [
                    ClaimDraft(
                        kind="identity_binding",
                        subject_id="voice_maya",
                        predicate="voice_observed",
                        object_value={"entity_id": "voice_maya"},
                        confidence=0.90,
                        evidence_refs=(span_id,),
                        valid_from_ns=t0,
                        valid_until_ns=t0 + 1_000_000_000,
                    )
                ],
            )

        res1 = mem.run_plugin_on_span(linker.manifest.plugin_id, "sp_deg_1")
        assert res1.ok
        assert mem.query_claims(subject_id="face_maya", status="active")
        assert not [
            c
            for c in mem.query_claims(subject_id="face_maya", status="active")
            if c.predicate == "same_as"
        ]
        assert any(
            c.predicate == "candidate_same_as"
            for c in mem.query_claims(subject_id="face_maya", status="active")
        )
        c1 = graph.cluster_for("face_maya")
        assert c1 is None or c1.get("members") == ["face_maya"]

        res2 = mem.run_plugin_on_span(linker.manifest.plugin_id, "sp_deg_2")
        assert res2.ok
        same_claims = [
            c
            for c in mem.query_claims(subject_id="face_maya", status="active")
            if c.predicate == "same_as"
        ]
        assert len(same_claims) == 1
        c2 = graph.cluster_for("face_maya")
        assert c2 is not None and isinstance(c2["members"], list)
        assert set(c2["members"]) == {"face_maya", "voice_maya"}

    with Memory(
        tmp_path / "b2_lookback",
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem2:
        linker2 = CrossModalIdentityPlugin()
        mem2.register_plugin(linker2)
        graph2 = mem2._claim_graph

        mem2.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=10_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 10_000_000_000,
                media_type="image/jpeg",
                payload=b"fv",
            )
        )
        mem2.seal_evidence_span(
            "cam", 10_000_000_000, 11_000_000_000, span_id="sp_fv", run_plugins=False
        )
        graph2.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_lin",
                    predicate="face_observed",
                    object_value={"entity_id": "face_lin", "mouth_activity": 0.90},
                    confidence=0.95,
                    evidence_refs=("sp_fv",),
                    valid_from_ns=10_000_000_000,
                    valid_until_ns=11_000_000_000,
                )
            ],
        )
        graph2.append_claims(
            "sensemem.builtin.voiceprint",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_lin",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_lin"},
                    confidence=0.93,
                    evidence_refs=("sp_fv",),
                    valid_from_ns=10_000_000_000,
                    valid_until_ns=11_000_000_000,
                )
            ],
        )
        assert mem2.run_plugin_on_span(linker2.manifest.plugin_id, "sp_fv").ok
        assert mem2.claim_view("face_lin", "label") is None

        # Delayed transcript arrives 15s later in sp_tx (within 30s cross-span lookback), with no face/voice in sp_tx.
        mem2.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="mic.audio",
                mono_ns=25_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 25_000_000_000,
                media_type="audio/wav",
                payload=b"tx",
            )
        )
        mem2.seal_evidence_span(
            "cam", 25_000_000_000, 26_000_000_000, span_id="sp_tx", run_plugins=False
        )
        graph2.append_claims(
            "sensemem.builtin.asr",
            "1.0.0",
            [
                ClaimDraft(
                    kind="speech_transcript",
                    subject_id="sp_tx",
                    predicate="speech_transcript",
                    object_value={"text": "Hi, my name is Lin"},
                    confidence=0.92,
                    evidence_refs=("sp_tx",),
                    valid_from_ns=25_000_000_000,
                    valid_until_ns=26_000_000_000,
                )
            ],
        )
        assert mem2.run_plugin_on_span(linker2.manifest.plugin_id, "sp_tx").ok
        label = mem2.claim_view("face_lin", "label")
        assert isinstance(label, Mapping) and label["name"] == "Lin"


def test_e2e_b3_idle_backfill_dense_derived_views_and_unregister_cleanup(tmp_path: Path) -> None:
    class _DerivedViewBackfillPlugin:
        def __init__(self, plugin_id: str, view_kind: str, text: str) -> None:
            self._manifest = PluginManifest(
                plugin_id=plugin_id,
                version="1.0.0",
                capabilities=frozenset({f"cap.{plugin_id}"}),
                accepted_media_types=frozenset({"image/*"}),
                trigger_tiers=frozenset({"idle_backfill"}),
                isolation="inline",
            )
            self._view_kind = view_kind
            self._text = text

        @property
        def manifest(self) -> PluginManifest:
            return self._manifest

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier
            return PluginOutput(
                derived_views=(
                    PluginDerivedView(
                        kind=self._view_kind,
                        text=self._text,
                        evidence_refs=(plugin_input.span_id,),
                    ),
                )
            )

        def close(self) -> None:
            return None

    with Memory(
        tmp_path / "b3_backfill",
        embedder=_KeywordVecEmbedder(),
        stream_plugins=(
            _DerivedViewBackfillPlugin("ext.dv_a", "caption_a", "alpha telemetry marker"),
            _DerivedViewBackfillPlugin("ext.dv_b", "caption_b", "beta observatory marker"),
        ),
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000,
                media_type="image/jpeg",
                payload=b"frame",
            )
        )
        mem.seal_evidence_span("cam", 1_000_000, 2_000_000, span_id="sp_b3", run_plugins=True)
        assert mem._store.embeddings.list_documents() == ()

        report = mem.step_backfill(max_steps=10, respect_budget=False)
        assert report.succeeded == 2

        docs = mem._store.embeddings.list_documents()
        emb_ids = {doc.embedding.embedding_id for doc in docs}
        assert "sp_b3:dv:ext.dv_a:0" in emb_ids
        assert "sp_b3:dv:ext.dv_b:0" in emb_ids
        assert isinstance(mem._index, ZvecIndex) and mem._index.doc_count == 2
        assert [h.id for h in mem.search("alpha telemetry").hits] == ["sp_b3"]
        assert [h.id for h in mem.search("beta observatory").hits] == ["sp_b3"]

        assert mem.unregister_plugin("ext.dv_a", revoke_claims=True) is True
        docs_after = mem._store.embeddings.list_documents()
        emb_ids_after = {doc.embedding.embedding_id for doc in docs_after}
        assert "sp_b3:dv:ext.dv_a:0" not in emb_ids_after
        assert "sp_b3:dv:ext.dv_b:0" in emb_ids_after
        assert mem._index.doc_count == 1
        assert mem.search("alpha telemetry").hits == ()
        assert [h.id for h in mem.search("beta observatory").hits] == ["sp_b3"]


def test_e2e_b4_confirming_label_active_symmetric_rollback_and_tcb_supersedes(
    tmp_path: Path,
) -> None:
    class _FactAuthorPlugin:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.fact_author",
                version="1.0.0",
                capabilities=frozenset({"facts.a"}),
                accepted_media_types=frozenset({"*/*"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="inline",
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier
            return PluginOutput(
                claims=(
                    ClaimDraft(
                        kind="fact",
                        subject_id=plugin_input.span_id,
                        predicate="room_temp",
                        object_value={"value": 22},
                        confidence=0.95,
                        evidence_refs=(plugin_input.span_id,),
                        valid_from_ns=plugin_input.mono_window_ns[0],
                    ),
                )
            )

        def close(self) -> None:
            return None

    class _ForgedSupersederPlugin:
        def __init__(self, target_claim_id: str) -> None:
            self._target_claim_id = target_claim_id

        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.forger",
                version="1.0.0",
                capabilities=frozenset({"facts.forge"}),
                accepted_media_types=frozenset({"*/*"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="inline",
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier
            return PluginOutput(
                claims=(
                    ClaimDraft(
                        kind="fact",
                        subject_id=plugin_input.span_id,
                        predicate="room_temp",
                        object_value={
                            "value": 99,
                            "supersedes_claim_ids": [self._target_claim_id],
                        },
                        confidence=0.99,
                        evidence_refs=(plugin_input.span_id,),
                        valid_from_ns=plugin_input.mono_window_ns[0],
                    ),
                )
            )

        def close(self) -> None:
            return None

    with Memory(
        tmp_path / "b4_graph",
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        linker = CrossModalIdentityPlugin()
        mem.register_plugin(linker)
        mem.register_plugin(_FactAuthorPlugin())
        graph = mem._claim_graph

        # Confirming same "Alice" entity_label across 2 spans remains status="active".
        graph.append_claims(
            "namer.a",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_alice",
                    predicate="label",
                    object_value={"name": "Alice", "span_id": "sp_a"},
                    confidence=0.85,
                    evidence_refs=("sp_a",),
                    valid_from_ns=1_000,
                )
            ],
        )
        graph.append_claims(
            "namer.b",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_alice",
                    predicate="label",
                    object_value={"name": "Alice", "span_id": "sp_b"},
                    confidence=0.90,
                    evidence_refs=("sp_b",),
                    valid_from_ns=2_000,
                )
            ],
        )
        alice_view = mem._store.claim_graph.read_claim_view("face_alice", "label")
        assert alice_view is not None and alice_view.status == "active"

        # Symmetric same_as rollback when same face links to different voices across spans.
        for span_id, voice_id, t0 in (
            ("sp_sym_1", "voice_1", 1_000_000_000),
            ("sp_sym_2", "voice_2", 4_000_000_000),
        ):
            mem.ingest_frame(
                StreamFrame(
                    stream_id="cam",
                    channel_id="cam.rgb",
                    mono_ns=t0,
                    wall_utc_ns=_BASE_WALL_NS + t0,
                    media_type="image/jpeg",
                    payload=span_id.encode(),
                )
            )
            mem.seal_evidence_span(
                "cam", t0, t0 + 1_000_000_000, span_id=span_id, run_plugins=False
            )
            graph.append_claims(
                "sensemem.builtin.face",
                "1.0.0",
                [
                    ClaimDraft(
                        kind="identity_binding",
                        subject_id="face_x",
                        predicate="face_observed",
                        object_value={"entity_id": "face_x", "mouth_activity": 0.90},
                        confidence=0.95,
                        evidence_refs=(span_id,),
                        valid_from_ns=t0,
                        valid_until_ns=t0 + 1_000_000_000,
                    )
                ],
            )
            graph.append_claims(
                "sensemem.builtin.voiceprint",
                "1.0.0",
                [
                    ClaimDraft(
                        kind="identity_binding",
                        subject_id=voice_id,
                        predicate="voice_observed",
                        object_value={"entity_id": voice_id},
                        confidence=0.93,
                        evidence_refs=(span_id,),
                        valid_from_ns=t0,
                        valid_until_ns=t0 + 1_000_000_000,
                    )
                ],
            )
            assert mem.run_plugin_on_span(linker.manifest.plugin_id, span_id).ok

        active_same = [
            c
            for c in mem.query_claims(subject_id="face_x", status="active")
            if c.predicate == "same_as"
        ]
        retracted_same = [
            c
            for c in mem.query_claims(subject_id="face_x", status="retracted")
            if c.predicate == "same_as"
        ]
        assert len(active_same) == 1
        assert isinstance(active_same[0].object_value, Mapping)
        assert active_same[0].object_value["target"] == "voice_2"
        assert len(retracted_same) == 1
        assert isinstance(retracted_same[0].object_value, Mapping)
        assert retracted_same[0].object_value["target"] == "voice_1"
        clusters = [
            set(c["members"]) for c in mem.entity_clusters() if isinstance(c["members"], list)
        ]
        assert {"face_x", "voice_2"} in clusters
        assert {"voice_1"} in clusters

        # TCB rejects forged cross-plugin supersedes_claim_ids on non-shared fact claims.
        assert mem.run_plugin_on_span("ext.fact_author", "sp_sym_1").ok
        fact_claims = mem.query_claims(
            plugin_id="ext.fact_author", subject_id="sp_sym_1", status="active"
        )
        assert len(fact_claims) == 1
        mem.register_plugin(_ForgedSupersederPlugin(fact_claims[0].claim_id))
        forged_res = mem.run_plugin_on_span("ext.forger", "sp_sym_1")
        assert not forged_res.ok
        assert forged_res.error_code == "invalid_output"
        assert mem.query_claims(plugin_id="ext.fact_author", subject_id="sp_sym_1", status="active")


class _FailingStreamAnswerer:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def generation_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        del question, hits, answer_policy, exhaustive
        raise AssertionError("streaming path should be selected")

    def stream_answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> Generator[str, None, AnswerResult]:
        del question, hits, answer_policy, exhaustive
        self.calls += 1
        raise ModelError("stream failure", reason="model_failed", stage="generate")
        yield ""

    def close(self) -> None:
        return None


class _StandaloneEmbeddingPlugin:
    def __init__(self) -> None:
        self._manifest = PluginManifest(
            plugin_id="ext.standalone_emb",
            version="1.0.0",
            capabilities=frozenset({"embedding.encode"}),
            accepted_media_types=frozenset({"text/*"}),
            trigger_tiers=frozenset({"hot_path", "seal_time"}),
            isolation="inline",
            embedding_space_id="standalone-space-v1",
            role="embedding",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def embedding_dimension(self) -> int:
        return 4

    @property
    def embedding_space_id(self) -> str:
        return "standalone-space-v1"

    def embed(
        self, items: Sequence[object], *, task: str = "document"
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple((1.0, 0.0, 0.0, 0.0) for _ in items)

    def close(self) -> None:
        return None


class _StandaloneGenerationPlugin:
    def __init__(self) -> None:
        self._manifest = PluginManifest(
            plugin_id="ext.standalone_gen",
            version="1.0.0",
            capabilities=frozenset({"generation.answer"}),
            accepted_media_types=frozenset({"text/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="generation",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def generate(
        self,
        prompt: object,
        hits: Sequence[object],
        *,
        answer_policy: str = "strict",
    ) -> AnswerResult:
        del prompt, answer_policy
        typed_hits = tuple(h for h in hits if isinstance(h, SearchHit))
        return AnswerResult(answer="Standalone answer: on shelf 3.", hits=typed_hits)

    def close(self) -> None:
        return None


def test_e2e_b5_streaming_answerer_persisted_breaker(tmp_path: Path) -> None:
    breaker_dir = tmp_path / "stream_breaker"
    stream_ans = _FailingStreamAnswerer()
    with Memory(
        breaker_dir,
        embedder=_KeywordVecEmbedder(),
        answerer=stream_ans,
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        mem.add("alpha calibration wrench")
        for _ in range(3):
            with pytest.raises(ModelError):
                mem.ask("alpha calibration")
        assert stream_ans.calls == 3
        snap = mem.plugin_breaker("sensemem.model.generation")
        assert snap is not None and snap.state == "open"
        with pytest.raises(ModelError, match="circuit open"):
            mem.ask("alpha calibration")
        assert stream_ans.calls == 3

    reopened_ans = _FailingStreamAnswerer()
    with Memory(
        breaker_dir,
        embedder=_KeywordVecEmbedder(),
        answerer=reopened_ans,
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem_reopened:
        snap2 = mem_reopened.plugin_breaker("sensemem.model.generation")
        assert snap2 is not None and snap2.state == "open"
        with pytest.raises(ModelError, match="circuit open"):
            mem_reopened.ask("alpha calibration")
        assert reopened_ans.calls == 0


def test_e2e_g1_standalone_plugins_and_memory_spec_declarations(tmp_path: Path) -> None:
    standalone_emb = _StandaloneEmbeddingPlugin()
    standalone_gen = _StandaloneGenerationPlugin()
    assert isinstance(standalone_emb, EmbeddingPlugin)
    assert isinstance(standalone_gen, GenerationPlugin)
    with Memory.from_plugins(
        tmp_path / "standalone_plugins",
        plugins=MemoryPlugins(plugins=(standalone_emb, standalone_gen)),
        settings=MemorySettings(enable_default_plugins=False),
    ) as standalone_mem:
        assert standalone_mem._index is not None
        standalone_mem.add("titanium wrench on shelf 3")
        assert standalone_mem.search("titanium wrench").hits
        ans = standalone_mem.ask("Where is the wrench?")
        assert ans.answer == "Standalone answer: on shelf 3."
        assert not ans.abstained

    class _SpecStreamPlugin:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.spec_stream",
                version="1.0.0",
                capabilities=frozenset({"spec.stream"}),
                accepted_media_types=frozenset({"*/*"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="inline",
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier, plugin_input
            return PluginOutput()

        def close(self) -> None:
            return None

    class _SpecReadPolicy:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.spec_policy",
                version="1.0.0",
                capabilities=frozenset({"spec.policy"}),
                accepted_media_types=frozenset({"*/*"}),
                trigger_tiers=frozenset({"lazy_read_time"}),
                isolation="inline",
                role="read_policy",
            )

        def rank(self, context: ReadContext) -> ReadProposal:
            return ReadProposal(ranked_scores=tuple((c.span_id, 1.0) for c in context.candidates))

        def close(self) -> None:
            return None

    spec = MemorySpec(
        data_dir=tmp_path / "spec_declared",
        stream_plugins=(PluginConfig(factory="test.stream"),),
        read_policies=(PluginConfig(factory="test.policy"),),
        plugins=(
            PluginConfig(factory="test.emb"),
            PluginConfig(factory="test.gen"),
        ),
        settings=MemorySettings(enable_default_plugins=False),
    )
    with Memory.from_config(
        spec,
        factories={
            "test.stream": lambda _opts: _SpecStreamPlugin(),
            "test.policy": lambda _opts: _SpecReadPolicy(),
            "test.emb": lambda _opts: _StandaloneEmbeddingPlugin(),
            "test.gen": lambda _opts: _StandaloneGenerationPlugin(),
        },
    ) as spec_mem:
        spec_ids = {m.plugin_id for m in spec_mem.list_plugins()}
        assert {
            "ext.spec_stream",
            "ext.spec_policy",
            "ext.standalone_emb",
            "ext.standalone_gen",
        } <= spec_ids
        assert spec_mem._index is not None
        spec_mem.add("spec item stored")
        assert spec_mem.ask("spec item").answer == "Standalone answer: on shelf 3."


def test_e2e_g4_glasses_profile_offload_downgrade_and_suppress_backfill(tmp_path: Path) -> None:
    class _ProcessTaggedPlugin:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.glasses_proc",
                version="1.0.0",
                capabilities=frozenset({"glasses.test"}),
                accepted_media_types=frozenset({"image/*"}),
                trigger_tiers=frozenset({"seal_time", "idle_backfill"}),
                isolation="process",
                max_standby=2,
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier, plugin_input
            return PluginOutput()

        def close(self) -> None:
            return None

    with Memory(
        tmp_path / "glasses_profile",
        stream_plugins=(_ProcessTaggedPlugin(),),
        settings=MemorySettings(device_profile="glasses", enable_default_plugins=True),
    ) as glasses_mem:
        assert glasses_mem.device_profile.profile == "glasses"
        assert glasses_mem.device_profile.default_isolation == "thread"
        assert glasses_mem.device_profile.max_standby == 0
        registered_ids = {m.plugin_id for m in glasses_mem.list_plugins()}
        assert {"sensemem.builtin.grounding", "sensemem.builtin.visual_surprise"} <= registered_ids
        for heavy_id in (
            "sensemem.builtin.face",
            "sensemem.builtin.voiceprint",
            "sensemem.builtin.asr",
            "sensemem.builtin.ocr",
            "sensemem.builtin.identity_linker",
        ):
            assert heavy_id not in registered_ids

        entry = glasses_mem._plugin_runtime._plugins["ext.glasses_proc"]
        assert entry._isolation == "thread"
        assert entry._proc_exec is None
        assert multiprocessing.active_children() == []

        glasses_mem.ingest_frame(
            StreamFrame(
                stream_id="g1",
                channel_id="cam.rgb",
                mono_ns=1_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000,
                media_type="image/jpeg",
                payload=b"frame",
            )
        )
        glasses_mem.seal_evidence_span(
            "g1", 1_000_000, 2_000_000, span_id="sp_g1", run_plugins=True
        )
        with glasses_mem._store._connections.read_transaction() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM backfill_queue").fetchone()
        assert row is not None and int(row["cnt"]) == 0


class _RemoteRecordingAnswerer:
    is_remote = True

    def __init__(self) -> None:
        self.seen_hits: list[tuple[SearchHit, ...]] = []

    @property
    def generation_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        del question, answer_policy, exhaustive
        captured = tuple(hits)
        self.seen_hits.append(captured)
        return AnswerResult(answer="Lab entry recorded.", hits=captured)

    def close(self) -> None:
        return None


def test_e2e_g2_g3_b7_wave_concurrency_episodic_redaction_and_writeback(tmp_path: Path) -> None:
    barrier = threading.Barrier(2, timeout=2.0)

    class _ParallelWavePluginA:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.par_a",
                version="1.0.0",
                capabilities=frozenset({"par.a"}),
                accepted_media_types=frozenset({"image/*"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="inline",
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier
            barrier.wait()
            time.sleep(0.08)
            return PluginOutput(
                derived_views=(
                    PluginDerivedView(
                        kind="scene_caption",
                        text="Alice entered the green lab",
                        evidence_refs=(plugin_input.span_id,),
                    ),
                )
            )

        def close(self) -> None:
            return None

    class _ParallelWavePluginB:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.par_b",
                version="1.0.0",
                capabilities=frozenset({"par.b"}),
                accepted_media_types=frozenset({"image/*"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="inline",
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier, plugin_input
            barrier.wait()
            time.sleep(0.08)
            return PluginOutput()

        def close(self) -> None:
            return None

    remote_ans = _RemoteRecordingAnswerer()
    with Memory(
        tmp_path / "g2_g3_b7",
        embedder=_KeywordVecEmbedder(),
        answerer=remote_ans,
        stream_plugins=(_ParallelWavePluginA(), _ParallelWavePluginB()),
        settings=MemorySettings(
            enable_default_plugins=False,
            auto_span_segmentation=False,
            redact_biometrics_for_remote=True,
        ),
    ) as mem:
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000,
                media_type="image/jpeg",
                payload=b"lab",
            )
        )
        t0 = time.monotonic()
        mem.seal_evidence_span("cam", 1_000_000, 2_000_000, span_id="sp_lab", run_plugins=True)
        assert time.monotonic() - t0 < 0.5

        ep_res = mem.search("green lab", memory_type=MemoryCategory.EPISODIC)
        assert len(ep_res.hits) == 1
        assert ep_res.hits[0].id == "sp_lab"
        assert ep_res.hits[0].memory_type is MemoryCategory.EPISODIC
        assert [dv.text for dv in ep_res.hits[0].derived_views] == ["Alice entered the green lab"]

        mem._claim_graph.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_alice",
                    predicate="face_observed",
                    object_value={"entity_id": "face_alice"},
                    confidence=0.95,
                    evidence_refs=("sp_lab",),
                    valid_from_ns=1_000_000,
                )
            ],
        )
        mem._claim_graph.append_claims(
            "sensemem.builtin.identity_linker",
            "1.0.0",
            [
                ClaimDraft(
                    kind="entity_label",
                    subject_id="face_alice",
                    predicate="label",
                    object_value={"name": "Alice"},
                    confidence=0.95,
                    evidence_refs=("sp_lab",),
                    valid_from_ns=1_000_000,
                )
            ],
        )
        ask_res = mem.ask("green lab", memory_type=MemoryCategory.EPISODIC, writeback=True)
        assert ask_res.answer == "Lab entry recorded."
        assert len(remote_ans.seen_hits) == 1
        redacted_hit = remote_ans.seen_hits[0][0]
        assert "Alice" not in redacted_hit.content
        assert "[person_redacted]" in redacted_hit.content
        redacted_view_texts = [dv.text for dv in redacted_hit.derived_views]
        assert redacted_view_texts == ["[person_redacted] entered the green lab"]

        writeback_claims = mem.query_claims(kind="answer_writeback", status="active")
        assert len(writeback_claims) == 1
        assert writeback_claims[0].predicate == "grounded_answer"


def test_e2e_mcp_client_session_auto_discovery_and_skill_plan_cleanup(tmp_path: Path) -> None:
    class _FakeMCPTool:
        def __init__(self) -> None:
            self.name = "mcp.thermal_probe"
            self.description = "Thermal frame analyzer"
            self.inputSchema: dict[str, object] = {
                "type": "object",
                "required": ["target_span"],
                "x-sensemem-media-types": ["sensor/thermal"],
                "x-sensemem-capabilities": ["perception.thermal"],
                "x-sensemem-predicates": ["thermal.temp_c"],
            }

    class _FakeClientSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, object]]] = []

        async def list_tools(self) -> dict[str, object]:
            return {"tools": [_FakeMCPTool()]}

        async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
            if "target_span" not in arguments:
                return {"isError": True, "error": "missing required field: target_span"}
            self.calls.append((name, dict(arguments)))
            return {
                "claims": [
                    {
                        "kind": "observation",
                        "subject_id": str(arguments["target_span"]),
                        "predicate": "thermal.temp_c",
                        "object_value": {"celsius": 36.6},
                        "confidence": 0.96,
                    }
                ]
            }

    def _repair_thermal(canonical: Mapping[str, object], _err: str) -> Mapping[str, object]:
        return {"target_span": canonical["span_id"]}

    fake_session = _FakeClientSession()
    discovery = asyncio.run(
        MCPCapabilityDiscovery.from_client_session(fake_session, repair_fn=_repair_thermal)
    )
    with Memory(
        tmp_path / "mcp_session",
        settings=MemorySettings(enable_default_plugins=False, auto_span_segmentation=False),
    ) as mem:
        mem.attach_mcp_discovery(discovery)
        for idx, (sid, t0) in enumerate((("sp_thermal_1", 5_000_000), ("sp_thermal_2", 7_000_000))):
            mem.ingest_frame(
                StreamFrame(
                    stream_id="wearable",
                    channel_id="thermal.cam",
                    mono_ns=t0,
                    wall_utc_ns=_BASE_WALL_NS + t0,
                    media_type="sensor/thermal",
                    payload=f"thermal-bytes-{idx}".encode(),
                )
            )
            assert any(m.plugin_id == "mcp.thermal_probe" for m in mem.list_plugins())
            mem.seal_evidence_span("wearable", t0, t0 + 1_000_000, span_id=sid, run_plugins=True)

        assert len(fake_session.calls) == 2
        assert fake_session.calls[0][0] == "mcp.thermal_probe"
        thermal_claims = mem.query_claims(
            plugin_id="mcp.thermal_probe", subject_id="sp_thermal_1", status="active"
        )
        assert any(c.predicate == "thermal.temp_c" for c in thermal_claims)
        assert mem.query_claims(kind="skill_plan", subject_id="mcp.thermal_probe", status="active")

        assert mem.unregister_plugin("mcp.thermal_probe", revoke_claims=False) is True
        assert (
            mem.query_claims(kind="skill_plan", subject_id="mcp.thermal_probe", status="active")
            == ()
        )


def test_e2e_p1_b_gyro_shake_suppresses_visual_surprise_span_cut(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    prev_patch = rng.uniform(0.2, 0.5, size=(32, 32)).astype(np.float32)
    curr_patch = prev_patch.copy()
    curr_patch[10:16, 10:16] = np.float32(0.98)

    with Memory(
        tmp_path / "p1_b_gyro",
        settings=MemorySettings(
            device_profile="glasses",
            enable_default_plugins=True,
            auto_span_segmentation=True,
        ),
    ) as mem:
        mem.ingest_frame(
            StreamFrame.from_samples(
                stream_id="wear",
                channel_id="imu",
                mono_ns=0,
                wall_utc_ns=_BASE_WALL_NS,
                media_type="sensor/imu",
                samples=np.array([[0.0, 0.0, 9.81, 4.0, 0.0, 0.0]], dtype=np.float32),
                sample_rate_hz=100.0,
            )
        )
        mem.ingest_frame(
            StreamFrame(
                stream_id="wear",
                channel_id="cam.rgb",
                mono_ns=0,
                wall_utc_ns=_BASE_WALL_NS,
                media_type="image/jpeg",
                payload=b"frame-0",
            )
        )
        mem.ingest_frame(
            StreamFrame(
                stream_id="wear",
                channel_id="cam.rgb",
                mono_ns=3_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 3_000_000_000,
                media_type="image/jpeg",
                payload=b"frame-1",
                metadata={
                    "prev_patch": prev_patch.tolist(),
                    "curr_patch": curr_patch.tolist(),
                },
            )
        )
        assert mem._evidence_axis.list_spans() == ()


def test_e2e_p1_c_standalone_custom_answer_single_call(tmp_path: Path) -> None:
    class _CustomAnswerObj:
        def __init__(self, answer: str, abstained: bool) -> None:
            self.answer = answer
            self.abstained = abstained

    class _CustomGenPlugin:
        def __init__(self) -> None:
            self.calls = 0
            self.abstain_next = False
            self._manifest = PluginManifest(
                plugin_id="ext.custom_gen_p1c",
                version="1.0.0",
                capabilities=frozenset({"generation.answer"}),
                accepted_media_types=frozenset({"text/*"}),
                trigger_tiers=frozenset({"lazy_read_time"}),
                isolation="inline",
                role="generation",
            )

        @property
        def manifest(self) -> PluginManifest:
            return self._manifest

        def generate(
            self,
            prompt: object,
            hits: Sequence[object],
            *,
            answer_policy: str = "strict",
        ) -> _CustomAnswerObj:
            del prompt, hits, answer_policy
            self.calls += 1
            if self.abstain_next:
                return _CustomAnswerObj("Insufficient context.", True)
            return _CustomAnswerObj("Custom grounded answer.", False)

        def close(self) -> None:
            return None

    custom_gen = _CustomGenPlugin()
    with Memory.from_plugins(
        tmp_path / "p1_c_custom",
        plugins=MemoryPlugins(plugins=(_StandaloneEmbeddingPlugin(), custom_gen)),
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        mem.add("alpha calibration wrench")
        res1 = mem.ask("alpha calibration")
        assert custom_gen.calls == 1
        assert res1.answer == "Custom grounded answer."
        assert res1.abstained is False

        custom_gen.abstain_next = True
        res2 = mem.ask("alpha calibration")
        assert custom_gen.calls == 2
        assert res2.abstained is True


def test_e2e_p1_c_early_close_half_open_breaker(tmp_path: Path) -> None:
    class _HalfOpenStreamAnswerer:
        def __init__(self) -> None:
            self.fail = True

        @property
        def generation_capabilities(self) -> frozenset[Modality]:
            return frozenset({Modality.TEXT})

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            del question, hits, answer_policy, exhaustive
            raise AssertionError("streaming path should be selected")

        def stream_answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> Generator[str, None, AnswerResult]:
            del question, answer_policy, exhaustive
            if self.fail:
                raise ModelError("stream boom", reason="model_failed", stage="generate")
            yield "partial"
            return AnswerResult(answer="partial", hits=tuple(hits))

        def close(self) -> None:
            return None

    stream_ans = _HalfOpenStreamAnswerer()
    with Memory(
        tmp_path / "p1_c_half_open",
        embedder=_KeywordVecEmbedder(),
        answerer=stream_ans,
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem_stream:
        mem_stream.add("alpha calibration wrench")
        for _ in range(3):
            with pytest.raises(ModelError):
                mem_stream.ask("alpha calibration")
        breaker = mem_stream._plugin_runtime._plugins["sensemem.model.generation"].breaker
        breaker._cooldown_ns = 1_000_000
        time.sleep(0.005)

        stream_ans.fail = False
        gen = mem_stream.ask_stream("alpha calibration")
        chunk = next(gen)
        assert chunk.text == "partial"
        gen.close()

        snap_after_close = mem_stream.plugin_breaker("sensemem.model.generation")
        assert snap_after_close is not None and snap_after_close.state == "open"
        assert breaker._probe_in_flight is False

        time.sleep(0.005)
        recovered = mem_stream.ask("alpha calibration")
        assert recovered.answer == "partial"
        snap_recovered = mem_stream.plugin_breaker("sensemem.model.generation")
        assert snap_recovered is not None and snap_recovered.state == "closed"


def test_e2e_p1_d_router_fixpoint_and_face_identities_redaction(tmp_path: Path) -> None:
    class _FaceAndScenePlugin:
        @property
        def manifest(self) -> PluginManifest:
            return PluginManifest(
                plugin_id="ext.p1d_views",
                version="1.0.0",
                capabilities=frozenset({"p1d.views"}),
                accepted_media_types=frozenset({"image/*"}),
                trigger_tiers=frozenset({"seal_time"}),
                isolation="inline",
            )

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier
            return PluginOutput(
                derived_views=(
                    PluginDerivedView(
                        kind="face_identities",
                        text="face_1 is Lin",
                        evidence_refs=(plugin_input.span_id,),
                    ),
                    PluginDerivedView(
                        kind="visual_description",
                        text="Lin picked up the green notebook",
                        evidence_refs=(plugin_input.span_id,),
                    ),
                )
            )

        def close(self) -> None:
            return None

    remote_backend = _RemoteRecordingAnswerer()
    router = GenerationRouter([remote_backend])
    with Memory(
        tmp_path / "p1_d_redact",
        embedder=_KeywordVecEmbedder(),
        answerer=router,
        stream_plugins=(_FaceAndScenePlugin(),),
        settings=MemorySettings(
            enable_default_plugins=False,
            auto_span_segmentation=False,
            redact_biometrics_for_remote=True,
        ),
    ) as mem:
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000,
                media_type="image/jpeg",
                payload=b"sp1",
            )
        )
        mem.seal_evidence_span("cam", 1_000_000, 2_000_000, span_id="sp_d1", run_plugins=True)
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=4_000_000,
                wall_utc_ns=_BASE_WALL_NS + 4_000_000,
                media_type="image/jpeg",
                payload=b"sp2",
            )
        )
        mem.seal_evidence_span("cam", 4_000_000, 5_000_000, span_id="sp_d2", run_plugins=False)

        mem._claim_graph.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_1",
                    predicate="face_observed",
                    object_value={"entity_id": "face_1"},
                    confidence=0.95,
                    evidence_refs=("sp_d1",),
                    valid_from_ns=1_000_000,
                )
            ],
        )
        mem._claim_graph.append_claims(
            "sensemem.builtin.identity_linker",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_1",
                    predicate="same_as",
                    object_value={"target": "voice_1"},
                    confidence=0.95,
                    evidence_refs=("sp_d2",),
                    valid_from_ns=4_000_000,
                ),
                ClaimDraft(
                    kind="entity_label",
                    subject_id="voice_1",
                    predicate="label",
                    object_value={"name": "Lin"},
                    confidence=0.95,
                    evidence_refs=("sp_d2",),
                    valid_from_ns=4_000_000,
                ),
            ],
        )

        ans = mem.ask("green notebook", memory_type=MemoryCategory.EPISODIC)
        assert ans.answer == "Lab entry recorded."
        assert len(remote_backend.seen_hits) == 1
        delivered = remote_backend.seen_hits[0][0]
        assert "Lin" not in delivered.content
        assert "[person_redacted]" in delivered.content
        assert [dv.kind for dv in delivered.derived_views] == ["visual_description"]
        assert [dv.text for dv in delivered.derived_views] == [
            "[person_redacted] picked up the green notebook"
        ]


def test_e2e_p1_e_symmetric_contradiction_retracts_label_without_rebinding(
    tmp_path: Path,
) -> None:
    with Memory(
        tmp_path / "p1_e_contradiction",
        settings=MemorySettings(enable_default_plugins=False, auto_span_segmentation=False),
    ) as mem:
        linker = CrossModalIdentityPlugin()
        mem.register_plugin(linker)
        graph = mem._claim_graph

        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=1_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 1_000_000_000,
                media_type="image/jpeg",
                payload=b"alice",
            )
        )
        mem.seal_evidence_span(
            "cam", 1_000_000_000, 2_000_000_000, span_id="sp_e1", run_plugins=False
        )
        graph.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_alice",
                    predicate="face_observed",
                    object_value={"entity_id": "face_alice", "mouth_activity": 0.90},
                    confidence=0.95,
                    evidence_refs=("sp_e1",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                )
            ],
        )
        graph.append_claims(
            "sensemem.builtin.voiceprint",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_v1",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_v1"},
                    confidence=0.94,
                    evidence_refs=("sp_e1",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                )
            ],
        )
        graph.append_claims(
            "sensemem.builtin.asr",
            "1.0.0",
            [
                ClaimDraft(
                    kind="speech_transcript",
                    subject_id="sp_e1",
                    predicate="speech_transcript",
                    object_value={"text": "Hi, my name is Alice"},
                    confidence=0.93,
                    evidence_refs=("sp_e1",),
                    valid_from_ns=1_000_000_000,
                    valid_until_ns=2_000_000_000,
                )
            ],
        )
        assert mem.run_plugin_on_span(linker.manifest.plugin_id, "sp_e1").ok
        alice_lbl = mem.claim_view("face_alice", "label")
        assert isinstance(alice_lbl, Mapping) and alice_lbl["name"] == "Alice"

        # Span 2 (5s later): face_bob + voice_v1 retracts face_alice's same_as & label WITHOUT binding "Alice" to face_bob.
        mem.ingest_frame(
            StreamFrame(
                stream_id="cam",
                channel_id="cam.rgb",
                mono_ns=5_000_000_000,
                wall_utc_ns=_BASE_WALL_NS + 5_000_000_000,
                media_type="image/jpeg",
                payload=b"bob",
            )
        )
        mem.seal_evidence_span(
            "cam", 5_000_000_000, 6_000_000_000, span_id="sp_e2", run_plugins=False
        )
        graph.append_claims(
            "sensemem.builtin.face",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_bob",
                    predicate="face_observed",
                    object_value={"entity_id": "face_bob", "mouth_activity": 0.90},
                    confidence=0.96,
                    evidence_refs=("sp_e2",),
                    valid_from_ns=5_000_000_000,
                    valid_until_ns=6_000_000_000,
                )
            ],
        )
        graph.append_claims(
            "sensemem.builtin.voiceprint",
            "1.0.0",
            [
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="voice_v1",
                    predicate="voice_observed",
                    object_value={"entity_id": "voice_v1"},
                    confidence=0.94,
                    evidence_refs=("sp_e2",),
                    valid_from_ns=5_000_000_000,
                    valid_until_ns=6_000_000_000,
                )
            ],
        )
        assert mem.run_plugin_on_span(linker.manifest.plugin_id, "sp_e2").ok

        assert mem.claim_view("face_alice", "label") is None
        assert mem.claim_view("face_bob", "label") is None
        assert mem.query_claims(kind="entity_label", subject_id="face_bob", status="active") == ()
        clusters = [
            set(c["members"]) for c in mem.entity_clusters() if isinstance(c["members"], list)
        ]
        assert {"face_bob", "voice_v1"} in clusters
        assert {"face_alice"} in clusters
