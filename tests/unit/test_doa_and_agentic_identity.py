"""Unit and integration tests for Wave 3 desktop-robot DoA, open-set face/voice, and agentic identity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sensemem import Memory
from sensemem.builtin_plugins.agentic_identity import (
    AgenticIdentityPlugin,
    FaceObservationCue,
    VoiceObservationCue,
    angular_diff_deg,
    fuse_identity_factors,
)
from sensemem.builtin_plugins.doa import (
    DoAPlugin,
    MicArrayGeometry,
    estimate_doa,
    synthesize_multichannel_tdoa,
)
from sensemem.builtin_plugins.face import FacePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin, compute_voice_signature
from sensemem.plugin_abi import AgentToolContext, StreamFrame


def _speech_like_signal(
    sample_rate: int = 16_000, duration_s: float = 0.5, seed: int = 0
) -> np.ndarray:
    """Broadband pulsed signal mimicking speech harmonics for unambiguous TDOA peaks."""
    rng = np.random.default_rng(seed)
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    noise = rng.normal(0.0, 0.15, size=n)
    harmonics = 0.2 * np.sin(2 * np.pi * 320 * t) + 0.15 * np.sin(2 * np.pi * 870 * t)
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t))
    return ((noise + harmonics) * env).astype(np.float32)


def test_doa_circular_4mic_accuracy_across_six_azimuths() -> None:
    geometry = MicArrayGeometry.desktop_circular_4mic(radius_m=0.045, camera_fov_deg=90.0)
    target_azimuths = (-135.0, -45.0, -15.0, 35.0, 90.0, 150.0)
    errors: list[float] = []
    for idx, az in enumerate(target_azimuths):
        mono = _speech_like_signal(seed=idx)
        mc = synthesize_multichannel_tdoa(mono, geometry, az, noise_std=0.002, seed=idx + 100)
        ests = estimate_doa(mc, geometry, max_sources=1)
        assert len(ests) == 1
        err = angular_diff_deg(ests[0].azimuth_deg, az)
        errors.append(err)
        expected_in_fov = abs(az) <= 45.0
        assert ests[0].in_fov is expected_in_fov
    mae = sum(errors) / len(errors)
    assert mae < 5.0, f"circular 4-mic MAE too high: {mae:.2f} deg, errors={errors}"


def test_doa_linear_4mic_and_head_yaw_compensation() -> None:
    geometry = MicArrayGeometry.desktop_linear_4mic(spacing_m=0.04, camera_fov_deg=90.0)
    mono = _speech_like_signal(seed=42)
    world_az = 40.0
    head_yaw = 15.0
    mc = synthesize_multichannel_tdoa(
        mono, geometry, world_az, head_yaw_deg=head_yaw, noise_std=0.001, seed=7
    )
    ests = estimate_doa(mc, geometry, head_yaw_deg=head_yaw, max_sources=1)
    assert len(ests) == 1
    assert angular_diff_deg(ests[0].azimuth_deg, world_az) < 5.0
    assert ests[0].in_fov is True


def test_open_set_face_and_voice_clustering_zero_enrollment() -> None:
    face_plugin = FacePlugin(open_set_clustering=True, similarity_threshold=0.7)
    alice_face = [1.0, 0.0, 0.0, 0.0]
    alice_face_noisy = [0.95, 0.1, 0.0, 0.0]
    bob_face = [0.0, 1.0, 0.0, 0.0]
    id1, _ = face_plugin.match_or_cluster(alice_face, quality=0.9)
    id2, sim2 = face_plugin.match_or_cluster(alice_face_noisy, quality=0.8)
    id3, _ = face_plugin.match_or_cluster(bob_face, quality=0.9)
    assert id1 == "face_cluster_0"
    assert id2 == "face_cluster_0" and sim2 >= 0.7
    assert id3 == "face_cluster_1"

    voice_plugin = VoiceprintPlugin(open_set_clustering=True, similarity_threshold=0.8)
    t = np.arange(8_000, dtype=np.float32) / 16_000.0
    sig_low = (0.25 * np.sin(2 * np.pi * 160 * t) + 0.15 * np.sin(2 * np.pi * 320 * t)).astype(
        np.float32
    )
    sig_high = (0.25 * np.sin(2 * np.pi * 920 * t) + 0.15 * np.sin(2 * np.pi * 1840 * t)).astype(
        np.float32
    )
    vec_low = compute_voice_signature(sig_low, 16_000.0)
    vec_high = compute_voice_signature(sig_high, 16_000.0)
    assert vec_low is not None and vec_high is not None
    v1, _ = voice_plugin.match_or_cluster_embedding(vec_low)
    v2, _ = voice_plugin.match_or_cluster_embedding(vec_low + 0.01)
    v3, _ = voice_plugin.match_or_cluster_embedding(vec_high)
    assert v1 == "voice_cluster_0"
    assert v2 == "voice_cluster_0"
    assert v3 == "voice_cluster_1"


def test_agentic_identity_offscreen_isolation_and_reversible_rollback(tmp_path: Path) -> None:
    geometry = MicArrayGeometry.desktop_circular_4mic(radius_m=0.045, camera_fov_deg=90.0)
    alice_az = geometry.visual_azimuth_deg(0.85)  # right-of-center (~-31.5 deg)
    bob_az = geometry.visual_azimuth_deg(0.15)  # left-of-center (~+31.5 deg)
    charlie_az = 130.0  # off-screen behind robot

    mc_alice = synthesize_multichannel_tdoa(_speech_like_signal(seed=1), geometry, alice_az)
    mc_charlie = synthesize_multichannel_tdoa(_speech_like_signal(seed=2), geometry, charlie_az)
    doa_alice = estimate_doa(mc_alice, geometry, max_sources=1)
    doa_charlie = estimate_doa(mc_charlie, geometry, max_sources=1)
    assert doa_alice[0].in_fov is True
    assert doa_charlie[0].in_fov is False

    faces = (
        FaceObservationCue(
            cluster_id="face_cluster_0", similarity=0.95, quality=0.9, visual_azimuth_deg=alice_az
        ),
        FaceObservationCue(
            cluster_id="face_cluster_1", similarity=0.93, quality=0.9, visual_azimuth_deg=bob_az
        ),
    )
    # 1. Alice speaks: fuses with face_cluster_0, NOT silent Bob (face_cluster_1).
    fused_alice = fuse_identity_factors(
        faces=faces,
        voices=(VoiceObservationCue(cluster_id="voice_cluster_0", similarity=0.92),),
        doa_sources=doa_alice,
    )
    by_id = {h.entity_id: h for h in fused_alice}
    assert by_id["face_cluster_0"].voice_cluster_id == "voice_cluster_0"
    assert by_id["face_cluster_1"].voice_cluster_id is None

    # 2. Charlie speaks off-screen: MUST NOT false-merge onto Alice or Bob.
    fused_charlie = fuse_identity_factors(
        faces=faces,
        voices=(VoiceObservationCue(cluster_id="voice_cluster_2", similarity=0.90),),
        doa_sources=doa_charlie,
    )
    charlie_by_id = {h.entity_id: h for h in fused_charlie}
    assert charlie_by_id["voice_cluster_2"].status == "off_screen_voice"
    assert charlie_by_id["voice_cluster_2"].face_cluster_id is None
    assert charlie_by_id["face_cluster_0"].voice_cluster_id is None
    assert charlie_by_id["face_cluster_1"].voice_cluster_id is None
    assert math.isfinite(charlie_by_id["voice_cluster_2"].posterior)

    # 3. Zero-enrollment bind -> probe -> reversible rollback through Memory + PluginRuntime
    with Memory(tmp_path / "agentic_id") as memory:
        doa_plugin = DoAPlugin(geometry=geometry)
        id_plugin = AgenticIdentityPlugin()
        memory.register_plugin(doa_plugin, replace=True)
        memory.register_plugin(id_plugin, replace=True)
        id_plugin.fuse_and_record(
            faces=faces,
            voices=(VoiceObservationCue(cluster_id="voice_cluster_0", similarity=0.92),),
            doa_sources=doa_alice,
        )
        ctx = AgentToolContext(memory=memory, stream_id="robot-s1")
        memory.ingest_frame(
            StreamFrame(
                stream_id="robot-s1",
                channel_id="mic.0",
                mono_ns=0,
                wall_utc_ns=1_700_000_000_000_000_000,
                media_type="text/plain",
                payload=b"alice speaking",
            ),
            auto_seal=False,
        )
        span = memory.seal_evidence_span("robot-s1", 0, 1_000_000_000, run_plugins=False)
        bind_res = id_plugin.invoke_tool(
            "identity_bind",
            {
                "target_id": "face_cluster_0",
                "voice_cluster_id": "voice_cluster_0",
                "display_name": "WrongName",
                "confidence": 0.92,
                "evidence_span_id": span.span_id,
            },
            ctx,
        )
        claim_ids = bind_res["claim_ids"]
        assert isinstance(claim_ids, list) and len(claim_ids) == 2

        probe_res = id_plugin.invoke_tool("identity_probe", {}, ctx)
        assert "WrongName" in str(probe_res["summary"])

        # Rollback wrong binding and bind Alice
        corr_res = id_plugin.invoke_tool(
            "identity_correct",
            {
                "target_id": "face_cluster_0",
                "wrong_claim_ids": [claim_ids[0]],
                "replacement_name": "Alice",
                "reason": "user_correction",
            },
            ctx,
        )
        retracted_ids = corr_res["retracted_claim_ids"]
        assert isinstance(retracted_ids, list) and claim_ids[0] in retracted_ids
        active_labels = memory.query_claims(
            kind="entity_label", subject_id="face_cluster_0", status="active"
        )
        assert len(active_labels) == 1
        assert active_labels[0].object_value == {"name": "Alice"}
        # Paired same_as claim was linked via depends_on and retracted by BFS closure.
        assert (
            memory.query_claims(
                kind="identity_binding", subject_id="voice_cluster_0", status="active"
            )
            == ()
        )


def test_doa_rejects_uncorrelated_noise_and_open_set_plugins_emit_azimuth_and_voice_clusters(
    tmp_path: Path,
) -> None:
    import numpy as np

    from sensemem.builtin_plugins.face import FacePlugin
    from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
    from sensemem.plugin_abi import ChannelSlice, PluginInput, StreamFrame

    geometry = MicArrayGeometry.desktop_circular_4mic(radius_m=0.045, camera_fov_deg=90.0)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.05, size=(4000, 4)).astype(np.float32)
    assert estimate_doa(noise, geometry) == ()

    # Open-set FacePlugin clusters without pre-enrollment and computes visual_azimuth_deg.
    face_plugin = FacePlugin(open_set_clustering=True, camera_fov_deg=90.0)
    face_slice = ChannelSlice(
        channel_id="face.detections",
        media_type="sensor/face_detections",
        mono_start_ns=0,
        mono_end_ns=1_000_000_000,
        wall_start_ns=0,
        wall_end_ns=1_000_000_000,
        rollup={
            "detections": [
                {
                    "kind": "face",
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "bbox": [0.78, 0.2, 0.14, 0.4],
                    "confidence": 0.95,
                }
            ]
        },
    )
    face_out = face_plugin.process(
        "lazy_read_time",
        PluginInput(
            span_id="s1",
            mono_window_ns=(0, 1_000_000_000),
            wall_window_ns=(0, 1_000_000_000),
            channel_slices={"face.detections": face_slice},
            env_bucket="test",
            existing_claims=(),
        ),
    )
    from collections.abc import Mapping

    assert len(face_out.claims) == 1
    assert face_out.claims[0].subject_id == "face_cluster_0"
    assert isinstance(face_out.claims[0].object_value, Mapping)
    assert "visual_azimuth_deg" in face_out.claims[0].object_value

    # Open-set VoiceprintPlugin clusters multichannel PCM without misclassifying as embeddings.
    voice_plugin = VoiceprintPlugin(open_set_clustering=True)
    t = np.arange(4000, dtype=np.float64) / 16000.0
    mono = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mc = np.column_stack([mono, mono, mono, mono]).astype("<f4")
    voice_slice = ChannelSlice(
        channel_id="mic_array_pcm16k_f32",
        media_type="audio/pcm",
        mono_start_ns=0,
        mono_end_ns=250_000_000,
        wall_start_ns=0,
        wall_end_ns=250_000_000,
        sample_count=4000,
        axis_count=4,
        samples_bytes=mc.tobytes(),
    )
    voice_out = voice_plugin.process(
        "lazy_read_time",
        PluginInput(
            span_id="s1",
            mono_window_ns=(0, 250_000_000),
            wall_window_ns=(0, 250_000_000),
            channel_slices={"mic_array_pcm16k_f32": voice_slice},
            env_bucket="test",
            existing_claims=(),
        ),
    )
    assert len(voice_out.claims) == 1
    assert voice_out.claims[0].subject_id == "voice_cluster_0"

    # Durable EvidenceAxis.load_window() preserves mic_geometry & head_yaw_deg.
    with Memory(tmp_path / "durable_meta") as mem:
        mem.ingest_frame(
            StreamFrame(
                stream_id="st",
                channel_id="mic_array",
                mono_ns=0,
                mono_end_ns=250_000_000,
                wall_utc_ns=100,
                media_type="audio/pcm",
                payload=mc.tobytes(),
                sample_count=4000,
                axis_count=4,
                sample_rate_hz=16000.0,
                metadata={"mic_geometry": geometry.to_metadata(), "head_yaw_deg": 15.0},
            ),
            auto_seal=False,
        )
        mem.seal_evidence_span("st", 0, 250_000_000, run_plugins=False)
        loaded = mem.load_evidence_window("st", 0, 250_000_000)
        rollup = loaded["mic_array"].rollup
        assert isinstance(rollup, dict)
        assert rollup.get("head_yaw_deg") == 15.0
        assert isinstance(rollup.get("mic_geometry"), Mapping)
