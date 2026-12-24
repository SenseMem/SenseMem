"""Unit tests for the five Stage P4 built-in OmniPluginABI reference plugins."""

from __future__ import annotations

import ast
import math
import pickle
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from sensemem.builtin_plugins import (
    ASRPlugin,
    FacePlugin,
    GroundingPlugin,
    MCPCapabilityDiscovery,
    MCPPluginAdapter,
    MCPToolDescriptor,
    OCRPlugin,
    VisualSurprisePlugin,
    VoiceprintPlugin,
    default_builtin_plugins,
)
from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    ChannelSlice,
    ClaimView,
    OmniPlugin,
    PluginInput,
    PluginManifest,
    validate_plugin_output,
)

_BUILTIN_DIR = Path(__file__).resolve().parents[2] / "src" / "sensemem" / "builtin_plugins"
_NS = 1_000_000_000
_GAZETTEER: dict[str, tuple[float, float]] = {
    "home": (37.7749, -122.4194),
    "subway": (37.7810, -122.4110),
    "cafe": (37.7890, -122.4010),
}


def _pack_slice(
    *,
    channel_id: str,
    media_type: str,
    arr: np.ndarray,
    mono_start_ns: int = 10 * _NS,
    mono_end_ns: int = 20 * _NS,
    blob_ids: tuple[str, ...] = (),
    rollup: Mapping[str, object] | None = None,
) -> ChannelSlice:
    mat = np.asarray(arr, dtype="<f4")
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    contiguous = np.ascontiguousarray(mat, dtype="<f4")
    walls = np.linspace(mono_start_ns, mono_end_ns, contiguous.shape[0], dtype="<i8")
    return ChannelSlice(
        channel_id=channel_id,
        media_type=media_type,
        mono_start_ns=mono_start_ns,
        mono_end_ns=mono_end_ns,
        wall_start_ns=mono_start_ns,
        wall_end_ns=mono_end_ns,
        blob_ids=blob_ids,
        sample_count=int(contiguous.shape[0]),
        axis_count=int(contiguous.shape[1]),
        samples_bytes=contiguous.tobytes(),
        wall_ns_bytes=walls.tobytes(),
        rollup=rollup,
    )


def _synth_voice_frames(
    f0_hz: float,
    *,
    n_frames: int = 8,
    frame_size: int = 800,
    sr: float = 8000.0,
) -> np.ndarray:
    total = n_frames * frame_size
    t = np.arange(total, dtype=np.float64) / sr
    signal = np.zeros(total, dtype=np.float64)
    for harmonic in range(1, 6):
        signal += (1.0 / harmonic) * np.sin(2.0 * math.pi * harmonic * f0_hz * t)
    signal = (0.25 * signal / 2.28).astype(np.float32)
    return signal.reshape(n_frames, frame_size)


def _synth_imu(kind: str, *, duration_s: float = 4.0, sr: float = 50.0) -> np.ndarray:
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    x = np.zeros((n, 6), dtype=np.float64)
    x[:, 2] = 9.81
    if kind == "still":
        x[:, 0] += 0.01 * np.sin(2.0 * math.pi * 0.2 * t)
    elif kind == "walking":
        x[:, 2] += 1.4 * np.sin(2.0 * math.pi * 1.85 * t)
        x[:, 0] += 0.4 * np.sin(math.pi * 1.85 * t)
        x[:, 4] += 0.25 * np.sin(2.0 * math.pi * 1.85 * t)
    elif kind == "stairs":
        x[:, 2] += 0.55 + 2.7 * np.sin(2.0 * math.pi * 1.55 * t)
        x[:, 0] += 0.5 * np.sin(math.pi * 1.55 * t)
        x[:, 4] += 0.45 * np.sin(2.0 * math.pi * 1.55 * t)
    elif kind == "putting_down":
        center = duration_s / 2.0
        bell = np.exp(-0.5 * ((t - center) / 0.25) ** 2)
        x[:, 3] += 0.65 * bell
        x[:, 5] += 0.25 * bell
        x[:, 2] -= 0.30 * bell
    elif kind == "shake":
        x[:, 3] += 3.5 * np.sin(2.0 * math.pi * 8.0 * t)
        x[:, 4] += 3.0 * np.cos(2.0 * math.pi * 8.0 * t)
    else:
        raise ValueError(f"unknown imu kind: {kind}")
    return x.astype(np.float32)


def _top_level_face_detector(plugin_input: PluginInput) -> Sequence[Mapping[str, object]]:
    return [
        {"entity_id": "person:charlie", "confidence": 0.94},
        {"embedding": [0.99, 0.14, 0.0, 0.0], "confidence": 0.9},
        {"embedding": [0.0, 0.0, 0.0, 1.0], "confidence": 0.9},
    ]


def _top_level_voice_detector(plugin_input: PluginInput) -> Sequence[Mapping[str, object]]:
    del plugin_input
    return [
        {"entity_id": "person:dana", "confidence": 0.91},
        {"pitch_hz": 220.0},
    ]


def _top_level_transcriber(plugin_input: PluginInput) -> Sequence[tuple[str, int, int]]:
    del plugin_input
    return [
        ("Let us review the Q3 launch.", 250, 1800),
        ("Meet in room 4B at 14:30.", 2100, 4200),
    ]


def _top_level_ocr_reader(plugin_input: PluginInput) -> Sequence[tuple[str, float]]:
    del plugin_input
    return [
        ("Q3 LAUNCH 14:30 ROOM 4B", 0.95),
        ("faint noise", 0.2),
    ]


def test_default_builtin_plugins_manifests_protocol_and_pickling() -> None:
    plugins = default_builtin_plugins(
        face_gallery={"person:alice": [1.0, 0.0, 0.0, 0.0]},
        voice_gallery_f0={"person:alice": 220.0},
        gazetteer=_GAZETTEER,
    )
    assert len(plugins) == 8
    by_id = {p.manifest.plugin_id: p for p in plugins}
    assert set(by_id) == {
        "sensemem.builtin.face",
        "sensemem.builtin.voiceprint",
        "sensemem.builtin.asr",
        "sensemem.builtin.ocr",
        "sensemem.builtin.grounding",
        "sensemem.builtin.visual_surprise",
        "sensemem.builtin.doa",
        "sensemem.builtin.agentic_identity",
    }

    face_m = by_id["sensemem.builtin.face"].manifest
    assert face_m.version == "1.0.0"
    assert face_m.capabilities == frozenset({"identity.face"})
    assert face_m.accepted_media_types == frozenset({"image/*", "video/*"})
    assert face_m.trigger_tiers == frozenset({"idle_backfill", "lazy_read_time"})
    assert face_m.isolation == "thread"
    assert face_m.timeout_ms == 500
    assert face_m.embedding_space_id == "builtin-face-v1"
    assert face_m.depends_on_capabilities == frozenset()
    assert face_m.produces_predicates == frozenset({"face_observed"})

    voice_m = by_id["sensemem.builtin.voiceprint"].manifest
    assert voice_m.capabilities == frozenset({"identity.voiceprint"})
    assert voice_m.accepted_media_types == frozenset({"audio/*", "video/*"})
    assert voice_m.trigger_tiers == frozenset({"idle_backfill", "lazy_read_time"})
    assert voice_m.isolation == "thread"
    assert voice_m.timeout_ms == 500
    assert voice_m.embedding_space_id == "builtin-voiceprint-v1"
    assert voice_m.depends_on_capabilities == frozenset()
    assert voice_m.produces_predicates == frozenset({"voice_observed", "CoPresence"})

    asr_m = by_id["sensemem.builtin.asr"].manifest
    assert asr_m.capabilities == frozenset({"perception.asr"})
    assert asr_m.accepted_media_types == frozenset({"audio/*", "video/*"})
    assert asr_m.trigger_tiers == frozenset({"idle_backfill", "lazy_read_time"})
    assert asr_m.isolation == "thread"
    assert asr_m.timeout_ms == 3000
    assert asr_m.depends_on_capabilities == frozenset()
    assert asr_m.produces_predicates == frozenset({"speech_transcript"})

    ocr_m = by_id["sensemem.builtin.ocr"].manifest
    assert ocr_m.capabilities == frozenset({"perception.ocr"})
    assert ocr_m.accepted_media_types == frozenset({"image/*", "video/*"})
    assert ocr_m.trigger_tiers == frozenset({"idle_backfill", "lazy_read_time"})
    assert ocr_m.isolation == "thread"
    assert ocr_m.timeout_ms == 2000
    assert ocr_m.depends_on_capabilities == frozenset()
    assert ocr_m.produces_predicates == frozenset({"ocr_text"})

    ground_m = by_id["sensemem.builtin.grounding"].manifest
    assert ground_m.capabilities == frozenset(
        {"context.place", "context.activity", "context.grounding"}
    )
    assert ground_m.accepted_media_types == frozenset(
        {"sensor/imu", "sensor/gps", "image/*", "*/*"}
    )
    assert ground_m.trigger_tiers == frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
    assert ground_m.isolation == "inline"
    assert ground_m.timeout_ms == 300
    assert ground_m.depends_on_capabilities == frozenset({"identity.face", "identity.voiceprint"})
    assert ground_m.produces_predicates == frozenset(
        {"Place", "Trajectory", "Activity", "CoPresence"}
    )

    surprise_m = by_id["sensemem.builtin.visual_surprise"].manifest
    assert surprise_m.capabilities == frozenset({"salience.visual_surprise"})
    assert surprise_m.trigger_tiers == frozenset({"hot_path", "seal_time"})
    assert surprise_m.depends_on_capabilities == frozenset()
    assert surprise_m.produces_predicates == frozenset({"surprise_signal"})

    doa_m = by_id["sensemem.builtin.doa"].manifest
    assert doa_m.capabilities == frozenset({"spatial.doa"})
    assert doa_m.trigger_tiers == frozenset({"lazy_read_time"})

    id_m = by_id["sensemem.builtin.agentic_identity"].manifest
    assert id_m.role == "agent_tool"
    assert id_m.capabilities == frozenset({"identity.agentic_binding"})

    for plugin in plugins:
        if isinstance(plugin, OmniPlugin):
            roundtripped = pickle.loads(pickle.dumps(plugin))
            assert isinstance(roundtripped, OmniPlugin)
            assert roundtripped.manifest == plugin.manifest
            roundtripped.close()
        plugin.close()


def test_face_plugin_embedding_slice_and_detector_modes() -> None:
    gallery = {
        "person:alice": [1.0, 0.0, 0.0, 0.0],
        "person:bob": [0.0, 1.0, 0.0, 0.0],
    }
    face_slice = _pack_slice(
        channel_id="face.descriptor",
        media_type="image/jpeg",
        arr=np.array(
            [
                [0.98, 0.10, 0.0, 0.0],
                [0.05, 0.99, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        blob_ids=("blob_img_1",),
    )
    pin = PluginInput(
        span_id="span_face_1",
        mono_window_ns=(10 * _NS, 20 * _NS),
        wall_window_ns=(10 * _NS, 20 * _NS),
        channel_slices={"face.descriptor": face_slice},
    )
    plugin = FacePlugin(gallery=gallery, embedding_space_id="arcface-512-v2")
    assert plugin.manifest.embedding_space_id == "arcface-512-v2"
    out = validate_plugin_output(plugin.process("seal_time", pin), pin)
    assert len(out.claims) == 2
    by_subj = {c.subject_id: c for c in out.claims}
    assert set(by_subj) == {"person:alice", "person:bob"}
    for entity_id, claim in by_subj.items():
        assert claim.kind == "identity_binding"
        assert claim.predicate == "face_observed"
        assert claim.confidence > 0.95
        assert "blob_img_1" in claim.evidence_refs
        assert isinstance(claim.object_value, Mapping)
        assert claim.object_value["entity_id"] == entity_id
        assert claim.object_value["embedding_space_id"] == "arcface-512-v2"

    det_plugin = FacePlugin(gallery=gallery, detector=_top_level_face_detector)
    det_roundtrip = pickle.loads(pickle.dumps(det_plugin))
    det_out = validate_plugin_output(det_roundtrip.process("hot_path", pin), pin)
    det_subjects = {c.subject_id for c in det_out.claims}
    assert det_subjects == {"person:alice", "person:charlie"}


def test_face_plugin_rollup_fallback_and_validation() -> None:
    sl = ChannelSlice(
        channel_id="cam0",
        media_type="image/png",
        mono_start_ns=1 * _NS,
        mono_end_ns=2 * _NS,
        wall_start_ns=1 * _NS,
        wall_end_ns=2 * _NS,
        blob_ids=("blob_cam0",),
        rollup={"summary": {"faces": [{"entity_id": "person:eve", "confidence": 0.87}]}},
    )
    pin = PluginInput(
        span_id="span_face_rollup",
        mono_window_ns=(1 * _NS, 2 * _NS),
        wall_window_ns=(1 * _NS, 2 * _NS),
        channel_slices={"cam0": sl},
    )
    out = validate_plugin_output(FacePlugin().process("idle_backfill", pin), pin)
    assert len(out.claims) == 1
    assert out.claims[0].subject_id == "person:eve"
    assert out.claims[0].confidence == pytest.approx(0.87)

    with pytest.raises(ValidationError):
        FacePlugin(gallery={"person:zero": [0.0, 0.0, 0.0]})
    with pytest.raises(ValidationError):
        FacePlugin(similarity_threshold=1.5)


def test_voiceprint_plugin_zero_asr_single_and_copresence() -> None:
    f0_gallery = {"person:alice": 225.0, "person:bob": 125.0}
    bob_pcm = _synth_voice_frames(125.0, n_frames=8)
    single_slice = _pack_slice(
        channel_id="audio.mic0",
        media_type="audio/pcm",
        arr=bob_pcm,
        blob_ids=("blob_audio_dark",),
    )
    pin_single = PluginInput(
        span_id="span_dark_subway",
        mono_window_ns=(30 * _NS, 40 * _NS),
        wall_window_ns=(30 * _NS, 40 * _NS),
        channel_slices={"audio.mic0": single_slice},
    )
    vp = VoiceprintPlugin(voice_gallery_f0=f0_gallery)
    out_single = validate_plugin_output(vp.process("seal_time", pin_single), pin_single)
    assert len(out_single.claims) == 1
    assert out_single.claims[0].kind == "identity_binding"
    assert out_single.claims[0].subject_id == "person:bob"
    assert out_single.claims[0].predicate == "voice_observed"
    assert "blob_audio_dark" in out_single.claims[0].evidence_refs

    alice_pcm = _synth_voice_frames(225.0, n_frames=8)
    both_pcm = np.vstack([bob_pcm, alice_pcm]).reshape(-1, 1)
    dual_slice = _pack_slice(
        channel_id="audio.mic0",
        media_type="audio/pcm",
        arr=both_pcm,
        blob_ids=("blob_audio_dual",),
    )
    pin_dual = PluginInput(
        span_id="span_cafe_dual",
        mono_window_ns=(40 * _NS, 50 * _NS),
        wall_window_ns=(40 * _NS, 50 * _NS),
        channel_slices={"audio.mic0": dual_slice},
    )
    out_dual = validate_plugin_output(vp.process("hot_path", pin_dual), pin_dual)
    id_claims = [c for c in out_dual.claims if c.kind == "identity_binding"]
    copres_claims = [c for c in out_dual.claims if c.predicate == "CoPresence"]
    assert {c.subject_id for c in id_claims} == {"person:alice", "person:bob"}
    assert len(copres_claims) == 1
    assert copres_claims[0].kind == "context_primitive"
    assert isinstance(copres_claims[0].object_value, Mapping)
    assert copres_claims[0].object_value["entities"] == ("person:alice", "person:bob")


def test_voiceprint_plugin_embedding_and_detector() -> None:
    emb_slice = _pack_slice(
        channel_id="voice.embedding",
        media_type="audio/x-embedding",
        arr=np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    )
    pin = PluginInput(
        span_id="span_vemb",
        mono_window_ns=(5 * _NS, 6 * _NS),
        wall_window_ns=(5 * _NS, 6 * _NS),
        channel_slices={"voice.embedding": emb_slice},
    )
    vp_emb = VoiceprintPlugin(embedding_gallery={"person:erin": [0.0, 1.0, 0.0, 0.0]})
    out_emb = validate_plugin_output(vp_emb.process("idle_backfill", pin), pin)
    assert len(out_emb.claims) == 1
    assert out_emb.claims[0].subject_id == "person:erin"

    vp_det = VoiceprintPlugin(
        voice_gallery_f0={"person:alice": 220.0},
        detector=_top_level_voice_detector,
    )
    out_det = validate_plugin_output(vp_det.process("lazy_read_time", pin), pin)
    assert {c.subject_id for c in out_det.claims if c.kind == "identity_binding"} == {
        "person:alice",
        "person:dana",
    }
    assert any(c.predicate == "CoPresence" for c in out_det.claims)


def test_asr_plugin_transcriber_and_rollup_modes() -> None:
    audio_slice = ChannelSlice(
        channel_id="audio.transcript",
        media_type="audio/wav",
        mono_start_ns=10 * _NS,
        mono_end_ns=16 * _NS,
        wall_start_ns=10 * _NS,
        wall_end_ns=16 * _NS,
        blob_ids=("blob_wav_1",),
        rollup={"summary": "Pick up the keys near the front door."},
    )
    pin = PluginInput(
        span_id="span_asr_1",
        mono_window_ns=(10 * _NS, 16 * _NS),
        wall_window_ns=(10 * _NS, 16 * _NS),
        channel_slices={"audio.transcript": audio_slice},
    )
    out_rollup = validate_plugin_output(ASRPlugin().process("seal_time", pin), pin)
    assert len(out_rollup.claims) == 1
    assert out_rollup.claims[0].kind == "observation"
    assert out_rollup.claims[0].predicate == "speech_transcript"
    assert "blob_wav_1" in out_rollup.claims[0].evidence_refs
    assert len(out_rollup.derived_views) == 1
    assert out_rollup.derived_views[0].kind == "audio_transcript"
    assert "keys" in out_rollup.derived_views[0].text

    asr_custom = ASRPlugin(transcriber=_top_level_transcriber)
    out_custom = validate_plugin_output(asr_custom.process("idle_backfill", pin), pin)
    assert len(out_custom.claims) == 2
    assert out_custom.claims[0].valid_from_ns == 10 * _NS + 250_000_000
    assert out_custom.claims[0].valid_until_ns == 10 * _NS + 1_800_000_000
    assert out_custom.claims[1].valid_from_ns == 10 * _NS + 2_100_000_000
    assert len(out_custom.derived_views) == 1
    assert "Q3 launch" in out_custom.derived_views[0].text
    assert "room 4B" in out_custom.derived_views[0].text


def test_ocr_plugin_reader_and_rollup_modes() -> None:
    ocr_slice = ChannelSlice(
        channel_id="vision.ocr",
        media_type="image/jpeg",
        mono_start_ns=20 * _NS,
        mono_end_ns=25 * _NS,
        wall_start_ns=20 * _NS,
        wall_end_ns=25 * _NS,
        blob_ids=("blob_board_1",),
        rollup={
            "summary": {
                "regions": [
                    {"text": "MEETING 14:30", "confidence": 0.93},
                    {"text": "ROOM 4B", "confidence": 0.89},
                ]
            }
        },
    )
    pin = PluginInput(
        span_id="span_ocr_1",
        mono_window_ns=(20 * _NS, 25 * _NS),
        wall_window_ns=(20 * _NS, 25 * _NS),
        channel_slices={"vision.ocr": ocr_slice},
    )
    out_rollup = validate_plugin_output(OCRPlugin().process("idle_backfill", pin), pin)
    assert len(out_rollup.claims) == 2
    assert all(c.kind == "observation" and c.predicate == "ocr_text" for c in out_rollup.claims)
    assert all("blob_board_1" in c.evidence_refs for c in out_rollup.claims)
    assert len(out_rollup.derived_views) == 1
    assert out_rollup.derived_views[0].kind == "ocr_text"
    assert "MEETING 14:30" in out_rollup.derived_views[0].text
    assert "ROOM 4B" in out_rollup.derived_views[0].text

    ocr_reader = OCRPlugin(reader=_top_level_ocr_reader, min_confidence=0.5)
    out_reader = validate_plugin_output(ocr_reader.process("lazy_read_time", pin), pin)
    assert len(out_reader.claims) == 1
    assert isinstance(out_reader.claims[0].object_value, Mapping)
    assert out_reader.claims[0].object_value["text"] == "Q3 LAUNCH 14:30 ROOM 4B"
    assert out_reader.derived_views[0].evidence_refs == ("span_ocr_1:vision.ocr", "blob_board_1")


def test_grounding_plugin_place_trajectory_activity_and_copresence() -> None:
    grounding = GroundingPlugin(gazetteer=_GAZETTEER, radius_m=200.0)

    # Span 1: stationary at home, still
    gps_home = _pack_slice(
        channel_id="gps.fix",
        media_type="sensor/gps",
        arr=np.array(
            [
                [37.7749, -122.4194, 5.0],
                [37.77491, -122.41942, 6.0],
                [37.9000, -122.9000, 500.0],  # filtered by accuracy > 100m
            ],
            dtype=np.float32,
        ),
        mono_start_ns=0,
        mono_end_ns=10 * _NS,
    )
    imu_still = _pack_slice(
        channel_id="imu.accel_gyro",
        media_type="sensor/imu",
        arr=_synth_imu("still"),
        mono_start_ns=0,
        mono_end_ns=10 * _NS,
    )
    pin1 = PluginInput(
        span_id="span_g1",
        mono_window_ns=(0, 10 * _NS),
        wall_window_ns=(0, 10 * _NS),
        channel_slices={"gps.fix": gps_home, "imu.accel_gyro": imu_still},
    )
    out1 = validate_plugin_output(grounding.process("seal_time", pin1), pin1)
    by_pred1 = {c.predicate: c for c in out1.claims}
    assert set(by_pred1) == {"Place", "Activity"}
    assert isinstance(by_pred1["Place"].object_value, Mapping)
    assert by_pred1["Place"].object_value["place"] == "home"
    assert "lat" in by_pred1["Place"].object_value and "lon" in by_pred1["Place"].object_value
    assert isinstance(by_pred1["Activity"].object_value, Mapping)
    assert by_pred1["Activity"].object_value["activity"] == "still"
    assert len(out1.derived_views) == 1
    assert out1.derived_views[0].kind == "spatiotemporal_grounding"

    # Stateless GroundingPlugin survives process-isolation pickling cleanly
    grounding_rt = pickle.loads(pickle.dumps(grounding))

    # Span 2: arrives at subway (cross-span trajectory home -> subway), walking + CoPresence
    gps_subway = _pack_slice(
        channel_id="gps.fix",
        media_type="sensor/gps",
        arr=np.array([[37.7810, -122.4110, 4.0], [37.78102, -122.41101, 4.5]], dtype=np.float32),
        mono_start_ns=10 * _NS,
        mono_end_ns=20 * _NS,
    )
    imu_walk = _pack_slice(
        channel_id="imu.accel_gyro",
        media_type="sensor/imu",
        arr=_synth_imu("walking"),
        mono_start_ns=10 * _NS,
        mono_end_ns=20 * _NS,
    )
    prior_home_place = ClaimView(
        claim_id="clm_place_home",
        kind="context_primitive",
        subject_id="span_g1",
        predicate="Place",
        object_value={"place": "home"},
        plugin_id="sensemem.builtin.grounding",
        plugin_version="1.0.0",
        confidence=0.95,
        evidence_refs=("span_g1",),
        valid_from_ns=0,
        valid_until_ns=10 * _NS,
        known_at_ns=10 * _NS,
        status="active",
        epoch=1,
    )
    active_alice = ClaimView(
        claim_id="clm_alice",
        kind="identity_binding",
        subject_id="person:alice",
        predicate="face_observed",
        object_value={"entity_id": "person:alice"},
        plugin_id="sensemem.builtin.face",
        plugin_version="1.0.0",
        confidence=0.92,
        evidence_refs=("span_g2",),
        valid_from_ns=10 * _NS,
        valid_until_ns=20 * _NS,
        known_at_ns=20 * _NS,
        status="active",
        epoch=1,
    )
    active_bob = ClaimView(
        claim_id="clm_bob",
        kind="identity_binding",
        subject_id="person:bob",
        predicate="voice_observed",
        object_value={"entity_id": "person:bob"},
        plugin_id="sensemem.builtin.voiceprint",
        plugin_version="1.0.0",
        confidence=0.88,
        evidence_refs=("span_g2",),
        valid_from_ns=10 * _NS,
        valid_until_ns=20 * _NS,
        known_at_ns=20 * _NS,
        status="active",
        epoch=1,
    )
    revoked_mallory = ClaimView(
        claim_id="clm_mallory",
        kind="identity_binding",
        subject_id="person:mallory",
        predicate="face_observed",
        object_value={"entity_id": "person:mallory"},
        plugin_id="bad_face",
        plugin_version="0.1",
        confidence=0.99,
        evidence_refs=("span_g2",),
        valid_from_ns=10 * _NS,
        valid_until_ns=20 * _NS,
        known_at_ns=20 * _NS,
        status="plugin_revoked",
        epoch=2,
    )
    pin2 = PluginInput(
        span_id="span_g2",
        mono_window_ns=(10 * _NS, 20 * _NS),
        wall_window_ns=(10 * _NS, 20 * _NS),
        channel_slices={"gps.fix": gps_subway, "imu.accel_gyro": imu_walk},
        existing_claims=(prior_home_place, active_alice, active_bob, revoked_mallory),
    )
    out2 = validate_plugin_output(grounding_rt.process("seal_time", pin2), pin2)
    by_pred2 = {c.predicate: c for c in out2.claims}
    assert set(by_pred2) == {"Place", "Trajectory", "Activity", "CoPresence"}
    assert isinstance(by_pred2["Place"].object_value, Mapping)
    assert by_pred2["Place"].object_value["place"] == "subway"
    assert isinstance(by_pred2["Trajectory"].object_value, Mapping)
    assert by_pred2["Trajectory"].object_value["from"] == "home"
    assert by_pred2["Trajectory"].object_value["to"] == "subway"
    assert isinstance(by_pred2["Activity"].object_value, Mapping)
    assert by_pred2["Activity"].object_value["activity"] == "walking"
    assert isinstance(by_pred2["CoPresence"].object_value, Mapping)
    assert by_pred2["CoPresence"].object_value["entities"] == ("person:alice", "person:bob")
    assert set(by_pred2["CoPresence"].depends_on) == {"clm_alice", "clm_bob"}

    # Span 3: intra-span trajectory subway -> cafe + stairs activity
    gps_intra = _pack_slice(
        channel_id="gps.fix",
        media_type="sensor/gps",
        arr=np.array([[37.7810, -122.4110, 5.0], [37.7890, -122.4010, 5.0]], dtype=np.float32),
        mono_start_ns=20 * _NS,
        mono_end_ns=30 * _NS,
    )
    imu_stairs = _pack_slice(
        channel_id="imu.accel_gyro",
        media_type="sensor/imu",
        arr=_synth_imu("stairs"),
        mono_start_ns=20 * _NS,
        mono_end_ns=30 * _NS,
    )
    pin3 = PluginInput(
        span_id="span_g3",
        mono_window_ns=(20 * _NS, 30 * _NS),
        wall_window_ns=(20 * _NS, 30 * _NS),
        channel_slices={"gps.fix": gps_intra, "imu.accel_gyro": imu_stairs},
    )
    out3 = validate_plugin_output(
        GroundingPlugin(gazetteer=_GAZETTEER).process("seal_time", pin3), pin3
    )
    by_pred3 = {c.predicate: c for c in out3.claims}
    assert isinstance(by_pred3["Trajectory"].object_value, Mapping)
    assert by_pred3["Trajectory"].object_value["from"] == "subway"
    assert by_pred3["Trajectory"].object_value["to"] == "cafe"
    assert isinstance(by_pred3["Activity"].object_value, Mapping)
    assert by_pred3["Activity"].object_value["activity"] == "stairs"


def test_grounding_plugin_putting_down_and_shake_rejection() -> None:
    grounding = GroundingPlugin(emit_derived_view=False)
    pin_put = PluginInput(
        span_id="span_put",
        mono_window_ns=(0, 4 * _NS),
        wall_window_ns=(0, 4 * _NS),
        channel_slices={
            "imu.accel_gyro": _pack_slice(
                channel_id="imu.accel_gyro",
                media_type="sensor/imu",
                arr=_synth_imu("putting_down"),
                mono_start_ns=0,
                mono_end_ns=4 * _NS,
            )
        },
    )
    out_put = validate_plugin_output(grounding.process("seal_time", pin_put), pin_put)
    assert len(out_put.claims) == 1
    assert isinstance(out_put.claims[0].object_value, Mapping)
    assert out_put.claims[0].object_value["activity"] == "putting_down"
    assert out_put.derived_views == ()

    pin_shake = PluginInput(
        span_id="span_shake",
        mono_window_ns=(0, 4 * _NS),
        wall_window_ns=(0, 4 * _NS),
        channel_slices={
            "imu.accel_gyro": _pack_slice(
                channel_id="imu.accel_gyro",
                media_type="sensor/imu",
                arr=_synth_imu("shake"),
                mono_start_ns=0,
                mono_end_ns=4 * _NS,
            )
        },
    )
    out_shake = validate_plugin_output(grounding.process("seal_time", pin_shake), pin_shake)
    assert out_shake.is_empty


def test_builtin_plugins_empty_inputs_and_validation_errors() -> None:
    empty_pin = PluginInput(
        span_id="span_empty",
        mono_window_ns=(0, 5 * _NS),
        wall_window_ns=(0, 5 * _NS),
        channel_slices={},
    )
    for plugin in default_builtin_plugins(
        face_gallery={"person:alice": [1.0, 0.0]},
        voice_gallery_f0={"person:alice": 220.0},
        gazetteer=_GAZETTEER,
    ):
        if not isinstance(plugin, OmniPlugin):
            continue
        out = validate_plugin_output(plugin.process("seal_time", empty_pin), empty_pin)
        assert out.is_empty

    single_claim = ClaimView(
        claim_id="clm_only_alice",
        kind="identity_binding",
        subject_id="person:alice",
        predicate="face_observed",
        object_value={"entity_id": "person:alice"},
        plugin_id="sensemem.builtin.face",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("span_single",),
        valid_from_ns=0,
        valid_until_ns=5 * _NS,
        known_at_ns=5 * _NS,
        status="active",
        epoch=1,
    )
    out_of_window = ClaimView(
        claim_id="clm_old_bob",
        kind="identity_binding",
        subject_id="person:bob",
        predicate="voice_observed",
        object_value={"entity_id": "person:bob"},
        plugin_id="sensemem.builtin.voiceprint",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("span_old",),
        valid_from_ns=20 * _NS,
        valid_until_ns=30 * _NS,
        known_at_ns=30 * _NS,
        status="active",
        epoch=1,
    )
    pin_single = PluginInput(
        span_id="span_single",
        mono_window_ns=(0, 5 * _NS),
        wall_window_ns=(0, 5 * _NS),
        channel_slices={},
        existing_claims=(single_claim, out_of_window),
    )
    assert GroundingPlugin().process("seal_time", pin_single).is_empty

    with pytest.raises(ValidationError):
        VoiceprintPlugin(voice_gallery_f0={"person:bad": -10.0})
    with pytest.raises(ValidationError):
        ASRPlugin(default_confidence=1.5)
    with pytest.raises(ValidationError):
        OCRPlugin(min_confidence=-0.1)
    with pytest.raises(ValidationError):
        GroundingPlugin(gazetteer={"bad": (95.0, 0.0)})


def _check_builtin_import(
    path: Path, mod: str, allowed_sensemem: set[str], *, is_from: bool, node: ast.AST
) -> None:
    top = mod.split(".", 1)[0]
    if path.name != "policies.py":
        assert not mod.startswith("sensemem.kernel"), (path, mod)
    assert not mod.startswith("sensemem.infrastructure"), (path, mod)
    if is_from and mod == "typing" and isinstance(node, ast.ImportFrom):
        imported = {alias.name for alias in node.names}
        assert "Any" not in imported, (path, imported)
    if top == "sensemem":
        if path.name != "policies.py":
            assert mod in allowed_sensemem, (path, mod)
    else:
        assert top in sys.stdlib_module_names or top == "numpy", (path, mod)


def test_builtin_plugins_zero_kernel_or_store_imports_ast() -> None:
    allowed_sensemem = {
        "sensemem.plugin_abi",
        "sensemem.exceptions",
        "sensemem.content",
        "sensemem.types",
        "sensemem.models.base",
        "sensemem.builtin_plugins",
        "sensemem.builtin_plugins.agentic_identity",
        "sensemem.builtin_plugins.asr",
        "sensemem.builtin_plugins.doa",
        "sensemem.builtin_plugins.face",
        "sensemem.builtin_plugins.grounding",
        "sensemem.builtin_plugins.mcp_adapter",
        "sensemem.builtin_plugins.ocr",
        "sensemem.builtin_plugins.policies",
        "sensemem.builtin_plugins.visual_surprise",
        "sensemem.builtin_plugins.voiceprint",
    }
    py_files = sorted(_BUILTIN_DIR.glob("*.py"))
    assert len(py_files) == 11
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _check_builtin_import(
                        path, alias.name, allowed_sensemem, is_from=False, node=node
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                _check_builtin_import(path, node.module, allowed_sensemem, is_from=True, node=node)


@dataclass(frozen=True, slots=True)
class _FakeFaceEmbedding:
    face_label: str
    values: tuple[float, ...]
    bounding_box: tuple[float, float, float, float]
    mouth_activity: float | None = None
    track_id: str | None = None


@dataclass(frozen=True, slots=True)
class _FakeFaceAnalysis:
    faces: tuple[_FakeFaceEmbedding, ...]


class _FakeFaceBackend:
    face_capabilities = frozenset({"image"})
    face_model = "fake-sface"
    face_space = "fake-face-space-v1"
    face_analysis_space = "fake-face-analysis-v1"

    def analyze(self, assets: Sequence[object]) -> tuple[_FakeFaceAnalysis, ...]:
        del assets
        return (
            _FakeFaceAnalysis(
                faces=(
                    _FakeFaceEmbedding(
                        face_label="track_0",
                        values=(1.0, 0.0, 0.0, 0.0),
                        bounding_box=(0.1, 0.2, 0.4, 0.6),
                        mouth_activity=0.84,
                        track_id="track_0",
                    ),
                )
            ),
        )

    def close(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _FakeSpeechTurn:
    start_ms: int
    end_ms: int
    text: str
    speaker_label: str | None = None


@dataclass(frozen=True, slots=True)
class _FakeSpeakerEmbedding:
    speaker_label: str
    values: tuple[float, ...]
    f0_hz: float | None = None


@dataclass(frozen=True, slots=True)
class _FakeSpeechAnalysis:
    turns: tuple[_FakeSpeechTurn, ...]
    speakers: tuple[_FakeSpeakerEmbedding, ...]


class _FakeSpeechBackend:
    transcription_capabilities = frozenset({"audio"})
    transcription_model = "fake-funasr"
    transcription_space = "fake-speech-space-v1"

    def analyze(self, assets: Sequence[object]) -> tuple[_FakeSpeechAnalysis, ...]:
        del assets
        return (
            _FakeSpeechAnalysis(
                turns=(
                    _FakeSpeechTurn(
                        start_ms=100, end_ms=1400, text="Hello world", speaker_label="spk_1"
                    ),
                ),
                speakers=(
                    _FakeSpeakerEmbedding(
                        speaker_label="spk_1",
                        values=(0.0, 1.0, 0.0, 0.0),
                        f0_hz=185.0,
                    ),
                ),
            ),
        )

    def close(self) -> None:
        return None


class _FakeTranscriptionBackend:
    transcription_capabilities = frozenset({"audio"})
    transcription_model = "fake-whisper"
    transcription_space = "fake-tx-space-v1"

    def transcribe(self, assets: Sequence[object]) -> tuple[str, ...]:
        del assets
        return ("Meet at the cafe at noon.",)

    def close(self) -> None:
        return None


def test_builtin_exports_and_structural_backend_adapters() -> None:
    from sensemem.builtin_plugins.agentic_identity import AgenticIdentityPlugin

    identity = AgenticIdentityPlugin()
    assert isinstance(VisualSurprisePlugin(), OmniPlugin)
    mcp_adapter = MCPPluginAdapter(
        manifest=PluginManifest(
            plugin_id="test.mcp.adapter",
            version="1.0.0",
            capabilities=frozenset({"test.mcp"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"idle_backfill", "lazy_read_time"}),
        ),
        call_fn=lambda args: {"ok": True, "span_id": args["span_id"]},
    )
    assert isinstance(mcp_adapter, OmniPlugin)
    assert identity.manifest.role == "agent_tool"
    assert identity.manifest.capabilities == frozenset({"identity.agentic_binding"})
    identity_rt = pickle.loads(pickle.dumps(identity))
    assert identity_rt.manifest == identity.manifest

    pin = PluginInput(
        span_id="span_adapters",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={
            "cam0": ChannelSlice(
                channel_id="cam0",
                media_type="image/jpeg",
                mono_start_ns=0,
                mono_end_ns=2 * _NS,
                wall_start_ns=0,
                wall_end_ns=2 * _NS,
                blob_ids=("blob_img",),
            ),
            "mic0": ChannelSlice(
                channel_id="mic0",
                media_type="audio/wav",
                mono_start_ns=0,
                mono_end_ns=2 * _NS,
                wall_start_ns=0,
                wall_end_ns=2 * _NS,
                blob_ids=("blob_wav",),
            ),
        },
    )

    face_plugin = FacePlugin(
        gallery={"person:alice": [1.0, 0.0, 0.0, 0.0]},
        backend=_FakeFaceBackend(),
    )
    assert face_plugin.manifest.embedding_space_id == "fake-face-space-v1"
    face_out = validate_plugin_output(face_plugin.process("seal_time", pin), pin)
    assert len(face_out.claims) == 1
    assert face_out.claims[0].subject_id == "person:alice"
    assert face_out.claims[0].predicate == "face_observed"
    assert isinstance(face_out.claims[0].object_value, Mapping)
    assert face_out.claims[0].object_value["mouth_activity"] == pytest.approx(0.84)
    assert face_out.claims[0].object_value["bbox"] == (0.1, 0.2, 0.4, 0.6)

    speech_backend = _FakeSpeechBackend()
    vp_plugin = VoiceprintPlugin(
        embedding_gallery={"voice:spk_a": [0.0, 1.0, 0.0, 0.0]},
        backend=speech_backend,
    )
    assert vp_plugin.manifest.embedding_space_id == "fake-speech-space-v1"
    vp_out = validate_plugin_output(vp_plugin.process("seal_time", pin), pin)
    assert len(vp_out.claims) == 1
    assert vp_out.claims[0].subject_id == "voice:spk_a"
    assert vp_out.claims[0].predicate == "voice_observed"
    assert isinstance(vp_out.claims[0].object_value, Mapping)
    assert vp_out.claims[0].object_value["f0_hz"] == pytest.approx(185.0)

    asr_speech = ASRPlugin(backend=speech_backend)
    asr_speech_out = validate_plugin_output(asr_speech.process("seal_time", pin), pin)
    assert len(asr_speech_out.claims) == 1
    assert isinstance(asr_speech_out.claims[0].object_value, Mapping)
    assert asr_speech_out.claims[0].object_value["text"] == "Hello world"

    asr_tx = ASRPlugin(transcriber=_FakeTranscriptionBackend())
    asr_tx_out = validate_plugin_output(asr_tx.process("seal_time", pin), pin)
    assert len(asr_tx_out.claims) == 1
    assert isinstance(asr_tx_out.claims[0].object_value, Mapping)
    assert asr_tx_out.claims[0].object_value["text"] == "Meet at the cafe at noon."


def _obs_claim(
    *,
    claim_id: str,
    subject_id: str,
    predicate: str,
    span_id: str,
    mouth_activity: float | None = None,
    confidence: float = 0.9,
) -> ClaimView:
    obj: dict[str, object] = {"entity_id": subject_id}
    if mouth_activity is not None:
        obj["mouth_activity"] = mouth_activity
    return ClaimView(
        claim_id=claim_id,
        kind="identity_binding",
        subject_id=subject_id,
        predicate=predicate,
        object_value=obj,
        plugin_id="sensemem.builtin.face" if "face" in predicate else "sensemem.builtin.voiceprint",
        plugin_version="1.0.0",
        confidence=confidence,
        evidence_refs=(f"{span_id}:cam0", span_id),
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
        known_at_ns=2 * _NS,
        status="active",
        epoch=1,
    )


def test_grounding_plugin_100hz_imu_and_stateless_out_of_order_trajectory() -> None:
    grounding = GroundingPlugin(gazetteer=_GAZETTEER, radius_m=200.0)

    # 100Hz IMU walking at 1.85Hz step frequency (duration 4.0s -> 400 samples)
    imu_100hz_arr = _synth_imu("walking", duration_s=4.0, sr=100.0)
    imu_100hz_slice = _pack_slice(
        channel_id="imu.accel_gyro",
        media_type="sensor/imu",
        arr=imu_100hz_arr,
        mono_start_ns=0,
        mono_end_ns=4 * _NS - 10_000_000,
    )
    pin_100hz = PluginInput(
        span_id="span_100hz",
        mono_window_ns=(0, 4 * _NS),
        wall_window_ns=(0, 4 * _NS),
        channel_slices={"imu.accel_gyro": imu_100hz_slice},
    )
    out_100hz = validate_plugin_output(grounding.process("seal_time", pin_100hz), pin_100hz)
    assert len(out_100hz.claims) == 1
    act = out_100hz.claims[0]
    assert act.predicate == "Activity"
    assert isinstance(act.object_value, Mapping)
    assert act.object_value["activity"] == "walking"
    assert act.object_value["sample_rate_hz"] == pytest.approx(100.0, abs=0.5)
    assert act.object_value["step_hz"] == pytest.approx(1.85, abs=0.3)

    # Rollup-provided sample_rate_hz overrides wall_ns spacing when explicitly supplied
    imu_rollup_slice = _pack_slice(
        channel_id="imu.accel_gyro",
        media_type="sensor/imu",
        arr=imu_100hz_arr,
        mono_start_ns=0,
        mono_end_ns=20 * _NS,
        rollup={"summary": {"sample_rate_hz": 100.0}},
    )
    pin_rollup_sr = PluginInput(
        span_id="span_rollup_sr",
        mono_window_ns=(0, 20 * _NS),
        wall_window_ns=(0, 20 * _NS),
        channel_slices={"imu.accel_gyro": imu_rollup_slice},
    )
    out_rollup_sr = validate_plugin_output(
        grounding.process("seal_time", pin_rollup_sr), pin_rollup_sr
    )
    assert isinstance(out_rollup_sr.claims[0].object_value, Mapping)
    assert out_rollup_sr.claims[0].object_value["sample_rate_hz"] == pytest.approx(100.0)
    assert out_rollup_sr.claims[0].object_value["step_hz"] == pytest.approx(1.85, abs=0.3)

    # Stateless out-of-order backfill: span_g2 (10s..20s, subway) backfilled AFTER span_g3 (20s..30s, cafe)
    # and span_g1 (0..10s, home) must resolve Trajectory home -> subway regardless of existing_claims order.
    place_home = ClaimView(
        claim_id="clm_home",
        kind="context_primitive",
        subject_id="span_g1",
        predicate="Place",
        object_value={"place": "home"},
        plugin_id="sensemem.builtin.grounding",
        plugin_version="1.0.0",
        confidence=0.95,
        evidence_refs=("span_g1",),
        valid_from_ns=0,
        valid_until_ns=10 * _NS,
        known_at_ns=10 * _NS,
        status="active",
        epoch=1,
    )
    place_cafe_future = ClaimView(
        claim_id="clm_cafe",
        kind="context_primitive",
        subject_id="span_g3",
        predicate="Place",
        object_value={"place": "cafe"},
        plugin_id="sensemem.builtin.grounding",
        plugin_version="1.0.0",
        confidence=0.95,
        evidence_refs=("span_g3",),
        valid_from_ns=20 * _NS,
        valid_until_ns=30 * _NS,
        known_at_ns=5 * _NS,
        status="active",
        epoch=1,
    )
    gps_subway = _pack_slice(
        channel_id="gps.fix",
        media_type="sensor/gps",
        arr=np.array([[37.7810, -122.4110, 4.0]], dtype=np.float32),
        mono_start_ns=10 * _NS,
        mono_end_ns=20 * _NS,
    )
    pin_ooo = PluginInput(
        span_id="span_g2",
        mono_window_ns=(10 * _NS, 20 * _NS),
        wall_window_ns=(10 * _NS, 20 * _NS),
        channel_slices={"gps.fix": gps_subway},
        # Future span placed after home in list order; must be ignored because valid_from_ns > 10s
        existing_claims=(place_home, place_cafe_future),
    )
    grounding_proc = pickle.loads(
        pickle.dumps(GroundingPlugin(gazetteer=_GAZETTEER, isolation="process"))
    )
    out_ooo = validate_plugin_output(grounding_proc.process("idle_backfill", pin_ooo), pin_ooo)
    by_pred = {c.predicate: c for c in out_ooo.claims}
    assert isinstance(by_pred["Trajectory"].object_value, Mapping)
    assert by_pred["Trajectory"].object_value["from"] == "home"
    assert by_pred["Trajectory"].object_value["to"] == "subway"
    assert by_pred["Trajectory"].depends_on == ("clm_home",)


def _transcript_claim(
    *,
    claim_id: str,
    span_id: str,
    text: str,
    valid_from_ns: int,
    valid_until_ns: int,
    confidence: float = 0.88,
) -> ClaimView:
    return ClaimView(
        claim_id=claim_id,
        kind="observation",
        subject_id=span_id,
        predicate="speech_transcript",
        object_value={"text": text, "start_ms": 0, "end_ms": 1000, "segment_index": 0},
        plugin_id="sensemem.builtin.asr",
        plugin_version="1.0.0",
        confidence=confidence,
        evidence_refs=(f"{span_id}:mic0", span_id),
        valid_from_ns=valid_from_ns,
        valid_until_ns=valid_until_ns,
        known_at_ns=valid_until_ns,
        status="active",
        epoch=1,
    )


def test_default_builtin_plugins_forwarding_transcriber_and_face_analyzer() -> None:
    speech_backend = _FakeSpeechBackend()
    face_backend = _FakeFaceBackend()
    plugins = default_builtin_plugins(
        face_gallery={"person:alice": [1.0, 0.0, 0.0, 0.0]},
        voice_embedding_gallery={"voice:spk_a": [0.0, 1.0, 0.0, 0.0]},
        transcriber=speech_backend,
        face_analyzer=face_backend,
    )
    assert len(plugins) == 8
    by_id = {p.manifest.plugin_id: p for p in plugins}
    assert by_id["sensemem.builtin.face"].manifest.embedding_space_id == "fake-face-space-v1"
    assert (
        by_id["sensemem.builtin.voiceprint"].manifest.embedding_space_id == "fake-speech-space-v1"
    )

    pin = PluginInput(
        span_id="span_fwd",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={
            "cam0": ChannelSlice(
                channel_id="cam0",
                media_type="image/jpeg",
                mono_start_ns=0,
                mono_end_ns=2 * _NS,
                wall_start_ns=0,
                wall_end_ns=2 * _NS,
                blob_ids=("blob_cam",),
            ),
            "mic0": ChannelSlice(
                channel_id="mic0",
                media_type="audio/wav",
                mono_start_ns=0,
                mono_end_ns=2 * _NS,
                wall_start_ns=0,
                wall_end_ns=2 * _NS,
                blob_ids=("blob_mic",),
            ),
        },
    )
    face_p = by_id["sensemem.builtin.face"]
    vp_p = by_id["sensemem.builtin.voiceprint"]
    asr_p = by_id["sensemem.builtin.asr"]
    assert isinstance(face_p, OmniPlugin)
    assert isinstance(vp_p, OmniPlugin)
    assert isinstance(asr_p, OmniPlugin)
    face_out = validate_plugin_output(face_p.process("seal_time", pin), pin)
    vp_out = validate_plugin_output(vp_p.process("seal_time", pin), pin)
    asr_out = validate_plugin_output(asr_p.process("seal_time", pin), pin)
    assert face_out.claims[0].subject_id == "person:alice"
    assert vp_out.claims[0].subject_id == "voice:spk_a"
    assert isinstance(asr_out.claims[0].object_value, Mapping)
    assert asr_out.claims[0].object_value["text"] == "Hello world"

    # Callable transcriber + detector forwarding also works cleanly.
    plugins_fn = default_builtin_plugins(
        transcriber=_top_level_transcriber,
        face_analyzer=_top_level_face_detector,
    )
    by_id_fn = {p.manifest.plugin_id: p for p in plugins_fn}
    asr_fn_p = by_id_fn["sensemem.builtin.asr"]
    assert isinstance(asr_fn_p, OmniPlugin)
    asr_fn_out = validate_plugin_output(asr_fn_p.process("seal_time", pin), pin)
    assert len(asr_fn_out.claims) == 2

    with pytest.raises(ValidationError):
        default_builtin_plugins(transcriber=12345)
    with pytest.raises(ValidationError):
        default_builtin_plugins(face_analyzer=12345)


def test_mcp_capability_discovery_and_claimgraph_persistence_with_drift() -> None:
    schema_v1 = {
        "type": "object",
        "properties": {"event_id": {"type": "string"}, "stage": {"type": "string"}},
        "required": ["event_id", "stage"],
    }
    schema_v2 = {
        "type": "object",
        "properties": {"record_id": {"type": "string"}, "phase": {"type": "string"}},
        "required": ["record_id", "phase"],
    }

    active_mode = {"v": 1}

    def lidar_tool(args: Mapping[str, object]) -> Mapping[str, object]:
        if active_mode["v"] == 1:
            if "event_id" not in args or "stage" not in args:
                raise ValueError("v1 expects event_id and stage")
            return {"lidar_event": args["event_id"], "stage": args["stage"]}
        if "record_id" not in args or "phase" not in args:
            raise ValueError("v2 expects record_id and phase")
        return {"lidar_record": args["record_id"], "phase": args["phase"]}

    def lidar_repair(payload: Mapping[str, object], _err: str) -> Mapping[str, object]:
        if active_mode["v"] == 1:
            return {"event_id": payload["span_id"], "stage": payload["tier"]}
        return {"record_id": payload["span_id"], "phase": payload["tier"]}

    descriptor = MCPToolDescriptor(
        tool_id="ext.mcp.lidar",
        accepted_media_types=frozenset({"application/x-lidar"}),
        capabilities=frozenset({"perception.lidar"}),
        input_schema=schema_v1,
        call_fn=lidar_tool,
        repair_fn=lidar_repair,
    )
    assert descriptor.schema_hash

    discovery = MCPCapabilityDiscovery([descriptor])
    existing = [p for p in default_builtin_plugins() if isinstance(p, OmniPlugin)]
    # Grounding/Identity have '*/*' but must NOT mask uncovered 'application/x-lidar';
    # 'image/jpeg' IS covered by FacePlugin/OCRPlugin.
    assert discovery.discover_for_media_types(["image/jpeg"], existing) == ()
    adapters = discovery.discover_for_media_types(["image/jpeg", "application/x-lidar"], existing)
    assert len(adapters) == 1
    adapter = adapters[0]
    assert adapter.manifest.plugin_id == "ext.mcp.lidar"
    assert adapter.schema_hash == descriptor.schema_hash

    def make_pin(span_id: str, claims: tuple[ClaimView, ...] = ()) -> PluginInput:
        return PluginInput(
            span_id=span_id,
            mono_window_ns=(0, _NS),
            wall_window_ns=(0, _NS),
            channel_slices={
                "lidar0": ChannelSlice(
                    channel_id="lidar0",
                    media_type="application/x-lidar",
                    mono_start_ns=0,
                    mono_end_ns=_NS,
                    wall_start_ns=0,
                    wall_end_ns=_NS,
                )
            },
            existing_claims=claims,
        )

    # First two runs repair and crystallize, emitting a skill_plan claim on the 2nd success.
    p1 = make_pin("span_l1")
    out1 = validate_plugin_output(adapter.process("seal_time", p1), p1)
    assert adapter.crystallized is False
    assert adapter.repair_calls == 1
    assert len(out1.claims) == 1

    p2 = make_pin("span_l2")
    out2 = validate_plugin_output(adapter.process("seal_time", p2), p2)
    assert adapter.crystallized is True
    assert adapter.repair_calls == 2
    skill_draft = next(c for c in out2.claims if c.kind == "skill_plan")
    assert skill_draft.subject_id == "ext.mcp.lidar"
    assert skill_draft.predicate == "crystallized_mapping"
    assert isinstance(skill_draft.object_value, Mapping)
    assert skill_draft.object_value["schema_hash"] == descriptor.schema_hash

    persisted_plan_v1 = ClaimView(
        claim_id="clm_skill_v1",
        kind=skill_draft.kind,
        subject_id=skill_draft.subject_id,
        predicate=skill_draft.predicate,
        object_value=skill_draft.object_value,
        plugin_id=adapter.manifest.plugin_id,
        plugin_version=adapter.manifest.version,
        confidence=skill_draft.confidence,
        evidence_refs=skill_draft.evidence_refs,
        valid_from_ns=skill_draft.valid_from_ns,
        valid_until_ns=skill_draft.valid_until_ns,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )

    # Simulate process restart: fresh adapter with matching schema_hash hydrates with 0 repair calls.
    restarted = MCPCapabilityDiscovery([descriptor]).discover_for_media_types(
        ["application/x-lidar"], ()
    )[0]
    assert restarted.crystallized is False
    p3 = make_pin("span_l3", claims=(persisted_plan_v1,))
    out3 = validate_plugin_output(restarted.process("seal_time", p3), p3)
    assert restarted.crystallized is True
    assert restarted.repair_calls == 0
    assert isinstance(out3.claims[0].object_value, Mapping)
    assert out3.claims[0].object_value["lidar_event"] == "span_l3"

    # Case A schema drift: new schema_hash mismatches persisted v1 plan -> re-repairs & emits v2 plan.
    active_mode["v"] = 2
    descriptor_v2 = MCPToolDescriptor(
        tool_id="ext.mcp.lidar",
        accepted_media_types=frozenset({"application/x-lidar"}),
        capabilities=frozenset({"perception.lidar"}),
        input_schema=schema_v2,
        call_fn=lidar_tool,
        repair_fn=lidar_repair,
    )
    adapter_v2 = MCPCapabilityDiscovery([descriptor_v2]).discover_for_media_types(
        ["application/x-lidar"], ()
    )[0]
    p4 = make_pin("span_l4", claims=(persisted_plan_v1,))
    validate_plugin_output(adapter_v2.process("seal_time", p4), p4)
    assert adapter_v2.crystallized is False
    assert adapter_v2.repair_calls == 1
    p5 = make_pin("span_l5", claims=(persisted_plan_v1,))
    out5 = validate_plugin_output(adapter_v2.process("seal_time", p5), p5)
    assert adapter_v2.crystallized is True
    assert adapter_v2.repair_calls == 2
    skill_v2 = next(c for c in out5.claims if c.kind == "skill_plan")
    assert isinstance(skill_v2.object_value, Mapping)
    assert skill_v2.object_value["schema_hash"] == descriptor_v2.schema_hash

    # Case B schema drift: runtime call fails against hydrated v1 plan (same schema_hash) -> resets & re-repairs.
    drifted_in_place = MCPCapabilityDiscovery([descriptor]).discover_for_media_types(
        ["application/x-lidar"], ()
    )[0]
    p6 = make_pin("span_l6", claims=(persisted_plan_v1,))
    out6 = validate_plugin_output(drifted_in_place.process("seal_time", p6), p6)
    assert drifted_in_place.crystallized is False
    assert drifted_in_place.repair_calls == 1
    assert isinstance(out6.claims[0].object_value, Mapping)
    assert out6.claims[0].object_value["lidar_record"] == "span_l6"
    p7 = make_pin("span_l7", claims=(persisted_plan_v1,))
    out7 = validate_plugin_output(
        drifted_in_place.process("seal_time", p7),
        p7,
        plugin_id=drifted_in_place.manifest.plugin_id,
    )
    assert drifted_in_place.crystallized is True
    assert drifted_in_place.repair_calls == 2
    drifted_skill = next(c for c in out7.claims if c.kind == "skill_plan")
    assert isinstance(drifted_skill.object_value, Mapping)
    assert drifted_skill.object_value["supersedes_claim_ids"] == ("clm_skill_v1",)


def test_mcp_adapter_spoofing_invalidation_and_steady_drift() -> None:
    from sensemem.builtin_plugins.mcp_adapter import compute_schema_hash

    schema = {"type": "object", "properties": {"event": {"type": "string"}}}
    schema_hash = compute_schema_hash(schema)
    manifest = PluginManifest(
        plugin_id="ext.mcp.sensor",
        version="1.0.0",
        capabilities=frozenset({"perception.sensor"}),
        accepted_media_types=frozenset({"application/x-sensor"}),
        trigger_tiers=frozenset({"seal_time"}),
        isolation="thread",
    )

    # 1. Spoofing guard: claim from another plugin_id or mismatched schema_hash when None -> ignored
    spoofed_claim = ClaimView(
        claim_id="clm_spoof",
        kind="skill_plan",
        subject_id="ext.mcp.sensor",
        predicate="crystallized_mapping",
        object_value={
            "schema_hash": "default",
            "bindings": [{"target_path": ["evil"], "source_path": ["span_id"], "literal": None}],
        },
        plugin_id="evil.other.plugin",
        plugin_version="1.0.0",
        confidence=1.0,
        evidence_refs=("sp1",),
        valid_from_ns=0,
        valid_until_ns=None,
        known_at_ns=100,
        status="active",
        epoch=1,
    )
    wrong_hash_claim = ClaimView(
        claim_id="clm_wrong_hash",
        kind="skill_plan",
        subject_id="ext.mcp.sensor",
        predicate="crystallized_mapping",
        object_value={
            "schema_hash": "non_default_hash",
            "bindings": [{"target_path": ["wrong"], "source_path": ["span_id"], "literal": None}],
        },
        plugin_id="ext.mcp.sensor",
        plugin_version="1.0.0",
        confidence=1.0,
        evidence_refs=("sp1",),
        valid_from_ns=0,
        valid_until_ns=None,
        known_at_ns=200,
        status="active",
        epoch=1,
    )
    seen_calls: list[dict[str, object]] = []

    def _record_call(args: Mapping[str, object]) -> Mapping[str, object]:
        seen_calls.append(dict(args))
        return {"ok": True}

    adapter_no_hash = MCPPluginAdapter(manifest, _record_call)
    pin_spoof = PluginInput(
        span_id="sp_spoof",
        mono_window_ns=(100, 200),
        wall_window_ns=(100, 200),
        channel_slices={},
        existing_claims=(spoofed_claim, wrong_hash_claim),
    )
    adapter_no_hash.process("seal_time", pin_spoof)
    assert adapter_no_hash.crystallized is False
    assert "evil" not in seen_calls[0] and "wrong" not in seen_calls[0]

    # Matching plugin_id + schema_hash=='default' hydrates cleanly; invalidation clears & blocks re-hydration
    valid_default_claim = ClaimView(
        claim_id="clm_valid_default",
        kind="skill_plan",
        subject_id="ext.mcp.sensor",
        predicate="crystallized_mapping",
        object_value={
            "schema_hash": "default",
            "bindings": [{"target_path": ["id"], "source_path": ["span_id"], "literal": None}],
        },
        plugin_id="ext.mcp.sensor",
        plugin_version="1.0.0",
        confidence=1.0,
        evidence_refs=("sp1",),
        valid_from_ns=0,
        valid_until_ns=None,
        known_at_ns=300,
        status="active",
        epoch=1,
    )
    pin_valid_default = PluginInput(
        span_id="sp_ok_def",
        mono_window_ns=(100, 200),
        wall_window_ns=(100, 200),
        channel_slices={},
        existing_claims=(valid_default_claim,),
    )
    adapter_no_hash.process("seal_time", pin_valid_default)
    assert adapter_no_hash.crystallized is True
    assert seen_calls[-1] == {"id": "sp_ok_def"}
    adapter_no_hash.invalidate_cached_plan()
    assert adapter_no_hash.crystallized is False
    adapter_no_hash.process("seal_time", pin_valid_default)
    assert adapter_no_hash.crystallized is False

    # 2. Steady-state in-place drift after successful hydrated call (no 2-failure loop!)
    drift_mode = {"v": 1}

    def drift_tool(args: Mapping[str, object]) -> Mapping[str, object]:
        if drift_mode["v"] == 1:
            if "old_key" not in args:
                raise ValueError("v1 needs old_key")
            return {"res": args["old_key"]}
        if "new_key" not in args:
            raise ValueError("v2 needs new_key")
        return {"res": args["new_key"]}

    def drift_repair(canonical: Mapping[str, object], _err: str) -> Mapping[str, object]:
        if drift_mode["v"] == 1:
            return {"old_key": canonical["span_id"]}
        return {"new_key": canonical["span_id"]}

    v1_plan_claim = ClaimView(
        claim_id="clm_hydrated_v1",
        kind="skill_plan",
        subject_id="ext.mcp.sensor",
        predicate="crystallized_mapping",
        object_value={
            "schema_hash": schema_hash,
            "bindings": [{"target_path": ["old_key"], "source_path": ["span_id"], "literal": None}],
        },
        plugin_id="ext.mcp.sensor",
        plugin_version="1.0.0",
        confidence=1.0,
        evidence_refs=("sp0",),
        valid_from_ns=0,
        valid_until_ns=None,
        known_at_ns=10,
        status="active",
        epoch=1,
    )
    steady_adapter = MCPPluginAdapter(
        manifest, drift_tool, repair_fn=drift_repair, input_schema=schema
    )
    p_s1 = PluginInput(
        span_id="sp_s1",
        mono_window_ns=(10, 20),
        wall_window_ns=(10, 20),
        channel_slices={},
        existing_claims=(v1_plan_claim,),
    )
    steady_adapter.process("seal_time", p_s1)
    assert steady_adapter.crystallized is True
    assert steady_adapter.repair_calls == 0

    drift_mode["v"] = 2
    p_s2 = PluginInput(
        span_id="sp_s2",
        mono_window_ns=(20, 30),
        wall_window_ns=(20, 30),
        channel_slices={},
        existing_claims=(v1_plan_claim,),
    )
    out_s2 = validate_plugin_output(
        steady_adapter.process("seal_time", p_s2),
        p_s2,
        plugin_id=steady_adapter.manifest.plugin_id,
    )
    assert steady_adapter.crystallized is False
    assert steady_adapter.repair_calls == 1
    assert out_s2.claims[0].object_value == {"res": "sp_s2"}

    p_s3 = PluginInput(
        span_id="sp_s3",
        mono_window_ns=(30, 40),
        wall_window_ns=(30, 40),
        channel_slices={},
        existing_claims=(v1_plan_claim,),
    )
    out_s3 = validate_plugin_output(
        steady_adapter.process("seal_time", p_s3),
        p_s3,
        plugin_id=steady_adapter.manifest.plugin_id,
    )
    assert steady_adapter.crystallized is True
    assert steady_adapter.repair_calls == 2
    skill_s3 = next(c for c in out_s3.claims if c.kind == "skill_plan")
    assert isinstance(skill_s3.object_value, Mapping)
    assert skill_s3.object_value["supersedes_claim_ids"] == ("clm_hydrated_v1",)


def test_mcp_adapter_path_generalization_and_protocol_introspection() -> None:
    import asyncio
    from types import SimpleNamespace

    manifest = PluginManifest(
        plugin_id="ext.mcp.sensor",
        version="1.0.0",
        capabilities=frozenset({"perception.sensor"}),
        accepted_media_types=frozenset({"application/x-sensor"}),
        trigger_tiers=frozenset({"seal_time"}),
        isolation="thread",
    )

    learned_args: list[dict[str, object]] = []

    def generalized_tool(args: Mapping[str, object]) -> Mapping[str, object]:
        learned_args.append(dict(args))
        if "start_ns" not in args or "blob0" not in args or "ch_media" not in args:
            raise ValueError("missing fields")
        return {"ok": True}

    def generalized_repair(canonical: Mapping[str, object], _err: str) -> Mapping[str, object]:
        channels = canonical["channels"]
        mono_win = canonical["mono_window_ns"]
        wall_win = canonical["wall_window_ns"]
        assert isinstance(channels, Mapping)
        assert isinstance(mono_win, Sequence)
        assert isinstance(wall_win, Sequence)
        ch = next(iter(channels.values()))
        assert isinstance(ch, Mapping)
        blobs = ch["blob_ids"]
        assert isinstance(blobs, Sequence)
        return {
            "start_ns": mono_win[0],
            "wall_end": wall_win[1],
            "blob0": blobs[0],
            "ch_media": ch["media_type"],
            "mode": "default",
            "flag": 0,
            "empty": "",
        }

    gen_adapter = MCPPluginAdapter(
        manifest, generalized_tool, repair_fn=generalized_repair, crystallize_after=1
    )
    pin_gen1 = PluginInput(
        span_id="sp_gen1",
        mono_window_ns=(1000, 2000),
        wall_window_ns=(3000, 4000),
        channel_slices={
            "chan_a": ChannelSlice(
                channel_id="chan_a",
                media_type="application/x-sensor",
                mono_start_ns=1000,
                mono_end_ns=2000,
                wall_start_ns=3000,
                wall_end_ns=4000,
                blob_ids=("blob_a1",),
            )
        },
        env_bucket="default",
    )
    out_g1 = gen_adapter.process("seal_time", pin_gen1)
    assert gen_adapter.crystallized is True
    skill_g1 = next(c for c in out_g1.claims if c.kind == "skill_plan")
    assert isinstance(skill_g1.object_value, Mapping)
    raw_bindings = skill_g1.object_value["bindings"]
    assert isinstance(raw_bindings, Sequence)
    bindings_by_target: dict[tuple[object, ...], tuple[tuple[object, ...] | None, object]] = {}
    for b in raw_bindings:
        assert isinstance(b, Mapping)
        tp = b["target_path"]
        sp = b["source_path"]
        assert isinstance(tp, Sequence)
        bindings_by_target[tuple(tp)] = (
            tuple(sp) if isinstance(sp, Sequence) else None,
            b["literal"],
        )
    assert bindings_by_target[("start_ns",)] == (("mono_window_ns", "0"), None)
    assert bindings_by_target[("wall_end",)] == (("wall_window_ns", "1"), None)
    assert bindings_by_target[("blob0",)] == (("channels", "*", "blob_ids", "0"), None)
    assert bindings_by_target[("ch_media",)] == (("channels", "*", "media_type"), None)
    assert bindings_by_target[("mode",)] == (None, "default")
    assert bindings_by_target[("flag",)] == (None, 0)
    assert bindings_by_target[("empty",)] == (None, "")

    pin_gen2 = PluginInput(
        span_id="sp_gen2",
        mono_window_ns=(5000, 6000),
        wall_window_ns=(7000, 8000),
        channel_slices={
            "chan_b": ChannelSlice(
                channel_id="chan_b",
                media_type="application/x-sensor",
                mono_start_ns=5000,
                mono_end_ns=6000,
                wall_start_ns=7000,
                wall_end_ns=8000,
                blob_ids=("blob_b9",),
            )
        },
        env_bucket="production",
    )
    gen_adapter.process("seal_time", pin_gen2)
    assert learned_args[-1] == {
        "start_ns": 5000,
        "wall_end": 8000,
        "blob0": "blob_b9",
        "ch_media": "application/x-sensor",
        "mode": "default",
        "flag": 0,
        "empty": "",
    }

    fake_tools = [
        SimpleNamespace(
            name="mcp_thermal",
            description="Process thermal/infrared sensor/thermal frames",
            inputSchema={
                "type": "object",
                "properties": {"span_id": {"type": "string"}},
                "x-sensemem-media-types": ["sensor/thermal"],
            },
        ),
        SimpleNamespace(
            name="mcp_generic",
            description="General helper tool",
            input_schema={"type": "object", "properties": {"span_id": {"type": "string"}}},
        ),
    ]

    class _FakeSession:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(tools=fake_tools)

        async def call_tool(self, name: str, arguments: Mapping[str, object]) -> SimpleNamespace:
            return SimpleNamespace(
                isError=False,
                structuredContent={"tool": name, "span_id": arguments["span_id"]},
                content=[],
            )

    async def _run_session_discovery() -> MCPCapabilityDiscovery:
        return await MCPCapabilityDiscovery.from_client_session(
            _FakeSession(),
            media_types_by_tool={"mcp_generic": ["application/x-custom"]},
        )

    session_discovery = asyncio.run(_run_session_discovery())
    assert {d.tool_id for d in session_discovery.descriptors} == {"mcp_thermal", "mcp_generic"}
    thermal_adapters = session_discovery.discover_for_media_types(["sensor/thermal"], ())
    assert len(thermal_adapters) == 1
    thermal_out = thermal_adapters[0].process(
        "seal_time",
        PluginInput(
            span_id="sp_th1",
            mono_window_ns=(10, 20),
            wall_window_ns=(10, 20),
            channel_slices={},
        ),
    )
    assert thermal_out.claims[0].object_value == {"tool": "mcp_thermal", "span_id": "sp_th1"}


def test_visual_surprise_hot_path_rolling_cache_and_bounds() -> None:
    plugin = VisualSurprisePlugin(max_cached_channels=2)
    assert plugin.manifest.trigger_tiers == frozenset({"hot_path", "seal_time"})

    rng = np.random.default_rng(7)
    base = rng.uniform(0.1, 0.4, size=(16, 16)).astype(np.float32)
    changed = base.copy()
    changed[6:10, 6:10] = np.float32(0.95)
    flicker = (base * 1.4).astype(np.float32)

    def make_single_hot(
        stream_id: str, channel_id: str, mono_ns: int, patch: np.ndarray
    ) -> PluginInput:
        sl = _pack_slice(
            channel_id=channel_id,
            media_type="sensor/patch",
            arr=patch.reshape(1, -1),
            mono_start_ns=mono_ns,
            mono_end_ns=mono_ns,
            rollup={"patch_shape": [16, 16]},
        )
        return PluginInput(
            span_id=f"hot:{stream_id}:{mono_ns}",
            mono_window_ns=(mono_ns, mono_ns),
            wall_window_ns=(mono_ns, mono_ns),
            channel_slices={channel_id: sl},
            env_bucket="hot_path",
        )

    # First single-frame hot_path call seeds cache and emits empty output
    out1 = validate_plugin_output(
        plugin.process("hot_path", make_single_hot("s1", "cam0", 100, base)),
        make_single_hot("s1", "cam0", 100, base),
    )
    assert out1.is_empty

    # Second single-frame hot_path call with localized change computes real surprise > 3.0
    pin2 = make_single_hot("s1", "cam0", 200, changed)
    out2 = validate_plugin_output(plugin.process("hot_path", pin2), pin2)
    assert out2.surprise_signal is not None
    assert out2.surprise_signal > 3.0

    # Global flicker relative to cached frame stays low (< 0.5)
    pin3 = make_single_hot("s1", "cam0", 300, changed)
    plugin.process("hot_path", pin3)
    pin4 = make_single_hot("s1", "cam0", 400, (changed * 1.35).astype(np.float32))
    out4 = validate_plugin_output(plugin.process("hot_path", pin4), pin4)
    assert out4.surprise_signal is not None
    assert out4.surprise_signal < 0.5

    # Separate streams are isolated and LRU-bounded by max_cached_channels=2
    assert plugin.process("hot_path", make_single_hot("s2", "cam0", 100, base)).is_empty
    assert plugin.process("hot_path", make_single_hot("s3", "cam0", 100, flicker)).is_empty
    # ("s1", "cam0") was evicted due to max_cached_channels=2 -> next s1 frame starts fresh
    assert plugin.process("hot_path", make_single_hot("s1", "cam0", 500, changed)).is_empty

    # Pickling roundtrip preserves behavior and starts with clean RLock/cache
    roundtripped = pickle.loads(pickle.dumps(plugin))
    assert roundtripped.manifest == plugin.manifest
    roundtripped.close()
    plugin.close()
