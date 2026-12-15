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
    CrossModalIdentityPlugin,
    FacePlugin,
    GroundingPlugin,
    MCPPluginAdapter,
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
    assert len(plugins) == 5
    by_id = {p.manifest.plugin_id: p for p in plugins}
    assert set(by_id) == {
        "sensemem.builtin.face",
        "sensemem.builtin.voiceprint",
        "sensemem.builtin.asr",
        "sensemem.builtin.ocr",
        "sensemem.builtin.grounding",
    }

    face_m = by_id["sensemem.builtin.face"].manifest
    assert face_m.version == "1.0.0"
    assert face_m.capabilities == frozenset({"identity.face"})
    assert face_m.accepted_media_types == frozenset({"image/*", "video/*"})
    assert face_m.trigger_tiers == frozenset(
        {"hot_path", "seal_time", "idle_backfill", "lazy_read_time"}
    )
    assert face_m.isolation == "thread"
    assert face_m.timeout_ms == 500
    assert face_m.embedding_space_id == "builtin-face-v1"

    voice_m = by_id["sensemem.builtin.voiceprint"].manifest
    assert voice_m.capabilities == frozenset({"identity.voiceprint"})
    assert voice_m.accepted_media_types == frozenset({"audio/*", "video/*"})
    assert voice_m.trigger_tiers == frozenset(
        {"hot_path", "seal_time", "idle_backfill", "lazy_read_time"}
    )
    assert voice_m.isolation == "thread"
    assert voice_m.timeout_ms == 500
    assert voice_m.embedding_space_id == "builtin-voiceprint-v1"

    asr_m = by_id["sensemem.builtin.asr"].manifest
    assert asr_m.capabilities == frozenset({"perception.asr"})
    assert asr_m.accepted_media_types == frozenset({"audio/*", "video/*"})
    assert asr_m.trigger_tiers == frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
    assert asr_m.isolation == "thread"
    assert asr_m.timeout_ms == 3000

    ocr_m = by_id["sensemem.builtin.ocr"].manifest
    assert ocr_m.capabilities == frozenset({"perception.ocr"})
    assert ocr_m.accepted_media_types == frozenset({"image/*", "video/*"})
    assert ocr_m.trigger_tiers == frozenset({"idle_backfill", "lazy_read_time"})
    assert ocr_m.isolation == "thread"
    assert ocr_m.timeout_ms == 2000

    ground_m = by_id["sensemem.builtin.grounding"].manifest
    assert ground_m.capabilities == frozenset(
        {"context.place", "context.activity", "context.grounding"}
    )
    assert ground_m.accepted_media_types == frozenset(
        {"sensor/imu", "sensor/gps", "image/*", "*/*"}
    )
    assert ground_m.trigger_tiers == frozenset(
        {"boundary", "seal_time", "idle_backfill", "lazy_read_time"}
    )
    assert ground_m.isolation == "inline"
    assert ground_m.timeout_ms == 300

    for plugin in plugins:
        assert isinstance(plugin, OmniPlugin)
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
        GroundingPlugin(gazetteer=_GAZETTEER).process("boundary", pin3), pin3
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


def test_builtin_plugins_zero_kernel_or_store_imports_ast() -> None:
    allowed_sensemem = {
        "sensemem.plugin_abi",
        "sensemem.exceptions",
        "sensemem.builtin_plugins",
        "sensemem.builtin_plugins.asr",
        "sensemem.builtin_plugins.face",
        "sensemem.builtin_plugins.grounding",
        "sensemem.builtin_plugins.identity_linker",
        "sensemem.builtin_plugins.mcp_adapter",
        "sensemem.builtin_plugins.ocr",
        "sensemem.builtin_plugins.visual_surprise",
        "sensemem.builtin_plugins.voiceprint",
    }
    py_files = sorted(_BUILTIN_DIR.glob("*.py"))
    assert len(py_files) == 9
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert not alias.name.startswith("sensemem.kernel"), (path, alias.name)
                    assert not alias.name.startswith("sensemem.infrastructure"), (path, alias.name)
                    if top == "sensemem":
                        assert alias.name in allowed_sensemem, (path, alias.name)
                    else:
                        assert top in sys.stdlib_module_names or top == "numpy", (path, alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module is None:
                    continue
                top = node.module.split(".", 1)[0]
                assert not node.module.startswith("sensemem.kernel"), (path, node.module)
                assert not node.module.startswith("sensemem.infrastructure"), (path, node.module)
                if node.module == "typing":
                    imported = {alias.name for alias in node.names}
                    assert "Any" not in imported, (path, imported)
                if top == "sensemem":
                    assert node.module in allowed_sensemem, (path, node.module)
                else:
                    assert top in sys.stdlib_module_names or top == "numpy", (path, node.module)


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
    linker = CrossModalIdentityPlugin()
    assert isinstance(linker, OmniPlugin)
    assert isinstance(VisualSurprisePlugin(), OmniPlugin)
    mcp_adapter = MCPPluginAdapter(
        manifest=linker.manifest,
        call_fn=lambda args: {"ok": True, "span_id": args["span_id"]},
    )
    assert isinstance(mcp_adapter, OmniPlugin)
    assert linker.manifest.plugin_id == "sensemem.builtin.identity_linker"
    assert linker.manifest.capabilities == frozenset({"identity.cross_modal"})
    assert linker.manifest.accepted_media_types == frozenset({"*/*"})
    assert linker.manifest.trigger_tiers == frozenset(
        {"seal_time", "idle_backfill", "lazy_read_time"}
    )
    linker_rt = pickle.loads(pickle.dumps(linker))
    assert linker_rt.manifest == linker.manifest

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


def test_cross_modal_identity_linker_active_speaker_and_candidate_gates() -> None:
    linker = CrossModalIdentityPlugin()

    # 1. Multi-person active speaker gate passes: top_mouth=0.85 >= 0.70, margin=0.70 >= 0.35 -> same_as
    pin_active = PluginInput(
        span_id="span_multi_ok",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_alice",
                subject_id="face:alice",
                predicate="face_observed",
                span_id="span_multi_ok",
                mouth_activity=0.85,
            ),
            _obs_claim(
                claim_id="clm_f_bob",
                subject_id="face:bob",
                predicate="face_observed",
                span_id="span_multi_ok",
                mouth_activity=0.15,
            ),
            _obs_claim(
                claim_id="clm_v_1",
                subject_id="voice:v1",
                predicate="voice_observed",
                span_id="span_multi_ok",
            ),
            # Claim from another span must be ignored
            _obs_claim(
                claim_id="clm_other_span",
                subject_id="face:intruder",
                predicate="face_observed",
                span_id="span_other",
                mouth_activity=0.99,
            ),
        ),
    )
    out_active = validate_plugin_output(linker.process("seal_time", pin_active), pin_active)
    assert len(out_active.claims) == 1
    claim_ok = out_active.claims[0]
    assert claim_ok.kind == "identity_binding"
    assert claim_ok.subject_id == "face:alice"
    assert claim_ok.predicate == "same_as"
    assert isinstance(claim_ok.object_value, Mapping)
    assert claim_ok.object_value["target"] == "voice:v1"
    assert claim_ok.depends_on == ("clm_f_alice", "clm_v_1")

    # 2. Multi-person ambiguous (margin < 0.35): emits non-merging candidate_link / candidate_same_as
    pin_ambig = PluginInput(
        span_id="span_ambig",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f1",
                subject_id="face:p1",
                predicate="face_observed",
                span_id="span_ambig",
                mouth_activity=0.75,
            ),
            _obs_claim(
                claim_id="clm_f2",
                subject_id="face:p2",
                predicate="face_observed",
                span_id="span_ambig",
                mouth_activity=0.50,
            ),
            _obs_claim(
                claim_id="clm_v2",
                subject_id="voice:v2",
                predicate="voice_observed",
                span_id="span_ambig",
            ),
        ),
    )
    out_ambig = validate_plugin_output(linker.process("seal_time", pin_ambig), pin_ambig)
    assert len(out_ambig.claims) == 2
    assert all(
        c.kind == "candidate_link" and c.predicate == "candidate_same_as" for c in out_ambig.claims
    )
    assert {c.depends_on for c in out_ambig.claims} == {
        ("clm_f1", "clm_v2"),
        ("clm_f2", "clm_v2"),
    }

    # 3. Off-screen voice (max_mouth < 0.30 even for single visible face) -> candidate_link
    pin_offscreen = PluginInput(
        span_id="span_off",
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
                rollup={"summary": {"mouth_activity": {"face:silent": 0.12}}},
            )
        },
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_silent",
                subject_id="face:silent",
                predicate="face_observed",
                span_id="span_off",
                mouth_activity=None,
            ),
            _obs_claim(
                claim_id="clm_v_off",
                subject_id="voice:offscreen",
                predicate="voice_observed",
                span_id="span_off",
            ),
        ),
    )
    out_off = validate_plugin_output(linker.process("seal_time", pin_offscreen), pin_offscreen)
    assert len(out_off.claims) == 1
    assert out_off.claims[0].kind == "candidate_link"
    assert out_off.claims[0].predicate == "candidate_same_as"
    assert out_off.claims[0].depends_on == ("clm_f_silent", "clm_v_off")

    # 4. Single clear visible face + voice (no contradicting mouth score) -> same_as
    pin_single = PluginInput(
        span_id="span_single_ok",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_one",
                subject_id="face:one",
                predicate="face_observed",
                span_id="span_single_ok",
                mouth_activity=None,
            ),
            _obs_claim(
                claim_id="clm_v_one",
                subject_id="voice:one",
                predicate="voice_observed",
                span_id="span_single_ok",
            ),
        ),
    )
    out_single = validate_plugin_output(linker.process("seal_time", pin_single), pin_single)
    assert len(out_single.claims) == 1
    assert out_single.claims[0].kind == "identity_binding"
    assert out_single.claims[0].predicate == "same_as"
    assert out_single.claims[0].depends_on == ("clm_f_one", "clm_v_one")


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
