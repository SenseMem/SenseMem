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
    assert len(plugins) == 7
    by_id = {p.manifest.plugin_id: p for p in plugins}
    assert set(by_id) == {
        "sensemem.builtin.face",
        "sensemem.builtin.voiceprint",
        "sensemem.builtin.asr",
        "sensemem.builtin.ocr",
        "sensemem.builtin.grounding",
        "sensemem.builtin.visual_surprise",
        "sensemem.builtin.identity_linker",
    }

    face_m = by_id["sensemem.builtin.face"].manifest
    assert face_m.version == "1.0.0"
    assert face_m.capabilities == frozenset({"identity.face"})
    assert face_m.accepted_media_types == frozenset({"image/*", "video/*"})
    assert face_m.trigger_tiers == frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
    assert face_m.isolation == "thread"
    assert face_m.timeout_ms == 500
    assert face_m.embedding_space_id == "builtin-face-v1"
    assert face_m.depends_on_capabilities == frozenset()
    assert face_m.produces_predicates == frozenset({"face_observed"})

    voice_m = by_id["sensemem.builtin.voiceprint"].manifest
    assert voice_m.capabilities == frozenset({"identity.voiceprint"})
    assert voice_m.accepted_media_types == frozenset({"audio/*", "video/*"})
    assert voice_m.trigger_tiers == frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
    assert voice_m.isolation == "thread"
    assert voice_m.timeout_ms == 500
    assert voice_m.embedding_space_id == "builtin-voiceprint-v1"
    assert voice_m.depends_on_capabilities == frozenset()
    assert voice_m.produces_predicates == frozenset({"voice_observed", "CoPresence"})

    asr_m = by_id["sensemem.builtin.asr"].manifest
    assert asr_m.capabilities == frozenset({"perception.asr"})
    assert asr_m.accepted_media_types == frozenset({"audio/*", "video/*"})
    assert asr_m.trigger_tiers == frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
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
    assert ground_m.depends_on_capabilities == frozenset({"identity.cross_modal"})
    assert ground_m.produces_predicates == frozenset(
        {"Place", "Trajectory", "Activity", "CoPresence"}
    )

    surprise_m = by_id["sensemem.builtin.visual_surprise"].manifest
    assert surprise_m.capabilities == frozenset({"salience.visual_surprise"})
    assert surprise_m.trigger_tiers == frozenset({"hot_path", "seal_time"})
    assert surprise_m.depends_on_capabilities == frozenset()
    assert surprise_m.produces_predicates == frozenset({"surprise_signal"})

    linker_m = by_id["sensemem.builtin.identity_linker"].manifest
    assert linker_m.capabilities == frozenset({"identity.cross_modal"})
    assert linker_m.depends_on_capabilities == frozenset(
        {"identity.face", "identity.voiceprint", "perception.asr"}
    )
    assert linker_m.produces_predicates == frozenset({"same_as", "candidate_same_as", "label"})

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
        "sensemem.builtin_plugins.agentic_identity",
        "sensemem.builtin_plugins.asr",
        "sensemem.builtin_plugins.doa",
        "sensemem.builtin_plugins.face",
        "sensemem.builtin_plugins.grounding",
        "sensemem.builtin_plugins.identity_linker",
        "sensemem.builtin_plugins.mcp_adapter",
        "sensemem.builtin_plugins.ocr",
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

    # 4. Strict single-face gate: missing mouth telemetry -> candidate_same_as by default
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
    assert out_single.claims[0].kind == "candidate_link"
    assert out_single.claims[0].predicate == "candidate_same_as"
    assert isinstance(out_single.claims[0].object_value, Mapping)
    assert out_single.claims[0].object_value["reason"] == "missing_mouth_telemetry"
    assert out_single.claims[0].depends_on == ("clm_f_one", "clm_v_one")

    # 5. Single face with strong mouth_activity >= 0.70 -> same_as (single_face_active_speaker)
    pin_single_active = PluginInput(
        span_id="span_single_active",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_act",
                subject_id="face:act",
                predicate="face_observed",
                span_id="span_single_active",
                mouth_activity=0.82,
            ),
            _obs_claim(
                claim_id="clm_v_act",
                subject_id="voice:act",
                predicate="voice_observed",
                span_id="span_single_active",
            ),
        ),
    )
    out_single_active = validate_plugin_output(
        linker.process("seal_time", pin_single_active), pin_single_active
    )
    assert len(out_single_active.claims) == 1
    assert out_single_active.claims[0].kind == "identity_binding"
    assert out_single_active.claims[0].predicate == "same_as"
    assert isinstance(out_single_active.claims[0].object_value, Mapping)
    assert out_single_active.claims[0].object_value["reason"] == "single_face_active_speaker"

    # 6. Single face with weak mouth_activity in [0.30, 0.70) -> candidate_same_as (weak_mouth_activity)
    pin_single_weak = PluginInput(
        span_id="span_single_weak",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_weak",
                subject_id="face:weak",
                predicate="face_observed",
                span_id="span_single_weak",
                mouth_activity=0.45,
            ),
            _obs_claim(
                claim_id="clm_v_weak",
                subject_id="voice:weak",
                predicate="voice_observed",
                span_id="span_single_weak",
            ),
        ),
    )
    out_single_weak = validate_plugin_output(
        linker.process("seal_time", pin_single_weak), pin_single_weak
    )
    assert len(out_single_weak.claims) == 1
    assert out_single_weak.claims[0].kind == "candidate_link"
    assert out_single_weak.claims[0].predicate == "candidate_same_as"
    assert isinstance(out_single_weak.claims[0].object_value, Mapping)
    assert out_single_weak.claims[0].object_value["reason"] == "weak_mouth_activity"

    # 7. Opting out of strict single-face mouth gate preserves single_face_cooccurrence
    relaxed_linker = CrossModalIdentityPlugin(require_mouth_for_single_face=False)
    out_relaxed = validate_plugin_output(
        relaxed_linker.process("seal_time", pin_single), pin_single
    )
    assert len(out_relaxed.claims) == 1
    assert out_relaxed.claims[0].predicate == "same_as"
    assert isinstance(out_relaxed.claims[0].object_value, Mapping)
    assert out_relaxed.claims[0].object_value["reason"] == "single_face_cooccurrence"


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
    assert len(plugins) == 7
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
    face_out = validate_plugin_output(by_id["sensemem.builtin.face"].process("seal_time", pin), pin)
    vp_out = validate_plugin_output(
        by_id["sensemem.builtin.voiceprint"].process("seal_time", pin), pin
    )
    asr_out = validate_plugin_output(by_id["sensemem.builtin.asr"].process("seal_time", pin), pin)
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
    asr_fn_out = validate_plugin_output(
        by_id_fn["sensemem.builtin.asr"].process("seal_time", pin), pin
    )
    assert len(asr_fn_out.claims) == 2

    with pytest.raises(ValidationError):
        default_builtin_plugins(transcriber=12345)
    with pytest.raises(ValidationError):
        default_builtin_plugins(face_analyzer=12345)


def test_cross_modal_identity_linker_accumulated_promotion_and_contradiction() -> None:
    linker = CrossModalIdentityPlugin(min_candidate_hits=2)

    prior_cand = ClaimView(
        claim_id="clm_cand_1",
        kind="candidate_link",
        subject_id="face:one",
        predicate="candidate_same_as",
        object_value={"target": "voice:one", "reason": "missing_mouth_telemetry"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.45,
        evidence_refs=("span_prev",),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    pin_promote = PluginInput(
        span_id="span_promote",
        mono_window_ns=(2 * _NS, 4 * _NS),
        wall_window_ns=(2 * _NS, 4 * _NS),
        channel_slices={},
        existing_claims=(
            prior_cand,
            _obs_claim(
                claim_id="clm_f_p",
                subject_id="face:one",
                predicate="face_observed",
                span_id="span_promote",
                mouth_activity=None,
            ),
            _obs_claim(
                claim_id="clm_v_p",
                subject_id="voice:one",
                predicate="voice_observed",
                span_id="span_promote",
            ),
        ),
    )
    out_promote = validate_plugin_output(linker.process("seal_time", pin_promote), pin_promote)
    assert len(out_promote.claims) == 1
    promoted = out_promote.claims[0]
    assert promoted.kind == "identity_binding"
    assert promoted.predicate == "same_as"
    assert isinstance(promoted.object_value, Mapping)
    assert promoted.object_value["reason"] == "accumulated_cooccurrence"
    assert "clm_cand_1" in promoted.depends_on

    # Conflicting candidate blocks promotion even with prior hit.
    conflicting_cand = ClaimView(
        claim_id="clm_cand_conflict",
        kind="candidate_link",
        subject_id="face:other",
        predicate="candidate_same_as",
        object_value={"target": "voice:one", "reason": "missing_mouth_telemetry"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.45,
        evidence_refs=("span_other",),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    pin_blocked = PluginInput(
        span_id="span_blocked",
        mono_window_ns=(2 * _NS, 4 * _NS),
        wall_window_ns=(2 * _NS, 4 * _NS),
        channel_slices={},
        existing_claims=(*pin_promote.existing_claims, conflicting_cand),
    )
    # Use span_blocked evidence refs on obs claims so _claim_matches_span finds them.
    pin_blocked = PluginInput(
        span_id="span_blocked",
        mono_window_ns=(2 * _NS, 4 * _NS),
        wall_window_ns=(2 * _NS, 4 * _NS),
        channel_slices={},
        existing_claims=(
            prior_cand,
            conflicting_cand,
            _obs_claim(
                claim_id="clm_f_b",
                subject_id="face:one",
                predicate="face_observed",
                span_id="span_blocked",
                mouth_activity=None,
            ),
            _obs_claim(
                claim_id="clm_v_b",
                subject_id="voice:one",
                predicate="voice_observed",
                span_id="span_blocked",
            ),
        ),
    )
    out_blocked = validate_plugin_output(linker.process("seal_time", pin_blocked), pin_blocked)
    assert len(out_blocked.claims) == 1
    assert out_blocked.claims[0].predicate == "candidate_same_as"

    # Contradiction / Rollback metadata: superseding an existing active same_as for voice:v1.
    old_same_as = ClaimView(
        claim_id="clm_old_sa",
        kind="identity_binding",
        subject_id="face:wrong",
        predicate="same_as",
        object_value={"target": "voice:v1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.85,
        evidence_refs=("span_old",),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    pin_contradict = PluginInput(
        span_id="span_contra",
        mono_window_ns=(5 * _NS, 7 * _NS),
        wall_window_ns=(5 * _NS, 7 * _NS),
        channel_slices={},
        existing_claims=(
            old_same_as,
            _obs_claim(
                claim_id="clm_f_new",
                subject_id="face:alice",
                predicate="face_observed",
                span_id="span_contra",
                mouth_activity=0.90,
            ),
            _obs_claim(
                claim_id="clm_v_new",
                subject_id="voice:v1",
                predicate="voice_observed",
                span_id="span_contra",
            ),
        ),
    )
    out_contra = validate_plugin_output(linker.process("seal_time", pin_contradict), pin_contradict)
    assert len(out_contra.claims) == 1
    assert out_contra.claims[0].predicate == "same_as"
    assert isinstance(out_contra.claims[0].object_value, Mapping)
    assert out_contra.claims[0].object_value["supersedes_claim_ids"] == ("clm_old_sa",)


def test_cross_modal_identity_linker_three_way_discourse_and_delayed_names() -> None:
    linker = CrossModalIdentityPlugin(delayed_name_window_ns=30 * _NS)

    # 1. Same-span 3-way binding: self-intro binds to active speaker, direct address binds to listener,
    #    and third-person mention is strictly ignored.
    pin_same_span = PluginInput(
        span_id="span_3way",
        mono_window_ns=(10 * _NS, 12 * _NS),
        wall_window_ns=(10 * _NS, 12 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_alice",
                subject_id="face:alice",
                predicate="face_observed",
                span_id="span_3way",
                mouth_activity=0.91,
            ),
            _obs_claim(
                claim_id="clm_f_bob",
                subject_id="face:bob",
                predicate="face_observed",
                span_id="span_3way",
                mouth_activity=0.05,
            ),
            _obs_claim(
                claim_id="clm_v_a",
                subject_id="voice:a",
                predicate="voice_observed",
                span_id="span_3way",
            ),
            _transcript_claim(
                claim_id="clm_tx_1",
                span_id="span_3way",
                text="Hey Bob, I'm Alice. Carol called me earlier.",
                valid_from_ns=10 * _NS,
                valid_until_ns=12 * _NS,
            ),
        ),
    )
    out_3way = validate_plugin_output(linker.process("seal_time", pin_same_span), pin_same_span)
    same_as_claims = [c for c in out_3way.claims if c.predicate == "same_as"]
    label_claims = {c.subject_id: c for c in out_3way.claims if c.kind == "entity_label"}
    assert len(same_as_claims) == 1
    assert set(label_claims) == {"face:alice", "face:bob"}
    assert isinstance(label_claims["face:alice"].object_value, Mapping)
    assert label_claims["face:alice"].object_value == {
        "name": "Alice",
        "discourse_role": "self_intro",
        "span_id": "span_3way",
    }
    assert "clm_tx_1" in label_claims["face:alice"].depends_on
    assert isinstance(label_claims["face:bob"].object_value, Mapping)
    assert label_claims["face:bob"].object_value == {
        "name": "Bob",
        "discourse_role": "direct_address",
        "span_id": "span_3way",
    }

    # 2. Chinese self-intro + direct address + third-person rejection
    pin_zh = PluginInput(
        span_id="span_zh",
        mono_window_ns=(10 * _NS, 12 * _NS),
        wall_window_ns=(10 * _NS, 12 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_zs",
                subject_id="face:zs",
                predicate="face_observed",
                span_id="span_zh",
                mouth_activity=0.88,
            ),
            _obs_claim(
                claim_id="clm_f_xm",
                subject_id="face:xm",
                predicate="face_observed",
                span_id="span_zh",
                mouth_activity=0.05,
            ),
            _obs_claim(
                claim_id="clm_v_zs",
                subject_id="voice:zs",
                predicate="voice_observed",
                span_id="span_zh",
            ),
            _transcript_claim(
                claim_id="clm_tx_zh",
                span_id="span_zh",
                text="你好小明\uff0c我叫张三。",
                valid_from_ns=10 * _NS,
                valid_until_ns=12 * _NS,
            ),
        ),
    )
    out_zh = validate_plugin_output(linker.process("seal_time", pin_zh), pin_zh)
    zh_labels = {c.subject_id: c for c in out_zh.claims if c.kind == "entity_label"}
    assert isinstance(zh_labels["face:zs"].object_value, Mapping)
    assert zh_labels["face:zs"].object_value["name"] == "张三"
    assert isinstance(zh_labels["face:xm"].object_value, Mapping)
    assert zh_labels["face:xm"].object_value["name"] == "小明"

    # 3. Delayed transcript within delayed_name_window_ns binds to sole prior speaker;
    #    expired transcript outside window is ignored.
    prior_face = ClaimView(
        claim_id="clm_prior_f",
        kind="identity_binding",
        subject_id="face:alice",
        predicate="face_observed",
        object_value={"entity_id": "face:alice", "mouth_activity": 0.9},
        plugin_id="sensemem.builtin.face",
        plugin_version="1.0.0",
        confidence=0.92,
        evidence_refs=("span_t1",),
        valid_from_ns=20 * _NS,
        valid_until_ns=22 * _NS,
        known_at_ns=22 * _NS,
        status="active",
        epoch=1,
    )
    prior_voice = ClaimView(
        claim_id="clm_prior_v",
        kind="identity_binding",
        subject_id="voice:a",
        predicate="voice_observed",
        object_value={"entity_id": "voice:a"},
        plugin_id="sensemem.builtin.voiceprint",
        plugin_version="1.0.0",
        confidence=0.90,
        evidence_refs=("span_t1",),
        valid_from_ns=20 * _NS,
        valid_until_ns=22 * _NS,
        known_at_ns=22 * _NS,
        status="active",
        epoch=1,
    )
    prior_sa = ClaimView(
        claim_id="clm_prior_sa",
        kind="identity_binding",
        subject_id="face:alice",
        predicate="same_as",
        object_value={"target": "voice:a"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.90,
        evidence_refs=("span_t1",),
        valid_from_ns=20 * _NS,
        valid_until_ns=22 * _NS,
        known_at_ns=22 * _NS,
        status="active",
        epoch=1,
    )
    delayed_tx = _transcript_claim(
        claim_id="clm_delayed_tx",
        span_id="span_t2",
        text="My name is Alice.",
        valid_from_ns=35 * _NS,
        valid_until_ns=37 * _NS,
    )
    pin_delayed = PluginInput(
        span_id="span_t2",
        mono_window_ns=(35 * _NS, 37 * _NS),
        wall_window_ns=(35 * _NS, 37 * _NS),
        channel_slices={},
        existing_claims=(prior_face, prior_voice, prior_sa, delayed_tx),
    )
    out_delayed = validate_plugin_output(linker.process("seal_time", pin_delayed), pin_delayed)
    assert len(out_delayed.claims) == 1
    assert out_delayed.claims[0].kind == "entity_label"
    assert out_delayed.claims[0].subject_id == "face:alice"
    assert isinstance(out_delayed.claims[0].object_value, Mapping)
    assert out_delayed.claims[0].object_value["name"] == "Alice"

    # Out-of-window transcript + third-person mention produce empty output.
    expired_tx = _transcript_claim(
        claim_id="clm_old_tx",
        span_id="span_t0",
        text="I'm Alice.",
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
    )
    third_person_tx = _transcript_claim(
        claim_id="clm_3p_tx",
        span_id="span_t3",
        text="Alice called me at noon.",
        valid_from_ns=100 * _NS,
        valid_until_ns=102 * _NS,
    )
    pin_expired = PluginInput(
        span_id="span_t3",
        mono_window_ns=(100 * _NS, 102 * _NS),
        wall_window_ns=(100 * _NS, 102 * _NS),
        channel_slices={},
        existing_claims=(expired_tx, third_person_tx),
    )
    assert validate_plugin_output(linker.process("seal_time", pin_expired), pin_expired).is_empty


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
    existing = default_builtin_plugins()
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


def test_cross_modal_identity_linker_candidate_span_dedup_occlusion_symmetric_and_discourse() -> (
    None
):
    # 1. Candidate accumulation counts DISTINCT span_ids and only reason=='missing_mouth_telemetry'
    linker_3 = CrossModalIdentityPlugin(min_candidate_hits=3)
    same_span_dup_1 = ClaimView(
        claim_id="clm_dup_1",
        kind="candidate_link",
        subject_id="face:one",
        predicate="candidate_same_as",
        object_value={"target": "voice:one", "reason": "missing_mouth_telemetry", "span_id": "sp1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.45,
        evidence_refs=("sp1",),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    same_span_dup_2 = ClaimView(
        claim_id="clm_dup_2",
        kind="candidate_link",
        subject_id="face:one",
        predicate="candidate_same_as",
        object_value={"target": "voice:one", "reason": "missing_mouth_telemetry"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.45,
        evidence_refs=("sp1:cam0", "sp1"),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS + 1,
        status="active",
        epoch=1,
    )
    pin_same_span_dups = PluginInput(
        span_id="sp2",
        mono_window_ns=(2 * _NS, 4 * _NS),
        wall_window_ns=(2 * _NS, 4 * _NS),
        channel_slices={},
        existing_claims=(
            same_span_dup_1,
            same_span_dup_2,
            _obs_claim(
                claim_id="clm_f_sp2",
                subject_id="face:one",
                predicate="face_observed",
                span_id="sp2",
                mouth_activity=None,
            ),
            _obs_claim(
                claim_id="clm_v_sp2",
                subject_id="voice:one",
                predicate="voice_observed",
                span_id="sp2",
            ),
        ),
    )
    out_no_premature = validate_plugin_output(
        linker_3.process("seal_time", pin_same_span_dups), pin_same_span_dups
    )
    assert len(out_no_premature.claims) == 1
    assert out_no_premature.claims[0].predicate == "candidate_same_as"

    # Non-missing_mouth_telemetry candidates (off_screen_voice, ambiguous_speaker, multiple_voices)
    # must NEVER promote to same_as.
    linker_2 = CrossModalIdentityPlugin(min_candidate_hits=2)
    for bad_reason in ("off_screen_voice", "ambiguous_speaker", "multiple_voices"):
        prior_non_promotable = ClaimView(
            claim_id=f"clm_{bad_reason}",
            kind="candidate_link",
            subject_id="face:one",
            predicate="candidate_same_as",
            object_value={"target": "voice:one", "reason": bad_reason, "span_id": "sp_prev"},
            plugin_id="sensemem.builtin.identity_linker",
            plugin_version="1.0.0",
            confidence=0.45,
            evidence_refs=("sp_prev",),
            valid_from_ns=0,
            valid_until_ns=_NS,
            known_at_ns=_NS,
            status="active",
            epoch=1,
        )
        pin_non_promotable = PluginInput(
            span_id="sp_curr",
            mono_window_ns=(2 * _NS, 4 * _NS),
            wall_window_ns=(2 * _NS, 4 * _NS),
            channel_slices={},
            existing_claims=(
                prior_non_promotable,
                _obs_claim(
                    claim_id="clm_f_np",
                    subject_id="face:one",
                    predicate="face_observed",
                    span_id="sp_curr",
                    mouth_activity=None,
                ),
                _obs_claim(
                    claim_id="clm_v_np",
                    subject_id="voice:one",
                    predicate="voice_observed",
                    span_id="sp_curr",
                ),
            ),
        )
        out_np = validate_plugin_output(
            linker_2.process("seal_time", pin_non_promotable), pin_non_promotable
        )
        assert len(out_np.claims) == 1
        assert out_np.claims[0].predicate == "candidate_same_as"

    # 2. Multi-face with occluded second face (mouth_activity=None) emits candidate_same_as, not same_as
    pin_occluded = PluginInput(
        span_id="sp_occ",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            _obs_claim(
                claim_id="clm_f_vis",
                subject_id="face:visible",
                predicate="face_observed",
                span_id="sp_occ",
                mouth_activity=0.92,
            ),
            _obs_claim(
                claim_id="clm_f_occ",
                subject_id="face:occluded",
                predicate="face_observed",
                span_id="sp_occ",
                mouth_activity=None,
            ),
            _obs_claim(
                claim_id="clm_v_occ",
                subject_id="voice:v_occ",
                predicate="voice_observed",
                span_id="sp_occ",
            ),
        ),
    )
    out_occ = validate_plugin_output(linker_2.process("seal_time", pin_occluded), pin_occluded)
    assert len(out_occ.claims) == 2
    assert all(c.predicate == "candidate_same_as" for c in out_occ.claims)
    by_subj_occ = {c.subject_id: c for c in out_occ.claims}
    assert isinstance(by_subj_occ["face:visible"].object_value, Mapping)
    assert by_subj_occ["face:visible"].object_value["reason"] == "ambiguous_speaker"
    assert isinstance(by_subj_occ["face:occluded"].object_value, Mapping)
    assert "mouth_activity" not in by_subj_occ["face:occluded"].object_value

    # 3. Symmetric contradiction detection (same face, different voice) + dependent label retraction
    old_sa_face = ClaimView(
        claim_id="clm_sa_old_face",
        kind="identity_binding",
        subject_id="face:alice",
        predicate="same_as",
        object_value={"target": "voice:old", "span_id": "sp_s1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("sp_s1", "clm_f_s1", "clm_v_old"),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    old_label_same_span = ClaimView(
        claim_id="clm_lbl_same_span",
        kind="entity_label",
        subject_id="face:alice",
        predicate="label",
        object_value={"name": "WrongAlice", "discourse_role": "self_intro", "span_id": "sp_s1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("sp_s1", "clm_tx_s1", "clm_f_s1", "clm_v_old"),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    old_label_via_sa = ClaimView(
        claim_id="clm_lbl_via_sa",
        kind="entity_label",
        subject_id="face:alice",
        predicate="label",
        object_value={"name": "AliasAlice", "discourse_role": "self_intro", "span_id": "sp_s2"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("sp_s2", "clm_tx_s2", "clm_v_old", "clm_sa_old_face"),
        valid_from_ns=_NS,
        valid_until_ns=2 * _NS,
        known_at_ns=2 * _NS,
        status="active",
        epoch=1,
    )
    unrelated_direct_label = ClaimView(
        claim_id="clm_lbl_direct_bob",
        kind="entity_label",
        subject_id="face:bob",
        predicate="label",
        object_value={"name": "Bob", "discourse_role": "direct_address", "span_id": "sp_s1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("sp_s1", "clm_tx_s1", "clm_f_bob_s1"),
        valid_from_ns=0,
        valid_until_ns=_NS,
        known_at_ns=_NS,
        status="active",
        epoch=1,
    )
    pin_sym = PluginInput(
        span_id="sp_s3",
        mono_window_ns=(5 * _NS, 7 * _NS),
        wall_window_ns=(5 * _NS, 7 * _NS),
        channel_slices={},
        existing_claims=(
            old_sa_face,
            old_label_same_span,
            old_label_via_sa,
            unrelated_direct_label,
            _obs_claim(
                claim_id="clm_f_alice_new",
                subject_id="face:alice",
                predicate="face_observed",
                span_id="sp_s3",
                mouth_activity=0.91,
            ),
            _obs_claim(
                claim_id="clm_v_new",
                subject_id="voice:new",
                predicate="voice_observed",
                span_id="sp_s3",
            ),
        ),
    )
    out_sym = validate_plugin_output(linker_2.process("seal_time", pin_sym), pin_sym)
    assert len(out_sym.claims) == 1
    assert out_sym.claims[0].predicate == "same_as"
    assert isinstance(out_sym.claims[0].object_value, Mapping)
    assert set(out_sym.claims[0].object_value["supersedes_claim_ids"]) == {
        "clm_sa_old_face",
        "clm_lbl_same_span",
        "clm_lbl_via_sa",
    }

    # Same-span entity_label on existing same_as includes same_as claim_id in depends_on
    pin_dep = PluginInput(
        span_id="sp_dep",
        mono_window_ns=(0, 2 * _NS),
        wall_window_ns=(0, 2 * _NS),
        channel_slices={},
        existing_claims=(
            old_sa_face,
            _obs_claim(
                claim_id="clm_v_dep",
                subject_id="voice:old",
                predicate="voice_observed",
                span_id="sp_dep",
            ),
            _transcript_claim(
                claim_id="clm_tx_dep",
                span_id="sp_dep",
                text="Hey, Alice, I'm Alice.",
                valid_from_ns=0,
                valid_until_ns=2 * _NS,
            ),
        ),
    )
    out_dep = validate_plugin_output(linker_2.process("seal_time", pin_dep), pin_dep)
    assert len(out_dep.claims) == 1
    assert "clm_sa_old_face" in out_dep.claims[0].depends_on

    # 4. Discourse extraction hardening: stopwords, reported/quoted speech, optional comma
    from sensemem.builtin_plugins.identity_linker import _extract_discourse_names

    assert (
        _extract_discourse_names(
            "I'm sorry. I'm fine. I'm good. I'm here. My name is not Bob. I'm back. I'm ready. I'm okay. I'm busy."
        )
        == []
    )
    assert (
        _extract_discourse_names(
            "我是学生\uff0c我是工程师\uff0c我是老师\uff0c我是医生\uff0c我是人类\uff0c我是助手\uff0c我是朋友\uff0c你好大家。"
        )
        == []
    )
    assert (
        _extract_discourse_names(
            "Bob said \"I'm Alice\". Carol told me I'm Dave. Eve asked, hey Frank. "
            "Grace wrote: My name is Heidi. Ivan says I'm Judy. "
            "张三说“我是李四”。他讲你好小红。她问我是王五。他写「我叫赵六」。"
        )
        == []
    )
    assert _extract_discourse_names("Hey, Alice! Hi, Bob. Hey, I'm Carol.") == [
        ("Carol", "self_intro"),
        ("Alice", "direct_address"),
        ("Bob", "direct_address"),
    ]
    assert _extract_discourse_names("Bob said hello. I'm Alice.") == [("Alice", "self_intro")]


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


def test_cross_modal_identity_linker_contradiction_does_not_rebind_retracted_label() -> None:
    linker = CrossModalIdentityPlugin(delayed_name_window_ns=30 * _NS)

    # Adversarial scenario:
    # Span 1: face_alice + voice_v1 + "Hi, my name is Alice" -> same_as(face_alice -> voice_v1) + label(face_alice -> "Alice")
    # Span 2: face_bob + voice_v1 (no speech) -> supersedes face_alice's same_as & label, must NOT bind "Alice" onto face_bob!
    sp1_face = _obs_claim(
        claim_id="clm_sp1_f_alice",
        subject_id="face_alice",
        predicate="face_observed",
        span_id="span_adv_1",
        mouth_activity=0.92,
    )
    sp1_voice = _obs_claim(
        claim_id="clm_sp1_v1",
        subject_id="voice_v1",
        predicate="voice_observed",
        span_id="span_adv_1",
    )
    sp1_tx = _transcript_claim(
        claim_id="clm_sp1_tx",
        span_id="span_adv_1",
        text="Hi, my name is Alice.",
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
    )
    sp1_sa = ClaimView(
        claim_id="clm_sp1_sa",
        kind="identity_binding",
        subject_id="face_alice",
        predicate="same_as",
        object_value={"target": "voice_v1", "span_id": "span_adv_1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("span_adv_1", "clm_sp1_f_alice", "clm_sp1_v1"),
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
        known_at_ns=2 * _NS,
        status="active",
        epoch=1,
    )
    sp1_lbl = ClaimView(
        claim_id="clm_sp1_lbl",
        kind="entity_label",
        subject_id="face_alice",
        predicate="label",
        object_value={"name": "Alice", "discourse_role": "self_intro", "span_id": "span_adv_1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.88,
        evidence_refs=("span_adv_1", "clm_sp1_tx", "clm_sp1_f_alice", "clm_sp1_v1"),
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
        known_at_ns=2 * _NS,
        status="active",
        epoch=1,
    )
    sp2_face_bob = ClaimView(
        claim_id="clm_sp2_f_bob",
        kind="identity_binding",
        subject_id="face_bob",
        predicate="face_observed",
        object_value={"entity_id": "face_bob", "mouth_activity": 0.91},
        plugin_id="sensemem.builtin.face",
        plugin_version="1.0.0",
        confidence=0.92,
        evidence_refs=("span_adv_2:cam0", "span_adv_2"),
        valid_from_ns=5 * _NS,
        valid_until_ns=7 * _NS,
        known_at_ns=7 * _NS,
        status="active",
        epoch=2,
    )
    sp2_voice = ClaimView(
        claim_id="clm_sp2_v1",
        kind="identity_binding",
        subject_id="voice_v1",
        predicate="voice_observed",
        object_value={"entity_id": "voice_v1"},
        plugin_id="sensemem.builtin.voiceprint",
        plugin_version="1.0.0",
        confidence=0.91,
        evidence_refs=("span_adv_2:mic0", "span_adv_2"),
        valid_from_ns=5 * _NS,
        valid_until_ns=7 * _NS,
        known_at_ns=7 * _NS,
        status="active",
        epoch=2,
    )
    pin_adv_2 = PluginInput(
        span_id="span_adv_2",
        mono_window_ns=(5 * _NS, 7 * _NS),
        wall_window_ns=(5 * _NS, 7 * _NS),
        channel_slices={},
        existing_claims=(
            sp1_face,
            sp1_voice,
            sp1_tx,
            sp1_sa,
            sp1_lbl,
            sp2_face_bob,
            sp2_voice,
        ),
    )
    out_adv_2 = validate_plugin_output(
        linker.process("seal_time", pin_adv_2),
        pin_adv_2,
        plugin_id=linker.manifest.plugin_id,
    )
    assert len(out_adv_2.claims) == 1
    assert out_adv_2.claims[0].predicate == "same_as"
    assert out_adv_2.claims[0].subject_id == "face_bob"
    assert isinstance(out_adv_2.claims[0].object_value, Mapping)
    assert set(out_adv_2.claims[0].object_value["supersedes_claim_ids"]) == {
        "clm_sp1_sa",
        "clm_sp1_lbl",
    }
    assert not any(c.kind == "entity_label" or c.predicate == "label" for c in out_adv_2.claims)

    # Benign delayed naming Direction A: face_lin + voice_lin in Span 1 -> "Hi, my name is Lin" in Span 2
    lin_f1 = _obs_claim(
        claim_id="clm_lin_f1",
        subject_id="face_lin",
        predicate="face_observed",
        span_id="span_lin_1",
        mouth_activity=0.9,
    )
    lin_v1 = _obs_claim(
        claim_id="clm_lin_v1",
        subject_id="voice_lin",
        predicate="voice_observed",
        span_id="span_lin_1",
    )
    lin_sa1 = ClaimView(
        claim_id="clm_lin_sa1",
        kind="identity_binding",
        subject_id="face_lin",
        predicate="same_as",
        object_value={"target": "voice_lin", "span_id": "span_lin_1"},
        plugin_id="sensemem.builtin.identity_linker",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("span_lin_1", "clm_lin_f1", "clm_lin_v1"),
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
        known_at_ns=2 * _NS,
        status="active",
        epoch=1,
    )
    lin_tx2 = _transcript_claim(
        claim_id="clm_lin_tx2",
        span_id="span_lin_2",
        text="Hi, my name is Lin.",
        valid_from_ns=5 * _NS,
        valid_until_ns=7 * _NS,
    )
    pin_dir_a = PluginInput(
        span_id="span_lin_2",
        mono_window_ns=(5 * _NS, 7 * _NS),
        wall_window_ns=(5 * _NS, 7 * _NS),
        channel_slices={},
        existing_claims=(lin_f1, lin_v1, lin_sa1, lin_tx2),
    )
    out_dir_a = validate_plugin_output(linker.process("seal_time", pin_dir_a), pin_dir_a)
    assert len(out_dir_a.claims) == 1
    assert out_dir_a.claims[0].kind == "entity_label"
    assert out_dir_a.claims[0].subject_id == "face_lin"
    assert isinstance(out_dir_a.claims[0].object_value, Mapping)
    assert out_dir_a.claims[0].object_value["name"] == "Lin"

    # Benign delayed naming Direction B: "Hi, my name is Lin" in Span 1 (no faces) -> face_lin + voice_lin in Span 2
    lin_tx1 = _transcript_claim(
        claim_id="clm_lin_tx1",
        span_id="span_lin_b1",
        text="Hi, my name is Lin.",
        valid_from_ns=0,
        valid_until_ns=2 * _NS,
    )
    lin_f2 = ClaimView(
        claim_id="clm_lin_f2",
        kind="identity_binding",
        subject_id="face_lin",
        predicate="face_observed",
        object_value={"entity_id": "face_lin", "mouth_activity": 0.9},
        plugin_id="sensemem.builtin.face",
        plugin_version="1.0.0",
        confidence=0.92,
        evidence_refs=("span_lin_b2:cam0", "span_lin_b2"),
        valid_from_ns=5 * _NS,
        valid_until_ns=7 * _NS,
        known_at_ns=7 * _NS,
        status="active",
        epoch=2,
    )
    lin_v2 = ClaimView(
        claim_id="clm_lin_v2",
        kind="identity_binding",
        subject_id="voice_lin",
        predicate="voice_observed",
        object_value={"entity_id": "voice_lin"},
        plugin_id="sensemem.builtin.voiceprint",
        plugin_version="1.0.0",
        confidence=0.9,
        evidence_refs=("span_lin_b2:mic0", "span_lin_b2"),
        valid_from_ns=5 * _NS,
        valid_until_ns=7 * _NS,
        known_at_ns=7 * _NS,
        status="active",
        epoch=2,
    )
    pin_dir_b = PluginInput(
        span_id="span_lin_b2",
        mono_window_ns=(5 * _NS, 7 * _NS),
        wall_window_ns=(5 * _NS, 7 * _NS),
        channel_slices={},
        existing_claims=(lin_tx1, lin_f2, lin_v2),
    )
    out_dir_b = validate_plugin_output(linker.process("seal_time", pin_dir_b), pin_dir_b)
    by_pred_b = {c.predicate: c for c in out_dir_b.claims}
    assert set(by_pred_b) == {"same_as", "label"}
    assert by_pred_b["same_as"].subject_id == "face_lin"
    assert by_pred_b["label"].subject_id == "face_lin"
    assert isinstance(by_pred_b["label"].object_value, Mapping)
    assert by_pred_b["label"].object_value["name"] == "Lin"
