"""Unit tests for SenseMem-GWCC: OmniContextCompiler, ModalityRoute, ContactSheet, Affective, Serving."""

from __future__ import annotations

import ast
import io
from pathlib import Path

import numpy as np
from PIL import Image

from sensemem.builtin_plugins.affective import AffectiveProsodyPlugin, analyze_lexical_affect
from sensemem.builtin_plugins.contact_sheet import ContactSheetTile, render_contact_sheet_jpeg
from sensemem.kernel.context_compiler import CompilerCandidate, OmniContextCompiler
from sensemem.kernel.context_ir import (
    TIER_CLAIM,
    TIER_NATIVE_RAW,
    TIER_POINTER,
    TIER_PREVIEW,
    AffectiveArcAtom,
    ConsumerCapabilities,
    IdentityAtom,
    MediaAtom,
    SpatialDoAAtom,
)
from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.plugin_abi import (
    ChannelSlice,
    OmniPlugin,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)
from sensemem.redaction import redact_biometric_mapping
from sensemem.serving import compile_to_cascade_prompt, compile_to_openai_messages
from sensemem.settings import MemorySettings


class _StubTransducer(OmniPlugin):
    def __init__(self, pid: str, accept: str, produce: str, loss: int) -> None:
        self._manifest = PluginManifest(
            plugin_id=pid,
            version="1.0.0",
            capabilities=frozenset({f"cap.{pid}"}),
            accepted_media_types=frozenset({accept}),
            produced_media_types=frozenset({produce}),
            fidelity_loss_rank=loss,
            trigger_tiers=frozenset({"lazy_read_time"}),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        return PluginOutput()

    def close(self) -> None:
        return None


def test_default_redaction_off_and_spatial_prosody_preserved() -> None:
    s = MemorySettings()
    assert s.redact_biometrics_for_remote is False
    out = redact_biometric_mapping(
        {
            "azimuth_deg": -28.5,
            "visual_azimuth_deg": -26.0,
            "bbox": [10, 20, 30, 40],
            "pitch_hz": 210.0,
            "face_embedding": [0.1, 0.2],
        }
    )
    assert out["azimuth_deg"] == -28.5
    assert out["bbox"] == [10, 20, 30, 40]
    assert out["pitch_hz"] == 210.0
    assert out["face_embedding"] == "[person_redacted]"


def test_minimum_loss_modality_routing(tmp_path: Path) -> None:
    from sensemem.infrastructure.local.store import LocalStore

    store = LocalStore(tmp_path / "rt_store")
    rt = PluginRuntime(store=store.evidence_axis)
    rt.register_plugin(_StubTransducer("asr", "audio/*", "text/plain", loss=2))
    rt.register_plugin(_StubTransducer("cap", "image/*", "text/plain", loss=3))
    rt.register_plugin(_StubTransducer("ocr", "image/*", "text/plain", loss=2))
    try:
        r_omni = rt.negotiate_modality_route("audio/mp3", frozenset({"audio/*", "text/*"}))
        assert r_omni.native_passthrough is True
        assert r_omni.total_loss_rank == 0
        assert r_omni.steps == ()

        r_img = rt.negotiate_modality_route("image/png", frozenset({"text/*"}))
        assert r_img.native_passthrough is False
        assert r_img.steps == ("ocr",)
        assert r_img.total_loss_rank == 2

        r_miss = rt.negotiate_modality_route("sensor/lidar", frozenset({"text/*"}))
        assert r_miss.degraded is True
    finally:
        rt.close()
        store.close()


def test_omni_context_compiler_rd_allocation_and_serving() -> None:
    compiler = OmniContextCompiler()
    cands = [
        CompilerCandidate(
            span_id="sp_1",
            relevance_score=0.95,
            voi_score=0.4,
            occurred_at_ns=1_000,
            occurred_at_iso="2026-12-25T09:00:00Z",
            pointer_text="blue box photo",
            claim_text="Photo of the spare key inside the blue box.",
            media_atoms=(
                MediaAtom(blob_id="b1", media_type="image/png", modality="image", path=None),
            ),
            spatial_doa=SpatialDoAAtom(place_id="entryway", azimuth_deg=-24.0, in_fov=True),
            identities=(IdentityAtom(entity_id="ent_alice", display_name="Alice"),),
            affective_arcs=(AffectiveArcAtom(label="calm_positive", valence=0.6, arousal=0.35),),
        ),
        CompilerCandidate(
            span_id="sp_2",
            relevance_score=0.40,
            occurred_at_ns=2_000,
            pointer_text="casual chat",
            claim_text="Unrelated chit-chat about the weather.",
        ),
    ]
    omni_consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*", "audio/*", "video/*"}),
        max_tokens=2_000,
        max_media_items=4,
    )
    compiled = compiler.compile("Where is the spare key?", cands, omni_consumer)
    by_id = {f.span_id: f for f in compiled.frames}
    assert by_id["sp_1"].fidelity_tier == TIER_NATIVE_RAW
    assert by_id["sp_1"].route_loss_rank == 0
    assert by_id["sp_2"].fidelity_tier in {TIER_POINTER, TIER_CLAIM}
    assert compiled.native_media_ratio == 1.0

    txt_consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*"}), max_tokens=2_000
    )
    compiled_txt = compiler.compile("Where is the spare key?", cands, txt_consumer)
    by_id_txt = {f.span_id: f for f in compiled_txt.frames}
    assert by_id_txt["sp_1"].fidelity_tier <= TIER_CLAIM
    cascade = compile_to_cascade_prompt(compiled_txt)
    assert "doa_az=-24.0deg" in cascade
    assert "who=Alice" in cascade
    assert "calm_positive" in cascade

    msgs = compile_to_openai_messages(compiled, question="Where is the spare key?")
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"

    tight = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*"}),
        max_tokens=300,
        max_media_items=1,
    )
    compiled_tight = compiler.compile("Where is the spare key?", cands, tight)
    assert compiled_tight.total_estimated_tokens <= 300
    assert (
        by_id["sp_1"].fidelity_tier >= TIER_PREVIEW
        or compiled_tight.frames[0].fidelity_tier >= TIER_POINTER
    )


def test_contact_sheet_and_affective_prosody_plugins() -> None:
    imgs: list[ContactSheetTile] = []
    for idx, color in enumerate(((220, 40, 40), (40, 180, 40), (40, 80, 220)), start=1):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
        imgs.append(ContactSheetTile(ref_index=idx, data=buf.getvalue(), media_type="image/png"))
    jpeg = render_contact_sheet_jpeg(imgs, cols=2, tile_size=128)
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"

    lex = analyze_lexical_affect("I am so stressed and anxious about the deadline!")
    assert lex is not None and lex[0] < 0 and lex[1] > 0.6

    plugin = AffectiveProsodyPlugin()
    pcm = (0.35 * np.sin(np.linspace(0, 200, 16_000))).astype(np.float32)
    pin = PluginInput(
        span_id="span_aff_1",
        mono_window_ns=(0, 1_000_000_000),
        wall_window_ns=(1_000_000_000, 2_000_000_000),
        channel_slices={
            "mic": ChannelSlice(
                channel_id="mic",
                media_type="audio/pcm",
                mono_start_ns=0,
                mono_end_ns=1_000_000_000,
                wall_start_ns=1_000_000_000,
                wall_end_ns=2_000_000_000,
                sample_count=int(pcm.size),
                axis_count=1,
                samples_bytes=pcm.astype("<f4").tobytes(),
            ),
            "txt": ChannelSlice(
                channel_id="txt",
                media_type="text/plain",
                mono_start_ns=0,
                mono_end_ns=1_000_000_000,
                wall_start_ns=1_000_000_000,
                wall_end_ns=2_000_000_000,
                rollup={"text": "I feel really exhausted today."},
            ),
        },
    )
    out = plugin.process("seal_time", pin)
    assert len(out.claims) == 1
    assert out.claims[0].kind == "affect"
    assert out.claims[0].predicate == "emotional_state"
    assert out.surprise_signal is not None and out.surprise_signal > 0.2


def test_memory_bounded_episode_affective_trajectory(tmp_path: Path) -> None:
    from sensemem.memory import Memory
    from sensemem.plugin_abi import ClaimDraft

    with Memory(tmp_path / "aff_mem") as mem:
        r1 = mem.add("Last Tuesday I felt stressed and anxious about the deadline.")
        r2 = mem.add("Today I feel calm and relieved.")
        mem._claim_graph.append_claims(
            "sensemem.plugin.affective_prosody",
            "1.0.0",
            (
                ClaimDraft(
                    kind="affect",
                    subject_id="user_main",
                    predicate="emotional_state",
                    object_value={"label": "anxious_or_stressed", "valence": -0.7, "arousal": 0.8},
                    confidence=0.9,
                    evidence_refs=(r1.id,),
                    valid_from_ns=1_000_000_000,
                ),
            ),
        )
        mem._claim_graph.append_claims(
            "sensemem.plugin.affective_prosody",
            "1.0.0",
            (
                ClaimDraft(
                    kind="affect",
                    subject_id="user_main",
                    predicate="emotional_state",
                    object_value={"label": "calm_positive", "valence": 0.6, "arousal": 0.3},
                    confidence=0.9,
                    evidence_refs=(r2.id,),
                    valid_from_ns=2_000_000_000,
                ),
            ),
        )
        cur = mem._claim_graph.query_bitemporal(
            mode="current", subject_id="user_main", predicate="emotional_state"
        )
        traj = mem._claim_graph.query_bitemporal(
            mode="trajectory", subject_id="user_main", predicate="emotional_state"
        )
    assert len(cur) == 1
    assert isinstance(cur[0].object_value, dict) or cur[0].object_value["label"] == "calm_positive"  # type: ignore[index]
    assert len(traj) == 2
    assert [c.object_value["label"] for c in traj] == ["anxious_or_stressed", "calm_positive"]  # type: ignore[index]
    assert traj[0].valid_until_ns == 2_000_000_000


def test_gwcc_pure_kernel_ast_invariants() -> None:
    forbidden = (
        "sensemem.prompts",
        "sensemem.benchmarks",
        "torch",
        "transformers",
        "cv2",
        "av",
        "PIL",
    )
    kernel_dir = Path("src/sensemem/kernel")
    for py_file in kernel_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for mod in forbidden:
                        assert not alias.name.startswith(mod), (
                            f"{py_file}: forbidden import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for mod in forbidden:
                    assert not node.module.startswith(mod), (
                        f"{py_file}: forbidden import {node.module}"
                    )
