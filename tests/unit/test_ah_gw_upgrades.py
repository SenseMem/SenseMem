"""Focused unit tests for Active Hippocampal Global Workspace (AH-GW) upgrades."""

from __future__ import annotations

import asyncio
import base64
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sensemem import (
    AsyncMemory,
    CompiledContext,
    CompilerCandidate,
    ConsumerCapabilities,
    DeviceProfileConfig,
    MediaAtom,
    Memory,
    MemorySettings,
    Modality,
    OmniContextCompiler,
    allocentric_to_egocentric,
    compile_to_cascade_prompt,
    compile_to_mcp_result,
    compile_to_openai_messages,
    compile_to_realtime_payload,
    egocentric_to_allocentric,
    extract_multimodal_uuids,
)
from sensemem.builtin_plugins.affective import analyze_lexical_affect, analyze_pcm_prosody
from sensemem.builtin_plugins.contact_sheet import ContactSheetPlugin
from sensemem.duplex import KVWindowTracker
from sensemem.kernel.context_compiler import allocate_rd_tiers
from sensemem.kernel.context_ir import TIER_CLAIM, TIER_PREVIEW
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import ClaimDraft, PluginInput, PluginManifest, PluginOutput, TriggerTier
from sensemem.spatial import allocentric_to_egocentric as _sp_a2e
from sensemem.spatial import egocentric_to_allocentric as _sp_e2a


class _TinyTextEmbedder:
    embedding_capabilities = frozenset({Modality.TEXT})
    embedding_model = "tiny-text"
    embedding_space = "tiny:4"
    embedding_dimension = 4

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple((1.0, 0.0, 0.0, 0.0) for _ in inputs)

    def close(self) -> None:
        return None


def test_se3_egocentric_allocentric_roundtrip() -> None:
    xyz, allo_az = egocentric_to_allocentric(
        azimuth_deg=30.0,
        elevation_deg=15.0,
        range_m=4.0,
        origin_xyz=(1.0, 2.0, 0.5),
        yaw_deg=60.0,
    )
    assert math.isclose(allo_az, 90.0, abs_tol=1e-6)
    ego_az, ego_el, dist = allocentric_to_egocentric(
        target_xyz=xyz, origin_xyz=(1.0, 2.0, 0.5), yaw_deg=60.0
    )
    assert math.isclose(ego_az, 30.0, abs_tol=1e-6)
    assert math.isclose(ego_el, 15.0, abs_tol=1e-6)
    assert math.isclose(dist, 4.0, abs_tol=1e-6)
    assert _sp_e2a is egocentric_to_allocentric and _sp_a2e is allocentric_to_egocentric


def test_extended_device_profiles_and_consumer_defaults() -> None:
    voice = DeviceProfileConfig.for_profile("voice_companion")
    robot = DeviceProfileConfig.for_profile("embodied_robot")
    desktop = DeviceProfileConfig.for_profile("desktop_assistant")
    assert voice.default_consumer_profile()["max_video_items"] == 0
    assert robot.default_consumer_profile()["supports_tool_loop"] is True
    assert desktop.default_consumer_profile()["max_tokens"] == 64_000


def test_affective_boundary_matching_and_f0_pitch() -> None:
    # Substring false positives must return None.
    assert analyze_lexical_affect("The ambassador discussed accumulation urgently.") is None
    assert analyze_lexical_affect("不断积累经验,应对紧急情况") is None
    # True affective expressions still trigger.
    pos = analyze_lexical_affect("I am so relieved and happy today!")
    assert pos is not None and pos[0] > 0.5
    neg = analyze_lexical_affect("我今天好焦虑,压力很大!")
    assert neg is not None and neg[0] < -0.5

    sr = 16_000.0
    t = np.arange(int(sr * 0.25), dtype=np.float32) / sr
    tone = 0.2 * np.sin(2.0 * math.pi * 200.0 * t).astype(np.float32)
    pros = analyze_pcm_prosody(tone, sr)
    assert 185.0 <= pros["pitch_f0_hz"] <= 215.0


def test_smckp_cause_grouped_submodular_prefers_cross_cause_diversity() -> None:
    cands = [
        CompilerCandidate(
            span_id="c0_a",
            relevance_score=0.90,
            cause_id=0,
            claim_text="meeting moved to Tuesday",
            media_atoms=(
                MediaAtom(blob_id="b1", media_type="image/png", modality="image", size_bytes=1024),
            ),
        ),
        CompilerCandidate(
            span_id="c0_b",
            relevance_score=0.88,
            cause_id=0,
            claim_text="meeting still on Tuesday",
            media_atoms=(
                MediaAtom(blob_id="b2", media_type="image/png", modality="image", size_bytes=1024),
            ),
        ),
        CompilerCandidate(
            span_id="c1_a",
            relevance_score=0.80,
            cause_id=1,
            claim_text="keys in blue box",
            media_atoms=(
                MediaAtom(blob_id="b3", media_type="image/png", modality="image", size_bytes=1024),
            ),
        ),
    ]
    consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*"}),
        max_tokens=1_200,
        max_media_items=2,
        ordering_profile="two_zone_radix",
    )
    tiers, diag = allocate_rd_tiers(cands, consumer)
    obj = diag["objective_value"]
    assert isinstance(obj, float) and obj > 0.0
    assert tiers[0] >= 2
    assert tiers[2] >= tiers[1]


def test_blackwell_monotone_routing_prefers_lower_bottleneck_loss(tmp_path: Path) -> None:
    class _TwoHopPreview:
        def __init__(self, pid: str, src: str, dst: str, rank: int, cost: float = 1.0) -> None:
            self._m = PluginManifest(
                plugin_id=pid,
                version="1.0.0",
                capabilities=frozenset({pid}),
                accepted_media_types=frozenset({src}),
                produced_media_types=frozenset({dst}),
                fidelity_loss_rank=rank,
                trigger_tiers=frozenset({"lazy_read_time"}),
                isolation="inline",
                timeout_ms=100,
                cost_units=cost,
            )

        @property
        def manifest(self) -> PluginManifest:
            return self._m

        def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
            del tier, plugin_input
            return PluginOutput()

        def close(self) -> None:
            return None

    with Memory(tmp_path / "rt", embedder=_TinyTextEmbedder()) as mem:
        mem.register_plugin(_TwoHopPreview("hop1", "video/mp4", "image/png", rank=1))
        mem.register_plugin(_TwoHopPreview("hop2", "image/png", "image/jpeg", rank=1))
        mem.register_plugin(_TwoHopPreview("lossy_direct", "video/mp4", "text/plain", rank=2))
        route = mem._plugin_runtime.negotiate_modality_route(
            "video/mp4", frozenset({"image/jpeg", "text/plain"})
        )
        assert route.max_loss_rank == 1
        assert route.steps == ("hop1", "hop2")


def test_serving_dialects_two_zone_prefix_and_mcp_realtime(tmp_path: Path) -> None:
    wav_path = tmp_path / "clip.wav"
    wav_bytes = b"RIFF0000WAVEfmt "
    wav_path.write_bytes(wav_bytes)
    img_path = tmp_path / "snap.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0img\xff\xd9")

    compiler = OmniContextCompiler()
    cands = [
        CompilerCandidate(
            span_id="s1",
            relevance_score=0.8,
            occurred_at_ns=100,
            occurred_at_iso="2026-12-26T00:00:00Z",
            claim_text="Stable chronological audio",
            media_atoms=(
                MediaAtom(
                    blob_id="a1",
                    media_type="audio/wav",
                    modality="audio",
                    path=str(wav_path),
                    size_bytes=len(wav_bytes),
                    content_sha256="ab" * 32,
                ),
            ),
        ),
        CompilerCandidate(
            span_id="s2",
            relevance_score=0.95,
            voi_score=0.8,
            occurred_at_ns=200,
            occurred_at_iso="2026-12-26T00:01:00Z",
            claim_text="Dynamic contested image",
            has_conflict=True,
            media_atoms=(
                MediaAtom(
                    blob_id="i1",
                    media_type="image/jpeg",
                    modality="image",
                    path=str(img_path),
                    size_bytes=img_path.stat().st_size,
                    content_sha256="cd" * 32,
                ),
            ),
        ),
    ]
    consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*", "audio/*"}),
        max_tokens=10_000,
        ordering_profile="two_zone_radix",
    )
    compiled = compiler.compile("what happened?", cands, consumer)
    assert isinstance(compiled, CompiledContext)
    assert compiled.frames[0].zone == "prefix_stable"
    assert compiled.frames[1].zone == "recency_dynamic"

    m_strict = compile_to_openai_messages(compiled, question="q?", dialect="openai_strict")
    z1_parts = m_strict[1]["content"]
    assert isinstance(z1_parts, list)
    assert "ref=" not in str(z1_parts[0]["text"])
    aud_strict = next(p for p in z1_parts if isinstance(p, dict) and p.get("type") == "input_audio")
    aud_obj = aud_strict["input_audio"]
    assert isinstance(aud_obj, dict)
    assert aud_obj["data"] == base64.b64encode(wav_bytes).decode("ascii")

    m_sglang = compile_to_openai_messages(compiled, question="q?", dialect="sglang_omni")
    z1_sg = m_sglang[1]["content"]
    assert isinstance(z1_sg, list)
    assert any(isinstance(p, dict) and p.get("type") == "audio_url" for p in z1_sg)

    m_dash = compile_to_openai_messages(compiled, question="q?", dialect="dashscope_qwen_omni")
    z1_ds = m_dash[1]["content"]
    assert isinstance(z1_ds, list)
    aud_dash = next(p for p in z1_ds if isinstance(p, dict) and p.get("type") == "input_audio")
    aud_ds_obj = aud_dash["input_audio"]
    assert isinstance(aud_ds_obj, dict)
    assert str(aud_ds_obj["data"]).startswith("data:audio/wav;base64,")

    assert len(extract_multimodal_uuids(compiled)) == 2
    assert "Stable chronological audio" in compile_to_cascade_prompt(compiled)
    assert "client_content" in compile_to_realtime_payload(compiled, protocol="gemini_live")
    assert (
        compile_to_realtime_payload(compiled, protocol="openai_realtime")["type"]
        == "conversation.item.create"
    )
    mcp_res = compile_to_mcp_result(compiled)
    content = mcp_res["content"]
    structured = mcp_res["structuredContent"]
    assert isinstance(content, list)
    assert any(isinstance(item, dict) and item.get("type") == "audio" for item in content)
    assert isinstance(structured, dict) and structured["frame_count"] == 2


def test_modality_specific_l3_zoom_not_suppressed_by_affect_claim(tmp_path: Path) -> None:
    img_path = tmp_path / "box.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    with Memory(
        tmp_path / "zoom",
        embedder=_TinyTextEmbedder(),
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        rec = mem.add(img_path)
        mem._claim_graph.append_claims(
            "affect.test",
            "1.0.0",
            (
                ClaimDraft(
                    kind="derived_view",
                    subject_id=rec.id,
                    predicate="affective_episode",
                    object_value={"kind": "affective_episode", "text": "calm positive tone"},
                    confidence=0.8,
                    evidence_refs=(rec.id,),
                    valid_from_ns=10,
                ),
            ),
        )
        assert mem._unified_recall._span_needs_modality_zoom(rec.id) is True
        mem._claim_graph.append_claims(
            "vision.test",
            "1.0.0",
            (
                ClaimDraft(
                    kind="derived_view",
                    subject_id=rec.id,
                    predicate="vision_caption",
                    object_value={"kind": "vision_caption", "text": "blue box holding keys"},
                    confidence=0.9,
                    evidence_refs=(rec.id,),
                    valid_from_ns=20,
                ),
            ),
        )
        assert mem._unified_recall._span_needs_modality_zoom(rec.id) is False


def test_duplex_ack_playback_and_async_compile_context(tmp_path: Path) -> None:
    tracker = KVWindowTracker(max_tokens=1_000, low_tokens=600, system_prompt_tokens=100)
    tracker.add_unit(0, 150)
    tracker.add_unit(1, 200)
    tracker.add_unit(2, 180)
    removed = tracker.ack_playback(played_up_to_unit=0)
    assert removed == 2
    assert tracker.estimated_tokens == 250

    async def _run() -> None:
        sync_mem = Memory(tmp_path / "async", embedder=_TinyTextEmbedder())
        async with AsyncMemory(sync_mem) as amem:
            rec = await amem.add("keys are in the blue box beside the door")
            compiled = await amem.compile_context("where are keys?")
            assert compiled.frames
            assert compiled.frames[0].span_id == rec.id
            assert "efe_action" in compiled.metacognitive_state
            timeline = await amem.scan_timeline(anchor_span_id=rec.id, window=2)
            assert timeline

    asyncio.run(_run())


def test_smckp_deduplicates_media_by_sha256_across_spans() -> None:
    shared_sha = "ef" * 32
    cands = [
        CompilerCandidate(
            span_id="span_low",
            relevance_score=0.55,
            occurred_at_ns=100,
            claim_text="earlier session mention",
            media_atoms=(
                MediaAtom(
                    blob_id="b1",
                    media_type="image/png",
                    modality="image",
                    size_bytes=2048,
                    content_sha256=shared_sha,
                ),
            ),
        ),
        CompilerCandidate(
            span_id="span_high",
            relevance_score=0.92,
            occurred_at_ns=200,
            claim_text="exact match turn",
            media_atoms=(
                MediaAtom(
                    blob_id="b2",
                    media_type="image/png",
                    modality="image",
                    size_bytes=2048,
                    content_sha256=shared_sha,
                ),
            ),
        ),
    ]
    consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*"}),
        max_tokens=10_000,
        max_media_items=4,
    )
    compiler = OmniContextCompiler()
    compiled = compiler.compile("find photo", cands, consumer)
    assert compiled.budget_diagnostics["deduplicated_media"] == 1
    assert compiled.total_media_items == 1
    by_id = {f.span_id: f for f in compiled.frames}
    assert len(by_id["span_high"].media_atoms) == 1
    assert len(by_id["span_low"].media_atoms) == 0
    assert "[same media as span=span_high]" in (
        by_id["span_low"].claim_text or by_id["span_low"].pointer_text
    )


def test_smckp_consumer_aware_caps_and_real_preview_materialization(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "photo.png"
    Image.new("RGB", (640, 480), color=(40, 120, 200)).save(img_path, format="PNG")
    aud_path = tmp_path / "clip.wav"
    aud_path.write_bytes(b"RIFF0000WAVEfmt ")

    # Audio-only candidate must never be stranded at TIER_PREVIEW on vlm_only consumer.
    aud_cand = CompilerCandidate(
        span_id="aud_only",
        relevance_score=0.9,
        claim_text="harbor audio",
        media_atoms=(
            MediaAtom(
                blob_id="a1",
                media_type="audio/wav",
                modality="audio",
                path=str(aud_path),
                size_bytes=aud_path.stat().st_size,
                content_sha256="11" * 32,
            ),
        ),
    )
    vlm_cap = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*"}),
        max_tokens=4_000,
        max_media_items=4,
    )
    tiers, _ = allocate_rd_tiers([aud_cand], vlm_cap)
    assert tiers == [TIER_CLAIM]

    # Real preview JPEG materialization via ContactSheetPlugin when budget forces TIER_PREVIEW.
    with Memory(
        tmp_path / "prev_store",
        embedder=_TinyTextEmbedder(),
        settings=MemorySettings(minimum_relevance=0.0, enable_default_plugins=False),
    ) as mem:
        mem.register_plugin(ContactSheetPlugin())
        mem.add([img_path, "blue coastal panel"])
        tight_cap = ConsumerCapabilities(
            accepted_media_types=frozenset({"text/*", "image/*"}),
            max_tokens=260,
            max_media_items=2,
            ordering_profile="two_zone_radix",
        )
        compiled = mem.compile_context("coastal panel", limit=4, consumer=tight_cap)
        assert compiled.frames
        f0 = compiled.frames[0]
        assert f0.fidelity_tier == TIER_PREVIEW
        assert f0.media_atoms and f0.media_atoms[0].preview_bytes_path is not None
        prev_file = Path(f0.media_atoms[0].preview_bytes_path)
        assert prev_file.is_file() and prev_file.stat().st_size > 0
        msgs = compile_to_openai_messages(compiled, question="what color?")
        assert len(msgs) == 2
        user_content = msgs[1]["content"]
        assert isinstance(user_content, list)
        assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in user_content)

    # Voice companion excludes ContactSheetPlugin so no preview file is materialized.
    with Memory(
        tmp_path / "voice_store",
        embedder=_TinyTextEmbedder(),
        settings=MemorySettings(
            minimum_relevance=0.0,
            enable_default_plugins=False,
            device_profile="voice_companion",
        ),
    ) as vmem:
        vmem.register_plugin(ContactSheetPlugin())
        vmem.add([img_path, "blue coastal panel"])
        vcompiled = vmem.compile_context("coastal panel", limit=4, consumer=tight_cap)
        assert vcompiled.frames
        if vcompiled.frames[0].media_atoms:
            assert vcompiled.frames[0].media_atoms[0].preview_bytes_path is None


def test_two_zone_radix_keeps_media_chronological_in_single_user_message(tmp_path: Path) -> None:
    img_path = tmp_path / "m.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    cands = [
        CompilerCandidate(
            span_id="s_media_early",
            relevance_score=0.90,
            voi_score=0.60,
            occurred_at_ns=100,
            occurred_at_iso="2026-12-26T00:00:00Z",
            claim_text="early photo",
            media_atoms=(
                MediaAtom(
                    blob_id="m1",
                    media_type="image/png",
                    modality="image",
                    path=str(img_path),
                    size_bytes=img_path.stat().st_size,
                    content_sha256="22" * 32,
                ),
            ),
        ),
        CompilerCandidate(
            span_id="s_text_mid",
            relevance_score=0.80,
            occurred_at_ns=200,
            occurred_at_iso="2026-12-26T00:01:00Z",
            claim_text="middle note",
        ),
        CompilerCandidate(
            span_id="s_conflict_late",
            relevance_score=0.70,
            occurred_at_ns=300,
            occurred_at_iso="2026-12-26T00:02:00Z",
            claim_text="contested update",
            has_conflict=True,
        ),
    ]
    cap = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*"}),
        max_tokens=10_000,
        ordering_profile="two_zone_radix",
    )
    compiled = OmniContextCompiler().compile("q?", cands, cap)
    assert [f.span_id for f in compiled.frames] == [
        "s_media_early",
        "s_text_mid",
        "s_conflict_late",
    ]
    assert [f.zone for f in compiled.frames] == [
        "prefix_stable",
        "prefix_stable",
        "recency_dynamic",
    ]
    msgs = compile_to_openai_messages(compiled, question="q?", two_zone_prefix=True)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    parts = msgs[1]["content"]
    assert isinstance(parts, list)
    assert "ref=" not in str(parts[0]["text"])
    assert any("ref=" in str(p.get("text", "")) for p in parts if isinstance(p, dict))


def test_bl_fpmckp_foveal_cap_and_ca3_bundles() -> None:
    # 1. Foveal cap bounds TIER_NATIVE_RAW while keeping overflow images at TIER_PREVIEW.
    cands = [
        CompilerCandidate(
            span_id=f"img_{i}",
            relevance_score=0.95 - i * 0.05,
            claim_text=f"scene photo {i}",
            media_atoms=(
                MediaAtom(
                    blob_id=f"b{i}",
                    media_type="image/png",
                    modality="image",
                    size_bytes=2048,
                    content_sha256=f"{i:02x}" * 32,
                ),
            ),
        )
        for i in range(4)
    ]
    cap = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*"}),
        max_tokens=20_000,
        max_media_items=4,
        foveal_media_cap=2,
    )
    tiers, diag = allocate_rd_tiers(cands, cap)
    assert sum(1 for t in tiers if t == 3) == 2
    assert sum(1 for t in tiers if t == TIER_PREVIEW) == 2
    assert diag["foveal_media_used"] == 2
    assert diag["foveal_media_cap"] == 2

    # 2. Supersession dominance prevents upgrading stale span without its newer update.
    sup_cands = [
        CompilerCandidate(
            span_id="old_s",
            relevance_score=0.92,
            claim_text="meeting on Friday",
            occurred_at_ns=100,
        ),
        CompilerCandidate(
            span_id="new_s",
            relevance_score=0.70,
            claim_text="meeting moved to Tuesday",
            occurred_at_ns=200,
            supersedes_span_ids=("old_s",),
        ),
    ]
    compiled_sup = OmniContextCompiler().compile(
        "meeting?", sup_cands, ConsumerCapabilities(max_tokens=2_000)
    )
    by_id = {f.span_id: f for f in compiled_sup.frames}
    assert by_id["old_s"].bundle_kind == "supersession"
    assert by_id["new_s"].bundle_kind == "supersession"
    assert by_id["new_s"].fidelity_tier >= TIER_CLAIM
    assert by_id["old_s"].fidelity_tier >= TIER_CLAIM

    # 3. Cross-modal entity bridge lifts complementary modalities sharing an entity ID.
    bridge_cands = [
        CompilerCandidate(
            span_id="aud_s",
            relevance_score=0.75,
            claim_text="voice note mentioning badge 42",
            entity_ids=("alice",),
            media_atoms=(
                MediaAtom(
                    blob_id="a1", media_type="audio/mpeg", modality="audio", duration_ms=4000
                ),
            ),
        ),
        CompilerCandidate(
            span_id="img_s",
            relevance_score=0.72,
            claim_text="photo of badge 42",
            entity_ids=("alice",),
            media_atoms=(
                MediaAtom(blob_id="i1", media_type="image/png", modality="image", size_bytes=1024),
            ),
        ),
    ]
    compiled_br = OmniContextCompiler().compile(
        "alice badge?",
        bridge_cands,
        ConsumerCapabilities(
            accepted_media_types=frozenset({"text/*", "image/*", "audio/*"}),
            max_tokens=10_000,
            max_media_items=4,
        ),
    )
    assert compiled_br.budget_diagnostics["bridge_bundles"] == 1
    assert all(f.bundle_kind == "entity_bridge" for f in compiled_br.frames)

    # 4. Audio is protected from the visual foveal crowding cap (no visual contact-sheet fallback).
    av_cands = [
        CompilerCandidate(
            span_id="img_top",
            relevance_score=0.95,
            claim_text="top photo",
            media_atoms=(
                MediaAtom(
                    blob_id="iv1",
                    media_type="image/png",
                    modality="image",
                    size_bytes=1024,
                    content_sha256="aa" * 32,
                ),
            ),
        ),
        CompilerCandidate(
            span_id="aud_second",
            relevance_score=0.90,
            claim_text="important spoken note",
            media_atoms=(
                MediaAtom(
                    blob_id="au1",
                    media_type="audio/mpeg",
                    modality="audio",
                    duration_ms=4000,
                    content_sha256="bb" * 32,
                ),
            ),
        ),
        CompilerCandidate(
            span_id="img_overflow",
            relevance_score=0.80,
            claim_text="overflow photo",
            media_atoms=(
                MediaAtom(
                    blob_id="iv2",
                    media_type="image/png",
                    modality="image",
                    size_bytes=1024,
                    content_sha256="cc" * 32,
                ),
            ),
        ),
    ]
    av_tiers, av_diag = allocate_rd_tiers(
        av_cands,
        ConsumerCapabilities(
            accepted_media_types=frozenset({"text/*", "image/*", "audio/*"}),
            max_tokens=10_000,
            max_media_items=4,
            foveal_media_cap=1,
            max_audio_items=2,
        ),
    )
    assert av_tiers[0] == 3  # image uses the 1 visual foveal slot
    assert av_tiers[1] == 3  # audio still upgrades to TIER_NATIVE_RAW!
    assert av_tiers[2] == TIER_PREVIEW  # overflow image falls back to contact-sheet preview
    assert av_diag["foveal_media_used"] == 1
