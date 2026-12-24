"""Unit tests for VoI-STC, SpecDuplex-KV, Prefix-Frozen tools, BioVeil, and P1-P6 invariants."""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path

from sensemem import Blob, Memory
from sensemem.builtin_plugins.agentic_identity import (
    FaceObservationCue,
    VoiceObservationCue,
    fuse_identity_factors,
)
from sensemem.builtin_plugins.doa import DoASourceEstimate
from sensemem.builtin_plugins.policies import SalienceKVPagerPolicyPlugin
from sensemem.duplex import (
    KVWindowTracker,
    SpeculativePrefixStager,
    UnitRecord,
    UnitSpanLedger,
)
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.kernel.unified_recall import _redact_biometric_text
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.plugin_abi import (
    AgentToolContext,
    AssociativeQuery,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ToolSpec,
    TriggerTier,
)
from sensemem.settings import MemorySettings
from sensemem.types import Modality


class _FakeZoomPlugin:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._manifest = PluginManifest(
            plugin_id="test.lazy_zoom",
            version="1.0.0",
            capabilities=frozenset({"vision.lazy_detail"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="stream",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        self.calls.append(plugin_input.span_id)
        return PluginOutput(
            derived_views=(
                PluginDerivedView(
                    kind="lazy_ocr",
                    text="spare brass key inside blue metal toolbox",
                    evidence_refs=(plugin_input.span_id,),
                ),
            )
        )

    def close(self) -> None:
        pass


class _SimpleToolPlugin:
    def __init__(self, plugin_id: str, tool_name: str, allowed_phases: frozenset[str]) -> None:
        self._manifest = PluginManifest(
            plugin_id=plugin_id,
            version="1.0.0",
            capabilities=frozenset({f"cap.{tool_name}"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="agent_tool",
            tool_specs=(
                ToolSpec(
                    name=tool_name,
                    description=f"Tool {tool_name}",
                    input_schema={"type": "object", "properties": {}},
                    allowed_phases=allowed_phases,  # type: ignore[arg-type]
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def invoke_tool(
        self,
        tool_name: str,
        arguments: object,
        context: AgentToolContext,
    ) -> dict[str, object]:
        del arguments, context
        return {"ok": True, "tool": tool_name}

    def close(self) -> None:
        pass


class _DummyEmbedder:
    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "dummy-8"

    @property
    def embedding_space(self) -> str:
        return "test:dummy:8"

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple(tuple(1.0 if i == 0 else 0.0 for i in range(self._dim)) for _ in inputs)

    def close(self) -> None:
        pass


def test_anytime_l3_voi_gated_zoom_skips_when_decisive_and_zooms_when_uncertain(
    tmp_path: Path,
) -> None:
    png_1x1 = bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c49444154789c63f8cfc000000301010018dd8db00000000049454e44ae426082"
    )
    zoom_plugin = _FakeZoomPlugin()
    with Memory(
        tmp_path,
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        mem.register_plugin(zoom_plugin, enqueue_backfill=False)
        mem.add("unique telescope calibration note on bench alpha")
        mem.add(
            (
                "blue toolbox entry photo near doorway",
                Blob(png_1x1, media_type="image/png", name="toolbox.png"),
            )
        )

        # Text-only decisive query MUST skip L3 zoom at standard VoI threshold 0.35.
        mem.search_context(
            AssociativeQuery(
                text="unique telescope calibration note on bench alpha",
                max_tier="L3",
                voi_zoom_threshold=0.35,
            )
        )
        assert zoom_plugin.calls == []
        tel1 = mem._unified_recall.last_search_telemetry
        assert tel1 is not None
        assert tel1.stopped_at_tier != "L3"

        # Image-bearing query with missing derived_view escalates to L3 zoom.
        mem.search_context(
            AssociativeQuery(
                text="blue toolbox",
                max_tier="L3",
                voi_zoom_threshold=0.35,
            )
        )
        assert len(zoom_plugin.calls) == 1
        tel2 = mem._unified_recall.last_search_telemetry
        assert tel2 is not None
        assert tel2.stopped_at_tier == "L3"


def test_stc_retroactive_salience_respects_lookback_and_decay(tmp_path: Path) -> None:
    with Memory(
        tmp_path,
        settings=MemorySettings(enable_default_plugins=False),
    ) as mem:
        sched: SalienceBudgetScheduler = mem._salience
        base_ns = 10_000_000_000_000
        sched.record_span_salience("sp_near", 0.1, now_ns=base_ns)
        sched.record_span_salience("sp_mid", 0.1, now_ns=base_ns)
        sched.record_span_salience("sp_far", 0.1, now_ns=base_ns)
        sched.record_span_salience("sp_anchor", 0.2, now_ns=base_ns)

        sched.propagate_synaptic_capture(
            "sp_anchor",
            1.0,
            candidate_spans=[
                ("sp_near", base_ns - 60_000_000_000),  # 1 min ago
                ("sp_mid", base_ns - 300_000_000_000),  # 5 min ago
                ("sp_far", base_ns - 3_600_000_000_000),  # 1 hour ago (> 600s lookback)
            ],
            anchor_time_ns=base_ns,
            now_ns=base_ns + 1_000,
        )
        s_near = sched.get_salience("sp_near")
        s_mid = sched.get_salience("sp_mid")
        s_far = sched.get_salience("sp_far")
        assert s_near is not None and s_mid is not None and s_far is not None
        assert s_near.boost_score > s_mid.boost_score > 0.0
        assert s_far.boost_score == 0.0


def test_speculative_prefix_stager_stability_and_pivot_cancellation(tmp_path: Path) -> None:
    with Memory(tmp_path, settings=MemorySettings(enable_default_plugins=False)) as mem:
        mem.add("blue toolbox contains the spare house key by the front door")
        mem.add("friday dinner reservation moved to italian bistro downtown")
        stager = SpeculativePrefixStager(mem, min_score=0.1)

        p1 = stager.observe_prefix("blue toolbox", speech_epoch=1)
        assert p1.status == "staging"
        assert p1.staged_span_ids

        p2 = stager.observe_prefix("blue toolbox spare key", speech_epoch=1)
        assert p2.status == "ready_to_inject"
        assert p2.stability >= 0.5

        # Sharp mid-utterance pivot discards old staged hits and flags supersession.
        p3 = stager.observe_prefix("friday dinner reservation bistro", speech_epoch=1)
        assert p3.status == "pivoted_cancelled"
        assert p3.supersedes_injected is True


def test_speculative_prefix_stager_detects_top1_displacement_with_shared_tail(
    tmp_path: Path,
) -> None:
    with Memory(tmp_path, settings=MemorySettings(enable_default_plugins=False)) as mem:
        mem.add("alpha spare key toolbox entry hallway")
        mem.add("beta laptop charger backpack entry hallway")
        mem.add("shared hallway note one")
        mem.add("shared hallway note two")
        stager = SpeculativePrefixStager(mem, min_score=0.0, limit=4)

        p1 = stager.observe_prefix("alpha spare key hallway", speech_epoch=10)
        assert p1.status == "staging"
        # Displace top-1 completely out of top-2 while keeping tail items overlapping.
        p2 = stager.observe_prefix("beta laptop charger backpack", speech_epoch=10)
        assert p2.status == "pivoted_cancelled"


def test_kv_window_tracker_causal_salience_and_non_contiguous_span_ledger() -> None:
    policy = SalienceKVPagerPolicyPlugin(strategy="salience_aware")
    tracker = KVWindowTracker(max_tokens=100, low_tokens=50, paging_policy=policy)
    assert tracker.add_unit(0, 30, salience=0.95) is None
    assert tracker.add_unit(1, 30, salience=0.05) is None
    assert tracker.add_unit(2, 30, salience=0.10) is None
    eviction = tracker.add_unit(3, 30, salience=0.90)
    assert eviction is not None
    # High-salience unit 0 must survive while low-salience units 1 & 2 are evicted first.
    assert 0 not in eviction.evicted_units
    assert 1 in eviction.evicted_units

    # Non-contiguous eviction MUST NOT mark unit-0's span evicted.
    ledger = UnitSpanLedger("s")
    for uid in (0, 1, 2, 3):
        ledger.record_unit(
            UnitRecord(
                unit_index=uid,
                mono_start_ns=uid * 100,
                mono_end_ns=(uid + 1) * 100,
                wall_utc_ns=uid * 100,
                approx_kv_tokens=30,
                has_audio=True,
                video_frame_count=0,
            )
        )
    ledger.mark_span([0], "sp_a", mono_start_ns=0, mono_end_ns=100)
    ledger.mark_span([1], "sp_b", mono_start_ns=100, mono_end_ns=200)
    ledger.mark_span([2], "sp_c", mono_start_ns=200, mono_end_ns=300)
    evicted_spans = ledger.mark_evicted([0, 2])
    assert "sp_a" in evicted_spans and "sp_c" in evicted_spans
    assert "sp_b" not in evicted_spans
    meta_b = ledger.get_span_meta("sp_b")
    assert meta_b is not None and meta_b.evicted is False


def test_prefix_frozen_tool_projector_and_meta_invoke_phase_guard(tmp_path: Path) -> None:
    with Memory(tmp_path, settings=MemorySettings(enable_default_plugins=False)) as mem:
        mem.register_plugin(
            _SimpleToolPlugin("p.z", "zeta_write", frozenset({"listening"})),
            enqueue_backfill=False,
        )
        mem.register_plugin(
            _SimpleToolPlugin("p.a", "alpha_read", frozenset({"listening", "speaking"})),
            enqueue_backfill=False,
        )
        projector = mem.tool_projector(progressive_disclosure_threshold=1)
        defs_listen = projector.project_definitions(phase="listening")
        defs_speak = projector.project_definitions(phase="speaking")
        # Token-0 tool prefix is byte-identical across phase transitions!
        assert json.dumps(defs_listen, sort_keys=True) == json.dumps(defs_speak, sort_keys=True)

        # Meta-invocation through sensemem_invoke_plugin CANNOT bypass listening-only phase guard!
        ok, payload = projector.execute_tool(
            "sensemem_invoke_plugin",
            {"tool_name": "zeta_write", "arguments": {}},
            AgentToolContext(memory=mem, stream_id="s", phase="speaking"),
        )
        assert ok is False
        assert payload["reason"] == "phase_restricted"


def test_multispeaker_bipartite_identity_and_bioveil_coreference() -> None:
    faces = (
        FaceObservationCue(cluster_id="face_a", similarity=0.95, visual_azimuth_deg=-30.0),
        FaceObservationCue(cluster_id="face_b", similarity=0.94, visual_azimuth_deg=30.0),
    )
    voices = (
        VoiceObservationCue(cluster_id="voice_a", similarity=0.92, azimuth_deg=-28.0),
        VoiceObservationCue(cluster_id="voice_b", similarity=0.91, azimuth_deg=32.0),
    )
    doa_sources = (
        DoASourceEstimate(azimuth_deg=-28.0, confidence=0.95, power_ratio=0.8, in_fov=True),
        DoASourceEstimate(azimuth_deg=32.0, confidence=0.94, power_ratio=0.8, in_fov=True),
        DoASourceEstimate(azimuth_deg=140.0, confidence=0.90, power_ratio=0.75, in_fov=False),
    )
    fused = fuse_identity_factors(faces=faces, voices=voices, doa_sources=doa_sources)
    by_face = {h.face_cluster_id: h.voice_cluster_id for h in fused if h.face_cluster_id}
    assert by_face["face_a"] == "voice_a"
    assert by_face["face_b"] == "voice_b"
    off_screen = [h for h in fused if not h.in_fov]
    assert len(off_screen) == 1 and off_screen[0].face_cluster_id is None

    # BioVeil preserves multi-party coreference while redacting real names & IDs.
    pmap: dict[str, str] = {}
    out1 = _redact_biometric_text(
        "Alice handed the key to Bob near face_1", ("Alice", "Bob"), pseudonym_map=pmap
    )
    out2 = _redact_biometric_text(
        "Bob told Alice where it was", ("Alice", "Bob"), pseudonym_map=pmap
    )
    assert "Alice" not in out1 and "Bob" not in out1 and "face_1" not in out1
    alice_tok = pmap["alice"]
    bob_tok = pmap["bob"]
    face_tok = pmap["face_1"]
    assert alice_tok != bob_tok and alice_tok != face_tok and bob_tok != face_tok
    assert f"{alice_tok} handed the key to {bob_tok} near {face_tok}" == out1
    assert out2 == f"{bob_tok} told {alice_tok} where it was"


def test_six_principles_kernel_architecture_invariants() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    kernel_dir = repo_root / "src" / "sensemem" / "kernel"
    forbidden_prefixes = (
        "sensemem.prompts",
        "sensemem.benchmarks",
        "torch",
        "transformers",
        "av",
        "cv2",
    )
    for py_file in kernel_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"P2 violation in {py_file.name}: imports {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"P2 violation in {py_file.name}: imports {alias.name}"
                    )
    bridge_src = (kernel_dir / "memory_bridge.py").read_text(encoding="utf-8")
    assert "DELETE FROM event_spans" not in bridge_src, "P1 violation: raw DELETE on event_spans"
