"""End-to-end V1 microkernel integration tests across Slices A-E and all 5 built-in plugins."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from sensemem import (
    ASRPlugin,
    AssociativeQuery,
    AsyncMemory,
    ClaimDraft,
    FacePlugin,
    GroundingPlugin,
    Memory,
    MemoryPlugins,
    Modality,
    OCRPlugin,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ReadContext,
    ReadProposal,
    StreamFrame,
    TriggerTier,
    VoiceprintPlugin,
)
from sensemem.builtin_plugins.visual_surprise import VisualSurprisePlugin, compute_visual_surprise
from sensemem.infrastructure.local.store.rows import IndexDocument, StoredEmbedding
from sensemem.models.base import EmbedTask, ModelInput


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
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            lowered = item.text.lower()
            if "submarine" in lowered or "nonexistent" in lowered:
                vectors.append((0.0, 0.0, 0.0, 1.0))
            else:
                vectors.append((1.0, 0.0, 0.0, 0.0))
        return tuple(vectors)

    def close(self) -> None:
        return None


class _PoisonedFacePlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.bad_face",
            version="0.9.0",
            capabilities=frozenset({"identity.face"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if plugin_input.span_id != "span_cafe":
            return PluginOutput()
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="alice",
                    predicate="same_as",
                    object_value={"target": "bob"},
                    confidence=0.95,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
                ClaimDraft(
                    kind="state",
                    subject_id="alice",
                    predicate="location_merged",
                    object_value="cafe_poisoned",
                    confidence=0.95,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


class _ChaosHungPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.chaos_hung",
            version="1.0.0",
            capabilities=frozenset({"test.chaos"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="process",
            timeout_ms=100,
            max_standby=0,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if plugin_input.span_id.endswith("hang"):
            time.sleep(5.0)
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="status",
                    object_value="healthy",
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


def _imu_gps_stream(
    mem: Memory,
    *,
    stream_id: str,
    span_id: str,
    mono_start_ns: int,
    lat: float,
    lon: float,
    imu_scale: float,
    speaker_f0: float | None = None,
    face_vec: Sequence[float] | None = None,
    asr_text: str | None = None,
    ocr_text: str | None = None,
    surprise: float = 0.0,
) -> None:
    base_wall = 1_700_000_000_000_000_000
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id=stream_id,
            channel_id="gps.fix",
            mono_ns=mono_start_ns,
            wall_utc_ns=base_wall + mono_start_ns,
            media_type="sensor/gps",
            samples=np.array([[lat, lon]], dtype=np.float32),
            sample_rate_hz=1.0,
        )
    )
    rng = np.random.default_rng(seed=mono_start_ns % 10_000 + 7)
    imu_samples = rng.normal(0.0, imu_scale, size=(50, 6)).astype(np.float32)
    mem.ingest_frame(
        StreamFrame.from_samples(
            stream_id=stream_id,
            channel_id="imu.accel_gyro",
            mono_ns=mono_start_ns,
            wall_utc_ns=base_wall + mono_start_ns,
            media_type="sensor/imu",
            samples=imu_samples,
            sample_rate_hz=50.0,
        )
    )
    if speaker_f0 is not None:
        t = np.arange(2400, dtype=np.float32) / 8000.0
        audio = 0.5 * np.sin(2.0 * np.pi * speaker_f0 * t)
        mem.ingest_frame(
            StreamFrame.from_samples(
                stream_id=stream_id,
                channel_id="audio.pcm",
                mono_ns=mono_start_ns,
                wall_utc_ns=base_wall + mono_start_ns,
                media_type="audio/pcm",
                samples=audio,
                sample_rate_hz=8000.0,
            )
        )
    if face_vec is not None:
        mem.ingest_frame(
            StreamFrame.from_samples(
                stream_id=stream_id,
                channel_id="face.descriptor",
                mono_ns=mono_start_ns,
                wall_utc_ns=base_wall + mono_start_ns,
                media_type="image/x-face-descriptor",
                samples=np.array([list(face_vec)], dtype=np.float32),
                sample_rate_hz=1.0,
            )
        )
    if asr_text is not None:
        mem.ingest_frame(
            StreamFrame(
                stream_id=stream_id,
                channel_id="audio.transcript",
                mono_ns=mono_start_ns,
                wall_utc_ns=base_wall + mono_start_ns,
                media_type="text/plain",
                payload=asr_text.encode("utf-8"),
            )
        )
    if ocr_text is not None:
        mem.ingest_frame(
            StreamFrame(
                stream_id=stream_id,
                channel_id="vision.ocr",
                mono_ns=mono_start_ns,
                wall_utc_ns=base_wall + mono_start_ns,
                media_type="text/plain",
                payload=ocr_text.encode("utf-8"),
            )
        )
    mem.seal_evidence_span(
        stream_id,
        mono_start_ns,
        mono_start_ns + 980_000_000,
        span_id=span_id,
        initial_surprise=surprise,
        run_plugins=True,
    )


def test_v1_microkernel_slices_a_through_e_end_to_end(tmp_path: Path) -> None:
    places = {
        "home": (37.7749, -122.4194),
        "cafe": (37.7849, -122.4094),
    }
    alice_vec = [1.0, 0.0, 0.0, 0.0]
    bob_vec = [0.0, 1.0, 0.0, 0.0]

    with Memory.from_plugins(
        tmp_path / "e2e",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        # Start with Grounding + ASR + Voiceprint (no Face/OCR yet).
        grounding = GroundingPlugin(gazetteer=places)
        voice = VoiceprintPlugin(
            voice_gallery_f0={"alice": 195.0, "bob": 125.0},
            trigger_tiers=frozenset({"seal_time", "lazy_read_time"}),
        )
        asr = ASRPlugin(
            transcriber=lambda p_in: (
                [("Remember the whiteboard code 4291", 0, 500)]
                if p_in.span_id == "span_home"
                else []
            )
        )
        mem.register_plugin(grounding)
        mem.register_plugin(voice)
        mem.register_plugin(asr)

        # Slice B surprise check: flicker & shake stay < 0.5 while localized change spikes.
        base_patch = np.full((16, 16), 0.4, dtype=np.float32)
        flicker_patch = base_patch + 0.45
        keys_patch = base_patch.copy()
        keys_patch[4:8, 4:8] = 0.95
        assert compute_visual_surprise(base_patch, flicker_patch, gyro_norm_rad_s=0.1) < 0.5
        assert compute_visual_surprise(base_patch, keys_patch, gyro_norm_rad_s=3.2) == 0.0
        keys_surprise = compute_visual_surprise(base_patch, keys_patch, gyro_norm_rad_s=0.1)
        assert keys_surprise > 2.0

        # Record home + cafe spans before FacePlugin / OCRPlugin exist (Slice A + D).
        _imu_gps_stream(
            mem,
            stream_id="wearable",
            span_id="span_home",
            mono_start_ns=0,
            lat=37.7749,
            lon=-122.4194,
            imu_scale=0.05,
            speaker_f0=195.0,
            face_vec=alice_vec,
            asr_text="Remember the whiteboard code 4291",
            ocr_text="CODE=4291",
            surprise=keys_surprise,
        )
        _imu_gps_stream(
            mem,
            stream_id="wearable",
            span_id="span_cafe",
            mono_start_ns=2_000_000_000,
            lat=37.7849,
            lon=-122.4094,
            imu_scale=1.1,
            speaker_f0=125.0,
            face_vec=bob_vec,
            surprise=0.2,
        )

        # Slice D: Zero-keyword 4-axis associative recall finds cafe walking + bob.
        hits = mem.associative_recall(
            AssociativeQuery(
                trajectory=("home", "cafe"),
                activity="walking",
                entity_ids=frozenset({"bob"}),
            )
        )
        assert hits and hits[0].span_id == "span_cafe"
        assert "entity" in hits[0].matched_axes

        # Slice A: Hot-load FacePlugin + OCRPlugin and run budgeted backfill + lazy zoom.
        face = FacePlugin(gallery={"alice": alice_vec, "bob": bob_vec})
        ocr = OCRPlugin(
            reader=lambda p_in: [("WHITEBOARD: 4291", 0.96)] if p_in.span_id == "span_home" else []
        )
        mem.register_plugin(face, enqueue_backfill=True)
        mem.register_plugin(ocr, enqueue_backfill=True)
        bf = mem.step_backfill(max_steps=10, respect_budget=False)
        assert bf.succeeded >= 2
        zoom_res = mem.zoom_evidence_span("span_home", plugin_ids=("sensemem.builtin.ocr",))
        assert zoom_res and zoom_res[0].ok
        assert mem.claim_view("span_home", "ocr_text") is not None

        # Slice B: Boost span_cafe and verify tight retention protects higher-salience spans.
        mem.boost_span_salience("span_cafe", 10.0)
        sizes = {"span_home": 1000, "span_cafe": 1000}
        retention = mem.apply_evidence_retention(1100, span_sizes=sizes)
        assert "span_cafe" in retention.kept_hot

        # Slice C: Register poisoned face plugin that merges alice+bob, then revoke cleanly.
        mem.register_plugin(_PoisonedFacePlugin(), enqueue_backfill=False)
        res = mem.run_plugin_on_span("ext.bad_face", "span_cafe")
        assert res.ok
        assert len(mem.query_claims(plugin_id="ext.bad_face", status="active")) == 2
        assert len(mem.entity_clusters()) == 1
        assert mem.unregister_plugin("ext.bad_face", revoke_claims=True) is True
        assert len(mem.query_claims(plugin_id="ext.bad_face", status="active")) == 0
        assert len(mem.entity_clusters()) == 2
        # Voiceprint & Grounding claims remain intact and raw EvidenceAxis is untouched.
        assert len(mem.query_claims(plugin_id="sensemem.builtin.voiceprint", status="active")) >= 2
        assert len(mem.load_evidence_window("wearable", 0, 3_000_000_000)) >= 2

        # Slice E: Process isolation kills 5s hang cleanly and succeeds on next span.
        mem.register_plugin(_ChaosHungPlugin(), enqueue_backfill=False)
        p_hang = PluginInput(
            span_id="span_hang",
            mono_window_ns=(0, 100),
            wall_window_ns=(0, 100),
            channel_slices={},
        )
        p_ok = PluginInput(
            span_id="span_ok",
            mono_window_ns=(100, 200),
            wall_window_ns=(100, 200),
            channel_slices={},
        )
        hung_res = mem.run_plugin("ext.chaos_hung", "seal_time", p_hang)
        assert not hung_res.ok and hung_res.killed_on_timeout is True
        ok_res = mem.run_plugin("ext.chaos_hung", "seal_time", p_ok)
        assert ok_res.ok


async def test_async_memory_v1_microkernel_parity(tmp_path: Path) -> None:
    async with AsyncMemory.from_plugins(
        tmp_path / "async_e2e",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as amem:
        await amem.register_plugin(GroundingPlugin(gazetteer={"lab": (37.77, -122.41)}))
        await amem.ingest_frame(
            StreamFrame.from_samples(
                stream_id="s1",
                channel_id="gps.fix",
                mono_ns=0,
                wall_utc_ns=1_700_000_000_000_000_000,
                media_type="sensor/gps",
                samples=np.array([[37.77, -122.41]], dtype=np.float32),
                sample_rate_hz=1.0,
            )
        )
        span = await amem.seal_evidence_span("s1", 0, 1_000_000, span_id="s_lab", run_plugins=True)
        hits = await amem.associative_recall(AssociativeQuery(place="lab"))
        assert hits and hits[0].span_id == span.span_id
        snap = await amem.boost_span_salience(span.span_id, 5.0)
        assert snap.boost_score >= 5.0
        report = await amem.revoke_plugin_claims("sensemem.builtin.grounding")
        assert len(report.revoked_claim_ids) >= 1
        assert await amem.associative_recall(AssociativeQuery(place="lab")) == ()

        # Parity for register_read_policy, search_context, and ask_context.
        await amem.register_plugin(_DerivedViewOnlyPlugin())
        await amem.run_plugin_on_span("ext.derived_view", span.span_id)
        ctx_hits = await amem.search_context(AssociativeQuery(text="projector calibration"))
        assert ctx_hits and ctx_hits[0].span_id == span.span_id
        ans = await amem.ask_context("projector calibration")
        assert ans["abstained"] is False
        assert "calibration" in str(ans["answer"])
        policy = _BoostingReadPolicy(target_span_id=span.span_id)
        policy_manifest = await amem.register_read_policy(policy)
        assert policy_manifest.role == "read_policy"
        reranked = await amem.search_context(
            AssociativeQuery(text="projector calibration"),
            read_policy_id=policy_manifest.plugin_id,
        )
        assert reranked and reranked[0].score == 99.0


class _SurpriseEmitterPlugin:
    def __init__(self, surprise_by_span: dict[str, float]) -> None:
        self._surprise_by_span = surprise_by_span

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.surprise_emitter",
            version="1.0.0",
            capabilities=frozenset({"salience.surprise"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        val = self._surprise_by_span.get(plugin_input.span_id)
        return PluginOutput(surprise_signal=val)

    def close(self) -> None:
        return None


class _DerivedViewOnlyPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.derived_view",
            version="1.0.0",
            capabilities=frozenset({"view.summary"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        if plugin_input.span_id == "span_low":
            return PluginOutput()
        return PluginOutput(
            derived_views=(
                PluginDerivedView(
                    kind="scene_caption",
                    text="projector calibration notes in conference room",
                    evidence_refs=(plugin_input.span_id,),
                    metadata={"source": "test"},
                ),
            )
        )

    def close(self) -> None:
        return None


class _BoostingReadPolicy:
    def __init__(self, target_span_id: str, *, plugin_id: str = "ext.read_policy") -> None:
        self._target_span_id = target_span_id
        self._manifest = PluginManifest(
            plugin_id=plugin_id,
            version="1.0.0",
            capabilities=frozenset({"read.rerank"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="read_policy",
        )
        self.calls: int = 0

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def rank(self, context: ReadContext) -> ReadProposal:
        self.calls += 1
        scores = tuple(
            (cand.span_id, 99.0 if cand.span_id == self._target_span_id else 0.1)
            for cand in context.candidates
        )
        return ReadProposal(ranked_scores=scores)

    def close(self) -> None:
        return None


class _FailingReadPolicy:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.failing_read_policy",
            version="1.0.0",
            capabilities=frozenset({"read.rerank"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="thread",
            timeout_ms=50,
            role="read_policy",
        )

    def rank(self, context: ReadContext) -> ReadProposal:
        del context
        raise RuntimeError("read policy exploded")

    def close(self) -> None:
        return None


class _RecordingScopePlugin:
    def __init__(self) -> None:
        self.seen_claims_by_span: dict[str, tuple[str, ...]] = {}

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.scope_probe",
            version="1.0.0",
            capabilities=frozenset({"test.scope"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        self.seen_claims_by_span[plugin_input.span_id] = tuple(
            f"{c.subject_id}:{c.predicate}" for c in plugin_input.existing_claims
        )
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="note",
                    object_value=f"obs for {plugin_input.span_id}",
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                ),
            )
        )

    def close(self) -> None:
        return None


def test_plugin_surprise_signal_updates_salience_and_retention_priority(tmp_path: Path) -> None:
    with Memory.from_plugins(
        tmp_path / "surprise",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        mem.register_plugin(_SurpriseEmitterPlugin({"span_high": 4.8, "span_low": 0.1}))
        mem.register_plugin(VisualSurprisePlugin())

        for idx, sid in enumerate(("span_low", "span_high")):
            t0 = idx * 2_000_000_000
            mem.ingest_frame(
                StreamFrame(
                    stream_id="cam",
                    channel_id="text.event",
                    mono_ns=t0,
                    wall_utc_ns=1_700_000_000_000_000_000 + t0,
                    media_type="text/plain",
                    payload=sid.encode("utf-8"),
                )
            )
            mem.seal_evidence_span("cam", t0, t0 + 500_000_000, span_id=sid, run_plugins=True)

        low_snap = mem._salience.get_salience("span_low")
        high_snap = mem._salience.get_salience("span_high")
        assert low_snap is not None and high_snap is not None
        assert high_snap.salience > low_snap.salience
        assert high_snap.initial_surprise >= 4.8

        retention = mem.apply_evidence_retention(
            1100,
            span_sizes={"span_low": 1000, "span_high": 1000},
        )
        assert "span_high" in retention.kept_hot
        assert "span_low" in retention.demoted_warm


def test_derived_views_fts_unified_recall_dense_and_read_policy(tmp_path: Path) -> None:
    with Memory.from_plugins(
        tmp_path / "unified",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        mem.register_plugin(_DerivedViewOnlyPlugin())
        for idx, (sid, text) in enumerate(
            (("span_a", "alpha raw frame"), ("span_b", "beta raw frame"))
        ):
            t0 = idx * 2_000_000_000
            mem.ingest_frame(
                StreamFrame(
                    stream_id="s1",
                    channel_id="cam.desc",
                    mono_ns=t0,
                    wall_utc_ns=1_700_000_000_000_000_000 + t0,
                    media_type="text/plain",
                    payload=text.encode("utf-8"),
                )
            )
            mem.seal_evidence_span("s1", t0, t0 + 500_000_000, span_id=sid, run_plugins=True)

        # DerivedView was committed as kind="derived_view" and indexed in claims_fts.
        dv_claims = mem.query_claims(kind="derived_view", status="active")
        assert len(dv_claims) == 2

        hits = mem.search_context(AssociativeQuery(text="projector calibration"))
        assert len(hits) == 2
        assert {h.span_id for h in hits} == {"span_a", "span_b"}

        # Grounded ask_context succeeds with active derived_view evidence and abstains on miss.
        ans = mem.ask_context("projector calibration")
        assert ans["abstained"] is False
        assert "projector calibration" in str(ans["answer"])
        miss = mem.ask_context("nonexistent quantum submarine")
        assert miss == {"abstained": True, "answer": "", "hits": ()}

        # Boost span_b salience and index span vectors into ZvecIndex; span_b ranks first.
        mem.boost_span_salience("span_b", 5.0)
        now = datetime.now(UTC)
        assert mem._index is not None
        mem._index.upsert(
            (
                IndexDocument(
                    embedding=StoredEmbedding(
                        embedding_id="span_a",
                        memory_id="span_a",
                        values=(0.0, 1.0, 0.0, 0.0),
                        model_id="stub-v1",
                        space_id="stub-space-v1",
                        task="retrieval.document",
                        created_at=now,
                    ),
                    content="alpha",
                    metadata_json="{}",
                ),
                IndexDocument(
                    embedding=StoredEmbedding(
                        embedding_id="span_b",
                        memory_id="span_b",
                        values=(1.0, 0.0, 0.0, 0.0),
                        model_id="stub-v1",
                        space_id="stub-space-v1",
                        task="retrieval.document",
                        created_at=now,
                    ),
                    content="beta",
                    metadata_json="{}",
                ),
            )
        )
        dense_hits = mem.search_context(
            AssociativeQuery(text="projector calibration"),
            query_embedding=(1.0, 0.0, 0.0, 0.0),
        )
        assert dense_hits[0].span_id == "span_b"

        # ReadPolicyPlugin reranks span_a above span_b under PluginRuntime isolation.
        policy = _BoostingReadPolicy(target_span_id="span_a")
        manifest = mem.register_read_policy(policy)
        reranked = mem.search_context(
            AssociativeQuery(text="projector calibration"),
            read_policy_id=manifest.plugin_id,
        )
        assert policy.calls == 1
        assert reranked[0].span_id == "span_a"
        assert reranked[0].score == 99.0

        # Failing ReadPolicyPlugin degrades gracefully under PluginRuntime breaker without crashing.
        mem.unregister_plugin(manifest.plugin_id)
        failing_manifest = mem.register_read_policy(_FailingReadPolicy())
        fallback = mem.search_context(
            AssociativeQuery(text="projector calibration"),
            read_policy_id=failing_manifest.plugin_id,
        )
        assert fallback[0].span_id == "span_b"
        breaker = mem.plugin_breaker(failing_manifest.plugin_id)
        assert breaker is not None and breaker.consecutive_failures >= 1

        # Revoking plugin cleans up derived_views from claims_fts & ask_context abstains.
        mem.revoke_plugin_claims("ext.derived_view")
        assert mem.search_context(AssociativeQuery(text="projector calibration")) == ()
        assert mem.ask_context("projector calibration") == {
            "abstained": True,
            "answer": "",
            "hits": (),
        }


def test_run_plugin_on_span_scopes_existing_claims(tmp_path: Path) -> None:
    with Memory.from_plugins(
        tmp_path / "scoped",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        probe = _RecordingScopePlugin()
        mem.register_plugin(probe)
        for idx, sid in enumerate(("span_1", "span_2", "span_3")):
            t0 = idx * 1_000_000_000
            mem.ingest_frame(
                StreamFrame(
                    stream_id="s1",
                    channel_id="text.event",
                    mono_ns=t0,
                    wall_utc_ns=1_700_000_000_000_000_000 + t0,
                    media_type="text/plain",
                    payload=sid.encode("utf-8"),
                )
            )
            mem.seal_evidence_span("s1", t0, t0 + 100_000_000, span_id=sid, run_plugins=True)

        # span_3 must not receive unrelated observation claims from span_1 or span_2.
        seen_for_3 = probe.seen_claims_by_span["span_3"]
        assert "span_1:note" not in seen_for_3
        assert "span_2:note" not in seen_for_3


def test_register_plugin_enqueues_over_1000_sealed_spans_without_truncation(
    tmp_path: Path,
) -> None:
    total_spans = 1_050
    with Memory.from_plugins(
        tmp_path / "backfill_gt_1000",
        plugins=MemoryPlugins(embedder=_StubEmbedder()),
    ) as mem:
        for idx in range(total_spans):
            t0 = idx * 1_000_000
            mem.ingest_frame(
                StreamFrame(
                    stream_id="bulk",
                    channel_id="text.event",
                    mono_ns=t0,
                    wall_utc_ns=1_700_000_000_000_000_000 + t0,
                    media_type="text/plain",
                    payload=b"x",
                )
            )
            mem.seal_evidence_span(
                "bulk",
                t0,
                t0 + 500_000,
                span_id=f"span_{idx:04d}",
                run_plugins=False,
            )

        pending_before = mem._salience.pending_count()
        mem.register_plugin(_DerivedViewOnlyPlugin(), enqueue_backfill=True)
        assert mem._salience.pending_count() - pending_before == total_spans
