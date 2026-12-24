"""Behavioral tests for Wave 2: Everything-is-a-Plugin ABI, PolicyPlugins, and ToolProjector."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path

from sensemem import Memory
from sensemem.builtin_plugins.mcp_adapter import MCPPluginAdapter
from sensemem.builtin_plugins.policies import (
    DEFAULT_CONFLICT_POLICY_ID,
    DEFAULT_KV_PAGING_POLICY_ID,
    DEFAULT_PROACTIVE_GATE_POLICY_ID,
    DEFAULT_SPAN_CUTTER_POLICY_ID,
    BLCICMRConsolidationPlugin,
    PhaseVoIGatePolicyPlugin,
    SalienceKVPagerPolicyPlugin,
)
from sensemem.configuration import MemorySpec, PluginConfig, build_memory_composition
from sensemem.content import AssetRef
from sensemem.duplex import DuplexMemorySession, DuplexSessionConfig, KVWindowTracker
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.models.minicpm_o5_realtime import (
    DuplexServerEvent,
    DuplexUnitInput,
    SessionCreatedEvent,
    SpokenDeltaEvent,
    SpokenEndEvent,
    ToolCallDoneEvent,
)
from sensemem.perception import SpeechAnalysis
from sensemem.plugin_abi import (
    AgentToolContext,
    ClaimDraft,
    ConflictPolicyTier,
    PluginInput,
    PluginManifest,
    PluginOutput,
    PolicyKind,
    StreamFrame,
    ToolSpec,
    TriggerTier,
)
from sensemem.tools import ToolDefinition
from sensemem.types import Modality


class _MiniEmbedder:
    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def embedding_model(self) -> str:
        return "mini-4"

    @property
    def embedding_space(self) -> str:
        return "mini:4"

    @property
    def embedding_dimension(self) -> int:
        return 4

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple((1.0, 0.0, 0.0, 0.0) for _ in inputs)

    def close(self) -> None:
        pass


class _FakeTransport:
    def __init__(self) -> None:
        self.connected_tools: tuple[ToolDefinition, ...] = ()
        self.tool_results: list[tuple[str, str]] = []
        self._queue: asyncio.Queue[DuplexServerEvent | None] = asyncio.Queue()

    async def connect(self, *, tools: Sequence[ToolDefinition] = ()) -> SessionCreatedEvent:
        self.connected_tools = tuple(tools)
        return SessionCreatedEvent(session_id="sess_plugin", metrics={})

    async def send_unit(self, unit: DuplexUnitInput) -> None:
        del unit

    async def send_tool_result(self, tool_call_id: str, content: str) -> None:
        self.tool_results.append((tool_call_id, content))

    async def send_standalone_event(self, event_id: str, content: str) -> None:
        del event_id, content

    async def events(self) -> AsyncIterator[DuplexServerEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    def push(self, event: DuplexServerEvent) -> None:
        self._queue.put_nowait(event)

    async def close(self) -> None:
        self._queue.put_nowait(None)


class _AlwaysCutPolicy:
    def __init__(self) -> None:
        self.observed = 0
        self._manifest = PluginManifest(
            plugin_id=DEFAULT_SPAN_CUTTER_POLICY_ID,
            version="2.0.0",
            capabilities=frozenset({"policy.span_cutter"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"hot_path"}),
            isolation="inline",
            role="policy",
            policy_kind="span_cutter",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "span_cutter"

    def observe(
        self, frame: StreamFrame, *, surprise_signal: float | None = None
    ) -> tuple[int, int] | None:
        del surprise_signal
        self.observed += 1
        return (frame.mono_ns, frame.mono_end_ns or frame.mono_ns)

    def is_gyro_shaking(self, stream_id: str) -> bool:
        del stream_id
        return False

    def close(self) -> None:
        pass


class _CustomConflictPolicy:
    def __init__(self) -> None:
        self._manifest = PluginManifest(
            plugin_id=DEFAULT_CONFLICT_POLICY_ID,
            version="2.0.0",
            capabilities=frozenset({"policy.conflict_resolution"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
            role="policy",
            policy_kind="conflict_resolution",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "conflict_resolution"

    def classify(self, kind: str, predicate: str) -> ConflictPolicyTier:
        del kind
        if predicate == "custom_singleton":
            return "evolvable_single"
        return "multi_valued"

    def close(self) -> None:
        pass


class _DualStreamAndToolPlugin:
    def __init__(self, name: str, *, allowed_phases: frozenset[str] | None = None) -> None:
        phases = frozenset({"listening", "speaking"}) if allowed_phases is None else allowed_phases
        self._name = name
        self.calls: list[dict[str, object]] = []
        self._manifest = PluginManifest(
            plugin_id=f"custom.plugin.{name}",
            version="1.0.0",
            capabilities=frozenset({f"custom.{name}"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="stream",
            tool_specs=(
                ToolSpec(
                    name=name,
                    description=f"Custom plugin tool {name}",
                    input_schema={
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                    },
                    allowed_phases=phases,  # type: ignore[arg-type]
                    mutates_state=(name == "listen_only_tool"),
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier, plugin_input
        return PluginOutput()

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]:
        self.calls.append({"tool": tool_name, "args": dict(arguments), "phase": context.phase})
        return {"ok": True, "echo": arguments.get("value", "")}

    def close(self) -> None:
        pass


def test_swapping_all_five_policy_plugins_changes_runtime_behavior(tmp_path: Path) -> None:
    with Memory(tmp_path / "policies", embedder=_MiniEmbedder()) as memory:
        # 1. Span cutter policy
        cutter = _AlwaysCutPolicy()
        memory.register_plugin(cutter, replace=True)
        memory.ingest_frame(
            StreamFrame(
                stream_id="s1",
                channel_id="txt",
                mono_ns=1_000,
                mono_end_ns=2_000,
                wall_utc_ns=1_000_000,
                media_type="text/plain",
                payload=b"hello",
            )
        )
        assert cutter.observed == 1
        assert len(memory._evidence_axis.list_spans(stream_id="s1")) == 1

        # 2. Conflict resolution policy
        conflict = _CustomConflictPolicy()
        memory.register_plugin(conflict, replace=True)
        for sid in ("e1", "e2"):
            memory._evidence_axis.seal_span("s1", 0, 1_000, span_id=sid)
        memory._claim_graph.append_claims(
            "p1",
            "1.0",
            (
                ClaimDraft(
                    kind="observation",
                    subject_id="desk",
                    predicate="custom_singleton",
                    object_value="red",
                    confidence=0.9,
                    evidence_refs=("e1",),
                    valid_from_ns=10,
                ),
            ),
        )
        memory._claim_graph.append_claims(
            "p1",
            "1.0",
            (
                ClaimDraft(
                    kind="observation",
                    subject_id="desk",
                    predicate="custom_singleton",
                    object_value="blue",
                    confidence=0.9,
                    evidence_refs=("e2",),
                    valid_from_ns=20,
                ),
            ),
        )
        active = memory.query_claims(subject_id="desk", status="active")
        assert [c.object_value for c in active] == ["blue"]

        # 3. Consolidation policy
        cons = BLCICMRConsolidationPlugin(max_causes=8, mode="ward", context_rho=0.5)
        memory.register_plugin(cons, replace=True)
        assert memory.active_policy("consolidation") is cons
        assert memory._latent_cause is not None
        assert memory._latent_cause.max_causes == 8

        # 4. Proactive gate policy
        strict_gate = PhaseVoIGatePolicyPlugin(listening_threshold=0.9, speaking_threshold=0.95)
        memory.register_plugin(strict_gate, replace=True)
        assert memory.active_policy("proactive_gate") is strict_gate
        allowed, reason, _deferred = strict_gate.evaluate(
            phase="listening", salience=0.5, unit_index=1
        )
        assert not allowed and reason == "below_listening_threshold"

        # 5. KV paging policy
        salience_pager = SalienceKVPagerPolicyPlugin(strategy="salience_aware")
        memory.register_plugin(salience_pager, replace=True)
        assert memory.active_policy("kv_paging") is salience_pager
        evicted = salience_pager.select_evictions(
            [(0, 100, 0.9), (1, 100, 0.1), (2, 100, 0.8)],
            total_tokens=300,
            low_tokens=200,
        )
        assert evicted == (1,)
        tracker = KVWindowTracker(max_tokens=150, low_tokens=100, paging_policy=salience_pager)
        assert tracker.add_unit(0, 100) is None
        ev = tracker.add_unit(1, 100)
        assert ev is not None
        assert memory.active_policy("proactive_gate") is not None
        assert DEFAULT_PROACTIVE_GATE_POLICY_ID in {m.plugin_id for m in memory.list_plugins()}
        assert DEFAULT_KV_PAGING_POLICY_ID in {m.plugin_id for m in memory.list_plugins()}


async def test_duplex_projects_plugins_mcp_progressive_disclosure_and_phase_deferral(
    tmp_path: Path,
) -> None:
    with Memory(tmp_path / "projector", embedder=_MiniEmbedder()) as memory:
        custom = _DualStreamAndToolPlugin("custom_probe")
        listen_only = _DualStreamAndToolPlugin(
            "listen_only_tool", allowed_phases=frozenset({"listening"})
        )
        memory.register_plugin(custom, replace=True)
        memory.register_plugin(listen_only, replace=True)

        mcp_adapter = MCPPluginAdapter(
            PluginManifest(
                plugin_id="ext.weather",
                version="1.0.0",
                capabilities=frozenset({"external.weather"}),
                accepted_media_types=frozenset({"text/plain"}),
                trigger_tiers=frozenset({"lazy_read_time"}),
                isolation="inline",
                role="stream",
            ),
            call_fn=lambda args: {"temp_c": 22, "city": args.get("city", "local")},
            input_schema={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        )
        memory.register_plugin(mcp_adapter, replace=True)

        transport = _FakeTransport()
        session = DuplexMemorySession(
            memory,
            transport,
            config=DuplexSessionConfig(progressive_disclosure_threshold=20),
        )
        async with session:
            names = {d.name for d in transport.connected_tools}
            assert "custom_probe" in names
            assert "listen_only_tool" in names
            assert "mcp_ext_weather" in names

            # Invoke MCP tool through duplex async loop
            transport.push(
                ToolCallDoneEvent(
                    unit_index=0,
                    tool_call_id="tc_mcp",
                    name="mcp_ext_weather",
                    arguments_raw='{"city": "Beijing"}',
                )
            )
            await asyncio.sleep(0.1)
            assert any("Beijing" in res for cid, res in transport.tool_results if cid == "tc_mcp")

            # Trigger speaking phase, then call listen_only_tool -> deferred until SpokenEndEvent
            transport.push(SpokenDeltaEvent(unit_index=0, text="Speaking now."))
            await asyncio.sleep(0.05)
            transport.push(
                ToolCallDoneEvent(
                    unit_index=0,
                    tool_call_id="tc_defer",
                    name="listen_only_tool",
                    arguments_raw='{"value": "later"}',
                )
            )
            await asyncio.sleep(0.05)
            assert listen_only.calls == []
            # Single-response tool_call_id atomicity: no premature duplicate result while speaking.
            assert [res for cid, res in transport.tool_results if cid == "tc_defer"] == []
            transport.push(
                SpokenEndEvent(unit_index=0, full_text="Speaking now.", reason="turn_eos")
            )
            await asyncio.sleep(0.1)
            assert len(listen_only.calls) == 1
            assert listen_only.calls[0]["args"] == {"value": "later"}
            deferred_results = [res for cid, res in transport.tool_results if cid == "tc_defer"]
            assert len(deferred_results) == 1
            assert "later" in deferred_results[0]

        # Progressive disclosure when > threshold tools exist
        for idx in range(15):
            memory.register_plugin(_DualStreamAndToolPlugin(f"extra_tool_{idx}"), replace=True)
        projector = memory.tool_projector(progressive_disclosure_threshold=6)
        projected = projector.project_definitions()
        projected_names = {str(d["name"]) for d in projected}
        assert len(projected) <= 8
        assert "sensemem_discover_tools" in projected_names
        assert "sensemem_invoke_plugin" in projected_names

        ok, found = projector.execute_tool(
            "sensemem_discover_tools",
            {"query": "extra_tool_7"},
            AgentToolContext(memory=memory, stream_id="s1"),
        )
        assert ok
        assert found["count"] == 1
        ok_inv, inv_out = projector.execute_tool(
            "sensemem_invoke_plugin",
            {"tool_name": "extra_tool_7", "arguments": {"value": "ping"}},
            AgentToolContext(memory=memory, stream_id="s1"),
        )
        assert ok_inv and inv_out["echo"] == "ping"


class _ConservativeConflictPolicy:
    def __init__(self) -> None:
        self._manifest = PluginManifest(
            plugin_id=DEFAULT_CONFLICT_POLICY_ID,
            version="3.0.0",
            capabilities=frozenset({"policy.conflict_resolution"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
            role="policy",
            policy_kind="conflict_resolution",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "conflict_resolution"

    def classify(self, kind: str, predicate: str) -> ConflictPolicyTier:
        del kind
        if predicate == "contested_key":
            return "conservative_identity"
        return "evolvable_single"

    def close(self) -> None:
        pass


class _StatelessEchoToolPlugin:
    def __init__(self) -> None:
        self._manifest = PluginManifest(
            plugin_id="custom.proc.echo",
            version="1.0.0",
            capabilities=frozenset({"tool.proc_echo"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="process",
            timeout_ms=5000,
            role="agent_tool",
            tool_specs=(
                ToolSpec(
                    name="proc_echo",
                    description="Echo value from isolated worker process",
                    input_schema={
                        "type": "object",
                        "properties": {"msg": {"type": "string"}},
                    },
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]:
        return {
            "tool": tool_name,
            "msg": arguments.get("msg", ""),
            "phase": context.phase,
            "memory_is_none": context.memory is None,
        }

    def close(self) -> None:
        pass


def test_memory_spec_accepts_policy_and_agent_tool_plugins_and_overrides_defaults(
    tmp_path: Path,
) -> None:
    spec = MemorySpec(
        data_dir=tmp_path / "spec_plugins",
        plugins=(
            PluginConfig(
                factory="sensemem.policy.proactive_gate",
                options={"listening_threshold": 0.72, "speaking_threshold": 0.91},
            ),
            PluginConfig(
                factory="sensemem.policy.kv_paging",
                options={"strategy": "salience_aware"},
            ),
            PluginConfig(factory="sensemem.plugin.agentic_identity", options={}),
        ),
    )
    comp = build_memory_composition(spec)
    with Memory(
        comp.data_dir,
        embedder=_MiniEmbedder(),
        plugins=comp.plugins.plugins,
        settings=comp.settings,
    ) as memory:
        gate = memory.active_policy("proactive_gate")
        assert isinstance(gate, PhaseVoIGatePolicyPlugin)
        allowed, reason, _ = gate.evaluate(phase="listening", salience=0.6, unit_index=1)
        assert not allowed and reason == "below_listening_threshold"
        pager = memory.active_policy("kv_paging")
        assert isinstance(pager, SalienceKVPagerPolicyPlugin)
        assert pager.strategy == "salience_aware"
        assert "sensemem.builtin.agentic_identity" in {m.plugin_id for m in memory.list_plugins()}


def test_kv_tracker_salience_ordering_and_custom_contested_policy(tmp_path: Path) -> None:
    salience_pager = SalienceKVPagerPolicyPlugin(strategy="salience_aware")
    tracker = KVWindowTracker(max_tokens=250, low_tokens=150, paging_policy=salience_pager)
    assert tracker.add_unit(0, 100, salience=0.95) is None
    assert tracker.add_unit(1, 100, salience=0.10) is None
    ev = tracker.add_unit(2, 100, salience=0.80)
    assert ev is not None
    # Evicting to <= 150 tokens drops lowest salience (1: 0.10) then next lowest (2: 0.80), keeping 0.
    assert ev.evicted_units == (1, 2)

    with Memory(tmp_path / "contested_policy", embedder=_MiniEmbedder()) as memory:
        memory.register_plugin(_ConservativeConflictPolicy(), replace=True)
        for idx, val in enumerate(("first", "second")):
            memory._evidence_axis.seal_span("s1", idx * 10, idx * 10 + 5, span_id=f"e{idx}")
            memory._claim_graph.append_claims(
                "p1",
                "1.0",
                (
                    ClaimDraft(
                        kind="observation",
                        subject_id="sensor_a",
                        predicate="contested_key",
                        object_value=val,
                        confidence=0.9,
                        evidence_refs=(f"e{idx}",),
                        valid_from_ns=10 + idx * 10,
                    ),
                ),
            )
        assert memory._claim_graph.view("sensor_a", "contested_key") is None
        assert (
            memory._claim_graph.view("sensor_a", "contested_key", include_contested=True)
            is not None
        )
        stored_view = memory._claim_graph._store.read_claim_view("sensor_a", "contested_key")
        assert stored_view is not None and stored_view.status == "pending_confirmation"


async def test_invoke_plugin_deferral_session_isolation_and_process_agent_tool(
    tmp_path: Path,
) -> None:
    with Memory(tmp_path / "defer_and_proc", embedder=_MiniEmbedder()) as memory:
        listen_only = _DualStreamAndToolPlugin(
            "listen_only_tool", allowed_phases=frozenset({"listening"})
        )
        memory.register_plugin(listen_only, replace=True)
        plugins_before = {m.plugin_id for m in memory.list_plugins()}

        transport = _FakeTransport()
        session = DuplexMemorySession(
            memory,
            transport,
            config=DuplexSessionConfig(progressive_disclosure_threshold=1),
        )
        async with session:
            transport.push(SpokenDeltaEvent(unit_index=0, text="Busy speaking."))
            await asyncio.sleep(0.05)
            transport.push(
                ToolCallDoneEvent(
                    unit_index=0,
                    tool_call_id="tc_wrapped_defer",
                    name="sensemem_invoke_plugin",
                    arguments_raw=(
                        '{"tool_name": "listen_only_tool", "arguments": {"value": "via_wrap"}}'
                    ),
                )
            )
            await asyncio.sleep(0.05)
            assert listen_only.calls == []
            assert [r for cid, r in transport.tool_results if cid == "tc_wrapped_defer"] == []
            transport.push(
                SpokenEndEvent(unit_index=0, full_text="Busy speaking.", reason="turn_eos")
            )
            await asyncio.sleep(0.1)
            assert len(listen_only.calls) == 1
            wrapped_results = [r for cid, r in transport.tool_results if cid == "tc_wrapped_defer"]
            assert len(wrapped_results) == 1
            assert "via_wrap" in wrapped_results[0]

        assert {m.plugin_id for m in memory.list_plugins()} == plugins_before

        proc_plugin = _StatelessEchoToolPlugin()
        memory.register_plugin(proc_plugin, replace=True)
        ok, payload = memory.tool_projector().execute_tool(
            "proc_echo",
            {"msg": "isolated"},
            AgentToolContext(memory=memory, stream_id="s1", phase="listening"),
        )
        assert ok
        assert payload["msg"] == "isolated"
        assert payload["memory_is_none"] is True


class _GaitPlugin:
    """Custom non-builtin biometric plugin proving zero modality hardcoding in kernel."""

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="ext.gait_biometric",
            version="1.0.0",
            capabilities=frozenset({"identity.gait"}),
            accepted_media_types=frozenset({"sensor/*"}),
            trigger_tiers=frozenset({"seal_time"}),
            isolation="inline",
            role="stream",
            produces_predicates=frozenset({"gait_observed"}),
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="gait_0",
                    predicate="gait_observed",
                    object_value={"entity_id": "gait_0", "stride": 1.2},
                    confidence=0.91,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                    valid_until_ns=plugin_input.mono_window_ns[1],
                ),
            )
        )

    def close(self) -> None:
        pass


class _CustomIdentityResolverPlugin:
    """Third-party identity resolver speaking only capability + ToolSpec declarations."""

    def __init__(self) -> None:
        self.received_args: list[dict[str, object]] = []
        self._manifest = PluginManifest(
            plugin_id="ext.custom_resolver",
            version="1.0.0",
            capabilities=frozenset({"identity.agentic_binding"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="agent_tool",
            tool_specs=(
                ToolSpec(
                    name="custom_bind",
                    description="Bind or inspect an identity handle",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "claim_id": {"type": "string"},
                        },
                    },
                    mutates_state=True,
                    ephemeral_handles="bidirectional",
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]:
        del tool_name
        self.received_args.append(dict(arguments))
        target_id = str(arguments.get("target_id", "face_cluster_0"))
        claim_id = arguments.get("claim_id")
        if isinstance(claim_id, str) and claim_id:
            from sensemem.plugin_abi import AgentToolMemoryView

            assert isinstance(context.memory, AgentToolMemoryView)
            context.memory.inject_counter_evidence(
                self._manifest.plugin_id,
                (claim_id,),
                reason="custom_correction",
            )
        return {"resolved": target_id}

    def close(self) -> None:
        pass


class _RemoteCaptureTransport(_FakeTransport):
    def __init__(self) -> None:
        super().__init__()
        self.base_url = "wss://api.example.com/v1/realtime"


class _FakeSpeechBackend:
    transcription_capabilities = frozenset({Modality.AUDIO})
    transcription_model = "fake-speech"
    transcription_space = "fake-speech:v1"

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[SpeechAnalysis, ...]:
        del assets
        return ()

    def close(self) -> None:
        pass


def test_custom_gait_plugin_registers_atomic_identity_l0_and_redacts_remote(
    tmp_path: Path,
) -> None:
    from sensemem.records import AnswerResult
    from sensemem.types import AnswerPolicy

    class _RemoteAnswerer:
        base_url = "https://api.example.com/v1"
        generation_capabilities = frozenset({Modality.TEXT})
        generation_model = "remote-test"

        def __init__(self) -> None:
            self.seen_texts: list[str] = []

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[object],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            del question, answer_policy, exhaustive
            self.seen_texts.extend(str(getattr(h, "content", "")) for h in hits)
            return AnswerResult(answer="ok", hits=(), abstained=False)

        def close(self) -> None:
            pass

    answerer = _RemoteAnswerer()
    with Memory(tmp_path / "gait", embedder=_MiniEmbedder(), answerer=answerer) as memory:
        memory.register_plugin(_GaitPlugin())
        memory.ingest_frame(
            StreamFrame(
                stream_id="s_gait",
                channel_id="imu.gait",
                mono_ns=1_000,
                mono_end_ns=2_000,
                wall_utc_ns=1_000_000,
                media_type="sensor/imu",
                payload=b"\x00\x00\x80\x3f",
            ),
            auto_seal=False,
        )
        span = memory.seal_evidence_span("s_gait", 0, 5_000, run_plugins=True)
        cluster = memory._claim_graph.cluster_for("gait_0")
        assert cluster is not None and cluster["members"] == ["gait_0"]
        assert any(
            entry.span_id == span.span_id and "gait_0" in entry.entity_ids
            for entry in memory._unified_recall._l0_entries.values()
        )
        memory.ask("who walked by?")
        assert all("gait_0" not in text for text in answerer.seen_texts)


async def test_custom_identity_resolver_gets_authority_and_ephemeral_handles(
    tmp_path: Path,
) -> None:
    with Memory(tmp_path / "resolver", embedder=_MiniEmbedder()) as memory:
        memory.register_plugin(_GaitPlugin())
        resolver = _CustomIdentityResolverPlugin()
        memory.register_plugin(resolver)

        rec = memory.add("someone entered the lab")
        (shared_claim,) = memory._claim_graph.append_claims(
            "ext.gait_biometric",
            "1.0.0",
            (
                ClaimDraft(
                    kind="identity_binding",
                    subject_id="face_cluster_9",
                    predicate="gait_observed",
                    object_value={"entity_id": "face_cluster_9"},
                    confidence=0.8,
                    evidence_refs=(rec.id,),
                    valid_from_ns=100,
                ),
            ),
        )

        # Remote duplex session translates outbound local ID -> cand_1 and inbound cand_1 -> local ID.
        transport = _RemoteCaptureTransport()
        session = DuplexMemorySession(memory, transport)
        async with session:
            handle = session._handle_map.to_handle("face_cluster_9")
            assert handle == "cand_1"
            transport.push(
                ToolCallDoneEvent(
                    unit_index=0,
                    tool_call_id="tc_custom_bind",
                    name="custom_bind",
                    arguments_raw=(
                        f'{{"target_id": "{handle}", "claim_id": "{shared_claim.claim_id}"}}'
                    ),
                )
            )
            await asyncio.sleep(0.1)
            results = [res for cid, res in transport.tool_results if cid == "tc_custom_bind"]
            assert len(results) == 1
            assert "cand_1" in results[0]
            assert "face_cluster_9" not in results[0]

        assert resolver.received_args == [
            {"target_id": "face_cluster_9", "claim_id": shared_claim.claim_id}
        ]
        # Shared identity claim was contested by third-party plugin declaring identity.agentic_binding.
        assert memory.query_claims(subject_id="face_cluster_9", status="active") == ()
        assert memory.query_claims(subject_id="face_cluster_9", status="contested")


def test_supported_profiles_validation_and_zero_silent_voiceprint(tmp_path: Path) -> None:
    import pytest

    from sensemem.builtin_plugins import default_builtin_plugins
    from sensemem.exceptions import ValidationError

    by_id = {p.manifest.plugin_id: p.manifest for p in default_builtin_plugins()}
    for pid in (
        "sensemem.builtin.face",
        "sensemem.builtin.voiceprint",
        "sensemem.builtin.doa",
        "sensemem.builtin.agentic_identity",
    ):
        assert by_id[pid].supported_profiles == frozenset({"mobile", "edge_host"})

    with pytest.raises(ValidationError, match="supported_profiles"):
        PluginManifest(
            plugin_id="bad.empty",
            version="1.0.0",
            capabilities=frozenset({"test.bad"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            supported_profiles=frozenset(),
        )
    with pytest.raises(ValidationError, match="supported_profiles"):
        PluginManifest(
            plugin_id="bad.profile",
            version="1.0.0",
            capabilities=frozenset({"test.bad"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            supported_profiles=frozenset({"desktop"}),  # type: ignore[arg-type]
        )

    speech = _FakeSpeechBackend()
    with Memory(tmp_path / "no_silent_vp", embedder=_MiniEmbedder(), transcriber=speech) as memory:
        ids = {m.plugin_id for m in memory.list_plugins()}
        assert "sensemem.builtin.asr" in ids
        assert "sensemem.builtin.voiceprint" not in ids
