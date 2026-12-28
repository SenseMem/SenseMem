"""End-to-end full-duplex tests pairing real `sensemem.Memory` with a local O5_5 WS server."""

from __future__ import annotations

import asyncio
import json
import struct
import time
from collections.abc import Sequence
from pathlib import Path

import websockets.asyncio.server as ws_server
from pydantic import BaseModel

from sensemem import EmbedTask, Memory, Modality, ModelInput
from sensemem.duplex import (
    DuplexMemorySession,
    DuplexSessionConfig,
    ProactiveEventGate,
    estimate_token_count,
)
from sensemem.models.minicpm_o5_realtime import (
    DuplexUnitInput,
    MiniCPMO5RealtimeClient,
    MiniCPMO5SessionConfig,
    SpokenDeltaEvent,
    SpokenEndEvent,
)
from sensemem.plugin_abi import (
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)
from sensemem.tools import Tool, ToolCall

ALL_MODALITIES = frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO, Modality.VIDEO})
_JPEG = b"\xff\xd8\xff\xe0demo\xff\xd9"


class _DeterministicEmbedder:
    embedding_capabilities = ALL_MODALITIES
    embedding_model = "duplex-test-embed"
    embedding_space = "duplex-test-embed:4"
    embedding_dimension = 4

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            text = item.text.lower()
            v0 = 1.0 if "key" in text or "toolbox" in text else 0.2
            v1 = 1.0 if "meeting" in text or "friday" in text else 0.2
            v2 = 1.0 if "badge" in text or "desk" in text else 0.2
            v3 = 0.5
            vectors.append((v0, v1, v2, v3))
        return tuple(vectors)

    def close(self) -> None:
        pass


class _LazyViewPlugin:
    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="lazy_test_ocr",
            version="1.0.0",
            capabilities=frozenset({"ocr_zoom"}),
            accepted_media_types=frozenset({"image/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            role="stream",
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        return PluginOutput(
            derived_views=(
                PluginDerivedView(
                    kind="ocr_text",
                    text="TOOLBOX LABEL: SPARE KEY",
                    evidence_refs=(plugin_input.span_id,),
                ),
            )
        )

    def close(self) -> None:
        pass


class _SlowIn(BaseModel):
    delay_s: float = 0.15


class _SlowOut(BaseModel):
    slept: bool


def _pcm_sine_unit(sample_count: int = 32, amp: float = 0.5) -> bytes:
    return b"".join(struct.pack("<f", amp if i % 2 == 0 else -amp) for i in range(sample_count))


def test_estimate_token_count_handles_cjk_and_ascii() -> None:
    assert estimate_token_count("") == 0
    ascii_tokens = estimate_token_count("hello world from sensemem")
    cjk_tokens = estimate_token_count("你好世界欢迎使用")
    assert ascii_tokens >= 6
    assert cjk_tokens >= 12


def test_proactive_gate_bounded_dedup_and_speaking_deferral() -> None:
    gate = ProactiveEventGate(
        listening_threshold=0.45,
        speaking_threshold=0.80,
        cooldown_units=2,
        max_seen_keys=2,
    )
    d_defer = gate.evaluate(phase="speaking", salience=0.65, unit_index=1, dedup_key="k1")
    assert not d_defer.allowed
    assert d_defer.deferred
    assert d_defer.reason == "deferred_while_speaking"

    d_low = gate.evaluate(phase="speaking", salience=0.2, unit_index=1, dedup_key="k_low")
    assert not d_low.allowed
    assert not d_low.deferred

    d_ok = gate.evaluate(phase="listening", salience=0.6, unit_index=2, dedup_key="k2")
    assert d_ok.allowed

    d_evict = gate.evaluate(phase="listening", salience=0.6, unit_index=4, dedup_key="k3")
    assert d_evict.allowed
    # k1 was evicted from the 2-entry bounded LRU dedup cache
    d_k1_again = gate.evaluate(phase="listening", salience=0.6, unit_index=6, dedup_key="k1")
    assert d_k1_again.allowed


async def test_full_duplex_e2e_remember_recall_zoom_entity_and_audio_duration(
    tmp_path: Path,
) -> None:
    tool_results: dict[str, dict[str, object]] = {}
    remember_done = asyncio.Event()
    recall_done = asyncio.Event()

    async def handler(conn: ws_server.ServerConnection) -> None:
        init_msg = json.loads(await conn.recv())
        assert init_msg["type"] == "session.init"
        assert init_msg["payload"]["fc_duplex"] is True
        await conn.send(json.dumps({"type": "session.created", "session_id": "e2e_1"}))

        _first_append = json.loads(await conn.recv())
        await conn.send(json.dumps({"type": "response.think.begin", "unit_index": 0}))
        await conn.send(
            json.dumps(
                {
                    "type": "response.think.delta",
                    "unit_index": 0,
                    "steps": [{"kind": "text", "text": "save key fact"}],
                }
            )
        )
        await conn.send(
            json.dumps(
                {"type": "response.think.end", "unit_index": 0, "full_text": "save key fact"}
            )
        )
        await conn.send(
            json.dumps(
                {
                    "type": "response.tool_call.done",
                    "unit_index": 0,
                    "tool_call_id": "tc_remember",
                    "call": {
                        "name": "sensemem_remember",
                        "arguments": {
                            "content": "The spare key is inside the blue toolbox.",
                            "category": "episodic",
                            "unit_index": 0,
                        },
                    },
                }
            )
        )
        await conn.send(
            json.dumps(
                {
                    "type": "response.spoken.delta",
                    "unit_index": 0,
                    "steps": [{"kind": "text", "text": "Got it."}],
                }
            )
        )
        await conn.send(
            json.dumps(
                {
                    "type": "response.spoken.end",
                    "unit_index": 0,
                    "reason": "turn_eos",
                    "full_text": "Got it.",
                }
            )
        )
        await conn.send(
            json.dumps(
                {
                    "type": "response.non_spoken.end",
                    "unit_index": 0,
                    "reason": "budget_reached",
                }
            )
        )

        async for raw_text in conn:
            msg = json.loads(raw_text)
            if msg["type"] == "input.tool_result":
                tool_results[msg["tool_call_id"]] = json.loads(msg["content"])
                if msg["tool_call_id"] == "tc_remember":
                    remember_done.set()
                    await conn.send(
                        json.dumps(
                            {
                                "type": "response.tool_call.done",
                                "unit_index": 1,
                                "tool_call_id": "tc_recall",
                                "call": {
                                    "name": "sensemem_recall",
                                    "arguments": {"query": "spare key toolbox", "limit": 5},
                                },
                            }
                        )
                    )
                elif msg["tool_call_id"] == "tc_recall":
                    recall_done.set()
            elif msg["type"] == "session.close":
                return

    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        memory.register_plugin(_LazyViewPlugin())
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            client = MiniCPMO5RealtimeClient(
                api_key="sk-local",
                config=MiniCPMO5SessionConfig(base_url=f"ws://127.0.0.1:{port}/v1/realtime"),
            )
            async with DuplexMemorySession(
                memory,
                client,
                config=DuplexSessionConfig(
                    stream_id="duplex-e2e",
                    span_window_units=2,
                    run_seal_plugins=False,
                    enable_idle_backfill=True,
                ),
            ) as session:
                pcm = _pcm_sine_unit(sample_count=1_600, amp=0.25)
                await session.push_unit(
                    DuplexUnitInput(unit_index=0, audio_pcm_f32=pcm, video_frames_jpeg=(_JPEG,))
                )
                await asyncio.wait_for(remember_done.wait(), timeout=5.0)
                await asyncio.wait_for(recall_done.wait(), timeout=5.0)

                unit_rec = session.ledger.get_unit(0)
                assert unit_rec is not None
                assert unit_rec.mono_end_ns - unit_rec.mono_start_ns == 100_000_000

                memory.flush_evidence("duplex-e2e")
                slices = memory.load_evidence_window(
                    "duplex-e2e", unit_rec.mono_start_ns, unit_rec.mono_end_ns
                )
                assert slices["mic_pcm16k_f32"].mono_end_ns > slices["mic_pcm16k_f32"].mono_start_ns
                assert slices["mic_pcm16k_f32"].sample_count == 1_600

                span = await session.seal_pending_span()
                assert span is not None
                span_meta = session.ledger.get_span_meta(span.span_id)
                assert span_meta is not None
                assert "toolbox" in span_meta.summary.lower()

                zoom_res = await asyncio.to_thread(
                    session.tools.execute,
                    ToolCall(
                        id="tc_zoom",
                        name="sensemem_zoom_span",
                        arguments={"span_id": span.span_id, "run_lazy_plugins": True},
                    ),
                )
                assert zoom_res.error is None
                zoom_out = zoom_res.document()["output"]
                assert isinstance(zoom_out, dict)
                assert zoom_out["span_id"] == span.span_id
                assert "mic_pcm16k_f32" in zoom_out["channels"]
                assert zoom_out["lazy_plugin_count"] >= 1
                assert any("TOOLBOX LABEL" in str(v["text"]) for v in zoom_out["derived_views"])

                entity_res = await asyncio.to_thread(
                    session.tools.execute,
                    ToolCall(id="tc_ent", name="sensemem_entity_graph", arguments={"limit": 10}),
                )
                assert entity_res.error is None
                entity_out = entity_res.document()["output"]
                assert isinstance(entity_out, dict)
                assert "clusters" in entity_out

                metrics = session.metrics()
                assert metrics.units_ingested == 1
                assert metrics.spoken_turns == 1
                assert metrics.think_turns == 1
                assert metrics.non_spoken_budget_hits == 1
                assert metrics.tool_calls_completed >= 2
                assert metrics.spans_sealed >= 1

    assert tool_results["tc_remember"]["grounded_unit_index"] == 0
    recalled_items = tool_results["tc_recall"]["items"]
    assert isinstance(recalled_items, list) and len(recalled_items) >= 1
    assert any("toolbox" in str(item["summary"]).lower() for item in recalled_items)


async def test_slow_tool_does_not_block_streaming_or_parse_error_reply(tmp_path: Path) -> None:
    spoken_at: list[float] = []
    tool_done_at: list[float] = []
    got_spoken = asyncio.Event()
    got_tool_result = asyncio.Event()
    got_parse_error_reply = asyncio.Event()

    def slow_handler(inp: _SlowIn) -> _SlowOut:
        time.sleep(inp.delay_s)
        return _SlowOut(slept=True)

    slow_tool = Tool(
        name="slow_lookup",
        description="Deliberately slow tool.",
        input_model=_SlowIn,
        output_model=_SlowOut,
        handler=slow_handler,
    )

    async def handler(conn: ws_server.ServerConnection) -> None:
        await conn.recv()
        await conn.send(json.dumps({"type": "session.created", "session_id": "conc_1"}))
        await conn.recv()  # unit 0
        await conn.send(
            json.dumps(
                {
                    "type": "response.tool_call.done",
                    "unit_index": 0,
                    "tool_call_id": "tc_slow",
                    "call": {"name": "slow_lookup", "arguments": {"delay_s": 0.25}},
                }
            )
        )
        await conn.send(
            json.dumps(
                {
                    "type": "response.tool_call.done",
                    "unit_index": 0,
                    "tool_call_id": "tc_bad",
                    "call": {"name": "sensemem_recall", "arguments": "{broken"},
                    "error": {"code": "parse_error", "message": "malformed json"},
                }
            )
        )
        await conn.send(
            json.dumps(
                {
                    "type": "response.spoken.delta",
                    "unit_index": 0,
                    "steps": [{"kind": "text", "text": "Still talking"}],
                }
            )
        )
        async for raw_text in conn:
            msg = json.loads(raw_text)
            if msg["type"] == "input.tool_result":
                if msg["tool_call_id"] == "tc_slow":
                    tool_done_at.append(time.monotonic())
                    got_tool_result.set()
                elif msg["tool_call_id"] == "tc_bad":
                    body = json.loads(msg["content"])
                    assert body["status"] == "error"
                    assert body["code"] == "parse_error"
                    got_parse_error_reply.set()
            elif msg["type"] == "session.close":
                await conn.send(json.dumps({"type": "session.closed"}))
                return

    def on_event(event: object) -> None:
        if isinstance(event, SpokenDeltaEvent):
            spoken_at.append(time.monotonic())
            got_spoken.set()

    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            client = MiniCPMO5RealtimeClient(
                api_key="sk-local",
                config=MiniCPMO5SessionConfig(
                    base_url=f"ws://127.0.0.1:{port}/v1/realtime",
                    mode="audio",
                ),
            )
            async with DuplexMemorySession(
                memory,
                client,
                config=DuplexSessionConfig(run_seal_plugins=False),
                extra_tools=(slow_tool,),
                on_event=on_event,
            ) as session:
                await session.push_unit(
                    DuplexUnitInput(unit_index=0, audio_pcm_f32=b"\x00\x00\x00\x00" * 8)
                )
                await asyncio.wait_for(got_spoken.wait(), timeout=2.0)
                await asyncio.wait_for(got_parse_error_reply.wait(), timeout=2.0)
                t0 = time.monotonic()
                await session.push_unit(
                    DuplexUnitInput(unit_index=1, audio_pcm_f32=b"\x00\x00\x00\x00" * 8)
                )
                assert time.monotonic() - t0 < 0.15
                await asyncio.wait_for(got_tool_result.wait(), timeout=5.0)
                assert spoken_at[0] < tool_done_at[0]
                assert session.metrics().tool_calls_failed >= 1


async def test_kv_paging_semantic_digest_and_speaking_deferral_flush(tmp_path: Path) -> None:
    standalone_events: list[dict[str, object]] = []
    got_pageout = asyncio.Event()

    async def handler(conn: ws_server.ServerConnection) -> None:
        await conn.recv()
        await conn.send(json.dumps({"type": "session.created", "session_id": "kv_1"}))
        async for raw_text in conn:
            msg = json.loads(raw_text)
            if msg["type"] == "input.standalone_event":
                standalone_events.append(msg)
                if "[SenseMem KV-PageOut]" in msg["content"]:
                    got_pageout.set()
            elif msg["type"] == "session.close":
                await conn.send(json.dumps({"type": "session.closed"}))
                return

    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            client = MiniCPMO5RealtimeClient(
                api_key="sk-local",
                config=MiniCPMO5SessionConfig(
                    base_url=f"ws://127.0.0.1:{port}/v1/realtime",
                    mode="audio",
                ),
            )
            cfg = DuplexSessionConfig(
                stream_id="kv-stream",
                span_window_units=2,
                run_seal_plugins=False,
                kv_context_max_tokens=300,
                kv_context_low_tokens=150,
                kv_audio_tokens_per_unit=100,
                kv_tokens_per_video_unit=0,
                kv_system_prompt_tokens=20,
                kv_defer_while_speaking=True,
                proactive_listening_threshold=0.45,
                proactive_speaking_threshold=0.80,
                proactive_cooldown_units=2,
            )
            async with DuplexMemorySession(memory, client, config=cfg) as session:
                await session.push_unit(
                    DuplexUnitInput(unit_index=0, audio_pcm_f32=b"\x00\x00\x00\x00" * 4)
                )
                session.tools.execute(
                    ToolCall(
                        id="tc_note",
                        name="sensemem_remember",
                        arguments={
                            "content": "Torque wrench is on rack B2.",
                            "unit_index": 0,
                        },
                    )
                )
                await session.push_unit(
                    DuplexUnitInput(unit_index=1, audio_pcm_f32=b"\x00\x00\x00\x00" * 4)
                )
                # Enter speaking phase before triggering eviction
                await session._dispatch_event(SpokenDeltaEvent(unit_index=1, text="Speaking"))
                await session.push_unit(
                    DuplexUnitInput(unit_index=2, audio_pcm_f32=b"\x00\x00\x00\x00" * 4)
                )
                await asyncio.sleep(0.1)
                assert session.metrics().proactive_events_deferred >= 1
                assert not got_pageout.is_set()

                # End speaking turn: deferred KV-PageOut flushes automatically
                await session._dispatch_event(
                    SpokenEndEvent(unit_index=2, reason="turn_eos", full_text="Speaking")
                )
                await asyncio.wait_for(got_pageout.wait(), timeout=5.0)
                metrics = session.metrics()
                assert metrics.kv_evictions_triggered >= 1
                assert metrics.evicted_spans_paged >= 1
                assert metrics.proactive_events_flushed >= 1

    pageout_texts = [
        str(ev["content"])
        for ev in standalone_events
        if "[SenseMem KV-PageOut]" in str(ev["content"])
    ]
    assert pageout_texts
    assert "Torque wrench is on rack B2." in pageout_texts[0]


async def test_correct_claim_retracts_with_replacement_and_contests_without(
    tmp_path: Path,
) -> None:
    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        rec1 = memory.add("My desk badge is in drawer A.")
        claims1 = [c for c in memory.query_claims() if c.subject_id == rec1.id] or list(
            memory.query_claims()
        )
        assert claims1
        target_retract = claims1[0].claim_id

        rec2 = memory.add("The spare battery is on shelf C.")
        claims2 = [c for c in memory.query_claims() if c.subject_id == rec2.id]
        assert claims2
        target_contest = claims2[0].claim_id

        client = MiniCPMO5RealtimeClient(api_key="sk-local")
        session = DuplexMemorySession(memory, client)

        res_retract = session.tools.execute(
            ToolCall(
                id="tc_retract",
                name="sensemem_correct_claim",
                arguments={
                    "target_claim_ids": [target_retract],
                    "reason": "observed_moved",
                    "replacement_note": "My desk badge is now in drawer B.",
                },
            )
        )
        assert res_retract.error is None
        out_r = res_retract.document()["output"]
        assert isinstance(out_r, dict)
        assert target_retract in out_r["retracted_claim_ids"]
        assert out_r["replacement_memory_id"]

        res_contest = session.tools.execute(
            ToolCall(
                id="tc_contest",
                name="sensemem_correct_claim",
                arguments={
                    "target_claim_ids": [target_contest],
                    "reason": "uncertain_sighting",
                },
            )
        )
        assert res_contest.error is None
        out_c = res_contest.document()["output"]
        assert isinstance(out_c, dict)
        assert target_contest in out_c["contested_claim_ids"]
        assert out_c["retracted_claim_ids"] == []


async def test_concurrent_push_and_seal_no_duplicates(tmp_path: Path) -> None:
    async def handler(conn: ws_server.ServerConnection) -> None:
        await conn.recv()
        await conn.send(json.dumps({"type": "session.created", "session_id": "race_1"}))
        async for raw_text in conn:
            msg = json.loads(raw_text)
            if msg["type"] == "session.close":
                await conn.send(json.dumps({"type": "session.closed"}))
                return

    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            client = MiniCPMO5RealtimeClient(
                api_key="sk-local",
                config=MiniCPMO5SessionConfig(
                    base_url=f"ws://127.0.0.1:{port}/v1/realtime",
                    mode="audio",
                ),
            )
            cfg = DuplexSessionConfig(
                stream_id="race-stream",
                span_window_units=10,
                run_seal_plugins=False,
                ledger_max_units=3,
            )
            async with DuplexMemorySession(memory, client, config=cfg) as session:
                for idx in range(5):
                    await session.push_unit(
                        DuplexUnitInput(unit_index=idx, audio_pcm_f32=b"\x00\x00\x00\x00" * 4)
                    )
                    if idx == 2:
                        await asyncio.gather(
                            session.seal_pending_span(),
                            session.seal_pending_span(),
                        )
                # Verify unit ring buffer stayed bounded while earlier spans remain zoomable
                assert len(session.ledger.window(limit=100)) <= 3
                spans = session.ledger.list_spans()
                assert len(spans) == 1
                zoom = session.tools.execute(
                    ToolCall(
                        id="tc_old_zoom",
                        name="sensemem_zoom_span",
                        arguments={"span_id": spans[0].span_id},
                    )
                )
                assert zoom.error is None
                zoom_out = zoom.document()["output"]
                assert isinstance(zoom_out, dict)
                assert zoom_out["mono_window_ns"]


async def test_mid_session_server_error_recorded_in_metrics(tmp_path: Path) -> None:
    seen_errors: list[Exception] = []
    got_err = asyncio.Event()

    async def handler(conn: ws_server.ServerConnection) -> None:
        await conn.recv()
        await conn.send(json.dumps({"type": "session.created", "session_id": "err_1"}))
        await asyncio.sleep(0.05)
        await conn.send(json.dumps({"type": "error", "code": "worker_busy"}))

    def on_error(exc: Exception) -> None:
        seen_errors.append(exc)
        got_err.set()

    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            client = MiniCPMO5RealtimeClient(
                api_key="sk-local",
                config=MiniCPMO5SessionConfig(
                    base_url=f"ws://127.0.0.1:{port}/v1/realtime",
                    mode="audio",
                ),
            )
            async with DuplexMemorySession(
                memory,
                client,
                config=DuplexSessionConfig(run_seal_plugins=False),
                on_error=on_error,
            ) as session:
                await asyncio.wait_for(got_err.wait(), timeout=3.0)
                assert seen_errors
                last_error = session.metrics().last_error
                assert last_error is not None
                assert "worker_busy" in last_error


async def test_session_closed_protocol_error_updates_phase_and_last_error(
    tmp_path: Path,
) -> None:
    closed_ev = asyncio.Event()

    async def handler(conn: ws_server.ServerConnection) -> None:
        await conn.recv()
        await conn.send(json.dumps({"type": "session.created", "session_id": "proto_1"}))
        await asyncio.sleep(0.05)
        await conn.send(
            json.dumps(
                {
                    "type": "session.closed",
                    "reason": "model_protocol_error",
                    "diagnostic": '{"violation":"not_allowed"}',
                }
            )
        )

    def on_event(event: object) -> None:
        if type(event).__name__ == "SessionClosedEvent":
            closed_ev.set()

    with Memory(tmp_path, embedder=_DeterministicEmbedder()) as memory:
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            client = MiniCPMO5RealtimeClient(
                api_key="sk-local",
                config=MiniCPMO5SessionConfig(
                    base_url=f"ws://127.0.0.1:{port}/v1/realtime",
                    mode="audio",
                ),
            )
            async with DuplexMemorySession(
                memory,
                client,
                config=DuplexSessionConfig(run_seal_plugins=False),
                on_event=on_event,
            ) as session:
                await asyncio.wait_for(closed_ev.wait(), timeout=3.0)
                await asyncio.sleep(0.02)
                metrics = session.metrics()
                assert metrics.phase == "closed"
                assert metrics.last_error is not None
                assert "model_protocol_error" in metrics.last_error
                assert "not_allowed" in metrics.last_error


def test_proactive_gate_tri_state_injection_scheduling() -> None:
    from sensemem.duplex import ProactiveEventGate

    gate = ProactiveEventGate(listening_threshold=0.45, speaking_threshold=0.80, cooldown_units=2)
    low = gate.evaluate(phase="listening", salience=0.2, unit_index=1)
    assert low.allowed is False and low.scheduling == "SILENT"
    mid_spk = gate.evaluate(phase="speaking", salience=0.6, unit_index=2)
    assert mid_spk.deferred is True and mid_spk.scheduling == "WHEN_IDLE"
    high_spk = gate.evaluate(phase="speaking", salience=0.95, unit_index=3)
    assert high_spk.allowed is True and high_spk.scheduling == "INTERRUPT"
