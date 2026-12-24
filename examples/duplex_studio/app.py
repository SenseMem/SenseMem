"""FastAPI backend for SenseMem Duplex Studio (Simulator and MiniCPM-o-5.5 Live proxy)."""

from __future__ import annotations

import asyncio
import base64
import os
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import websockets.asyncio.server as ws_server
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from examples.duplex_studio.scenarios import (
    SCENARIOS,
    StudioEmbedder,
    StudioLazyOCRPlugin,
    build_unit,
    make_simulator_handler,
    scene_caption,
)
from sensemem import Memory
from sensemem.builtin_plugins.agentic_identity import AgenticIdentityPlugin
from sensemem.builtin_plugins.doa import DoAPlugin
from sensemem.duplex import DuplexMemorySession, DuplexSessionConfig, ProactiveEventDecision
from sensemem.exceptions import SenseMemError
from sensemem.models.minicpm_o5_realtime import (
    DuplexServerEvent,
    DuplexUnitInput,
    MiniCPMO5Mode,
    MiniCPMO5RealtimeClient,
    MiniCPMO5RefAudioLang,
    MiniCPMO5SessionConfig,
    NonSpokenEndEvent,
    SessionClosedEvent,
    SessionCreatedEvent,
    SpokenDeltaEvent,
    SpokenEndEvent,
    ThinkBeginEvent,
    ThinkDeltaEvent,
    ThinkEndEvent,
    ToolCallBeginEvent,
    ToolCallDoneEvent,
    UnitCommittedEvent,
    UnitStartedEvent,
    WarningEvent,
)
from sensemem.tools import Tool, ToolCall

STATIC_DIR = Path(__file__).parent / "static"


class _SlowArchiveIn(BaseModel):
    topic: str


class _SlowArchiveOut(BaseModel):
    note: str
    elapsed_ms: int


class _StudioState:
    def __init__(self) -> None:
        self.temp_dir: Path | None = None
        self.memory: Memory | None = None
        self.doa_plugin: DoAPlugin | None = None
        self.identity_plugin: AgenticIdentityPlugin | None = None
        self.session: DuplexMemorySession | None = None
        self.gate_log: list[dict[str, object]] = []
        self.tool_log: list[dict[str, object]] = []
        self.pageout_log: list[dict[str, object]] = []
        self.transcript: list[dict[str, object]] = []
        self.bg_tasks: set[asyncio.Task[None]] = set()
        self.scenario_id: str = "kv_eviction_workshop"
        self.mode: str = "simulator"

    def spawn_task(self, coro: Awaitable[None]) -> None:
        async def _runner() -> None:
            await coro

        task = asyncio.create_task(_runner())
        self.bg_tasks.add(task)
        task.add_done_callback(self.bg_tasks.discard)

    def ensure_memory(self) -> Memory:
        if self.memory is None:
            self.temp_dir = Path(tempfile.mkdtemp(prefix="sensemem_studio_"))
            memory = Memory(self.temp_dir, embedder=StudioEmbedder())
            memory.register_plugin(StudioLazyOCRPlugin())
            doa_plugin = DoAPlugin()
            identity_plugin = AgenticIdentityPlugin()
            memory.register_plugin(doa_plugin, replace=True)
            memory.register_plugin(identity_plugin, replace=True)
            self.doa_plugin = doa_plugin
            self.identity_plugin = identity_plugin
            self.memory = memory
        return self.memory

    def reset(self) -> None:
        self.session = None
        if self.memory is not None:
            with suppress(Exception):
                self.memory.close()
            self.memory = None
        if self.temp_dir is not None:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = None
        self.gate_log.clear()
        self.tool_log.clear()
        self.pageout_log.clear()
        self.transcript.clear()

    def snapshot(self) -> dict[str, object]:
        metrics = asdict(self.session.metrics()) if self.session is not None else None
        spans: list[dict[str, object]] = []
        if self.session is not None:
            spans = [asdict(meta) for meta in self.session.ledger.list_spans()]
        claims: list[dict[str, object]] = []
        clusters: list[dict[str, object]] = []
        if self.memory is not None:
            with suppress(SenseMemError):
                for c in self.memory.query_claims():
                    claims.append(
                        {
                            "claim_id": c.claim_id,
                            "kind": c.kind,
                            "subject_id": c.subject_id,
                            "predicate": c.predicate,
                            "object_value": str(c.object_value),
                            "confidence": round(c.confidence, 3),
                            "status": c.status,
                            "evidence_refs": list(c.evidence_refs),
                        }
                    )
            with suppress(SenseMemError):
                clusters = [dict(item) for item in self.memory.entity_clusters()[:20]]
        roster = (
            [item.to_dict() for item in self.identity_plugin.last_roster]
            if self.identity_plugin is not None
            else []
        )
        return {
            "mode": self.mode,
            "scenario_id": self.scenario_id,
            "metrics": metrics,
            "spans": spans,
            "claims": claims,
            "clusters": clusters,
            "roster": roster,
            "gate_log": self.gate_log[-40:],
            "tool_log": self.tool_log[-40:],
            "pageout_log": self.pageout_log[-20:],
        }


state = _StudioState()
app = FastAPI(title="SenseMem Duplex Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _slow_archive_tool() -> Tool[_SlowArchiveIn, _SlowArchiveOut]:
    def handle(inp: _SlowArchiveIn) -> _SlowArchiveOut:
        t0 = time.monotonic()
        time.sleep(0.32)
        return _SlowArchiveOut(
            note=f"Prior record verified for: {inp.topic}",
            elapsed_ms=round((time.monotonic() - t0) * 1000),
        )

    return Tool(
        name="archive_slow_lookup",
        description="Simulates a 320ms archival query running asynchronously.",
        input_model=_SlowArchiveIn,
        output_model=_SlowArchiveOut,
        handler=handle,
    )


def _serialize_spoken_delta(event: DuplexServerEvent) -> dict[str, object]:
    assert isinstance(event, SpokenDeltaEvent)
    payload: dict[str, object] = {
        "kind": "spoken_delta",
        "unit_index": event.unit_index,
        "text": event.text,
        "sample_rate": event.sample_rate,
    }
    if event.audio_pcm_bytes:
        payload["audio_base64"] = base64.b64encode(event.audio_pcm_bytes).decode("ascii")
    return payload


_EVENT_SERIALIZERS: Mapping[type[object], Callable[[DuplexServerEvent], dict[str, object]]] = {
    SessionCreatedEvent: lambda e: (
        {
            "kind": "session_created",
            "session_id": e.session_id,
            "session_config": dict(e.session_config),
        }
        if isinstance(e, SessionCreatedEvent)
        else {}
    ),
    UnitStartedEvent: lambda e: (
        {
            "kind": "unit_started",
            "unit_index": e.unit_index,
            "input_id": e.input_id,
            "standalone_events": list(e.standalone_events),
            "tool_events": list(e.tool_events),
        }
        if isinstance(e, UnitStartedEvent)
        else {}
    ),
    UnitCommittedEvent: lambda e: (
        {"kind": "unit_committed", "unit_index": e.unit_index}
        if isinstance(e, UnitCommittedEvent)
        else {}
    ),
    SpokenDeltaEvent: _serialize_spoken_delta,
    SpokenEndEvent: lambda e: (
        {
            "kind": "spoken_end",
            "unit_index": e.unit_index,
            "reason": e.reason,
            "full_text": e.full_text,
        }
        if isinstance(e, SpokenEndEvent)
        else {}
    ),
    ThinkBeginEvent: lambda e: (
        {"kind": "think_begin", "unit_index": e.unit_index}
        if isinstance(e, ThinkBeginEvent)
        else {}
    ),
    ThinkDeltaEvent: lambda e: (
        {"kind": "think_delta", "unit_index": e.unit_index, "text": e.text}
        if isinstance(e, ThinkDeltaEvent)
        else {}
    ),
    ThinkEndEvent: lambda e: (
        {
            "kind": "think_end",
            "unit_index": e.unit_index,
            "full_text": e.full_text,
        }
        if isinstance(e, ThinkEndEvent)
        else {}
    ),
    ToolCallBeginEvent: lambda e: (
        {
            "kind": "tool_begin",
            "unit_index": e.unit_index,
            "tool_call_id": e.tool_call_id,
            "name": e.name,
        }
        if isinstance(e, ToolCallBeginEvent)
        else {}
    ),
    ToolCallDoneEvent: lambda e: (
        {
            "kind": "tool_done",
            "unit_index": e.unit_index,
            "tool_call_id": e.tool_call_id,
            "name": e.name,
            "arguments_raw": e.arguments_raw,
            "error_code": e.error_code,
            "error_message": e.error_message,
        }
        if isinstance(e, ToolCallDoneEvent)
        else {}
    ),
    NonSpokenEndEvent: lambda e: (
        {
            "kind": "non_spoken_end",
            "unit_index": e.unit_index,
            "reason": e.reason,
        }
        if isinstance(e, NonSpokenEndEvent)
        else {}
    ),
    WarningEvent: lambda e: (
        {"kind": "warning", "message": e.message} if isinstance(e, WarningEvent) else {}
    ),
    SessionClosedEvent: lambda e: (
        {
            "kind": "session_closed",
            "reason": e.reason,
            "message": e.message,
        }
        if isinstance(e, SessionClosedEvent)
        else {}
    ),
}


def _serialize_server_event(event: DuplexServerEvent) -> dict[str, object]:
    serializer = _EVENT_SERIALIZERS.get(type(event))
    if serializer is None:
        return {"kind": "other", "event_type": type(event).__name__}
    return serializer(event)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/scenarios")
def list_scenarios() -> dict[str, object]:
    return {
        "scenarios": [
            {
                "id": spec.id,
                "title": spec.title,
                "description": spec.description,
                "unit_count": spec.unit_count,
                "kv_context_max_tokens": spec.duplex_config.kv_context_max_tokens,
                "kv_context_low_tokens": spec.duplex_config.kv_context_low_tokens,
            }
            for spec in SCENARIOS.values()
        ],
        "live_api_key_configured": bool(os.environ.get("MODELBEST_API_KEY")),
    }


@app.get("/api/session/state")
def get_session_state() -> dict[str, object]:
    return state.snapshot()


@app.post("/api/session/reset")
def reset_session() -> dict[str, object]:
    state.reset()
    return {"ok": True}


@app.post("/api/spans/{span_id}/zoom")
def zoom_span(span_id: str) -> dict[str, object]:
    if state.session is None:
        raise HTTPException(status_code=404, detail="No active or completed session available")
    result = state.session.tools.execute(
        ToolCall(
            id=f"ui_zoom_{span_id[:8]}",
            name="sensemem_zoom_span",
            arguments={
                "span_id": span_id,
                "include_claims": True,
                "run_lazy_plugins": True,
            },
        )
    )
    if result.error is not None:
        raise HTTPException(status_code=400, detail=result.error.message)
    out = result.document()["output"]
    return dict(out) if isinstance(out, Mapping) else {}


@app.websocket("/ws/studio")
async def ws_studio(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        start_msg = await websocket.receive_json()
        mode = str(start_msg.get("mode", "simulator"))
        scenario_id = str(start_msg.get("scenario_id", "kv_eviction_workshop"))
        if mode == "live":
            await _run_live_proxy(websocket, start_msg)
        else:
            if scenario_id not in SCENARIOS:
                scenario_id = "kv_eviction_workshop"
            pace_s = max(0.15, min(2.0, float(start_msg.get("pace_s", 0.75))))
            await _run_simulator_session(websocket, scenario_id, pace_s)
    except WebSocketDisconnect:
        return
    except Exception as exc:
        with suppress(Exception):
            await websocket.send_json({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})


async def _send_json_safe(websocket: WebSocket, payload: dict[str, object]) -> None:
    with suppress(Exception):
        await websocket.send_json(payload)


async def _record_gate(
    websocket: WebSocket,
    event_id: str,
    kind: str,
    decision: ProactiveEventDecision,
    salience: float,
) -> None:
    entry: dict[str, object] = {
        "event_id": event_id,
        "kind": kind,
        "allowed": decision.allowed,
        "deferred": decision.deferred,
        "reason": decision.reason,
        "salience": round(salience, 2),
        "ts": round(time.time(), 2),
    }
    state.gate_log.append(entry)
    await _send_json_safe(websocket, {"kind": "gate_decision", "entry": entry})


def _find_target_claim(memory: Memory) -> str | None:
    for c in memory.query_claims(status="active"):
        if "drawer a" in str(c.object_value).lower():
            return c.claim_id
    active = memory.query_claims(status="active")
    return active[0].claim_id if active else None


def _find_first_span() -> str | None:
    if state.session is None:
        return None
    spans = state.session.ledger.list_spans()
    return spans[0].span_id if spans else None


async def _trigger_badge_contradiction() -> None:
    if state.session is None:
        return
    await state.session.notify_event(
        "contra_badge_unit3",
        "contradiction",
        "Camera sees desk badge in drawer B instead of drawer A.",
        salience=0.68,
        dedup_key="badge_move_u3",
    )


def _make_simulator_callbacks(
    websocket: WebSocket, memory: Memory
) -> tuple[
    Callable[[str, str, ProactiveEventDecision, float], None],
    Callable[[DuplexServerEvent], Awaitable[None]],
    Callable[[str, str], Awaitable[None]],
    Callable[[], str | None],
    Callable[[], str | None],
    Callable[[], Awaitable[None]],
]:
    def _on_gate(
        event_id: str, kind: str, decision: ProactiveEventDecision, salience: float
    ) -> None:
        state.spawn_task(_record_gate(websocket, event_id, kind, decision, salience))

    async def _on_event(event: DuplexServerEvent) -> None:
        payload = _serialize_server_event(event)
        if isinstance(event, ToolCallDoneEvent):
            state.tool_log.append(
                {
                    "tool_call_id": event.tool_call_id,
                    "name": event.name,
                    "arguments_raw": event.arguments_raw,
                    "direction": "call",
                }
            )
        await _send_json_safe(websocket, payload)

    async def _on_wire_note(channel: str, content: str) -> None:
        if channel == "standalone":
            state.pageout_log.append({"content": content, "ts": round(time.time(), 2)})
            await _send_json_safe(websocket, {"kind": "standalone_event_sent", "content": content})
            return
        call_id = channel.removeprefix("tool_result:")
        state.tool_log.append({"tool_call_id": call_id, "result": content, "direction": "result"})
        await _send_json_safe(
            websocket, {"kind": "tool_result_sent", "tool_call_id": call_id, "content": content}
        )

    return (
        _on_gate,
        _on_event,
        _on_wire_note,
        lambda: _find_target_claim(memory),
        _find_first_span,
        _trigger_badge_contradiction,
    )


async def _run_simulator_session(websocket: WebSocket, scenario_id: str, pace_s: float) -> None:
    state.reset()
    state.mode = "simulator"
    state.scenario_id = scenario_id
    spec = SCENARIOS[scenario_id]
    memory = state.ensure_memory()
    (
        on_gate,
        on_event,
        on_wire_note,
        find_target_claim,
        find_first_span,
        trigger_contradiction,
    ) = _make_simulator_callbacks(websocket, memory)
    handler = make_simulator_handler(
        scenario_id,
        on_wire_note,
        find_target_claim_id=find_target_claim,
        find_first_span_id=find_first_span,
        on_trigger_contradiction=trigger_contradiction,
    )

    async with ws_server.serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        client = MiniCPMO5RealtimeClient(
            api_key="sk-studio-local",
            config=MiniCPMO5SessionConfig(base_url=f"ws://127.0.0.1:{port}/v1/realtime"),
        )
        async with DuplexMemorySession(
            memory,
            client,
            config=spec.duplex_config,
            extra_tools=(_slow_archive_tool(),),
            on_event=on_event,
            on_gate_decision=on_gate,
        ) as session:
            state.session = session
            await _send_json_safe(
                websocket,
                {
                    "kind": "session_started",
                    "mode": "simulator",
                    "scenario_id": scenario_id,
                    "kv_max_tokens": spec.duplex_config.kv_context_max_tokens,
                    "kv_low_tokens": spec.duplex_config.kv_context_low_tokens,
                },
            )
            for idx in range(spec.unit_count):
                label, detail = scene_caption(scenario_id, idx)
                await _send_json_safe(
                    websocket,
                    {
                        "kind": "unit_frame",
                        "unit_index": idx,
                        "label": label,
                        "detail": detail,
                    },
                )
                await session.push_unit(build_unit(idx, active=idx % 2 == 0))
                await asyncio.sleep(pace_s)
                await _send_json_safe(
                    websocket, {"kind": "state_snapshot", "snapshot": state.snapshot()}
                )

            await asyncio.sleep(0.45)
            await session.seal_pending_span()
            await _send_json_safe(
                websocket, {"kind": "state_snapshot", "snapshot": state.snapshot()}
            )
            await _send_json_safe(websocket, {"kind": "scenario_complete"})


async def _run_live_proxy(websocket: WebSocket, start_msg: dict[str, object]) -> None:
    api_key = str(start_msg.get("api_key") or os.environ.get("MODELBEST_API_KEY") or "").strip()
    if not api_key:
        await _send_json_safe(
            websocket,
            {
                "kind": "error",
                "message": "MODELBEST_API_KEY is required for MiniCPM-o-5.5 Live mode.",
            },
        )
        return

    state.reset()
    state.mode = "live"
    state.scenario_id = "live"
    memory = state.ensure_memory()
    o5_mode: MiniCPMO5Mode = "omni" if str(start_msg.get("o5_mode", "omni")) == "omni" else "audio"
    ref_lang_raw = start_msg.get("ref_audio_lang")
    ref_lang: MiniCPMO5RefAudioLang | None = (
        "zh" if ref_lang_raw == "zh" else ("en" if ref_lang_raw == "en" else None)
    )

    def _on_gate(
        event_id: str, kind: str, decision: ProactiveEventDecision, salience: float
    ) -> None:
        state.spawn_task(_record_gate(websocket, event_id, kind, decision, salience))

    async def _on_event(event: DuplexServerEvent) -> None:
        await _send_json_safe(websocket, _serialize_server_event(event))

    async def _on_error(exc: Exception) -> None:
        await _send_json_safe(websocket, {"kind": "error", "message": str(exc)})

    client = MiniCPMO5RealtimeClient(
        api_key=api_key,
        config=MiniCPMO5SessionConfig(
            model=str(start_msg.get("model") or "MiniCPM-o-5.5"),
            mode=o5_mode,
            ref_audio_lang=ref_lang,
            fc_duplex=True,
            generate_audio=True,
        ),
    )
    cfg = DuplexSessionConfig(stream_id="studio-live-o55", run_seal_plugins=False)
    async with DuplexMemorySession(
        memory,
        client,
        config=cfg,
        on_event=_on_event,
        on_error=_on_error,
        on_gate_decision=_on_gate,
    ) as session:
        state.session = session
        await _send_json_safe(
            websocket,
            {
                "kind": "session_started",
                "mode": "live",
                "o5_mode": o5_mode,
                "kv_max_tokens": cfg.kv_context_max_tokens,
                "kv_low_tokens": cfg.kv_context_low_tokens,
            },
        )
        unit_index = 0
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")
            if mtype == "stop":
                break
            if mtype == "unit":
                audio_b64 = msg.get("audio_base64")
                video_b64 = msg.get("video_frame_base64")
                pcm = base64.b64decode(str(audio_b64)) if audio_b64 else None
                frames = (base64.b64decode(str(video_b64)),) if video_b64 else ()
                await session.push_unit(
                    DuplexUnitInput(
                        unit_index=unit_index,
                        audio_pcm_f32=pcm,
                        video_frames_jpeg=frames,
                    )
                )
                unit_index += 1
                await _send_json_safe(
                    websocket, {"kind": "state_snapshot", "snapshot": state.snapshot()}
                )
