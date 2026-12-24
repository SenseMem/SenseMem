"""FastAPI backend for SenseMem Duplex Studio (Simulator and MiniCPM-o-5.5 Live proxy)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path

import websockets.asyncio.server as ws_server
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from examples.duplex_studio.scenarios import (
    ROBOT_MIC_GEOMETRY,
    SCENARIOS,
    StudioEmbedder,
    StudioLazyOCRPlugin,
    build_robot_doa_unit,
    build_unit,
    make_simulator_handler,
    scene_caption,
)
from sensemem import Memory
from sensemem.builtin_plugins.agentic_identity import AgenticIdentityPlugin
from sensemem.builtin_plugins.doa import DoAPlugin
from sensemem.builtin_plugins.face import FacePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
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
    UnitMetricsEvent,
    UnitStartedEvent,
    WarningEvent,
)
from sensemem.tools import Tool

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
        self.session: DuplexMemorySession | None = None
        self.stream_id: str | None = None
        self.span_meta_snapshot: dict[str, dict[str, object]] = {}
        self.gate_log: list[dict[str, object]] = []
        self.tool_log: list[dict[str, object]] = []
        self.pageout_log: list[dict[str, object]] = []
        self.latest_roster: list[dict[str, object]] = []
        self.bg_tasks: set[asyncio.Task[None]] = set()
        self.lock = asyncio.Lock()
        self.scenario_id: str = "kv_eviction_workshop"
        self.mode: str = "simulator"

    def spawn_task(self, coro: Awaitable[None]) -> None:
        async def _runner() -> None:
            await coro

        task = asyncio.create_task(_runner())
        self.bg_tasks.add(task)
        task.add_done_callback(self.bg_tasks.discard)

    def ensure_memory(self, *, scenario_id: str, o5_mode: str = "omni") -> Memory:
        if self.memory is None:
            self.temp_dir = Path(tempfile.mkdtemp(prefix="sensemem_studio_"))
            memory = Memory(self.temp_dir, embedder=StudioEmbedder())
            if scenario_id == "kv_eviction_workshop":
                memory.register_plugin(StudioLazyOCRPlugin())
            elif scenario_id == "robot_who_is_who_doa":
                memory.register_plugin(DoAPlugin(geometry=ROBOT_MIC_GEOMETRY), replace=True)
                memory.register_plugin(
                    FacePlugin(
                        open_set_clustering=True,
                        camera_fov_deg=ROBOT_MIC_GEOMETRY.camera_fov_deg,
                        trigger_tiers=frozenset({"lazy_read_time"}),
                    ),
                    replace=True,
                )
                memory.register_plugin(
                    VoiceprintPlugin(
                        open_set_clustering=True,
                        trigger_tiers=frozenset({"lazy_read_time"}),
                    ),
                    replace=True,
                )
                memory.register_plugin(AgenticIdentityPlugin(), replace=True)
            # live mode (especially o5_mode="audio") and other scenarios register no extra plugins.
            _ = o5_mode
            self.memory = memory
        return self.memory

    def capture_span_snapshot(self) -> None:
        if self.session is None:
            return
        self.stream_id = self.session.ledger.stream_id
        self.span_meta_snapshot = {
            meta.span_id: asdict(meta) for meta in self.session.ledger.list_spans()
        }

    def reset(self) -> None:
        self.session = None
        self.stream_id = None
        self.span_meta_snapshot.clear()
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
        self.latest_roster.clear()

    def _active_entity_labels(self) -> dict[str, str]:
        labels: dict[str, str] = {}
        if self.memory is None:
            return labels
        with suppress(SenseMemError):
            for claim in self.memory.query_claims(kind="entity_label", status="active"):
                val = claim.object_value
                if isinstance(val, Mapping) and isinstance(val.get("name"), str):
                    labels[claim.subject_id] = val["name"]
                elif isinstance(val, str) and val.strip():
                    labels[claim.subject_id] = val.strip()
        return labels

    def _enriched_roster(self) -> list[dict[str, object]]:
        labels_by_entity = self._active_entity_labels()
        by_entity: dict[str, dict[str, object]] = {}
        for item in self.latest_roster:
            entry = dict(item)
            keys = [
                str(entry.get(k) or "")
                for k in ("entity_id", "face_cluster_id", "voice_cluster_id")
            ]
            for candidate_key in keys:
                if candidate_key and candidate_key in labels_by_entity:
                    entry["display_name"] = labels_by_entity[candidate_key]
                    break
            key = next((k for k in keys if k), "")
            if key:
                by_entity[key] = entry
        known_keys = {
            str(r.get(k) or "")
            for r in by_entity.values()
            for k in ("entity_id", "face_cluster_id", "voice_cluster_id")
            if r.get(k)
        }
        for entity_id, name in labels_by_entity.items():
            if entity_id not in known_keys:
                by_entity[entity_id] = {
                    "entity_id": entity_id,
                    "display_name": name,
                    "azimuth_deg": None,
                    "in_fov": False,
                    "posterior": 1.0,
                }
        return list(by_entity.values())

    def snapshot(self) -> dict[str, object]:
        metrics = asdict(self.session.metrics()) if self.session is not None else None
        spans: list[dict[str, object]] = []
        if self.session is not None:
            spans = [asdict(meta) for meta in self.session.ledger.list_spans()]
        elif self.span_meta_snapshot:
            spans = list(self.span_meta_snapshot.values())
        claims: list[dict[str, object]] = []
        clusters: list[dict[str, object]] = []
        if self.memory is not None:
            with suppress(SenseMemError):
                active_claims = self.memory.query_claims(status="active")
                retracted_claims = self.memory.query_claims(status="retracted")
                for c in (*active_claims[:60], *retracted_claims[:20]):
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
        roster = self._enriched_roster()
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


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        state.reset()


app = FastAPI(title="SenseMem Duplex Studio", lifespan=_lifespan)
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
    UnitMetricsEvent: lambda e: (
        {
            "kind": "unit_metrics",
            "unit_index": e.unit_index,
            "metrics": dict(e.metrics),
        }
        if isinstance(e, UnitMetricsEvent)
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
    if state.lock.locked():
        raise HTTPException(status_code=409, detail="Cannot reset while a studio session is active")
    state.reset()
    return {"ok": True}


def _span_zoom_metadata(span_id: str) -> tuple[str, list[int], dict[str, int]]:
    assert state.memory is not None
    if state.session is not None:
        meta = state.session.ledger.get_span_meta(span_id)
        if meta is None:
            return "", [], {}
        stream_id = state.session.ledger.stream_id
        summary, start_ns, end_ns = meta.summary, meta.mono_start_ns, meta.mono_end_ns
    else:
        snap = state.span_meta_snapshot.get(span_id)
        if snap is None or state.stream_id is None:
            return "", [], {}
        stream_id = state.stream_id
        summary = str(snap.get("summary", ""))
        start_ns = int(str(snap.get("mono_start_ns", 0)))
        end_ns = int(str(snap.get("mono_end_ns", 0)))
    slices = state.memory.load_evidence_window(stream_id, start_ns, end_ns)
    channels = {
        channel_id: len(ch_slice.blob_ids) + ch_slice.sample_count
        for channel_id, ch_slice in slices.items()
    }
    return summary, [start_ns, end_ns], channels


@app.post("/api/spans/{span_id}/zoom")
def zoom_span(span_id: str) -> dict[str, object]:
    if state.memory is None:
        raise HTTPException(status_code=404, detail="No active or completed session available")
    summary, mono_window, channels = _span_zoom_metadata(span_id)
    try:
        results = state.memory.zoom_evidence_span(span_id)
    except SenseMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    derived_views: list[dict[str, object]] = []
    for res in results:
        if not res.ok or res.output is None:
            continue
        for view in res.output.derived_views:
            derived_views.append(
                {
                    "plugin_id": res.plugin_id,
                    "kind": view.kind,
                    "text": view.text,
                }
            )
    claims = [
        {
            "claim_id": c.claim_id,
            "kind": c.kind,
            "subject_id": c.subject_id,
            "predicate": c.predicate,
            "object_value": str(c.object_value),
            "confidence": round(c.confidence, 3),
            "status": c.status,
        }
        for c in state.memory.query_claims(span_id=span_id)
    ]
    return {
        "span_id": span_id,
        "summary": summary,
        "mono_window_ns": mono_window,
        "channels": channels,
        "claims": claims,
        "derived_views": derived_views,
        "lazy_plugin_count": len(results),
    }


@app.websocket("/ws/studio")
async def ws_studio(websocket: WebSocket) -> None:
    await websocket.accept()
    if state.lock.locked():
        await _send_json_safe(
            websocket,
            {"kind": "error", "message": "Another studio session is currently active."},
        )
        return
    try:
        start_msg = await websocket.receive_json()
        mode = str(start_msg.get("mode", "simulator"))
        scenario_id = str(start_msg.get("scenario_id", "kv_eviction_workshop"))
        async with state.lock:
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
        with suppress(json.JSONDecodeError, TypeError):
            parsed = json.loads(content)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("roster"), list):
                state.latest_roster = [dict(r) for r in parsed["roster"] if isinstance(r, Mapping)]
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
    memory = state.ensure_memory(scenario_id=scenario_id)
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
        all_units_committed = asyncio.Event()

        async def _awaited_on_event(event: DuplexServerEvent) -> None:
            if isinstance(event, UnitCommittedEvent) and event.unit_index == spec.unit_count - 1:
                all_units_committed.set()
            await on_event(event)

        async with DuplexMemorySession(
            memory,
            client,
            config=spec.duplex_config,
            extra_tools=(_slow_archive_tool(),),
            on_event=_awaited_on_event,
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
                unit = (
                    build_robot_doa_unit(idx)
                    if scenario_id == "robot_who_is_who_doa"
                    else build_unit(idx, active=idx % 2 == 0)
                )
                await session.push_unit(unit)
                await asyncio.sleep(pace_s)
                await _send_json_safe(
                    websocket, {"kind": "state_snapshot", "snapshot": state.snapshot()}
                )

            with suppress(TimeoutError):
                await asyncio.wait_for(all_units_committed.wait(), timeout=4.0)
            await asyncio.sleep(0.35)
            await session.seal_pending_span()
            state.capture_span_snapshot()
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

    o5_mode: MiniCPMO5Mode = "omni" if str(start_msg.get("o5_mode", "omni")) == "omni" else "audio"
    state.reset()
    state.mode = "live"
    state.scenario_id = "live"
    memory = state.ensure_memory(scenario_id="live", o5_mode=o5_mode)
    ref_lang_raw = start_msg.get("ref_audio_lang")
    ref_lang: MiniCPMO5RefAudioLang | None = (
        "zh" if ref_lang_raw == "zh" else ("en" if ref_lang_raw == "en" else None)
    )

    def _on_gate(
        event_id: str, kind: str, decision: ProactiveEventDecision, salience: float
    ) -> None:
        state.spawn_task(_record_gate(websocket, event_id, kind, decision, salience))

    async def _on_event(event: DuplexServerEvent) -> None:
        if isinstance(event, ToolCallDoneEvent):
            state.tool_log.append(
                {
                    "tool_call_id": event.tool_call_id,
                    "name": event.name,
                    "arguments_raw": event.arguments_raw,
                    "direction": "call",
                }
            )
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
        try:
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
        finally:
            state.capture_span_snapshot()
            await _send_json_safe(
                websocket, {"kind": "state_snapshot", "snapshot": state.snapshot()}
            )
            state.session = None
