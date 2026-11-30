"""FastAPI server exposing the SenseMem Live real-time AV WebSocket, zoom-in, and asset endpoints."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from examples.live.config import LiveDemoConfig
from examples.live.engine import LiveMemoryEngine, decode_data_url
from sensemem import MemoryNotFoundError, SenseMemError

STATIC_DIR = Path(__file__).resolve().parent / "static"


async def _dispatch_ws_message(runtime: LiveMemoryEngine, msg: dict[str, object]) -> None:
    msg_type = msg.get("type")
    if msg_type == "video_clip":
        raw_clip = msg.get("data")
        if isinstance(raw_clip, str) and raw_clip:
            media_type = str(msg.get("media_type") or "video/webm")
            dur_val = msg.get("duration_ms", 3000)
            duration_ms = int(dur_val) if isinstance(dur_val, (int, float)) else 3000
            motion_val = msg.get("motion", 0.0)
            motion = float(motion_val) if isinstance(motion_val, (int, float)) else 0.0
            await runtime.ingest_video_clip(
                decode_data_url(raw_clip),
                media_type=media_type,
                duration_ms=duration_ms,
                motion_score=motion,
                force_analyze=bool(msg.get("force", False)),
            )
    elif msg_type == "vad_start":
        await runtime.handle_vad_start()
    elif msg_type == "speech_partial":
        text = str(msg.get("text") or "").strip()
        if text:
            runtime.schedule_recall(text, trigger="mid_speech")
    elif msg_type == "speech_final":
        text = str(msg.get("text") or "").strip()
        raw_audio = msg.get("audio")
        audio_bytes = (
            decode_data_url(raw_audio) if isinstance(raw_audio, str) and raw_audio else None
        )
        audio_mime = str(msg.get("audio_mime") or "audio/webm")
        turn_id = str(msg.get("turn_id") or "") or None
        await runtime.handle_speech_final(
            text=text,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            turn_id=turn_id,
        )
    elif msg_type == "manual_recall":
        query = str(msg.get("query") or "").strip()
        if query:
            runtime.schedule_recall(query, trigger="manual")


async def _serve_ws(runtime: LiveMemoryEngine, socket: WebSocket) -> None:
    await socket.accept()
    send_lock = asyncio.Lock()

    async def publish(payload: dict[str, object]) -> None:
        async with send_lock:
            await socket.send_json(payload)

    runtime.subscribe(publish)
    try:
        await publish(await runtime.memory_state_payload())
        if runtime.latest_recall is not None:
            await publish({"type": "recall", **runtime.latest_recall.to_dict()})

        while True:
            msg = await socket.receive_json()
            if isinstance(msg, dict):
                await _dispatch_ws_message(runtime, msg)
    except WebSocketDisconnect:
        pass
    finally:
        runtime.unsubscribe(publish)


def _register_media_routes(app: FastAPI, runtime: LiveMemoryEngine) -> None:
    @app.post("/api/events/{event_id}/zoom")
    async def post_zoom(event_id: str) -> dict[str, object]:
        try:
            return await runtime.zoom_in_event(event_id)
        except MemoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SenseMemError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/api/assets/{memory_id}/{asset_id}")
    async def get_asset(memory_id: str, asset_id: str) -> Response:
        try:
            blob = await runtime.read_asset(memory_id, asset_id)
        except MemoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SenseMemError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return Response(content=blob.data, media_type=blob.media_type)


def _register_routes(app: FastAPI, runtime: LiveMemoryEngine) -> None:
    @app.get("/api/config")
    async def get_config() -> dict[str, object]:
        return {
            "has_llm": runtime.config.has_llm,
            "chat_model": runtime.config.chat_model if runtime.config.has_llm else "offline-demo",
            "embedding_mode": (
                "local-fast-hash (<10ms)"
                if runtime.config.use_local_hash_embedder
                else f"vLLM {runtime.config.embedding_model} ({runtime.config.embedding_dimension}d)"
            ),
            "data_dir": str(runtime.config.data_dir),
        }

    @app.get("/api/memories")
    async def get_memories() -> dict[str, object]:
        return await runtime.memory_state_payload()

    @app.delete("/api/memories")
    async def delete_memories() -> dict[str, object]:
        deleted = await runtime.clear_memories()
        return {"deleted": deleted}

    @app.post("/api/compact")
    async def post_compact() -> dict[str, object]:
        return await runtime.compact_events()

    @app.websocket("/ws/live")
    async def ws_live(socket: WebSocket) -> None:
        await _serve_ws(runtime, socket)

    _register_media_routes(app, runtime)


def create_app(
    config: LiveDemoConfig | None = None,
    *,
    engine: LiveMemoryEngine | None = None,
) -> FastAPI:
    resolved_config = config or LiveDemoConfig.from_env()
    runtime = engine or LiveMemoryEngine(resolved_config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await runtime.start()
        try:
            yield
        finally:
            await runtime.close()

    app = FastAPI(title="SenseMem Live", lifespan=lifespan)
    app.state.engine = runtime
    _register_routes(app, runtime)

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app
