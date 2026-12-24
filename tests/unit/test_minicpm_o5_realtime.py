"""Unit and local WebSocket round-trip tests for the MiniCPM-o-5.5 realtime adapter."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from typing import cast

import pytest
import websockets.asyncio.server as ws_server
from pydantic import BaseModel

from sensemem.exceptions import ModelError, ValidationError
from sensemem.models.minicpm_o5_realtime import (
    DuplexServerEvent,
    DuplexUnitInput,
    MiniCPMO5RealtimeClient,
    MiniCPMO5SessionConfig,
    NonSpokenEndEvent,
    OrdinaryDoneEvent,
    OrdinaryOutputDeltaEvent,
    SessionClosedEvent,
    SessionCreatedEvent,
    SessionQueuedEvent,
    SessionQueueDoneEvent,
    SpokenDeltaEvent,
    SpokenEndEvent,
    ThinkBeginEvent,
    ThinkDeltaEvent,
    ThinkEndEvent,
    ToolCallBeginEvent,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    UnitCommittedEvent,
    UnitMetricsEvent,
    UnitStartedEvent,
    UnknownEvent,
    WarningEvent,
    build_input_append_frame,
    build_realtime_ws_url,
    build_session_close_frame,
    build_session_init_frame,
    build_standalone_event_frame,
    build_tool_result_frame,
    pad_or_trim_pcm_f32_unit,
    parse_o5_server_event,
)
from sensemem.tools import Tool


class _DummyIn(BaseModel):
    query: str


class _DummyOut(BaseModel):
    ok: bool


def _dummy_tool_def() -> Tool[_DummyIn, _DummyOut]:
    return Tool(
        name="sensemem_recall",
        description="Search memory",
        input_model=_DummyIn,
        output_model=_DummyOut,
        handler=lambda _in: _DummyOut(ok=True),
    )


def test_build_realtime_ws_url_and_validation() -> None:
    cfg = MiniCPMO5SessionConfig(
        model="MiniCPM-o-5.5",
        mode="omni",
        ref_audio_lang="zh",
    )
    url = build_realtime_ws_url(cfg)
    assert url.startswith("wss://api.modelbest.cn/v1/realtime?")
    assert "model=MiniCPM-o-5.5" in url
    assert "mode=omni" in url
    assert "ref_audio_lang=zh" in url
    assert cfg.send_init_immediately is True

    with pytest.raises(ValidationError):
        MiniCPMO5SessionConfig(mode="video")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MiniCPMO5SessionConfig(ref_audio_lang="fr")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MiniCPMO5SessionConfig(base_url="https://api.modelbest.cn/v1/realtime")


def test_wire_builders_match_official_o55_spec() -> None:
    tool = _dummy_tool_def()
    cfg = MiniCPMO5SessionConfig(fc_duplex=True, generate_audio=True)
    init = build_session_init_frame(cfg, (tool.definition,))
    assert init["type"] == "session.init"
    payload = cast(Mapping[str, object], init["payload"])
    assert payload == {
        "fc_duplex": True,
        "system": {
            "segments": [{"kind": "text", "text": cfg.system_prompt}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "sensemem_recall",
                        "description": "Search memory",
                        "parameters": tool.definition.document()["input_schema"],
                    },
                }
            ],
        },
        "generate_audio": True,
    }

    ordinary_cfg = MiniCPMO5SessionConfig(
        fc_duplex=False,
        mode="audio",
        system_prompt="Be concise.",
        generate_audio=False,
    )
    ordinary_init = build_session_init_frame(ordinary_cfg)
    assert ordinary_init == {
        "type": "session.init",
        "payload": {
            "fc_duplex": False,
            "system_prompt": "Be concise.",
            "use_tts": False,
        },
    }

    pcm = b"\x00\x00\x00\x00" * 16
    jpeg = b"\xff\xd8\xff\xd9"
    unit = DuplexUnitInput(
        unit_index=3,
        audio_pcm_f32=pcm,
        video_frames_jpeg=(jpeg,),
    )
    appended = build_input_append_frame(unit, fc_duplex=True, mode="omni")
    assert appended["type"] == "input.append"
    body = cast(Mapping[str, object], appended["input"])
    assert body["input_id"] == "unit_000003"
    assert "sample_rate" not in body
    assert "max_slice_nums" not in body
    assert base64.b64decode(cast(str, body["audio_base64"])) == pcm
    assert body["video_frames"] == [base64.b64encode(jpeg).decode("ascii")]

    ordinary_unit = build_input_append_frame(
        DuplexUnitInput(unit_index=0, audio_pcm_f32=pcm),
        fc_duplex=False,
        mode="audio",
    )
    ordinary_body = cast(Mapping[str, object], ordinary_unit["input"])
    assert "audio" in ordinary_body
    assert "audio_base64" not in ordinary_body

    with pytest.raises(ValidationError):
        build_input_append_frame(unit, fc_duplex=True, mode="audio")
    with pytest.raises(ValidationError):
        build_input_append_frame(
            DuplexUnitInput(unit_index=0, audio_pcm_f32=pcm),
            fc_duplex=True,
            mode="omni",
        )
    with pytest.raises(ValidationError):
        build_input_append_frame(
            DuplexUnitInput(unit_index=0, audio_pcm_f32=pcm, video_frames_jpeg=(jpeg, jpeg)),
            fc_duplex=True,
            mode="omni",
        )

    assert len(pad_or_trim_pcm_f32_unit(b"\x01\x02\x03\x04", sample_rate=16_000)) == 64_000
    assert len(pad_or_trim_pcm_f32_unit(b"\x00" * 80_000, sample_rate=16_000)) == 64_000
    with pytest.raises(ValidationError):
        pad_or_trim_pcm_f32_unit(b"\x01\x02\x03")

    assert build_tool_result_frame("tc_1", '{"ok":true}') == {
        "type": "input.tool_result",
        "tool_call_id": "tc_1",
        "content": '{"ok":true}',
    }
    assert build_standalone_event_frame("evt_1", "hello") == {
        "type": "input.standalone_event",
        "event_id": "evt_1",
        "content": "hello",
    }
    assert build_session_close_frame() == {"type": "session.close"}

    with pytest.raises(ValidationError):
        DuplexUnitInput(unit_index=0)
    with pytest.raises(ValidationError):
        DuplexUnitInput(unit_index=0, audio_pcm_f32=b"123")


def test_parse_o5_server_events_and_errors() -> None:
    audio_raw = b"\x01\x02\x03\x04"
    cases: list[tuple[Mapping[str, object], DuplexServerEvent]] = [
        ({"type": "session.queued", "queue_position": 2}, SessionQueuedEvent(position=2)),
        ({"type": "session.queue_done"}, SessionQueueDoneEvent()),
        (
            {
                "type": "session.created",
                "session_id": "s1",
                "session_config": {"fc_duplex": True},
            },
            SessionCreatedEvent(session_id="s1", session_config={"fc_duplex": True}),
        ),
        (
            {
                "type": "response.unit.started",
                "unit_index": 5,
                "input_id": "unit_000005",
                "standalone_events": [{"event_id": "e1"}],
                "tool_events": [{"type": "tool_started", "tool_call_id": "t1"}],
            },
            UnitStartedEvent(
                unit_index=5,
                input_id="unit_000005",
                standalone_events=("e1",),
                tool_events=("tool_started:t1",),
            ),
        ),
        (
            {
                "type": "response.unit.metrics",
                "schema": "o5.unit.metrics.v1",
                "unit_index": 5,
                "input_id": "unit_000005",
                "status": "ok",
                "wall_clock_ms": 189.6,
                "queue_wait_ms": 0.4,
                "kv_cache_length": 1520,
                "trace_id": "tr_1",
            },
            UnitMetricsEvent(
                unit_index=5,
                input_id="unit_000005",
                status="ok",
                wall_clock_ms=189.6,
                queue_wait_ms=0.4,
                kv_cache_length=1520,
                trace_id="tr_1",
                metrics={
                    "type": "response.unit.metrics",
                    "schema": "o5.unit.metrics.v1",
                    "unit_index": 5,
                    "input_id": "unit_000005",
                    "status": "ok",
                    "wall_clock_ms": 189.6,
                    "queue_wait_ms": 0.4,
                    "kv_cache_length": 1520,
                    "trace_id": "tr_1",
                },
            ),
        ),
        ({"type": "response.unit.committed", "unit_index": 5}, UnitCommittedEvent(unit_index=5)),
        (
            {
                "type": "response.spoken.delta",
                "unit_index": 5,
                "steps": [
                    {"kind": "text", "text": "hi "},
                    {"kind": "pending"},
                    {"kind": "text", "text": "there"},
                ],
                "audio": base64.b64encode(audio_raw).decode("ascii"),
                "sample_rate": 24_000,
            },
            SpokenDeltaEvent(
                unit_index=5, text="hi there", audio_pcm_bytes=audio_raw, sample_rate=24_000
            ),
        ),
        (
            {
                "type": "response.spoken.end",
                "unit_index": 5,
                "reason": "turn_eos",
                "full_text": "hi there",
            },
            SpokenEndEvent(unit_index=5, reason="turn_eos", full_text="hi there"),
        ),
        ({"type": "response.think.begin", "unit_index": 5}, ThinkBeginEvent(unit_index=5)),
        (
            {"type": "response.think.delta", "unit_index": 5, "steps": ["hmm"]},
            ThinkDeltaEvent(unit_index=5, text="hmm"),
        ),
        (
            {"type": "response.think.end", "unit_index": 5, "full_text": "done"},
            ThinkEndEvent(unit_index=5, full_text="done"),
        ),
        (
            {
                "type": "response.tool_call.begin",
                "unit_index": 5,
                "tool_call_id": "c1",
                "call": {"name": "fn"},
            },
            ToolCallBeginEvent(unit_index=5, tool_call_id="c1", name="fn"),
        ),
        (
            {
                "type": "response.tool_call.delta",
                "unit_index": 5,
                "tool_call_id": "c1",
                "delta": "{",
            },
            ToolCallDeltaEvent(unit_index=5, tool_call_id="c1", arguments_delta="{"),
        ),
        (
            {
                "type": "response.tool_call.done",
                "unit_index": 5,
                "tool_call_id": "c1",
                "call": {"name": "fn", "arguments": {"a": 1}},
            },
            ToolCallDoneEvent(unit_index=5, tool_call_id="c1", name="fn", arguments_raw='{"a": 1}'),
        ),
        (
            {
                "type": "response.tool_call.done",
                "unit_index": 5,
                "tool_call_id": "c2",
                "call": {"name": "fn", "arguments": "{bad"},
                "error": {"code": "parse_error", "message": "invalid json"},
            },
            ToolCallDoneEvent(
                unit_index=5,
                tool_call_id="c2",
                name="fn",
                arguments_raw="{bad",
                error_code="parse_error",
                error_message="invalid json",
            ),
        ),
        (
            {"type": "response.non_spoken.end", "unit_index": 5, "reason": "budget_reached"},
            NonSpokenEndEvent(unit_index=5, reason="budget_reached"),
        ),
        (
            {
                "type": "response.output.delta",
                "response_id": "r1",
                "kind": "text",
                "text": "hello",
            },
            OrdinaryOutputDeltaEvent(response_id="r1", kind="text", text="hello"),
        ),
        (
            {
                "type": "response.done",
                "response_id": "r1",
                "reason": "eos",
                "text": "hello",
                "usage": {"total_tokens": 12},
            },
            OrdinaryDoneEvent(
                response_id="r1",
                reason="eos",
                text="hello",
                usage={"total_tokens": 12},
            ),
        ),
        ({"type": "response.warning", "message": "slow"}, WarningEvent(message="slow")),
        (
            {
                "type": "session.closed",
                "reason": "model_protocol_error",
                "diagnostic": "bad slot",
            },
            SessionClosedEvent(reason="model_protocol_error", diagnostic="bad slot"),
        ),
        ({"type": "future.event"}, UnknownEvent(event_type="future.event")),
    ]
    for raw, expected in cases:
        assert parse_o5_server_event(raw) == expected

    with pytest.raises(ModelError) as busy:
        parse_o5_server_event({"type": "session.failed", "code": "worker_busy"})
    assert busy.value.reason == "capacity_exceeded"
    assert busy.value.retryable is True

    with pytest.raises(ModelError) as full:
        parse_o5_server_event({"type": "error", "error": {"code": "queue_full"}})
    assert full.value.reason == "capacity_exceeded"
    assert full.value.retryable is True

    with pytest.raises(ModelError) as auth:
        parse_o5_server_event({"type": "error", "code": "unauthorized"})
    assert auth.value.reason == "auth_failed"
    assert auth.value.retryable is False

    with pytest.raises(ModelError) as quota:
        parse_o5_server_event({"type": "error", "code": "insufficient_quota"})
    assert quota.value.reason == "quota_exhausted"
    assert quota.value.retryable is False


def test_api_key_never_exposed_in_repr() -> None:
    secret = "sk-super-secret-minicpm-key-12345"
    client = MiniCPMO5RealtimeClient(api_key=secret)
    assert secret not in repr(client)


async def test_immediate_session_init_without_queue_done_and_omni_frame_cache() -> None:
    received_frames: list[dict[str, object]] = []
    seen_auth: list[str | None] = []
    jpeg = b"\xff\xd8\xff\xe0frame\xff\xd9"

    async def handler(conn: ws_server.ServerConnection) -> None:
        seen_auth.append(conn.request.headers.get("Authorization") if conn.request else None)
        # Official o5_5 servers do NOT send session.queue_done before expecting session.init
        init_msg = json.loads(await conn.recv())
        received_frames.append(init_msg)
        await conn.send(
            json.dumps(
                {
                    "type": "session.created",
                    "session_id": "sess_o55",
                    "session_config": {"fc_duplex": True},
                }
            )
        )
        received_frames.append(json.loads(await conn.recv()))
        received_frames.append(json.loads(await conn.recv()))
        received_frames.append(json.loads(await conn.recv()))
        await conn.send(json.dumps({"type": "session.closed", "reason": "client_closed"}))

    secret = "sk-test-token-do-not-leak"
    async with ws_server.serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        cfg = MiniCPMO5SessionConfig(
            base_url=f"ws://127.0.0.1:{port}/v1/realtime",
            mode="omni",
        )
        client = MiniCPMO5RealtimeClient(api_key=secret, config=cfg)
        created = await client.connect(tools=(_dummy_tool_def().definition,))
        assert created.session_id == "sess_o55"
        assert created.session_config == {"fc_duplex": True}
        assert seen_auth == [f"Bearer {secret}"]

        await client.send_unit(
            DuplexUnitInput(
                unit_index=0,
                audio_pcm_f32=b"\x00\x00\x00\x00" * 4,
                video_frames_jpeg=(jpeg,),
            )
        )
        # Second omni unit omits video_frames_jpeg: client reuses the previous frame per spec.
        await client.send_unit(
            DuplexUnitInput(
                unit_index=1,
                audio_pcm_f32=b"\x00\x00\x00\x00" * 4,
            )
        )
        await client.close()
        await client.close()

    assert [f["type"] for f in received_frames] == [
        "session.init",
        "input.append",
        "input.append",
        "session.close",
    ]
    append_1 = cast(Mapping[str, object], received_frames[2]["input"])
    assert append_1["video_frames"] == [base64.b64encode(jpeg).decode("ascii")]
    assert "sample_rate" not in append_1


async def test_legacy_queue_done_is_ignored_without_double_init() -> None:
    received_types: list[str] = []

    async def handler(conn: ws_server.ServerConnection) -> None:
        await conn.send(json.dumps({"type": "session.queue_done"}))
        init_msg = json.loads(await conn.recv())
        received_types.append(init_msg["type"])
        await conn.send(json.dumps({"type": "session.created", "session_id": "legacy_ok"}))
        close_msg = json.loads(await conn.recv())
        received_types.append(close_msg["type"])
        await conn.send(json.dumps({"type": "session.closed", "reason": "client_closed"}))

    async with ws_server.serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        cfg = MiniCPMO5SessionConfig(
            base_url=f"ws://127.0.0.1:{port}/v1/realtime",
            mode="audio",
        )
        client = MiniCPMO5RealtimeClient(api_key="sk-local", config=cfg)
        created = await client.connect()
        assert created.session_id == "legacy_ok"
        await client.close()

    assert received_types == ["session.init", "session.close"]
