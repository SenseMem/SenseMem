"""WebSocket protocol adapter for MiniCPM-o-5.5 (`o5_5` FC duplex and ordinary duplex)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, TypeAlias, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import numpy as np

from sensemem._validation import non_negative_int, nonempty_text, positive_finite, positive_int
from sensemem.exceptions import ModelError, ValidationError
from sensemem.plugin_abi import StreamFrame
from sensemem.prompts.duplex import DEFAULT_DUPLEX_MEMORY_INSTRUCTIONS
from sensemem.redaction import is_remote_endpoint
from sensemem.tools import ToolDefinition

MiniCPMO5Mode: TypeAlias = Literal["audio", "omni"]
MiniCPMO5RefAudioLang: TypeAlias = Literal["zh", "en"]
_VALID_MODES: frozenset[str] = frozenset({"audio", "omni"})
_VALID_LANGS: frozenset[str] = frozenset({"zh", "en"})
_RETRYABLE_ERROR_CODES: frozenset[str] = frozenset({"worker_busy", "queue_full"})
_CONNECT_MAX_RETRIES = 3
_CONNECT_RETRY_BASE_S = 0.2
_CONNECT_RETRY_CAP_S = 2.0
_DEFAULT_SAMPLE_RATE = 16_000
_DEFAULT_OUTPUT_SAMPLE_RATE = 24_000


def _extract_channel0_pcm_f32(pcm_bytes: bytes, audio_channels: int) -> bytes:
    """Extract channel 0 from interleaved Float32 LE multichannel PCM bytes."""
    if audio_channels <= 1:
        return pcm_bytes
    samples = np.frombuffer(pcm_bytes, dtype="<f4")
    return np.ascontiguousarray(samples[0::audio_channels], dtype="<f4").tobytes()


def pad_or_trim_pcm_f32_unit(pcm_bytes: bytes, *, sample_rate: int = _DEFAULT_SAMPLE_RATE) -> bytes:
    """Normalize headerless Float32 LE PCM to an exact 1-second unit (64,000 bytes at 16 kHz)."""
    positive_int(sample_rate, "sample_rate")
    if len(pcm_bytes) % 4 != 0:
        raise ValidationError("audio_pcm_f32 length must be a multiple of 4 bytes")
    target_bytes = sample_rate * 4
    if len(pcm_bytes) == target_bytes:
        return pcm_bytes
    if len(pcm_bytes) > target_bytes:
        return pcm_bytes[:target_bytes]
    return pcm_bytes + b"\x00" * (target_bytes - len(pcm_bytes))


@dataclass(frozen=True, slots=True)
class MiniCPMO5SessionConfig:
    """Validated session settings for the MiniCPM-o-5.5 realtime WebSocket protocol."""

    model: str = "MiniCPM-o-5.5"
    mode: MiniCPMO5Mode = "omni"
    fc_duplex: bool = True
    base_url: str = "wss://api.modelbest.cn/v1/realtime"
    ref_audio_lang: MiniCPMO5RefAudioLang | None = None
    system_prompt: str = DEFAULT_DUPLEX_MEMORY_INSTRUCTIONS
    system_segments: tuple[Mapping[str, object], ...] = ()
    generate_audio: bool = True
    sample_rate: int = _DEFAULT_SAMPLE_RATE
    extra_config: Mapping[str, object] | None = None
    connect_timeout_s: float = 30.0
    send_init_immediately: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", nonempty_text(self.model, "model"))
        if self.mode not in _VALID_MODES:
            raise ValidationError("mode must be 'audio' or 'omni'")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"ws", "wss"} or not parsed.netloc:
            raise ValidationError("base_url must be a ws:// or wss:// URL")
        if self.ref_audio_lang is not None and self.ref_audio_lang not in _VALID_LANGS:
            raise ValidationError("ref_audio_lang must be 'zh' or 'en'")
        object.__setattr__(
            self, "system_prompt", nonempty_text(self.system_prompt, "system_prompt")
        )
        segments = tuple(dict(seg) for seg in self.system_segments)
        object.__setattr__(self, "system_segments", segments)
        positive_int(self.sample_rate, "sample_rate")
        if self.extra_config is not None:
            object.__setattr__(self, "extra_config", dict(self.extra_config))
        positive_finite(self.connect_timeout_s, "connect_timeout_s")


class _MetadataConvertible(Protocol):
    def to_metadata(self) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class DuplexUnitInput:
    """One full-duplex 1-second input cadence unit with PCM audio, JPEG frame, and sensors."""

    unit_index: int
    audio_pcm_f32: bytes | None = None
    video_frames_jpeg: tuple[bytes, ...] = ()
    sensor_frames: tuple[StreamFrame, ...] = ()
    input_id: str | None = None
    mono_ns: int | None = None
    wall_utc_ns: int | None = None
    multichannel_audio_pcm_f32: bytes | None = None
    audio_channels: int = 1
    mic_geometry: _MetadataConvertible | Mapping[str, object] | None = None
    head_yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        non_negative_int(self.unit_index, "unit_index")
        if (
            self.audio_pcm_f32 is None
            and self.multichannel_audio_pcm_f32 is None
            and not self.video_frames_jpeg
            and not self.sensor_frames
        ):
            raise ValidationError(
                "unit input requires audio_pcm_f32, multichannel_audio_pcm_f32, "
                "video_frames_jpeg, or sensor_frames"
            )
        if self.audio_pcm_f32 is not None and len(self.audio_pcm_f32) % 4 != 0:
            raise ValidationError("audio_pcm_f32 length must be a multiple of 4 bytes")
        positive_int(self.audio_channels, "audio_channels")
        if self.multichannel_audio_pcm_f32 is not None:
            stride = 4 * self.audio_channels
            if len(self.multichannel_audio_pcm_f32) % stride != 0:
                raise ValidationError(
                    "multichannel_audio_pcm_f32 length must be a multiple of 4 * audio_channels"
                )
        if not math.isfinite(self.head_yaw_deg):
            raise ValidationError("head_yaw_deg must be finite")
        frames = tuple(self.video_frames_jpeg)
        if any(not frame for frame in frames):
            raise ValidationError("video_frames_jpeg entries must be non-empty bytes")
        object.__setattr__(self, "video_frames_jpeg", frames)
        object.__setattr__(self, "sensor_frames", tuple(self.sensor_frames))
        if self.input_id is not None:
            object.__setattr__(self, "input_id", nonempty_text(self.input_id, "input_id"))
        if self.mono_ns is not None:
            non_negative_int(self.mono_ns, "mono_ns")
        if self.wall_utc_ns is not None:
            non_negative_int(self.wall_utc_ns, "wall_utc_ns")

    @property
    def resolved_input_id(self) -> str:
        return self.input_id if self.input_id is not None else f"unit_{self.unit_index:06d}"


@dataclass(frozen=True, slots=True)
class SessionQueuedEvent:
    position: int | None = None


@dataclass(frozen=True, slots=True)
class SessionQueueDoneEvent:
    pass


@dataclass(frozen=True, slots=True)
class SessionCreatedEvent:
    session_id: str | None = None
    session_config: Mapping[str, object] = field(default_factory=dict)
    request_id: str | None = None
    metrics: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class UnitStartedEvent:
    unit_index: int
    input_id: str | None = None
    standalone_events: tuple[str, ...] = ()
    tool_events: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UnitCommittedEvent:
    unit_index: int


@dataclass(frozen=True, slots=True)
class UnitMetricsEvent:
    unit_index: int | None
    input_id: str | None = None
    status: str = ""
    wall_clock_ms: float | None = None
    queue_wait_ms: float | None = None
    kv_cache_length: int | None = None
    trace_id: str | None = None
    metrics: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SpokenDeltaEvent:
    unit_index: int | None
    text: str
    audio_pcm_bytes: bytes | None = None
    sample_rate: int = _DEFAULT_OUTPUT_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class SpokenEndEvent:
    unit_index: int | None
    reason: str = ""
    full_text: str = ""


@dataclass(frozen=True, slots=True)
class ThinkBeginEvent:
    unit_index: int | None = None


@dataclass(frozen=True, slots=True)
class ThinkDeltaEvent:
    unit_index: int | None
    text: str = ""


@dataclass(frozen=True, slots=True)
class ThinkEndEvent:
    unit_index: int | None
    full_text: str = ""


@dataclass(frozen=True, slots=True)
class ToolCallBeginEvent:
    unit_index: int | None
    tool_call_id: str
    name: str


@dataclass(frozen=True, slots=True)
class ToolCallDeltaEvent:
    unit_index: int | None
    tool_call_id: str
    arguments_delta: str


@dataclass(frozen=True, slots=True)
class ToolCallDoneEvent:
    unit_index: int | None
    tool_call_id: str
    name: str
    arguments_raw: str
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class NonSpokenEndEvent:
    unit_index: int | None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class OrdinaryOutputDeltaEvent:
    response_id: str | None
    kind: str
    text: str = ""
    audio_pcm_bytes: bytes | None = None
    sample_rate: int = _DEFAULT_OUTPUT_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class OrdinaryDoneEvent:
    response_id: str | None
    reason: str = ""
    text: str = ""
    audio_pcm_bytes: bytes | None = None
    usage: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class WarningEvent:
    message: str


@dataclass(frozen=True, slots=True)
class SessionClosedEvent:
    reason: str | None = None
    error: str | None = None
    diagnostic: str | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class UnknownEvent:
    event_type: str


DuplexServerEvent: TypeAlias = (
    SessionQueuedEvent
    | SessionQueueDoneEvent
    | SessionCreatedEvent
    | UnitStartedEvent
    | UnitCommittedEvent
    | UnitMetricsEvent
    | SpokenDeltaEvent
    | SpokenEndEvent
    | ThinkBeginEvent
    | ThinkDeltaEvent
    | ThinkEndEvent
    | ToolCallBeginEvent
    | ToolCallDeltaEvent
    | ToolCallDoneEvent
    | NonSpokenEndEvent
    | OrdinaryOutputDeltaEvent
    | OrdinaryDoneEvent
    | WarningEvent
    | SessionClosedEvent
    | UnknownEvent
)


def build_realtime_ws_url(config: MiniCPMO5SessionConfig) -> str:
    """Build the MiniCPM-o-5.5 realtime WebSocket URL with query parameters."""
    parsed = urlparse(config.base_url)
    params = dict(parse_qsl(parsed.query, keep_blank_values=False))
    params["model"] = config.model
    params["mode"] = config.mode
    if config.ref_audio_lang is not None:
        params["ref_audio_lang"] = config.ref_audio_lang
    return urlunparse(parsed._replace(query=urlencode(params)))


def build_session_init_frame(
    config: MiniCPMO5SessionConfig,
    tools: Sequence[ToolDefinition] = (),
) -> dict[str, object]:
    """Serialize an official MiniCPM-o-5.5 `session.init` frame (FC or ordinary duplex)."""
    if not config.fc_duplex:
        return {
            "type": "session.init",
            "payload": {
                "fc_duplex": False,
                "system_prompt": config.system_prompt,
                "use_tts": config.generate_audio,
            },
        }

    segments: list[dict[str, object]] = (
        [dict(seg) for seg in config.system_segments]
        if config.system_segments
        else [{"kind": "text", "text": config.system_prompt}]
    )
    system: dict[str, object] = {"segments": segments}
    if tools:
        system["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.document()["input_schema"],
                },
            }
            for tool in tools
        ]
    payload: dict[str, object] = {
        "fc_duplex": True,
        "system": system,
        "generate_audio": config.generate_audio,
    }
    if config.extra_config:
        payload["config"] = dict(config.extra_config)
    return {"type": "session.init", "payload": payload}


def build_input_append_frame(
    unit: DuplexUnitInput,
    *,
    fc_duplex: bool = True,
    mode: MiniCPMO5Mode = "omni",
    enforce_frame_count: bool = True,
) -> dict[str, object]:
    """Serialize one MiniCPM-o-5.5 `input.append` unit frame without `sample_rate`."""
    if mode == "audio" and unit.video_frames_jpeg:
        raise ValidationError("audio mode must not include video_frames")
    if enforce_frame_count and mode == "omni" and len(unit.video_frames_jpeg) != 1:
        raise ValidationError("omni mode requires exactly 1 JPEG frame per unit")

    body: dict[str, object] = {"input_id": unit.resolved_input_id}
    if unit.audio_pcm_f32 is not None:
        audio_field = "audio_base64" if fc_duplex else "audio"
        body[audio_field] = base64.b64encode(unit.audio_pcm_f32).decode("ascii")
    if unit.video_frames_jpeg:
        body["video_frames"] = [
            base64.b64encode(frame).decode("ascii") for frame in unit.video_frames_jpeg
        ]
    return {"type": "input.append", "input": body}


def build_tool_result_frame(tool_call_id: str, content: str) -> dict[str, object]:
    """Serialize an asynchronous `input.tool_result` frame."""
    return {
        "type": "input.tool_result",
        "tool_call_id": nonempty_text(tool_call_id, "tool_call_id"),
        "content": content,
    }


def build_standalone_event_frame(event_id: str, content: str) -> dict[str, object]:
    """Serialize an asynchronous `input.standalone_event` frame."""
    return {
        "type": "input.standalone_event",
        "event_id": nonempty_text(event_id, "event_id"),
        "content": nonempty_text(content, "content"),
    }


def build_session_close_frame() -> dict[str, object]:
    """Serialize an idempotent `session.close` frame."""
    return {"type": "session.close"}


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _event_ref_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        return ()
    refs: list[str] = []
    for item in value:
        if isinstance(item, str):
            refs.append(item)
        elif isinstance(item, Mapping):
            ev_type = item.get("type")
            ref_id = item.get("event_id") or item.get("tool_call_id")
            if isinstance(ev_type, str) and ev_type and isinstance(ref_id, str) and ref_id:
                refs.append(f"{ev_type}:{ref_id}")
            elif isinstance(ref_id, str) and ref_id:
                refs.append(ref_id)
            elif isinstance(ev_type, str) and ev_type:
                refs.append(ev_type)
    return tuple(refs)


def _step_text(item: object) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping) and item.get("kind") != "pending":
        text = item.get("text")
        if isinstance(text, str):
            return text
    return ""


def _extract_steps_text(raw: Mapping[str, object]) -> str:
    steps = raw.get("steps")
    if isinstance(steps, str):
        return steps
    if isinstance(steps, Sequence) and not isinstance(steps, bytes):
        joined = "".join(_step_text(item) for item in steps)
        if joined:
            return joined
    for key in ("delta", "text"):
        candidate = raw.get(key)
        if isinstance(candidate, str):
            return candidate
    return ""


def _decode_optional_audio(raw: Mapping[str, object]) -> bytes | None:
    audio = raw.get("audio")
    if not isinstance(audio, str) or not audio:
        return None
    try:
        return base64.b64decode(audio, validate=True)
    except (binascii.Error, ValueError):
        raise ModelError(
            "realtime spoken audio delta is not valid base64",
            reason="response_invalid",
            stage="realtime",
        ) from None


def _call_mapping(raw: Mapping[str, object]) -> Mapping[str, object]:
    call = raw.get("call")
    return call if isinstance(call, Mapping) else {}


def _arguments_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "{}"
    return json.dumps(value, ensure_ascii=False)


def _classify_server_error(raw: Mapping[str, object]) -> ModelError:
    error_obj = raw.get("error")
    nested = error_obj if isinstance(error_obj, Mapping) else {}
    raw_code = _optional_str(raw.get("code")) or _optional_str(nested.get("code")) or ""
    code = raw_code.strip().lower()
    if code in _RETRYABLE_ERROR_CODES:
        return ModelError(
            f"realtime server capacity error ({code})",
            reason="capacity_exceeded",
            stage="realtime",
            subject=code,
        )
    if code == "rate_limited":
        return ModelError(
            "realtime server rate limited the session",
            reason="rate_limited",
            stage="realtime",
            subject=code,
        )
    if code in {"auth_failed", "unauthorized", "forbidden"}:
        return ModelError(
            "realtime authentication failed",
            reason="auth_failed",
            stage="realtime",
            subject=code,
        )
    if code in {"insufficient_quota", "quota_exhausted"}:
        return ModelError(
            "realtime quota exhausted",
            reason="quota_exhausted",
            stage="realtime",
            subject=code,
        )
    return ModelError(
        f"realtime session failed ({code or 'unknown'})",
        reason="provider_unavailable" if code == "server_error" else "model_failed",
        stage="realtime",
        subject=code or "unknown",
    )


def _parse_queued(raw: Mapping[str, object]) -> DuplexServerEvent:
    pos = _optional_int(raw.get("position"))
    if pos is None:
        pos = _optional_int(raw.get("queue_position"))
    return SessionQueuedEvent(position=pos)


def _parse_session_created(raw: Mapping[str, object]) -> DuplexServerEvent:
    cfg = raw.get("session_config")
    metrics = raw.get("metrics")
    return SessionCreatedEvent(
        session_id=_optional_str(raw.get("session_id")),
        session_config=dict(cfg) if isinstance(cfg, Mapping) else {},
        metrics=dict(metrics) if isinstance(metrics, Mapping) else {},
    )


def _parse_unit_started(raw: Mapping[str, object]) -> DuplexServerEvent:
    unit_index = _optional_int(raw.get("unit_index"))
    return UnitStartedEvent(
        unit_index=0 if unit_index is None else unit_index,
        input_id=_optional_str(raw.get("input_id")),
        standalone_events=_event_ref_tuple(raw.get("standalone_events")),
        tool_events=_event_ref_tuple(raw.get("tool_events")),
    )


def _parse_unit_committed(raw: Mapping[str, object]) -> DuplexServerEvent:
    unit_index = _optional_int(raw.get("unit_index"))
    return UnitCommittedEvent(unit_index=0 if unit_index is None else unit_index)


def _parse_unit_metrics(raw: Mapping[str, object]) -> DuplexServerEvent:
    kv_len = _optional_int(raw.get("kv_cache_length"))
    if kv_len is None:
        nested = raw.get("metrics")
        if isinstance(nested, Mapping):
            kv_len = _optional_int(nested.get("kv_cache_length"))
    return UnitMetricsEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        input_id=_optional_str(raw.get("input_id")),
        status=_optional_str(raw.get("status")) or "",
        wall_clock_ms=_optional_float(raw.get("wall_clock_ms")),
        queue_wait_ms=_optional_float(raw.get("queue_wait_ms")),
        kv_cache_length=kv_len,
        trace_id=_optional_str(raw.get("trace_id")),
        metrics=dict(raw),
    )


def _parse_spoken_delta(raw: Mapping[str, object]) -> DuplexServerEvent:
    rate = _optional_int(raw.get("sample_rate"))
    return SpokenDeltaEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        text=_extract_steps_text(raw),
        audio_pcm_bytes=_decode_optional_audio(raw),
        sample_rate=_DEFAULT_OUTPUT_SAMPLE_RATE if rate is None else rate,
    )


def _parse_spoken_end(raw: Mapping[str, object]) -> DuplexServerEvent:
    return SpokenEndEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        reason=_optional_str(raw.get("reason")) or "",
        full_text=_optional_str(raw.get("full_text")) or "",
    )


def _parse_tool_begin(raw: Mapping[str, object]) -> DuplexServerEvent:
    call = _call_mapping(raw)
    return ToolCallBeginEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        tool_call_id=_optional_str(raw.get("tool_call_id")) or "",
        name=_optional_str(call.get("name")) or "",
    )


def _parse_tool_delta(raw: Mapping[str, object]) -> DuplexServerEvent:
    call = _call_mapping(raw)
    delta = _extract_steps_text(raw) or _optional_str(call.get("arguments")) or ""
    return ToolCallDeltaEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        tool_call_id=_optional_str(raw.get("tool_call_id")) or "",
        arguments_delta=delta,
    )


def _parse_tool_done(raw: Mapping[str, object]) -> DuplexServerEvent:
    call = _call_mapping(raw)
    error_obj = raw.get("error")
    nested = error_obj if isinstance(error_obj, Mapping) else {}
    return ToolCallDoneEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        tool_call_id=_optional_str(raw.get("tool_call_id")) or "",
        name=_optional_str(call.get("name")) or "",
        arguments_raw=_arguments_text(call.get("arguments")),
        error_code=_optional_str(nested.get("code")),
        error_message=_optional_str(nested.get("message")),
    )


def _parse_ordinary_delta(raw: Mapping[str, object]) -> DuplexServerEvent:
    rate = _optional_int(raw.get("sample_rate"))
    return OrdinaryOutputDeltaEvent(
        response_id=_optional_str(raw.get("response_id")),
        kind=_optional_str(raw.get("kind")) or "",
        text=_optional_str(raw.get("text")) or "",
        audio_pcm_bytes=_decode_optional_audio(raw),
        sample_rate=_DEFAULT_OUTPUT_SAMPLE_RATE if rate is None else rate,
    )


def _parse_ordinary_done(raw: Mapping[str, object]) -> DuplexServerEvent:
    usage = raw.get("usage")
    return OrdinaryDoneEvent(
        response_id=_optional_str(raw.get("response_id")),
        reason=_optional_str(raw.get("reason")) or "",
        text=_optional_str(raw.get("text")) or "",
        audio_pcm_bytes=_decode_optional_audio(raw),
        usage=dict(usage) if isinstance(usage, Mapping) else None,
    )


def _parse_session_closed(raw: Mapping[str, object]) -> DuplexServerEvent:
    diagnostic_val = raw.get("diagnostic")
    diagnostic = (
        diagnostic_val
        if isinstance(diagnostic_val, str)
        else (
            json.dumps(diagnostic_val, ensure_ascii=False) if diagnostic_val is not None else None
        )
    )
    return SessionClosedEvent(
        reason=_optional_str(raw.get("reason")),
        error=_optional_str(raw.get("error")),
        diagnostic=diagnostic,
        message=_optional_str(raw.get("message")),
    )


_EVENT_PARSERS: Mapping[str, Callable[[Mapping[str, object]], DuplexServerEvent]] = {
    "session.queued": _parse_queued,
    "session.queue_update": _parse_queued,
    "session.queue_done": lambda _raw: SessionQueueDoneEvent(),
    "session.created": _parse_session_created,
    "response.unit.started": _parse_unit_started,
    "response.unit.committed": _parse_unit_committed,
    "response.unit.metrics": _parse_unit_metrics,
    "response.spoken.delta": _parse_spoken_delta,
    "response.output_text.delta": _parse_spoken_delta,
    "response.spoken.end": _parse_spoken_end,
    "response.think.begin": lambda raw: ThinkBeginEvent(
        unit_index=_optional_int(raw.get("unit_index"))
    ),
    "response.think.delta": lambda raw: ThinkDeltaEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        text=_extract_steps_text(raw),
    ),
    "response.think.end": lambda raw: ThinkEndEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        full_text=_optional_str(raw.get("full_text")) or "",
    ),
    "response.tool_call.begin": _parse_tool_begin,
    "response.tool_call.delta": _parse_tool_delta,
    "response.tool_call.end": _parse_tool_done,
    "response.tool_call.done": _parse_tool_done,
    "response.non_spoken.end": lambda raw: NonSpokenEndEvent(
        unit_index=_optional_int(raw.get("unit_index")),
        reason=_optional_str(raw.get("reason")) or "",
    ),
    "response.output.delta": _parse_ordinary_delta,
    "response.done": _parse_ordinary_done,
    "response.warning": lambda raw: WarningEvent(message=_optional_str(raw.get("message")) or ""),
    "session.closed": _parse_session_closed,
}


def parse_o5_server_event(raw: Mapping[str, object]) -> DuplexServerEvent:
    """Parse one decoded JSON event from a MiniCPM-o-5.5 realtime server."""
    event_type = raw.get("type")
    if not isinstance(event_type, str) or not event_type:
        raise ModelError(
            "realtime server event missing string type",
            reason="response_invalid",
            stage="realtime",
        )
    if event_type in {"session.failed", "error"}:
        raise _classify_server_error(raw)
    parser = _EVENT_PARSERS.get(event_type)
    if parser is None:
        return UnknownEvent(event_type=event_type)
    return parser(raw)


def _classify_http_handshake_status(status_code: int) -> ModelError:
    if status_code in {400, 404}:
        return ModelError(
            f"realtime handshake rejected with HTTP {status_code}",
            reason="invalid_request",
            stage="realtime",
        )
    if status_code in {401, 403}:
        return ModelError(
            f"realtime handshake rejected with HTTP {status_code}",
            reason="auth_failed",
            stage="realtime",
        )
    if status_code == 402:
        return ModelError(
            "realtime handshake rejected due to exhausted quota",
            reason="quota_exhausted",
            stage="realtime",
        )
    if status_code == 429:
        return ModelError(
            "realtime handshake rate limited",
            reason="rate_limited",
            stage="realtime",
        )
    if 500 <= status_code < 600:
        return ModelError(
            f"realtime server unavailable (HTTP {status_code})",
            reason="provider_unavailable",
            stage="realtime",
        )
    return ModelError(
        f"realtime handshake failed with HTTP {status_code}",
        reason="connection_failed",
        stage="realtime",
    )


def _extract_request_id(connection: object) -> str | None:
    response = getattr(connection, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter("X-Request-Id")
        return value if isinstance(value, str) else None
    return None


class _WebSocketLike(Protocol):
    async def send(self, message: str) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


@runtime_checkable
class DuplexModelTransport(Protocol):
    """Async transport boundary shared by MiniCPM-o-5.5 clients and test doubles."""

    async def connect(self, *, tools: Sequence[ToolDefinition] = ()) -> SessionCreatedEvent: ...
    async def send_unit(self, unit: DuplexUnitInput) -> None: ...
    async def send_tool_result(self, tool_call_id: str, content: str) -> None: ...
    async def send_standalone_event(self, event_id: str, content: str) -> None: ...
    def events(self) -> AsyncIterator[DuplexServerEvent]: ...
    async def close(self) -> None: ...


class MiniCPMO5RealtimeClient:
    """Async WebSocket client speaking the official MiniCPM-o-5.5 realtime protocol."""

    def __init__(self, *, api_key: str = "", config: MiniCPMO5SessionConfig | None = None) -> None:
        self._config = MiniCPMO5SessionConfig() if config is None else config
        if is_remote_endpoint(self._config.base_url):
            self._api_key = nonempty_text(api_key, "api_key")
        else:
            self._api_key = api_key.strip()
        self._ws: _WebSocketLike | None = None
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._last_video_frame: bytes | None = None

    def __repr__(self) -> str:
        return (
            f"MiniCPMO5RealtimeClient(model={self._config.model!r}, "
            f"mode={self._config.mode!r}, fc_duplex={self._config.fc_duplex!r}, "
            f"closed={self._closed})"
        )

    @property
    def config(self) -> MiniCPMO5SessionConfig:
        return self._config

    @property
    def is_remote(self) -> bool:
        return is_remote_endpoint(self._config.base_url)

    async def __aenter__(self) -> MiniCPMO5RealtimeClient:
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        await self.close()

    async def connect(
        self,
        *,
        tools: Sequence[ToolDefinition] = (),
        system_prompt: str | None = None,
    ) -> SessionCreatedEvent:
        """Open the WebSocket, send `session.init` immediately, and wait for `session.created`."""
        if self._ws is not None:
            raise ValidationError("realtime client is already connected")
        effective_config = (
            replace(self._config, system_prompt=nonempty_text(system_prompt, "system_prompt"))
            if system_prompt is not None
            else self._config
        )
        for attempt in range(_CONNECT_MAX_RETRIES + 1):
            try:
                return await self._connect_once(effective_config, tools)
            except ModelError as exc:
                if exc.reason != "capacity_exceeded" or attempt >= _CONNECT_MAX_RETRIES:
                    raise
                delay_s = min(_CONNECT_RETRY_CAP_S, _CONNECT_RETRY_BASE_S * (2**attempt))
                await asyncio.sleep(delay_s)
        raise ModelError(
            "realtime WebSocket connection exhausted retries",
            reason="capacity_exceeded",
            stage="realtime",
        )

    async def _connect_once(
        self,
        effective_config: MiniCPMO5SessionConfig,
        tools: Sequence[ToolDefinition],
    ) -> SessionCreatedEvent:
        import websockets.asyncio.client as ws_client
        import websockets.exceptions as ws_exc

        self._closed = False
        self._last_video_frame = None
        url = build_realtime_ws_url(effective_config)
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            connection = await asyncio.wait_for(
                ws_client.connect(url, additional_headers=headers),
                timeout=effective_config.connect_timeout_s,
            )
        except TimeoutError:
            raise ModelError(
                "realtime WebSocket connection timed out",
                reason="timeout",
                stage="realtime",
            ) from None
        except ws_exc.InvalidStatus as exc:
            raise _classify_http_handshake_status(exc.response.status_code) from None
        except OSError:
            raise ModelError(
                "realtime WebSocket connection failed",
                reason="connection_failed",
                stage="realtime",
            ) from None

        self._ws = connection
        request_id = _extract_request_id(connection)
        try:
            return await asyncio.wait_for(
                self._handshake(effective_config, tools, request_id=request_id),
                timeout=effective_config.connect_timeout_s,
            )
        except BaseException:
            await self.close()
            raise

    async def _handshake(
        self,
        config: MiniCPMO5SessionConfig,
        tools: Sequence[ToolDefinition],
        *,
        request_id: str | None,
    ) -> SessionCreatedEvent:
        init_sent = False
        if config.send_init_immediately:
            await self._send_json(build_session_init_frame(config, tools))
            init_sent = True
        while True:
            event = await self._recv_event()
            if isinstance(event, SessionQueuedEvent):
                continue
            if isinstance(event, SessionQueueDoneEvent):
                if not init_sent:
                    await self._send_json(build_session_init_frame(config, tools))
                    init_sent = True
                continue
            if isinstance(event, SessionCreatedEvent):
                return SessionCreatedEvent(
                    session_id=event.session_id,
                    session_config=event.session_config,
                    request_id=request_id,
                    metrics=event.metrics,
                )
            if isinstance(event, SessionClosedEvent):
                raise ModelError(
                    "realtime server closed session during handshake",
                    reason="connection_failed",
                    stage="realtime",
                )

    async def send_unit(self, unit: DuplexUnitInput) -> None:
        """Send one 1-second input unit, normalizing audio and reusing omni JPEG if omitted."""
        audio_pcm = unit.audio_pcm_f32
        if audio_pcm is None and unit.multichannel_audio_pcm_f32 is not None:
            audio_pcm = _extract_channel0_pcm_f32(
                unit.multichannel_audio_pcm_f32, unit.audio_channels
            )
        if audio_pcm is not None:
            audio_pcm = pad_or_trim_pcm_f32_unit(audio_pcm, sample_rate=self._config.sample_rate)

        video_frames = unit.video_frames_jpeg
        if self._config.mode == "omni":
            if len(video_frames) == 1:
                self._last_video_frame = video_frames[0]
            elif not video_frames and self._last_video_frame is not None:
                video_frames = (self._last_video_frame,)

        effective_unit = (
            unit
            if (audio_pcm is unit.audio_pcm_f32 and video_frames is unit.video_frames_jpeg)
            else replace(unit, audio_pcm_f32=audio_pcm, video_frames_jpeg=video_frames)
        )
        frame = build_input_append_frame(
            effective_unit,
            fc_duplex=self._config.fc_duplex,
            mode=self._config.mode,
        )
        await self._send_json(frame)

    async def send_tool_result(self, tool_call_id: str, content: str) -> None:
        await self._send_json(build_tool_result_frame(tool_call_id, content))

    async def send_standalone_event(self, event_id: str, content: str) -> None:
        await self._send_json(build_standalone_event_frame(event_id, content))

    async def events(self) -> AsyncIterator[DuplexServerEvent]:
        """Yield parsed server events until `session.closed` or socket termination."""
        import websockets.exceptions as ws_exc

        while not self._closed:
            try:
                event = await self._recv_event()
            except ws_exc.ConnectionClosed:
                return
            yield event
            if isinstance(event, SessionClosedEvent):
                return

    async def close(self) -> None:
        """Send `session.close` and close the underlying WebSocket idempotently."""
        if self._closed:
            return
        self._closed = True
        ws = self._ws
        self._ws = None
        if ws is None:
            return
        with suppress(Exception):
            async with self._send_lock:
                await ws.send(json.dumps(build_session_close_frame(), ensure_ascii=False))
        with suppress(Exception):
            await ws.close()

    async def _send_json(self, payload: Mapping[str, object]) -> None:
        ws = self._ws
        if ws is None or self._closed:
            raise ModelError(
                "realtime WebSocket is not connected",
                reason="connection_failed",
                stage="realtime",
            )
        encoded = json.dumps(payload, ensure_ascii=False)
        async with self._send_lock:
            await ws.send(encoded)

    async def _recv_event(self) -> DuplexServerEvent:
        ws = self._ws
        if ws is None:
            raise ModelError(
                "realtime WebSocket is not connected",
                reason="connection_failed",
                stage="realtime",
            )
        raw_frame = await ws.recv()
        raw_text = (
            raw_frame.decode("utf-8", errors="strict")
            if isinstance(raw_frame, bytes)
            else raw_frame
        )
        try:
            decoded: object = json.loads(raw_text)
        except json.JSONDecodeError:
            raise ModelError(
                "realtime server emitted invalid JSON",
                reason="response_invalid",
                stage="realtime",
            ) from None
        if not isinstance(decoded, Mapping):
            raise ModelError(
                "realtime server event must be a JSON object",
                reason="response_invalid",
                stage="realtime",
            )
        return parse_o5_server_event(decoded)
