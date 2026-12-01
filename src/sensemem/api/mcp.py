"""The typed MCP tool surface over one local SenseMem 2.0 Memory boundary."""

from __future__ import annotations

import base64
import inspect
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from importlib.metadata import version
from time import perf_counter_ns
from typing import TYPE_CHECKING, Annotated, ParamSpec, TypeVar, cast

from opentelemetry import trace as otel_trace
from opentelemetry.trace import SpanKind, StatusCode, Tracer
from pydantic import (
    AwareDatetime,
    Field,
    JsonValue,
    StringConstraints,
)

from sensemem.api.content import (
    Content,
    Identifier,
    Limit,
    content_input,
)
from sensemem.api.errors import (
    ERROR_ENVELOPE_FIELDS,
    ErrorEnvelope,
    ErrorIssue,
    error_envelope,
    exception_envelope,
)
from sensemem.api.responses import (
    AnswerResponse,
    CompactionResponse,
    DeleteResponse,
    LiveWindowResponse,
    MemoryResponse,
    OperateResponse,
    PageResponse,
    RetentionResponse,
    SearchResponse,
    TimelineResponse,
    ZoomResponse,
    zoom_response,
)
from sensemem.capabilities import MemoryCapabilities
from sensemem.content import Blob
from sensemem.exceptions import SenseMemError, StorageError
from sensemem.memory import Memory
from sensemem.prompts import mcp as prompts
from sensemem.records import RetentionPolicy, ZoomResult
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import AnswerPolicy, EventLevel, MemoryCategory, ZoomResolution

if TYPE_CHECKING:
    from mcp.server import MCPServer
    from mcp.server.context import CallNext, HandlerResult, ServerMiddleware, ServerRequestContext
    from mcp.types import CallToolResult, ToolAnnotations

LOGGER = logging.getLogger(__name__)
_MCP_TOTAL = "sensemem.transport.server_total_ms"
_Cursor = Annotated[str, StringConstraints(min_length=1)]
_TimelineLimit = Annotated[int, Field(strict=True, ge=1, le=1_000)]
_GapSeconds = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
_MinAtomic = Annotated[int, Field(strict=True, ge=1)]
_StartMs = Annotated[int, Field(strict=True, ge=0)]
_Fps = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
_MaxFrames = Annotated[int, Field(strict=True, ge=1, le=64)]
_NonNegInt = Annotated[int, Field(strict=True, ge=0)]
_NonNegFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

_CAPTURE_DESCRIPTION = (
    "Commit one memory immediately without calling any model; settle makes it searchable later."
)
_COMPACT_EVENTS_DESCRIPTION = (
    "Idempotently compact uncompacted atomic events into episodes and day summaries."
)
_APPLY_RETENTION_DESCRIPTION = (
    "Apply Hot -> Warm -> Cold tiered media retention under budget or TTL limits."
)

_TOOLED_OPERATIONS = frozenset(
    {
        "ask",
        "transcribe",
        "browse_timeline",
        "search_events",
        "live_window",
        "zoom_in",
        "operate",
    }
)
_WRITTEN_TOOLED_OPERATIONS = frozenset({"describe_vision", "compact_events", "apply_retention"})


def _error_codes(root: type[SenseMemError]) -> frozenset[str]:
    codes = {root.code}
    for subclass in root.__subclasses__():
        codes |= _error_codes(subclass)
    return frozenset(codes)


_STABLE_ERROR_CODES = _error_codes(SenseMemError) | {"internal_error"}

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _annotations() -> dict[str, ToolAnnotations]:
    from mcp.types import ToolAnnotations

    return {
        "read_only": ToolAnnotations(read_only_hint=True, open_world_hint=False),
        "non_idempotent_write": ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        "idempotent_write": ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        "delete": ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    }


def build_mcp_server(
    memory: Memory,
    *,
    write_operations: bool = True,
    tracer: Tracer | None = None,
) -> MCPServer[None]:
    """Expose the 13-tool SenseMem 2.0 MCP surface without taking ownership of memory."""
    from mcp.server import MCPServer
    from mcp.server._otel import OpenTelemetryMiddleware

    tool_arguments: dict[str, frozenset[str]] = {}
    transport_telemetry = _request_telemetry(
        tracer or otel_trace.get_tracer("sensemem.api.mcp"),
        tool_arguments,
    )
    server: MCPServer[None] = MCPServer(
        "sensemem",
        title="SenseMem Memory",
        description=prompts.SERVER_DESCRIPTION,
        instructions=_instructions(memory.capabilities, write_operations=write_operations),
        version=version("sensemem"),
        middleware=[
            transport_telemetry,
            _request_admission(memory),
            _strict_tool_arguments(tool_arguments),
        ],
    )
    server.middleware[:] = [
        transport_telemetry,
        *(
            middleware
            for middleware in server.middleware
            if middleware is not transport_telemetry
            and not isinstance(middleware, OpenTelemetryMiddleware)
        ),
    ]

    @server.resource(
        "sensemem://memories/{memory_id}/assets/{asset_id}",
        name="memory_asset",
        description=prompts.MEMORY_ASSET_DESCRIPTION,
        mime_type="application/octet-stream",
    )
    def read_memory_asset(memory_id: str, asset_id: str) -> bytes:
        return memory.read_asset(memory_id, asset_id).data

    annotations = _annotations()
    _register_recall_tools(server, memory, annotations)
    _register_read_tools(server, memory, annotations)
    _register_write_tools(server, memory, annotations, enabled=write_operations)
    tool_arguments.update(
        {
            tool.name: frozenset(inspect.signature(tool.fn).parameters)
            for tool in server._tool_manager.list_tools()
        }
    )
    return server


def _register_recall_tools(
    server: MCPServer[None],
    memory: Memory,
    annotations: Mapping[str, ToolAnnotations],
) -> None:
    read_only = annotations["read_only"]
    non_idempotent = annotations["non_idempotent_write"]

    @server.tool(description=prompts.BROWSE_TIMELINE_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def browse_timeline(
        start: Annotated[
            AwareDatetime | None, Field(description=prompts.BROWSE_TIMELINE_START_DESCRIPTION)
        ] = None,
        end: Annotated[
            AwareDatetime | None, Field(description=prompts.BROWSE_TIMELINE_END_DESCRIPTION)
        ] = None,
        level: Annotated[
            EventLevel | None, Field(description=prompts.EVENT_LEVEL_DESCRIPTION)
        ] = None,
        stream_id: Annotated[
            Identifier | None, Field(description=prompts.STREAM_ID_DESCRIPTION)
        ] = None,
        include_live: Annotated[
            bool, Field(strict=True, description=prompts.INCLUDE_LIVE_DESCRIPTION)
        ] = True,
        limit: Annotated[
            _TimelineLimit, Field(description=prompts.BROWSE_TIMELINE_LIMIT_DESCRIPTION)
        ] = 50,
    ) -> TimelineResponse:
        entries = memory.browse_timeline(
            start=start,
            end=end,
            level=level,
            stream_id=stream_id,
            include_live=include_live,
            limit=limit,
        )
        return TimelineResponse.model_validate({"entries": entries})

    @server.tool(description=prompts.SEARCH_EVENTS_DESCRIPTION, annotations=non_idempotent)
    @_stable_errors
    def search_events(
        query: Annotated[Content, Field(description=prompts.QUERY_DESCRIPTION)],
        limit: Annotated[Limit, Field(description=prompts.SEARCH_EVENTS_LIMIT_DESCRIPTION)] = 10,
        level: Annotated[
            EventLevel | None, Field(description=prompts.EVENT_LEVEL_DESCRIPTION)
        ] = None,
        occurred_from: Annotated[
            AwareDatetime | None,
            Field(description=prompts.SEARCH_EVENTS_OCCURRED_FROM_DESCRIPTION),
        ] = None,
        occurred_until: Annotated[
            AwareDatetime | None,
            Field(description=prompts.SEARCH_EVENTS_OCCURRED_UNTIL_DESCRIPTION),
        ] = None,
        stream_id: Annotated[
            Identifier | None, Field(description=prompts.STREAM_ID_DESCRIPTION)
        ] = None,
        include_live: Annotated[
            bool, Field(strict=True, description=prompts.INCLUDE_LIVE_DESCRIPTION)
        ] = True,
    ) -> SearchResponse:
        result = memory.search_events(
            content_input(query),
            limit=limit,
            level=level,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            stream_id=stream_id,
            include_live=include_live,
        )
        return SearchResponse.model_validate(result)

    @server.tool(description=prompts.LIVE_WINDOW_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def live_window(
        stream_id: Annotated[
            Identifier | None, Field(description=prompts.STREAM_ID_DESCRIPTION)
        ] = None,
    ) -> LiveWindowResponse:
        snapshots = memory.live_window(stream_id=stream_id)
        return LiveWindowResponse.model_validate({"snapshots": snapshots})

    @server.tool(description=prompts.ZOOM_IN_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def zoom_in(
        event_id: Annotated[Identifier, Field(description=prompts.ZOOM_IN_EVENT_ID_DESCRIPTION)],
        start_ms: Annotated[
            _StartMs | None, Field(description=prompts.ZOOM_IN_START_MS_DESCRIPTION)
        ] = None,
        end_ms: Annotated[
            _StartMs | None, Field(description=prompts.ZOOM_IN_END_MS_DESCRIPTION)
        ] = None,
        resolution: Annotated[
            ZoomResolution, Field(description=prompts.ZOOM_IN_RESOLUTION_DESCRIPTION)
        ] = ZoomResolution.CLIP,
        fps: Annotated[_Fps, Field(description=prompts.ZOOM_IN_FPS_DESCRIPTION)] = 2.0,
        max_frames: Annotated[
            _MaxFrames, Field(description=prompts.ZOOM_IN_MAX_FRAMES_DESCRIPTION)
        ] = 16,
    ) -> ZoomResponse:
        return cast(
            "ZoomResponse",
            _zoom_call_tool_result(
                memory.zoom_in(
                    event_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    resolution=resolution,
                    fps=fps,
                    max_frames=max_frames,
                )
            ),
        )

    @server.tool(description=prompts.OPERATE_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def operate(
        operation: Annotated[
            str | dict[str, JsonValue],
            Field(description=prompts.OPERATE_OPERATION_DESCRIPTION),
        ],
        evidence_ids: Annotated[
            tuple[Identifier, ...] | None,
            Field(description=prompts.OPERATE_EVIDENCE_IDS_DESCRIPTION),
        ] = None,
        query: Annotated[str, Field(description=prompts.OPERATE_QUERY_DESCRIPTION)] = "",
    ) -> OperateResponse:
        outcome = memory.operate(operation, evidence_ids=evidence_ids, query=query)
        return OperateResponse.model_validate(outcome)

    @server.tool(description=prompts.ASK_MEMORY_DESCRIPTION, annotations=non_idempotent)
    @_stable_errors
    def ask(
        question: Annotated[Content, Field(description=prompts.ASK_MEMORY_QUESTION_DESCRIPTION)],
        limit: Annotated[Limit, Field(description=prompts.ASK_MEMORY_LIMIT_DESCRIPTION)] = 5,
        memory_type: Annotated[
            MemoryCategory | None, Field(description=prompts.MEMORY_TYPE_FILTER_DESCRIPTION)
        ] = None,
        reference_at: Annotated[
            AwareDatetime | None, Field(description=prompts.REFERENCE_AT_DESCRIPTION)
        ] = None,
        scope: Annotated[
            RetrievalScope | None, Field(description=prompts.SCOPE_DESCRIPTION)
        ] = None,
        answer_policy: Annotated[
            AnswerPolicy, Field(description=prompts.ANSWER_POLICY_DESCRIPTION)
        ] = "strict",
    ) -> AnswerResponse:
        result = memory.ask(
            content_input(question),
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
        )
        return AnswerResponse.model_validate(result)


def _register_read_tools(
    server: MCPServer[None],
    memory: Memory,
    annotations: Mapping[str, ToolAnnotations],
) -> None:
    read_only = annotations["read_only"]

    @server.tool(description=prompts.GET_MEMORY_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def get_memory(
        memory_id: Annotated[Identifier, Field(description=prompts.MEMORY_ID_DESCRIPTION)],
    ) -> MemoryResponse:
        return MemoryResponse.model_validate(memory.get(memory_id))

    @server.tool(description=prompts.LIST_MEMORIES_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def list_memories(
        limit: Annotated[Limit, Field(description=prompts.LIST_MEMORIES_LIMIT_DESCRIPTION)] = 100,
        cursor: Annotated[
            _Cursor | None, Field(description=prompts.LIST_MEMORIES_CURSOR_DESCRIPTION)
        ] = None,
    ) -> PageResponse:
        return PageResponse.model_validate(memory.list(limit=limit, cursor=cursor))


def _register_write_tools(
    server: MCPServer[None],
    memory: Memory,
    annotations: Mapping[str, ToolAnnotations],
    *,
    enabled: bool,
) -> None:
    if not enabled:
        return
    idempotent = annotations["idempotent_write"]
    delete = annotations["delete"]

    @server.tool(description=prompts.ADD_MEMORY_DESCRIPTION, annotations=idempotent)
    @_stable_errors
    def remember(
        content: Annotated[Content, Field(description=prompts.CONTENT_DESCRIPTION)],
        occurred_at: Annotated[
            AwareDatetime | None,
            Field(description=prompts.ADD_MEMORY_OCCURRED_AT_DESCRIPTION),
        ] = None,
        occurred_end: Annotated[
            AwareDatetime | None,
            Field(description=prompts.ADD_MEMORY_OCCURRED_END_DESCRIPTION),
        ] = None,
        metadata: Annotated[
            dict[str, JsonValue] | None,
            Field(description=prompts.ADD_MEMORY_METADATA_DESCRIPTION),
        ] = None,
        memory_type: Annotated[
            MemoryCategory,
            Field(description=prompts.ADD_MEMORY_MEMORY_TYPE_DESCRIPTION),
        ] = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryResponse:
        record = memory.add(
            content_input(content),
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )
        return MemoryResponse.model_validate(record)

    @server.tool(description=_CAPTURE_DESCRIPTION, annotations=idempotent)
    @_stable_errors
    def capture(
        content: Annotated[Content, Field(description=prompts.CONTENT_DESCRIPTION)],
        occurred_at: Annotated[
            AwareDatetime | None,
            Field(description=prompts.ADD_MEMORY_OCCURRED_AT_DESCRIPTION),
        ] = None,
        occurred_end: Annotated[
            AwareDatetime | None,
            Field(description=prompts.ADD_MEMORY_OCCURRED_END_DESCRIPTION),
        ] = None,
        metadata: Annotated[
            dict[str, JsonValue] | None,
            Field(description=prompts.ADD_MEMORY_METADATA_DESCRIPTION),
        ] = None,
        memory_type: Annotated[
            MemoryCategory,
            Field(description=prompts.ADD_MEMORY_MEMORY_TYPE_DESCRIPTION),
        ] = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryResponse:
        record = memory.capture(
            content_input(content),
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
        )
        return MemoryResponse.model_validate(record)

    @server.tool(description=prompts.DELETE_MEMORY_DESCRIPTION, annotations=delete)
    @_stable_errors
    def delete_memory(
        memory_id: Annotated[Identifier, Field(description=prompts.MEMORY_ID_DESCRIPTION)],
    ) -> DeleteResponse:
        return DeleteResponse(deleted=memory.delete(memory_id))

    @server.tool(description=_COMPACT_EVENTS_DESCRIPTION, annotations=idempotent)
    @_stable_errors
    def compact_events(
        stream_id: Annotated[
            Identifier | None, Field(description=prompts.STREAM_ID_DESCRIPTION)
        ] = None,
        episode_gap_seconds: _GapSeconds = 300.0,
        min_atomic_per_episode: _MinAtomic = 2,
    ) -> CompactionResponse:
        report = memory.compact_events(
            stream_id=stream_id,
            episode_gap_seconds=episode_gap_seconds,
            min_atomic_per_episode=min_atomic_per_episode,
        )
        return CompactionResponse.model_validate(report)

    @server.tool(description=_APPLY_RETENTION_DESCRIPTION, annotations=idempotent)
    @_stable_errors
    def apply_retention(
        max_hot_bytes: _NonNegInt | None = None,
        max_warm_bytes: _NonNegInt | None = None,
        hot_ttl_seconds: _NonNegFloat | None = None,
        warm_ttl_seconds: _NonNegFloat | None = None,
        now: AwareDatetime | None = None,
    ) -> RetentionResponse:
        policy = (
            None
            if all(
                value is None
                for value in (max_hot_bytes, max_warm_bytes, hot_ttl_seconds, warm_ttl_seconds)
            )
            else RetentionPolicy(
                max_hot_bytes=max_hot_bytes,
                max_warm_bytes=max_warm_bytes,
                hot_ttl_seconds=hot_ttl_seconds,
                warm_ttl_seconds=warm_ttl_seconds,
            )
        )
        return RetentionResponse.model_validate(memory.apply_retention(policy, now=now))


def _request_admission(memory: Memory) -> ServerMiddleware[None]:
    slots = memory._request_capacity()

    async def admit(
        context: ServerRequestContext[None, object], call_next: CallNext
    ) -> HandlerResult:
        if context.method != "tools/call":
            return await call_next(context)
        if not slots.acquire():
            return _envelope_result(
                _tool_error(
                    StorageError(
                        "local request capacity exceeded",
                        reason="capacity_exceeded",
                        stage="admission",
                    )
                )
            )
        try:
            return await call_next(context)
        finally:
            slots.release()

    return cast("ServerMiddleware[None]", admit)


def _stable_errors(
    operation: Callable[_P, _T],
) -> Callable[_P, _T]:
    @wraps(operation)
    def guarded(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        from mcp.server.mcpserver.exceptions import ToolError

        try:
            return operation(*args, **kwargs)
        except Exception as error:
            raise ToolError(_error_json(error)) from None

    if operation.__doc__ is not None:
        guarded.__doc__ = inspect.cleandoc(operation.__doc__)
    return guarded


def _strict_tool_arguments(
    tool_arguments: Mapping[str, frozenset[str]],
) -> ServerMiddleware[None]:
    async def validate(
        context: ServerRequestContext[None, object],
        call_next: CallNext,
    ) -> HandlerResult:
        params = context.params or {}
        if context.method == "tools/call":
            rejection = _validate_call_arguments(tool_arguments, params)
            if rejection is not None:
                return rejection
        result = await call_next(context)
        if (
            context.method == "tools/call"
            and isinstance(result, dict)
            and result.get("isError") is True
        ):
            envelope = _stable_envelope(result)
            return _envelope_result(
                envelope
                if envelope is not None
                else error_envelope(
                    "validation_error", "tool arguments are invalid", reason="input_invalid"
                )
            )
        return result

    return cast("ServerMiddleware[None]", validate)


def _validate_call_arguments(
    tool_arguments: Mapping[str, frozenset[str]],
    params: Mapping[str, object],
) -> CallToolResult | None:
    allowed = tool_arguments.get(str(params.get("name", "")))
    if allowed is None:
        return _error_result("validation_error", "tool does not exist", reason="unknown_field")
    arguments = params.get("arguments")
    if isinstance(arguments, Mapping):
        unknown = set(arguments).difference(allowed)
        if unknown:
            return _error_result(
                "validation_error",
                "tool arguments contain unknown fields",
                reason="unknown_field",
                issues=tuple(
                    ErrorIssue(
                        location=("arguments", name),
                        message="Extra inputs are not permitted",
                        type="extra_forbidden",
                    )
                    for name in sorted(unknown)
                ),
            )
    return None


def _request_telemetry(
    tracer: Tracer,
    tool_arguments: Mapping[str, frozenset[str]],
) -> ServerMiddleware[None]:
    from mcp.shared._otel import extract_trace_context
    from mcp.types import CallToolResult

    async def observe(
        context: ServerRequestContext[None, object],
        call_next: CallNext,
    ) -> HandlerResult:
        params = context.params or {}
        attributes = {
            "sensemem.span.kind": "transport",
            "rpc.system": "mcp",
            "rpc.method": context.method,
            "sensemem.transport.response_mode": "buffered",
        }
        if context.method == "tools/call":
            service = params.get("name")
            if isinstance(service, str) and service in tool_arguments:
                attributes["rpc.service"] = service
        started = perf_counter_ns()
        with tracer.start_as_current_span(
            "sensemem.mcp.request",
            kind=SpanKind.SERVER,
            attributes=attributes,
            context=extract_trace_context(context.meta),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                result = await call_next(context)
            except BaseException:
                span.set_status(StatusCode.ERROR)
                raise
            finally:
                span.set_attribute(_MCP_TOTAL, (perf_counter_ns() - started) / 1_000_000)
            if (isinstance(result, Mapping) and result.get("isError") is True) or (
                isinstance(result, CallToolResult) and result.is_error
            ):
                span.set_status(StatusCode.ERROR)
            return result

    return cast("ServerMiddleware[None]", observe)


def _instructions(
    capabilities: MemoryCapabilities,
    *,
    write_operations: bool = True,
) -> str:
    served = _TOOLED_OPERATIONS | (_WRITTEN_TOOLED_OPERATIONS if write_operations else frozenset())
    return prompts.server_instructions(
        capabilities.document(served=served),
        write_operations=write_operations,
    )


def _zoom_call_tool_result(result: ZoomResult) -> CallToolResult:
    from mcp.types import AudioContent, CallToolResult, ContentBlock, ImageContent, TextContent

    response = zoom_response(result)
    blocks: list[ContentBlock] = [TextContent(type="text", text=response.model_dump_json())]
    max_total_bytes = 16 * 1024 * 1024
    used_bytes = 0
    for item in result.assets:
        if isinstance(item, Blob):
            mime_type = item.media_type
            raw = item.data
        else:
            mime_type = item.media_type or ""
            if item.path is None or not mime_type.startswith(("image/", "audio/")):
                continue
            try:
                raw = item.path.read_bytes()
            except OSError:
                continue
        if used_bytes + len(raw) > max_total_bytes:
            continue
        if mime_type.startswith("image/"):
            blocks.append(
                ImageContent(
                    type="image",
                    data=base64.b64encode(raw).decode("ascii"),
                    mime_type=mime_type,
                )
            )
            used_bytes += len(raw)
        elif mime_type.startswith("audio/"):
            blocks.append(
                AudioContent(
                    type="audio",
                    data=base64.b64encode(raw).decode("ascii"),
                    mime_type=mime_type,
                )
            )
            used_bytes += len(raw)
    return CallToolResult(
        content=blocks,
        structured_content=response.model_dump(mode="json"),
    )


def _error_json(error: Exception) -> str:
    return json.dumps(_tool_error(error).model_dump(mode="json"), separators=(",", ":"))


def _tool_error(error: Exception) -> ErrorEnvelope:
    return exception_envelope(
        error,
        redact_private_subject=False,
        unexpected_message="the memory operation failed unexpectedly",
        log_label="MCP tool",
        logger=LOGGER,
    )


def _error_result(
    code: str,
    message: str,
    *,
    reason: str | None = None,
    issues: Sequence[ErrorIssue] = (),
) -> CallToolResult:
    return _envelope_result(error_envelope(code, message, reason=reason, issues=issues))


def _envelope_result(envelope: ErrorEnvelope | Mapping[str, object]) -> CallToolResult:
    from mcp.types import CallToolResult, TextContent

    payload = (
        envelope.model_dump(mode="json") if isinstance(envelope, ErrorEnvelope) else dict(envelope)
    )
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        is_error=True,
    )


def _stable_envelope(result: Mapping[str, object]) -> dict[str, object] | None:
    """Recover the envelope a tool raised, ignoring any prefix the MCP runtime added to it."""
    content = result.get("content")
    if not isinstance(content, list):
        return None
    for item in content:
        if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
            continue
        text = item["text"]
        try:
            envelope: object = json.loads(text[text.index("{") :])
        except ValueError:
            continue
        if (
            isinstance(envelope, dict)
            and set(envelope) == ERROR_ENVELOPE_FIELDS
            and envelope.get("code") in _STABLE_ERROR_CODES
            and isinstance(envelope.get("message"), str)
        ):
            return envelope
    return None
