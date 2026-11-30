"""Thin synchronous FastAPI adapter for one local Memory instance."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from datetime import datetime
from importlib.metadata import version
from time import monotonic, perf_counter_ns
from typing import TYPE_CHECKING, Annotated

from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode, Tracer
from pydantic import AwareDatetime

from sensemem._capacity import Capacity
from sensemem.api.content import Identifier, content_input
from sensemem.api.errors import (
    REASON_STATUS,
    error_response,
    error_responses,
    exception_response,
    register_error_handlers,
)
from sensemem.api.responses import (
    AnswerResponse,
    CompactionResponse,
    DeleteResponse,
    EntityDeleteResponse,
    EntityListResponse,
    EntityResponse,
    FlushStreamResponse,
    HealthResponse,
    LiveWindowResponse,
    MemoryResponse,
    OperateResponse,
    PageResponse,
    RetentionResponse,
    SearchResponse,
    SettleResponse,
    StatsResponse,
    StreamChunkResponse,
    TimelineResponse,
    ZoomResponse,
    _capabilities_response,
    zoom_response,
)
from sensemem.api.schemas import (
    AnswerRequest,
    CompactEventsRequest,
    EntityUpsertRequest,
    MemoryCreate,
    OperateRequest,
    QueryRequest,
    RetentionApplyRequest,
    SearchEventsRequest,
    SettleRequest,
    StreamChunkRequest,
    ZoomRequest,
)
from sensemem.exceptions import StorageError
from sensemem.memory import Memory
from sensemem.records import RetentionPolicy
from sensemem.stream_values import StreamChunk
from sensemem.types import EventLevel

if TYPE_CHECKING:
    from fastapi import APIRouter, FastAPI, Query, Request, Response
    from fastapi import Path as PathParameter
    from fastapi.responses import StreamingResponse
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from sensemem.api.streaming import StreamWorkerPool

_MAX_REQUEST_BODY_BYTES = 8 * 1024 * 1024
_REQUEST_BODY_TIMEOUT_SECONDS = 30.0
_RESPONSE_SEND_TIMEOUT_SECONDS = 30.0
_HTTP_TTFH = "sensemem.transport.server_time_to_headers_ms"
_HTTP_TTFB = "sensemem.transport.server_time_to_first_body_byte_ms"
_HTTP_TOTAL = "sensemem.transport.server_total_ms"

_ROUTED_OPERATIONS = frozenset(
    {
        "ask",
        "transcribe",
        "describe_vision",
        "browse_timeline",
        "search_events",
        "live_window",
        "zoom_in",
        "operate",
        "compact_events",
        "apply_retention",
    }
)


class _ResponseSendTimeout(Exception):
    pass


class _RequestCapacity:
    """Refuse overload before buffering bodies or waiting for a framework worker."""

    def __init__(self, app: ASGIApp, *, capacity: Capacity) -> None:
        self.app = app
        self._slots = capacity

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _is_api_path(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return
        started = False

        async def bounded_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            try:
                await asyncio.wait_for(send(message), timeout=_RESPONSE_SEND_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                raise _ResponseSendTimeout from None

        if not self._slots.acquire():
            response = exception_response(
                StorageError(
                    "local request capacity exceeded", reason="capacity_exceeded", stage="admission"
                )
            )
            with suppress(_ResponseSendTimeout):
                await response(scope, receive, bounded_send)
            return
        try:
            await self.app(scope, receive, bounded_send)
        except _ResponseSendTimeout:
            return
        except asyncio.TimeoutError:
            if not started:
                response = exception_response(
                    StorageError("request body timed out", reason="timeout", stage="transport.read")
                )
                with suppress(_ResponseSendTimeout):
                    await response(scope, receive, bounded_send)
        finally:
            self._slots.release()


class _RequestBodyLimit:
    """Bound /v1 request bodies before framework parsing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _is_api_path(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return
        content_length = _content_length(scope.get("headers", []))
        if content_length is not None and content_length > _MAX_REQUEST_BODY_BYTES:
            await _request_too_large()(scope, receive, send)
            return
        body = await _read_bounded_body(scope, receive, send)
        if body is None:
            return
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


async def _read_bounded_body(scope: Scope, receive: Receive, send: Send) -> bytes | None:
    body = bytearray()
    deadline = monotonic() + _REQUEST_BODY_TIMEOUT_SECONDS
    while True:
        message = await asyncio.wait_for(receive(), timeout=max(0.0, deadline - monotonic()))
        if message["type"] == "http.disconnect":
            return None
        if message["type"] != "http.request":
            continue
        body.extend(message.get("body", b""))
        if len(body) > _MAX_REQUEST_BODY_BYTES:
            await _request_too_large()(scope, receive, send)
            return None
        if not message.get("more_body", False):
            return bytes(body)


class _RequestTelemetry:
    """Measure the server side of one /v1 request, including streamed delivery."""

    def __init__(self, app: ASGIApp, *, tracer: Tracer) -> None:
        self.app = app
        self.tracer = tracer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        from starlette.routing import Route

        path = str(scope.get("path", ""))
        if scope["type"] != "http" or not _is_api_path(path):
            await self.app(scope, receive, send)
            return
        started = perf_counter_ns()
        response_started = False
        first_body_sent = False
        response_bytes = 0
        attributes = {
            "sensemem.span.kind": "transport",
            "http.request.method": str(scope.get("method", "")),
            "sensemem.transport.response_mode": (
                "streaming" if path == "/v1/ask/stream" else "buffered"
            ),
        }
        with self.tracer.start_as_current_span(
            "sensemem.http.request",
            kind=SpanKind.SERVER,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:

            async def observed_send(message: Message) -> None:
                nonlocal response_started, first_body_sent, response_bytes
                now = perf_counter_ns()
                if message["type"] == "http.response.start":
                    response_started = True
                    status_code = int(message["status"])
                    span.set_attribute("http.response.status_code", status_code)
                    span.set_attribute(_HTTP_TTFH, (now - started) / 1_000_000)
                    if status_code >= 500:
                        span.set_status(StatusCode.ERROR)
                elif message["type"] == "http.response.body":
                    body = message.get("body", b"")
                    response_bytes += len(body)
                    if body and not first_body_sent:
                        first_body_sent = True
                        span.set_attribute(_HTTP_TTFB, (now - started) / 1_000_000)
                await send(message)

            try:
                await self.app(scope, receive, observed_send)
            except BaseException:
                span.set_status(StatusCode.ERROR)
                raise
            finally:
                route = scope.get("route")
                if isinstance(route, Route):
                    span.set_attribute("http.route", route.path)
                span.set_attribute(_HTTP_TOTAL, (perf_counter_ns() - started) / 1_000_000)
                span.set_attribute("http.response.body.size", response_bytes)
                span.set_attribute("sensemem.transport.response_started", response_started)


def _bind_fastapi_types() -> None:
    from fastapi import Path, Query, Request, Response
    from fastapi.responses import StreamingResponse

    module_globals = globals()
    module_globals.setdefault("PathParameter", Path)
    module_globals.setdefault("Query", Query)
    module_globals.setdefault("Request", Request)
    module_globals.setdefault("Response", Response)
    module_globals.setdefault("StreamingResponse", StreamingResponse)


def create_app(
    *,
    memory: Memory,
    tracer: Tracer | None = None,
) -> FastAPI:
    """Create an unauthenticated SenseMem 2.0 REST API over one caller-owned Memory."""
    from fastapi import FastAPI, status

    _bind_fastapi_types()
    stream_workers = memory._stream_workers()
    app = FastAPI(title="SenseMem", version=version("sensemem"))
    register_error_handlers(app)
    app.add_middleware(_RequestBodyLimit)
    app.add_middleware(_RequestCapacity, capacity=memory._request_capacity())
    app.add_middleware(_RequestTelemetry, tracer=tracer or trace.get_tracer("sensemem.api"))

    @app.get(
        "/healthz",
        response_model=HealthResponse,
        operation_id="healthz",
        responses=error_responses(status.HTTP_500_INTERNAL_SERVER_ERROR),
    )
    def healthz() -> HealthResponse:
        return HealthResponse(
            capabilities=_capabilities_response(memory.capabilities, served=_ROUTED_OPERATIONS)
        )

    app.include_router(_v1_router(memory, stream_workers=stream_workers))
    return app


def _v1_router(
    memory: Memory,
    *,
    stream_workers: StreamWorkerPool | None,
) -> APIRouter:
    from fastapi import APIRouter, status

    router = APIRouter(prefix="/v1")
    standard_statuses = (
        status.HTTP_413_CONTENT_TOO_LARGE,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
    standard_errors = error_responses(*standard_statuses)
    model_errors = error_responses(
        *standard_statuses,
        status.HTTP_501_NOT_IMPLEMENTED,
        status.HTTP_502_BAD_GATEWAY,
    )
    not_found_errors = error_responses(*standard_statuses, status.HTTP_404_NOT_FOUND)

    _add_health_and_stats_routes(router, memory, standard_errors=standard_errors)
    _add_memory_routes(
        router,
        memory,
        standard_errors=standard_errors,
        model_errors=model_errors,
        not_found_errors=not_found_errors,
    )
    _add_search_and_ask_routes(
        router,
        memory,
        model_errors=model_errors,
        stream_workers=stream_workers,
    )
    _add_stream_and_event_routes(
        router,
        memory,
        standard_errors=standard_errors,
        model_errors=model_errors,
        not_found_errors=not_found_errors,
    )
    _add_retention_and_entity_routes(router, memory, standard_errors=standard_errors)
    return router


def _add_health_and_stats_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
) -> None:
    from fastapi import status

    @router.get(
        "/health",
        response_model=HealthResponse,
        operation_id="health",
        responses=error_responses(status.HTTP_500_INTERNAL_SERVER_ERROR),
    )
    def health() -> HealthResponse:
        return HealthResponse(
            capabilities=_capabilities_response(memory.capabilities, served=_ROUTED_OPERATIONS)
        )

    @router.get(
        "/stats",
        response_model=StatsResponse,
        operation_id="getStats",
        responses=standard_errors,
    )
    def get_stats() -> StatsResponse:
        return StatsResponse.model_validate(memory.stats())


def _add_memory_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
    model_errors: dict[int | str, dict[str, object]],
    not_found_errors: dict[int | str, dict[str, object]],
) -> None:
    from fastapi import Response, status

    @router.post(
        "/memories",
        response_model=MemoryResponse,
        status_code=status.HTTP_201_CREATED,
        operation_id="createMemory",
        responses=model_errors,
    )
    def create_memory(request: MemoryCreate) -> MemoryResponse:
        record = memory.add(
            content_input(request.content),
            occurred_at=request.occurred_at,
            occurred_end=request.occurred_end,
            metadata=request.metadata,
            memory_type=request.memory_type,
            context=request.context,
        )
        return MemoryResponse.model_validate(record)

    @router.post(
        "/memories/capture",
        response_model=MemoryResponse,
        status_code=status.HTTP_201_CREATED,
        operation_id="captureMemory",
        responses=model_errors,
    )
    def capture_memory(request: MemoryCreate) -> MemoryResponse:
        record = memory.capture(
            content_input(request.content),
            occurred_at=request.occurred_at,
            occurred_end=request.occurred_end,
            metadata=request.metadata,
            memory_type=request.memory_type,
            context=request.context,
        )
        return MemoryResponse.model_validate(record)

    @router.post(
        "/memories/settle",
        response_model=SettleResponse,
        operation_id="settleCaptures",
        responses=model_errors,
    )
    def settle_captures(request: SettleRequest) -> SettleResponse:
        return SettleResponse(
            settled=memory.settle(
                limit=request.limit,
                max_attempts=request.max_attempts,
                memory_ids=request.memory_ids,
            )
        )

    @router.get(
        "/memories",
        response_model=PageResponse,
        operation_id="listMemories",
        responses=standard_errors,
    )
    def list_memories(
        limit: Annotated[int, Query(ge=1, le=100)] = 100,
        cursor: Annotated[str | None, Query(min_length=1)] = None,
    ) -> PageResponse:
        return PageResponse.model_validate(memory.list(limit=limit, cursor=cursor))

    @router.get(
        "/memories/{memory_id}",
        response_model=MemoryResponse,
        operation_id="getMemory",
        responses=not_found_errors,
    )
    def get_memory(memory_id: Annotated[str, PathParameter(min_length=1)]) -> MemoryResponse:
        return MemoryResponse.model_validate(memory.get(memory_id))

    @router.get(
        "/memories/{memory_id}/assets/{asset_id}",
        operation_id="readAsset",
        response_class=Response,
        responses=not_found_errors,
    )
    def read_asset(
        memory_id: Annotated[str, PathParameter(min_length=1)],
        asset_id: Annotated[str, PathParameter(min_length=1)],
    ) -> Response:
        blob = memory.read_asset(memory_id, asset_id)
        return Response(content=blob.data, media_type=blob.media_type)

    @router.delete(
        "/memories/{memory_id}",
        response_model=DeleteResponse,
        operation_id="deleteMemory",
        responses=standard_errors,
    )
    def delete_memory(memory_id: Annotated[str, PathParameter(min_length=1)]) -> DeleteResponse:
        return DeleteResponse(deleted=memory.delete(memory_id))


def _add_search_and_ask_routes(
    router: APIRouter,
    memory: Memory,
    *,
    model_errors: dict[int | str, dict[str, object]],
    stream_workers: StreamWorkerPool | None,
) -> None:
    from fastapi import status
    from fastapi.responses import StreamingResponse

    from sensemem.api.streaming import stream_answer_response

    streaming_errors: dict[int | str, dict[str, object]] = {
        **model_errors,
        status.HTTP_200_OK: {
            "description": "SSE answer deltas followed by one grounded result event",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
    }

    @router.post(
        "/search",
        response_model=SearchResponse,
        operation_id="searchMemories",
        responses=model_errors,
    )
    def search_memories(request: QueryRequest) -> SearchResponse:
        result = memory.search(
            content_input(request.query),
            limit=request.limit,
            memory_type=request.memory_type,
            reference_at=request.reference_at,
            occurred_from=request.occurred_from,
            occurred_until=request.occurred_until,
            scope=request.scope,
            explain=request.explain,
        )
        return SearchResponse.model_validate(result)

    @router.post(
        "/ask",
        response_model=AnswerResponse,
        operation_id="askMemory",
        responses=model_errors,
    )
    def ask_memory(request: AnswerRequest) -> AnswerResponse:
        return AnswerResponse.model_validate(
            memory.ask(
                content_input(request.question),
                limit=request.limit,
                memory_type=request.memory_type,
                reference_at=request.reference_at,
                scope=request.scope,
                answer_policy=request.answer_policy,
            )
        )

    @router.post(
        "/ask/stream",
        operation_id="askStream",
        responses=streaming_errors,
        response_class=StreamingResponse,
    )
    async def ask_stream(request: AnswerRequest, connection: Request) -> StreamingResponse:
        chunks = memory.ask_stream(
            content_input(request.question),
            limit=request.limit,
            memory_type=request.memory_type,
            reference_at=request.reference_at,
            scope=request.scope,
            answer_policy=request.answer_policy,
        )
        return await stream_answer_response(
            chunks,
            connection=connection,
            stream_workers=stream_workers,
        )


def _add_stream_and_event_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
    model_errors: dict[int | str, dict[str, object]],
    not_found_errors: dict[int | str, dict[str, object]],
) -> None:
    @router.post(
        "/streams/chunk",
        response_model=StreamChunkResponse,
        operation_id="ingestStreamChunk",
        responses=model_errors,
    )
    def ingest_stream_chunk(request: StreamChunkRequest) -> StreamChunkResponse:
        chunk = StreamChunk(
            stream_id=request.stream_id,
            occurred_at=request.occurred_at,
            occurred_end=request.occurred_end,
            text=request.text,
            media=tuple(item.blob() for item in request.media),
            metadata=request.metadata,
            embedding=None if request.embedding is None else tuple(request.embedding),
        )
        snapshot, sealed = memory.ingest_chunk(chunk)
        return StreamChunkResponse.model_validate({"snapshot": snapshot, "sealed": sealed})

    @router.post(
        "/streams/{stream_id}/flush",
        response_model=FlushStreamResponse,
        operation_id="flushStream",
        responses=model_errors,
    )
    def flush_stream(stream_id: Annotated[str, PathParameter(min_length=1)]) -> FlushStreamResponse:
        sealed = memory.flush_stream(stream_id)
        return FlushStreamResponse.model_validate({"sealed": sealed})

    @router.post(
        "/events/compact",
        response_model=CompactionResponse,
        operation_id="compactEvents",
        responses=model_errors,
    )
    def compact_events(request: CompactEventsRequest) -> CompactionResponse:
        report = memory.compact_events(
            stream_id=request.stream_id,
            episode_gap_seconds=request.episode_gap_seconds,
            min_atomic_per_episode=request.min_atomic_per_episode,
        )
        return CompactionResponse.model_validate(report)

    @router.get(
        "/timeline",
        response_model=TimelineResponse,
        operation_id="browseTimeline",
        responses=standard_errors,
    )
    def browse_timeline(
        start: AwareDatetime | None = None,
        end: AwareDatetime | None = None,
        level: EventLevel | None = None,
        stream_id: Annotated[Identifier | None, Query()] = None,
        include_live: bool = True,
        limit: Annotated[int, Query(ge=1, le=1000)] = 50,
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

    @router.post(
        "/events/search",
        response_model=SearchResponse,
        operation_id="searchEvents",
        responses=model_errors,
    )
    def search_events(request: SearchEventsRequest) -> SearchResponse:
        result = memory.search_events(
            content_input(request.query),
            limit=request.limit,
            level=request.level,
            occurred_from=request.occurred_from,
            occurred_until=request.occurred_until,
            stream_id=request.stream_id,
            include_live=request.include_live,
        )
        return SearchResponse.model_validate(result)

    @router.get(
        "/live-window",
        response_model=LiveWindowResponse,
        operation_id="liveWindow",
        responses=standard_errors,
    )
    def live_window(
        stream_id: Annotated[Identifier | None, Query()] = None,
    ) -> LiveWindowResponse:
        snapshots = memory.live_window(stream_id=stream_id)
        return LiveWindowResponse.model_validate({"snapshots": snapshots})

    @router.post(
        "/events/{event_id}/zoom",
        response_model=ZoomResponse,
        operation_id="zoomInEvent",
        responses=not_found_errors,
    )
    def zoom_in(
        event_id: Annotated[str, PathParameter(min_length=1)], request: ZoomRequest
    ) -> ZoomResponse:
        result = memory.zoom_in(
            event_id,
            start_ms=request.start_ms,
            end_ms=request.end_ms,
            resolution=request.resolution,
            fps=request.fps,
            max_frames=request.max_frames,
        )
        return zoom_response(result)

    @router.post(
        "/operate",
        response_model=OperateResponse,
        operation_id="operate",
        responses=model_errors,
    )
    def operate(request: OperateRequest) -> OperateResponse:
        outcome = memory.operate(
            request.operation,
            evidence_ids=request.evidence_ids,
            query=request.query,
        )
        return OperateResponse.model_validate(outcome)


def _add_retention_and_entity_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
) -> None:
    @router.post(
        "/retention/apply",
        response_model=RetentionResponse,
        operation_id="applyRetention",
        responses=standard_errors,
    )
    def apply_retention(request: RetentionApplyRequest) -> RetentionResponse:
        policy = (
            None
            if all(
                value is None
                for value in (
                    request.max_hot_bytes,
                    request.max_warm_bytes,
                    request.hot_ttl_seconds,
                    request.warm_ttl_seconds,
                )
            )
            else RetentionPolicy(
                max_hot_bytes=request.max_hot_bytes,
                max_warm_bytes=request.max_warm_bytes,
                hot_ttl_seconds=request.hot_ttl_seconds,
                warm_ttl_seconds=request.warm_ttl_seconds,
            )
        )
        now: datetime | None = request.now
        return RetentionResponse.model_validate(memory.apply_retention(policy, now=now))

    @router.put(
        "/entities/{entity_id}",
        response_model=EntityResponse,
        operation_id="upsertEntity",
        responses=standard_errors,
    )
    def upsert_entity(
        entity_id: Annotated[str, PathParameter(min_length=1)], request: EntityUpsertRequest
    ) -> EntityResponse:
        entity = memory.upsert_entity(entity_id, label=request.label, state=request.state)
        return EntityResponse.model_validate(entity)

    @router.get(
        "/entities",
        response_model=EntityListResponse,
        operation_id="listEntities",
        responses=standard_errors,
    )
    def list_entities(
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> EntityListResponse:
        return EntityListResponse.model_validate({"entities": memory.list_entities(limit=limit)})

    @router.get(
        "/entities/{entity_id}",
        response_model=EntityResponse | None,
        operation_id="getEntity",
        responses=standard_errors,
    )
    def get_entity(entity_id: Annotated[str, PathParameter(min_length=1)]) -> EntityResponse | None:
        entity = memory.get_entity(entity_id)
        return None if entity is None else EntityResponse.model_validate(entity)

    @router.delete(
        "/entities/{entity_id}",
        response_model=EntityDeleteResponse,
        operation_id="deleteEntity",
        responses=standard_errors,
    )
    def delete_entity(
        entity_id: Annotated[str, PathParameter(min_length=1)],
    ) -> EntityDeleteResponse:
        return EntityDeleteResponse(deleted=memory.delete_entity(entity_id))


def _content_length(headers: Sequence[tuple[bytes, bytes]]) -> int | None:
    values = [value for key, value in headers if key.lower() == b"content-length"]
    if len(values) != 1:
        return None
    try:
        value = int(values[0])
    except ValueError:
        return None
    return value if value >= 0 else None


def _is_api_path(path: str) -> bool:
    return path == "/v1" or path.startswith("/v1/")


def _request_too_large() -> Response:
    return error_response(
        REASON_STATUS["payload_too_large"],
        "request_too_large",
        f"request body must not exceed {_MAX_REQUEST_BODY_BYTES} bytes",
        reason="payload_too_large",
    )
