"""Thin synchronous FastAPI adapter for one local Memory instance."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from importlib.metadata import version
from time import monotonic, perf_counter_ns
from typing import TYPE_CHECKING, Annotated, cast

from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode, Tracer
from pydantic import JsonValue

from sensemem._capacity import Capacity
from sensemem.api.content import content_input
from sensemem.api.errors import (
    REASON_STATUS,
    error_response,
    error_responses,
    exception_response,
    register_error_handlers,
)
from sensemem.api.responses import (
    AnswerResponse,
    BackfillReportResponse,
    BreakerSnapshotResponse,
    ChannelSliceMapResponse,
    ClaimListResponse,
    ClaimViewValueResponse,
    ClockReportMapResponse,
    ClockReportResponse,
    ContextAskResponse,
    DeleteResponse,
    EntityClusterListResponse,
    EventSpanResponse,
    EvidenceFlushResponse,
    EvidenceRetentionResponse,
    HealthResponse,
    MemoryListResponse,
    MemoryResponse,
    PageResponse,
    PluginBreakerResponse,
    PluginExecutionListResponse,
    PluginExecutionResponse,
    PluginManifestListResponse,
    RecallHitListResponse,
    ReindexResponse,
    RevocationReportResponse,
    SalienceSnapshotResponse,
    SearchResponse,
    StatsResponse,
    StatusResponse,
    _capabilities_response,
    channel_slice_response,
    claim_view_response,
    evidence_flush_response,
    plugin_execution_response,
    plugin_manifest_response,
)
from sensemem.api.schemas import (
    AnswerRequest,
    AssociativeQueryRequest,
    BackfillStepRequest,
    BoostSalienceRequest,
    ContextAskRequest,
    ContextCompileRequest,
    ContextSearchRequest,
    CounterEvidenceRequest,
    EvidenceRetentionRequest,
    FlushEvidenceRequest,
    LoadWindowRequest,
    MemoryBatchCreate,
    MemoryCaptureCreate,
    MemoryCreate,
    QueryRequest,
    RevokePluginRequest,
    RunPluginOnSpanRequest,
    SealSpanRequest,
    StreamFrameRequest,
    ZoomSpanRequest,
)
from sensemem.exceptions import StorageError
from sensemem.memory import Memory
from sensemem.plugin_abi import ClaimStatus, json_ready_value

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
        "search",
        "search_context",
        "ask_context",
        "associative_recall",
        "apply_evidence_retention",
        "step_backfill",
        "zoom_evidence_span",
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
    """Create an unauthenticated SenseMem REST API over one caller-owned Memory."""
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

    _add_stats_and_maintenance_routes(router, memory, standard_errors=standard_errors)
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
    _add_evidence_axis_routes(
        router,
        memory,
        standard_errors=standard_errors,
        model_errors=model_errors,
    )
    _add_claim_and_recall_routes(
        router,
        memory,
        standard_errors=standard_errors,
        model_errors=model_errors,
    )
    _add_plugin_routes(
        router,
        memory,
        standard_errors=standard_errors,
        model_errors=model_errors,
    )
    return router


def _add_stats_and_maintenance_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
) -> None:
    @router.get(
        "/stats",
        response_model=StatsResponse,
        operation_id="getStats",
        responses=standard_errors,
    )
    def get_stats() -> StatsResponse:
        return StatsResponse.model_validate(memory.stats())

    @router.post(
        "/reindex",
        response_model=ReindexResponse,
        operation_id="reindexMemories",
        responses=standard_errors,
    )
    def reindex_memories() -> ReindexResponse:
        return ReindexResponse(memories=memory.reindex())

    @router.post(
        "/optimize",
        response_model=StatusResponse,
        operation_id="optimizeMemory",
        responses=standard_errors,
    )
    def optimize_memory() -> StatusResponse:
        memory.optimize()
        return StatusResponse(ok=True)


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
            defer=request.defer,
        )
        return MemoryResponse.model_validate(record)

    @router.post(
        "/memories/batch",
        response_model=MemoryListResponse,
        status_code=status.HTTP_201_CREATED,
        operation_id="createMemories",
        responses=model_errors,
    )
    def create_memories(request: MemoryBatchCreate) -> MemoryListResponse:
        records = memory.add_many(
            tuple(content_input(item.content) for item in request.items),
            occurred_at=[item.occurred_at for item in request.items],
            occurred_end=[item.occurred_end for item in request.items],
            metadata=[item.metadata for item in request.items],
            memory_type=request.memory_type,
            context=[item.context for item in request.items],
            defer=request.defer,
        )
        return MemoryListResponse(
            memories=tuple(MemoryResponse.model_validate(record) for record in records)
        )

    @router.post(
        "/memories/capture",
        response_model=MemoryResponse,
        status_code=status.HTTP_201_CREATED,
        operation_id="captureMemory",
        responses=model_errors,
    )
    def capture_memory(request: MemoryCaptureCreate) -> MemoryResponse:
        record = memory.add(
            content_input(request.content),
            occurred_at=request.occurred_at,
            occurred_end=request.occurred_end,
            metadata=request.metadata,
            memory_type=request.memory_type,
            context=request.context,
            defer=request.defer,
        )
        return MemoryResponse.model_validate(record)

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
            max_tier=request.max_tier,
            deadline_ms=request.deadline_ms,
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
                writeback=request.writeback,
                progressive_zoom=request.progressive_zoom,
                max_tier=request.max_tier,
                deadline_ms=request.deadline_ms,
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
            writeback=request.writeback,
            progressive_zoom=request.progressive_zoom,
            max_tier=request.max_tier,
            deadline_ms=request.deadline_ms,
        )
        return await stream_answer_response(
            chunks,
            connection=connection,
            stream_workers=stream_workers,
        )


def _add_evidence_axis_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
    model_errors: dict[int | str, dict[str, object]],
) -> None:
    @router.post(
        "/streams/frames",
        response_model=StatusResponse,
        operation_id="ingestStreamFrame",
        responses=standard_errors,
    )
    def ingest_stream_frame(request: StreamFrameRequest) -> StatusResponse:
        memory.ingest_frame(request.to_frame(), auto_seal=request.auto_seal)
        return StatusResponse(ok=True)

    @router.post(
        "/streams/flush",
        response_model=EvidenceFlushResponse,
        operation_id="flushEvidence",
        responses=standard_errors,
    )
    def flush_evidence(request: FlushEvidenceRequest) -> EvidenceFlushResponse:
        return evidence_flush_response(
            memory.flush_evidence(request.stream_id, before_mono_ns=request.before_mono_ns)
        )

    @router.get(
        "/streams/clocks",
        response_model=ClockReportMapResponse,
        operation_id="evidenceClockReport",
        responses=standard_errors,
    )
    def evidence_clock_report() -> ClockReportMapResponse:
        reports = memory.evidence_clock_report()
        return ClockReportMapResponse(
            clocks={
                stream_id: ClockReportResponse.model_validate(report)
                for stream_id, report in reports.items()
            }
        )

    @router.post(
        "/streams/{stream_id}/window",
        response_model=ChannelSliceMapResponse,
        operation_id="loadEvidenceWindow",
        responses=standard_errors,
    )
    def load_evidence_window(
        stream_id: Annotated[str, PathParameter(min_length=1)],
        request: LoadWindowRequest,
    ) -> ChannelSliceMapResponse:
        slices = memory.load_evidence_window(
            stream_id,
            request.mono_start_ns,
            request.mono_end_ns,
            channels=request.channels,
        )
        return ChannelSliceMapResponse(
            slices={cid: channel_slice_response(sl) for cid, sl in slices.items()}
        )

    @router.post(
        "/spans/seal",
        response_model=EventSpanResponse,
        operation_id="sealEvidenceSpan",
        responses=model_errors,
    )
    def seal_evidence_span(request: SealSpanRequest) -> EventSpanResponse:
        span = memory.seal_evidence_span(
            request.stream_id,
            request.mono_start_ns,
            request.mono_end_ns,
            span_id=request.span_id,
            initial_surprise=request.initial_surprise,
            run_plugins=request.run_plugins,
        )
        return EventSpanResponse.model_validate(span)

    @router.post(
        "/spans/{span_id}/zoom",
        response_model=PluginExecutionListResponse,
        operation_id="zoomEvidenceSpan",
        responses=model_errors,
    )
    def zoom_evidence_span(
        span_id: Annotated[str, PathParameter(min_length=1)],
        request: ZoomSpanRequest,
    ) -> PluginExecutionListResponse:
        results = memory.zoom_evidence_span(span_id, plugin_ids=request.plugin_ids)
        return PluginExecutionListResponse(
            results=tuple(plugin_execution_response(res) for res in results)
        )

    @router.post(
        "/spans/{span_id}/salience",
        response_model=SalienceSnapshotResponse,
        operation_id="boostSpanSalience",
        responses=standard_errors,
    )
    def boost_span_salience(
        span_id: Annotated[str, PathParameter(min_length=1)],
        request: BoostSalienceRequest,
    ) -> SalienceSnapshotResponse:
        snapshot = memory.boost_span_salience(
            span_id,
            request.delta,
            related_span_ids=request.related_span_ids,
            decay=request.decay,
        )
        return SalienceSnapshotResponse.model_validate(snapshot)

    @router.post(
        "/retention/apply",
        response_model=EvidenceRetentionResponse,
        operation_id="applyEvidenceRetention",
        responses=standard_errors,
    )
    def apply_evidence_retention(request: EvidenceRetentionRequest) -> EvidenceRetentionResponse:
        outcome = memory.apply_evidence_retention(
            request.budget_bytes,
            span_sizes=request.span_sizes,
        )
        return EvidenceRetentionResponse.model_validate(outcome)

    @router.post(
        "/backfill/step",
        response_model=BackfillReportResponse,
        operation_id="stepBackfill",
        responses=model_errors,
    )
    def step_backfill(request: BackfillStepRequest) -> BackfillReportResponse:
        report = memory.step_backfill(
            max_steps=request.max_steps,
            respect_budget=request.respect_budget,
        )
        return BackfillReportResponse.model_validate(report)


def _add_claim_and_recall_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
    model_errors: dict[int | str, dict[str, object]],
) -> None:
    @router.get(
        "/claims",
        response_model=ClaimListResponse,
        operation_id="queryClaims",
        responses=standard_errors,
    )
    def query_claims(
        kind: Annotated[str | None, Query(min_length=1)] = None,
        subject_id: Annotated[str | None, Query(min_length=1)] = None,
        plugin_id: Annotated[str | None, Query(min_length=1)] = None,
        status: ClaimStatus | None = None,
        span_id: Annotated[str | None, Query(min_length=1)] = None,
        since_epoch: Annotated[int | None, Query(ge=0)] = None,
    ) -> ClaimListResponse:
        claims = memory.query_claims(
            kind=kind,
            subject_id=subject_id,
            plugin_id=plugin_id,
            status=status,
            span_id=span_id,
            since_epoch=since_epoch,
        )
        return ClaimListResponse(claims=tuple(claim_view_response(c) for c in claims))

    @router.get(
        "/claims/view",
        response_model=ClaimViewValueResponse,
        operation_id="claimView",
        responses=standard_errors,
    )
    def claim_view(
        subject_id: Annotated[str, Query(min_length=1)],
        predicate: Annotated[str, Query(min_length=1)],
    ) -> ClaimViewValueResponse:
        value = memory.claim_view(subject_id, predicate)
        return ClaimViewValueResponse(
            subject_id=subject_id,
            predicate=predicate,
            value=cast("JsonValue | None", json_ready_value(value)),
        )

    @router.post(
        "/claims/counter-evidence",
        response_model=RevocationReportResponse,
        operation_id="injectCounterEvidence",
        responses=standard_errors,
    )
    def inject_counter_evidence(request: CounterEvidenceRequest) -> RevocationReportResponse:
        report = memory.inject_counter_evidence(
            request.source_id,
            request.target_claim_ids,
            tuple(draft.to_draft() for draft in request.replacement_drafts),
            reason=request.reason,
        )
        return RevocationReportResponse.model_validate(report)

    @router.get(
        "/entities/clusters",
        response_model=EntityClusterListResponse,
        operation_id="entityClusters",
        responses=standard_errors,
    )
    def entity_clusters() -> EntityClusterListResponse:
        clusters = memory.entity_clusters()
        return EntityClusterListResponse(
            clusters=tuple(
                cast("dict[str, JsonValue]", json_ready_value(cluster)) for cluster in clusters
            )
        )

    @router.post(
        "/recall/associative",
        response_model=RecallHitListResponse,
        operation_id="associativeRecall",
        responses=standard_errors,
    )
    def associative_recall(request: AssociativeQueryRequest) -> RecallHitListResponse:
        hits = memory.associative_recall(request.to_query())
        return RecallHitListResponse.model_validate({"hits": hits})

    @router.post(
        "/context/search",
        response_model=RecallHitListResponse,
        operation_id="searchContext",
        responses=model_errors,
    )
    def search_context(request: ContextSearchRequest) -> RecallHitListResponse:
        hits = memory.search_context(
            request.query.to_query(),
            query_embedding=request.query_embedding,
            read_policy_id=request.read_policy_id,
        )
        return RecallHitListResponse.model_validate({"hits": hits})

    @router.post(
        "/context/ask",
        response_model=ContextAskResponse,
        operation_id="askContext",
        responses=model_errors,
    )
    def ask_context(request: ContextAskRequest) -> ContextAskResponse:
        result = memory.ask_context(
            request.question,
            query=None if request.query is None else request.query.to_query(),
            query_embedding=request.query_embedding,
            read_policy_id=request.read_policy_id,
        )
        return ContextAskResponse.model_validate(result)

    @router.post(
        "/context/compile",
        operation_id="compileContext",
        responses=model_errors,
    )
    def compile_context(request: ContextCompileRequest) -> dict[str, object]:
        from dataclasses import asdict

        from sensemem.kernel.context_ir import ConsumerCapabilities
        from sensemem.serving import compile_to_cascade_prompt

        consumer = ConsumerCapabilities(
            accepted_media_types=frozenset(request.accepted_media_types),
            max_tokens=request.max_tokens,
            max_media_items=request.max_media_items,
            max_video_items=request.max_video_items,
            max_audio_items=request.max_audio_items,
            ordering_profile=request.ordering_profile,
        )
        compiled = memory.compile_context(
            request.query,
            limit=request.limit,
            consumer=consumer,
            max_tier=request.max_tier,
            deadline_ms=request.deadline_ms,
        )
        if request.render_format == "cascade_text":
            return {
                "query": compiled.query,
                "prompt": compile_to_cascade_prompt(compiled),
                "total_estimated_tokens": compiled.total_estimated_tokens,
                "native_media_ratio": compiled.native_media_ratio,
                "average_loss_rank": compiled.average_loss_rank,
                "stopped_at_tier": compiled.stopped_at_tier,
                "metacognitive_state": compiled.metacognitive_state,
            }
        return asdict(compiled)


def _add_plugin_routes(
    router: APIRouter,
    memory: Memory,
    *,
    standard_errors: dict[int | str, dict[str, object]],
    model_errors: dict[int | str, dict[str, object]],
) -> None:
    @router.get(
        "/plugins",
        response_model=PluginManifestListResponse,
        operation_id="listPlugins",
        responses=standard_errors,
    )
    def list_plugins() -> PluginManifestListResponse:
        return PluginManifestListResponse(
            plugins=tuple(plugin_manifest_response(m) for m in memory.list_plugins())
        )

    @router.get(
        "/plugins/{plugin_id}/breaker",
        response_model=PluginBreakerResponse,
        operation_id="pluginBreaker",
        responses=standard_errors,
    )
    def plugin_breaker(
        plugin_id: Annotated[str, PathParameter(min_length=1)],
    ) -> PluginBreakerResponse:
        snap = memory.plugin_breaker(plugin_id)
        return PluginBreakerResponse(
            breaker=None if snap is None else BreakerSnapshotResponse.model_validate(snap)
        )

    @router.post(
        "/plugins/{plugin_id}/spans/{span_id}/run",
        response_model=PluginExecutionResponse,
        operation_id="runPluginOnSpan",
        responses=model_errors,
    )
    def run_plugin_on_span(
        plugin_id: Annotated[str, PathParameter(min_length=1)],
        span_id: Annotated[str, PathParameter(min_length=1)],
        request: RunPluginOnSpanRequest,
    ) -> PluginExecutionResponse:
        result = memory.run_plugin_on_span(
            plugin_id,
            span_id,
            tier=request.tier,
            env_bucket=request.env_bucket,
        )
        return plugin_execution_response(result)

    @router.post(
        "/plugins/{plugin_id}/revoke",
        response_model=RevocationReportResponse,
        operation_id="revokePluginClaims",
        responses=standard_errors,
    )
    def revoke_plugin_claims(
        plugin_id: Annotated[str, PathParameter(min_length=1)],
        request: RevokePluginRequest,
    ) -> RevocationReportResponse:
        report = memory.revoke_plugin_claims(
            plugin_id,
            plugin_version=request.plugin_version,
            reason=request.reason,
        )
        return RevocationReportResponse.model_validate(report)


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
