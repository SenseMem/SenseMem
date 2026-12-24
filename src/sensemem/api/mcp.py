"""The typed MCP tool surface over one local converged SenseMem Memory boundary."""

from __future__ import annotations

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
    BackfillReportResponse,
    ClaimListResponse,
    ClaimViewValueResponse,
    ContextAskResponse,
    DeleteResponse,
    EntityClusterListResponse,
    EvidenceRetentionResponse,
    MemoryResponse,
    PageResponse,
    PluginExecutionListResponse,
    PluginManifestListResponse,
    RecallHitListResponse,
    SalienceSnapshotResponse,
    SearchResponse,
    StatsResponse,
    claim_view_response,
    plugin_execution_response,
    plugin_manifest_response,
)
from sensemem.capabilities import MemoryCapabilities
from sensemem.exceptions import SenseMemError, StorageError, ValidationError
from sensemem.memory import Memory
from sensemem.plugin_abi import AssociativeQuery, ClaimStatus, RecallTier, json_ready_value
from sensemem.prompts import mcp as prompts
from sensemem.settings import ProgressiveZoomMode
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import AnswerPolicy, MemoryCategory

if TYPE_CHECKING:
    from mcp.server import MCPServer
    from mcp.server.context import CallNext, HandlerResult, ServerMiddleware, ServerRequestContext
    from mcp.types import CallToolResult, ToolAnnotations

LOGGER = logging.getLogger(__name__)
_MCP_TOTAL = "sensemem.transport.server_total_ms"
_Cursor = Annotated[str, StringConstraints(min_length=1)]
_NonNegInt = Annotated[int, Field(strict=True, ge=0)]
_BackfillSteps = Annotated[int, Field(strict=True, ge=1, le=10_000)]
_FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
_UnitFloat = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
_NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_TOOLED_OPERATIONS = frozenset(
    {
        "ask",
        "search",
        "search_context",
        "ask_context",
        "associative_recall",
        "zoom_evidence_span",
    }
)
_WRITTEN_TOOLED_OPERATIONS = frozenset({"apply_evidence_retention", "step_backfill"})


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
    """Expose the converged SenseMem MCP surface without taking ownership of memory."""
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
    _register_recall_tools(server, memory, annotations, write_operations=write_operations)
    _register_read_tools(server, memory, annotations)
    _register_write_tools(server, memory, annotations, enabled=write_operations)
    tool_arguments.update(
        {
            tool.name: frozenset(inspect.signature(tool.fn).parameters)
            for tool in server._tool_manager.list_tools()
        }
    )
    return server


def _build_associative_query(
    *,
    text: str = "",
    mono_from_ns: int | None = None,
    mono_until_ns: int | None = None,
    place: str | None = None,
    trajectory: tuple[str, str] | None = None,
    activity: str | None = None,
    co_present_entities: Sequence[str] = (),
    entity_ids: Sequence[str] = (),
    limit: int = 10,
    max_tier: RecallTier = "L2",
    deadline_ms: float | None = None,
    include_history: bool = False,
    valid_at_ns: int | None = None,
) -> AssociativeQuery:
    return AssociativeQuery(
        text=text,
        mono_from_ns=mono_from_ns,
        mono_until_ns=mono_until_ns,
        place=place,
        trajectory=trajectory,
        activity=activity,
        co_present_entities=frozenset(co_present_entities),
        entity_ids=frozenset(entity_ids),
        limit=limit,
        max_tier=max_tier,
        deadline_ms=deadline_ms,
        include_history=include_history,
        valid_at_ns=valid_at_ns,
    )


def _register_recall_tools(
    server: MCPServer[None],
    memory: Memory,
    annotations: Mapping[str, ToolAnnotations],
    *,
    write_operations: bool = True,
) -> None:
    read_only = annotations["read_only"]
    mutable_annotation = annotations["non_idempotent_write"] if write_operations else read_only

    @server.tool(description=prompts.SEARCH_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def search(
        query: Annotated[Content, Field(description=prompts.QUERY_DESCRIPTION)],
        limit: Annotated[Limit, Field(description=prompts.SEARCH_LIMIT_DESCRIPTION)] = 10,
        memory_type: Annotated[
            MemoryCategory | None, Field(description=prompts.MEMORY_TYPE_FILTER_DESCRIPTION)
        ] = None,
        reference_at: Annotated[
            AwareDatetime | None, Field(description=prompts.REFERENCE_AT_DESCRIPTION)
        ] = None,
        occurred_from: Annotated[
            AwareDatetime | None, Field(description=prompts.OCCURRED_FROM_DESCRIPTION)
        ] = None,
        occurred_until: Annotated[
            AwareDatetime | None, Field(description=prompts.OCCURRED_UNTIL_DESCRIPTION)
        ] = None,
        scope: Annotated[
            RetrievalScope | None, Field(description=prompts.SCOPE_DESCRIPTION)
        ] = None,
        explain: Annotated[
            bool, Field(strict=True, description=prompts.EXPLAIN_DESCRIPTION)
        ] = False,
        max_tier: Annotated[
            RecallTier, Field(description="Highest recall tier to run (L0, L1, L2, or L3).")
        ] = "L2",
        deadline_ms: Annotated[
            float | None,
            Field(gt=0.0, allow_inf_nan=False, description="Anytime latency budget in ms."),
        ] = None,
    ) -> SearchResponse:
        result = memory.search(
            content_input(query),
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            scope=scope,
            explain=explain,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
        )
        return SearchResponse.model_validate(result)

    @server.tool(description=prompts.SEARCH_CONTEXT_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def search_context(
        text: Annotated[str, Field(description=prompts.CONTEXT_TEXT_DESCRIPTION)] = "",
        mono_from_ns: Annotated[
            _NonNegInt | None, Field(description=prompts.CONTEXT_MONO_FROM_DESCRIPTION)
        ] = None,
        mono_until_ns: Annotated[
            _NonNegInt | None, Field(description=prompts.CONTEXT_MONO_UNTIL_DESCRIPTION)
        ] = None,
        place: Annotated[
            Identifier | None, Field(description=prompts.CONTEXT_PLACE_DESCRIPTION)
        ] = None,
        trajectory: Annotated[
            tuple[Identifier, Identifier] | None,
            Field(description=prompts.CONTEXT_TRAJECTORY_DESCRIPTION),
        ] = None,
        activity: Annotated[
            Identifier | None, Field(description=prompts.CONTEXT_ACTIVITY_DESCRIPTION)
        ] = None,
        co_present_entities: Annotated[
            tuple[Identifier, ...], Field(description=prompts.CONTEXT_CO_PRESENT_DESCRIPTION)
        ] = (),
        entity_ids: Annotated[
            tuple[Identifier, ...], Field(description=prompts.CONTEXT_ENTITY_IDS_DESCRIPTION)
        ] = (),
        limit: Annotated[Limit, Field(description=prompts.SEARCH_LIMIT_DESCRIPTION)] = 10,
        read_policy_id: Annotated[
            Identifier | None, Field(description=prompts.READ_POLICY_ID_DESCRIPTION)
        ] = None,
        max_tier: Annotated[
            RecallTier, Field(description="Highest recall tier to run (L0, L1, L2, or L3).")
        ] = "L2",
        deadline_ms: Annotated[
            float | None,
            Field(gt=0.0, allow_inf_nan=False, description="Anytime latency budget in ms."),
        ] = None,
        include_history: Annotated[
            bool, Field(strict=True, description="Include historical/non-active claims.")
        ] = False,
        valid_at_ns: Annotated[
            _NonNegInt | None,
            Field(description="Evaluate claim validity at this monotonic timestamp (ns)."),
        ] = None,
    ) -> RecallHitListResponse:
        query = _build_associative_query(
            text=text,
            mono_from_ns=mono_from_ns,
            mono_until_ns=mono_until_ns,
            place=place,
            trajectory=trajectory,
            activity=activity,
            co_present_entities=co_present_entities,
            entity_ids=entity_ids,
            limit=limit,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
            include_history=include_history,
            valid_at_ns=valid_at_ns,
        )
        hits = memory.search_context(query, read_policy_id=read_policy_id)
        return RecallHitListResponse.model_validate({"hits": hits})

    @server.tool(description=prompts.ASSOCIATIVE_RECALL_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def associative_recall(
        text: Annotated[str, Field(description=prompts.CONTEXT_TEXT_DESCRIPTION)] = "",
        mono_from_ns: Annotated[
            _NonNegInt | None, Field(description=prompts.CONTEXT_MONO_FROM_DESCRIPTION)
        ] = None,
        mono_until_ns: Annotated[
            _NonNegInt | None, Field(description=prompts.CONTEXT_MONO_UNTIL_DESCRIPTION)
        ] = None,
        place: Annotated[
            Identifier | None, Field(description=prompts.CONTEXT_PLACE_DESCRIPTION)
        ] = None,
        trajectory: Annotated[
            tuple[Identifier, Identifier] | None,
            Field(description=prompts.CONTEXT_TRAJECTORY_DESCRIPTION),
        ] = None,
        activity: Annotated[
            Identifier | None, Field(description=prompts.CONTEXT_ACTIVITY_DESCRIPTION)
        ] = None,
        co_present_entities: Annotated[
            tuple[Identifier, ...], Field(description=prompts.CONTEXT_CO_PRESENT_DESCRIPTION)
        ] = (),
        entity_ids: Annotated[
            tuple[Identifier, ...], Field(description=prompts.CONTEXT_ENTITY_IDS_DESCRIPTION)
        ] = (),
        limit: Annotated[Limit, Field(description=prompts.SEARCH_LIMIT_DESCRIPTION)] = 10,
        max_tier: Annotated[
            RecallTier, Field(description="Highest recall tier to run (L0, L1, L2, or L3).")
        ] = "L2",
        deadline_ms: Annotated[
            float | None,
            Field(gt=0.0, allow_inf_nan=False, description="Anytime latency budget in ms."),
        ] = None,
        include_history: Annotated[
            bool, Field(strict=True, description="Include historical/non-active claims.")
        ] = False,
        valid_at_ns: Annotated[
            _NonNegInt | None,
            Field(description="Evaluate claim validity at this monotonic timestamp (ns)."),
        ] = None,
    ) -> RecallHitListResponse:
        query = _build_associative_query(
            text=text,
            mono_from_ns=mono_from_ns,
            mono_until_ns=mono_until_ns,
            place=place,
            trajectory=trajectory,
            activity=activity,
            co_present_entities=co_present_entities,
            entity_ids=entity_ids,
            limit=limit,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
            include_history=include_history,
            valid_at_ns=valid_at_ns,
        )
        hits = memory.associative_recall(query)
        return RecallHitListResponse.model_validate({"hits": hits})

    @server.tool(description=prompts.ASK_MEMORY_DESCRIPTION, annotations=mutable_annotation)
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
        progressive_zoom: Annotated[
            ProgressiveZoomMode | None, Field(description=prompts.PROGRESSIVE_ZOOM_DESCRIPTION)
        ] = None,
        writeback: Annotated[
            bool | None, Field(strict=True, description="Whether to write back grounded answers.")
        ] = None,
        max_tier: Annotated[
            RecallTier, Field(description="Highest recall tier to run (L0, L1, L2, or L3).")
        ] = "L2",
        deadline_ms: Annotated[
            float | None,
            Field(gt=0.0, allow_inf_nan=False, description="Anytime latency budget in ms."),
        ] = None,
    ) -> AnswerResponse:
        effective_writeback = False if not write_operations else writeback
        result = memory.ask(
            content_input(question),
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
            progressive_zoom=progressive_zoom,
            writeback=effective_writeback,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
        )
        return AnswerResponse.model_validate(result)

    @server.tool(description=prompts.ASK_CONTEXT_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def ask_context(
        question: Annotated[_NonEmptyText, Field(description=prompts.CONTEXT_QUESTION_DESCRIPTION)],
        limit: Annotated[Limit, Field(description=prompts.ASK_MEMORY_LIMIT_DESCRIPTION)] = 5,
        mono_from_ns: Annotated[
            _NonNegInt | None, Field(description=prompts.CONTEXT_MONO_FROM_DESCRIPTION)
        ] = None,
        mono_until_ns: Annotated[
            _NonNegInt | None, Field(description=prompts.CONTEXT_MONO_UNTIL_DESCRIPTION)
        ] = None,
        place: Annotated[
            Identifier | None, Field(description=prompts.CONTEXT_PLACE_DESCRIPTION)
        ] = None,
        trajectory: Annotated[
            tuple[Identifier, Identifier] | None,
            Field(description=prompts.CONTEXT_TRAJECTORY_DESCRIPTION),
        ] = None,
        activity: Annotated[
            Identifier | None, Field(description=prompts.CONTEXT_ACTIVITY_DESCRIPTION)
        ] = None,
        co_present_entities: Annotated[
            tuple[Identifier, ...], Field(description=prompts.CONTEXT_CO_PRESENT_DESCRIPTION)
        ] = (),
        entity_ids: Annotated[
            tuple[Identifier, ...], Field(description=prompts.CONTEXT_ENTITY_IDS_DESCRIPTION)
        ] = (),
        read_policy_id: Annotated[
            Identifier | None, Field(description=prompts.READ_POLICY_ID_DESCRIPTION)
        ] = None,
        max_tier: Annotated[
            RecallTier, Field(description="Highest recall tier to run (L0, L1, L2, or L3).")
        ] = "L2",
        deadline_ms: Annotated[
            float | None,
            Field(gt=0.0, allow_inf_nan=False, description="Anytime latency budget in ms."),
        ] = None,
        include_history: Annotated[
            bool, Field(strict=True, description="Include historical/non-active claims.")
        ] = False,
        valid_at_ns: Annotated[
            _NonNegInt | None,
            Field(description="Evaluate claim validity at this monotonic timestamp (ns)."),
        ] = None,
    ) -> ContextAskResponse:
        query = (
            _build_associative_query(
                text=question,
                mono_from_ns=mono_from_ns,
                mono_until_ns=mono_until_ns,
                place=place,
                trajectory=trajectory,
                activity=activity,
                co_present_entities=co_present_entities,
                entity_ids=entity_ids,
                limit=limit,
                max_tier=max_tier,
                deadline_ms=deadline_ms,
                include_history=include_history,
                valid_at_ns=valid_at_ns,
            )
            if (
                mono_from_ns is not None
                or mono_until_ns is not None
                or place is not None
                or trajectory is not None
                or activity is not None
                or co_present_entities
                or entity_ids
                or limit != 5
                or max_tier != "L2"
                or deadline_ms is not None
                or include_history
                or valid_at_ns is not None
            )
            else None
        )
        result = memory.ask_context(question, query=query, read_policy_id=read_policy_id)
        return ContextAskResponse.model_validate(result)

    @server.tool(description=prompts.ZOOM_EVIDENCE_SPAN_DESCRIPTION, annotations=mutable_annotation)
    @_stable_errors
    def zoom_evidence_span(
        span_id: Annotated[Identifier, Field(description=prompts.SPAN_ID_DESCRIPTION)],
        plugin_ids: Annotated[
            tuple[Identifier, ...] | None, Field(description=prompts.PLUGIN_IDS_DESCRIPTION)
        ] = None,
    ) -> PluginExecutionListResponse:
        if not write_operations:
            raise ValidationError(
                "zoom_evidence_span requires write_operations=True because executing "
                "lazy_read_time plugins and recording access salience mutates durable state",
                reason="input_invalid",
                stage="mcp.read_only",
            )
        results = memory.zoom_evidence_span(span_id, plugin_ids=plugin_ids)
        return PluginExecutionListResponse(
            results=tuple(plugin_execution_response(res) for res in results)
        )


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

    @server.tool(description=prompts.QUERY_CLAIMS_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def query_claims(
        kind: Annotated[
            Identifier | None, Field(description=prompts.CLAIM_KIND_DESCRIPTION)
        ] = None,
        subject_id: Annotated[
            Identifier | None, Field(description=prompts.CLAIM_SUBJECT_ID_DESCRIPTION)
        ] = None,
        plugin_id: Annotated[
            Identifier | None, Field(description=prompts.CLAIM_PLUGIN_ID_DESCRIPTION)
        ] = None,
        status: Annotated[
            ClaimStatus | None, Field(description=prompts.CLAIM_STATUS_DESCRIPTION)
        ] = None,
        span_id: Annotated[
            Identifier | None, Field(description="Filter claims referencing this EventSpan ID.")
        ] = None,
        since_epoch: Annotated[
            _NonNegInt | None, Field(description="Return claims with epoch >= since_epoch.")
        ] = None,
    ) -> ClaimListResponse:
        claims = memory.query_claims(
            kind=kind,
            subject_id=subject_id,
            plugin_id=plugin_id,
            status=status,
            span_id=span_id,
            since_epoch=since_epoch,
        )
        return ClaimListResponse(claims=tuple(claim_view_response(claim) for claim in claims))

    @server.tool(description=prompts.CLAIM_VIEW_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def claim_view(
        subject_id: Annotated[Identifier, Field(description=prompts.CLAIM_SUBJECT_ID_DESCRIPTION)],
        predicate: Annotated[Identifier, Field(description=prompts.CLAIM_PREDICATE_DESCRIPTION)],
    ) -> ClaimViewValueResponse:
        value = memory.claim_view(subject_id, predicate)
        return ClaimViewValueResponse(
            subject_id=subject_id,
            predicate=predicate,
            value=cast("JsonValue | None", json_ready_value(value)),
        )

    @server.tool(description=prompts.ENTITY_CLUSTERS_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def entity_clusters() -> EntityClusterListResponse:
        clusters = memory.entity_clusters()
        return EntityClusterListResponse(
            clusters=tuple(
                cast("dict[str, JsonValue]", json_ready_value(cluster)) for cluster in clusters
            )
        )

    @server.tool(description=prompts.LIST_PLUGINS_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def list_plugins() -> PluginManifestListResponse:
        return PluginManifestListResponse(
            plugins=tuple(plugin_manifest_response(m) for m in memory.list_plugins())
        )

    @server.tool(description=prompts.STATS_DESCRIPTION, annotations=read_only)
    @_stable_errors
    def stats() -> StatsResponse:
        return StatsResponse.model_validate(memory.stats())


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
    non_idempotent = annotations["non_idempotent_write"]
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

    @server.tool(description=prompts.CAPTURE_DESCRIPTION, annotations=idempotent)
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
        record = memory.add(
            content_input(content),
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=metadata,
            memory_type=memory_type,
            context=context,
            defer=True,
        )
        return MemoryResponse.model_validate(record)

    @server.tool(description=prompts.DELETE_MEMORY_DESCRIPTION, annotations=delete)
    @_stable_errors
    def delete_memory(
        memory_id: Annotated[Identifier, Field(description=prompts.MEMORY_ID_DESCRIPTION)],
    ) -> DeleteResponse:
        return DeleteResponse(deleted=memory.delete(memory_id))

    @server.tool(description=prompts.STEP_BACKFILL_DESCRIPTION, annotations=non_idempotent)
    @_stable_errors
    def step_backfill(
        max_steps: Annotated[
            _BackfillSteps, Field(description=prompts.BACKFILL_MAX_STEPS_DESCRIPTION)
        ] = 10,
        respect_budget: Annotated[
            bool, Field(strict=True, description=prompts.BACKFILL_RESPECT_BUDGET_DESCRIPTION)
        ] = True,
    ) -> BackfillReportResponse:
        return BackfillReportResponse.model_validate(
            memory.step_backfill(max_steps=max_steps, respect_budget=respect_budget)
        )

    @server.tool(description=prompts.APPLY_EVIDENCE_RETENTION_DESCRIPTION, annotations=idempotent)
    @_stable_errors
    def apply_evidence_retention(
        budget_bytes: Annotated[
            _NonNegInt, Field(description=prompts.RETENTION_BUDGET_BYTES_DESCRIPTION)
        ],
    ) -> EvidenceRetentionResponse:
        return EvidenceRetentionResponse.model_validate(
            memory.apply_evidence_retention(budget_bytes)
        )

    @server.tool(description=prompts.BOOST_SPAN_SALIENCE_DESCRIPTION, annotations=non_idempotent)
    @_stable_errors
    def boost_span_salience(
        span_id: Annotated[Identifier, Field(description=prompts.SPAN_ID_DESCRIPTION)],
        delta: Annotated[_FiniteFloat, Field(description=prompts.SALIENCE_DELTA_DESCRIPTION)],
        related_span_ids: Annotated[
            tuple[Identifier, ...],
            Field(description=prompts.SALIENCE_RELATED_SPANS_DESCRIPTION),
        ] = (),
        decay: Annotated[_UnitFloat, Field(description=prompts.SALIENCE_DECAY_DESCRIPTION)] = 0.5,
    ) -> SalienceSnapshotResponse:
        return SalienceSnapshotResponse.model_validate(
            memory.boost_span_salience(
                span_id,
                delta,
                related_span_ids=related_span_ids,
                decay=decay,
            )
        )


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


def _error_json(error: Exception) -> str:
    return json.dumps(_tool_error(error).model_dump(mode="json"), separators=(",", ":"))


def _tool_error(error: Exception) -> ErrorEnvelope:
    return exception_envelope(
        error,
        redact_private_subject=True,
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
