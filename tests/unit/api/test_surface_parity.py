"""Mechanical parity checks between the Python SDK, REST, and MCP surfaces.

AGENTS.md requires every surface that shares an operation to preserve the same
IDs, field meanings, pagination, idempotency, defaults, and error semantics. Everything here is
derived from the code so a drifting default, field, or error code fails instead of rotting.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import cast, get_args, get_type_hints

import pytest
from fastapi import status
from fastapi.routing import APIRoute, iter_route_contexts
from pydantic import BaseModel

import sensemem
from sensemem import Memory, cli
from sensemem._capacity import Capacity
from sensemem.api import app as rest
from sensemem.api import errors, responses, schemas
from sensemem.api import mcp as mcp_adapter
from sensemem.api.errors import ErrorEnvelope, exception_response
from sensemem.capabilities import MemoryCapabilities
from sensemem.content import AssetRef
from sensemem.exceptions import (
    RETRYABLE_REASONS,
    IndexUnavailableError,
    MemoryNotFoundError,
    ModelError,
    ModelOutputTruncatedError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.kernel.contracts import declared_capabilities
from sensemem.plugin_abi import (
    BackfillReport,
    BreakerSnapshot,
    ClaimDraft,
    ClaimView,
    ClockReport,
    EventSpan,
    EvidenceFlushReport,
    PluginDerivedView,
    PluginExecutionResult,
    PluginManifest,
    PluginOutput,
    RecallHit,
    ReduceStats,
    RetentionOutcome,
    RevocationReport,
    SalienceSnapshot,
)
from sensemem.records import MemoryRecord, Page, SearchHit
from sensemem.types import Modality

# Mapping from each exposed SDK operation to (REST operation_id, MCP tool name).
SHARED_OPERATIONS: dict[str, tuple[str | None, str | None]] = {
    "add": ("createMemory", "remember"),
    "add_many": ("createMemories", None),
    "search": ("searchMemories", "search"),
    "ask": ("askMemory", "ask"),
    "ask_stream": ("askStream", None),
    "get": ("getMemory", "get_memory"),
    "read_asset": ("readAsset", None),
    "list": ("listMemories", "list_memories"),
    "delete": ("deleteMemory", "delete_memory"),
    "stats": ("getStats", "stats"),
    "reindex": ("reindexMemories", None),
    "optimize": ("optimizeMemory", None),
    "ingest_frame": ("ingestStreamFrame", None),
    "flush_evidence": ("flushEvidence", None),
    "evidence_clock_report": ("evidenceClockReport", None),
    "load_evidence_window": ("loadEvidenceWindow", None),
    "seal_evidence_span": ("sealEvidenceSpan", None),
    "zoom_evidence_span": ("zoomEvidenceSpan", "zoom_evidence_span"),
    "boost_span_salience": ("boostSpanSalience", "boost_span_salience"),
    "apply_evidence_retention": ("applyEvidenceRetention", "apply_evidence_retention"),
    "step_backfill": ("stepBackfill", "step_backfill"),
    "query_claims": ("queryClaims", "query_claims"),
    "claim_view": ("claimView", "claim_view"),
    "inject_counter_evidence": ("injectCounterEvidence", None),
    "revoke_plugin_claims": ("revokePluginClaims", None),
    "entity_clusters": ("entityClusters", "entity_clusters"),
    "associative_recall": ("associativeRecall", "associative_recall"),
    "search_context": ("searchContext", "search_context"),
    "ask_context": ("askContext", "ask_context"),
    "compile_context": ("compileContext", None),
    "list_plugins": ("listPlugins", "list_plugins"),
    "plugin_breaker": ("pluginBreaker", None),
    "run_plugin_on_span": ("runPluginOnSpan", None),
}
REST_TRANSPORT_ROUTES: frozenset[str] = frozenset({"captureMemory"})
MCP_TRANSPORT_TOOLS: frozenset[str] = frozenset({"capture"})
# Operations no transport exposes, each with the reason.
UNEXPOSED_OPERATIONS: dict[str, str] = {
    "active_policy": "Returns an in-process PolicyPlugin instance outside network serialization",
    "append_claims": "Direct claim drafting is an in-process kernel helper; plugins emit claims via ClaimGraph",
    "backpressure_stats": "Stream backpressure counters reflect host-local EvidenceAxis queues",
    "claim_views_for_key": "Internal key-level ClaimView history lookup; use query_claims over transports",
    "configure_channel_backpressure": "Per-channel backpressure configuration alters in-process ingestion policy",
    "discover_mcp_plugins": "MCP capability discovery instantiates local plugin callables on the in-process host",
    "attach_mcp_discovery": "attaching live MCP capability discovery registers local plugin callables on the in-process host",
    "get_claims_by_ids": "Batch internal primary-key lookup used by in-process tool plugins",
    "inspect_raw": "Returns local AssetRef paths to raw evidence bytes; use read_asset over transports",
    "query_bitemporal": "Bitemporal claim projection stays on the in-process Python SDK; use query_claims over transports",
    "register_plugin": "OmniPlugin code registration grants host callables outside fixed transports",
    "register_read_policy": "ReadPolicyPlugin code registration grants host callables outside fixed transports",
    "scan_timeline": "Read-only timeline window scan stays on the in-process Python SDK",
    "tool_projector": "Returns an in-process PluginToolProjector handle outside network serialization",
    "unregister_plugin": "OmniPlugin removal stays on the in-process host",
    "run_plugin": "direct OmniPlugin invocation stays on the in-process host",
}
NON_OPERATIONS = frozenset(
    {"capabilities", "close", "device_profile", "from_config", "from_plugins"}
)
CAPABILITIES = MemoryCapabilities(
    embedding=frozenset({Modality.TEXT, Modality.IMAGE}),
    embedding_model="test-omni",
    embedding_space="space_1",
    embedding_dimension=1024,
    generation=frozenset({Modality.TEXT}),
    generation_model="qwen3-omni",
    reranking=frozenset({Modality.TEXT}),
    reranking_model="test-reranker",
)
REST_REQUEST_MODELS: dict[str, type[BaseModel]] = {
    "createMemory": schemas.MemoryCreate,
    "createMemories": schemas.MemoryBatchCreate,
    "captureMemory": schemas.MemoryCaptureCreate,
    "searchMemories": schemas.QueryRequest,
    "askMemory": schemas.AnswerRequest,
    "askStream": schemas.AnswerRequest,
    "ingestStreamFrame": schemas.StreamFrameRequest,
    "flushEvidence": schemas.FlushEvidenceRequest,
    "loadEvidenceWindow": schemas.LoadWindowRequest,
    "sealEvidenceSpan": schemas.SealSpanRequest,
    "zoomEvidenceSpan": schemas.ZoomSpanRequest,
    "boostSpanSalience": schemas.BoostSalienceRequest,
    "applyEvidenceRetention": schemas.EvidenceRetentionRequest,
    "stepBackfill": schemas.BackfillStepRequest,
    "injectCounterEvidence": schemas.CounterEvidenceRequest,
    "revokePluginClaims": schemas.RevokePluginRequest,
    "associativeRecall": schemas.AssociativeQueryRequest,
    "searchContext": schemas.ContextSearchRequest,
    "askContext": schemas.ContextAskRequest,
    "compileContext": schemas.ContextCompileRequest,
    "runPluginOnSpan": schemas.RunPluginOnSpanRequest,
}
_FLATTENED_QUERY_OPS = frozenset({"associative_recall", "search_context", "ask_context"})


def _sdk_defaults(operation: str) -> dict[str, object]:
    signature = inspect.signature(getattr(Memory, operation))
    return {
        name: parameter.default
        for name, parameter in signature.parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


def _sdk_parameters(operation: str) -> set[str]:
    signature = inspect.signature(getattr(Memory, operation))
    return set(signature.parameters) - {"self"}


def _rest_route(operation_id: str) -> APIRoute:
    app = rest.create_app(memory=cast(Memory, _UnusedMemory()))
    routes = [
        route.original_route
        for route in iter_route_contexts(app.routes)
        if isinstance(route.original_route, APIRoute) and route.operation_id == operation_id
    ]
    assert len(routes) == 1, operation_id
    return routes[0]


def _rest_defaults(operation_id: str) -> dict[str, object]:
    model = REST_REQUEST_MODELS.get(operation_id)
    if model is not None:
        return {
            name: field.get_default(call_default_factory=True)
            for name, field in model.model_fields.items()
            if not field.is_required()
        }
    return {
        name: parameter.default
        for name, parameter in inspect.signature(
            _rest_route(operation_id).endpoint
        ).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


def _rest_fields(operation_id: str) -> set[str]:
    model = REST_REQUEST_MODELS.get(operation_id)
    if model is not None:
        fields = set(model.model_fields)
        endpoint_params = set(inspect.signature(_rest_route(operation_id).endpoint).parameters) - {
            "request",
            "connection",
        }
        return fields | endpoint_params
    return set(inspect.signature(_rest_route(operation_id).endpoint).parameters)


def _mcp_defaults(tool: str) -> dict[str, object]:
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))
    tools = {published.name: published for published in server._tool_manager.list_tools()}
    assert tool in tools, tool
    signature = inspect.signature(tools[tool].fn)
    return {
        name: parameter.default
        for name, parameter in signature.parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


class _UnusedMemory:
    """Adapter construction reads shapes and the capability declaration, nothing else."""

    @property
    def capabilities(self) -> MemoryCapabilities:
        return CAPABILITIES

    def _request_capacity(self) -> Capacity:
        return Capacity(32)

    def _stream_workers(self) -> None:
        return None


@pytest.mark.parametrize("operation", sorted(SHARED_OPERATIONS))
def test_transport_defaults_match_the_sdk(operation: str) -> None:
    operation_id, tool = SHARED_OPERATIONS[operation]
    expected = _sdk_defaults(operation)
    for surface, defaults in (
        ("rest", {} if operation_id is None else _rest_defaults(operation_id)),
        ("mcp", {} if tool is None else _mcp_defaults(tool)),
    ):
        for name in sorted(set(defaults) & set(expected)):
            assert defaults[name] == expected[name], f"{surface}.{operation}.{name}"


def _mcp_tool_parameters(tool: str) -> set[str]:
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))
    tools = {published.name: published for published in server._tool_manager.list_tools()}
    assert tool in tools, tool
    return set(inspect.signature(tools[tool].fn).parameters)


@pytest.mark.parametrize("operation", sorted(SHARED_OPERATIONS))
def test_transport_fields_name_sdk_arguments(operation: str) -> None:
    operation_id, tool = SHARED_OPERATIONS[operation]
    allowed = _sdk_parameters(operation)
    if operation == "add_many":
        allowed = {"items", "memory_type", "defer"}
    elif operation == "ingest_frame":
        allowed = set(schemas.StreamFrameRequest.model_fields)
    elif operation == "associative_recall":
        allowed = set(schemas.AssociativeQueryRequest.model_fields)
    elif operation == "compile_context":
        allowed = set(schemas.ContextCompileRequest.model_fields)

    if operation_id is not None:
        assert _rest_fields(operation_id) <= allowed, operation
    if tool is not None:
        mcp_allowed = allowed
        if operation in _FLATTENED_QUERY_OPS:
            mcp_allowed = (allowed - {"query", "query_embedding"}) | {
                "text",
                "mono_from_ns",
                "mono_until_ns",
                "place",
                "trajectory",
                "activity",
                "co_present_entities",
                "entity_ids",
                "limit",
                "deadline_ms",
                "max_tier",
                "include_history",
                "valid_at_ns",
            }
        assert _mcp_tool_parameters(tool) <= mcp_allowed, operation


def test_every_transport_operation_is_covered() -> None:
    app = rest.create_app(memory=cast(Memory, _UnusedMemory()))
    routes = {
        route.operation_id
        for route in iter_route_contexts(app.routes)
        if isinstance(route.original_route, APIRoute) and (route.path or "").startswith("/v1")
    }
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))
    tools = {published.name for published in server._tool_manager.list_tools()}

    assert (
        routes
        == {operation_id for operation_id, _tool in SHARED_OPERATIONS.values() if operation_id}
        | REST_TRANSPORT_ROUTES
    )
    assert (
        tools
        == {tool for _id, tool in SHARED_OPERATIONS.values() if tool is not None}
        | MCP_TRANSPORT_TOOLS
    )


def test_every_sdk_operation_is_exposed_or_documented_as_a_gap() -> None:
    published = {name for name in dir(Memory) if not name.startswith("_")} - NON_OPERATIONS

    assert published == set(SHARED_OPERATIONS) | set(UNEXPOSED_OPERATIONS)
    assert not set(SHARED_OPERATIONS) & set(UNEXPOSED_OPERATIONS)


def test_mcp_tool_descriptions_state_the_contract_an_agent_needs() -> None:
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))

    for tool in server._tool_manager.list_tools():
        description = tool.description
        assert description is not None, tool.name
        assert not any(line.startswith(" ") for line in description.splitlines()), tool.name
        assert description == description.strip(), tool.name


def test_tool_descriptions_are_normalized_whatever_the_interpreter_did() -> None:
    def operation() -> None: ...

    operation.__doc__ = "Summary line.\n\n    An indented continuation.\n    "

    assert mcp_adapter._stable_errors(operation).__doc__ == (
        "Summary line.\n\nAn indented continuation."
    )


def _public_exceptions(root: type[SenseMemError]) -> list[type[SenseMemError]]:
    found = [root]
    for subclass in root.__subclasses__():
        found.extend(_public_exceptions(subclass))
    return found


def test_every_public_exception_is_mapped_on_both_transports() -> None:
    for error_type in _public_exceptions(SenseMemError):
        error = error_type("failure detail")
        response = exception_response(error)
        envelope = ErrorEnvelope.model_validate_json(bytes(response.body))

        assert error.code in mcp_adapter._STABLE_ERROR_CODES, error_type
        assert (error_type.code in errors.MESSAGE_BY_CODE) is (error_type is not SenseMemError), (
            error_type
        )
        assert envelope.message == "failure detail" or error_type is SenseMemError, error_type
        assert (response.status_code == 500) is (error_type is SenseMemError), error_type


def test_a_reason_gets_one_status_whatever_raised_it() -> None:
    carriers = (
        SenseMemError,
        ValidationError,
        MemoryNotFoundError,
        ModelError,
        ModelOutputTruncatedError,
        StorageError,
        IndexUnavailableError,
    )
    for reason, expected in errors.REASON_STATUS.items():
        for error_type in carriers:
            error = error_type("failure detail", reason=reason)
            assert exception_response(error).status_code == expected, (reason, error_type)


def test_every_retryable_reason_says_503_and_nothing_else_does() -> None:
    transient = {
        reason
        for reason, status_code in errors.REASON_STATUS.items()
        if status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    }

    assert transient == RETRYABLE_REASONS


def test_the_error_envelope_has_one_shape() -> None:
    assert set(ErrorEnvelope.model_fields) == errors.ERROR_ENVELOPE_FIELDS
    assert set(ErrorEnvelope.model_fields) == {
        "code",
        "reason",
        "retryable",
        "stage",
        "subject",
        "message",
        "trace_id",
        "issues",
    }


@pytest.mark.parametrize(
    ("record", "model"),
    [
        (MemoryRecord, responses.MemoryResponse),
        (SearchHit, responses.SearchHitResponse),
        (EvidenceFlushReport, responses.EvidenceFlushResponse),
        (ClockReport, responses.ClockReportResponse),
        (EventSpan, responses.EventSpanResponse),
        (ClaimView, responses.ClaimViewResponse),
        (ReduceStats, responses.ReduceStatsResponse),
        (RevocationReport, responses.RevocationReportResponse),
        (RecallHit, responses.RecallHitResponse),
        (SalienceSnapshot, responses.SalienceSnapshotResponse),
        (BackfillReport, responses.BackfillReportResponse),
        (RetentionOutcome, responses.EvidenceRetentionResponse),
        (PluginManifest, responses.PluginManifestResponse),
        (BreakerSnapshot, responses.BreakerSnapshotResponse),
        (ClaimDraft, responses.ClaimDraftResponse),
        (PluginDerivedView, responses.PluginDerivedViewResponse),
        (PluginOutput, responses.PluginOutputResponse),
        (PluginExecutionResult, responses.PluginExecutionResponse),
    ],
)
def test_result_records_expose_the_same_fields_on_both_transports(
    record: type,
    model: type[BaseModel],
) -> None:
    expected = {field.name for field in dataclass_fields(record)}

    assert set(model.model_fields) == expected


def test_serialized_assets_drop_the_local_path_on_both_transports() -> None:
    expected = {field.name for field in dataclass_fields(AssetRef)} - {"path"}

    assert set(responses.AssetResponse.model_fields) == expected


def test_page_results_expose_the_same_fields_on_both_transports() -> None:
    expected = {field.name for field in dataclass_fields(Page)}

    assert set(responses.PageResponse.model_fields) == expected


def test_health_reports_every_declared_capability() -> None:
    assert set(responses.CapabilitiesResponse.model_fields) == set(CAPABILITIES.document())
    assert set(CAPABILITIES.document()) == {
        field.name for field in dataclass_fields(MemoryCapabilities)
    } | {"operations"}


class _TinyEmbedder:
    embedding_capabilities = frozenset({Modality.TEXT, Modality.IMAGE})
    embedding_model = "test-omni"
    embedding_space = "space_1"
    embedding_dimension = 1024

    def embed(self, inputs: object, task: object = None) -> tuple[()]:
        raise AssertionError("capability discovery must not call the model")

    def close(self) -> None:
        pass


class _TinyReranker:
    reranking_capabilities = frozenset({Modality.TEXT})
    reranking_model = "test-reranker"

    def rerank(self, query: object, documents: object) -> tuple[()]:
        raise AssertionError("capability discovery must not call the model")

    def close(self) -> None:
        pass


def test_every_surface_publishes_one_capability_document() -> None:
    from sensemem.plugins import MemoryPlugins

    served = responses._capabilities_response(
        CAPABILITIES, served=rest._ROUTED_OPERATIONS
    ).model_dump(mode="json")
    instructions = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory())).instructions
    assert instructions is not None
    greeted = json.loads(instructions[instructions.index("{") :])
    probed = cli._doctor_capabilities(
        MemoryPlugins(embedder=_TinyEmbedder(), reranker=_TinyReranker())
    )

    assert served == CAPABILITIES.document()
    assert greeted == CAPABILITIES.document()
    expected_probed = declared_capabilities(
        embedder=_TinyEmbedder(), reranker=_TinyReranker()
    ).document()
    expected_probed["dynamic_capabilities"] = ["embedding.encode", "read_policy.rerank"]
    assert probed == expected_probed
    assert probed is not None and probed["reranking_model"] == "test-reranker"
    assert set(probed or {}) == set(CAPABILITIES.document())


def test_the_capability_document_names_the_backend_each_operation_needs() -> None:
    assert CAPABILITIES.operations == frozenset(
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
    assert MemoryCapabilities(
        embedding=frozenset({Modality.TEXT}),
        embedding_model="m",
        embedding_space="s",
        embedding_dimension=8,
        transcription=frozenset({Modality.AUDIO}),
    ).operations == frozenset(
        {
            "search",
            "search_context",
            "ask_context",
            "associative_recall",
            "apply_evidence_retention",
            "step_backfill",
            "zoom_evidence_span",
        }
    )


def test_the_mcp_instructions_publish_the_declared_capability_view() -> None:
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))
    instructions = server.instructions

    assert instructions is not None
    assert instructions.startswith("SenseMem is local multimodal memory")
    assert "Use unified recall:" in instructions
    assert json.loads(instructions[instructions.index("{") :]) == CAPABILITIES.document()


def test_the_documented_root_import_inventory_contains_every_supported_name() -> None:
    page = (Path(sensemem.__file__).parents[2] / "docs" / "api" / "python-values.md").read_text(
        encoding="utf-8"
    )
    backticked = set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", page))
    missing = [name for name in sensemem.__all__ if name not in backticked]
    assert missing == []


def test_protocol_adapters_publish_the_shared_response_contracts() -> None:
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    for operation, model in (
        ("get", responses.MemoryResponse),
        ("search", responses.SearchResponse),
        ("ask", responses.AnswerResponse),
        ("list", responses.PageResponse),
        ("delete", responses.DeleteResponse),
        ("stats", responses.StatsResponse),
        ("search_context", responses.RecallHitListResponse),
        ("associative_recall", responses.RecallHitListResponse),
        ("ask_context", responses.ContextAskResponse),
        ("zoom_evidence_span", responses.PluginExecutionListResponse),
        ("query_claims", responses.ClaimListResponse),
        ("claim_view", responses.ClaimViewValueResponse),
        ("entity_clusters", responses.EntityClusterListResponse),
        ("list_plugins", responses.PluginManifestListResponse),
        ("step_backfill", responses.BackfillReportResponse),
        ("apply_evidence_retention", responses.EvidenceRetentionResponse),
        ("boost_span_salience", responses.SalienceSnapshotResponse),
    ):
        operation_id, tool_name = SHARED_OPERATIONS[operation]
        assert operation_id is not None and tool_name is not None
        assert _rest_route(operation_id).response_model is model
        returned = get_type_hints(tools[tool_name].fn)["return"]
        assert returned is model or model in get_args(returned)
