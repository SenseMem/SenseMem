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
from sensemem.events import CompactionReport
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
from sensemem.records import (
    EntityState,
    LiveWindowSnapshot,
    MemoryRecord,
    Page,
    RetentionReport,
    SearchHit,
    TimelineEntry,
)
from sensemem.types import Modality

# Mapping from each exposed SDK operation to (REST operation_id, MCP tool name).
SHARED_OPERATIONS: dict[str, tuple[str | None, str | None]] = {
    "add": ("createMemory", "remember"),
    "capture": ("captureMemory", "capture"),
    "settle": ("settleCaptures", None),
    "search": ("searchMemories", None),
    "ask": ("askMemory", "ask"),
    "ask_stream": ("askStream", None),
    "get": ("getMemory", "get_memory"),
    "read_asset": ("readAsset", None),
    "list": ("listMemories", "list_memories"),
    "delete": ("deleteMemory", "delete_memory"),
    "stats": ("getStats", None),
    "ingest_chunk": ("ingestStreamChunk", None),
    "flush_stream": ("flushStream", None),
    "compact_events": ("compactEvents", "compact_events"),
    "browse_timeline": ("browseTimeline", "browse_timeline"),
    "search_events": ("searchEvents", "search_events"),
    "live_window": ("liveWindow", "live_window"),
    "zoom_in": ("zoomInEvent", "zoom_in"),
    "operate": ("operate", "operate"),
    "apply_retention": ("applyRetention", "apply_retention"),
    "upsert_entity": ("upsertEntity", None),
    "list_entities": ("listEntities", None),
    "get_entity": ("getEntity", None),
    "delete_entity": ("deleteEntity", None),
}
REST_TRANSPORT_ROUTES = frozenset({"health"})
# Operations no transport exposes, each with the reason.
UNEXPOSED_OPERATIONS: dict[str, str] = {
    "add_many": "batch ingestion stays on the in-process SDK",
    "add_stream": "a lazy generator does not fit one finite request or response",
    "add_async_stream": "an async generator does not fit one finite request or response",
    "pending_captures": "capture settlement queue inspection stays with the host process",
    "call_tool": "application-defined capabilities are granted by the host, outside fixed transports",
    "prepare_input": "a leased model-input context manager is an in-process lifecycle boundary",
    "reindex": "unbounded index maintenance an operator schedules, not a caller",
    "rebuild_index": "index rebuild maintenance an operator schedules, not a caller",
    "optimize": "index maintenance an operator schedules, not a caller",
}
NON_OPERATIONS = frozenset({"capabilities", "tools", "close", "from_config", "from_plugins"})
CAPABILITIES = MemoryCapabilities(
    embedding=frozenset({Modality.TEXT, Modality.IMAGE}),
    embedding_model="test-omni",
    embedding_space="space_1",
    embedding_dimension=1024,
    generation=frozenset({Modality.TEXT}),
    generation_model="qwen3-omni",
    reranking=frozenset({Modality.TEXT}),
    reranking_model="test-reranker",
    speaker_recognition=True,
)
REST_REQUEST_MODELS: dict[str, type[BaseModel]] = {
    "createMemory": schemas.MemoryCreate,
    "captureMemory": schemas.MemoryCreate,
    "settleCaptures": schemas.SettleRequest,
    "searchMemories": schemas.QueryRequest,
    "askMemory": schemas.AnswerRequest,
    "askStream": schemas.AnswerRequest,
    "ingestStreamChunk": schemas.StreamChunkRequest,
    "compactEvents": schemas.CompactEventsRequest,
    "searchEvents": schemas.SearchEventsRequest,
    "zoomInEvent": schemas.ZoomRequest,
    "operate": schemas.OperateRequest,
    "applyRetention": schemas.RetentionApplyRequest,
    "upsertEntity": schemas.EntityUpsertRequest,
}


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
        return set(model.model_fields)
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
    if operation == "apply_retention":
        # Both transports unpack RetentionPolicy fields flat and pass policy=None when omitted.
        return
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
    if operation == "ingest_chunk":
        allowed = {
            "stream_id",
            "occurred_at",
            "occurred_end",
            "text",
            "media",
            "metadata",
            "embedding",
        }
    elif operation == "apply_retention":
        allowed = {"max_hot_bytes", "max_warm_bytes", "hot_ttl_seconds", "warm_ttl_seconds", "now"}

    if operation_id is not None:
        assert _rest_fields(operation_id) <= allowed, operation
    if tool is not None:
        assert _mcp_tool_parameters(tool) <= allowed, operation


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
    assert tools == {tool for _id, tool in SHARED_OPERATIONS.values() if tool is not None}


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
        (TimelineEntry, responses.TimelineEntryResponse),
        (LiveWindowSnapshot, responses.LiveWindowSnapshotResponse),
        (CompactionReport, responses.CompactionResponse),
        (RetentionReport, responses.RetentionResponse),
        (EntityState, responses.EntityResponse),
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
    served = responses._capabilities_response(
        CAPABILITIES, served=rest._ROUTED_OPERATIONS
    ).model_dump(mode="json")
    instructions = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory())).instructions
    assert instructions is not None
    greeted = json.loads(instructions[instructions.index("{") :])
    probed = cli._doctor_capabilities({"embedder": _TinyEmbedder(), "reranker": _TinyReranker()})

    assert served == CAPABILITIES.document()
    assert greeted == CAPABILITIES.document()
    assert (
        probed
        == declared_capabilities(embedder=_TinyEmbedder(), reranker=_TinyReranker()).document()
    )
    assert probed is not None and probed["reranking_model"] == "test-reranker"
    assert set(probed or {}) == set(CAPABILITIES.document())


def test_the_capability_document_names_the_backend_each_operation_needs() -> None:
    assert CAPABILITIES.operations == frozenset(
        {
            "ask",
            "browse_timeline",
            "search_events",
            "live_window",
            "zoom_in",
            "operate",
            "compact_events",
            "apply_retention",
        }
    )
    assert MemoryCapabilities(
        embedding=frozenset({Modality.TEXT}),
        embedding_model="m",
        embedding_space="s",
        embedding_dimension=8,
        transcription=frozenset({Modality.AUDIO}),
        face=frozenset({Modality.IMAGE}),
        speaker_recognition=True,
    ).operations == frozenset(
        {
            "perceive",
            "transcribe",
            "browse_timeline",
            "search_events",
            "live_window",
            "zoom_in",
            "operate",
            "compact_events",
            "apply_retention",
        }
    )


def test_the_mcp_instructions_publish_the_declared_capability_view() -> None:
    server = mcp_adapter.build_mcp_server(cast(Memory, _UnusedMemory()))
    instructions = server.instructions

    assert instructions is not None
    assert instructions.startswith("SenseMem is local multimodal memory")
    assert "Use progressive recall:" in instructions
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
        ("ask", responses.AnswerResponse),
        ("list", responses.PageResponse),
        ("delete", responses.DeleteResponse),
        ("browse_timeline", responses.TimelineResponse),
        ("search_events", responses.SearchResponse),
        ("live_window", responses.LiveWindowResponse),
        ("zoom_in", responses.ZoomResponse),
        ("operate", responses.OperateResponse),
        ("compact_events", responses.CompactionResponse),
        ("apply_retention", responses.RetentionResponse),
    ):
        operation_id, tool_name = SHARED_OPERATIONS[operation]
        assert operation_id is not None and tool_name is not None
        assert _rest_route(operation_id).response_model is model
        returned = get_type_hints(tools[tool_name].fn)["return"]
        assert returned is model or model in get_args(returned)
