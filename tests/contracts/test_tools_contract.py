"""Public tool contracts preserve schemas, JSON identity, and immutable snapshots."""

import json
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from typing import cast

import pytest
from pydantic import BaseModel, RootModel

from sensemem import (
    Modality,
    Tool,
    ToolCall,
    ToolDefinition,
    ToolError,
    ToolRegistry,
    ToolResult,
    ValidationError,
)
from sensemem.types import CapabilityKind


def test_definition_call_and_result_documents_are_independent_json_snapshots() -> None:
    schema: dict[str, object] = {"type": "object", "properties": {"value": {"type": "integer"}}}
    arguments: dict[str, object] = {"nested": {"values": [1, 2]}}
    definition = ToolDefinition("lookup", "Look up a value", schema, schema)
    call = ToolCall("call-1", "lookup", arguments)
    result = ToolResult("call-1", "lookup", output=arguments)
    arguments["nested"] = "changed"
    schema["properties"] = {}
    assert call.document() == {
        "id": "call-1",
        "name": "lookup",
        "arguments": {"nested": {"values": [1, 2]}},
    }
    assert result.document() == {
        "call_id": "call-1",
        "name": "lookup",
        "output": {"nested": {"values": [1, 2]}},
        "error": None,
    }
    assert definition.document()["input_schema"] == {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
    }
    assert json.loads(json.dumps(result.document())) == result.document()
    document = call.document()
    cast(dict[str, object], document["arguments"])["nested"] = "changed again"
    assert call.arguments["nested"] != "changed again"
    with pytest.raises(TypeError):
        cast(dict[str, object], call.arguments)["nested"] = "changed"
    nested = cast(Mapping[str, object], call.arguments["nested"])
    assert nested["values"] == (1, 2)
    with pytest.raises(TypeError):
        cast(dict[str, object], nested)["values"] = ()
    with pytest.raises(FrozenInstanceError):
        definition.name = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("name", ["", " ", "package.function", "../code", "x" * 65])
def test_tool_names_are_portable_explicit_identifiers(name: str) -> None:
    with pytest.raises(ValidationError, match="tool name"):
        ToolCall("call", name, {})


@pytest.mark.parametrize("arguments", [{"value": float("inf")}, {"value": b"bytes"}])
def test_call_values_require_finite_json_data(arguments: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError, match="JSON data"):
        ToolCall("call", "lookup", arguments)


def test_results_require_exactly_one_output_or_error() -> None:
    error = ToolError("unknown_tool", "The requested tool is not registered.")
    with pytest.raises(ValidationError, match="exactly one"):
        ToolResult("call", "lookup")
    with pytest.raises(ValidationError, match="exactly one"):
        ToolResult("call", "lookup", output={}, error=error)
    assert ToolResult("call", "lookup", error=error).document()["error"] == {
        "code": "unknown_tool",
        "message": "The requested tool is not registered.",
    }


def test_scalar_model_contracts_are_rejected_before_registration() -> None:
    class Input(BaseModel):
        value: int

    class Output(RootModel[int]):
        pass

    def handler(value: Input) -> Output:
        return Output(value.value)

    with pytest.raises(ValidationError, match="JSON objects"):
        Tool("scalar", "Return an integer", Input, Output, handler)


def test_public_registration_produces_a_reachable_algorithm_without_optional_dependencies() -> None:
    class Input(BaseModel):
        text: str

    class Output(BaseModel):
        characters: int

    def count(value: Input) -> Output:
        return Output(characters=len(value.text))

    registry = ToolRegistry()
    registry.register(Tool("count", "Count text characters", Input, Output, count))
    result = registry.execute(ToolCall("call-1", "count", {"text": "SenseMem"}))
    assert result.output == {"characters": 8}
    assert result.error is None
    assert registry.definitions[0].name == "count"
    registry.close()


def test_tool_definition_capability_metadata_and_registry_discovery() -> None:
    class In(BaseModel):
        image_base64: str

    class Out(BaseModel):
        faces: list[dict[str, object]]

    def detect_std(item: In) -> Out:
        del item
        return Out(faces=[])

    def detect_fast(item: In) -> Out:
        del item
        return Out(faces=[])

    registry = ToolRegistry()
    std_tool = Tool(
        "face_std",
        "Standard face detector",
        In,
        Out,
        detect_std,
        capability_kind=CapabilityKind.FACE_IDENTITY,
        input_modalities=frozenset({Modality.IMAGE}),
        cost_tier="standard",
    )
    fast_tool = Tool(
        "face_fast",
        "Low-cost face detector",
        In,
        Out,
        detect_fast,
        capability_kind=CapabilityKind.FACE_IDENTITY,
        input_modalities=frozenset({Modality.IMAGE, Modality.VIDEO}),
        cost_tier="low",
    )
    other_tool = Tool(
        "ocr_tool",
        "OCR tool",
        In,
        Out,
        detect_std,
        capability_kind=CapabilityKind.OCR,
        input_modalities=frozenset({Modality.IMAGE}),
    )
    registry.register(std_tool)
    registry.register(fast_tool)
    registry.register(other_tool)

    assert std_tool.definition.capability_kind is CapabilityKind.FACE_IDENTITY
    assert std_tool.definition.input_modalities == frozenset({Modality.IMAGE})
    assert std_tool.definition.cost_tier == "standard"
    doc = fast_tool.definition.document()
    assert doc["capability_kind"] == "face_identity"
    assert doc["input_modalities"] == ["image", "video"]
    assert doc["cost_tier"] == "low"

    image_faces = registry.find_by_capability(
        CapabilityKind.FACE_IDENTITY, frozenset({Modality.IMAGE})
    )
    assert [tool.definition.name for tool in image_faces] == ["face_fast", "face_std"]
    video_faces = registry.find_by_capability(
        CapabilityKind.FACE_IDENTITY, frozenset({Modality.VIDEO})
    )
    assert [tool.definition.name for tool in video_faces] == ["face_fast"]
    assert registry.find_by_capability(CapabilityKind.SPEECH) == ()

    assert registry.unregister("face_std") is True
    assert registry.unregister("face_std") is False
    assert [
        tool.definition.name for tool in registry.find_by_capability(CapabilityKind.FACE_IDENTITY)
    ] == ["face_fast"]
    registry.close()


def test_tool_definition_validates_and_exposes_auto_ingest() -> None:
    class In(BaseModel):
        text: str

    class Out(BaseModel):
        summary: str

    schema = In.model_json_schema()
    default_def = ToolDefinition("plain", "Plain tool", schema, schema)
    assert default_def.auto_ingest is False
    assert default_def.document()["auto_ingest"] is False

    ingest_tool = Tool(
        "auto_tagger",
        "Auto-ingest tagger",
        In,
        Out,
        lambda item: Out(summary=item.text),
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        auto_ingest=True,
    )
    assert ingest_tool.definition.auto_ingest is True
    assert ingest_tool.definition.document()["auto_ingest"] is True

    for invalid in (1, 0, "true", None):
        with pytest.raises(ValidationError, match="auto_ingest"):
            ToolDefinition("bad", "Bad tool", schema, schema, auto_ingest=cast(bool, invalid))
