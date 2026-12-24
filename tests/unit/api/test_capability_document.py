"""Each surface's capability document must promise only what that surface can serve.

MemoryCapabilities.operations is derived from the declared backends, but a derivation is not a
routing table. `perceive` has no /v1 route and none of the 13 MCP tools, while write-path
operations (`describe_vision`, `compact_events`, `apply_retention`) are withheld when MCP is
read-only (`write_operations=False`). `sensemem doctor` reports the unnarrowed derivation.
"""

from __future__ import annotations

import json
from typing import cast

from fastapi.testclient import TestClient

from sensemem import Memory, cli
from sensemem._capacity import Capacity
from sensemem.api import app as rest
from sensemem.api import mcp as mcp_adapter
from sensemem.capabilities import MemoryCapabilities
from sensemem.plugins import MemoryPlugins
from sensemem.types import Modality

EVERYTHING = MemoryCapabilities(
    embedding=frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO}),
    embedding_model="test-omni",
    embedding_space="space_1",
    embedding_dimension=8,
    generation=frozenset({Modality.TEXT}),
    transcription=frozenset({Modality.AUDIO}),
    vision=frozenset({Modality.IMAGE}),
    face=frozenset({Modality.IMAGE}),
    reranking=frozenset({Modality.TEXT}),
    reranking_model="qwen3-rerank",
    generation_model="qwen3-omni",
    transcription_space="funasr-nano:cam++",
    vision_model="qwen3-omni",
    face_model="insightface",
    speaker_recognition=True,
)
_SDK_ONLY = frozenset({"perceive"})


class _Declared:
    """Adapter construction reads the capability declaration and nothing else."""

    @property
    def capabilities(self) -> MemoryCapabilities:
        return EVERYTHING

    def _request_capacity(self) -> Capacity:
        return Capacity(32)

    def _stream_workers(self) -> None:
        return None


class _Embedder:
    """The smallest thing declared_capabilities accepts, so doctor needs no store."""

    embedding_capabilities = frozenset({Modality.TEXT})
    embedding_model = "test-omni"
    embedding_space = "space_1"
    embedding_dimension = 8

    def embed(self, inputs: object, task: object = None) -> tuple[()]:
        raise AssertionError("capability discovery must not call the model")

    def close(self) -> None:
        pass


class _Speech:
    transcription_capabilities = frozenset({Modality.AUDIO})
    transcription_model = "funasr-nano"
    transcription_space = "funasr-nano:cam++"

    def analyze(self, assets: object) -> tuple[()]:
        raise AssertionError("capability discovery must not call the model")

    def close(self) -> None:
        pass


def _healthz() -> dict[str, object]:
    app = rest.create_app(memory=cast(Memory, _Declared()))
    with TestClient(app) as client:
        body = client.get("/healthz").json()
    return cast(dict[str, object], body["capabilities"])


def _greeting(*, write_operations: bool = True) -> dict[str, object]:
    server = mcp_adapter.build_mcp_server(
        cast(Memory, _Declared()),
        write_operations=write_operations,
    )
    instructions = server.instructions
    assert instructions is not None
    return cast(dict[str, object], json.loads(instructions[instructions.index("{") :]))


def _operations(document: dict[str, object]) -> frozenset[str]:
    operations = document["operations"]
    assert isinstance(operations, list)
    return frozenset(cast(list[str], operations))


def test_no_network_surface_advertises_sdk_only_perceive() -> None:
    assert not (_SDK_ONLY & EVERYTHING.operations)
    assert not (_SDK_ONLY & _operations(_healthz()))
    assert not (_SDK_ONLY & _operations(_greeting()))


def test_only_the_operation_list_is_narrowed() -> None:
    published = _healthz()
    declared = EVERYTHING.document()

    assert published["operations"] == declared["operations"]
    assert {name: value for name, value in published.items() if name != "operations"} == {
        name: value for name, value in declared.items() if name != "operations"
    }


def test_a_read_only_mcp_server_withholds_write_path_operations() -> None:
    write_path = frozenset({"apply_evidence_retention", "step_backfill"})
    assert EVERYTHING.operations >= write_path

    read_only = _operations(_greeting(write_operations=False))
    assert not (write_path & read_only)
    assert "search" in read_only
    assert _operations(_greeting(write_operations=True)) >= write_path
    assert _operations(_healthz()) >= write_path


def test_the_two_network_surfaces_narrow_one_document_identically() -> None:
    assert _healthz()["operations"] == _greeting(write_operations=True)["operations"]


def test_doctor_still_publishes_the_whole_derivation() -> None:
    probed = cli._doctor_capabilities(MemoryPlugins(embedder=_Embedder(), transcriber=_Speech()))

    assert probed is not None
    assert "search_context" in cast(list[str], probed["operations"])
    assert "perceive" not in cast(list[str], probed["operations"])
