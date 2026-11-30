"""Focused contract checks for the local FastAPI adapter."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime, timedelta
from threading import Event
from typing import cast

import pytest
from _api_support import (
    ASSET,
    ENVELOPE_FIELDS,
    NOW,
    OCCURRED_FROM,
    OCCURRED_UNTIL,
    MemoryStub,
    _hit,
    _record,
)
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer
from starlette.requests import Request
from starlette.types import Message, Scope

from sensemem.api import streaming as streaming_module
from sensemem.api.app import create_app as _create_app
from sensemem.api.schemas import AnswerRequest
from sensemem.capabilities import MemoryCapabilities
from sensemem.content import AssetRef, Blob, ContentInput
from sensemem.exceptions import (
    IndexUnavailableError,
    MemoryNotFoundError,
    ModelError,
    ModelOutputTruncatedError,
    StorageError,
    ValidationError,
)
from sensemem.memory import Memory
from sensemem.records import AnswerChunk, AnswerResult, MemoryRecord, Page, RetentionPolicy
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import AnswerPolicy, MemoryCategory, Modality


def create_app(
    *,
    memory: Memory | MemoryStub,
    tracer: Tracer | None = None,
) -> FastAPI:
    return _create_app(memory=cast(Memory, memory), tracer=tracer)


CAPABILITIES = MemoryCapabilities(
    embedding=frozenset(Modality) - {Modality.OMNI},
    embedding_model="test-omni",
    embedding_space="space_1",
    embedding_dimension=1024,
    generation=frozenset({Modality.TEXT}),
    generation_model="qwen3-omni",
    speaker_recognition=True,
)


class FakeMemory(MemoryStub):
    def __init__(self, failure: Exception | None = None) -> None:
        super().__init__(failure)
        self.deleted = True
        self.declared = CAPABILITIES

    @property
    def capabilities(self) -> MemoryCapabilities:
        return self.declared

    def add(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryRecord:
        del context
        self._fail()
        copied_metadata = dict(metadata or {})
        self.calls.append(("add", content, occurred_at, occurred_end, copied_metadata, memory_type))
        return _record(
            "memory_1",
            content if isinstance(content, str) else "Multimodal memory.",
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=copied_metadata,
            assets=() if isinstance(content, str) else (ASSET,),
            modality=Modality.TEXT if isinstance(content, str) else Modality.IMAGE,
            memory_type=memory_type,
        )

    def ask_stream(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        del scope
        self._fail()
        self.calls.append(
            (
                "ask_stream",
                question,
                limit,
                memory_type,
                reference_at,
                answer_policy,
            )
        )
        result = AnswerResult(answer="The toolbox is blue.", hits=(_hit(),))
        yield AnswerChunk(text="The toolbox ")
        yield AnswerChunk(text="is blue.")
        yield AnswerChunk(result=result)
        return result

    def get(self, memory_id: str) -> MemoryRecord:
        self._fail()
        self.calls.append(("get", memory_id))
        return _record(memory_id, "The toolbox is blue.")

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        del memory_id, asset_id
        self._fail()
        return Blob(b"source", "image/png", "frame.png")

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        self._fail()
        self.calls.append(("list", limit, cursor))
        return Page(items=(_record("memory_1", "The toolbox is blue."),), next_cursor="next")

    def delete(self, memory_id: str) -> bool:
        self._fail()
        self.calls.append(("delete", memory_id))
        return self.deleted

    def capture(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
    ) -> MemoryRecord:
        del context
        self._fail()
        copied_metadata = dict(metadata or {})
        self.calls.append(
            ("capture", content, occurred_at, occurred_end, copied_metadata, memory_type)
        )
        return _record(
            "memory_1",
            content if isinstance(content, str) else "Multimodal memory.",
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            metadata=copied_metadata,
            memory_type=memory_type,
        )

    def settle(
        self,
        *,
        limit: int = 100,
        max_attempts: int = 3,
        memory_ids: Sequence[str] | None = None,
    ) -> int:
        self._fail()
        self.calls.append(
            ("settle", limit, max_attempts, tuple(memory_ids) if memory_ids else None)
        )
        return 2


def test_resource_routes_map_the_public_memory_values() -> None:
    memory = FakeMemory()
    app = create_app(memory=memory)

    with TestClient(app) as client:
        healthz = client.get("/healthz")
        v1_health = client.get("/v1/health")
        stats = client.get("/v1/stats")
        created = client.post(
            "/v1/memories",
            json={
                "content": "  The toolbox is blue.  ",
                "occurred_at": NOW.isoformat(),
                "metadata": {"room": "workshop"},
                "memory_type": "episodic",
            },
        )
        page = client.get("/v1/memories", params={"limit": 2, "cursor": "before"})
        found = client.get("/v1/memories/memory_1")
        asset = client.get("/v1/memories/memory_1/assets/asset_image")
        searched = client.post(
            "/v1/search",
            json={
                "query": " toolbox ",
                "limit": 3,
                "memory_type": "episodic",
                "reference_at": NOW.isoformat(),
                "occurred_from": OCCURRED_FROM.isoformat(),
                "occurred_until": OCCURRED_UNTIL.isoformat(),
            },
        )
        answered = client.post(
            "/v1/ask",
            json={
                "question": " What color is it? ",
                "limit": 4,
                "memory_type": "procedural",
                "reference_at": NOW.isoformat(),
            },
        )
        deleted = client.delete("/v1/memories/memory_1")
        openapi = client.get("/openapi.json").json()

    assert healthz.json()["status"] == "ok"
    assert v1_health.json()["status"] == "ok"
    assert stats.status_code == 200 and stats.json()["records"] == 1
    assert created.status_code == 201
    assert created.json()["content"] == "The toolbox is blue."
    assert created.json()["memory_type"] == "episodic"
    assert created.json()["metadata"] == {"room": "workshop"}
    assert page.json()["next_cursor"] == "next"
    assert found.json()["id"] == "memory_1"
    assert asset.status_code == 200 and asset.content == b"source"
    assert searched.json()["hits"][0]["score"] == 0.9
    assert answered.json()["answer"] == "The toolbox is blue."
    assert answered.json()["abstained"] is False
    assert answered.json()["abstention_reason"] is None
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}
    assert memory.calls == [
        ("stats",),
        (
            "add",
            "The toolbox is blue.",
            NOW,
            None,
            {"room": "workshop"},
            MemoryCategory.EPISODIC,
        ),
        ("list", 2, "before"),
        ("get", "memory_1"),
        (
            "search",
            "toolbox",
            3,
            MemoryCategory.EPISODIC,
            NOW,
            OCCURRED_FROM,
            OCCURRED_UNTIL,
        ),
        ("ask", "What color is it?", 4, MemoryCategory.PROCEDURAL, NOW, "strict"),
        ("delete", "memory_1"),
    ]
    assert memory.close_count == 0
    serialized_schema = json.dumps(openapi)
    assert all(name not in serialized_schema for name in ("tenant_id", "user_id", "run_id"))


def test_streaming_event_retention_and_entity_routes() -> None:
    memory = FakeMemory()
    wav_b64 = base64.b64encode(b"RIFF....WAVE").decode("ascii")
    with TestClient(create_app(memory=memory)) as client:
        chunk_res = client.post(
            "/v1/streams/chunk",
            json={
                "stream_id": "cam-1",
                "occurred_at": NOW.isoformat(),
                "occurred_end": (NOW + timedelta(seconds=2)).isoformat(),
                "text": "Entered kitchen",
                "media": [{"data_base64": wav_b64, "media_type": "audio/wav", "name": "clip.wav"}],
                "embedding": [1.0, 0.0],
            },
        )
        flush_res = client.post("/v1/streams/cam-1/flush")
        compact_res = client.post(
            "/v1/events/compact",
            json={"stream_id": "cam-1", "episode_gap_seconds": 120.0, "min_atomic_per_episode": 2},
        )
        timeline_res = client.get(
            "/v1/timeline",
            params={"level": "atomic", "stream_id": "cam-1", "include_live": True, "limit": 10},
        )
        events_search = client.post(
            "/v1/events/search",
            json={"query": "kitchen", "level": "atomic", "stream_id": "cam-1", "limit": 5},
        )
        live_res = client.get("/v1/live-window", params={"stream_id": "cam-1"})
        zoom_res = client.post(
            "/v1/events/event_1/zoom",
            json={"start_ms": 0, "end_ms": 1000, "resolution": "clip", "fps": 2.0, "max_frames": 4},
        )
        operate_res = client.post(
            "/v1/operate",
            json={
                "operation": {"operation": "count"},
                "evidence_ids": ["event_1"],
                "query": "how many",
            },
        )
        retention_res = client.post(
            "/v1/retention/apply",
            json={"max_hot_bytes": 1024, "now": NOW.isoformat()},
        )
        put_entity = client.put(
            "/v1/entities/entity_1",
            json={"label": "Ann", "state": {"role": "visitor"}},
        )
        list_entities = client.get("/v1/entities", params={"limit": 10})
        get_entity = client.get("/v1/entities/entity_1")
        del_entity = client.delete("/v1/entities/entity_1")

    assert chunk_res.status_code == 200
    assert chunk_res.json()["snapshot"]["stream_id"] == "cam-1"
    assert flush_res.status_code == 200
    assert flush_res.json()["sealed"]["id"] == "event_1"
    assert compact_res.status_code == 200 and compact_res.json()["episodes_created"] == 1
    assert timeline_res.status_code == 200 and timeline_res.json()["entries"][0]["id"] == "event_1"
    assert events_search.status_code == 200 and events_search.json()["hits"][0]["id"] == "memory_1"
    assert live_res.status_code == 200 and live_res.json()["snapshots"][0]["stream_id"] == "cam-1"
    assert zoom_res.status_code == 200
    assert zoom_res.json()["event_id"] == "event_1"
    assert zoom_res.json()["assets"][0]["data_base64"] == base64.b64encode(b"clip").decode("ascii")
    assert operate_res.status_code == 200 and operate_res.json()["answer"] == "1"
    assert retention_res.status_code == 200 and retention_res.json()["demoted_to_warm"] == 1
    assert put_entity.status_code == 200 and put_entity.json()["label"] == "Ann"
    assert list_entities.status_code == 200 and len(list_entities.json()["entities"]) == 1
    assert get_entity.status_code == 200 and get_entity.json()["entity_id"] == "entity_1"
    assert del_entity.status_code == 200 and del_entity.json() == {"deleted": True}
    assert any(
        call[0] == "apply_retention"
        and call[1] == RetentionPolicy(max_hot_bytes=1024)
        and call[2] == NOW
        for call in memory.calls
    )


def test_answer_stream_sends_deltas_then_one_grounded_result_with_transport_timing() -> None:
    memory = FakeMemory()
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with TestClient(create_app(memory=memory, tracer=provider.get_tracer("test.rest"))) as client:
        response = client.post(
            "/v1/ask/stream",
            json={"question": " What color is it? ", "limit": 4},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.count("event: delta\n") == 2
    assert 'data: {"text":"The toolbox "}' in response.text
    assert 'data: {"text":"is blue."}' in response.text
    assert response.text.count("event: result\n") == 1
    assert '"answer":"The toolbox is blue."' in response.text
    assert memory.calls == [("ask_stream", "What color is it?", 4, None, None, "strict")]

    span = next(
        span for span in exporter.get_finished_spans() if span.name == "sensemem.http.request"
    )
    attributes = span.attributes or {}
    assert attributes["http.route"] == "/v1/ask/stream"
    assert attributes["sensemem.transport.response_mode"] == "streaming"
    assert attributes["http.response.status_code"] == 200
    time_to_headers = cast(float, attributes["sensemem.transport.server_time_to_headers_ms"])
    time_to_body = cast(float, attributes["sensemem.transport.server_time_to_first_body_byte_ms"])
    total = cast(float, attributes["sensemem.transport.server_total_ms"])
    assert time_to_headers >= 0
    assert time_to_headers <= time_to_body <= total


def test_answer_stream_failure_before_first_delta_keeps_the_json_error_contract() -> None:
    failure = ModelError("provider is busy", reason="rate_limited", stage="generate")
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with TestClient(
        create_app(memory=FakeMemory(failure), tracer=provider.get_tracer("test.rest"))
    ) as client:
        response = client.post("/v1/ask/stream", json={"question": "Where is it?"})
    provider.shutdown()

    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["reason"] == "rate_limited"
    assert response.json()["stage"] == "generate"
    span = next(
        span for span in exporter.get_finished_spans() if span.name == "sensemem.http.request"
    )
    assert span.status.status_code is StatusCode.ERROR
    assert not span.events


def test_answer_stream_failure_after_a_delta_ends_with_an_error_event() -> None:
    class MidstreamFailure(FakeMemory):
        def ask_stream(
            self,
            question: ContentInput,
            *,
            limit: int = 5,
            memory_type: MemoryCategory | None = None,
            reference_at: datetime | None = None,
            scope: RetrievalScope | None = None,
            answer_policy: AnswerPolicy = "strict",
        ) -> Generator[AnswerChunk, None, AnswerResult]:
            del question, limit, memory_type, reference_at, scope, answer_policy
            yield AnswerChunk(text="partial answer")
            failure = ModelError(
                "generation request failed", reason="rate_limited", stage="generate"
            )
            failure.__cause__ = RuntimeError("private provider detail")
            raise failure

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with TestClient(
        create_app(memory=MidstreamFailure(), tracer=provider.get_tracer("test.rest"))
    ) as client:
        response = client.post("/v1/ask/stream", json={"question": "Where is it?"})
    provider.shutdown()

    assert response.status_code == 200
    assert response.text.count("event: delta\n") == 1
    assert response.text.count("event: error\n") == 1
    assert "event: result\n" not in response.text
    assert '"reason":"rate_limited"' in response.text
    assert "private provider detail" not in response.text
    span = next(
        span for span in exporter.get_finished_spans() if span.name == "sensemem.http.request"
    )
    assert span.status.status_code is StatusCode.ERROR
    assert not span.events


@pytest.mark.parametrize("failed_message", ["http.response.start", "http.response.body"])
@pytest.mark.asyncio
async def test_answer_stream_closes_after_the_transport_send_fails(
    failed_message: str,
) -> None:
    closed = Event()

    class CloseTrackedMemory(FakeMemory):
        def ask_stream(
            self,
            question: ContentInput,
            *,
            limit: int = 5,
            memory_type: MemoryCategory | None = None,
            reference_at: datetime | None = None,
            scope: RetrievalScope | None = None,
            answer_policy: AnswerPolicy = "strict",
        ) -> Generator[AnswerChunk, None, AnswerResult]:
            del question, limit, memory_type, reference_at, scope, answer_policy
            result = AnswerResult(answer="answer")
            try:
                yield AnswerChunk(text="answer")
                yield AnswerChunk(result=result)
                return result
            finally:
                closed.set()

    app = create_app(memory=CloseTrackedMemory())
    endpoint = next(
        route.original_route.endpoint
        for route in iter_route_contexts(app.routes)
        if isinstance(route.original_route, APIRoute) and route.path == "/v1/ask/stream"
    )
    never_disconnect = asyncio.Event()

    async def receive() -> Message:
        await never_disconnect.wait()
        return {"type": "http.disconnect"}

    request = Request(
        {"type": "http", "method": "POST", "path": "/v1/ask/stream", "headers": []},
        receive,
    )
    response = await endpoint(AnswerRequest(question="Where is it?"), request)

    async def send(message: Message) -> None:
        if message["type"] == failed_message:
            raise RuntimeError("transport send failed")

    response_scope = cast(
        Scope,
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": "/v1/ask/stream",
            "headers": [],
        },
    )
    with pytest.raises(RuntimeError, match="transport send failed"):
        await response(response_scope, receive, send)

    assert await asyncio.to_thread(closed.wait, 0.5)


@pytest.mark.asyncio
async def test_answer_stream_closes_after_disconnect_while_waiting_for_first_chunk() -> None:
    entered = Event()
    release = Event()
    closed = Event()

    def delayed_stream() -> Generator[AnswerChunk, None, AnswerResult]:
        try:
            entered.set()
            release.wait(timeout=2)
            yield AnswerChunk(text="late")
            return AnswerResult(answer="late")
        finally:
            closed.set()

    async def receive() -> dict[str, str]:
        return {"type": "http.disconnect"}

    connection = Request(
        {"type": "http", "method": "POST", "path": "/v1/ask/stream", "headers": []},
        receive,
    )
    worker = ThreadPoolExecutor(max_workers=1)
    stream = delayed_stream()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                streaming_module._first_chunk_or_disconnect(
                    stream,
                    connection=connection,
                    worker=worker,
                    context=copy_context(),
                ),
                timeout=0.5,
            )
        assert await asyncio.to_thread(entered.wait, 0.5)
        release.set()
        assert await asyncio.to_thread(closed.wait, 0.5)
    finally:
        release.set()
        worker.shutdown(wait=False)


@pytest.mark.asyncio
async def test_answer_stream_closes_when_first_chunk_task_is_cancelled() -> None:
    entered = Event()
    release = Event()
    closed = Event()
    wait_for_request = asyncio.Event()

    def delayed_stream() -> Generator[AnswerChunk, None, AnswerResult]:
        try:
            entered.set()
            release.wait(timeout=2)
            yield AnswerChunk(text="late")
            return AnswerResult(answer="late")
        finally:
            closed.set()

    async def receive() -> dict[str, str]:
        await wait_for_request.wait()
        return {"type": "http.request"}

    connection = Request(
        {"type": "http", "method": "POST", "path": "/v1/ask/stream", "headers": []},
        receive,
    )
    worker = ThreadPoolExecutor(max_workers=1)
    stream = delayed_stream()
    pending = asyncio.create_task(
        streaming_module._first_chunk_or_disconnect(
            stream,
            connection=connection,
            worker=worker,
            context=copy_context(),
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 0.5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        release.set()
        assert await asyncio.to_thread(closed.wait, 0.5)
    finally:
        release.set()
        worker.shutdown(wait=False)


def test_transport_trace_uses_the_route_template_instead_of_a_memory_id() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    secret_id = "customer-secret-123"

    with TestClient(
        create_app(memory=FakeMemory(), tracer=provider.get_tracer("test.rest"))
    ) as client:
        assert client.get(f"/v1/memories/{secret_id}").status_code == 200
    provider.shutdown()

    span = next(
        span for span in exporter.get_finished_spans() if span.name == "sensemem.http.request"
    )
    attributes = span.attributes or {}
    assert attributes["http.route"] == "/v1/memories/{memory_id}"
    assert secret_id not in repr(attributes)


def test_ordered_content_parts_map_to_public_inputs_without_exposing_asset_paths() -> None:
    memory = FakeMemory()
    image_data = base64.b64encode(b"png").decode()
    audio_data = base64.b64encode(b"wav").decode()
    video_data = base64.b64encode(b"video").decode()

    with TestClient(create_app(memory=memory)) as client:
        created = client.post(
            "/v1/memories",
            json={
                "content": [
                    {"type": "input_text", "text": "  At the station.  "},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_data}",
                    },
                    {
                        "type": "input_file",
                        "file_data": audio_data,
                        "media_type": "audio/wav",
                        "filename": "note.wav",
                    },
                    {
                        "type": "input_file",
                        "file_id": "asset_existing",
                        "media_type": "video/mp4",
                    },
                    {"type": "input_image", "file_id": "asset_existing_image"},
                ]
            },
        )
        searched = client.post(
            "/v1/search",
            json={
                "query": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_data}",
                    }
                ]
            },
        )
        answered = client.post(
            "/v1/ask",
            json={
                "question": [
                    {
                        "type": "input_file",
                        "file_url": f"data:video/mp4;base64,{video_data}",
                        "media_type": "video/mp4",
                        "filename": "clip.mp4",
                    }
                ]
            },
        )
        openapi = client.get("/openapi.json").json()

    assert created.status_code == 201
    assert searched.status_code == answered.status_code == 200
    added = memory.calls[0][1]
    assert isinstance(added, tuple)
    assert added[0] == "At the station."
    assert added[1] == Blob(b"png", "image/png")
    assert added[2] == Blob(b"wav", "audio/wav", "note.wav")
    assert added[3] == AssetRef(id="asset_existing", media_type="video/mp4")
    assert added[4] == AssetRef(id="asset_existing_image", modality=Modality.IMAGE)
    assert memory.calls[1][1] == (Blob(b"png", "image/png"),)
    assert memory.calls[2][1] == (Blob(b"video", "video/mp4", "clip.mp4"),)
    body = created.json()
    assert body["content"] == "Multimodal memory."
    assert body["modality"] == "image"
    assert body["assets"] == [
        {
            "id": "asset_image",
            "modality": "image",
            "media_type": "image/png",
            "size_bytes": 3,
            "sha256": "a" * 64,
            "name": "frame.png",
        }
    ]
    assert "path" not in openapi["components"]["schemas"]["AssetResponse"]["properties"]


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "input_text", "text": "memory", "unknown": True}],
        [
            {
                "type": "input_image",
                "image_url": "https://media.example/frame.png",
                "detail": "high",
            }
        ],
        [
            {
                "type": "input_image",
                "image_url": "https://media.example/frame.png",
                "file_id": "asset_image",
            }
        ],
        [{"type": "input_image", "image_url": "http://media.example/frame.png"}],
        [{"type": "input_file", "file_url": "file:///etc/passwd"}],
        [{"type": "input_file", "file_data": "not-base64", "media_type": "audio/wav"}],
        [{"type": "input_file", "file_data": "d2F2"}],
        [{"type": "input_file", "file_id": "asset_pdf", "media_type": "application/pdf"}],
        [{"type": "input_file", "path": "/etc/passwd"}],
    ],
)
def test_content_parts_reject_ambiguous_or_untrusted_sources_before_memory(
    content: object,
) -> None:
    memory = FakeMemory()

    with TestClient(create_app(memory=memory)) as client:
        response = client.post("/v1/memories", json={"content": content})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert memory.calls == []


def test_memory_routes_are_sync_for_fastapi_threadpool_execution() -> None:
    app = create_app(memory=FakeMemory())
    routes = [
        route.original_route
        for route in iter_route_contexts(app.routes)
        if isinstance(route.original_route, APIRoute) and (route.path or "").startswith("/v1/")
    ]

    assert routes
    assert len(routes) == 25
    assert {
        route.operation_id for route in routes if inspect.iscoroutinefunction(route.endpoint)
    } == {"askStream"}


@pytest.mark.parametrize("field", ["tenant_id", "user_id", "run_id"])
def test_old_isolation_fields_are_rejected_without_echoing_values(field: str) -> None:
    with TestClient(create_app(memory=FakeMemory())) as client:
        response = client.post(
            "/v1/memories",
            json={"content": "safe memory", field: "private-isolation-value"},
        )

    body = response.json()
    assert response.status_code == 422
    assert set(body) == ENVELOPE_FIELDS
    assert body["code"] == "validation_error"
    assert body["issues"][0]["location"][-1] == field
    assert body["trace_id"].startswith("trace_")
    assert "private-isolation-value" not in response.text


@pytest.mark.parametrize(
    ("path", "payload", "field"),
    [
        ("/v1/memories", {"content": "   "}, "content"),
        (
            "/v1/memories",
            {"content": "memory", "occurred_at": "2026-08-27T12:00:00"},
            "occurred_at",
        ),
        ("/v1/search", {"query": "memory", "limit": 101}, "limit"),
        ("/v1/events/event_1/zoom", {"start_ms": 100, "end_ms": 50}, "end_ms"),
    ],
)
def test_request_boundaries_are_strict(
    path: str,
    payload: dict[str, object],
    field: str,
) -> None:
    with TestClient(create_app(memory=FakeMemory())) as client:
        response = client.post(path, json=payload)

    assert response.status_code == 422
    location = response.json()["issues"][0]["location"]
    assert field in location or location == ["body"]


def test_search_rejects_a_reversed_occurrence_range_before_memory() -> None:
    memory = FakeMemory()
    with TestClient(create_app(memory=memory)) as client:
        response = client.post(
            "/v1/search",
            json={
                "query": "memory",
                "occurred_from": OCCURRED_UNTIL.isoformat(),
                "occurred_until": OCCURRED_FROM.isoformat(),
            },
        )

    assert response.status_code == 422
    assert "occurred_until must be later than occurred_from" in response.text
    assert memory.calls == []


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_code"),
    [
        (ValidationError("content is invalid"), 422, "validation_error"),
        (MemoryNotFoundError("memory is missing"), 404, "memory_not_found"),
        (ModelError("routing failed"), 502, "model_error"),
        (ModelOutputTruncatedError("answer was cut off"), 502, "model_output_truncated"),
        (StorageError("durable write failed"), 503, "storage_error"),
        (IndexUnavailableError("index rebuild failed"), 503, "index_unavailable"),
    ],
)
def test_public_errors_use_one_envelope_carrying_author_written_messages(
    failure: Exception,
    expected_status: int,
    expected_code: str,
) -> None:
    with TestClient(create_app(memory=FakeMemory(failure))) as client:
        response = client.get("/v1/memories/memory_1")

    assert response.status_code == expected_status
    assert response.json()["code"] == expected_code
    assert str(failure) in response.text


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_reason", "expected_retryable"),
    [
        (
            ModelError("answer backend is not configured", reason="backend_not_configured"),
            501,
            "backend_not_configured",
            False,
        ),
        (
            ModelError("model cannot embed video", reason="unsupported_modality"),
            422,
            "unsupported_modality",
            False,
        ),
        (ModelError("provider refused", reason="auth_failed"), 502, "auth_failed", False),
        (ModelError("provider is busy", reason="rate_limited"), 503, "rate_limited", True),
        (ModelError("provider timed out", reason="timeout"), 503, "timeout", True),
        (
            StorageError("schema is too new", reason="schema_unsupported"),
            500,
            "schema_unsupported",
            False,
        ),
        (
            StorageError("directory is busy", reason="data_dir_in_use"),
            503,
            "data_dir_in_use",
            True,
        ),
    ],
)
def test_status_follows_whether_the_same_call_can_ever_succeed(
    failure: Exception,
    expected_status: int,
    expected_reason: str,
    expected_retryable: bool,
) -> None:
    with TestClient(create_app(memory=FakeMemory(failure))) as client:
        response = client.get("/v1/memories/memory_1")

    body = response.json()
    assert response.status_code == expected_status
    assert body["reason"] == expected_reason
    assert body["retryable"] is expected_retryable
    assert (response.headers.get("Retry-After") is not None) is (
        expected_retryable and expected_status == 503
    )


@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [
        (ModelError("asset exceeds the request budget", reason="payload_too_large"), 413),
        (StorageError("failed to read memory", reason="io_failed"), 500),
    ],
)
def test_one_reason_answers_with_one_status(failure: Exception, expected_status: int) -> None:
    with TestClient(create_app(memory=FakeMemory(failure))) as client:
        response = client.get("/v1/memories/memory_1")

    assert response.status_code == expected_status
    assert response.json()["retryable"] is False
    assert response.headers.get("Retry-After") is None


def test_health_reports_the_live_composition() -> None:
    memory = FakeMemory()
    with TestClient(create_app(memory=memory)) as client:
        body = client.get("/healthz").json()

    assert body["status"] == "ok"
    assert body["capabilities"] == {
        "embedding": ["audio", "image", "text", "video"],
        "embedding_model": "test-omni",
        "embedding_space": "space_1",
        "embedding_dimension": 1024,
        "embedding_routes": CAPABILITIES.document()["embedding_routes"],
        "generation": ["text"],
        "generation_routes": [["text"]],
        "transcription": [],
        "vision": [],
        "face": [],
        "reranking": [],
        "reranking_model": None,
        "generation_model": "qwen3-omni",
        "transcription_space": None,
        "vision_model": None,
        "face_model": None,
        "speaker_recognition": True,
        "operations": [
            "apply_retention",
            "ask",
            "browse_timeline",
            "compact_events",
            "live_window",
            "operate",
            "search_events",
            "zoom_in",
        ],
    }


def test_health_reads_the_injected_memory_rather_than_a_captured_snapshot() -> None:
    memory = FakeMemory()
    memory.declared = MemoryCapabilities(
        embedding=frozenset({Modality.TEXT}),
        embedding_model="text-embedder",
        embedding_space="space_2",
        embedding_dimension=8,
    )

    with TestClient(create_app(memory=memory)) as client:
        body = client.get("/healthz").json()

    assert body["capabilities"]["embedding_space"] == "space_2"
    assert body["capabilities"]["embedding"] == ["text"]
    assert body["capabilities"]["speaker_recognition"] is False


def test_error_envelope_reports_reason_stage_and_subject() -> None:
    failure = ModelError(
        "local media asset is unavailable",
        reason="asset_unavailable",
        stage="embed",
        subject="asset_image",
    )
    with TestClient(create_app(memory=FakeMemory(failure))) as client:
        body = client.get("/v1/memories/memory_1").json()

    assert set(body) == ENVELOPE_FIELDS
    assert body["reason"] == "asset_unavailable"
    assert body["stage"] == "embed"
    assert body["subject"] == "asset_image"
    assert body["retryable"] is False


def test_storage_subjects_stay_out_of_unauthenticated_responses() -> None:
    failure = StorageError(
        "the data directory is already in use by another live SenseMem instance",
        reason="data_dir_in_use",
        stage="open",
        subject="/srv/private/sensemem",
    )
    with TestClient(create_app(memory=FakeMemory(failure))) as client:
        response = client.get("/v1/memories/memory_1")

    assert response.json()["subject"] is None
    assert "/srv/private/sensemem" not in response.text


def test_list_default_page_size_matches_the_sdk() -> None:
    memory = FakeMemory()
    with TestClient(create_app(memory=memory)) as client:
        client.get("/v1/memories")

    assert memory.calls == [("list", 100, None)]


def test_delete_reports_whether_the_memory_existed() -> None:
    memory = FakeMemory()
    memory.deleted = False
    with TestClient(create_app(memory=memory)) as client:
        response = client.delete("/v1/memories/memory_1")

    assert response.status_code == 200
    assert response.json() == {"deleted": False}


def test_unexpected_and_framework_errors_keep_the_flat_envelope(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(memory=FakeMemory(RuntimeError("private implementation detail")))
    with TestClient(app, raise_server_exceptions=False) as client:
        failed = client.get("/v1/memories/memory_1")
        missing = client.get("/v1/does-not-exist")

    assert failed.status_code == 500
    assert failed.json()["code"] == "internal_error"
    assert "private implementation detail" not in failed.text
    assert "private implementation detail" not in caplog.text
    records = [record for record in caplog.records if record.name == "sensemem.api.errors"]
    assert len(records) == 1
    assert records[0].__dict__["trace_id"] == failed.json()["trace_id"]
    assert records[0].exc_info is None
    assert missing.status_code == 404
    assert missing.json()["code"] == "not_found"
    assert set(missing.json()) == ENVELOPE_FIELDS


def test_size_limit_runs_before_body_parsing() -> None:
    memory = FakeMemory()
    app = create_app(memory=memory)

    with TestClient(app) as client:
        malformed = client.post("/v1/memories", content=b"{")
        oversized = client.post(
            "/v1/memories",
            content=b"",
            headers={"Content-Length": str(8 * 1024 * 1024 + 1)},
        )

    assert malformed.status_code == 422
    assert malformed.json()["code"] == "validation_error"
    assert oversized.status_code == 413
    assert oversized.json()["code"] == "request_too_large"
    assert memory.calls == []


def test_search_keeps_its_default_shape_and_explains_an_empty_result() -> None:
    memory = FakeMemory()

    with TestClient(create_app(memory=memory)) as client:
        plain = client.post("/v1/search", json={"query": "toolbox"})
        explained = client.post("/v1/search", json={"query": "toolbox", "explain": True})

    assert plain.status_code == 200
    assert plain.json()["hits"][0]["id"] == "memory_1"
    assert plain.json()["trace"] is None
    assert explained.status_code == 200
    body = explained.json()
    assert body["hits"] == []
    assert body["trace"]["ambiguous"] is True
    assert body["trace"]["candidate_limit"] == 50
    assert body["trace"]["exhaustive"] is True
    assert body["trace"]["candidates"] == [
        {
            "memory_id": "memory_1",
            "index_ids": ["index_1"],
            "dense_relevance": 0.42,
            "dense_confidence": None,
            "lexical_relevance": None,
            "lexical_rerank_bonus": None,
            "lexical_match": False,
            "gate_relevance": 0.31,
            "base_relevance": None,
            "reinforcement_factor": None,
            "temporal_factor": None,
            "retention_factor": None,
            "final_score": 0.4,
            "reranking_score": None,
            "rank": None,
            "rejected_by": "minimum_relevance",
        }
    ]
    assert memory.calls == [
        ("search", "toolbox", 10, None, None, None, None),
        ("search", "toolbox", 10, None, None, None, None),
    ]


def test_capture_and_settle_routes_reach_the_sdk() -> None:
    memory = FakeMemory()

    with TestClient(create_app(memory=memory)) as client:
        captured = client.post(
            "/v1/memories/capture",
            json={"content": "The spare key is in the blue toolbox.", "metadata": {"room": "hall"}},
        )
        settled = client.post(
            "/v1/memories/settle",
            json={"limit": 10, "max_attempts": 5, "memory_ids": ["memory_1", "memory_2"]},
        )
        settled_defaults = client.post("/v1/memories/settle", json={})

    assert captured.status_code == 201
    assert captured.json()["content"] == "The spare key is in the blue toolbox."
    assert settled.status_code == 200
    assert settled.json() == {"settled": 2}
    assert settled_defaults.json() == {"settled": 2}
    assert memory.calls == [
        (
            "capture",
            "The spare key is in the blue toolbox.",
            None,
            None,
            {"room": "hall"},
            MemoryCategory.SEMANTIC,
        ),
        ("settle", 10, 5, ("memory_1", "memory_2")),
        ("settle", 100, 3, None),
    ]


def test_answer_requests_carry_the_caller_chosen_answer_policy() -> None:
    memory = FakeMemory()
    with TestClient(create_app(memory=memory)) as client:
        default = client.post("/v1/ask", json={"question": "What color is it?"})
        chosen = client.post(
            "/v1/ask",
            json={"question": "What color is it?", "answer_policy": "best_effort"},
        )
        rejected = client.post(
            "/v1/ask",
            json={"question": "What color is it?", "answer_policy": "guess"},
        )

    assert default.status_code == 200
    assert chosen.status_code == 200
    assert rejected.status_code == 422
    assert [call[-1] for call in memory.calls if call[0] == "ask"] == ["strict", "best_effort"]
