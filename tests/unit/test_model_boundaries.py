"""Completion, generation budgets, and host-authorized memory mutation boundaries."""

import json
from pathlib import Path

import httpx2 as httpx
import pytest
from _feature_support import TinyEmbedder
from fixtures.openai import sdk_client as _sdk_client
from fixtures.openai import search_hit as _search_hit
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from sensemem import Memory, MemorySettings, ModelError, ModelInput, ValidationError
from sensemem._telemetry import model_span
from sensemem.models.openai_completion import OpenAICompletion


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish", [None, "tool_calls"])
def test_incomplete_answer_never_succeeds(tmp_path: Path, stream: bool, finish: str | None) -> None:
    def respond(_request: httpx.Request) -> httpx.Response:
        choice: dict[str, object] = {"index": 0, "finish_reason": finish}
        if stream:
            choice["delta"] = {"content": "An unfinished answer"}
            body = f"data: {json.dumps({'choices': [choice]})}\n\n"
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        choice["message"] = {"content": "An unfinished answer"}
        return httpx.Response(200, json={"choices": [choice]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        adapter = OpenAICompletion(_sdk_client(transport))
        if not stream:
            with pytest.raises(ModelError) as failure:
                adapter.answer(ModelInput(text="What happened?"), (_search_hit(),))
            assert failure.value.reason == "response_invalid"
            return
        with Memory(
            tmp_path,
            embedder=TinyEmbedder(),
            answerer=adapter,
            settings=MemorySettings(minimum_relevance=0),
        ) as memory:
            source = memory.add("A meeting happened.")
            with pytest.raises(ModelError) as failure:
                memory.ask("What happened?")
            assert failure.value.reason == "response_invalid"
            assert memory.get(source.id) == source


@pytest.mark.parametrize(
    "field", ["max_tokens", "max_completion_tokens", "max_output_tokens", "temperature", "seed"]
)
def test_extra_body_cannot_replace_owned_generation_controls(field: str) -> None:
    with pytest.raises(ValidationError):
        OpenAICompletion(generation_model="compatible-model", generation_extra_body={field: 1})


@pytest.mark.parametrize("limit", [True, 0, -1])
def test_media_diagnosis_rejects_invalid_budgets(limit: int) -> None:
    with pytest.raises(ValidationError, match="generation_media_max_tokens"):
        OpenAICompletion(generation_media_max_tokens=limit)


@pytest.mark.parametrize(
    "global_limit,media_limit,expected",
    [(None, 8192, None), (None, 12000, None), (2000, 8192, 2000), (12000, 8192, 8192)],
)
def test_reasoning_media_diagnosis_caps_only_a_configured_output_limit(
    global_limit: int | None, media_limit: int, expected: int | None
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content).get("max_completion_tokens") == expected
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"index": 0, "message": {"content": '{"requests":[]}'}, "finish_reason": "stop"}
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        adapter = OpenAICompletion(
            _sdk_client(transport),
            generation_max_tokens=global_limit,
            generation_media_max_tokens=media_limit,
        )
        assert adapter.select_media({}, count=1, max_items=1) == ()


def test_truncated_diagnosis_is_observable_without_losing_the_text_fallback() -> None:
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "message": {"content": ""}, "finish_reason": "length"}]},
        )

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        with (
            httpx.Client(transport=httpx.MockTransport(respond)) as transport,
            model_span(provider.get_tracer(__name__), "diagnosis", attributes={}),
        ):
            adapter = OpenAICompletion(_sdk_client(transport))
            assert adapter.select_media({}, count=1, max_items=1) == ()
        diagnosis = next(
            span for span in exporter.get_finished_spans() if span.name.endswith("media_diagnosis")
        )
        assert diagnosis.attributes is not None
        assert diagnosis.attributes["sensemem.grounding.media_diagnosis.truncated"] is True
        assert diagnosis.attributes["sensemem.grounding.media_diagnosis.valid"] is False
    finally:
        provider.shutdown()
