"""Borrowed benchmark plugins retain the SDK's declared contracts and shared ownership."""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from typing import Literal, cast

import pytest

from sensemem import (
    AnswerPolicy,
    AnswerResult,
    AssetRef,
    GenerationRouter,
    MemoryComposition,
    MemoryPlugins,
    MemorySettings,
    MemorySpec,
    Modality,
    ModelInput,
    SearchHit,
    SpeechAnalysis,
)
from sensemem.benchmarks import eval_backends
from sensemem.benchmarks.eval_adapters import MemoryItem
from sensemem.benchmarks.eval_backends import BackendPool, _BorrowedSpeechBackend
from sensemem.benchmarks.model_config import ModelConfig
from sensemem.benchmarks.quality_support import FixtureEmbedder
from sensemem.models.base import GenerationRoutingBackend


@pytest.mark.parametrize("slot", ("answerer", "reranker"))
async def test_model_slots_execute_through_the_sdk_without_closing_the_pool_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    slot: Literal["answerer", "reranker"],
) -> None:
    calls: list[str] = []
    closed: list[bool] = []

    class Backend:
        generation_capabilities = frozenset({Modality.TEXT})
        generation_model = "generation-fixture-v1"
        reranking_capabilities = frozenset({Modality.TEXT})
        reranking_model = "rerank-fixture-v1"

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            del question, answer_policy, exhaustive
            calls.append("answerer")
            return AnswerResult("Answered from fixture.", hits=tuple(hits))

        def rerank(self, query: ModelInput, documents: Sequence[ModelInput]) -> tuple[float, ...]:
            del query
            calls.append("reranker")
            return tuple(1.0 for _ in documents)

        def close(self) -> None:
            closed.append(True)

    backend = Backend()
    plugins = MemoryPlugins(
        embedder=FixtureEmbedder(),
        answerer=backend if slot == "answerer" else None,
        reranker=backend if slot == "reranker" else None,
    )
    resolved = MemoryComposition(tmp_path, plugins, MemorySettings(minimum_relevance=0))
    monkeypatch.setattr(eval_backends, "build_memory_composition", lambda _config: resolved)
    pool = eval_backends.BackendPool(
        ModelConfig(),
        memory_config=MemorySpec.model_validate({"embedding": {"provider": "openai"}}),
    )
    try:
        async with pool.memory(tmp_path / "unit") as memory:
            await memory.add("blue toolbox")
            await memory.add("red hammer")
            if slot == "answerer":
                await memory.ask("what color is the toolbox?")
            else:
                await memory.search("toolbox")
        assert slot in calls
        assert closed == []
    finally:
        pool.close()
    assert closed == [True]


async def test_borrowed_generation_router_preserves_routes_and_nested_model_ownership(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    answered: list[str] = []
    closed: list[str] = []

    class Answerer:
        def __init__(self, name: str, capabilities: frozenset[Modality]) -> None:
            self.name = name
            self.generation_capabilities = capabilities

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: AnswerPolicy = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            answered.append(self.name)
            return AnswerResult("blue", tuple(hits))

        def close(self) -> None:
            closed.append(self.name)

    text = Answerer("text", frozenset({Modality.TEXT}))
    image = Answerer("image", frozenset({Modality.TEXT, Modality.IMAGE}))
    router = GenerationRouter((text, image))
    resolved = MemoryComposition(
        tmp_path,
        MemoryPlugins(embedder=FixtureEmbedder(), answerer=router),
        MemorySettings(minimum_relevance=0),
    )
    monkeypatch.setattr(eval_backends, "build_memory_composition", lambda _config: resolved)
    pool = eval_backends.BackendPool(
        ModelConfig(),
        memory_config=MemorySpec.model_validate({"embedding": {"provider": "openai"}}),
    )
    assert pool._plugins.answerer is router
    assert isinstance(pool._plugins.answerer, GenerationRoutingBackend)
    try:
        async with pool.memory(tmp_path / "unit") as memory:
            assert memory.capabilities.generation_routes == router.generation_routes
            await memory.add("The toolbox is blue.")
            assert (await memory.ask("What color is the toolbox?")).answer == "blue"
        assert answered == ["text"]
        assert closed == []
    finally:
        pool.close()
    assert sorted(closed) == ["image", "text"]


def test_backend_pool_drains_speech_prefetch_before_closing_its_model(tmp_path: Path) -> None:
    """Pool shutdown waits for running work, cancels queued work, and rejects later work."""
    analysis_started = Event()
    release_analysis = Event()
    analysis_finished = Event()
    model_closed = Event()
    close_returned = Event()
    queued_cancelled = Event()
    calls: list[tuple[str, ...]] = []
    lifecycle: list[str] = []

    class Backend:
        transcription_capabilities = frozenset({Modality.AUDIO})

        def analyze(self, assets: Sequence[AssetRef]) -> tuple[SpeechAnalysis, ...]:
            calls.append(tuple(asset.id for asset in assets))
            analysis_started.set()
            if not release_analysis.wait(timeout=2):
                raise RuntimeError("test did not release the running speech analysis")
            analysis_finished.set()
            lifecycle.append("analysis finished")
            return tuple(SpeechAnalysis((), ()) for _asset in assets)

        def close(self) -> None:
            lifecycle.append("model closed")
            model_closed.set()

        transcription_model = "fixture"
        transcription_space = "fixture:v1"

    class Composition:
        def __init__(self, backend: Backend) -> None:
            self._backend = backend

        def close(self) -> None:
            self._backend.close()

    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    first_id = sha256(first.read_bytes()).hexdigest()
    second_id = sha256(second.read_bytes()).hexdigest()

    backend = Backend()
    borrowed = _BorrowedSpeechBackend(backend)
    pool = object.__new__(BackendPool)
    pool._description_cache = None
    pool._composition = cast(MemoryComposition, Composition(backend))
    pool._plugins = cast(MemoryPlugins, SimpleNamespace(transcriber=borrowed))

    borrowed.prefetch((MemoryItem("first", (first,)),))
    assert analysis_started.wait(timeout=1)
    borrowed.prefetch((MemoryItem("second", (second,)),))
    queued = borrowed._ahead[second_id]

    def note_cancellation() -> None:
        if queued.cancelled():
            queued_cancelled.set()

    def close_pool() -> None:
        pool.close()
        close_returned.set()

    queued.add_done_callback(lambda _future: note_cancellation())
    closing = Thread(target=close_pool)
    closing.start()
    try:
        assert not model_closed.wait(timeout=0.1)
        assert queued_cancelled.wait(timeout=1)
        assert queued.cancelled()
    finally:
        release_analysis.set()
        closing.join(timeout=2)
        borrowed._ahead_worker.shutdown(wait=True, cancel_futures=True)

    assert not closing.is_alive()
    assert analysis_finished.is_set()
    assert model_closed.is_set()
    assert close_returned.is_set()
    assert calls == [(first_id,)]
    assert lifecycle == ["analysis finished", "model closed"]
    with pytest.raises(RuntimeError):
        borrowed.prefetch((MemoryItem("after-close", (first,)),))
