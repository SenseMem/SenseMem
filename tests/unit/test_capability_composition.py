"""Specialized native backends compose through the SDK and preserve ownership."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from fixtures.routing import ALL, TEXT, Answerer, Embedder

from sensemem import (
    AnswerPolicy,
    AnswerResult,
    AssetRef,
    Blob,
    EmbeddingRouter,
    EvidenceGeneration,
    GenerationRouter,
    Memory,
    MemorySettings,
    Modality,
    ModelInput,
    SearchHit,
    ValidationError,
)


class RecordingAnswerer(Answerer):
    def __init__(self, modalities: frozenset[Modality]) -> None:
        self.generation_capabilities = modalities
        self.inputs: list[ModelInput] = []
        self.evidence: list[tuple[SearchHit, ...]] = []
        self.closed = 0

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        self.inputs.append(question)
        self.evidence.append(tuple(hits))
        return super().answer(question, hits, answer_policy=answer_policy, exhaustive=exhaustive)

    def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize("modality", (Modality.TEXT, Modality.IMAGE, Modality.VIDEO))
def test_generation_selects_the_native_route_for_the_question(
    tmp_path: Path, modality: Modality
) -> None:
    backends = tuple(
        RecordingAnswerer(TEXT | {value})
        for value in (
            Modality.TEXT,
            Modality.IMAGE,
            Modality.VIDEO,
        )
    )
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        answerer=GenerationRouter(backends),
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        memory.add("ALPHA-947")
        question = (
            "ALPHA-947"
            if modality is Modality.TEXT
            else (
                "ALPHA-947",
                Blob(b"question", "image/png" if modality is Modality.IMAGE else "video/mp4"),
            )
        )
        assert memory.ask(question).answer
        selected = {Modality.TEXT: 0, Modality.IMAGE: 1, Modality.VIDEO: 2}[modality]
        assert [len(item.inputs) for item in backends] == [
            int(index == selected) for index in range(3)
        ]
    assert [item.closed for item in backends] == [1, 1, 1]


def test_text_question_routes_on_visual_evidence_too(tmp_path: Path) -> None:
    text, visual = RecordingAnswerer(TEXT), RecordingAnswerer(TEXT | {Modality.IMAGE})
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        answerer=GenerationRouter((text, visual)),
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        record = memory.add(("ALPHA-947", Blob(b"source", "image/png")))
        assert memory.ask("ALPHA-947").hits[0].id == record.id
        assert not text.inputs and len(visual.inputs) == 1


def test_embedding_composition_refuses_incompatible_spaces() -> None:
    class OtherDimensionSameSpace(Embedder):
        embedding_dimension = 16

    with pytest.raises(ValidationError, match="conflicting dimensions"):
        EmbeddingRouter((Embedder(), OtherDimensionSameSpace()))


def test_nested_generation_routes_select_leaf_and_close_shared_resources_once() -> None:
    backend = RecordingAnswerer(TEXT)
    visual = RecordingAnswerer(TEXT | {Modality.IMAGE})
    router = GenerationRouter((GenerationRouter((backend, visual)), EvidenceGeneration(backend)))
    assert router.select(ModelInput("text"), ()) is backend
    router.close()
    assert backend.closed == visual.closed == 1


def test_enrichment_is_independent_of_the_generation_provider(tmp_path: Path) -> None:
    class Enricher:
        def enrich(self, assets: Sequence[AssetRef]) -> dict[str, dict[str, object]]:
            return {asset.id: {"untrusted": True, "fixture": "source context"} for asset in assets}

        def close(self) -> None:
            pass

    backend = RecordingAnswerer(TEXT | {Modality.IMAGE})
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        answerer=EvidenceGeneration(backend, enricher=Enricher()),
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        memory.add(("ALPHA-947", Blob(b"source", "image/png")))
        assert memory.ask("ALPHA-947").answer
        assert next(iter(backend.inputs[0].source_metadata.values()))["fixture"] == "source context"
