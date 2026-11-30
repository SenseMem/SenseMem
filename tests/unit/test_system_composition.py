"""Cross-plane contracts for perception, recall, generation, and concurrency."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from fixtures.routing import ALL, Answerer, Describer, Embedder, RecordingAnswerer, Transcriber

from sensemem import (
    AssetRef,
    Blob,
    GenerationRouter,
    Memory,
    MemorySettings,
    Modality,
    ModelError,
    ModelInput,
    RetrievalMode,
    SentenceTransformersEmbedder,
    StreamInput,
)


@pytest.mark.parametrize("media_type", ("audio/wav", "video/mp4"))
@pytest.mark.parametrize("native", (False, True))
def test_lexical_media_query_uses_the_same_transcript_as_ingestion(
    tmp_path: Path,
    media_type: str,
    native: bool,
) -> None:
    with Memory(
        tmp_path,
        embedder=Embedder(ALL) if native else Embedder(),
        transcriber=Transcriber(),
        answerer=Answerer(),
        settings=MemorySettings(
            retrieval_mode=RetrievalMode.LEXICAL, minimum_relevance=0, ambiguity_margin=0
        ),
    ) as memory:
        source = memory.add(Blob(b"source", media_type))
        assert memory.search(Blob(b"query", media_type)).hits[0].id == source.id
        assert memory.ask(Blob(b"question", media_type)).hits[0].id == source.id
        assert memory.list().items == (memory.get(source.id),)


def test_router_uses_stored_captions_when_the_perception_plugin_is_not_loaded(
    tmp_path: Path,
) -> None:
    with Memory(tmp_path, embedder=Embedder(ALL), vision_describer=Describer()) as memory:
        source = memory.add(Blob(b"source", "image/png"))
    reader = RecordingAnswerer(frozenset({Modality.TEXT}))
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        answerer=GenerationRouter((reader,)),
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        assert memory.ask("ALPHA-947").hits[0].id == source.id
        assert "registration desk" in reader.evidence[0][0].content
        assert reader.evidence[0][0].assets == ()


@pytest.mark.parametrize("media_type", ("image/png", "video/mp4"))
def test_lexical_visual_query_prepares_text_even_for_a_native_embedder(
    tmp_path: Path,
    media_type: str,
) -> None:
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        vision_describer=Describer(),
        answerer=Answerer(),
        settings=MemorySettings(
            retrieval_mode=RetrievalMode.LEXICAL, minimum_relevance=0, ambiguity_margin=0
        ),
    ) as memory:
        source = memory.add(Blob(b"source", media_type))
        assert memory.search(Blob(b"query", media_type)).hits[0].id == source.id
        assert memory.ask(Blob(b"context query", media_type)).hits[0].id == source.id


def test_partial_visual_derivation_does_not_hide_another_missing_asset(tmp_path: Path) -> None:
    class RetryDescriber(Describer):
        def describe(self, inputs: Sequence[ModelInput]) -> tuple[str, ...]:
            self.calls += 1
            if self.calls == 2:
                raise ModelError("transient fixture failure")
            return ("ALPHA-947 registration desk",) * len(inputs)

    describer = RetryDescriber()
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        vision_describer=describer,
        answerer=Answerer(),
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        first, second = Blob(b"first", "image/png"), Blob(b"second", "image/png")
        memory.add(first)
        combined = memory.add((first, second))
        assert memory.ask("ALPHA-947", limit=10).answer
        assert describer.calls == 3
        # Answer-time recovery is temporary; it does not rewrite the source observation.
        assert memory.get(combined.id).content == combined.content


def test_atomic_query_routing_retains_all_text_parts(tmp_path: Path) -> None:
    class Matrix:
        def __init__(self, values: list[object]) -> None:
            self.values = values

        def tolist(self) -> object:
            return [[0.0, 1.0] if "blue" in str(value) else [1.0, 0.0] for value in self.values]

    class Encoder:
        def supports(self, modality: str | tuple[str, ...]) -> bool:
            return modality in ("text", "image")

        def get_embedding_dimension(self) -> int:
            return 2

        def encode_query(self, sentences: list[object], **kwargs: object) -> Matrix:
            return Matrix(sentences)

        def encode_document(self, sentences: list[object], **kwargs: object) -> Matrix:
            return Matrix(sentences)

    embedder = SentenceTransformersEmbedder(Encoder(), model_id="system-atomic", revision="a" * 40)
    with Memory(
        tmp_path,
        embedder=embedder,
        settings=MemorySettings(
            retrieval_mode=RetrievalMode.DENSE, minimum_relevance=0.8, ambiguity_margin=0
        ),
    ) as memory:
        source = memory.add("blue code")
        assert (
            memory.search(("primary", "blue code", Blob(b"query", "image/png"))).hits[0].id
            == source.id
        )


def test_unrelated_audio_fallback_does_not_describe_native_query_images(tmp_path: Path) -> None:
    describer = Describer()
    with Memory(
        tmp_path,
        embedder=Embedder(frozenset({Modality.TEXT, Modality.IMAGE})),
        transcriber=Transcriber(),
        vision_describer=describer,
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        memory.add("ALPHA-947")
        assert memory.search(
            ("ALPHA-947", Blob(b"image", "image/png"), Blob(b"voice", "audio/wav"))
        ).hits
        assert describer.calls == 0


def test_video_question_keeps_both_speech_and_visual_representations(tmp_path: Path) -> None:
    class Words(Transcriber):
        def transcribe(self, assets: Sequence[AssetRef]) -> tuple[str, ...]:
            return ("The speaker says hello.",) * len(assets)

    reader = RecordingAnswerer(frozenset({Modality.TEXT}))
    with Memory(
        tmp_path,
        embedder=Embedder(ALL),
        transcriber=Words(),
        vision_describer=Describer(),
        answerer=reader,
        settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
    ) as memory:
        memory.add("ALPHA-947")
        assert memory.ask(("ALPHA-947", Blob(b"video", "video/mp4"))).answer
        assert "speaker says hello" in reader.inputs[0].text
        assert "registration desk" in reader.inputs[0].text


def test_empty_transcript_does_not_silently_satisfy_media_fallback(tmp_path: Path) -> None:
    class Silence(Transcriber):
        def transcribe(self, assets: Sequence[AssetRef]) -> tuple[str, ...]:
            return ("",) * len(assets)

    with Memory(tmp_path, embedder=Embedder(), transcriber=Silence()) as memory:
        with pytest.raises(ModelError) as failure:
            memory.add(("meeting", Blob(b"silent-video", "video/mp4")))
        assert failure.value.reason == "unsupported_modality"
        assert memory.list().items == ()


def test_supplied_audio_transcript_does_not_cover_a_second_video_asset(tmp_path: Path) -> None:
    class Counting(Transcriber):
        def __init__(self) -> None:
            self.calls: list[tuple[AssetRef, ...]] = []

        def transcribe(self, assets: Sequence[AssetRef]) -> tuple[str, ...]:
            self.calls.append(tuple(assets))
            return super().transcribe(assets)

    transcriber = Counting()
    with Memory(tmp_path, embedder=Embedder(), transcriber=transcriber) as memory:
        (source,) = memory.add_stream(
            (
                StreamInput(
                    (Blob(b"audio", "audio/wav"), Blob(b"video", "video/mp4")),
                    transcript="provided words",
                ),
            )
        )
        assert "provided words" in source.content and "ALPHA-947" in source.content
        assert [[asset.modality for asset in batch] for batch in transcriber.calls] == [
            [Modality.VIDEO]
        ]
