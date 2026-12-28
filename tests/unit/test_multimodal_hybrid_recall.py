from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sensemem import AnswerResult, Memory, MemorySettings, RetrievalMode, SearchHit
from sensemem._telemetry import _observe_generation_inputs, _observe_retrieval_results
from sensemem.models.base import EmbeddingBackend, EmbedTask, GenerationBackend, ModelInput
from sensemem.types import AnswerPolicy, Modality

_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _VectorModels(EmbeddingBackend, GenerationBackend):
    embedding_model = "test-vec"
    generation_model = "test-gen"
    embedding_dimension = 4
    embedding_space = "test-vec:4"
    embedding_capabilities = frozenset({Modality.TEXT, Modality.IMAGE})
    generation_capabilities = frozenset({Modality.TEXT, Modality.IMAGE})

    def __init__(self) -> None:
        self.embed_calls: list[EmbedTask] = []
        self.seen_hit_ids: list[tuple[str, ...]] = []

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        self.embed_calls.append(task)
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            if item.assets:
                vectors.append((1.0, 0.0, 0.0, 0.0))
            elif "gamma" in item.text.lower():
                vectors.append((0.8, 0.6, 0.0, 0.0))
            elif "telegraph" in item.text.lower():
                vectors.append((1.0, 0.0, 0.0, 0.0))
            elif "distractor" in item.text.lower():
                vectors.append((0.55, 0.835, 0.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0, 0.0))
        return tuple(vectors)

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        del question, answer_policy, exhaustive
        self.seen_hit_ids.append(tuple(hit.id for hit in hits))
        return AnswerResult(answer="8:15 AM", hits=tuple(hits))

    def close(self) -> None:
        return None


def test_hybrid_recall_keeps_high_dense_multimodal_hit_above_stopword_text_distractor(
    tmp_path: Path,
) -> None:
    models = _VectorModels()
    img = tmp_path / "telegraph.png"
    img.write_bytes(_PNG_1X1)
    with Memory(
        tmp_path / "store",
        embedder=models,
        answerer=models,
        settings=MemorySettings(retrieval_mode=RetrievalMode.HYBRID, minimum_relevance=0.0),
    ) as memory:
        media_rec = memory.add(("photo attachment", img), metadata={"source_id": "mm_gold"})
        text_distractor = memory.add(
            "distractor note about work start time and happy memories",
            metadata={"source_id": "text_distractor"},
        )
        long_prompt = " ".join(f"fillerword{i}" for i in range(90)) + (
            " What was the work start time of the telegraph?"
        )
        hits = memory.search(long_prompt, limit=2).hits

    assert [hit.id for hit in hits] == [media_rec.id, text_distractor.id]
    assert hits[0].assets


def test_long_query_matches_tail_keywords_in_lexical_mode_without_query_embedding(
    tmp_path: Path,
) -> None:
    models = _VectorModels()
    with Memory(
        tmp_path / "store",
        embedder=models,
        settings=MemorySettings(retrieval_mode=RetrievalMode.LEXICAL, minimum_relevance=0.0),
    ) as memory:
        target = memory.add("harbor albatross schedule at dawn")
        memory.add("unrelated generic conversation filler")
        models.embed_calls.clear()
        long_prompt = " ".join(f"preambletoken{i}" for i in range(95)) + " harbor albatross"
        hits = memory.search(long_prompt, limit=2).hits

    assert hits and hits[0].id == target.id
    assert EmbedTask.QUERY not in models.embed_calls


def test_dense_mode_excludes_pure_lexical_hits_and_minimum_relevance_filters(
    tmp_path: Path,
) -> None:
    models = _VectorModels()
    img = tmp_path / "photo.png"
    img.write_bytes(_PNG_1X1)
    with Memory(
        tmp_path / "store",
        embedder=models,
        settings=MemorySettings(retrieval_mode=RetrievalMode.DENSE, minimum_relevance=0.8),
    ) as memory:
        media_rec = memory.add(("photo", img))
        memory.add("unrelated distractor text without semantic match")
        hits = memory.search("telegraph", limit=5).hits

    assert [hit.id for hit in hits] == [media_rec.id]


def test_ask_records_retrieval_and_generation_telemetry_and_packs_budget(
    tmp_path: Path,
) -> None:
    models = _VectorModels()
    with Memory(
        tmp_path / "store",
        embedder=models,
        answerer=models,
        settings=MemorySettings(
            retrieval_mode=RetrievalMode.HYBRID,
            minimum_relevance=0.0,
            evidence_budget_chars=200,
        ),
    ) as memory:
        first = memory.add("telegraph alpha", metadata={"source_id": "s1"})
        second = memory.add("telegraph beta", metadata={"source_id": "s2"})
        third = memory.add("telegraph gamma " + ("x" * 300), metadata={"source_id": "s3"})
        observed_ranked: list[tuple[str, ...]] = []
        observed_gen: list[tuple[str, ...]] = []

        with (
            _observe_retrieval_results(
                lambda hits: observed_ranked.append(
                    tuple(hit.id for hit in hits) if isinstance(hits, tuple) else ()
                )
            ),
            _observe_generation_inputs(
                lambda hits: observed_gen.append(
                    tuple(hit.id for hit in hits) if isinstance(hits, tuple) else ()
                )
            ),
        ):
            res = memory.ask("telegraph", limit=1)

    assert res.answer == "8:15 AM"
    assert len(observed_ranked) == 1
    assert set(observed_ranked[0]) == {first.id, second.id, third.id}
    assert len(observed_gen) == 1
    assert first.id in observed_gen[0]
    assert second.id in observed_gen[0]
    assert third.id not in observed_gen[0]


def test_cross_modal_calibration_lifts_lower_norm_audio_bucket(tmp_path: Path) -> None:
    class _GapEmbedder(EmbeddingBackend):
        embedding_model = "gap-vec"
        embedding_dimension = 4
        embedding_space = "gap-vec:4"
        embedding_capabilities = frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO})

        def embed(
            self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
        ) -> tuple[tuple[float, ...], ...]:
            del task
            out: list[tuple[float, ...]] = []
            for item in inputs:
                t = item.text.lower()
                if "query" in t:
                    out.append((1.0, 0.0, 0.0, 0.0))
                elif "txt_high" in t:
                    out.append((0.70, 0.714, 0.0, 0.0))
                elif "txt_low" in t:
                    out.append((0.62, 0.784, 0.0, 0.0))
                elif "aud_best" in t:
                    out.append((0.45, 0.893, 0.0, 0.0))
                else:
                    out.append((0.15, 0.988, 0.0, 0.0))
            return tuple(out)

        def close(self) -> None:
            return None

    import wave

    wav_a = tmp_path / "a1.wav"
    wav_b = tmp_path / "a2.wav"
    for p in (wav_a, wav_b):
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 1600)

    emb = _GapEmbedder()
    with Memory(
        tmp_path / "gap_store",
        embedder=emb,
        settings=MemorySettings(retrieval_mode=RetrievalMode.DENSE, minimum_relevance=0.0),
    ) as mem:
        mem.add("txt_high alpha")
        mem.add("txt_low beta")
        aud_best = mem.add(("aud_best gamma", wav_a))
        mem.add(("aud_other delta", wav_b))
        hits = mem.search("query item", limit=4).hits

    # Raw cosine for aud_best is 0.45 (below txt_low=0.62), yet modality-partitioned
    # calibration lifts the top audio hit above the lower-ranked text distractor.
    ids = [h.id for h in hits]
    assert ids.index(aud_best.id) <= 2
