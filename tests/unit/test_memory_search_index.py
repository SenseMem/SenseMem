"""Public-SDK retrieval with real SQLite and Zvec; only model backends are replaced."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

from sensemem import (
    Blob,
    EmbedTask,
    Memory,
    Modality,
    ModelInput,
)
from sensemem.infrastructure.local.zvec_index import ZvecIndex

_ALL_INPUT_MODALITIES = frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO})


class _Embedder:
    """A deterministic single-vector embedder so full-text search must distinguish records."""

    embedding_model = "fake-real-index"
    embedding_space = "fake-real-index:2:test"
    embedding_dimension = 2

    def __init__(self) -> None:
        self.embedding_capabilities = _ALL_INPUT_MODALITIES

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple((1.0, 0.0) for _ in inputs)

    def close(self) -> None:
        return None


def _vector_segments(data_dir: Path) -> int:
    """Count the durable Zvec segments on disk; every later search pays for each of them."""
    return len(list((data_dir / "zvec").rglob("*.proxima")))


def test_the_real_index_matches_a_memory_on_its_own_words(tmp_path: Path) -> None:
    with Memory(tmp_path, embedder=_Embedder()) as memory:
        kitchen = memory.add("the kitchen at dusk")
        garden = memory.add("the garden at noon")

        # Dense scores are identical across both records; only full-text search prefers "kitchen".
        hits = memory.search("kitchen").hits
        assert hits[0].id == kitchen.id
        assert hits[0].score > hits[1].score
        assert garden.id in {hit.id for hit in hits}


def test_an_image_only_memory_derives_nothing_without_a_describer(tmp_path: Path) -> None:
    with Memory(tmp_path, embedder=_Embedder()) as memory:
        record = memory.add(Blob(b"bicycle-frame", "image/png"))

        assert memory.get(record.id).content == ""


def test_reindexing_leaves_the_index_merged(tmp_path: Path) -> None:
    with Memory(tmp_path, embedder=_Embedder()) as memory:
        for text in ("the kitchen at dusk", "the garden at noon", "the hallway at dawn"):
            memory.add(text)

        assert memory.reindex() == 3

        assert _vector_segments(tmp_path) == 1
        assert cast(ZvecIndex, memory._index).doc_count == 3
