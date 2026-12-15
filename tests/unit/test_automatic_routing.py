"""Atomic embedding capabilities through the public SDK."""

from pathlib import Path

import pytest

from sensemem import Blob, Memory, Modality, ModelError
from sensemem.models.sentence_transformers import SentenceTransformersEmbedder


def test_atomic_embeddings_fail_fast_when_joint_inputs_are_unsupported(tmp_path: Path) -> None:
    class Matrix:
        def __init__(self, count: int) -> None:
            self.count = count

        def tolist(self) -> object:
            return [[1.0, 0.0, 0.0, 0.0] for _ in range(self.count)]

    class AtomicEncoder:
        def supports(self, modality: str | tuple[str, ...]) -> bool:
            return isinstance(modality, str) and modality in {"text", "image"}

        def get_embedding_dimension(self) -> int:
            return 4

        def encode_query(self, sentences: list[object], **kwargs: object) -> Matrix:
            return Matrix(len(sentences))

        def encode_document(self, sentences: list[object], **kwargs: object) -> Matrix:
            return Matrix(len(sentences))

    embedder = SentenceTransformersEmbedder(
        AtomicEncoder(), model_id="audit-atomic-only", revision="a" * 40
    )
    with Memory(tmp_path, embedder=embedder) as memory:
        assert memory.capabilities.embedding == {Modality.TEXT, Modality.IMAGE}
        assert memory.capabilities.supports_embedding(frozenset({Modality.TEXT}))
        assert memory.capabilities.supports_embedding(frozenset({Modality.IMAGE}))
        assert not memory.capabilities.supports_embedding(
            frozenset({Modality.TEXT, Modality.IMAGE})
        )
        assert not memory.capabilities.supports_embedding(
            frozenset({Modality.IMAGE}), assets_per_modality=2
        )
        assert memory.add("text alone").id
        assert memory.add(Blob(b"image-alone", "image/png")).id
        with pytest.raises(ModelError, match="cannot combine"):
            memory.add(("text and image", Blob(b"joint-image", "image/png")))
