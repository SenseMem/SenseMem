"""Startup validates current store identities before changing durable or derived state."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import pytest

from sensemem import EmbeddingRouter, Memory
from sensemem.infrastructure.local.store import LocalStore
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.types import Modality


class _Embedder:
    embedding_model = "recovery-test"
    embedding_dimension = 2
    embedding_capabilities = frozenset({Modality.TEXT})

    def __init__(self, space: str = "original") -> None:
        self.embedding_space = space
        self.batches = 0

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        self.batches += 1
        return tuple((1.0, 0.0) for _ in inputs)

    def close(self) -> None:
        pass


def _metadata(data_dir: Path) -> list[tuple[str, str, str]]:
    with closing(sqlite3.connect(data_dir / "state.sqlite3")) as connection:
        return connection.execute(
            "SELECT key, value, updated_at FROM store_metadata ORDER BY key"
        ).fetchall()


def test_matching_open_leaves_metadata_timestamps_unchanged(tmp_path: Path) -> None:
    with Memory(tmp_path, embedder=_Embedder()):
        pass
    before = _metadata(tmp_path)
    with Memory(tmp_path, embedder=_Embedder()):
        pass
    assert _metadata(tmp_path) == before


def test_compatible_encoders_can_be_composed_and_reordered_without_reembedding(
    tmp_path: Path,
) -> None:
    class ImageEncoder(_Embedder):
        embedding_model = "recovery-image-test"
        embedding_capabilities = frozenset({Modality.IMAGE})

    with Memory(tmp_path, embedder=_Embedder()) as memory:
        source = memory.add("preserved memory")
    for image_first in (False, True):
        text, image = _Embedder(), ImageEncoder()
        with Memory(
            tmp_path, embedder=EmbeddingRouter((image, text) if image_first else (text, image))
        ) as memory:
            assert text.batches == image.batches == 0
            assert memory.get(source.id) == source
            assert memory.search("preserved memory", explain=True).hits[0].id == source.id
            assert memory.capabilities.supports_embedding(frozenset({Modality.TEXT}))
            assert memory.capabilities.supports_embedding(frozenset({Modality.IMAGE}))
            assert not memory.capabilities.supports_embedding(
                frozenset({Modality.TEXT, Modality.IMAGE})
            )


def test_metadata_update_rolls_back_marker_changes_and_deletion_together(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        store.update_metadata(
            {
                "embedding.space_id": "original",
                "index.recipe": "original",
                "retired.marker": "pending",
            }
        )
        before = _metadata(tmp_path)
        with closing(sqlite3.connect(store.database_path)) as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_index_marker BEFORE UPDATE ON store_metadata
                WHEN NEW.key = 'index.recipe'
                BEGIN SELECT RAISE(ABORT, 'failed marker commit'); END
                """
            )
            connection.commit()
        with pytest.raises(sqlite3.IntegrityError, match="failed marker commit"):
            store.update_metadata(
                {
                    "embedding.space_id": "upgraded",
                    "retired.marker": None,
                    "index.recipe": "upgraded",
                }
            )
        assert _metadata(tmp_path) == before
