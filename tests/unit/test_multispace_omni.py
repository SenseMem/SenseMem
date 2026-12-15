"""Unit tests for multi-space EmbeddingRouter, ZvecIndex spaces, and declarative routes."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import pytest

import sensemem.configuration as configuration_module
from sensemem import (
    EmbeddingRouter,
    MemorySpec,
    Modality,
    ModelInput,
)
from sensemem.configuration import OpenAIEmbeddingConfig, build_memory_composition
from sensemem.infrastructure.local.store.rows import IndexDocument, StoredEmbedding
from sensemem.infrastructure.local.zvec_index import ZvecIndex, _space_slug
from sensemem.models.base import EmbedTask

T0 = datetime(2026, 7, 10, 9, 0, 0, tzinfo=timezone.utc)


def _basis_vector(dim: int, index: int, *, weight: float = 1.0) -> tuple[float, ...]:
    values = [0.05] * dim
    values[index % dim] += weight
    norm = math.sqrt(sum(v * v for v in values))
    return tuple(v / norm for v in values)


class _SpecializedEncoder:
    def __init__(
        self,
        *,
        model: str,
        space: str,
        dimension: int,
        capabilities: frozenset[Modality],
        keyword_axes: dict[str, int] | None = None,
    ) -> None:
        self.embedding_model = model
        self.embedding_space = space
        self.embedding_dimension = dimension
        self.embedding_capabilities = capabilities
        self._keyword_axes = keyword_axes or {}
        self.calls: list[tuple[EmbedTask, tuple[ModelInput, ...]]] = []

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        self.calls.append((task, tuple(inputs)))
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            axis = None
            haystack = item.text.casefold()
            for token, target_axis in self._keyword_axes.items():
                if token.casefold() in haystack:
                    axis = target_axis
                    break
            if axis is None:
                seed = item.text.encode("utf-8") + b"|".join(
                    asset.id.encode("utf-8") for asset in item.assets
                )
                axis = hashlib.sha256(seed).digest()[0] % self.embedding_dimension
            vectors.append(_basis_vector(self.embedding_dimension, axis))
        return tuple(vectors)

    def close(self) -> None:
        pass


def test_heterogeneous_embedding_router_and_multispace_zvec_rrf(tmp_path: Path) -> None:
    text_enc = _SpecializedEncoder(
        model="text-16",
        space="text:16:v1",
        dimension=16,
        capabilities=frozenset({Modality.TEXT}),
        keyword_axes={"kitchen": 0, "garden": 5},
    )
    image_enc = _SpecializedEncoder(
        model="clip-8",
        space="image:8:v1",
        dimension=8,
        capabilities=frozenset({Modality.IMAGE}),
    )
    audio_enc = _SpecializedEncoder(
        model="clap-12",
        space="audio:12:v1",
        dimension=12,
        capabilities=frozenset({Modality.AUDIO}),
    )
    omni_enc = _SpecializedEncoder(
        model="omni-20",
        space="omni:20:v1",
        dimension=20,
        capabilities=frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO}),
    )

    router = EmbeddingRouter((text_enc, image_enc, audio_enc, omni_enc))
    assert router.embedding_space == "text:16:v1"
    assert router.embedding_dimension == 16
    assert router.embedding_spaces == (
        ("text:16:v1", 16),
        ("image:8:v1", 8),
        ("audio:12:v1", 12),
        ("omni:20:v1", 20),
    )

    spaces_map = dict(router.embedding_spaces)
    with ZvecIndex(
        tmp_path / "zvec",
        dimension=16,
        primary_space_id="text:16:v1",
        spaces=spaces_map,
    ) as zvec_index:
        assert (tmp_path / "zvec" / "spaces" / _space_slug("image:8:v1")).is_dir()
        assert (tmp_path / "zvec" / "spaces" / _space_slug("audio:12:v1")).is_dir()

        text_vec = _basis_vector(16, 0)
        img_vec = _basis_vector(8, 1)
        aud_vec = _basis_vector(12, 2)
        docs = (
            IndexDocument(
                embedding=StoredEmbedding(
                    embedding_id="m_text#0",
                    memory_id="m_text",
                    values=text_vec,
                    model_id="text-16",
                    space_id="text:16:v1",
                    task=EmbedTask.DOCUMENT.value,
                    created_at=T0,
                ),
                content="kitchen kettle boiling",
                metadata_json="{}",
            ),
            IndexDocument(
                embedding=StoredEmbedding(
                    embedding_id="m_tva#text",
                    memory_id="m_tva",
                    values=text_vec,
                    model_id="text-16",
                    space_id="text:16:v1",
                    task=EmbedTask.DOCUMENT.value,
                    created_at=T0,
                ),
                content="kitchen walk",
                metadata_json="{}",
            ),
            IndexDocument(
                embedding=StoredEmbedding(
                    embedding_id="m_tva#img",
                    memory_id="m_tva",
                    values=img_vec,
                    model_id="clip-8",
                    space_id="image:8:v1",
                    task=EmbedTask.DOCUMENT.value,
                    created_at=T0,
                ),
                content="kitchen walk",
                metadata_json="{}",
            ),
            IndexDocument(
                embedding=StoredEmbedding(
                    embedding_id="m_tva#aud",
                    memory_id="m_tva",
                    values=aud_vec,
                    model_id="clap-12",
                    space_id="audio:12:v1",
                    task=EmbedTask.DOCUMENT.value,
                    created_at=T0,
                ),
                content="kitchen walk",
                metadata_json="{}",
            ),
        )
        zvec_index.upsert(docs)
        zvec_index.flush()

        fused = zvec_index.search_dense_spaces(
            {
                "text:16:v1": text_vec,
                "image:8:v1": img_vec,
                "audio:12:v1": aud_vec,
            },
            limit=4,
        )
        assert fused
        by_prefix: dict[str, float] = {}
        for eid, score in fused:
            prefix = eid.split("#", 1)[0]
            by_prefix[prefix] = by_prefix.get(prefix, 0.0) + score
        assert by_prefix["m_tva"] > by_prefix["m_text"]

        single_hits = zvec_index.search(text_vec, limit=4)
        assert len(single_hits) == 2


def test_declarative_embedding_routes_and_config_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MemorySpec.model_validate(
        {
            "embedding": {
                "provider": "openai",
                "model": "text-embed",
                "dimension": 16,
                "modalities": ["text"],
                "routes": [
                    {
                        "provider": "openai",
                        "model": "image-embed",
                        "dimension": 8,
                        "modalities": ["image"],
                    }
                ],
            }
        }
    )
    assert isinstance(config.embedding, OpenAIEmbeddingConfig)
    assert len(config.embedding.routes) == 1

    created: list[dict[str, object]] = []

    def fake_owned_openai(cls: object, **controls: object) -> _SpecializedEncoder:
        del cls
        created.append(controls)
        dim = int(cast(int, controls.get("embedding_dimension", 1536)))
        caps = cast(
            frozenset[Modality], controls.get("embedding_capabilities", frozenset({Modality.TEXT}))
        )
        return _SpecializedEncoder(
            model=str(controls["embedding_model"]),
            space=f"{controls['embedding_model']}:{dim}",
            dimension=dim,
            capabilities=caps,
        )

    monkeypatch.setattr(configuration_module, "_owned_openai", fake_owned_openai)
    composition = build_memory_composition(config)
    try:
        assert isinstance(composition.plugins.embedder, EmbeddingRouter)
        assert composition.plugins.embedder.embedding_spaces == (
            ("text-embed:16", 16),
            ("image-embed:8", 8),
        )
    finally:
        composition.close()
