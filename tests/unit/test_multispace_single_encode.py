"""Unit tests for Wave 1 Slice 3: single-encode multi-space routing and non-aligned bridging."""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from sensemem import (
    Blob,
    EmbeddingRouter,
    EmbedTask,
    Memory,
    MemorySettings,
    Modality,
    ModelInput,
)


def _basis_vector(dim: int, index: int) -> tuple[float, ...]:
    values = [0.05] * dim
    values[index % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in values))
    return tuple(v / norm for v in values)


def _png_bytes(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), rgb, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


class _CountingEncoder:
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
        self.query_embed_calls = 0
        self.doc_embed_calls = 0

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        if task is EmbedTask.QUERY:
            self.query_embed_calls += 1
        else:
            self.doc_embed_calls += 1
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

    def reset_query_calls(self) -> None:
        self.query_embed_calls = 0

    def close(self) -> None:
        pass


def test_router_space_modalities_and_single_encode_per_space(tmp_path: Path) -> None:
    primary_ti = _CountingEncoder(
        model="primary-ti-16",
        space="primary-ti:16:v1",
        dimension=16,
        capabilities=frozenset({Modality.TEXT, Modality.IMAGE}),
        keyword_axes={"sunset": 1, "bicycle": 2},
    )
    secondary_omni = _CountingEncoder(
        model="omni-20",
        space="omni:20:v1",
        dimension=20,
        capabilities=frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO}),
        keyword_axes={"sunset": 3, "bicycle": 4},
    )
    secondary_img_only = _CountingEncoder(
        model="clip-8",
        space="image-only:8:v1",
        dimension=8,
        capabilities=frozenset({Modality.IMAGE}),
    )

    router = EmbeddingRouter((primary_ti, secondary_omni, secondary_img_only))
    assert router.space_modalities == {
        "primary-ti:16:v1": frozenset({Modality.TEXT, Modality.IMAGE}),
        "omni:20:v1": frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO}),
        "image-only:8:v1": frozenset({Modality.IMAGE}),
    }
    assert router.is_cross_modal_space("primary-ti:16:v1") is True
    assert router.is_cross_modal_space("omni:20:v1") is True
    assert router.is_cross_modal_space("image-only:8:v1") is False

    settings = MemorySettings(minimum_relevance=0.0, ambiguity_margin=0.0)
    with Memory(tmp_path / "single-encode", embedder=router, settings=settings) as mem:
        img = Blob(_png_bytes((220, 120, 40)), "image/png", "sunset.png")
        mem.add(("sunset over ocean pier", img))

        primary_ti.reset_query_calls()
        secondary_omni.reset_query_calls()
        secondary_img_only.reset_query_calls()

        # Pure TEXT query: primary space encoded ONCE (no double encoding), non-aligned IMAGE-only
        # space called 0 times.
        text_res = mem.search("sunset", limit=5)
        assert text_res.hits
        assert primary_ti.query_embed_calls == 1
        assert secondary_img_only.query_embed_calls == 0

        # Multimodal TEXT+IMAGE query: primary encoded ONCE.
        primary_ti.reset_query_calls()
        secondary_omni.reset_query_calls()
        secondary_img_only.reset_query_calls()

        mm_res = mem.search(("sunset", img), limit=5)
        assert mm_res.hits
        assert primary_ti.query_embed_calls == 1
