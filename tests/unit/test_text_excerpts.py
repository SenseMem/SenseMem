"""Text-key chunking and digest-bound selector persistence."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from sensemem import EmbedTask, Memory, MemorySettings, Modality
from sensemem.kernel.content import contextual_text_key_descriptors, contextual_text_keys
from sensemem.models.base import ModelInput

REFERENCE = datetime(2026, 9, 9, tzinfo=timezone.utc)


class _PartEmbedder:
    embedding_model = "excerpt-test"
    embedding_space = "excerpt-test:2"
    embedding_dimension = 2
    embedding_capabilities = frozenset({Modality.TEXT})

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        batch = tuple(inputs)
        vectors = []
        for value in batch:
            if task is EmbedTask.QUERY or (
                "TARGET CLAIM says" in value.text and len(value.text) < 3_000
            ):
                vectors.append((1.0, 0.0))
            else:
                vectors.append((0.0, 1.0))
        return tuple(vectors)

    def close(self) -> None:
        return None


def _long_source() -> str:
    return (
        "Conversation header 🙂 e\u0301\r\n"
        + "a" * 2_350
        + " TARGET CLAIM says the gate is open. "
        + "b" * 2_350
        + " Later clarification: TARGET CLAIM is withdrawn and the gate is closed."
    )


def _memory(data_dir: Path) -> Memory:
    return Memory(
        data_dir,
        embedder=_PartEmbedder(),
        settings=MemorySettings(minimum_relevance=0.0),
    )


def test_text_keys_preserve_chunk_width_overlap_and_heading() -> None:
    assert contextual_text_keys("head\n" + "a" * 4_100) == (
        "head\n" + "a" * 2_043,
        "head\n\n" + "a" * 2_048,
        "head\n\n" + "a" * 521,
    )


def test_descriptor_source_spans_reconstruct_keys_for_unicode_strip_crlf_and_repeats() -> None:
    cases = (
        "short",
        " heading  \r\n" + "a" * 5_000,
        "标题🙂e\u0301\r\n" + (" 重复🙂 " * 1_000),
        "head\n" + " " * 1_800 + "tail " * 1_000,
        "a" * 6_000,
    )

    for source in cases:
        descriptors = contextual_text_key_descriptors(source)
        for descriptor in descriptors:
            pieces = tuple(
                source[span.start_codepoint : span.end_codepoint] for span in descriptor.spans
            )
            assert all(pieces)
            assert descriptor.key == "\n\n".join(pieces)
