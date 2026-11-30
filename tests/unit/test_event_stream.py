"""AsyncEventStream routes EventChunk windows through SenseMem 2.0 ingest_chunk and flush_stream."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from _feature_support import TinyEmbedder

from sensemem import (
    AsyncEventStream,
    AsyncMemory,
    Blob,
    EmbedTask,
    EventChunk,
    EventLevel,
    Memory,
    MemoryCategory,
    MemorySettings,
    Modality,
    ModelInput,
    ValidationError,
)

REFERENCE_AT = datetime(2026, 11, 14, 8, tzinfo=timezone.utc)


class CountingEmbedder(TinyEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        self.calls += 1
        return super().embed(inputs, task)


def _chunk(
    offset: int,
    *,
    stream_id: str = "default",
    paired: bool = False,
    data: bytes | None = None,
) -> EventChunk:
    audio = Blob(data or f"{stream_id}-sound-{offset}".encode(), "audio/wav")
    content = (
        (audio, Blob(f"{stream_id}-frame-{offset}".encode(), "image/png")) if paired else audio
    )
    return EventChunk(
        content,
        REFERENCE_AT + timedelta(seconds=offset),
        REFERENCE_AT + timedelta(seconds=offset + 1),
        stream_id,
    )


async def _chunks(*values: EventChunk) -> AsyncIterator[EventChunk]:
    for value in values:
        yield value


@pytest.mark.asyncio
async def test_consume_flushes_stream_into_atomic_episodic_event_with_original_assets(
    tmp_path: Path,
) -> None:
    windows = (
        _chunk(0, paired=True),
        _chunk(1, paired=True, data=b"silent pause"),
        _chunk(2, paired=True),
    )
    async with AsyncMemory(
        Memory(
            tmp_path,
            embedder=TinyEmbedder(),
            settings=MemorySettings(minimum_relevance=0, ambiguity_margin=0),
        )
    ) as memory:
        commits = [commit async for commit in AsyncEventStream(memory).consume(_chunks(*windows))]

        assert len(commits) == 1
        record = commits[0].record
        assert record.memory_type is MemoryCategory.EPISODIC
        assert record.event_level is EventLevel.ATOMIC
        assert record.stream_id == "default"
        assert record.occurred_at == REFERENCE_AT
        assert record.occurred_end == REFERENCE_AT + timedelta(seconds=3)
        assert {asset.modality for asset in record.assets} == {Modality.AUDIO, Modality.IMAGE}


@pytest.mark.asyncio
async def test_interleaved_streams_keep_independent_positions_and_commits(tmp_path: Path) -> None:
    async with AsyncMemory(Memory(tmp_path, embedder=TinyEmbedder())) as memory:
        stream = AsyncEventStream(memory)
        await stream.append(_chunk(0, stream_id="cam-a"))
        await stream.append(_chunk(1, stream_id="cam-b"))
        assert stream.positions == {
            "cam-a": REFERENCE_AT + timedelta(seconds=1),
            "cam-b": REFERENCE_AT + timedelta(seconds=2),
        }
        commits = [commit async for commit in stream.process(end_of_stream=True)]
        assert [commit.stream_id for commit in commits] == ["cam-a", "cam-b"]
        assert len({commit.record.id for commit in commits}) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1, True])
async def test_stream_configuration_requires_positive_integer_buffer_limits(
    tmp_path: Path, value: int
) -> None:
    async with AsyncMemory(Memory(tmp_path, embedder=TinyEmbedder())) as memory:
        for name in ("streams", "chunks", "bytes", "pending_bytes"):
            with pytest.raises(ValidationError, match="positive integer"):
                AsyncEventStream(
                    memory,
                    max_streams=value if name == "streams" else 32,
                    max_chunks=value if name == "chunks" else 32,
                    max_buffer_bytes=value if name == "bytes" else 1024,
                    max_pending_bytes=value if name == "pending_bytes" else 1024,
                )


@pytest.mark.asyncio
async def test_capture_mode_marks_commits_pending_settlement(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    async with AsyncMemory(Memory(tmp_path, embedder=embedder)) as memory:
        (commit,) = [
            commit
            async for commit in AsyncEventStream(memory, capture=True).consume(
                _chunks(_chunk(0, paired=True))
            )
        ]

        assert commit.pending_settlement
        assert commit.prefetch is None
        assert commit.retrieval_error is None
        assert len((await memory.get(commit.record.id)).assets) == 2
