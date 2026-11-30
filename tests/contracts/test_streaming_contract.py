"""Streaming content parts, commit acknowledgements, and stream chunk contracts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import TypeAdapter

from sensemem import (
    ContentPart,
    MemoryRecord,
    SearchResult,
    StreamChunk,
    StreamCommit,
    StreamInput,
    ValidationError,
)


def test_ordered_parts_round_trip_without_flattening_their_positions() -> None:
    adapter = TypeAdapter(tuple[ContentPart, ...])
    parts = (
        ContentPart("text", "before"),
        ContentPart("asset", "image-id"),
        ContentPart("model_interpretation", "A lossy model summary"),
    )
    assert adapter.validate_json(adapter.dump_json(parts)) == parts


def test_content_parts_reject_an_unknown_kind() -> None:
    with pytest.raises(ValidationError):
        ContentPart("video", "image-id")  # type: ignore[arg-type]


def test_stream_interpretation_has_an_explicit_validated_contract() -> None:
    adapter = TypeAdapter(StreamInput)
    item = StreamInput("Original words", interpretation="A model's interpretation")
    assert adapter.validate_json(adapter.dump_json(item)) == item
    with pytest.raises(ValidationError, match="stream interpretation"):
        StreamInput("Original words", interpretation=" ")


@pytest.mark.parametrize("pending_settlement", [False, True])
@pytest.mark.parametrize("has_prefetch", [False, True])
@pytest.mark.parametrize("retrieval_error", [None, "retrieval_failed"])
def test_stream_commit_retrieval_contract(
    pending_settlement: bool, has_prefetch: bool, retrieval_error: str | None
) -> None:
    record = MemoryRecord(
        id="captured", content="observation", created_at=datetime(2026, 10, 8, tzinfo=timezone.utc)
    )
    prefetch = SearchResult(hits=()) if has_prefetch else None
    valid = has_prefetch != (retrieval_error is not None) or (
        pending_settlement and not has_prefetch and retrieval_error is None
    )
    if valid:
        commit = StreamCommit(
            record, prefetch, retrieval_error, pending_settlement=pending_settlement
        )
        assert commit.record == record
        assert commit.prefetch == prefetch
        assert commit.retrieval_error == retrieval_error
        assert commit.pending_settlement is pending_settlement
    else:
        with pytest.raises(ValidationError, match="prefetch or retrieval_error"):
            StreamCommit(record, prefetch, retrieval_error, pending_settlement=pending_settlement)


def test_stream_chunk_validates_timestamps_and_embedding() -> None:
    now = datetime(2026, 10, 8, tzinfo=timezone.utc)
    chunk = StreamChunk(
        stream_id="cam-1",
        occurred_at=now,
        occurred_end=now + timedelta(seconds=1),
        text="hello",
        embedding=(1.0, 0.0),
    )
    assert chunk.stream_id == "cam-1"
    with pytest.raises(ValidationError):
        StreamChunk(
            stream_id="cam-1",
            occurred_at=now,
            occurred_end=now + timedelta(seconds=1),
            embedding=(float("nan"),),
        )
