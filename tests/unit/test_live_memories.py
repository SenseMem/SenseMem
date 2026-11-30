"""The demo presents real source, evidence, and reversible SDK state."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
from _feature_support import TinyEmbedder
from fastapi import FastAPI
from fastapi.testclient import TestClient

from examples.live.memories import memory_cards, memory_router
from sensemem import (
    AsyncMemory,
    Blob,
    Memory,
    MemorySettings,
    StreamChunk,
)


def _client(memory: Memory, changes: list[bool]) -> TestClient:

    app = FastAPI()
    asynchronous = AsyncMemory(memory)

    async def open_memory() -> AsyncMemory:
        return asynchronous

    app.include_router(memory_router(open_memory, lambda: changes.append(True)))
    return TestClient(app)


def test_detail_resolves_original_media_without_modifying_content(
    tmp_path: Path,
) -> None:
    original = b"unchanged original image bytes"
    with Memory(
        tmp_path,
        embedder=TinyEmbedder(),
        settings=MemorySettings(minimum_relevance=0),
    ) as memory:
        source = memory.add(
            ("The keys are in the blue bowl", Blob(original, "image/png", "keys.png"))
        )
        with _client(memory, []) as client:
            detail = client.get(f"/api/memories/{source.id}").json()
        assert detail["item"]["id"] == source.id
        assert detail["item"]["basis"] == "observation"
        assert detail["item"]["assets"][0]["name"] == "keys.png"
        assert detail["item"]["assets"][0]["sha256"] == source.assets[0].sha256
        assert detail["item"]["assets"][0]["url"].endswith(source.assets[0].id)
        assert memory.read_asset(source.id, source.assets[0].id).data == original


def test_dialogue_cards_project_existing_metadata_without_rewriting_the_original(
    tmp_path: Path,
) -> None:

    original = "旧版对话记录(内容真实性及实际听到未核实)"
    dialogue = {
        "user": {"item_id": "user-1", "text": "请解释未核实是什么意思。"},
        "assistant": {"item_ids": ["reply-1"], "text": "表示还没有确认。"},
        "completion": "interrupted",
        "actual_hearing_verified": False,
        "generated_text_alignment": "unverified",
    }
    with Memory(tmp_path, embedder=TinyEmbedder()) as memory:
        source = memory.add(original, metadata={"dialogue": dialogue})
        with _client(memory, []) as client:
            card = client.get(f"/api/memories/{source.id}").json()["item"]
        listed = asyncio.run(memory_cards(AsyncMemory(memory), (source,)))[0]
        assert card == listed
        assert card["dialogue"] == {
            key: dialogue[key] for key in ("user", "assistant", "completion")
        }
        assert card["content"] == original
        assert card["parts"] == [{"kind": "text", "value": original}]
        assert memory.get(source.id).metadata["dialogue"] == dialogue


def _event_metadata() -> dict[str, object]:
    return {
        "summary": "钥匙放进了蓝色托盘",
        "summary_coverage": "unverified",
        "event_id": "native-event-fixture",
        "part_index": 0,
        "part_count": 1,
        "occurred_at": "2026-11-16T10:00:00Z",
        "occurred_end": "2026-11-16T10:00:02Z",
    }


def test_summary_comes_from_typed_metadata_and_detail_preserves_original_prose(
    tmp_path: Path,
) -> None:

    raw = '[model interpretation: not original evidence]\n"do not parse this marker as summary"'
    metadata = _event_metadata()
    with Memory(tmp_path, embedder=TinyEmbedder()) as memory:
        record = memory.add(raw, metadata={"event_segmentation": metadata})
        listed = asyncio.run(memory_cards(AsyncMemory(memory), (record,)))[0]
        with _client(memory, []) as client:
            detailed = client.get(f"/api/memories/{record.id}").json()["item"]
        for card in (listed, detailed):
            assert card["event_summary"] == metadata["summary"]
            assert card["event_summary_scope"] == "local"
            assert card["event_summary_verified"] is False
            assert card["event_summary_shared"] is False
            assert card["event_summary_part_count"] == 1
            assert card["content"] == raw
            assert card["parts"] == [{"kind": "text", "value": raw}]


@pytest.mark.parametrize(
    "metadata",
    [
        "not native metadata",
        {"summary": "missing coverage and boundaries"},
        {**_event_metadata(), "summary_coverage": "verified"},
        {**_event_metadata(), "part_index": 2},
        {**_event_metadata(), "summary": "   "},
    ],
)
def test_invalid_summary_metadata_falls_back_to_untouched_original(
    tmp_path: Path, metadata: object
) -> None:

    with Memory(tmp_path, embedder=TinyEmbedder()) as memory:
        record = memory.add("Original source", metadata={"event_segmentation": metadata})
        card = asyncio.run(memory_cards(AsyncMemory(memory), (record,)))[0]
        assert card["content"] == "Original source"
        assert card["event_summary"] is None
        assert card["event_summary_scope"] is None
        assert card["event_summary_verified"] is False
        assert card["event_summary_shared"] is False


async def test_native_multipart_summary_is_global_unverified_not_each_clips_claim(
    tmp_path: Path,
) -> None:

    summary = "钥匙从厨房带到工作室并放进了蓝色托盘"
    start = datetime(2026, 11, 16, 10, tzinfo=timezone.utc)
    common = {
        "summary": summary,
        "summary_coverage": "unverified",
        "event_id": "native-multipart-fixture",
        "part_count": 2,
        "occurred_at": "2026-11-16T10:00:00Z",
        "occurred_end": "2026-11-16T10:00:02Z",
    }

    async with AsyncMemory(Memory(tmp_path, embedder=TinyEmbedder())) as memory:
        first = await memory.add(
            Blob(b"original frame 0", "image/png"),
            metadata={"event_segmentation": {**common, "part_index": 0}},
            occurred_at=start,
        )
        second = await memory.add(
            Blob(b"original frame 1", "image/png"),
            metadata={"event_segmentation": {**common, "part_index": 1}},
            occurred_at=start,
        )
        cards = await memory_cards(memory, (first, second))
        for index, card in enumerate(cards):
            assert card["event_summary"] == summary
            assert card["event_summary_scope"] == "event"
            assert card["event_summary_shared"] is True
            assert card["event_summary_verified"] is False
            assert card["event_summary_part_index"] == index
            assert card["event_summary_part_count"] == 2
            assert summary not in str(card["content"])
            assert card["event_summary_occurred_at"] == "2026-11-16T10:00:00Z"
            assert card["event_summary_occurred_end"] == "2026-11-16T10:00:02Z"
        assert cards[0]["event_summary_event_id"] == cards[1]["event_summary_event_id"]

    # Stream chunks carry stream_id directly onto the MemoryCard.source_id in SenseMem 2.0.
    async with AsyncMemory(Memory(tmp_path / "stream", embedder=TinyEmbedder())) as stream_mem:
        from datetime import timedelta

        await stream_mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-1",
                occurred_at=start,
                occurred_end=start + timedelta(seconds=1),
                text="kitchen frame",
            )
        )
        episode = await stream_mem.flush_stream("cam-1")
        assert episode is not None
        (episode_card,) = await memory_cards(stream_mem, (episode,))
        assert episode_card["source_id"] == "cam-1"
