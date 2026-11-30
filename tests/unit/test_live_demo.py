"""Tests for the SenseMem Live streaming AV memory example."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from examples.live.config import LiveDemoConfig
from examples.live.engine import LiveMemoryEngine
from examples.live.models import FrameInsight, MemoryExtraction

_TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


class _StubLiveModel:
    async def analyze_frame(self, jpeg: bytes, previous_summary: str) -> FrameInsight:
        del jpeg, previous_summary
        return FrameInsight(
            scene_summary="桌上有一个蓝色工具箱和一把银色钥匙",
            keywords=("蓝色工具箱", "银色钥匙"),
            changed=True,
        )

    async def extract_memories(
        self,
        *,
        user_text: str,
        visual_summary: str,
        assistant_text: str,
    ) -> MemoryExtraction:
        del visual_summary, assistant_text
        return MemoryExtraction(memories=(f"事实记录: {user_text}",))

    async def stream_reply(
        self,
        *,
        user_text: str,
        latest_jpeg: bytes | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]:
        del user_text, latest_jpeg, visual_summary, history
        yield f"命中记忆: {recalled_memories[0] if recalled_memories else '无'}"

    async def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str:
        del audio_bytes, mime_type
        return ""

    async def close(self) -> None:
        return None


def test_default_embedding_uses_vllm_embeddinggemma2(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "SENSEMEM_EMBEDDING_MODEL",
        "SENSEMEM_EMBEDDING_DIMENSION",
        "SENSEMEM_EMBEDDING_BASE_URL",
        "SENSEMEM_EMBEDDING_API_KEY",
        "SENSEMEM_EMBEDDING_REQUEST_FORMAT",
        "SENSEMEM_LOCAL_EMBEDDER",
    ):
        monkeypatch.delenv(key, raising=False)
    config = LiveDemoConfig.from_env()
    assert config.embedding_model == "google/embeddinggemma-2"
    assert config.embedding_dimension == 768
    assert config.embedding_base_url == "http://127.0.0.1:8000/v1"
    assert config.embedding_api_key == "EMPTY"
    assert config.embedding_request_format == "messages"
    assert config.use_local_hash_embedder is False


@pytest.mark.asyncio
async def test_visual_prewarm_mid_speech_and_zero_ms_cache_hit(tmp_path: Path) -> None:
    config = LiveDemoConfig(
        data_dir=tmp_path / "live-store",
        use_local_hash_embedder=True,
    )
    engine = LiveMemoryEngine(config, model_client=_StubLiveModel())
    events: list[dict[str, object]] = []

    async def collector(payload: dict[str, object]) -> None:
        events.append(payload)

    engine.subscribe(collector)
    await engine.start()
    try:
        # 1. Stage 0: Visual frame arrives -> LiveWindow + async capture + visual pre-warming
        await engine.ingest_video_frame(_TINY_JPEG, motion_score=0.5, force_analyze=True)
        for _ in range(40):
            if any(
                e.get("type") == "recall" and e.get("trigger") == "visual_prewarm" for e in events
            ):
                break
            await asyncio.sleep(0.05)

        state = await engine.memory_state_payload()
        assert state["live_chunks"] >= 1  # type: ignore[operator]
        assert len(state["memories"]) >= 1  # type: ignore[arg-type]

        # 2. Stage 1: Mid-speech speculative recall while user is still speaking
        engine.schedule_recall("蓝色工具箱和银色钥匙", trigger="mid_speech")
        for _ in range(40):
            if engine.latest_recall is not None and engine.latest_recall.trigger == "mid_speech":
                break
            await asyncio.sleep(0.05)

        assert engine.latest_recall is not None
        assert engine.latest_recall.trigger == "mid_speech"
        assert len(engine.latest_recall.hits) >= 1

        # 3. Stage 2: Speech final reuses warm speculative recall with 0ms cache hit
        outcome = await engine.handle_speech_final(text="蓝色工具箱和银色钥匙在哪")
        recall_info = outcome["recall"]
        assert isinstance(recall_info, dict)
        assert recall_info["cache_hit"] is True
        assert recall_info["latency_ms"] == 0.0
        assert "蓝色工具箱" in str(outcome["assistant_text"])
    finally:
        await engine.close()
