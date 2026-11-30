"""Tests for the SenseMem Live continuous video stream, speculative recall, and zoom-in example."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from io import BytesIO
from pathlib import Path

import av
import numpy as np
import pytest

from examples.live.config import LiveDemoConfig
from examples.live.engine import LiveMemoryEngine
from examples.live.models import ClipInsight, MemoryExtraction


def _make_sample_mp4(*, frames: int = 8) -> bytes:
    """Synthesize a real valid H264 + AAC MP4 clip in memory via PyAV."""
    buf = BytesIO()
    with av.open(buf, "w", format="mp4") as container:
        v_stream = container.add_stream("libx264", rate=8)
        v_stream.width = 160
        v_stream.height = 96
        v_stream.pix_fmt = "yuv420p"
        v_stream.options = {"preset": "ultrafast"}

        a_stream = container.add_stream("aac", rate=16_000)
        a_stream.layout = "mono"

        for idx in range(frames):
            arr = np.full((96, 160, 3), fill_value=(idx * 30) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in v_stream.encode(frame):
                container.mux(pkt)

        pcm = np.zeros((1, 4096), dtype=np.float32)
        a_frame = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="mono")
        a_frame.sample_rate = 16_000
        for pkt in a_stream.encode(a_frame):
            container.mux(pkt)

        for pkt in v_stream.encode(None):
            container.mux(pkt)
        for pkt in a_stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


class _StubVideoModel:
    def __init__(self) -> None:
        self.last_recent_video_bytes = 0
        self.last_recalled_media_count = 0

    async def analyze_video_clip(
        self,
        video_bytes: bytes,
        media_type: str,
        previous_summary: str,
    ) -> ClipInsight:
        del previous_summary
        assert video_bytes
        assert media_type == "video/mp4"
        return ClipInsight(
            scene_summary="用户对着镜头挥手并把银色钥匙放进蓝色工具箱",
            action="用户对着镜头挥手并把银色钥匙放进蓝色工具箱",
            keywords=("挥手", "蓝色工具箱", "银色钥匙"),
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
        if "在哪" in user_text or "什么动作" in user_text or user_text == "你好":
            return MemoryExtraction()
        return MemoryExtraction(memories=(f"事实记录: {user_text}",))

    async def stream_reply(
        self,
        *,
        user_text: str,
        recent_video: tuple[bytes, str] | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        recalled_media: Sequence[tuple[str, bytes, str]],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]:
        del user_text, visual_summary, history
        self.last_recent_video_bytes = len(recent_video[0]) if recent_video else 0
        self.last_recalled_media_count = len(recalled_media)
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
async def test_video_stream_zoom_in_and_zero_ms_cache_hit(tmp_path: Path) -> None:
    sample_mp4 = _make_sample_mp4()
    config = LiveDemoConfig(
        data_dir=tmp_path / "live-video-store",
        use_local_hash_embedder=True,
    )
    stub = _StubVideoModel()
    engine = LiveMemoryEngine(config, model_client=stub)
    events: list[dict[str, object]] = []

    async def collector(payload: dict[str, object]) -> None:
        events.append(payload)

    engine.subscribe(collector)
    await engine.start()
    try:
        # 1. Stream two continuous MP4 clips; LiveWindow must not repeat the same summary
        await engine.ingest_video_clip(
            sample_mp4,
            media_type="video/mp4",
            duration_ms=1000,
            motion_score=0.2,
            force_analyze=True,
        )
        await engine.ingest_video_clip(
            sample_mp4,
            media_type="video/mp4",
            duration_ms=1000,
            motion_score=0.2,
            force_analyze=True,
        )
        for _ in range(50):
            if any(
                e.get("type") == "recall" and e.get("trigger") == "video_prewarm" for e in events
            ):
                break
            await asyncio.sleep(0.05)

        state = await engine.memory_state_payload()
        live_streams = state["live_streams"]
        assert isinstance(live_streams, list)
        av_stream = next(s for s in live_streams if s["stream_id"] == "av")
        assert str(av_stream["summary"]).count("蓝色工具箱") == 1
        memories = state["memories"]
        assert isinstance(memories, list) and len(memories) == 1
        mem_id = str(memories[0]["id"])
        assert memories[0]["asset_media_type"] == "video/mp4"
        stored_record = await engine.memory.get(mem_id)
        asset_types = {asset.media_type for asset in stored_record.assets}
        assert "video/mp4" in asset_types
        assert "audio/wav" in asset_types

        # 2. SenseMem native zoom_in extracts high-FPS JPEG frames from the stored MP4 event
        zoomed = await engine.zoom_in_event(mem_id)
        frames = zoomed["frames"]
        assert isinstance(frames, list) and len(frames) >= 1
        assert str(frames[0]).startswith("data:image/jpeg;base64,")

        # 3. Greeting does NOT trigger fake 0ms cache hit or pollute memories, and passes recent video
        greet = await engine.handle_speech_final(text="你好")
        greet_recall = greet["recall"]
        assert isinstance(greet_recall, dict)
        assert greet_recall["cache_hit"] is False
        assert stub.last_recent_video_bytes == len(sample_mp4)
        await asyncio.sleep(0.1)
        assert len((await engine.memory_state_payload())["memories"]) == 1  # type: ignore[arg-type]

        # 4. Mid-speech speculative recall followed by matching final hits 0ms cache & passes recalled video
        engine.schedule_recall("蓝色工具箱和银色钥匙在哪", trigger="mid_speech")
        for _ in range(40):
            if engine.latest_recall is not None and engine.latest_recall.trigger == "mid_speech":
                break
            await asyncio.sleep(0.05)

        outcome = await engine.handle_speech_final(text="蓝色工具箱和银色钥匙在哪")
        recall_info = outcome["recall"]
        assert isinstance(recall_info, dict)
        assert recall_info["cache_hit"] is True
        assert recall_info["latency_ms"] == 0.0
        assert "蓝色工具箱" in str(outcome["assistant_text"])

        # 5. Clear resets stored memories cleanly
        deleted = await engine.clear_memories()
        assert deleted == 1
        assert len((await engine.memory_state_payload())["memories"]) == 0  # type: ignore[arg-type]
    finally:
        await engine.close()
