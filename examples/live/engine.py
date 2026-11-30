"""Core SenseMem Live engine: continuous AV stream, native video indexing, speculative recall, zoom-in."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal

from openai import OpenAI

from examples.live.config import LiveDemoConfig
from examples.live.media import extract_audio_wav, normalize_video_to_mp4
from examples.live.models import (
    ClipInsight,
    FastLocalEmbedder,
    LiveModelProtocol,
    OfflineFallbackClient,
    OpenAIOmniClient,
)
from sensemem import (
    AsyncMemory,
    Blob,
    ContentInput,
    Memory,
    MemoryCategory,
    MemoryRecord,
    Modality,
    OpenAIEmbedder,
    SearchHit,
    SenseMemError,
    StreamChunk,
    StreamInput,
    ZoomResolution,
)

LOGGER = logging.getLogger(__name__)

RecallTrigger = Literal["video_prewarm", "vad_start", "mid_speech", "final", "manual"]
EventPublisher = Callable[[dict[str, object]], Awaitable[None]]

_MIN_VECTOR_SCORE = 0.56
_SPEECH_UI_PROTECT_SECONDS = 8.0


@dataclass(frozen=True, slots=True)
class RecallItem:
    """Serialized memory hit for the live recall monitor."""

    id: str
    content: str
    score: float
    memory_type: str
    source: str
    is_live: bool
    occurred_at: str
    asset_url: str | None = None
    asset_media_type: str | None = None
    asset_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "content": self.content,
            "score": round(self.score, 4),
            "memory_type": self.memory_type,
            "source": self.source,
            "is_live": self.is_live,
            "occurred_at": self.occurred_at,
            "asset_url": self.asset_url,
            "asset_media_type": self.asset_media_type,
        }


@dataclass(frozen=True, slots=True)
class RecallSnapshot:
    """One completed speculative or final recall result with latency telemetry."""

    revision: int
    trigger: RecallTrigger
    query: str
    latency_ms: float
    cache_hit: bool
    hits: tuple[RecallItem, ...] = ()
    timestamp: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, object]:
        return {
            "revision": self.revision,
            "trigger": self.trigger,
            "query": self.query,
            "latency_ms": round(self.latency_ms, 1),
            "cache_hit": self.cache_hit,
            "hits": [item.to_dict() for item in self.hits],
        }


class LiveMemoryEngine:
    """Orchestrates continuous AV clips, native video SenseMem indexing, speculative recall, and zoom-in."""

    def __init__(
        self,
        config: LiveDemoConfig,
        *,
        memory: AsyncMemory | None = None,
        model_client: LiveModelProtocol | None = None,
    ) -> None:
        self._config = config
        self._memory = memory or _open_memory(config)
        self._model = model_client or _build_model_client(config)
        self._publishers: set[EventPublisher] = set()
        self._settle_event = asyncio.Event()
        self._settle_task: asyncio.Task[None] | None = None
        self._video_task: asyncio.Task[None] | None = None
        self._recall_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._closing = False

        # Continuous video + audio stream state
        self._recent_clips: deque[tuple[bytes, str, int]] = deque(maxlen=3)
        self._pending_clip: tuple[bytes, str, bytes | None, int, float] | None = None
        self._latest_visual_summary: str = ""
        self._last_live_text: str = ""
        self._last_captured_video_id: str | None = None
        self._clip_count: int = 0

        # Latest-wins speculative recall state
        self._pending_recall: tuple[ContentInput, str, RecallTrigger] | None = None
        self._recall_revision: int = 0
        self._speech_recall_cache: RecallSnapshot | None = None
        self._latest_recall: RecallSnapshot | None = None
        self._last_speech_activity_at: float = 0.0
        self._history: list[dict[str, str]] = []

    @property
    def memory(self) -> AsyncMemory:
        return self._memory

    @property
    def config(self) -> LiveDemoConfig:
        return self._config

    @property
    def latest_recall(self) -> RecallSnapshot | None:
        return self._latest_recall

    async def start(self) -> None:
        if self._settle_task is None:
            self._settle_task = asyncio.create_task(self._settle_loop(), name="live-settle")

    async def close(self) -> None:
        self._closing = True
        self._settle_event.set()
        tasks = [
            task
            for task in (self._settle_task, self._video_task, self._recall_task, *self._bg_tasks)
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._model.close()
        await self._memory.close()

    def subscribe(self, publisher: EventPublisher) -> None:
        self._publishers.add(publisher)

    def unsubscribe(self, publisher: EventPublisher) -> None:
        self._publishers.discard(publisher)

    async def _broadcast(self, payload: dict[str, object]) -> None:
        if not self._publishers or self._closing:
            return
        dead: list[EventPublisher] = []
        for pub in tuple(self._publishers):
            try:
                await pub(payload)
            except Exception:
                dead.append(pub)
        for pub in dead:
            self._publishers.discard(pub)

    # ------------------------------------------------------------------
    # Stage 0: True continuous video stream ingestion + native video pre-warm
    # ------------------------------------------------------------------

    async def ingest_video_clip(
        self,
        raw_bytes: bytes,
        *,
        media_type: str = "video/webm",
        duration_ms: int = 3000,
        motion_score: float = 0.0,
        force_analyze: bool = False,
    ) -> None:
        """Normalize a continuous AV clip to MP4, ingest into LiveWindow, and analyze async."""
        if not raw_bytes:
            return
        mp4_bytes, clean_mime = await asyncio.to_thread(
            normalize_video_to_mp4, raw_bytes, media_type
        )
        wav_bytes = await asyncio.to_thread(extract_audio_wav, mp4_bytes)
        self._clip_count += 1
        self._recent_clips.append((mp4_bytes, clean_mime, duration_ms))

        # 1. Zero-blocking video+audio clip ingestion into SenseMem LiveWindow
        now = datetime.now(timezone.utc)
        clip_blob = Blob(mp4_bytes, clean_mime, f"clip_{self._clip_count}.mp4")
        media_items: tuple[Blob, ...] = (
            (clip_blob, Blob(wav_bytes, "audio/wav", f"clip_{self._clip_count}.wav"))
            if wav_bytes
            else (clip_blob,)
        )
        chunk = StreamChunk(
            stream_id="av",
            occurred_at=now - timedelta(milliseconds=max(500, duration_ms)),
            occurred_end=now,
            text="",
            media=media_items,
            metadata={"source": "video", "duration_ms": duration_ms, "has_audio": bool(wav_bytes)},
        )
        with suppress(SenseMemError):
            await self._memory.ingest_chunk(chunk)

        await self._broadcast(
            {
                "type": "stream_stats",
                "clip_count": self._clip_count,
                "clip_kb": round(len(mp4_bytes) / 1024.0, 1),
                "has_audio": bool(wav_bytes),
                "media_type": clean_mime,
            }
        )

        # 2. Schedule coalesced video understanding & native text+video+audio capture
        should_analyze = force_analyze or not self._latest_visual_summary or motion_score >= 0.012
        if not should_analyze:
            return
        self._pending_clip = (mp4_bytes, clean_mime, wav_bytes, duration_ms, motion_score)
        if self._video_task is None or self._video_task.done():
            self._video_task = asyncio.create_task(self._video_worker(), name="live-video")

    async def _video_worker(self) -> None:
        while self._pending_clip is not None and not self._closing:
            mp4_bytes, clean_mime, wav_bytes, duration_ms, motion_score = self._pending_clip
            self._pending_clip = None
            t0 = time.perf_counter()
            try:
                insight = await self._model.analyze_video_clip(
                    mp4_bytes, clean_mime, self._latest_visual_summary
                )
            except Exception as exc:
                LOGGER.warning("Video clip analysis failed: %s", exc)
                await self._broadcast(
                    {"type": "notice", "level": "warn", "text": f"视频理解暂不可用: {exc}"}
                )
                continue
            vision_ms = (time.perf_counter() - t0) * 1000.0
            await self._apply_clip_insight(
                mp4_bytes,
                clean_mime,
                wav_bytes,
                duration_ms,
                insight,
                motion_score=motion_score,
                vision_ms=vision_ms,
            )

    async def _apply_clip_insight(
        self,
        mp4_bytes: bytes,
        clean_mime: str,
        wav_bytes: bytes | None,
        duration_ms: int,
        insight: ClipInsight,
        *,
        motion_score: float,
        vision_ms: float,
    ) -> None:
        summary = insight.action or insight.scene_summary
        is_duplicate = _is_near_duplicate_text(summary, self._last_live_text)
        self._latest_visual_summary = summary

        if insight.changed and not is_duplicate:
            self._last_live_text = summary
            now = datetime.now(timezone.utc)
            with suppress(SenseMemError):
                await self._memory.ingest_chunk(
                    StreamChunk(
                        stream_id="av",
                        occurred_at=now - timedelta(milliseconds=max(500, duration_ms)),
                        occurred_end=now,
                        text=summary,
                        metadata={"source": "video", "motion": round(motion_score, 3)},
                    )
                )

        await self._broadcast(
            {
                "type": "vision_state",
                "summary": summary,
                "action": insight.action,
                "keywords": list(insight.keywords),
                "changed": insight.changed and not is_duplicate,
                "vision_ms": round(vision_ms, 1),
            }
        )

        if insight.changed and not is_duplicate:
            stamp = int(time.time())
            video_blob = Blob(mp4_bytes, clean_mime, f"event_{stamp}.mp4")
            audio_blob = (
                Blob(wav_bytes, "audio/wav", f"event_{stamp}.wav")
                if wav_bytes and Modality.AUDIO in self._memory.capabilities.embedding
                else None
            )
            content_parts: tuple[str | Blob, ...] = (
                (summary, video_blob, audio_blob)
                if audio_blob is not None
                else (summary, video_blob)
            )
            record = await self._capture_memory(
                content=content_parts,
                memory_type=MemoryCategory.EPISODIC,
                duration_ms=duration_ms,
                metadata={
                    "source": "video",
                    "keywords": ", ".join(insight.keywords),
                    "duration_ms": duration_ms,
                    "has_audio": audio_blob is not None,
                },
            )
            if record is not None:
                self._last_captured_video_id = record.id

            # Stage 0: Native Video+Audio+Text Pre-Warming before the user speaks!
            if (time.monotonic() - self._last_speech_activity_at) > _SPEECH_UI_PROTECT_SECONDS:
                display_query = " ".join((summary, *insight.keywords)).strip()
                query_parts: list[str | Blob] = [display_query]
                if Modality.VIDEO in self._memory.capabilities.embedding:
                    query_parts.append(video_blob)
                if audio_blob is not None:
                    query_parts.append(audio_blob)
                query_input: ContentInput = (
                    tuple(query_parts) if len(query_parts) > 1 else display_query
                )
                self._schedule_recall_input(
                    query_input,
                    display_query=display_query,
                    trigger="video_prewarm",
                )
            await self.broadcast_memory_state()

    # ------------------------------------------------------------------
    # Stage 1: Pre-speech / Mid-speech speculative recall (latest-wins)
    # ------------------------------------------------------------------

    async def handle_vad_start(self) -> None:
        """Called the moment local VAD detects speech onset: immediately warm recall with vision."""
        self._last_speech_activity_at = time.monotonic()
        if self._latest_visual_summary:
            self.schedule_recall(self._latest_visual_summary, trigger="vad_start")

    def schedule_recall(self, query: str, *, trigger: RecallTrigger) -> None:
        """Coalesce rapid interim speech or manual queries into latest-wins speculative search."""
        cleaned = query.strip()
        if not cleaned:
            return
        if trigger in {"mid_speech", "vad_start"}:
            self._last_speech_activity_at = time.monotonic()
        self._schedule_recall_input(cleaned, display_query=cleaned, trigger=trigger)

    def _schedule_recall_input(
        self,
        query_input: ContentInput,
        *,
        display_query: str,
        trigger: RecallTrigger,
    ) -> None:
        self._pending_recall = (query_input, display_query, trigger)
        if self._recall_task is None or self._recall_task.done():
            self._recall_task = asyncio.create_task(self._recall_worker(), name="live-recall")

    async def _recall_worker(self) -> None:
        while self._pending_recall is not None and not self._closing:
            query_input, display_query, trigger = self._pending_recall
            self._pending_recall = None
            snapshot = await self._execute_recall(
                query_input,
                display_query=display_query,
                trigger=trigger,
            )
            if snapshot is not None:
                await self._broadcast({"type": "recall", **snapshot.to_dict()})

    async def _execute_recall(
        self,
        query_input: ContentInput,
        *,
        display_query: str,
        trigger: RecallTrigger,
        limit: int = 8,
    ) -> RecallSnapshot | None:
        t0 = time.perf_counter()
        include_live = trigger != "video_prewarm"
        try:
            result = await self._memory.search_events(
                query_input,
                limit=limit,
                include_live=include_live,
            )
        except SenseMemError as exc:
            LOGGER.warning("Speculative recall failed: %s", exc)
            return None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._recall_revision += 1

        exclude_ids = (
            {self._last_captured_video_id}
            if trigger == "video_prewarm" and self._last_captured_video_id is not None
            else set()
        )
        min_score = 0.0 if self._config.use_local_hash_embedder else _MIN_VECTOR_SCORE
        hits = _filter_and_dedup_hits(
            result.hits,
            exclude_ids=exclude_ids,
            min_score=min_score,
            max_items=6,
        )
        snapshot = RecallSnapshot(
            revision=self._recall_revision,
            trigger=trigger,
            query=display_query,
            latency_ms=latency_ms,
            cache_hit=False,
            hits=hits,
        )
        self._latest_recall = snapshot
        if trigger in {"mid_speech", "final"}:
            self._speech_recall_cache = snapshot
        return snapshot

    # ------------------------------------------------------------------
    # Stage 2: Speech final -> 0ms cache-hit + video-grounded streaming reply
    # ------------------------------------------------------------------

    async def handle_speech_final(
        self,
        *,
        text: str = "",
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
        turn_id: str | None = None,
    ) -> dict[str, object]:
        """Finalize one user turn: reuse matching mid-speech recall (0ms) or query with text+audio."""
        self._last_speech_activity_at = time.monotonic()
        wav_bytes = await asyncio.to_thread(extract_audio_wav, audio_bytes) if audio_bytes else None
        final_text = text.strip()
        if not final_text and audio_bytes:
            with suppress(Exception):
                final_text = await self._model.transcribe_audio(audio_bytes, audio_mime)
        if not final_text and not wav_bytes:
            return {"turn_id": turn_id or "", "user_text": "", "assistant_text": ""}

        snapshot = await self._resolve_final_recall(final_text, audio_wav=wav_bytes)
        await self._broadcast({"type": "recall", **snapshot.to_dict()})

        display_user = final_text or "[语音输入]"
        resolved_turn = turn_id or f"turn-{int(time.time() * 1000)}"
        await self._broadcast(
            {
                "type": "assistant_start",
                "turn_id": resolved_turn,
                "user_text": display_user,
                "recall_ms": round(snapshot.latency_ms, 1),
                "cache_hit": snapshot.cache_hit,
            }
        )

        recalled_texts = [item.content for item in snapshot.hits[:5]]
        recalled_media = await self._load_top_recalled_media(snapshot.hits)
        recent_video = (
            (self._recent_clips[-1][0], self._recent_clips[-1][1]) if self._recent_clips else None
        )
        chunks: list[str] = []
        try:
            async for delta in self._model.stream_reply(
                user_text=display_user,
                recent_video=recent_video,
                visual_summary=self._latest_visual_summary,
                recalled_memories=recalled_texts,
                recalled_media=recalled_media,
                history=self._history,
            ):
                chunks.append(delta)
                await self._broadcast(
                    {"type": "assistant_delta", "turn_id": resolved_turn, "delta": delta}
                )
        except Exception as exc:
            LOGGER.warning("Streaming reply failed: %s", exc)
            fallback = f"模型调用失败: {exc}"
            chunks.append(fallback)
            await self._broadcast(
                {"type": "assistant_delta", "turn_id": resolved_turn, "delta": fallback}
            )

        assistant_text = "".join(chunks).strip()
        self._history.append({"role": "user", "content": display_user})
        self._history.append({"role": "assistant", "content": assistant_text})
        if len(self._history) > 16:
            self._history = self._history[-16:]

        await self._broadcast(
            {
                "type": "assistant_done",
                "turn_id": resolved_turn,
                "text": assistant_text,
            }
        )

        self._spawn_bg(
            self._post_turn_memory_update(
                user_text=display_user,
                assistant_text=assistant_text,
                audio_bytes=wav_bytes or audio_bytes,
                audio_mime="audio/wav" if wav_bytes else audio_mime,
                visual_summary=self._latest_visual_summary,
            )
        )
        return {
            "turn_id": resolved_turn,
            "user_text": display_user,
            "assistant_text": assistant_text,
            "recall": snapshot.to_dict(),
        }

    async def _load_top_recalled_media(
        self,
        hits: Sequence[RecallItem],
    ) -> tuple[tuple[str, bytes, str], ...]:
        """Load the top recalled historical video/image asset so the VLM can inspect original evidence."""
        for hit in hits:
            if hit.is_live or hit.asset_id is None or hit.asset_media_type is None:
                continue
            if not hit.asset_media_type.startswith(("video/", "image/")):
                continue
            try:
                blob = await self._memory.read_asset(hit.id, hit.asset_id)
            except SenseMemError:
                continue
            return ((hit.content[:40], blob.data, blob.media_type),)
        return ()

    async def _resolve_final_recall(
        self,
        final_text: str,
        *,
        audio_wav: bytes | None = None,
    ) -> RecallSnapshot:
        if self._recall_task is not None and not self._recall_task.done():
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._recall_task), timeout=0.2)

        cached = self._speech_recall_cache
        if cached is not None and final_text and _is_cache_reusable(cached, final_text):
            self._recall_revision += 1
            reused = RecallSnapshot(
                revision=self._recall_revision,
                trigger="final",
                query=final_text,
                latency_ms=0.0,
                cache_hit=True,
                hits=cached.hits,
            )
            self._latest_recall = reused
            self._speech_recall_cache = reused
            return reused

        audio_blob = (
            Blob(audio_wav, "audio/wav", "query.wav")
            if audio_wav and Modality.AUDIO in self._memory.capabilities.embedding
            else None
        )
        query_input: ContentInput
        if final_text and audio_blob is not None:
            query_input = (final_text, audio_blob)
        elif audio_blob is not None:
            query_input = audio_blob
        else:
            query_input = final_text

        fresh = await self._execute_recall(
            query_input,
            display_query=final_text or "[原声音频检索]",
            trigger="final",
        )
        if fresh is not None:
            return fresh
        return RecallSnapshot(
            revision=self._recall_revision,
            trigger="final",
            query=final_text or "[原声音频检索]",
            latency_ms=0.0,
            cache_hit=False,
        )

    async def _post_turn_memory_update(
        self,
        *,
        user_text: str,
        assistant_text: str,
        audio_bytes: bytes | None,
        audio_mime: str,
        visual_summary: str,
    ) -> None:
        try:
            extracted = await self._model.extract_memories(
                user_text=user_text,
                visual_summary=visual_summary,
                assistant_text=assistant_text,
            )
        except Exception as exc:
            LOGGER.warning("Async memory extraction failed: %s", exc)
            return

        if not extracted.memories:
            return

        now = datetime.now(timezone.utc)
        for index, note in enumerate(extracted.memories):
            with suppress(SenseMemError):
                await self._memory.ingest_chunk(
                    StreamChunk(
                        stream_id="mic",
                        occurred_at=now,
                        occurred_end=now + timedelta(seconds=1),
                        text=note,
                        metadata={"source": "audio"},
                    )
                )
            content: str | tuple[str, Blob] = (
                (note, Blob(audio_bytes, audio_mime, "utterance.wav"))
                if index == 0 and audio_bytes
                else note
            )
            await self._capture_memory(
                content=content,
                memory_type=MemoryCategory.SEMANTIC,
                duration_ms=1000,
                metadata={"source": "audio" if index == 0 and audio_bytes else "distilled"},
            )
        await self.broadcast_memory_state()

    async def _capture_memory(
        self,
        *,
        content: ContentInput,
        memory_type: MemoryCategory,
        duration_ms: int,
        metadata: dict[str, object],
    ) -> MemoryRecord | None:
        now = datetime.now(timezone.utc)
        started = now - timedelta(milliseconds=max(100, duration_ms))
        try:
            if isinstance(content, tuple) and len(content) == 2 and isinstance(content[1], Blob):
                text = str(content[0])
                blob = content[1]
                is_visual = blob.media_type.startswith(("image/", "video/"))
                modality = (
                    Modality.VIDEO
                    if blob.media_type.startswith("video/")
                    else Modality.IMAGE
                    if blob.media_type.startswith("image/")
                    else Modality.AUDIO
                )
                if modality not in self._memory.capabilities.embedding:
                    stream_item = StreamInput(
                        blob,
                        occurred_at=started,
                        occurred_end=now,
                        metadata=metadata,
                        memory_type=memory_type,
                        description=text if is_visual else None,
                        transcript=None if is_visual else text,
                    )

                    async def _single() -> AsyncIterator[StreamInput]:
                        yield stream_item

                    record: MemoryRecord | None = None
                    async for committed in self._memory.add_stream(_single(), capture=True):
                        record = committed
                    if record is not None:
                        self._settle_event.set()
                    return record

            record = await self._memory.capture(
                content,
                metadata=metadata,
                memory_type=memory_type,
                occurred_at=started,
                occurred_end=now,
            )
        except SenseMemError as exc:
            LOGGER.warning("SenseMem capture failed: %s", exc)
            return None
        self._settle_event.set()
        return record

    async def _settle_loop(self) -> None:
        while not self._closing:
            await self._settle_event.wait()
            self._settle_event.clear()
            while not self._closing:
                try:
                    settled = await self._memory.settle(limit=16)
                except SenseMemError as exc:
                    LOGGER.warning("Background settle failed: %s", exc)
                    await asyncio.sleep(2.0)
                    break
                if not settled:
                    break
                await self.broadcast_memory_state()

    def _spawn_bg(self, coro: Coroutine[object, object, None]) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    # ------------------------------------------------------------------
    # SenseMem native progressive recall: Zoom-In, compaction, reset
    # ------------------------------------------------------------------

    async def zoom_in_event(self, event_id: str) -> dict[str, object]:
        """Extract high-FPS JPEG frames on demand from a live or persisted SenseMem video event."""
        result = await self._memory.zoom_in(
            event_id,
            resolution=ZoomResolution.HIGH_FPS_FRAMES,
            fps=2.0,
            max_frames=6,
        )
        frames: list[str] = []
        for asset in result.assets:
            if isinstance(asset, Blob) and asset.media_type.startswith("image/"):
                encoded = base64.b64encode(asset.data).decode("ascii")
                frames.append(f"data:{asset.media_type};base64,{encoded}")
        return {
            "event_id": result.event_id,
            "retention_tier": result.retention_tier.value,
            "degraded": result.degraded,
            "transcript": result.transcript,
            "frames": frames,
        }

    async def memory_state_payload(self) -> dict[str, object]:
        page = await self._memory.list(limit=40)
        pending = await self._memory.pending_captures()
        live = await self._memory.live_window()
        return {
            "type": "memory_state",
            "memories": [_serialize_record(rec) for rec in page.items],
            "pending_captures": len(pending),
            "live_chunks": sum(snap.chunk_count for snap in live),
            "clip_count": self._clip_count,
            "live_streams": [
                {
                    "stream_id": snap.stream_id,
                    "open_event_id": snap.open_event_id,
                    "chunk_count": snap.chunk_count,
                    "summary": snap.summary,
                }
                for snap in live
            ],
        }

    async def broadcast_memory_state(self) -> None:
        payload = await self.memory_state_payload()
        await self._broadcast(payload)

    async def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        return await self._memory.read_asset(memory_id, asset_id)

    async def compact_events(self) -> dict[str, object]:
        report = await self._memory.compact_events()
        await self.broadcast_memory_state()
        return {
            "episodes_created": report.episodes_created,
            "days_created": report.days_created,
        }

    async def clear_memories(self) -> int:
        deleted = 0
        while True:
            page = await self._memory.list(limit=100)
            if not page.items:
                break
            for rec in page.items:
                with suppress(SenseMemError):
                    await self._memory.delete(rec.id)
                    deleted += 1
            if not page.next_cursor:
                break
        self._last_live_text = ""
        self._latest_visual_summary = ""
        self._last_captured_video_id = None
        self._speech_recall_cache = None
        self._latest_recall = None
        self._history.clear()
        await self.broadcast_memory_state()
        return deleted


def _open_memory(config: LiveDemoConfig) -> AsyncMemory:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    if config.use_local_hash_embedder:
        embedder: FastLocalEmbedder | OpenAIEmbedder = FastLocalEmbedder(dimension=256)
    else:
        client = OpenAI(
            api_key=config.embedding_api_key,
            base_url=config.embedding_base_url,
        )
        embedder = OpenAIEmbedder(
            client,
            owns_client=True,
            embedding_model=config.embedding_model,
            embedding_dimension=config.embedding_dimension,
            embedding_request_format=config.embedding_request_format,
            embedding_capabilities=frozenset(
                {Modality.TEXT, Modality.IMAGE, Modality.AUDIO, Modality.VIDEO}
            ),
        )
    return AsyncMemory(Memory(config.data_dir, embedder=embedder))


def _build_model_client(config: LiveDemoConfig) -> LiveModelProtocol:
    if not config.has_llm:
        return OfflineFallbackClient()
    return OpenAIOmniClient(
        api_key=config.api_key,
        base_url=config.base_url,
        chat_model=config.chat_model,
        stt_model=config.stt_model,
    )


def _filter_and_dedup_hits(
    hits: Sequence[SearchHit],
    *,
    exclude_ids: set[str],
    min_score: float,
    max_items: int,
) -> tuple[RecallItem, ...]:
    kept: list[RecallItem] = []
    seen_texts: list[str] = []
    for hit in hits:
        if hit.id in exclude_ids:
            continue
        if not hit.is_live and hit.score < min_score:
            continue
        clean = hit.content.strip()
        if not clean:
            continue
        if any(_is_near_duplicate_text(clean, prev) for prev in seen_texts):
            continue
        seen_texts.append(clean)
        kept.append(_serialize_hit(hit))
        if len(kept) >= max_items:
            break
    return tuple(kept)


def _serialize_hit(hit: SearchHit) -> RecallItem:
    source = str(hit.metadata.get("source") or ("live" if hit.is_live else "memory"))
    content = hit.content.strip()
    if hit.is_live and len(content) > 220:
        content = content[-220:]
    asset_id, asset_url, asset_mime = _first_visual_asset(hit.id, hit.assets)
    return RecallItem(
        id=hit.id,
        content=content,
        score=hit.score,
        memory_type=hit.memory_type.value,
        source=source,
        is_live=hit.is_live,
        occurred_at=(hit.occurred_at or hit.created_at).isoformat(),
        asset_url=asset_url,
        asset_media_type=asset_mime,
        asset_id=asset_id,
    )


def _serialize_record(record: MemoryRecord) -> dict[str, object]:
    _asset_id, asset_url, asset_mime = _first_visual_asset(record.id, record.assets)
    return {
        "id": record.id,
        "content": record.content,
        "memory_type": record.memory_type.value,
        "source": str(record.metadata.get("source") or "memory"),
        "occurred_at": (record.occurred_at or record.created_at).isoformat(),
        "asset_url": asset_url,
        "asset_media_type": asset_mime,
    }


def _first_visual_asset(
    memory_id: str,
    assets: tuple[object, ...],
) -> tuple[str | None, str | None, str | None]:
    # Prefer video over image so the UI can play back the original clip and run Zoom-In.
    best_image: tuple[str, str, str] | None = None
    for asset in assets:
        media_type = getattr(asset, "media_type", "")
        asset_id = getattr(asset, "id", "")
        if not isinstance(media_type, str) or not isinstance(asset_id, str):
            continue
        url = f"/api/assets/{memory_id}/{asset_id}"
        if media_type.startswith("video/"):
            return asset_id, url, media_type
        if media_type.startswith("image/") and best_image is None:
            best_image = (asset_id, url, media_type)
    if best_image is not None:
        return best_image
    return None, None, None


def _is_near_duplicate_text(a: str, b: str) -> bool:
    norm_a = a.strip().casefold()
    norm_b = b.strip().casefold()
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    set_a = {norm_a[i : i + 2] for i in range(max(1, len(norm_a) - 1))}
    set_b = {norm_b[i : i + 2] for i in range(max(1, len(norm_b) - 1))}
    overlap = len(set_a & set_b) / max(1, min(len(set_a), len(set_b)))
    return overlap >= 0.85


def _is_cache_reusable(cached: RecallSnapshot, final_text: str) -> bool:
    if cached.trigger != "mid_speech":
        return False
    if (time.monotonic() - cached.timestamp) > 8.0:
        return False
    a = cached.query.strip().casefold()
    b = final_text.strip().casefold()
    if not a or not b:
        return False
    if a == b:
        return True
    set_a = {a[i : i + 2] for i in range(max(1, len(a) - 1))}
    set_b = {b[i : i + 2] for i in range(max(1, len(b) - 1))}
    overlap = len(set_a & set_b) / max(1, max(len(set_a), len(set_b)))
    return overlap >= 0.65


def decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data URL (e.g. data:video/mp4;base64,...) into raw bytes."""
    _, _, encoded = data_url.partition(",")
    return base64.b64decode(encoded or data_url)
