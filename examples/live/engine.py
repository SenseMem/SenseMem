"""Core SenseMem Live engine: streaming AV input, async memory writes, and speculative recall."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal

from openai import OpenAI

from examples.live.config import LiveDemoConfig
from examples.live.models import (
    FastLocalEmbedder,
    FrameInsight,
    LiveModelProtocol,
    OfflineFallbackClient,
    OpenAIOmniClient,
)
from sensemem import (
    AsyncMemory,
    Blob,
    Memory,
    MemoryCategory,
    MemoryRecord,
    Modality,
    OpenAIEmbedder,
    SearchHit,
    SenseMemError,
    StreamChunk,
    StreamInput,
)

LOGGER = logging.getLogger(__name__)

RecallTrigger = Literal["visual_prewarm", "vad_start", "mid_speech", "final", "manual"]
EventPublisher = Callable[[dict[str, object]], Awaitable[None]]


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
    """Orchestrates live AV ingestion, async SenseMem writes, and speculative recall."""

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
        self._vision_task: asyncio.Task[None] | None = None
        self._recall_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._closing = False

        # Live sensory state
        self._latest_jpeg: bytes | None = None
        self._latest_visual_summary: str = ""
        self._pending_frame: tuple[bytes, float] | None = None
        self._last_frame_analyzed_at: float = 0.0

        # Latest-wins speculative recall state
        self._pending_recall: tuple[str, RecallTrigger] | None = None
        self._recall_revision: int = 0
        self._recall_cache: RecallSnapshot | None = None
        self._history: list[dict[str, str]] = []

    @property
    def memory(self) -> AsyncMemory:
        return self._memory

    @property
    def config(self) -> LiveDemoConfig:
        return self._config

    @property
    def latest_recall(self) -> RecallSnapshot | None:
        return self._recall_cache

    async def start(self) -> None:
        if self._settle_task is None:
            self._settle_task = asyncio.create_task(self._settle_loop(), name="omni-settle")

    async def close(self) -> None:
        self._closing = True
        self._settle_event.set()
        tasks = [
            task
            for task in (self._settle_task, self._vision_task, self._recall_task, *self._bg_tasks)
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
    # Stage 0: Streaming video ingestion + visual pre-warming
    # ------------------------------------------------------------------

    async def ingest_video_frame(
        self,
        jpeg: bytes,
        *,
        motion_score: float = 0.0,
        force_analyze: bool = False,
    ) -> None:
        """Zero-blocking live window write + coalesced async visual perception & pre-warming."""
        if not jpeg:
            return
        self._latest_jpeg = jpeg
        now = datetime.now(timezone.utc)
        chunk = StreamChunk(
            stream_id="cam",
            occurred_at=now,
            occurred_end=now + timedelta(seconds=1),
            text=self._latest_visual_summary,
            media=(Blob(jpeg, "image/jpeg", "frame.jpg"),),
            metadata={"source": "vision", "motion": round(motion_score, 3)},
        )
        with suppress(SenseMemError):
            await self._memory.ingest_chunk(chunk)

        elapsed = time.monotonic() - self._last_frame_analyzed_at
        should_analyze = (
            force_analyze
            or not self._latest_visual_summary
            or (motion_score >= 0.06 and elapsed >= 2.2)
            or elapsed >= 7.0
        )
        if not should_analyze:
            return
        self._pending_frame = (jpeg, motion_score)
        if self._vision_task is None or self._vision_task.done():
            self._vision_task = asyncio.create_task(self._vision_worker(), name="omni-vision")

    async def _vision_worker(self) -> None:
        while self._pending_frame is not None and not self._closing:
            jpeg, motion_score = self._pending_frame
            self._pending_frame = None
            t0 = time.perf_counter()
            try:
                insight = await self._model.analyze_frame(jpeg, self._latest_visual_summary)
            except Exception as exc:
                LOGGER.warning("Visual frame analysis failed: %s", exc)
                await self._broadcast(
                    {"type": "notice", "level": "warn", "text": f"视觉理解暂不可用: {exc}"}
                )
                continue
            self._last_frame_analyzed_at = time.monotonic()
            vision_ms = (time.perf_counter() - t0) * 1000.0
            await self._apply_frame_insight(
                jpeg, insight, motion_score=motion_score, vision_ms=vision_ms
            )

    async def _apply_frame_insight(
        self,
        jpeg: bytes,
        insight: FrameInsight,
        *,
        motion_score: float,
        vision_ms: float,
    ) -> None:
        self._latest_visual_summary = insight.scene_summary

        now = datetime.now(timezone.utc)
        with suppress(SenseMemError):
            await self._memory.ingest_chunk(
                StreamChunk(
                    stream_id="cam",
                    occurred_at=now,
                    occurred_end=now + timedelta(seconds=1),
                    text=insight.scene_summary,
                    metadata={"source": "vision", "motion": round(motion_score, 3)},
                )
            )

        await self._broadcast(
            {
                "type": "vision_state",
                "summary": insight.scene_summary,
                "keywords": list(insight.keywords),
                "changed": insight.changed,
                "vision_ms": round(vision_ms, 1),
            }
        )

        if insight.changed:
            await self._capture_memory(
                content=(insight.scene_summary, Blob(jpeg, "image/jpeg", "scene.jpg")),
                memory_type=MemoryCategory.EPISODIC,
                metadata={
                    "source": "vision",
                    "keywords": ", ".join(insight.keywords),
                },
            )
            # Stage 0: Visual Pre-Warming before the user even opens their mouth
            query = " ".join((insight.scene_summary, *insight.keywords)).strip()
            self.schedule_recall(query, trigger="visual_prewarm")
            await self.broadcast_memory_state()

    # ------------------------------------------------------------------
    # Stage 1: Pre-speech / Mid-speech speculative recall (latest-wins)
    # ------------------------------------------------------------------

    async def handle_vad_start(self) -> None:
        """Called the moment local VAD detects speech onset: immediately warm recall with vision."""
        if self._latest_visual_summary:
            self.schedule_recall(self._latest_visual_summary, trigger="vad_start")

    def schedule_recall(self, query: str, *, trigger: RecallTrigger) -> None:
        """Coalesce rapid interim speech or visual updates into latest-wins speculative search."""
        cleaned = query.strip()
        if not cleaned:
            return
        self._pending_recall = (cleaned, trigger)
        if self._recall_task is None or self._recall_task.done():
            self._recall_task = asyncio.create_task(self._recall_worker(), name="omni-recall")

    async def _recall_worker(self) -> None:
        while self._pending_recall is not None and not self._closing:
            query, trigger = self._pending_recall
            self._pending_recall = None
            snapshot = await self._execute_recall(query, trigger=trigger)
            if snapshot is not None:
                await self._broadcast({"type": "recall", **snapshot.to_dict()})

    async def _execute_recall(
        self,
        query: str,
        *,
        trigger: RecallTrigger,
        limit: int = 8,
    ) -> RecallSnapshot | None:
        t0 = time.perf_counter()
        try:
            result = await self._memory.search_events(query, limit=limit, include_live=True)
        except SenseMemError as exc:
            LOGGER.warning("Speculative recall failed: %s", exc)
            return None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._recall_revision += 1
        hits = tuple(_serialize_hit(hit) for hit in result.hits)
        snapshot = RecallSnapshot(
            revision=self._recall_revision,
            trigger=trigger,
            query=query,
            latency_ms=latency_ms,
            cache_hit=False,
            hits=hits,
        )
        self._recall_cache = snapshot
        return snapshot

    # ------------------------------------------------------------------
    # Stage 2: Speech final -> 0ms cache-hit injection + streaming reply
    # ------------------------------------------------------------------

    async def handle_speech_final(
        self,
        *,
        text: str = "",
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
        turn_id: str | None = None,
    ) -> dict[str, object]:
        """Finalize one user turn: reuse warm recall cache (0ms), stream reply, distill async."""
        final_text = text.strip()
        if not final_text and audio_bytes:
            with suppress(Exception):
                final_text = await self._model.transcribe_audio(audio_bytes, audio_mime)
        if not final_text:
            return {"turn_id": turn_id or "", "user_text": "", "assistant_text": ""}

        snapshot = await self._resolve_final_recall(final_text)
        await self._broadcast({"type": "recall", **snapshot.to_dict()})

        resolved_turn = turn_id or f"turn-{int(time.time() * 1000)}"
        await self._broadcast(
            {
                "type": "assistant_start",
                "turn_id": resolved_turn,
                "user_text": final_text,
                "recall_ms": round(snapshot.latency_ms, 1),
                "cache_hit": snapshot.cache_hit,
            }
        )

        recalled_texts = [item.content for item in snapshot.hits[:6]]
        chunks: list[str] = []
        try:
            async for delta in self._model.stream_reply(
                user_text=final_text,
                latest_jpeg=self._latest_jpeg,
                visual_summary=self._latest_visual_summary,
                recalled_memories=recalled_texts,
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
        self._history.append({"role": "user", "content": final_text})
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
                user_text=final_text,
                assistant_text=assistant_text,
                audio_bytes=audio_bytes,
                audio_mime=audio_mime,
                visual_summary=self._latest_visual_summary,
            )
        )
        return {
            "turn_id": resolved_turn,
            "user_text": final_text,
            "assistant_text": assistant_text,
            "recall": snapshot.to_dict(),
        }

    async def _resolve_final_recall(self, final_text: str) -> RecallSnapshot:
        if self._recall_task is not None and not self._recall_task.done():
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._recall_task), timeout=0.18)

        cached = self._recall_cache
        if cached is not None and _is_cache_reusable(cached, final_text):
            self._recall_revision += 1
            reused = RecallSnapshot(
                revision=self._recall_revision,
                trigger="final",
                query=final_text,
                latency_ms=0.0,
                cache_hit=True,
                hits=cached.hits,
            )
            self._recall_cache = reused
            return reused

        combined_query = (
            f"{final_text} {self._latest_visual_summary}".strip()
            if self._latest_visual_summary
            else final_text
        )
        fresh = await self._execute_recall(combined_query, trigger="final")
        if fresh is not None:
            return fresh
        return RecallSnapshot(
            revision=self._recall_revision,
            trigger="final",
            query=final_text,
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
        now = datetime.now(timezone.utc)
        with suppress(SenseMemError):
            await self._memory.ingest_chunk(
                StreamChunk(
                    stream_id="mic",
                    occurred_at=now,
                    occurred_end=now + timedelta(seconds=2),
                    text=f"用户说: {user_text}",
                    metadata={"source": "audio"},
                )
            )
        if audio_bytes:
            content: str | tuple[str, Blob] = (
                f"用户说: {user_text}",
                Blob(audio_bytes, audio_mime, "utterance.wav"),
            )
        else:
            content = f"用户说: {user_text}"
        await self._capture_memory(
            content=content,
            memory_type=MemoryCategory.EPISODIC,
            metadata={"source": "audio"},
        )

        try:
            extracted = await self._model.extract_memories(
                user_text=user_text,
                visual_summary=visual_summary,
                assistant_text=assistant_text,
            )
        except Exception as exc:
            LOGGER.warning("Async memory extraction failed: %s", exc)
            await self.broadcast_memory_state()
            return

        for note in extracted.memories:
            await self._capture_memory(
                content=note,
                memory_type=MemoryCategory.SEMANTIC,
                metadata={"source": "distilled"},
            )
        await self.broadcast_memory_state()

    async def _capture_memory(
        self,
        *,
        content: str | tuple[str, Blob],
        memory_type: MemoryCategory,
        metadata: dict[str, object],
    ) -> MemoryRecord | None:
        now = datetime.now(timezone.utc)
        ended = now + timedelta(milliseconds=100)
        try:
            if isinstance(content, tuple):
                text, blob = content
                is_image = blob.media_type.startswith("image/")
                needs_text_route = (
                    is_image and Modality.IMAGE not in self._memory.capabilities.embedding
                ) or (
                    blob.media_type.startswith("audio/")
                    and Modality.AUDIO not in self._memory.capabilities.embedding
                )
                if needs_text_route:
                    stream_item = StreamInput(
                        blob,
                        occurred_at=now,
                        occurred_end=ended,
                        metadata=metadata,
                        memory_type=memory_type,
                        description=text if is_image else None,
                        transcript=None if is_image else text,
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
                occurred_at=now,
                occurred_end=ended,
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
    # State snapshots for the UI
    # ------------------------------------------------------------------

    async def memory_state_payload(self) -> dict[str, object]:
        page = await self._memory.list(limit=40)
        pending = await self._memory.pending_captures()
        live = await self._memory.live_window()
        return {
            "type": "memory_state",
            "memories": [_serialize_record(rec) for rec in page.items],
            "pending_captures": len(pending),
            "live_chunks": sum(snap.chunk_count for snap in live),
            "live_streams": [
                {
                    "stream_id": snap.stream_id,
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


def _serialize_hit(hit: SearchHit) -> RecallItem:
    source = str(hit.metadata.get("source") or ("live" if hit.is_live else "memory"))
    return RecallItem(
        id=hit.id,
        content=hit.content,
        score=hit.score,
        memory_type=hit.memory_type.value,
        source=source,
        is_live=hit.is_live,
        occurred_at=(hit.occurred_at or hit.created_at).isoformat(),
        asset_url=_first_image_asset_url(hit.id, hit.assets),
    )


def _serialize_record(record: MemoryRecord) -> dict[str, object]:
    return {
        "id": record.id,
        "content": record.content,
        "memory_type": record.memory_type.value,
        "source": str(record.metadata.get("source") or "memory"),
        "occurred_at": (record.occurred_at or record.created_at).isoformat(),
        "asset_url": _first_image_asset_url(record.id, record.assets),
    }


def _first_image_asset_url(memory_id: str, assets: tuple[object, ...]) -> str | None:
    for asset in assets:
        media_type = getattr(asset, "media_type", "")
        asset_id = getattr(asset, "id", "")
        if (
            isinstance(media_type, str)
            and media_type.startswith("image/")
            and isinstance(asset_id, str)
        ):
            return f"/api/assets/{memory_id}/{asset_id}"
    return None


def _is_cache_reusable(cached: RecallSnapshot, final_text: str) -> bool:
    if (time.monotonic() - cached.timestamp) > 12.0:
        return False
    a = cached.query.strip().casefold()
    b = final_text.strip().casefold()
    if not a or not b:
        return False
    if a == b or b in a or a in b:
        return True
    set_a = {a[i : i + 2] for i in range(max(1, len(a) - 1))}
    set_b = {b[i : i + 2] for i in range(max(1, len(b) - 1))}
    overlap = len(set_a & set_b) / max(1, len(set_b))
    return overlap >= 0.55


def decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data URL (e.g. data:image/jpeg;base64,...) into raw bytes."""
    _, _, encoded = data_url.partition(",")
    return base64.b64decode(encoded or data_url)
