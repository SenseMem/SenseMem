"""Shared live-demo test fakes and media helpers."""

import asyncio
from collections.abc import Sequence
from datetime import datetime
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av
import numpy as np
from _feature_support import ATOMIC_MODALITIES

from sensemem import (
    AnswerPolicy,
    AnswerResult,
    AsyncMemory,
    ContentInput,
    EventLevel,
    Memory,
    MemorySpec,
    ModelError,
    ModelInput,
    SearchHit,
    SearchResult,
)


class GenerationStub:
    generation_capabilities = ATOMIC_MODALITIES

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        _ = question, answer_policy, exhaustive
        return AnswerResult("", hits=tuple(hits))

    def close(self) -> None:
        pass


def live_config(path: Path, *, generation: bool = False) -> MemorySpec:
    return MemorySpec.model_validate(
        {
            "data_dir": path,
            "embedding": {"provider": "openai"},
            "generation": {"provider": "openai", "model": "fixture"} if generation else None,
        }
    )


def make_recording(*, video: bool = True, frame_count: int = 24) -> bytes:
    encoded = BytesIO()
    with av.open(
        encoded,
        "w",
        format="mp4",
        options={"movflags": "empty_moov+default_base_moof+frag_keyframe"},
    ) as target:
        visual = target.add_stream("libvpx-vp9", rate=10) if video else None
        if visual is not None:
            visual.width = visual.height = 16
            visual.pix_fmt = "yuv420p"
            visual.codec_context.gop_size = 7
            visual.codec_context.options = {"deadline": "realtime", "cpu-used": "8"}
        audio = target.add_stream("libopus", rate=48_000)
        audio.layout = "mono"
        for index in range(frame_count):
            if visual is not None:
                frame = av.VideoFrame.from_ndarray(
                    np.full((16, 16, 3), index % 256, dtype=np.uint8), format="rgb24"
                )
                frame.pts = index
                frame.time_base = Fraction(1, 10)
                for packet in visual.encode(frame):
                    target.mux(packet)
            sound = av.AudioFrame.from_ndarray(np.zeros((1, 4800), dtype=np.float32), format="flt")
            sound.sample_rate = 48_000
            sound.pts = index * 4800
            sound.time_base = Fraction(1, 48_000)
            for packet in audio.encode(sound):
                target.mux(packet)
        if visual is not None:
            for packet in visual.encode():
                target.mux(packet)
        for packet in audio.encode():
            target.mux(packet)
    return encoded.getvalue()


class ControlledMemory(AsyncMemory):
    def __init__(self, memory: Memory) -> None:
        super().__init__(memory)
        self.calls: list[ContentInput] = []
        self.started: asyncio.Queue[ContentInput] = asyncio.Queue()
        self.completed: asyncio.Queue[SearchResult] = asyncio.Queue()
        self.release = asyncio.Event()
        self.block = False
        self.fail: str | None = None

    async def search_events(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        level: EventLevel | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        stream_id: str | None = None,
        include_live: bool = True,
    ) -> SearchResult:
        self.calls.append(query)
        self.started.put_nowait(query)
        if self.block and len(self.calls) == 1:
            await self.release.wait()
        if query == self.fail:
            raise ModelError("private provider failure", reason="timeout")
        result = await super().search_events(
            query,
            limit=limit,
            level=level,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            stream_id=stream_id,
            include_live=include_live,
        )
        self.completed.put_nowait(result)
        return result
