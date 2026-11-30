"""Unit tests for Stage-1 FastBoundaryDetector and Stage-2 EventEngine."""

from __future__ import annotations

import hashlib
import io
import math
import wave
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from sensemem import (
    CompactionReport,
    EmbedTask,
    EventLevel,
    Memory,
    MemorySettings,
    Modality,
    ModelInput,
    StreamChunk,
)
from sensemem.content import Blob
from sensemem.kernel.boundary import FastBoundaryDetector

T0 = datetime(2026, 6, 2, 10, 0, 0, tzinfo=timezone.utc)


class _DeterministicEmbedder:
    embedding_capabilities = frozenset(
        {Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO}
    )
    embedding_model = "det-embed"
    embedding_space = "det-embed:4:l2-v1"
    embedding_dimension = 4

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        del task
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            material = item.text.encode() + b"".join(asset.id.encode() for asset in item.assets)
            digest = hashlib.sha256(material).digest()
            raw = tuple(1.0 + digest[i] / 255.0 for i in range(4))
            norm = math.sqrt(sum(val * val for val in raw))
            vectors.append(tuple(val / norm for val in raw))
        return tuple(vectors)

    def close(self) -> None:
        pass


def _solid_png(rgb: tuple[int, int, int]) -> bytes:
    arr = np.full((16, 16, 3), rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _wav_amplitude(amplitude: int) -> bytes:
    buf = io.BytesIO()
    samples = np.full(1600, amplitude, dtype="<i2")
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(samples.tobytes())
    return buf.getvalue()


def test_fast_boundary_detector_triggers_without_llm() -> None:
    detector = FastBoundaryDetector(
        min_event_seconds=2.0,
        max_event_seconds=10.0,
        max_event_bytes=500,
        visual_threshold=0.2,
        audio_jump_threshold=0.4,
        embedding_threshold=0.3,
    )

    first = StreamChunk(
        stream_id="s1",
        occurred_at=T0,
        occurred_end=T0 + timedelta(seconds=1),
        media=(Blob(_solid_png((250, 0, 0)), "image/png", "r.png"),),
        embedding=(1.0, 0.0, 0.0, 0.0),
    )
    d1 = detector.observe("s1", first, open_started_at=T0, accumulated_bytes=50)
    assert d1.should_seal is False
    assert d1.reason == "below_min_duration"

    # Visual scene change past min_event_seconds triggers without any LLM call.
    second = StreamChunk(
        stream_id="s1",
        occurred_at=T0 + timedelta(seconds=2),
        occurred_end=T0 + timedelta(seconds=3),
        media=(Blob(_solid_png((0, 0, 250)), "image/png", "b.png"),),
        embedding=(0.0, 1.0, 0.0, 0.0),
    )
    d2 = detector.observe("s1", second, open_started_at=T0, accumulated_bytes=100)
    assert d2.should_seal is True
    assert d2.reason == "embedding_jump"

    detector.reset("s1")
    quiet = StreamChunk(
        stream_id="s2",
        occurred_at=T0,
        occurred_end=T0 + timedelta(seconds=1),
        media=(Blob(_wav_amplitude(100), "audio/wav", "q.wav"),),
    )
    detector.observe("s2", quiet, open_started_at=T0, accumulated_bytes=10)
    loud = StreamChunk(
        stream_id="s2",
        occurred_at=T0 + timedelta(seconds=3),
        occurred_end=T0 + timedelta(seconds=4),
        media=(Blob(_wav_amplitude(12_000), "audio/wav", "l.wav"),),
    )
    d_audio = detector.observe("s2", loud, open_started_at=T0, accumulated_bytes=20)
    assert d_audio.should_seal is True
    assert d_audio.reason == "audio_jump"

    d_bytes = detector.observe("s2", quiet, open_started_at=T0, accumulated_bytes=500)
    assert d_bytes.should_seal is True
    assert d_bytes.reason == "max_bytes"


def test_event_engine_ingest_flush_and_hierarchical_compaction(tmp_path: Path) -> None:
    settings = MemorySettings(
        boundary_min_event_seconds=2.0,
        boundary_max_event_seconds=10.0,
    )
    with Memory(tmp_path / "store", embedder=_DeterministicEmbedder(), settings=settings) as mem:
        # Chunk 1 stays open in live window; chunk 2 hits max_event_seconds and auto-seals.
        snap1, sealed1 = mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-1",
                occurred_at=T0,
                occurred_end=T0 + timedelta(seconds=1),
                text="Started morning setup",
                embedding=(1.0, 0.0, 0.0, 0.0),
            )
        )
        assert sealed1 is None
        assert snap1.chunk_count == 1

        _snap2, sealed2 = mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-1",
                occurred_at=T0 + timedelta(seconds=10),
                occurred_end=T0 + timedelta(seconds=11),
                text="Finished coffee prep",
                embedding=(1.0, 0.0, 0.0, 0.0),
            )
        )
        assert sealed2 is not None
        assert sealed2.event_level is EventLevel.ATOMIC
        assert sealed2.stream_id == "cam-1"

        # Add a second atomic event close in time via flush_stream so compaction groups both.
        mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-1",
                occurred_at=T0 + timedelta(seconds=30),
                occurred_end=T0 + timedelta(seconds=31),
                text="Opened notebook on desk",
                embedding=(1.0, 0.0, 0.0, 0.0),
            )
        )
        flushed = mem.flush_stream("cam-1")
        assert flushed is not None
        assert flushed.event_level is EventLevel.ATOMIC

        report = mem.compact_events(
            stream_id="cam-1",
            episode_gap_seconds=300.0,
            min_atomic_per_episode=2,
        )
        assert isinstance(report, CompactionReport)
        assert report.episodes_created == 1
        assert report.atomic_compacted == 2
        assert report.days_created == 1
        assert report.episodes_compacted == 1

        episodes = mem.browse_timeline(
            level=EventLevel.EPISODE, stream_id="cam-1", include_live=False
        )
        assert len(episodes) == 1
        assert set(episodes[0].source_event_ids) == {sealed2.id, flushed.id}

        days = mem.browse_timeline(level=EventLevel.DAY, stream_id="cam-1", include_live=False)
        assert len(days) == 1
        assert days[0].source_event_ids == (episodes[0].id,)

        # Idempotent re-run produces zero duplicate events.
        repeat = mem.compact_events(
            stream_id="cam-1",
            episode_gap_seconds=300.0,
            min_atomic_per_episode=2,
        )
        assert repeat == CompactionReport(
            episodes_created=0,
            days_created=0,
            atomic_compacted=0,
            episodes_compacted=0,
        )
