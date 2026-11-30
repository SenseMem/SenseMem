# Omni streaming and interaction memory

Connect continuous audio, video, and text streams to SenseMem's live ring buffer and dual-rate hierarchical event engine. SenseMem offers both synchronous/async chunk ingestion into `LiveWindow` and higher-level async reducers (`AsyncEventStream`, `AsyncCaptureStream`, `AsyncAudioStream`, `AsyncVisionStream`).

![Streaming finality separates speculative recall from durable capture.](assets/tech-report/streaming-personalization.png)

## Choose the smallest stream API

| Need | API |
| --- | --- |
| Append live chunks to the zero-blocking ring buffer and auto-seal `ATOMIC` events | `Memory.ingest_chunk()`, `Memory.flush_stream()`, `Memory.live_window()` |
| Compact sealed `ATOMIC` events into `EPISODE` and `DAY` summaries | `Memory.compact_events()` |
| Lazily add completed independent observations | `Memory.add_stream()` or `AsyncMemory.add_stream()` |
| Deliver an answer while the model is still writing it | `Memory.ask_stream()` or `AsyncMemory.ask_stream()` |
| Acknowledge already completed observations without waiting for models | `Memory.capture()` with `Memory.settle()`, or stream APIs with `capture=True` |
| Understand successive audio/video chunks and segment model-confirmed events | `AsyncEventStream` |
| Associate speculative snapshots with final commits (`UPDATE`/`FINAL`/`CANCEL`) | `AsyncCaptureStream` |
| Normalize PCM, VAD, and ASR state | `AsyncAudioStream` |
| Normalize encoded frames and visual descriptions | `AsyncVisionStream` |

For streamed answer output, see [`ask_stream`](api/python-memory.md#ask_stream).

## Non-blocking LiveWindow and dual-rate events

`ingest_chunk()` appends a `StreamChunk` into the in-memory `LiveWindow` ring buffer without blocking on an LLM. Once stage-1 boundary detection (`FastBoundaryDetector`) scores a duration, byte, or gap threshold, it seals the buffered window into a durable `ATOMIC` event (`MemoryRecord`) and returns `(snapshot, sealed)`:

```python
from datetime import datetime, timedelta, timezone

from sensemem import StreamChunk

now = datetime.now(timezone.utc)
chunk = StreamChunk(
    stream_id="cam-1",
    occurred_at=now,
    occurred_end=now + timedelta(seconds=2),
    text="Entering the workshop.",
    metadata={"camera": "front"},
)
snapshot, sealed = memory.ingest_chunk(chunk)
live_snapshots = memory.live_window(stream_id="cam-1")
```

To force-seal an active stream before its stage-1 boundary triggers, call `memory.flush_stream("cam-1")`. Both `browse_timeline()` and `search_events()` include active `LiveWindow` snapshots by default (`include_live=True`) alongside closed SQLite/Zvec events, so queries immediately reflect in-flight streams. Call `compact_events()` offline to roll sealed `ATOMIC` events into `EPISODE` and `DAY` summaries.

Configure live-window and boundary bounds in `MemorySettings` (`live_max_chunks_per_stream`, `live_max_bytes_per_stream`, `live_max_streams`, `boundary_min_event_seconds`, `boundary_max_event_seconds`, `boundary_max_event_bytes`). See [runtime settings](configuration/settings.md#streaming-and-boundary-settings).

## Automatic event segmentation

`AsyncEventStream` accepts independently decodable `EventChunk` values in time order (for example, codec groups beginning at video keyframes). The segmenter receives a bounded media window and returns complete events from its beginning; ongoing actions stay pending across pauses.

```python
from pathlib import Path

from sensemem import AsyncEventStream, Blob, EventChunk


async def video_chunks():
    for encoded_clip, occurred_at, occurred_end in codec_groups:
        yield EventChunk(
            Blob(encoded_clip, "video/mp4"),
            occurred_at=occurred_at,
            occurred_end=occurred_end,
        )


events = AsyncEventStream(
    async_memory,
    segmenter=segmenter,
    checkpoint_path=Path("capture-checkpoint.json"),
)
async for commit in events.consume(video_chunks()):
    print(commit.record.id, commit.record.occurred_at, commit.record.occurred_end)
```

`segmenter` is a caller-owned `EventSegmentationBackend`, such as `OpenAICompletion` configured for a media-capable endpoint. To pair synchronized camera and microphone streams, pass a two-element tuple of one audio `Blob` and one image/video `Blob` with a shared interval.

For continuous sources that must keep accepting media while a model is busy, separate durable acceptance from semantic processing:

```python
async def receive_media(chunks):
    async for chunk in chunks:
        await events.append(chunk)
        # Durable acceptance completes before model assessment.


async def analyze_available(*, source_ended=False):
    async for commit in events.process(end_of_stream=source_ended):
        print(commit.record.id)
```

`append()` requires `checkpoint_path` and returns once original media and its pending reference are flushed. The host schedules one `process()` loop independently; `process()` coalesces arrived chunks within the active window and byte budgets, and `process(end_of_stream=True)` requests a final assessment without forcing unfinished activities to close. See the [live demo](live-demo.md#implementation) for a complete continuous adapter.

Each confirmed event writes one or more `EPISODIC` records (splitting at `max_chunks`, 127 media parts, `max_buffer_bytes`, or a change in chunk context). Original content holds only captured media; the synopsis is stored separately as a `model_interpretation` part. Metadata under `event_segmentation` records `model`, `recipe`, shared `event_id`, `part_index`, `part_count`, the complete event interval, `summary`, and per-part chunk intervals, `asset_ids`, and `context`. Original media can be read via [`read_asset`](api/python-memory.md#read_asset) or [`zoom_in`](api/python-memory.md#zoom_in).

Supply `EventChunk(..., context=ObservationContext(...))` or a `context` sampler callback to preserve per-chunk place and pose at arrival time. While an unfinished event fits within `max_chunks` and `max_buffer_bytes`, assessments retain all original chunks; longer events roll forward using an explicitly labelled `complete=False` continuation synopsis plus the last analyzed chunk as context while keeping all original chunks on disk for final storage.

Bounds default to `max_streams=32`, `max_chunks=32` (minimum 2), `max_buffer_bytes=64 MiB` (active analysis window or storage part when checkpointed), and `max_pending_bytes=64 MiB` (durably staged input awaiting analysis). Each stream's chunks must have timezone-aware, contiguous, nonoverlapping intervals. `capture=True` defers write enrichment to `settle()` while segmentation still runs on the event stream. See [`AsyncEventStream`](api/python-streams.md#asynceventstream) and [`EventSegmentationBackend`](api/python-backends.md#eventsegmentationbackend).

### Resume continuous capture

With `checkpoint_path`, accepted chunks flush to a private manifest and content-addressed files in `<checkpoint_path>.media/` before inference. Reopen the same `data_dir` with the same `checkpoint_path`, segmenter recipe, `max_chunks`, and `max_buffer_bytes`, then call `process()` (or `consume()`). `events.positions` maps each `stream_id` to its last accepted end timestamp for resuming the source. Only one helper may own a checkpoint, and overlapping `process()`/`consume()` calls are rejected. Back up the manifest, `<checkpoint_path>.media/`, and `data_dir` together.

## Add completed observations

`Memory.add_stream()` consumes a lazy iterable of `ContentInput` or `StreamInput` values, committing each item before pulling the next so a later failure preserves the committed prefix.

```python
from datetime import datetime, timedelta, timezone

from sensemem import Blob, MemoryCategory, StreamInput

started = datetime(2026, 8, 31, 9, tzinfo=timezone.utc)
observation = StreamInput(
    (
        "The user is looking for the red toolbox.",
        Blob(frame_bytes, "image/png", "frame.png"),
        Blob(audio_bytes, "audio/wav", "speech.wav"),
    ),
    occurred_at=started,
    occurred_end=started + timedelta(seconds=2),
    metadata={"source": "companion_robot", "sequence": 17},
    memory_type=MemoryCategory.EPISODIC,
)

for source_record in memory.add_stream((observation,)):
    print(source_record.id)
```

`AsyncMemory.add_stream()` accepts an `AsyncIterable` and yields with `async for`. Keep mutable ASR hypotheses and overwritten file paths out of `add_stream()`.

## Fast capture

Use `capture()` when observations are final but the caller cannot block on transcription, embedding, and indexing:

```python
for observation in burst:
    memory.capture(observation)

while memory.settle(limit=32):
    pass
```

Inspect `pending_captures()` for `attempts`, `last_error`, and `awaiting`. Retry a record past its retry ceiling with `settle(memory_ids=...)`. See [memory operations](api/python-memory.md).

## Capture-event reducer

`AsyncCaptureStream` tracks independent `stream_id` lifecycles using `StreamEvent`:

| Phase | Payload | Retrieval | Durable write |
| --- | --- | --- | --- |
| `UPDATE` | Complete current immutable `ContentInput` snapshot | Speculative and coalesced | Never |
| `FINAL` | Exact final `ContentInput` or `StreamInput` | Exact-final confirmation | Once |
| `CANCEL` | None | Discarded and drained | Never |
| EOF before `FINAL` | — | Every open stream discarded and drained | Never |

```python
from sensemem import AsyncCaptureStream, StreamEvent, StreamPhase


async def camera_events():
    yield StreamEvent(StreamPhase.UPDATE, left_frame, stream_id="camera-left")
    yield StreamEvent(StreamPhase.UPDATE, right_frame, stream_id="camera-right")
    yield StreamEvent(StreamPhase.FINAL, left_clip, stream_id="camera-left")
    yield StreamEvent(StreamPhase.FINAL, right_clip, stream_id="camera-right")


capture = AsyncCaptureStream(async_memory, limit=8)
async for commit in capture.consume(camera_events()):
    print(commit.stream_id, commit.record.id, commit.prefetch, commit.retrieval_error)
```

`max_streams` defaults to 32. Passing `capture=True` to `AsyncCaptureStream`, `AsyncAudioStream`, `AsyncVisionStream`, or `add_stream()` commits finals via `capture()` and skips automatic retrieval (`pending_settlement=True`, `prefetch=None`):

```python
audio = AsyncAudioStream(async_memory, limit=8, capture=True)
async for commit in audio.consume(audio_packets()):
    assert commit.pending_settlement

while await async_memory.settle(limit=32):
    pass
```

## Native audio protocol

`AsyncAudioStream` reduces `PCMChunk`, `VADPacket`, `ASRPartial`, and `AcousticBoundary` into WAV observations:

```python
from sensemem import (
    AcousticBoundary,
    ASRPartial,
    AsyncAudioStream,
    AudioBoundary,
    PCMChunk,
    VADPacket,
)


async def audio_packets():
    yield VADPacket(True, stream_id="headset")
    yield PCMChunk(first_pcm, sample_rate_hz=16_000, stream_id="headset")
    yield ASRPartial("where is the red", stream_id="headset")
    yield PCMChunk(second_pcm, sample_rate_hz=16_000, stream_id="headset")
    yield ASRPartial("where is the red toolbox", stream_id="headset")
    yield AcousticBoundary(AudioBoundary.END, stream_id="headset")


audio = AsyncAudioStream(async_memory, limit=8)
async for commit in audio.consume(audio_packets()):
    print(commit.stream_id, commit.record.id)
```

Native-audio embedders receive changing WAV snapshots directly; text-only embedders use `ASRPartial` or a configured transcription backend. `VADPacket(active=False)` and `AudioBoundary.END` finalize; `CANCEL` and incomplete EOF never write.

## Native vision protocol

`AsyncVisionStream` reduces `VisionFrame`, `VisionPartial`, and `SceneBoundary` and keeps the latest frame per scene as its durable keyframe:

```python
from sensemem import (
    AsyncVisionStream,
    Blob,
    SceneBoundary,
    VisionBoundary,
    VisionFrame,
    VisionPartial,
)


async def vision_packets():
    yield VisionFrame(Blob(first_jpeg, "image/jpeg"), stream_id="camera-left")
    yield VisionPartial("a red toolbox beside the door", stream_id="camera-left")
    yield VisionFrame(Blob(latest_jpeg, "image/jpeg"), stream_id="camera-left")
    yield SceneBoundary(VisionBoundary.END, stream_id="camera-left")


vision = AsyncVisionStream(async_memory, limit=8)
async for commit in vision.consume(vision_packets()):
    print(commit.stream_id, commit.record.id)
```

With a text-only embedder, `VisionPartial` or a configured `VisionDescriptionBackend` supplies text; otherwise finalization fails explicitly rather than discarding frames.

## Observability

Organize interaction memories with `SEMANTIC` (preferences/facts), `EPISODIC` (situated observations), and `PROCEDURAL` (instructions returned as evidence, never executed).

Every completed stream item emits `sensemem.add` (or `sensemem.capture` when `capture=True`), and every started speculative search emits `sensemem.search`; see [observability](observability.md).
