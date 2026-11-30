# Python async and streaming APIs

Use memory in an async application, ingest live chunks into `LiveWindow`, segment continuous media into complete events, and commit finalized observations. Async methods preserve the synchronous API's arguments, defaults, results, and errors.

See [the streaming guide](../omni-streaming-and-interaction-memory.md) for complete capture examples and update/final/cancel semantics.

| Need | API |
| --- | --- |
| Await ordinary memory, live-window, compaction, retention, and progressive recall operations | [AsyncMemory](#asyncmemory) |
| Understand continuous media and commit complete events | [AsyncEventStream](#asynceventstream) |
| Commit update/final/cancel events | [AsyncCaptureStream](#asynccapturestream) |
| Reduce audio or vision packets | [AsyncAudioStream](#asyncaudiostream), [AsyncVisionStream](#asyncvisionstream) |

## AsyncMemory

`AsyncMemory(memory: Memory)` wraps and owns one open `Memory`; `AsyncMemory.from_plugins()` and `AsyncMemory.from_config()` mirror their `Memory` counterparts. Operations keep identical parameters, defaults, and return types, executed on bounded worker pools while preserving tracing context:

```text
add_stream(
    contents: AsyncIterable[ContentInput | StreamInput],
    *,
    capture: bool = False,
) -> AsyncIterator[MemoryRecord]

ingest_chunk(chunk: StreamChunk) -> tuple[LiveWindowSnapshot, MemoryRecord | None]
flush_stream(stream_id: str) -> MemoryRecord | None
compact_events(...) -> CompactionReport
browse_timeline(...) -> tuple[TimelineEntry, ...]
search_events(...) -> SearchResult
live_window(stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]
zoom_in(event_id: str, ...) -> ZoomResult
operate(operation, ...) -> EvidenceOperationOutcome
apply_retention(...) -> RetentionReport
```

Cancelling an awaiter does not interrupt already-running synchronous work; capacity stays reserved until it finishes.

`StreamInput.interpretation` stores a model's lossy interpretation as a separate `model_interpretation` content part. Derived fields (`transcript`, `description`, `interpretation`) do not change the original record's content-addressed ID.

## AsyncEventStream

```text
AsyncEventStream(
    memory: AsyncMemory,
    *,
    limit: int = 10,
    capture: bool = False,
) -> None

positions: dict[str, datetime]

async AsyncEventStream.append(chunk: EventChunk) -> None
AsyncEventStream.process(*, end_of_stream: bool = False) -> AsyncIterator[StreamCommit]
AsyncEventStream.consume(chunks: AsyncIterable[EventChunk]) -> AsyncIterator[StreamCommit]
```

`EventChunk(content, occurred_at, occurred_end, stream_id="default", context=None)` holds one media `Blob` or a synchronized audio + image/video pair with timezone-aware, contiguous, nonoverlapping intervals per stream.

- `append()` stages a chunk in memory and records its end timestamp in `positions`.
- `process()` feeds queued chunks into `AsyncMemory.ingest_chunk()` and yields `StreamCommit` records when a boundary seals; pass `end_of_stream=True` to flush open stream state via `AsyncMemory.flush_stream()`.
- `consume()` streams chunks through `append()` and `process()`, then flushes at end of stream.

When `capture=True`, emitted `StreamCommit` values skip automatic prefetch (`pending_settlement=True`, `prefetch=None`, `retrieval_error=None`). See [automatic event segmentation](../omni-streaming-and-interaction-memory.md#automatic-event-segmentation).

## Async capture streams

### AsyncCaptureStream

```text
AsyncCaptureStream(
    memory: AsyncMemory,
    *,
    limit: int = 10,
    memory_type: MemoryCategory | None = None,
    reference_at: datetime | None = None,
    max_streams: int = 32,
    capture: bool = False,
) -> None
```

### AsyncAudioStream

```text
AsyncAudioStream(
    memory: AsyncMemory,
    *,
    limit: int = 10,
    memory_type: MemoryCategory | None = None,
    context: StreamContext = None,
    reference_at: datetime | None = None,
    max_streams: int = 32,
    capture: bool = False,
) -> None
```

### AsyncVisionStream

```text
AsyncVisionStream(
    memory: AsyncMemory,
    *,
    limit: int = 10,
    memory_type: MemoryCategory | None = None,
    context: StreamContext = None,
    reference_at: datetime | None = None,
    max_streams: int = 32,
    capture: bool = False,
) -> None
```

### consume

```text
AsyncCaptureStream.consume(events: AsyncIterable[StreamEvent]) -> AsyncIterator[StreamCommit]
AsyncAudioStream.consume(packets: AsyncIterable[AudioStreamPacket]) -> AsyncIterator[StreamCommit]
AsyncVisionStream.consume(packets: AsyncIterable[VisionStreamPacket]) -> AsyncIterator[StreamCommit]
```

`AsyncCaptureStream` maps `update` to speculative retrieval, `final` to durable commit, and `cancel` to discard. `AsyncAudioStream` reduces `PCMChunk`, `VADPacket`, `ASRPartial`, and `AcousticBoundary`; `AsyncVisionStream` reduces `VisionFrame`, `VisionPartial`, and `SceneBoundary`. `StreamContext` is a fixed `ObservationContext`, a zero-argument sampler called once per closed observation, or `None`. Passing `capture=True` commits finals via `capture()` and skips automatic retrieval (`pending_settlement=True`, `prefetch=None`, `retrieval_error=None`).
