# Python memory operations

Write searchable records with `add()`, defer inference with `capture()`, stream live chunks with `ingest_chunk()`, recall progressively with `browse_timeline()` / `search_events()` / `live_window()` / `zoom_in()` / `operate()`, or generate grounded answers with `ask()`. This reference defines the arguments, results, and lifecycle of each `Memory` operation.

See [construction and content](python-sdk.md) and [async streams](python-streams.md) for related APIs.

| Task | Methods |
| --- | --- |
| Write searchable records | [add](#add), [add_many](#add_many), [add_stream](#add_stream) |
| Defer model work | [capture](#capture), [settle](#settle), [pending_captures](#pending_captures) |
| Stream chunks and compact events | [ingest_chunk](#ingest_chunk), [flush_stream](#flush_stream), [compact_events](#compact_events) |
| Progressive agentic recall | [browse_timeline](#browse_timeline), [search_events](#search_events), [live_window](#live_window), [zoom_in](#zoom_in), [operate](#operate) |
| Search and answer | [search](#search), [ask](#ask), [ask_stream](#ask_stream) |
| Retention and entities | [apply_retention](#apply_retention), [upsert_entity](#upsert_entity), [get_entity](#get_entity), [list_entities](#list_entities), [delete_entity](#delete_entity) |
| Read, stats, or maintain | [get](#get), [read_asset](#read_asset), [list](#list), [stats](#stats), [delete](#delete), [reindex](#reindex), [rebuild_index](#rebuild_index), [optimize](#optimize) |

## add

```text
add(
    content: ContentInput,
    *,
    occurred_at: datetime | None = None,
    occurred_end: datetime | None = None,
    metadata: Mapping[str, object] | None = None,
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
    context: ObservationContext | None = None,
) -> MemoryRecord
```

Adds one content-addressed record, searchable on return. Repeating completed canonical input
is idempotent; pending capture enrichment can still run on retry. Original media remains stored.
Observation identity includes original ordered text/media parts, metadata, event time, memory type,
and observation context. Model-derived transcripts and descriptions do not create a new original
source. Use `ObservationContext.source_id` when the host knows several records share one origin.

## add_many

```text
add_many(
    contents: Sequence[ContentInput],
    *,
    occurred_at: Sequence[datetime | None] | None = None,
    occurred_end: Sequence[datetime | None] | None = None,
    metadata: Sequence[Mapping[str, object] | None] | None = None,
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
    context: Sequence[ObservationContext | None] | None = None,
) -> tuple[MemoryRecord, ...]
```

Uses one model batch and SQLite transaction. Per-item optional sequences must match content count.
Empty input returns `()`. At most 1,024 inputs are accepted before model/storage work.
Use streams for larger sets.

## add_stream

```text
add_stream(
    contents: Iterable[ContentInput | StreamInput],
    *,
    capture: bool = False,
) -> Iterator[MemoryRecord]
```

Requests one item at a time and yields each durable/searchable record before pulling another.
A later failure preserves earlier writes and identifies `contents[N]` in error subject.
With `capture=True`, new records are durable/readable but await settlement; existing readiness stays.

## capture

```text
capture(
    content: ContentInput,
    *,
    occurred_at: datetime | None = None,
    occurred_end: datetime | None = None,
    metadata: Mapping[str, object] | None = None,
    memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
    context: ObservationContext | None = None,
) -> MemoryRecord
```

Returns after SQLite commit and before model work. New records are available to `get`/`list` and
invisible to `search`/`ask` until settled. Existing searchable records retain vectors/readiness.
IDs match `add` for the same input. The same embedder-capability boundary rejects unusable input.

`MemoryRecord.parts` preserves the original text/media sequence through capture, settlement,
reopening, and search. Asset parts refer to `record.assets` by ID; derived transcript
and description parts remain distinguishable from caller text.

## settle

```text
settle(
    *,
    limit: int = 100,
    max_attempts: int = 3,
    memory_ids: Sequence[str] | None = None,
) -> int
```

Attempts deferred speech/transcription, vision descriptions, embedding, and index apply in enqueue order.
It appends derived text without replacing caller text. Successful rows leave the queue; failures
retain stage/reason/attempts while other rows can finish. The first failure is raised after the
batch, with its memory ID as subject.

Rows reaching `max_attempts` are skipped. Explicit `memory_ids` ignore that ceiling, skip unqueued IDs,
and let the host retry or prioritize records. Concurrent callers claim each record once;
disjoint work uses bounded workers. Plain text can embed in a batch. Index failures retain queue
and outbox; retry applies committed vectors without re-embedding.

`add`/`add_many` recover a queued record regardless of attempts. Opening, searching, answering,
and closing never settle implicitly; the host owns scheduling.

## pending_captures

```text
pending_captures(
    *,
    limit: int = 100,
    memory_ids: Sequence[str] | None = None,
    cursor: str | None = None,
) -> tuple[PendingCapture, ...]
```

Returns up to limit oldest pending rows. `PendingCapture` includes `memory_id`, `enqueued_at`,
`attempts`, `last_error`, and `awaiting`.

Use `memory_ids` to inspect specific rows. Absence means settled or never stored; `get` distinguishes
the two. See [the backlog runbook](../operations.md#capture-backlog-before-a-snapshot).
Pass the last item's `cursor` to continue in enqueue order, including when that row has since
settled or been deleted.

## Streaming, events, and retention

### ingest_chunk

```text
ingest_chunk(chunk: StreamChunk) -> tuple[LiveWindowSnapshot, MemoryRecord | None]
```

Appends one `StreamChunk` into the non-blocking `LiveWindow` ring buffer without blocking on an
LLM. When stage-1 `FastBoundaryDetector` triggers, seals buffered chunks into a durable `ATOMIC`
`MemoryRecord` and returns `(snapshot, sealed)`.

### flush_stream

```text
flush_stream(stream_id: str) -> MemoryRecord | None
```

Force-seals any open chunks currently buffered for `stream_id` in `LiveWindow`, returning the
sealed `MemoryRecord` or `None` if the stream buffer is empty.

### compact_events

```text
compact_events(
    *,
    stream_id: str | None = None,
    episode_gap_seconds: float = 300.0,
    min_atomic_per_episode: int = 2,
) -> CompactionReport
```

Idempotently compacts uncompacted `ATOMIC` events into `EPISODE` records and `EPISODE` records
into `DAY` summaries, preserving `source_event_ids` lineage. Uses the configured `answerer` when
available, or deterministic summary composition otherwise.

### apply_retention

```text
apply_retention(
    policy: RetentionPolicy | None = None,
    *,
    now: datetime | None = None,
) -> RetentionReport
```

Applies `HOT` -> `WARM` -> `COLD` tiered media retention using `policy` or `MemorySettings.retention`.
Returns `RetentionReport(demoted_to_warm, demoted_to_cold, bytes_reclaimed, hot_bytes, warm_bytes)`.

### upsert_entity

```text
upsert_entity(
    entity_id: str,
    *,
    label: str | None = None,
    state: Mapping[str, object] | None = None,
) -> EntityState
```

Creates or updates a lightweight entity cluster with optional `label` and JSON-compatible `state`.

### get_entity

```text
get_entity(entity_id: str) -> EntityState | None
```

Returns the `EntityState` for `entity_id`, or `None` if absent.

### list_entities

```text
list_entities(*, limit: int = 100) -> tuple[EntityState, ...]
```

Lists lightweight entity clusters ordered by most recently updated (`limit` up to `1,000`).

### delete_entity

```text
delete_entity(entity_id: str) -> bool
```

Deletes one entity cluster and returns whether it existed.

## Progressive recall

### browse_timeline

```text
browse_timeline(
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    level: EventLevel | None = None,
    stream_id: str | None = None,
    include_live: bool = True,
    limit: int = 50,
) -> tuple[TimelineEntry, ...]
```

Lists coarse `TimelineEntry` anchors across persisted events and optional active `LiveWindow`
snapshots (`limit` 1–1,000). Filter by timezone-aware `[start, end]`, `EventLevel`, or `stream_id`.

### search_events

```text
search_events(
    query: ContentInput,
    *,
    limit: int = 10,
    level: EventLevel | None = None,
    occurred_from: datetime | None = None,
    occurred_until: datetime | None = None,
    stream_id: str | None = None,
    include_live: bool = True,
) -> SearchResult
```

Searches closed storage and the `LiveWindow` ring buffer together, deduplicating and ranking by
score. Live-window hits carry `is_live=True`.

### live_window

```text
live_window(stream_id: str | None = None) -> tuple[LiveWindowSnapshot, ...]
```

Inspects active open-event snapshots in the non-blocking `LiveWindow` ring buffer, optionally
filtered to one `stream_id`.

### zoom_in

```text
zoom_in(
    event_id: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    resolution: ZoomResolution = ZoomResolution.CLIP,
    fps: float = 2.0,
    max_frames: int = 16,
) -> ZoomResult
```

Extracts high-resolution media slices (`CLIP`, `AUDIO` mono 16 kHz WAV, or `HIGH_FPS_FRAMES` JPEG
stills) for `event_id` via embedded PyAV, or returns tier-degraded fallbacks (`degraded=True`) when
the event has aged into `WARM` or `COLD` storage.

### operate

```text
operate(
    operation: str | Mapping[str, object],
    *,
    evidence_ids: Sequence[str] | None = None,
    query: str = "",
) -> EvidenceOperationOutcome
```

Hydrates `evidence_ids` or searches by `query` and executes one deterministic witnessed
`EvidenceOperation` (`select_sources`, `count`, `scalar`, `sum`, `difference`, `duration_delta`).

## search

```text
search(
    query: ContentInput,
    *,
    limit: int = 10,
    memory_type: MemoryCategory | None = None,
    reference_at: datetime | None = None,
    occurred_from: datetime | None = None,
    occurred_until: datetime | None = None,
    scope: RetrievalScope | None = None,
    explain: bool = False,
) -> SearchResult
```

Returns `SearchResult` with ranked hits and optional trace. Explain preserves hits and reports
IDs, score components, ranks, and rejections, excluding query/content/metadata/media/vectors/paths.

`reference_at` is timezone-aware; omission uses the resolved query clock or current UTC. Explicit
occurrence bounds are half-open event-overlap filters, exclude missing event times, and require
an increasing interval. Natural-language dates are a soft preference; coarse clock phrases need
not resolve a window.

Scope supplies `valid_at`/`known_at`, symbolic `place_id`, `identity_id`, or matching-frame metric
distance (`near` and non-negative `radius_m` must be paired). SQLite reapplies authoritative
filters. See [time and scope](../memory-types-time-and-decay.md).

Lexical-only candidates can receive exact persisted-vector scoring. Quantized modes rescore all
visible candidates from FP32 parts/query keys before relevance gating and ranking, using a wider
candidate pool. This cannot make ANN discovery exhaustive. Trace `index_ids` identify candidates
that admitted a parent, not every rescored part or route. Exact-score ties preserve an existing
match when possible.

## ask

```text
ask(
    question: ContentInput,
    *,
    limit: int = 5,
    memory_type: MemoryCategory | None = None,
    reference_at: datetime | None = None,
    scope: RetrievalScope | None = None,
    answer_policy: AnswerPolicy = "strict",
) -> AnswerResult
```

Requires an answerer. The resolved question clock is appended after routing whenever text reaches
the answerer, including transcribed speech. Returned hits describe delivered/declared evidence,
not the original retrieval ranking.

### Answer policy

Strict abstains on insufficient evidence with a readable fallback and reason. Best-effort requests
the most likely supported answer or offered choice, marking low confidence. Its terminal result
can therefore contain a useful answer and `abstained=True` together. With no hits, best-effort still
calls the model and reports `no_evidence`. Recognized marker text is removed from the terminal answer.

### Answer grounding

The ranked limit window is protected, with its best-hit modality floor. A modality absent from
the first limit hits can contribute its best hit in the last slot. `evidence_budget_chars` widens
this window with ranked records, pricing image/audio/video at 2000/4000/12000 characters.
`None` disables that tail, while optional planning/linked expansion can still add.

Media selection, transport limits, or fallback withholding media updates the delivered evidence view
deterministically. Assets stay leased through completion/failure, including concurrent deletion.

Default text answers report the fitted grounding pool; structured answers report only declared
support, intersected with grounded hits and retaining kernel order. Labels do not establish semantic
support. Use `search` to evaluate ranking.

Planning and packing controls live in [runtime settings](../configuration/settings.md).

## ask_stream

```text
ask_stream(
    question: ContentInput,
    *,
    limit: int = 5,
    memory_type: MemoryCategory | None = None,
    reference_at: datetime | None = None,
    scope: RetrievalScope | None = None,
    answer_policy: AnswerPolicy = "strict",
) -> Generator[AnswerChunk, None, AnswerResult]
```

Runs the same retrieval/grounding path and yields `AnswerChunk` text deltas followed
by one terminal result chunk. Chunks carry text or result, never both. With text output, provider
deltas can include the abstention marker; the terminal result carries the cleaned answer.

```python
answer = None
for chunk in memory.ask_stream("Where is the red toolbox?"):
    if chunk.result is None:
        print(chunk.text, end="", flush=True)
    else:
        answer = chunk.result
```

Validation happens at call time. Non-streaming backends produce one complete delta. Consume to
the terminal chunk or close an abandoned generator. A caller's pause between chunks remains inside
the model span; reasoning before visible text still contributes first-token latency.

Only one answer is delivered. Replaceable planned rounds buffer until selected; structured drafts
buffer until validation/rendering. Both policies can replan within `recall_rounds` after a usable
plan produces an abstention.

`AsyncMemory.ask_stream` returns an async generator. One reusable worker executes its entire stream;
eight are available per `Memory` across wrappers/REST. Overflow raises retryable `capacity_exceeded`
on first pull. Terminal consumption returns capacity; `aclose` cleans up an abandoned stream.

## get

```text
get(memory_id: str) -> MemoryRecord
```

Returns the canonical record. Unknown IDs raise `MemoryNotFoundError`.

## read_asset

```text
read_asset(memory_id: str, asset_id: str) -> Blob
```

Returns the original media bytes and MIME type after checking membership and SHA-256 integrity.
The asset stays leased during the read. Unknown memories raise `MemoryNotFoundError`; an asset
outside the named record raises `ValidationError`. This lets remote hosts deliver source media
without exposing local filesystem paths.

## list

```text
list(*, limit: int = 100, cursor: str | None = None) -> Page
```

Returns a `Page` of records using an opaque keyset cursor. Read `next_cursor` to continue.

## stats

```text
stats() -> dict[str, object]
```

Returns authoritative record counts, `earliest`/`latest` timestamps, `modalities`, `entities`,
`named_entities`, media tier totals (`hot_bytes`, `warm_bytes`, `cold_bytes`), and `LiveWindow`
counts (`live_streams`, `live_chunks`).

## delete

```text
delete(memory_id: str) -> bool
```

Physically removes a record from `get`/`list`/retrieval and returns whether it existed.
Repeated deletion returns `False`. It removes dependent embeddings, record/asset links, and
orphaned media assets no remaining record references. Physical deletion is irreversible.

## reindex

```text
reindex() -> int
```

Rebuilds Zvec from authoritative SQLite embeddings without calling the embedder. Returns the
number of memories rebuilt. See [index maintenance](../operations.md#index-maintenance-and-repair).

## rebuild_index

```text
rebuild_index() -> int
```

Alias for `reindex()`.

## optimize

```text
optimize() -> None
```

Merges and flushes staged derived-index vectors. It does not repair media or convert an embedding
space. Use the [maintenance runbook](../operations.md#index-maintenance-and-repair).
