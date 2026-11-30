# Core concepts

SenseMem turns observations and continuous streams into persistent hierarchical memory and brings evidence back to an agent's current task. One `Memory` instance handles live chunk buffering, event compaction, tiered media retention, retrieval, progressive recall, and grounded answers. Your application supplies observations, streams, model backends, and the agent's goals.

This guide explains the concepts behind the [quick start](quickstart.md). Use [configuration](configuration.md) to choose features, [architecture](architecture.md) for consistency guarantees, and the [SDK reference](api/python-sdk.md) for exact signatures.

## Streaming-native memory

SenseMem 2.0 combines four layers around one embedded store:

1. **Streaming media substrate:** stores original media in content-addressed storage (`assets/`) and uses embedded PyAV (`media_codec`) to inspect keyframes, segment video at GOP boundaries, and extract clips, 16 kHz mono WAV audio, or high-FPS JPEG frames on demand.
2. **Non-blocking `LiveWindow` + dual-rate `EventEngine`:** `ingest_chunk()` appends `StreamChunk` frames/text/audio into an in-memory ring buffer without blocking on an LLM. Fast stage-1 boundary detection (`FastBoundaryDetector`) seals `ATOMIC` events when duration, byte, or gap thresholds trigger, and `compact_events()` aggregates `ATOMIC` events offline into `EPISODE` and `DAY` summaries.
3. **Multi-resolution `TieredRetention`:** tracks media under `HOT`, `WARM`, and `COLD` tiers. `apply_retention()` demotes aged or over-budget hot/warm blobs so disk usage stays bounded while coarse summaries and transcripts remain searchable.
4. **Progressive agentic recall:** `browse_timeline()`, `search_events()`, `live_window()`, `zoom_in()`, and `operate()` let an agent inspect coarse history, search across closed storage and active streams together, fetch higher-fidelity media slices on demand, and execute deterministic evidence checks.

Applications can also write completed observations directly with `add()`, `add_many()`, or `capture()`, and query with `search()` or `ask()`.

## From input to evidence

```text
content -> model preparation -> SQLite commit -> Zvec projection
chunk   -> LiveWindow ring   -> stage-1 seal  -> ATOMIC -> EPISODE -> DAY
query   -> selected dense/lexical routes + LiveWindow -> SQLite hydration -> ranked evidence
```

SQLite is authoritative for records, embeddings, entity clusters, media metadata, and pending index work. Zvec is a derived search projection. Search results are hydrated from SQLite, and a missing Zvec index can be rebuilt from stored embeddings without re-embedding content.

Treat `Memory` as one embedded runtime boundary. Do not build application state by reading SQLite, `assets/`, or Zvec directly.

`capture()` commits the source before model work; `settle()` later enriches and indexes it. `get()` and `list()` can read an unsettled source, while retrieval waits for enrichment. The host schedules settlement; opening, searching, and closing never do it automatically.

## Content becomes a record

Python accepts one content atom or an ordered sequence of atoms:

| Atom | Use |
| --- | --- |
| `str` | Application text |
| `pathlib.Path` | A local media file copied into the asset store |
| `Blob` | In-memory media bytes with an explicit MIME type |
| `AssetRef` | Media already stored in the same data directory |

`add`, `search`, and `ask` share this `ContentInput` shape. `add_stream` also accepts `StreamInput`, so each completed observation can supply event time, metadata, memory type, transcript or visual description, and an `ObservationContext`. Continuous streams use `StreamChunk` (`ingest_chunk`) or `EventChunk` (`AsyncEventStream`). A URL-shaped `str` remains text; SenseMem never downloads it. Fetch remote media in the application, then pass a `Blob` or local `Path`. REST and MCP accept neither remote URLs nor server filesystem paths.

Each record has one modality. Text without media is `text`; text plus one media family keeps that media modality; multiple media families produce `omni`. For example, a caption and photo form one `image` record; text, a photo, and a voice recording form one `omni` record. Each record also carries an `event_level` (`RAW`, `ATOMIC`, `EPISODE`, `DAY`, `STATE`), optional `stream_id`, `source_event_ids`, and `retention_tier` (`HOT`, `WARM`, `COLD`).

`ObservationContext` is caller input for provenance, confidence, world-time validity (`valid_from`, `valid_until`), metric pose (`spatial`), and symbolic `place_id`. Repeating the same logical add returns the existing record without another model call. Media bytes are independently deduplicated, so records can share one immutable asset.

`delete()` removes the authoritative record and queues removal from the search projection. Shared media remains until no record or active lease references it. API deletion is not secure erasure from SQLite free pages, WAL files, snapshots, or backups; see the [security model](../SECURITY.md#storage-deletion-and-backups).

Metadata is JSON application payload. SenseMem stores and returns it but does not interpret it as a retrieval filter, tenant identifier, authorization rule, or isolation boundary.

## A data directory is one memory domain

```text
data_dir/
├── state.sqlite3
├── assets/
├── .sensemem.lock
└── zvec/
```

| Path | Role |
| --- | --- |
| `state.sqlite3` | Authoritative records, embeddings, entity states, metadata, and durable index outbox |
| `assets/` | Authoritative immutable media bytes |
| `zvec/` | Rebuildable search projection |
| `.sensemem.lock` | Operating-system lock target; its presence does not imply a live owner |

Exactly one live `Memory` may own a physical directory. Different live owners must use different directories.

Allocate separate directories for applications, accounts, benchmark cases, or any other data domains that must not share records. Use filesystem permissions and the deployment boundary for access control. See [deployment](deployment.md) and [operations](operations.md) for process, backup, and recovery procedures.

## Models are capabilities

Every memory requires an `EmbeddingBackend`. Other capabilities are optional:

| Capability | Enables |
| --- | --- |
| `GenerationBackend` | Grounded `ask()` answers, recall planning, and LLM-assisted compaction summaries |
| `TranscriptionBackend` or `SpeechBackend` | Audio/video text fallback and optional speech/speaker analysis |
| `FaceBackend` | Local face observations |
| `VisionDescriptionBackend` | Captions not-yet-described visual assets on every write (`add`/`add_many`/`settle`) |
| `RerankingBackend` | Semantic candidate reranking before final `limit` |

Routing follows each backend's declared atomic modalities. Unsupported media fails explicitly instead of being discarded.

Use `Memory.from_config()` for bundled adapters, `Memory.from_plugins()` for an explicit capability bundle, or `Memory(...)` for direct injection. `Memory` closes backend objects it receives; an adapter may leave its caller-supplied SDK client open. [Configuration](configuration.md) explains the three paths and ownership rules.

## Retrieval can return no evidence

`search()` and `search_events()` return a `SearchResult`; its `hits` field is a `tuple[SearchHit, ...]`. The relevance gate keeps weak matches out of an agent's context. An empty `hits` tuple is normal when no candidate clears `minimum_relevance`. With `limit=1`, SenseMem may also withhold an unresolved top-two tie. A score ranks hits against one query and does not move with the `limit` you ask for; it is not a global probability.

`ask()` uses the same retrieval path before calling a configured generation backend. Its `AnswerResult` reports the answer, the canonical hits used, and explicit abstention state. Calling `ask()` without an answerer is a configuration error.

Handle empty search results and answer abstention as ordinary outcomes. Use `search(..., explain=True)` for one local ranking investigation; normal telemetry intentionally omits candidate identifiers.

## Continue by task

- Choose adapters and policies in [configuration](configuration.md).
- Model roles, event time, validity windows, spatial scope, and decay in [memory types, time, and decay](memory-types-time-and-decay.md).
- Compact hierarchical events, apply tiered retention, and manage entities in [memory management](memory-management.md).
- Ingest completed observations or continuous streams in [omni streaming and interaction memory](omni-streaming-and-interaction-memory.md).
- Use [architecture](architecture.md) for transaction, recovery, and concurrency details.
