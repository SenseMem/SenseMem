# REST API

Share one SenseMem owner with HTTP clients. The REST adapter exposes memory writes, capture/settle, streaming chunks, event compaction, progressive recall (`timeline`, `events/search`, `live-window`, `zoom`, `operate`), tiered retention, entity state CRUD, search, and grounded answers under `/v1`, with typed JSON responses and SSE answers.

Jump to [startup](#start-the-adapter), [content](#content-input), [endpoints](#endpoints),
[response objects](#response-objects), [errors](#error-envelope), or [input limits](#input-limits).

## Surface

The optional FastAPI adapter exposes 22 paths (26 HTTP route operations) across `/healthz` and `/v1`. It validates transport input, calls the injected synchronous `Memory`, and serializes the public SDK values; it is not a separate storage or retrieval implementation.

REST accepts finalized media as inline base64 or existing asset IDs, plus streaming chunks on `POST /v1/streams/chunk`. Higher-level async packet reducers (`AsyncAudioStream`, `AsyncVisionStream`, `AsyncCaptureStream`, `AsyncEventStream`) stay Python-only in the application that owns the connection.

The generated OpenAPI schema is the machine-readable contract. A running application serves it at
`/openapi.json`, with Swagger UI at `/docs` and ReDoc at `/redoc`.

## Start the adapter

Install the server extra together with the extras required by the chosen backends and an ASGI
server of the deployment's choosing, construct one `Memory`, and inject it:

```bash
uv add "sensemem[local,server]"
```

```python
from sensemem import Memory
from sensemem.api import create_app

memory = Memory.from_config(
    {
        "data_dir": "./data/assistant",
        "embedding": {
            "provider": "sentence-transformers",
            "model": "google/embeddinggemma-2",
        },
    }
)
app = create_app(memory=memory)
```

```text
create_app(
    *,
    memory: Memory,
    tracer: Tracer | None = None,
) -> fastapi.FastAPI
```

With the host running, the smallest write is:

```bash
curl --fail-with-body \
  --header 'content-type: application/json' \
  --data '{"content":"The spare key is in the blue toolbox."}' \
  http://127.0.0.1:8000/v1/memories
```

Retrieve it through the same owner:

```bash
curl --fail-with-body \
  --header 'content-type: application/json' \
  --data '{"query":"Where is the spare key?","limit":3}' \
  http://127.0.0.1:8000/v1/search
```

The response's `hits` array contains the ranked records and their scores.

## Lifecycle and ownership

`create_app` borrows `memory`; it neither opens nor closes it. The host must keep that owner alive
for the app lifetime and close it, together with its caller-owned provider clients, during
shutdown. Run one process and one `Memory` for each physical `data_dir`; use a different directory
for another owner.

SenseMem adds no REST authentication. The host owns authentication, authorization, TLS, and
request-rate policy, through its gateway, service mesh, or FastAPI/Starlette middleware. See
[deployment](../deployment.md) for supported process shapes and [operations](../operations.md) for
shutdown and recovery.

The [single-process deployment example](../deployment.md#rest-owner) keeps memory and its
caller-owned model client in context managers around the server. Use that lifecycle when turning
the adapter snippet above into a runnable service. The `server` extra includes Uvicorn; another
ASGI server can also host the adapter.

## Contract

### Content input

The `content`, `query`, and `question` fields accept either a trimmed, non-blank string or an
ordered array of 1 through 16 strict content parts. Unknown fields are rejected.

| Part | Required fields | Source rule | Optional fields |
| --- | --- | --- | --- |
| `input_text` | `type`, `text` | `text` is trimmed and non-blank | none |
| `input_image` | `type` | exactly one of `image_url`, `file_id` | none |
| `input_file` | `type` | exactly one of `file_url`, `file_data`, `file_id` | `media_type`, `filename` |

The following illustrates the part shapes; replace the abbreviated media strings with complete
base64-encoded files before sending it:

```json
[
  {"type": "input_text", "text": "At the station"},
  {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
  {
    "type": "input_file",
    "file_data": "UklGRg==",
    "media_type": "audio/wav",
    "filename": "note.wav"
  }
]
```

`image_url` and `file_url` accept only base64 `data:` URLs. `file_data` is raw base64 and requires
a concrete image, video, or audio MIME type. An optional MIME type must agree with the data URL.
`filename` is a safe basename of at most 255 characters. Remote URLs, local paths, `file:` URLs,
and `input_image.detail` are not accepted. Fetch remote media in the host application or use the
[Python content contract](python-sdk.md#content-contract).

`file_id` is an existing asset's 64-character lowercase SHA-256 identifier in the same
`data_dir`. Its transport field accepts at most 255 characters so malformed IDs reach the shared
SDK validator and error contract.

### Endpoints

| Method and path | Operation ID | Input | Success |
| --- | --- | --- | --- |
| `GET /healthz` | `healthz` | none | `200 HealthResponse` |
| `GET /v1/health` | `health` | none | `200 HealthResponse` |
| `GET /v1/stats` | `getStats` | none | `200 StatsResponse` |
| `POST /v1/memories` | `createMemory` | `MemoryCreate` | `201 MemoryResponse` |
| `POST /v1/memories/capture` | `captureMemory` | `MemoryCreate` | `201 MemoryResponse` |
| `POST /v1/memories/settle` | `settleCaptures` | `SettleRequest` | `200 SettleResponse` |
| `GET /v1/memories` | `listMemories` | `limit`, `cursor` query parameters | `200 PageResponse` |
| `GET /v1/memories/{memory_id}` | `getMemory` | non-empty path value | `200 MemoryResponse` |
| `GET /v1/memories/{memory_id}/assets/{asset_id}` | `readAsset` | memory and asset IDs | `200` original binary media and MIME type |
| `DELETE /v1/memories/{memory_id}` | `deleteMemory` | non-empty path value | `200 DeleteResponse` |
| `POST /v1/search` | `searchMemories` | `QueryRequest` | `200 SearchResponse` |
| `POST /v1/ask` | `askMemory` | `AnswerRequest` | `200 AnswerResponse` |
| `POST /v1/ask/stream` | `askStream` | `AnswerRequest` | `200 text/event-stream` |
| `POST /v1/streams/chunk` | `ingestStreamChunk` | `StreamChunkRequest` | `200 StreamChunkResponse` |
| `POST /v1/streams/{stream_id}/flush` | `flushStream` | non-empty `stream_id` | `200 FlushStreamResponse` |
| `POST /v1/events/compact` | `compactEvents` | `CompactEventsRequest` | `200 CompactionResponse` |
| `GET /v1/timeline` | `browseTimeline` | `start`, `end`, `level`, `stream_id`, `include_live`, `limit` | `200 TimelineResponse` |
| `POST /v1/events/search` | `searchEvents` | `SearchEventsRequest` | `200 SearchResponse` |
| `GET /v1/live-window` | `liveWindow` | optional `stream_id` query parameter | `200 LiveWindowResponse` |
| `POST /v1/events/{event_id}/zoom` | `zoomInEvent` | `event_id` path + `ZoomRequest` | `200 ZoomResponse` |
| `POST /v1/operate` | `operate` | `OperateRequest` | `200 OperateResponse` |
| `POST /v1/retention/apply` | `applyRetention` | `RetentionApplyRequest` | `200 RetentionResponse` |
| `PUT /v1/entities/{entity_id}` | `upsertEntity` | `entity_id` path + `EntityUpsertRequest` | `200 EntityResponse` |
| `GET /v1/entities` | `listEntities` | `limit` query parameter (1–1,000, default 100) | `200 EntityListResponse` |
| `GET /v1/entities/{entity_id}` | `getEntity` | non-empty `entity_id` | `200 EntityResponse \| null` |
| `DELETE /v1/entities/{entity_id}` | `deleteEntity` | non-empty `entity_id` | `200 EntityDeleteResponse` |

Request fields and defaults are:

| Request | Fields |
| --- | --- |
| `MemoryCreate` | required `content`; optional `occurred_at`, `occurred_end`, `metadata`, `context`; `memory_type="semantic"` |
| `SettleRequest` | `limit=100`; `max_attempts=3`; optional `memory_ids` with 1–100 IDs |
| `QueryRequest` | required `query`; `limit=10`; `explain=false`; optional `memory_type`, `reference_at`, `occurred_from`, `occurred_until`, `scope` |
| `AnswerRequest` | required `question`; `limit=5`; `answer_policy="strict"`; optional `memory_type`, `reference_at`, `scope` |
| `StreamChunkRequest` | `stream_id="default"`; required `occurred_at`, `occurred_end`; `text=""`; `media=()`; `metadata={}`; optional `embedding` |
| `CompactEventsRequest` | optional `stream_id`; `episode_gap_seconds=300.0`; `min_atomic_per_episode=2` |
| `SearchEventsRequest` | required `query`; `limit=10`; optional `level`, `occurred_from`, `occurred_until`, `stream_id`; `include_live=true` |
| `ZoomRequest` | optional `start_ms`, `end_ms`; `resolution="clip"`; `fps=2.0`; `max_frames=16` |
| `OperateRequest` | required `operation`; optional `evidence_ids`; `query=""` |
| `RetentionApplyRequest` | optional `max_hot_bytes`, `max_warm_bytes`, `hot_ttl_seconds`, `warm_ttl_seconds`, `now` |
| `EntityUpsertRequest` | optional `label`, `state` |
| List memories query | `limit=100`; optional opaque `cursor` |

All timestamps must include a timezone. An event end requires a start and must be later than it (on `StreamChunkRequest`, `occurred_end >= occurred_at`). Search event bounds are a half-open overlap filter; two bounds require `occurred_until > occurred_from`, and records without `occurred_at` do not match. On `ZoomRequest`, `end_ms > start_ms` when both are supplied. Pass `next_cursor` back unchanged to continue listing.
Time and role behavior is defined in [memory types, time, and decay](../memory-types-time-and-decay.md).

`POST /v1/ask/stream` sends Server-Sent Events. Each incremental model delta is one
`event: delta` carrying `{"text":"..."}`. The final `event: result` carries the complete
`AnswerResponse`, including the grounded hits and abstention state. Deltas may contain the
insufficient-evidence marker; use the terminal result's cleaned `answer` as the canonical text.
The server waits for the first SDK chunk before committing the HTTP 200 response,
so failures before generation still use the ordinary JSON error envelope and status code. After a
delta has committed the response, a failure ends the stream with one `event: error` carrying that
same envelope; a stream therefore always ends with either `result` or `error` unless its client
disconnects.

The REST adapter emits a `sensemem.http.request` server span for every `/v1` request. It records
server time to headers, first non-empty response body byte, total completion time, response bytes,
status, the low-cardinality `http.route` template, and whether delivery was `buffered` or
`streaming`. These are server-side transport times; client-to-server network latency remains the
client's measurement.

An input `context` is an optional `ObservationContext` (`basis`, `source_id`, `confidence`,
`valid_from`, `valid_until`, `place_id`, `spatial`). `scope` is an optional `RetrievalScope`
filter (`valid_at`, `known_at`, `place_id`, `identity_id`, and paired `near`/`radius_m`). SQLite
authoritatively reapplies every scope filter after candidate retrieval.

Create-request context:

```json
{
  "content": "The mug is on the kitchen table.",
  "context": {
    "basis": "observation",
    "source_id": "camera-1:frame-42",
    "confidence": 0.94,
    "valid_from": "2026-08-27T09:00:00Z",
    "place_id": "kitchen",
    "spatial": {
      "frame_id": "home/map",
      "anchor": "subject",
      "x": 2.0,
      "y": 1.0,
      "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
      "position_uncertainty_m": 0.08
    }
  }
}
```

Search-request scope:

```json
{
  "query": "Where was the mug?",
  "scope": {
    "valid_at": "2026-08-27T10:00:00Z",
    "known_at": "2026-08-27T12:00:00Z",
    "place_id": "kitchen",
    "near": {"frame_id": "home/map", "anchor": "subject", "x": 2.0, "y": 1.0},
    "radius_m": 0.75
  }
}
```

Creation is content-addressed and idempotent. Deletion is also idempotent: `deleted` reports
whether a record existed. `askMemory` and `askStream` require an answerer configured in the
injected memory.

`captureMemory` commits without calling any model; the returned `MemoryResponse` is the same
content-addressed record `createMemory` would return for identical input. A new capture is durable
and readable through `getMemory` immediately, but is invisible to `searchMemories` until settled.
`settleCaptures` enriches, embeds, and indexes up to `limit` queued records in enqueue order and
returns how many settled; naming `memory_ids` bypasses the `max_attempts` ceiling.

### Retrieval trace

`POST /v1/search` with `"explain": true` returns a `trace` object beside `hits`.
Otherwise `trace` is `null`. See [retrieval diagnostics](../observability.md#retrieval-diagnostics)
for score components, rejection reasons, and threshold interpretation.

### Response objects

| Object | Fields |
| --- | --- |
| `AssetResponse` | `id`, `modality`, `media_type`, `size_bytes`, `sha256`, `name` |
| `MemoryResponse` | `id`, `content`, `modality`, `memory_type`, `event_level`, `stream_id`, `source_event_ids`, `retention_tier`, `assets`, `parts`, `created_at`, `occurred_at`, `occurred_end`, `metadata`, `place_id`, `forgotten_at` |
| `SearchHitResponse` | all memory fields plus `score` from 0 through 1 and `is_live` |
| `SearchResponse` | `hits`, `trace`; `trace` is `null` unless the request set `explain=true` |
| `AnswerResponse` | `answer`, `hits`, `abstained`, `abstention_reason` |
| `PageResponse` | `items`, `next_cursor` |
| `SettleResponse` | `settled` |
| `DeleteResponse` | `deleted` |
| `StatsResponse` | `records`, `earliest`, `latest`, `modalities`, `entities`, `named_entities`, `hot_bytes`, `warm_bytes`, `cold_bytes`, `live_streams`, `live_chunks` |
| `TimelineEntryResponse` | `id`, `level`, `stream_id`, `occurred_at`, `occurred_end`, `summary`, `thumbnail_asset_id`, `retention_tier`, `source_event_ids`, `is_live` |
| `TimelineResponse` | `entries` |
| `LiveWindowSnapshotResponse` | `stream_id`, `open_event_id`, `started_at`, `updated_at`, `chunk_count`, `summary`, `recent_text`, `asset_ids`, `duration_ms` |
| `LiveWindowResponse` | `snapshots` |
| `StreamChunkResponse` | `snapshot`, `sealed` (`MemoryResponse \| null`) |
| `FlushStreamResponse` | `sealed` (`MemoryResponse \| null`) |
| `CompactionResponse` | `episodes_created`, `days_created`, `atomic_compacted`, `episodes_compacted` |
| `ZoomAssetResponse` | `asset_id`, `modality`, `media_type`, `size_bytes`, `name`, `data_base64` |
| `ZoomResponse` | `event_id`, `resolution`, `start_ms`, `end_ms`, `retention_tier`, `degraded`, `assets`, `transcript`, `metadata` |
| `OperateResponse` | `status`, `answer`, `hits`, `reason`, `missing`, `scope_assurance` |
| `RetentionResponse` | `demoted_to_warm`, `demoted_to_cold`, `bytes_reclaimed`, `hot_bytes`, `warm_bytes` |
| `EntityResponse` | `entity_id`, `label`, `state`, `created_at`, `updated_at` |
| `EntityListResponse` | `entities` |
| `EntityDeleteResponse` | `deleted` |
| `CapabilitiesResponse` | `embedding`, `embedding_model`, `embedding_space`, `embedding_dimension`, `embedding_routes`, `generation`, `generation_routes`, `transcription`, `vision`, `face`, `reranking`, `reranking_model`, `generation_model`, `transcription_space`, `vision_model`, `face_model`, `speaker_recognition`, `operations` |
| `HealthResponse` | `status`, `capabilities` |

`modality` is `text`, `image`, `video`, `audio`, or `omni`. `memory_type` is `semantic`,
`episodic`, or `procedural`. `event_level` is `raw`, `atomic`, `episode`, `day`, or `state`.
`retention_tier` is `hot`, `warm`, or `cold`. `abstention_reason` is `no_evidence`,
`insufficient_evidence`, or `null`. `abstained` reports that the answerer emitted the reserved
`[insufficient_evidence]` token, or that grounding found no usable evidence at all; see
[the SDK contract](python-values.md#abstention-signal) for the exact rule.

`answer_policy` is `strict` or `best_effort` and belongs to the caller. `strict`, the default,
returns a fixed refusal sentence when the evidence is thin. `best_effort` returns the most likely
answer the evidence supports and instructs the model to choose an offered option for multiple
choice. On `POST /v1/ask/stream` the deltas are the provider's own and may carry the marker; the
terminal `result` event holds the cleaned answer.

`/healthz` and `/v1/health` report liveness and the composition behind the process:

```json
{
  "status": "ok",
  "capabilities": {
    "embedding": ["text"],
    "embedding_model": "test-text",
    "embedding_space": "test-text:1024",
    "embedding_dimension": 1024,
    "embedding_routes": [
      {"modalities": ["text"], "max_assets_per_modality": null}
    ],
    "generation": ["text"],
    "generation_routes": [["text"]],
    "transcription": ["audio"],
    "vision": [],
    "face": [],
    "reranking": [],
    "reranking_model": null,
    "generation_model": "qwen3-omni",
    "transcription_space": "funasr-nano:cam++",
    "vision_model": null,
    "face_model": null,
    "speaker_recognition": true,
    "operations": [
      "apply_retention",
      "ask",
      "browse_timeline",
      "compact_events",
      "live_window",
      "operate",
      "search_events",
      "transcribe",
      "zoom_in"
    ]
  }
}
```

The document is an immutable assembly snapshot: reading it opens no store and calls no model.
MCP instructions use the same renderer narrowed to registered tools; `sensemem doctor` reports
the full composition.

## Errors and limits

### Error envelope

Every REST failure before response streaming begins uses one flat JSON shape; a streaming `error`
event carries the same object after HTTP 200 has been committed:

```json
{
  "code": "validation_error",
  "reason": "input_invalid",
  "retryable": false,
  "stage": null,
  "subject": null,
  "message": "request validation failed",
  "trace_id": "trace_0123456789abcdef0123456789abcdef",
  "issues": [
    {
      "location": ["body", "content"],
      "message": "Field required",
      "type": "missing"
    }
  ]
}
```

`code` is the stable outer category. `reason` narrows it, `stage` identifies the failed pipeline
stage, and `subject` identifies an input, asset, memory, or batch position. Any may be `null` when
unclassified. `issues` is populated for request-schema failures. `trace_id` correlates the response
with owner logs.

For unauthenticated REST, `subject` is withheld for `storage_error`, `index_unavailable`, and
`internal_error` because it may name local server state. Provider exception details and credentials
are never serialized.

### Codes and reasons

| `code` | `reason` values used by the current implementation |
| --- | --- |
| `validation_error` | `input_invalid` |
| `request_too_large` | `payload_too_large` |
| `memory_not_found` | `memory_not_found` |
| `model_error` | unset, `backend_not_configured`, `unsupported_modality`, `auth_failed`, `rate_limited`, `quota_exhausted`, `provider_unavailable`, `timeout`, `connection_failed`, `request_rejected`, `context_length_exceeded`, `model_refused`, `response_invalid`, `payload_too_large`, `asset_unavailable`, `asset_changed`, `model_failed` |
| `model_output_truncated` | `output_truncated` |
| `storage_error` | unset, `capacity_exceeded`, `data_dir_in_use`, `schema_unsupported`, `io_failed`, `flush_failed`, `instance_unusable` |
| `index_unavailable` | unset, `index_missing` |
| `sensemem_error` | unset |
| `internal_error` | `unexpected` |
| `not_found`, `method_not_allowed`, `http_error` | unset |

`retryable` is true only for `capacity_exceeded`, `connection_failed`, `data_dir_in_use`, `flush_failed`,
`index_missing`, `provider_unavailable`, `rate_limited`, and `timeout`. A retryable 503 response
includes `Retry-After: 1`.

| Status | `reason` |
| --- | --- |
| 404 | unknown route; `memory_not_found` |
| 405 | method not allowed |
| 413 | `context_length_exceeded` for provider context overflow; `payload_too_large` for byte-based request or backend payload limits |
| 422 | `input_invalid`, `unsupported_modality` |
| 500 | `unexpected`, `schema_unsupported`, `io_failed`, `instance_unusable`, or a generic `SenseMemError` with no reason |
| 501 | `backend_not_configured` |
| 502 | `auth_failed`, `quota_exhausted`, `request_rejected`, `model_refused`, `response_invalid`, `output_truncated`, `asset_unavailable`, `asset_changed`, `model_failed`, or a `model_error` with no reason |
| 503 | `capacity_exceeded`, `connection_failed`, `timeout`, `rate_limited`, `provider_unavailable`, `data_dir_in_use`, `flush_failed`, `index_missing`, or a `storage_error` with no reason |

### Operations without a route

REST has no route for these Python operations:

| Operation | Boundary |
| --- | --- |
| `add_many`, `add_stream`, `pending_captures` | Use the Python SDK or local CLI, or send individual observations to `POST /v1/memories` / `POST /v1/memories/capture`. |
| `reindex`, `rebuild_index`, `optimize` | Index maintenance an operator schedules in the owning process. |

Use the [Python SDK](python-sdk.md) or local CLI for owner-only operations.

### Input limits

REST and MCP share a directory's 32 request slots before body parsing or framework worker
dispatch. Request bodies have a 30-second total read deadline; each response send has a 30-second
deadline. Body timeout returns the retryable 503 envelope with `reason="timeout"` and
`stage="transport.read"`. A stalled response send ends the response and releases its request
slot. Terminal answer streams return their worker before network delivery. See
[runtime limits](../operations.md#concurrency-and-overload) for process-wide budgets.

| Bound | REST value |
| --- | --- |
| Complete `/v1` request body | 8 MiB before JSON parsing |
| Content parts | 1 through 16 |
| One URL source string | 8,192 characters |
| Normalized text, including combined text parts | 65,536 characters |
| Search, answer, or page `limit` | 1 through 100 |
| Browse-timeline or list-entities `limit` | 1 through 1,000 |
| `ZoomRequest.max_frames` | 1 through 64 |
| Serialized metadata for one memory | 262,144 UTF-8 bytes |
| `file_id` or `filename` | 255 characters |
| `settleCaptures` `memory_ids` | 1 through 100 IDs |
| `settleCaptures` `max_attempts` | 1 or greater |

The owner-side Python input ceiling is 512 MiB per asset, but configured backends may be
lower; the [OpenAI adapter](python-adapters.md) has smaller inline request budgets.
