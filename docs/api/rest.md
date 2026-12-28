# REST API

Share one SenseMem owner with HTTP clients. The REST adapter exposes memory CRUD, deferred capture, hybrid search, grounded answers and SSE streaming, dual-clock `EvidenceAxis` streams and `EventSpan` windows, `ClaimGraph` queries and counter-evidence rollback, `UnifiedRecall` context search/ask, `SalienceBudgetScheduler` retention and backfill, and `PluginRuntime` inspection/execution under `/v1`.

Jump to [startup](#start-the-adapter), [content](#content-input), [endpoints](#endpoints),
[response objects](#response-objects), [errors](#error-envelope), or [input limits](#input-limits).

## Surface

The optional FastAPI adapter exposes 35 HTTP route operations (`GET /healthz` plus 34 routes under `/v1`) across 33 paths. It validates transport input, calls the injected synchronous `Memory`, and serializes the public SDK values; it is not a separate storage or retrieval implementation.

REST accepts finalized media as inline base64 or existing asset IDs, plus dual-clock `StreamFrame` payloads on `POST /v1/streams/frames`.

The generated OpenAPI schema is the machine-readable contract. A running application serves it at `/openapi.json`, with Swagger UI at `/docs` and ReDoc at `/redoc`.

## Start the adapter

Install the server extra together with the extras required by the chosen backends and an ASGI server of the deployment's choosing, construct one `Memory`, and inject it:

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

`create_app` borrows `memory`; it neither opens nor closes it. The host must keep that owner alive for the app lifetime and close it, together with its caller-owned provider clients, during shutdown. Run one process and one `Memory` for each physical `data_dir`; use a different directory for another owner.

SenseMem adds no REST authentication. The host owns authentication, authorization, TLS, and request-rate policy, through its gateway, service mesh, or FastAPI/Starlette middleware. See [deployment](../deployment.md) for supported process shapes and [operations](../operations.md) for shutdown and recovery.

The [single-process deployment example](../deployment.md#rest-owner) keeps memory and its caller-owned model client in context managers around the server. Use that lifecycle when turning the adapter snippet above into a runnable service. The `server` extra includes Uvicorn; another ASGI server can also host the adapter.

## Contract

### Content input

The `content`, `query`, and `question` fields accept either a trimmed, non-blank string or an ordered array of 1 through 16 strict content parts. Unknown fields are rejected.

| Part | Required fields | Source rule | Optional fields |
| --- | --- | --- | --- |
| `input_text` | `type`, `text` | `text` is trimmed and non-blank | none |
| `input_image` | `type` | exactly one of `image_url`, `file_id` | none |
| `input_file` | `type` | exactly one of `file_url`, `file_data`, `file_id` | `media_type`, `filename` |

The following illustrates the part shapes; replace the abbreviated media strings with complete base64-encoded files before sending it:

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

`image_url` and `file_url` accept only base64 `data:` URLs. `file_data` is raw base64 and requires a concrete image, video, or audio MIME type. An optional MIME type must agree with the data URL. `filename` is a safe basename of at most 255 characters. Remote URLs, local paths, `file:` URLs, and `input_image.detail` are not accepted. Fetch remote media in the host application or use the [Python content contract](python-sdk.md#content-contract).

`file_id` is an existing asset's 64-character lowercase SHA-256 identifier in the same `data_dir`. Its transport field accepts at most 255 characters so malformed IDs reach the shared SDK validator and error contract.

### Endpoints

| Method and path | Operation ID | Input | Success |
| --- | --- | --- | --- |
| `GET /healthz` | `healthz` | none | `200 HealthResponse` |
| `GET /v1/stats` | `getStats` | none | `200 StatsResponse` |
| `POST /v1/reindex` | `reindexMemories` | none | `200 ReindexResponse` |
| `POST /v1/optimize` | `optimizeMemory` | none | `200 StatusResponse` |
| `POST /v1/memories` | `createMemory` | `MemoryCreate` | `201 MemoryResponse` |
| `POST /v1/memories/batch` | `createMemories` | `MemoryBatchCreate` | `201 MemoryListResponse` |
| `POST /v1/memories/capture` | `captureMemory` | `MemoryCaptureCreate` | `201 MemoryResponse` |
| `GET /v1/memories` | `listMemories` | `limit`, `cursor` query parameters | `200 PageResponse` |
| `GET /v1/memories/{memory_id}` | `getMemory` | non-empty path value | `200 MemoryResponse` |
| `GET /v1/memories/{memory_id}/assets/{asset_id}` | `readAsset` | memory and asset IDs | `200` original binary media and MIME type |
| `DELETE /v1/memories/{memory_id}` | `deleteMemory` | non-empty path value | `200 DeleteResponse` |
| `POST /v1/search` | `searchMemories` | `QueryRequest` | `200 SearchResponse` |
| `POST /v1/ask` | `askMemory` | `AnswerRequest` | `200 AnswerResponse` |
| `POST /v1/ask/stream` | `askStream` | `AnswerRequest` | `200 text/event-stream` |
| `POST /v1/streams/frames` | `ingestStreamFrame` | `StreamFrameRequest` | `200 StatusResponse` |
| `POST /v1/streams/flush` | `flushEvidence` | `FlushEvidenceRequest` | `200 EvidenceFlushResponse` |
| `GET /v1/streams/clocks` | `evidenceClockReport` | none | `200 ClockReportMapResponse` |
| `POST /v1/streams/{stream_id}/window` | `loadEvidenceWindow` | `stream_id` path + `LoadWindowRequest` | `200 ChannelSliceMapResponse` |
| `POST /v1/spans/seal` | `sealEvidenceSpan` | `SealSpanRequest` | `200 EventSpanResponse` |
| `POST /v1/spans/{span_id}/zoom` | `zoomEvidenceSpan` | `span_id` path + `ZoomSpanRequest` | `200 PluginExecutionListResponse` |
| `POST /v1/spans/{span_id}/salience` | `boostSpanSalience` | `span_id` path + `BoostSalienceRequest` | `200 SalienceSnapshotResponse` |
| `POST /v1/retention/apply` | `applyEvidenceRetention` | `EvidenceRetentionRequest` | `200 EvidenceRetentionResponse` |
| `POST /v1/backfill/step` | `stepBackfill` | `BackfillStepRequest` | `200 BackfillReportResponse` |
| `GET /v1/claims` | `queryClaims` | optional `kind`, `subject_id`, `plugin_id`, `status`, `span_id`, `since_epoch` query params | `200 ClaimListResponse` |
| `GET /v1/claims/view` | `claimView` | required `subject_id`, `predicate` query params | `200 ClaimViewValueResponse` |
| `POST /v1/claims/counter-evidence` | `injectCounterEvidence` | `CounterEvidenceRequest` | `200 RevocationReportResponse` |
| `GET /v1/entities/clusters` | `entityClusters` | none | `200 EntityClusterListResponse` |
| `POST /v1/recall/associative` | `associativeRecall` | `AssociativeQueryRequest` | `200 RecallHitListResponse` |
| `POST /v1/context/search` | `searchContext` | `ContextSearchRequest` | `200 RecallHitListResponse` |
| `POST /v1/context/ask` | `askContext` | `ContextAskRequest` | `200 ContextAskResponse` |
| `POST /v1/context/compile` | `compileContext` | `ContextCompileRequest` | `200 CompiledContext \| cascade_text` |
| `GET /v1/plugins` | `listPlugins` | none | `200 PluginManifestListResponse` |
| `GET /v1/plugins/{plugin_id}/breaker` | `pluginBreaker` | non-empty `plugin_id` path value | `200 PluginBreakerResponse` |
| `POST /v1/plugins/{plugin_id}/spans/{span_id}/run` | `runPluginOnSpan` | `plugin_id`, `span_id` paths + `RunPluginOnSpanRequest` | `200 PluginExecutionResponse` |
| `POST /v1/plugins/{plugin_id}/revoke` | `revokePluginClaims` | `plugin_id` path + `RevokePluginRequest` | `200 RevocationReportResponse` |

Request fields and defaults are:

| Request | Fields |
| --- | --- |
| `MemoryCreate` | required `content`; optional `occurred_at`, `occurred_end`, `metadata`, `context`; `memory_type="semantic"`; `defer=false` |
| `MemoryCaptureCreate` | same fields as `MemoryCreate`, with `defer=true` by default (explicit `"defer": false` is honored) |
| `MemoryBatchCreate` | required `items` (1–1,024 `MemoryBatchItem` entries with `content` and optional `occurred_at`, `occurred_end`, `metadata`, `context`); `memory_type="semantic"`; `defer=false` |
| `QueryRequest` | required `query`; `limit=10`; `explain=false`; optional `memory_type`, `reference_at`, `occurred_from`, `occurred_until`, `scope`; `max_tier="L2"`; optional `deadline_ms` |
| `AnswerRequest` | required `question`; `limit=5`; `answer_policy="strict"`; optional `memory_type`, `reference_at`, `scope`, `writeback`, `progressive_zoom`; `max_tier="L2"`; optional `deadline_ms` |
| `StreamFrameRequest` | required `stream_id`, `channel_id`, `mono_ns`, `wall_utc_ns`, `media_type`; exactly one of `payload_base64` or `samples` (requires `sample_rate_hz`); optional `mono_end_ns`; `sample_count=0`; `axis_count=0`; `metadata={}`; `auto_seal=true` |
| `FlushEvidenceRequest` | optional `stream_id`, `before_mono_ns` |
| `LoadWindowRequest` | required `mono_start_ns`, `mono_end_ns`; optional `channels` |
| `SealSpanRequest` | required `stream_id`, `mono_start_ns`, `mono_end_ns`; optional `span_id`, `initial_surprise=null`; `run_plugins=false` |
| `ContextCompileRequest` | required `query`; `limit=24`; `accepted_media_types=["text/*"]`; `max_tokens=24000`; `max_media_items=12`; `max_video_items=4`; `max_audio_items=8`; `ordering_profile="two_zone_radix"`; `max_tier="L2"`; optional `deadline_ms`; `render_format="ir"` |
| `ZoomSpanRequest` | optional `plugin_ids` |
| `BoostSalienceRequest` | required `delta`; `related_span_ids=()`; `decay=0.5` |
| `EvidenceRetentionRequest` | required `budget_bytes`; optional `span_sizes` |
| `BackfillStepRequest` | `max_steps=10` (1–10,000); `respect_budget=true` |
| `AssociativeQueryRequest` | `text=""`; optional `embedding`, `mono_from_ns`, `mono_until_ns`, `place`, `trajectory`, `activity`; `co_present_entities=()`; `entity_ids=()`; `limit=10`; `max_tier="L2"`; optional `deadline_ms`; `include_history=false`; optional `valid_at_ns` |
| `ContextSearchRequest` | required `query` (`AssociativeQueryRequest`); optional `query_embedding`, `read_policy_id` |
| `ContextAskRequest` | required `question`; optional `query` (`AssociativeQueryRequest`), `query_embedding`, `read_policy_id` |
| `ClaimDraftInput` | required `kind`, `subject_id`, `predicate`, `object_value`, `evidence_refs` (min 1), `valid_from_ns`; `confidence=1.0`; optional `event_time_ns`, `valid_until_ns`; `depends_on=()` |
| `CounterEvidenceRequest` | required `source_id`, `target_claim_ids` (min 1); `replacement_drafts=()` (`ClaimDraftInput`); `reason="counter_evidence"` |
| `RunPluginOnSpanRequest` | `tier="seal_time"`; `env_bucket="default"` |
| `RevokePluginRequest` | optional `plugin_version`; `reason="plugin_unloaded"` |
| List memories query | `limit=100`; optional opaque `cursor` |

All timestamps must include a timezone. An event end requires a start and must be later than it. Search event bounds are a half-open overlap filter; two bounds require `occurred_until > occurred_from`, and records without `occurred_at` do not match. On `SealSpanRequest` and `LoadWindowRequest`, `mono_end_ns >= mono_start_ns`. Pass `next_cursor` back unchanged to continue listing.

`POST /v1/ask/stream` sends Server-Sent Events. Each incremental model delta is one `event: delta` carrying `{"text":"..."}`. Between answer rounds, `event: status` carries `{"status":"zooming"}`, `{"status":"calling_tool"}`, or `{"status":"replanning"}`; deltas only ever belong to the final round. The final `event: result` carries the complete `AnswerResponse`, including the grounded hits and abstention state. Deltas may contain the insufficient-evidence marker; use the terminal result's cleaned `answer` as the canonical text. The server waits for the first SDK chunk before committing the HTTP 200 response, so failures before generation still use the ordinary JSON error envelope and status code. After a delta has committed the response, a failure ends the stream with one `event: error` carrying that same envelope; a stream therefore always ends with either `result` or `error` unless its client disconnects.

The REST adapter emits a `sensemem.http.request` server span for every `/v1` request. It records server time to headers, first non-empty response body byte, total completion time, response bytes, status, the low-cardinality `http.route` template, and whether delivery was `buffered` or `streaming`. These are server-side transport times; client-to-server network latency remains the client's measurement.

An input `context` is an optional `ObservationContext` (`basis`, `source_id`, `confidence`, `valid_from`, `valid_until`, `place_id`, `spatial`). `scope` is an optional `RetrievalScope` filter (`valid_at`, `known_at`, `place_id`, `identity_id`, and paired `near`/`radius_m`). SQLite authoritatively reapplies every scope filter after candidate retrieval.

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

Creation is content-addressed and idempotent. Deletion is also idempotent: `deleted` reports whether a record existed. `askMemory` and `askStream` require an answerer configured in the injected memory. `captureMemory` defaults to `defer=true`, committing raw `EvidenceAxis` frames, the `EventSpan`, and `ClaimGraph` claims without calling any model or embedder; passing `"defer": false` runs the full embedding and indexing path.

### Retrieval trace

`POST /v1/search` with `"explain": true` returns a `trace` object beside `hits`. Otherwise `trace` is `null`. See [retrieval diagnostics](../observability.md#retrieval-diagnostics) for score components, rejection reasons, and threshold interpretation.

### Response objects

| Object | Fields |
| --- | --- |
| `AssetResponse` | `id`, `modality`, `media_type`, `size_bytes`, `sha256`, `name` |
| `MemoryResponse` | `id`, `content`, `modality`, `memory_type`, `event_level`, `stream_id`, `source_event_ids`, `retention_tier`, `assets`, `parts`, `derived_views`, `created_at`, `occurred_at`, `occurred_end`, `metadata`, `place_id`, `forgotten_at`, `valid_from`, `valid_until`, `superseded_by`, `confidence`, `access_count`, `spatial` |
| `MemoryListResponse` | `memories` |
| `SearchHitResponse` | shared memory fields (`id` through `forgotten_at`, including `derived_views`) plus `score` from 0 through 1 and `is_live` |
| `SearchResponse` | `hits`, `trace`; `trace` is `null` unless the request set `explain=true` |
| `AnswerResponse` | `answer`, `hits`, `abstained`, `abstention_reason` |
| `PageResponse` | `items`, `next_cursor` |
| `DeleteResponse` | `deleted` |
| `ReindexResponse` | `memories` |
| `StatusResponse` | `ok` |
| `StatsResponse` | `records`, `earliest`, `latest`, `modalities`, `entities`, `named_entities`, `hot_bytes`, `warm_bytes`, `cold_bytes`, `live_streams`, `live_chunks`, `spans`, `claims`, `active_claims`, `plugins`, `embeddings`, `zvec_docs` |
| `EvidenceFlushResponse` | `sensor_chunks_committed`, `blobs_committed`, `durable_watermarks_ns` |
| `ClockReportResponse` | `stream_id`, `max_mono_ns`, `watermark_ns`, `clock_jumps`, `late_frames` |
| `ClockReportMapResponse` | `clocks` (map of `stream_id` to `ClockReportResponse`) |
| `EventSpanResponse` | `span_id`, `stream_id`, `mono_start_ns`, `mono_end_ns`, `wall_start_ns`, `wall_end_ns`, `retention_tier`, `consolidated`, `created_at_ns`, `blob_ids` |
| `ChannelSliceResponse` | `channel_id`, `media_type`, `mono_start_ns`, `mono_end_ns`, `wall_start_ns`, `wall_end_ns`, `blob_ids`, `sample_count`, `axis_count`, `samples_base64`, `wall_ns_base64`, `rollup` |
| `ChannelSliceMapResponse` | `slices` (map of `channel_id` to `ChannelSliceResponse`) |
| `ClaimDraftResponse` | `kind`, `subject_id`, `predicate`, `object_value`, `confidence`, `evidence_refs`, `event_time_ns`, `valid_from_ns`, `valid_until_ns`, `depends_on` |
| `ClaimViewResponse` | `claim_id`, `kind`, `subject_id`, `predicate`, `object_value`, `plugin_id`, `plugin_version`, `confidence`, `evidence_refs`, `event_time_ns`, `valid_from_ns`, `valid_until_ns`, `known_at_ns`, `status`, `epoch` |
| `ClaimListResponse` | `claims` |
| `ClaimViewValueResponse` | `subject_id`, `predicate`, `value` |
| `EntityClusterListResponse` | `clusters` |
| `ReduceStatsResponse` | `keys_reduced`, `clusters_reduced`, `claims_read`, `epoch` |
| `RevocationReportResponse` | `revoked_claim_ids`, `contested_claim_ids`, `retracted_claim_ids`, `reduce_stats` |
| `RecallHitResponse` | `span_id`, `score`, `matched_axes`, `evidence_refs`, `summary` |
| `RecallHitListResponse` | `hits` |
| `ContextAskResponse` | `abstained`, `answer`, `hits` |
| `SalienceSnapshotResponse` | `span_id`, `initial_surprise`, `boost_score`, `access_count`, `salience`, `pinned`, `updated_at_ns` |
| `BackfillReportResponse` | `executed`, `succeeded`, `failed`, `preempted`, `remaining`, `budget_exhausted` |
| `EvidenceRetentionResponse` | `kept_hot`, `demoted_warm`, `deferred_unconsolidated`, `hot_bytes_after` |
| `PluginManifestResponse` | `plugin_id`, `version`, `capabilities`, `accepted_media_types`, `trigger_tiers`, `isolation`, `timeout_ms`, `max_concurrency`, `cost_units`, `embedding_space_id`, `max_standby`, `role`, `policy_kind`, `depends_on_capabilities`, `produces_predicates`, `tool_specs`, `supported_profiles` |
| `PluginManifestListResponse` | `plugins` |
| `BreakerSnapshotResponse` | `plugin_id`, `state`, `consecutive_failures`, `opened_at_ns`, `total_calls`, `total_timeouts`, `latency_ewma_ms` |
| `PluginBreakerResponse` | `breaker` (`BreakerSnapshotResponse \| null`) |
| `PluginExecutionResponse` | `plugin_id`, `version`, `tier`, `ok`, `output`, `error_code`, `error_detail`, `elapsed_ms`, `breaker_state`, `killed_on_timeout` |
| `PluginExecutionListResponse` | `results` |
| `CapabilitiesResponse` | `embedding`, `embedding_model`, `embedding_space`, `embedding_dimension`, `embedding_routes`, `embedding_spaces`, `generation`, `generation_routes`, `transcription`, `vision`, `reranking`, `reranking_model`, `generation_model`, `transcription_space`, `vision_model`, `dynamic_capabilities`, `operations` |
| `HealthResponse` | `status`, `capabilities` |

`modality` is `text`, `image`, `video`, `audio`, or `omni`. `memory_type` is `semantic`, `episodic`, or `procedural`. `event_level` is `raw`, `atomic`, `episode`, `day`, or `state`. `retention_tier` is `hot`, `warm`, or `cold`. `abstention_reason` is `no_evidence`, `insufficient_evidence`, or `null`. `abstained` reports that the answerer emitted the reserved `[insufficient_evidence]` token, or that grounding found no usable evidence at all; see [the SDK contract](python-values.md#abstention-signal) for the exact rule.

`answer_policy` is `strict` or `best_effort` and belongs to the caller. `strict`, the default, returns a fixed refusal sentence when the evidence is thin. `best_effort` returns the most likely answer the evidence supports and instructs the model to choose an offered option for multiple choice. On `POST /v1/ask/stream` the deltas are the provider's own and may carry the marker; the terminal `result` event holds the cleaned answer.

`/healthz` reports liveness and the composition behind the process:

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
    "reranking": [],
    "reranking_model": null,
    "generation_model": "qwen3-omni",
    "transcription_space": "funasr-nano:cam++",
    "vision_model": null,
    "embedding_spaces": [["test-text:1024", 1024]],
    "dynamic_capabilities": [],
    "operations": [
      "apply_evidence_retention",
      "ask",
      "ask_context",
      "associative_recall",
      "search",
      "search_context",
      "step_backfill",
      "zoom_evidence_span"
    ]
  }
}
```

The document is an immutable assembly snapshot: reading it opens no store and calls no model. MCP instructions use the same renderer narrowed to registered tools; `sensemem doctor` reports the full composition.

## Errors and limits

### Error envelope

Every REST failure before response streaming begins uses one flat JSON shape; a streaming `error` event carries the same object after HTTP 200 has been committed:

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

`code` is the stable outer category. `reason` narrows it, `stage` identifies the failed pipeline stage, and `subject` identifies an input, asset, memory, or batch position. Any may be `null` when unclassified. `issues` is populated for request-schema failures. `trace_id` correlates the response with owner logs.

For unauthenticated REST, `subject` is withheld for `storage_error`, `index_unavailable`, and `internal_error` because it may name local server state. Provider exception details and credentials are never serialized.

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

`retryable` is true only for `capacity_exceeded`, `connection_failed`, `data_dir_in_use`, `flush_failed`, `index_missing`, `provider_unavailable`, `rate_limited`, and `timeout`. A retryable 503 response includes `Retry-After: 1`.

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

REST has no route for registering or directly invoking in-process Python plugin objects (`register_plugin`, `register_read_policy`, `unregister_plugin`, `run_plugin`). `Memory.capabilities` is exposed as part of `GET /healthz`. Use the [Python SDK](python-sdk.md) for host-process plugin registration.

### Input limits

REST and MCP share a directory's 32 request slots before body parsing or framework worker dispatch. Request bodies have a 30-second total read deadline; each response send has a 30-second deadline. Body timeout returns the retryable 503 envelope with `reason="timeout"` and `stage="transport.read"`. A stalled response send ends the response and releases its request slot. Terminal answer streams return their worker before network delivery. See [runtime limits](../operations.md#concurrency-and-overload) for process-wide budgets.

| Bound | REST value |
| --- | --- |
| Complete `/v1` request body | 8 MiB before JSON parsing |
| Content parts | 1 through 16 |
| One URL source string | 11,184,940 characters (`4 * ((8 MiB + 2) // 3) + 128`) |
| Normalized text, including combined text parts | 65,536 characters |
| Search, answer, or page `limit` | 1 through 100 |
| `MemoryBatchCreate.items` | 1 through 1,024 items |
| `BackfillStepRequest.max_steps` | 1 through 10,000 |
| Serialized metadata for one memory | 262,144 UTF-8 bytes |
| `file_id` or `filename` | 255 characters |

The owner-side Python input ceiling is 512 MiB per asset, though configured provider backends may impose smaller inline request budgets.
