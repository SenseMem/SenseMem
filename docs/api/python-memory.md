# Python memory operations

Write searchable records with `add()` / `add_many()`, ingest dual-clock `StreamFrame` streams into `EvidenceAxis`, track provenanced claims and identity clusters in `ClaimGraph`, run isolated `OmniPlugin` / `ReadPolicyPlugin` extensions, or recall and answer across all axes with `search()`, `search_context()`, `associative_recall()`, `ask()`, `ask_context()`, and `ask_stream()`. This reference defines the arguments, results, and lifecycle of each `Memory` and `AsyncMemory` operation.

See [construction and content](python-sdk.md) for related APIs.

| Task | Methods |
| --- | --- |
| Write records | [add](#add), [add_many](#add_many) |
| Search and answer | [search](#search), [ask](#ask), [ask_stream](#ask_stream) |
| Unified 4-axis context recall | [search_context](#search_context), [ask_context](#ask_context), [compile_context](#compile_context), [associative_recall](#associative_recall) |
| EvidenceAxis streaming & windows | [ingest_frame](#ingest_frame), [flush_evidence](#flush_evidence), [seal_evidence_span](#seal_evidence_span), [load_evidence_window](#load_evidence_window), [evidence_clock_report](#evidence_clock_report), [configure_channel_backpressure](#configure_channel_backpressure), [backpressure_stats](#backpressure_stats) |
| ClaimGraph beliefs & identity | [query_claims](#query_claims), [claim_view](#claim_view), [claim_views_for_key](#claim_views_for_key), [entity_clusters](#entity_clusters), [inject_counter_evidence](#inject_counter_evidence), [revoke_plugin_claims](#revoke_plugin_claims) |
| PluginRuntime & read policies | [register_plugin](#register_plugin), [register_read_policy](#register_read_policy), [unregister_plugin](#unregister_plugin), [discover_mcp_plugins](#discover_mcp_plugins), [attach_mcp_discovery](#attach_mcp_discovery), [list_plugins](#list_plugins), [plugin_breaker](#plugin_breaker), [run_plugin](#run_plugin), [run_plugin_on_span](#run_plugin_on_span) |
| Salience & retention scheduling | [step_backfill](#step_backfill), [zoom_evidence_span](#zoom_evidence_span), [boost_span_salience](#boost_span_salience), [apply_evidence_retention](#apply_evidence_retention) |
| Read, stats, or maintain | [get](#get), [read_asset](#read_asset), [list](#list), [stats](#stats), [delete](#delete), [reindex](#reindex), [optimize](#optimize), [close](#close) |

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
    defer: bool = False,
) -> MemoryRecord
```

Adds one content-addressed record backed by an immutable `EventSpan` on `EvidenceAxis` and a provenanced record claim in `ClaimGraph`. With `defer=False` (the default), `MemoryBridge` computes embeddings, writes `ZvecIndex`, and runs matching `seal_time` plugins so the record is searchable on return. Repeating completed canonical input is idempotent; re-adding a previously deferred record with `defer=False` computes and indexes its missing embeddings without duplicating the span or claim. Original media remains stored in `evidence_blobs/` CAS.

With `defer=True`, `add()` commits raw `EvidenceAxis` frames, the sealed `EventSpan`, and `ClaimGraph` claims without calling any model or embedder. Deferred records are readable via `get`/`list` and `ClaimGraph` queries (including `claims_fts` lexical recall) without dense vector embeddings.

`MemoryRecord.parts` preserves the original text/media sequence. Machine-derived plugin outputs (`DerivedView` entries) are stored as `derived_view` claims in `ClaimGraph` and attached to `MemoryRecord.derived_views` without mutating raw caller `content`.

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
    defer: bool = False,
) -> tuple[MemoryRecord, ...]
```

Ingests a sequence of up to 1,024 inputs, batching model embeddings and index writes when `defer=False`. Per-item optional sequences (`occurred_at`, `occurred_end`, `metadata`, `context`) must match `contents` length when supplied. Empty input returns `()`. Loop over `add()` or use `ingest_frame()` for larger streams.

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
    max_tier: RecallTier = "L2",
    deadline_ms: float | None = None,
) -> SearchResult
```

Returns `SearchResult` with ranked `SearchHit` items and optional `RetrievalTrace` (`explain=True`). Explain preserves hits and reports IDs, score components, ranks, and rejections (`stale_index`, `occurrence_range`, `missing_memory`, `memory_type`, `minimum_relevance`, `ambiguity`, `limit`), excluding query/content/metadata/media/vectors/paths.

`reference_at` is timezone-aware; omission uses the resolved query clock or current UTC. Explicit occurrence bounds are half-open event-overlap filters, exclude missing event times, and require an increasing interval. Natural-language dates are a soft preference; coarse clock phrases need not resolve a window.

`scope` supplies `valid_at`/`known_at`, symbolic `place_id`, `identity_id`, or matching-frame metric distance (`near` and non-negative `radius_m` must be paired). Authoritative SQLite/ClaimGraph state filters candidates after index lookup.

Lexical-only candidates can receive exact persisted-vector scoring. Quantized modes rescore visible candidates from FP32 vectors before relevance gating and ranking, using a wider candidate pool. This cannot make ANN discovery exhaustive.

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
    writeback: bool | None = None,
    progressive_zoom: ProgressiveZoomMode | None = None,
    max_tier: RecallTier = "L2",
    deadline_ms: float | None = None,
) -> AnswerResult
```

Requires a configured `answerer`. Retrieves grounded evidence via `MemoryBridge` and generates an answer constrained strictly to that evidence. `writeback` and `progressive_zoom` default to `MemorySettings.writeback` and `MemorySettings.progressive_zoom`. Returned `hits` describe the delivered/declared evidence rather than raw retrieval ranking.

### Answer policy

`strict` (the default) abstains on insufficient evidence with a readable fallback sentence and `abstention_reason`. `best_effort` requests the most likely supported answer or offered choice while marking `abstained=True` when evidence is thin. With no hits, `best_effort` still calls the model and reports `no_evidence`. Recognized abstention marker text is removed from the terminal answer.

### Answer grounding

The ranked `limit` window is protected, with a best-hit modality floor. `evidence_budget_chars` widens this window with ranked records, pricing image/audio/video assets at 2000/4000/12000 characters (`None` disables ranked-tail expansion). Media selection, transport byte limits, or fallback withholding media updates the delivered evidence view deterministically. Default text answers report the fitted grounding pool; structured answers report only declared support intersected with grounded hits.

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
    writeback: bool | None = None,
    progressive_zoom: ProgressiveZoomMode | None = None,
) -> Generator[AnswerChunk, None, AnswerResult]
```

Runs the same retrieval/grounding path as `ask()` and yields `AnswerChunk` deltas followed by one terminal result chunk carrying `result`. Each chunk carries one of `text`, `status`, or `result`.

```python
answer = None
for chunk in memory.ask_stream("Where is the red toolbox?"):
    if chunk.result is not None:
        answer = chunk.result
    elif chunk.status is None:
        print(chunk.text, end="", flush=True)
```

`AsyncMemory.ask_stream` returns an async generator backed by one pinned worker from the 8-per-directory stream worker pool (`32` per process). Overflow raises retryable `capacity_exceeded` on first pull. Consume to the terminal chunk or call `close()` / `aclose()` on an abandoned stream.

## Microkernel and plugin operations

### search_context

```text
search_context(
    query: AssociativeQuery,
    *,
    query_embedding: Sequence[float] | None = None,
    read_policy_id: str | None = None,
) -> tuple[RecallHit, ...]
```

Runs `UnifiedRecall` across 4-axis `ClaimGraph` associative recall, Unicode/CJK `claims_fts` lexical matching, dense `ZvecIndex` ANN vectors (embedding `query.text` automatically when `query_embedding` is omitted and a text embedder is configured), span salience, and optional `ReadPolicyPlugin` reranking (`read_policy_id`).

### ask_context

```text
ask_context(
    question: str,
    *,
    query: AssociativeQuery | None = None,
    query_embedding: Sequence[float] | None = None,
    read_policy_id: str | None = None,
) -> dict[str, object]
```

Answers `question` strictly from active `UnifiedRecall` hits and `ClaimView` evidence, returning `{"abstained": bool, "answer": str, "hits": tuple[RecallHit, ...]}`.

### compile_context

```text
compile_context(
    query: ContentInput,
    *,
    limit: int = 24,
    consumer: ConsumerCapabilities | None = None,
    scope: RetrievalScope | None = None,
    max_tier: RecallTier = "L2",
    deadline_ms: float | None = None,
) -> CompiledContext
```

Compiles multi-axis recall into an immutable `CompiledContext` IR using `OmniContextCompiler` and the caller's `ConsumerCapabilities` budgets (tokens, media caps, foveal cap, and ordering profile). See [public values](python-values.md) for `ConsumerCapabilities`, `CompiledContext`, and `ContextFrame`.

### associative_recall

```text
associative_recall(
    query: AssociativeQuery,
    *,
    span_embeddings: Mapping[str, tuple[float, ...]] | None = None,
    span_texts: Mapping[str, str] | None = None,
    include_history: bool | None = None,
    valid_at_ns: int | None = None,
) -> tuple[RecallHit, ...]
```

Executes 4-axis (semantic, temporal, spatiotemporal context, entity) recall directly on `ClaimGraph` (using native `claims_fts` and optional caller-supplied `span_embeddings` / `span_texts`). Allows zero-keyword queries whenever at least one temporal, spatial (`place`, `trajectory`, `activity`), or entity cue is supplied. `include_history` and `valid_at_ns` override the corresponding fields on `AssociativeQuery`.

### ingest_frame

```text
ingest_frame(frame: StreamFrame, *, auto_seal: bool = True) -> None
```

Appends one dual-clock open-MIME or packed numeric `StreamFrame` into `EvidenceAxis` without blocking on model inference. When `auto_seal=True` (the default) and adaptive span segmentation is enabled, `AdaptiveSpanCutter` may automatically seal a completed `EventSpan`.

### flush_evidence

```text
flush_evidence(
    stream_id: str | None = None,
    *,
    before_mono_ns: int | None = None,
) -> EvidenceFlushReport
```

Flushes buffered `EvidenceAxis` frames up to `before_mono_ns` (or all buffered frames) to durable SQLite WAL and returns committed counts and durable per-stream monotonic watermarks.

### seal_evidence_span

```text
seal_evidence_span(
    stream_id: str,
    mono_start_ns: int,
    mono_end_ns: int,
    *,
    span_id: str | None = None,
    initial_surprise: float = 0.0,
    run_plugins: bool = False,
) -> EventSpan
```

Seals an immutable `EventSpan` over `[mono_start_ns, mono_end_ns]` with per-channel numeric rollups (`channel_rollups`) and `span_blobs`, records initial span salience, and optionally invokes registered `seal_time` plugins.

### load_evidence_window

```text
load_evidence_window(
    stream_id: str,
    mono_start_ns: int,
    mono_end_ns: int,
    *,
    channels: Sequence[str] | None = None,
) -> dict[str, ChannelSlice]
```

Loads aligned multi-rate `ChannelSlice` projections (monotonic and slewed wall timestamps, packed samples, blob IDs, and channel rollups) over `[mono_start_ns, mono_end_ns]`.

### evidence_clock_report

```text
evidence_clock_report() -> dict[str, ClockReport]
```

Returns per-stream dual-clock telemetry (`max_mono_ns`, `watermark_ns`, `clock_jumps`, `late_frames`).

### configure_channel_backpressure

```text
configure_channel_backpressure(
    stream_id: str,
    channel_id: str,
    policy: BackpressurePolicy,
) -> None
```

Sets and persists the backpressure policy (`"drop_oldest"`, `"drop_non_keyframe"`, `"spill_wal"`, or `"reject"`) for `(stream_id, channel_id)` on `EvidenceAxis`.

### backpressure_stats

```text
backpressure_stats() -> dict[str, int]
```

Returns `EvidenceAxis` backpressure telemetry (`dropped_frames`, `spilled_frames`, `pending_writes`).

### query_claims

```text
query_claims(
    *,
    kind: str | None = None,
    subject_id: str | None = None,
    plugin_id: str | None = None,
    status: ClaimStatus | None = None,
    span_id: str | None = None,
    since_epoch: int | None = None,
) -> tuple[ClaimView, ...]
```

Queries provenanced claims in `ClaimGraph` filtered by `kind`, `subject_id`, `plugin_id`, `status` (`"active"`, `"contested"`, `"pending_confirmation"`, `"retracted"`, or `"plugin_revoked"`), `span_id`, or `since_epoch`.

### claim_view

```text
claim_view(subject_id: str, predicate: str) -> object | None
```

Returns the active materialized `ClaimGraph` value for `(subject_id, predicate)`, or `None` if absent or non-active.

### claim_views_for_key

```text
claim_views_for_key(
    subject_id: str,
    predicate: str,
    *,
    include_history: bool = False,
) -> tuple[ClaimView, ...]
```

Returns all active and `pending_confirmation` `ClaimView` entries for `(subject_id, predicate)`, or all historical statuses when `include_history=True`.

### entity_clusters

```text
entity_clusters() -> tuple[dict[str, object], ...]
```

Returns resolved identity connected-component clusters computed from active identity claims in `ClaimGraph` (never merging on `candidate_link` / `candidate_same_as` claims).

### inject_counter_evidence

```text
inject_counter_evidence(
    source_id: str,
    target_claim_ids: Sequence[str],
    replacement_drafts: Sequence[ClaimDraft] = (),
    *,
    reason: str = "counter_evidence",
) -> RevocationReport
```

Contests `target_claim_ids`, propagates local BFS dependency closure across `claim_edges`, optionally commits `replacement_drafts`, updates `claim_views` and `claims_fts`, and returns a `RevocationReport`.

### revoke_plugin_claims

```text
revoke_plugin_claims(
    plugin_id: str,
    *,
    plugin_version: str | None = None,
    reason: str = "plugin_unloaded",
) -> RevocationReport
```

Locally revokes claims emitted by `plugin_id` (optionally scoped to `plugin_version`) and propagates BFS closure across dependent claims without touching raw `EvidenceAxis` bytes.

### register_plugin

```text
register_plugin(plugin: OmniPlugin, *, enqueue_backfill: bool = True) -> PluginManifest
```

Validates and registers an `OmniPlugin` under `PluginRuntime`; when `enqueue_backfill=True` and the manifest includes `seal_time` or `idle_backfill`, enqueues historical sealed spans in `backfill_queue`.

### register_read_policy

```text
register_read_policy(plugin: ReadPolicyPlugin) -> PluginManifest
```

Validates and registers a `ReadPolicyPlugin` (`role="read_policy"`) under `PluginRuntime` timeout and circuit-breaker isolation.

### unregister_plugin

```text
unregister_plugin(plugin_id: str, *, revoke_claims: bool = False) -> bool
```

Unregisters `plugin_id`, drops pending backfill tasks for it, and optionally revokes its claims in `ClaimGraph`.

### discover_mcp_plugins

```text
discover_mcp_plugins(
    discovery: MCPCapabilityDiscovery,
    media_types: Sequence[str],
    *,
    enqueue_backfill: bool = True,
) -> tuple[PluginManifest, ...]
```

Matches uncovered open-MIME `media_types` against `discovery` and registers discovered `MCPPluginAdapter` instances on this host.

### attach_mcp_discovery

```text
attach_mcp_discovery(discovery: MCPCapabilityDiscovery | None) -> None
```

Attaches or clears automatic `MCPCapabilityDiscovery` matching during `ingest_frame()` and `seal_evidence_span()` for uncovered incoming MIME types.

### list_plugins

```text
list_plugins() -> tuple[PluginManifest, ...]
```

Lists manifests of all `OmniPlugin` and `ReadPolicyPlugin` instances currently registered on this owner.

### plugin_breaker

```text
plugin_breaker(plugin_id: str) -> BreakerSnapshot | None
```

Returns persisted `CircuitBreaker` telemetry (`state`, `consecutive_failures`, `opened_at_ns`, `total_calls`, `total_timeouts`, `latency_ewma_ms`) for `plugin_id`.

### run_plugin

```text
run_plugin(
    plugin_id: str,
    tier: TriggerTier,
    plugin_input: PluginInput,
) -> PluginExecutionResult
```

Invokes a registered `OmniPlugin` directly against `plugin_input` under boundary validation (`validate_plugin_output`) and fault/timeout isolation.

### run_plugin_on_span

```text
run_plugin_on_span(
    plugin_id: str,
    span_id: str,
    *,
    tier: TriggerTier = "seal_time",
    env_bucket: str = "default",
) -> PluginExecutionResult
```

Loads `span_id`'s aligned `ChannelSlice` window and scoped active claims from `EvidenceAxis` and `ClaimGraph`, executes `plugin_id`, updates `span_salience` if `surprise_signal` is emitted, and commits validated claims and derived views to `ClaimGraph`.

### step_backfill

```text
step_backfill(*, max_steps: int = 10, respect_budget: bool = True) -> BackfillReport
```

Executes up to `max_steps` priority backfill tasks from `SalienceBudgetScheduler` under foreground preemption and optional CPU-ms token-bucket limits.

### zoom_evidence_span

```text
zoom_evidence_span(
    span_id: str,
    *,
    plugin_ids: Sequence[str] | None = None,
) -> tuple[PluginExecutionResult, ...]
```

Runs `lazy_read_time` plugins (all registered `lazy_read_time` plugins or the explicit `plugin_ids` subset) on `span_id` and records span access salience.

### boost_span_salience

```text
boost_span_salience(
    span_id: str,
    delta: float,
    *,
    related_span_ids: Sequence[str] = (),
    decay: float = 0.5,
) -> SalienceSnapshot
```

Retroactively boosts salience on `span_id` by `delta` and applies `delta * decay` to `related_span_ids`.

### apply_evidence_retention

```text
apply_evidence_retention(
    budget_bytes: int,
    *,
    span_sizes: Mapping[str, int] | None = None,
) -> RetentionOutcome
```

Evaluates salience-aware `HOT` -> `WARM` retention on consolidated spans under `budget_bytes` without erasing raw `EvidenceAxis` bytes (`deferred_unconsolidated` protects unconsolidated spans).

## Read, stats, and maintenance

### get

```text
get(memory_id: str) -> MemoryRecord
```

Returns the canonical record. Unknown IDs raise `MemoryNotFoundError`.

### read_asset

```text
read_asset(memory_id: str, asset_id: str) -> Blob
```

Returns the original media bytes and MIME type after checking span membership and SHA-256 integrity. Unknown memories raise `MemoryNotFoundError`; an asset outside the named record raises `ValidationError`.

### list

```text
list(*, limit: int = 100, cursor: str | None = None) -> Page
```

Returns a `Page` of records using an opaque keyset cursor. Read `next_cursor` to continue.

### stats

```text
stats() -> dict[str, object]
```

Returns authoritative counts across `MemoryBridge`, `EvidenceAxis`, `ClaimGraph`, `PluginRuntime`, SQLite `embeddings`, and `ZvecIndex`: `records`, `earliest`, `latest`, `modalities`, `entities`, `named_entities`, `hot_bytes`, `warm_bytes`, `cold_bytes`, `live_streams`, `live_chunks`, `spans`, `claims`, `active_claims`, `plugins`, `embeddings`, and `zvec_docs`.

### delete

```text
delete(memory_id: str) -> bool
```

Deletes one memory's active claims and embeddings (`ZvecIndex` + SQLite `embeddings`) and returns whether an active record existed. Repeated deletion returns `False`.

### reindex

```text
reindex() -> int
```

Rebuilds `ZvecIndex` from authoritative SQLite `embeddings` without calling the embedder. Returns the number of indexed memories. See [index maintenance](../operations.md#index-maintenance-and-repair).

### optimize

```text
optimize() -> None
```

Flushes and optimizes `ZvecIndex` and checkpoints the SQLite WAL. Use the [maintenance runbook](../operations.md#index-maintenance-and-repair).

### close

```text
close(*, timeout_seconds: float = 30.0) -> None
```

Drains active operations, closes `EvidenceAxis`, `PluginRuntime`, owned backends, `ZvecIndex`, and `LocalStore`, and releases `.sensemem.lock`.
