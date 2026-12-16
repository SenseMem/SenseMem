# SenseMem Architecture

SenseMem is a streaming-native, agentic-native unified omni-modal context OS inside one embedded runtime. It preserves immutable multi-rate raw evidence in SQLite and content-addressed storage (`evidence_blobs/`), tracks evolvable provenanced beliefs in a reversible claim graph, bounds compute and retention through salience-driven scheduling, and exposes every modality codec, perception model, external tool, and read policy through one unified plugin runtime.

The Option 3-A convergence away from the legacy dual-brain spine is complete: `Memory` and `AsyncMemory` now execute directly over the four-primitive microkernel, `UnifiedRecall`, and `MemoryBridge` backed by SQLite Schema v31 (17 tables). See [deployment](deployment.md) for process topologies, [operations](operations.md) for backup and recovery runbooks, and [the documentation index](README.md) for API references.

## Product Decisions

| Decision area | Choice | Operational implication |
| --- | --- | --- |
| Target hardware envelope | Hardware-agnostic 4-primitive kernel; `edge_host` default `DeviceProfile` wired end-to-end across `MemorySpec`, `MemorySettings`, `EvidenceAxis`, `PluginRuntime`, and `SalienceBudgetScheduler`, with `mobile` and `glasses` profiles | `edge_host` configures `batch_window_ns=1_000_000_000`, `backfill_rate_ms_per_s=200.0`, `backfill_capacity_ms=2_000.0`, `default_isolation="thread"`, and `max_standby=1`; `glasses` disables background backfill (`0.0 ms/s`) and `max_standby=0` |
| Conflict convergence policy | Predicate-tiered Option C (`ConflictPolicyTier`: `evolvable_single`, `multi_valued`, `conservative_identity`) in `ClaimGraph` | `evolvable_single` facts automatically supersede stale active values with `temporal_supersede` + BFS closure; `multi_valued` predicates keep concurrent active claims; `conservative_identity` transitions conflicts to `contested` |
| Biometrics and raw evidence | Local biometrics default ON (`enable_default_plugins=True`); immutable `EvidenceAxis` (capacity-tiered only) | `Memory` auto-registers all 7 built-in plugins (`FacePlugin`, `VoiceprintPlugin`, `ASRPlugin`, `OCRPlugin`, `GroundingPlugin`, `VisualSurprisePlugin`, `CrossModalIdentityPlugin`); each is replaceable by `plugin_id` or revocable via `unregister_plugin(..., revoke_claims=True)` |
| Single unified Plugin ABI & trust | Single 4-role Plugin ABI (`stream`, `read_policy`, `embedding`, `generation`); developer-owned trusted code default (`thread`), opt-in `process` (`SIGKILL` + async standby replenishment) | Foundation model slots (`embedder`, `answerer`, `reranker`, `vision_describer`, `transcriber`, `face_analyzer`) dispatch through `PluginRuntime` manifests, breakers, and timeouts alongside stream and read plugins; `isolation="process"` recovers hung native workers without stalling hot paths |

## Four-Primitive Microkernel and Option 3-A Bridge

Four orthogonal microkernel primitives own all durable invariants, paired with `UnifiedRecall`, `MemoryBridge`, and one rebuildable `ZvecIndex` projection. `src/sensemem/kernel/` comprises 16 Python modules (`__init__.py`, `answer_evidence.py`, `claim_graph.py`, `content.py`, `contracts.py`, `evidence_axis.py`, `execution.py`, `lifecycle.py`, `memory_bridge.py`, `plugin_runtime.py`, `runtime.py`, `salience_scheduler.py`, `settings.py`, `tracing.py`, `unified_recall.py`, and `validation.py`).

```mermaid
flowchart LR
    stream["Dual-clock StreamFrame (open MIME)"] --> axis["EvidenceAxis (backpressure + async WAL + AdaptiveSpanCutter)"]
    sdk["Memory / AsyncMemory (MemoryBridge)"] --> axis
    axis --> span["Immutable EventSpan + rollups"]
    span --> runtime["PluginRuntime (4-role ABI + DAG waves + MCPPluginAdapter)"]
    runtime --> graph["ClaimGraph (predicate-tiered evolution + FTS5 + BFS revocation)"]
    sdk --> graph
    axis --> sched["SalienceBudgetScheduler (split WAL heap + token bucket)"]
    sched --> runtime
    runtime --> proj["Rebuildable ZvecIndex (SQLite embeddings + derived_views)"]
    graph --> recall["UnifiedRecall + search() / ask() + ReadPolicyPlugin"]
    proj --> recall
    sched --> recall
```

### 1. EvidenceAxis

`EvidenceAxis` owns raw multi-rate capture (`text`, `image`, `video`, `audio`, `100Hz IMU`, `1Hz GPS`, or any open MIME type) under dual clocks (`mono_ns`, `wall_utc_ns`).

- **Storage authority**: open-MIME `evidence_blobs/` CAS staged via atomic `os.fsync` + `os.replace`, paired with `channels` keyed by composite `(stream_id, channel_id)`, bounded single-writer async WAL queueing with durability barriers on `flush()`, `seal_span()`, `load_window()`, `raw_digest()`, and `close()`, `batch_1s` packed `float32` `sensor_chunks` under `PRAGMA synchronous=FULL`, `span_blobs`, and immutable `EventSpan` + `channel_rollups`.
- **Per-channel backpressure and adaptive segmentation**: high-rate `sensor/imu` channels default to `drop_oldest`, `image/*` and `video/*` default to `drop_non_keyframe`, and lossless channels default to `spill_wal`, configurable via `configure_channel_backpressure()` and observable via `backpressure_stats()`. When `auto_span_segmentation=True`, `AdaptiveSpanCutter` observes incoming frames and `hot_path` surprise signals to auto-seal `EventSpan` windows between `[2s, 15s]` (cutting early on surprise `>= 8.0` after `5s`).
- **Clock integrity**: watermark min-heap reordering handles out-of-order arrivals; `_update_clock` and `_drain_heap` compute monotonically slewed `wall_utc_ns` per frame without clamping historical frames to future `max_mono_ns` timestamps; durable watermarks are acknowledged only after `SQLite` commit.

### 2. ClaimGraph

`ClaimGraph` is the single bitemporal belief and identity store replacing legacy entity, relation, and writeback tables.

- **Schema and indexing**: append-only `claims`, `claim_edges` indexed on both `parent_claim_id` and `child_claim_id` (`claim_edges_child_idx`), `claim_status_log`, `claim_views`, and `claims_fts` (`fts5` with `tokenize='unicode61'`). `fetch_active_claims_for_recall()` projects recall-relevant active claims without full-table scans.
- **Predicate-tiered evolution and monotone lattice**: status transitions follow `active < contested < retracted < plugin_revoked` under a process-local `RLock` protecting the connected-component identity cache. `classify_conflict_policy()` routes beliefs across `evolvable_single` (automatic `temporal_supersede`), `multi_valued` (coexisting active facts), and `conservative_identity` (`contested` conflicts).
- **3-way evidence-gated linking and rollback**: `face_obs`, `voice_obs`, and `speech_transcript` / `name_mention` stay separate from link claims; strict `mouth_activity` gates prevent false merges during off-screen speech (`candidate_same_as` + multi-hit promotion), 30s cross-span discourse windows ignore third-person mentions during delayed naming, and contradictions emit `supersedes_claim_ids` executed through `inject_counter_evidence(..., reason="contradiction_supersede")`.

### 3. SalienceBudgetScheduler

`SalienceBudgetScheduler` coordinates foreground-preempted idle backfill, lazy read-time zoom, and capacity-bounded `HOT` to `WARM` retention without holding the hot-path write lock during queue selection.

- **Lock-free scheduling**: reads pending backfill candidates over a dedicated read-only WAL connection into an in-memory priority heap, enforcing foreground preemption and a hardware-profile-configured CPU-ms token bucket (`200.0 ms/s` and `2_000.0 ms` burst under `edge_host`).
- **Pure kernel scheduling**: visual/gyro surprise estimation runs outside the scheduler in `VisualSurprisePlugin` (`hot_path` / `seal_time`), feeding `PluginOutput.surprise_signal` into adaptive cuts and backfill priority.

### 4. PluginRuntime and Unified Manifest

All perception plugins, external MCP tools, read policies, and foundation model backends converge onto one registry, one declarative `PluginManifest` (`capabilities`, `depends_on_capabilities`, `produces_predicates`, open MIME patterns, `TriggerTier`, `timeout_ms`, `isolation`, `role`), and one boundary-enforcing `PluginRuntime`.

- **Persisted wall-clock breaker and async standby**: `_CircuitBreaker` persists `opened_at_ns` in `plugin_breakers` using `wall_utc_ns` and gates `half_open` to a single probe; `_ProcessExecutor` replenishes pre-warmed standby workers asynchronously after `SIGKILL` recovery (`max_standby=1` on `edge_host`).
- **Four unified execution roles and DAG waves**:
  - `OmniPlugin` (`role="stream"`): hosts built-in perception, `VisualSurprisePlugin`, `VisionCaptionPlugin`, and `MCPPluginAdapter`. `PluginRuntime.execution_waves()` topologically sorts `depends_on_capabilities` -> `capabilities` dependencies per trigger tier and rejects cycles at registration.
  - `ReadPolicyPlugin` (`role="read_policy"`): hosts pure query policies and `RerankerReadPolicyPlugin` inside `UnifiedRecall`.
  - `EmbeddingPlugin` (`role="embedding"`) and `GenerationPlugin` (`role="generation"`): execute foundation model backends under the same manifest, timeout, and breaker lifecycle.
- **MCP discovery and skill crystallization**: `MCPCapabilityDiscovery` inspects unknown MIME streams, instantiates `MCPPluginAdapter`s via `discover_mcp_plugins()`, persists learned `skill_plan` entries in `ClaimGraph` across restarts, and triggers bounded schema-drift re-learning when inputs fail validation.

### 5. MemoryBridge, UnifiedRecall, and Rebuildable Projection

`MemoryBridge` implements `Memory` / `AsyncMemory` CRUD, `search()`, `ask()`, `ask_stream()`, `reindex()`, and `optimize()` directly over the four-primitive microkernel, embedding both `add()` documents and stream `PluginDerivedView` outputs via `PluginRuntime` into SQLite `embeddings` and `ZvecIndex`. `UnifiedRecall` powers `search()` and `search_context()`, fusing 4-axis `ClaimGraph` recall, `claims_fts` lexical matching, `ZvecIndex` dense search (skipping orthogonal zero-relevance vectors), salience, and `ReadPolicyPlugin` reranking.

### 6. Storage Schema (v31)

SQLite `SCHEMA_VERSION = 31` enforces 17 tables (`REQUIRED_TABLES`) with legacy spine tables deleted:

| Table family | Tables (17 total) |
| --- | --- |
| Metadata & vector store | `store_metadata`, `embeddings` |
| `EvidenceAxis` & `PluginRuntime` | `evidence_blobs`, `channels`, `sensor_chunks`, `event_spans`, `span_blobs`, `channel_rollups`, `clock_offsets`, `plugin_breakers` |
| `ClaimGraph` & `SalienceBudgetScheduler` | `claims`, `claim_edges`, `claim_status_log`, `claim_views`, `claims_fts`, `span_salience`, `backfill_queue` |

## System Invariants

1. **Physical isolation**: one `data_dir` has at most one live owner protected by `.sensemem.lock`. Metadata is application payload, never an authorization or tenant boundary.
2. **Untrusted plugin boundary**: plugin inputs and retrieved evidence are untrusted data. Kernel validators check `evidence_refs` membership and dependency liveness before committing any `ClaimDraft`.
3. **Zero modality lock-in**: `sensemem.kernel` contains no codec imports, no closed modality switch trees, and no model-specific prompt templates.

## Convergence Status

| Wave / Gate | Scope | Status |
| --- | --- | --- |
| Wave 1 | Microkernel fixes (`channels` composite PK, `_drain_heap` wall-clock slew, `wall_utc_ns` circuit breaker, `ClaimGraph` `RLock` + `claim_edges_child_idx` + Unicode `claims_fts`, split WAL scheduler connection, `ReadPolicyPlugin`, `MCPPluginAdapter`) | Completed |
| Wave 2 | Built-in `OmniPlugin` wiring (`default_builtin_plugins`, `VisualSurprisePlugin`, `CrossModalIdentityPlugin`, `MCPPluginAdapter`) and `UnifiedRecall` integration | Completed |
| Wave 3 (Option 3-A cutover) | Deleted legacy spine modules (`live_window`, `perception`, `identity`, `evolution`, `capability_bus`, `events`, `ingestion`, `retention`, `writeback`, `zoom_planning`, `stream_values`, `tool_adapters`, `api/mcp_client`, `examples/live`) and legacy tables; converged `Memory`, `AsyncMemory`, `/v1` REST, 13 MCP tools, `--config` CLI, and benchmarks onto Schema v31 (`MemoryBridge` + 4-primitive kernel) | Completed |
| Architecture Convergence (Waves A–D) | `edge_host` default profile end-to-end, local biometrics default ON (`default_builtin_plugins`), single 4-role Plugin ABI merging model backends, predicate-tiered conflict evolution (`evolvable_single` / `multi_valued` / `conservative_identity`), per-channel backpressure + bounded async WAL + `AdaptiveSpanCutter`, DAG `execution_waves()`, 3-way identity linking + contradiction rollback, stream `derived_views` dense indexing, and `MCPCapabilityDiscovery` persistence | Completed |
| Gates 1–4 | External verification gates (`100Hz IMU` + `1Hz GPS` + external MCP hot-plug E2E, adversarial identity + rollback eval, `SIGKILL` recovery SLA, and real-model `google/embeddinggemma-2` convergence) | Completed |

## Related References

- [API reference index](README.md)
- [Python SDK](api/python-sdk.md)
- [REST API](api/rest.md)
- [MCP tools](api/mcp.md)
- [Command line](api/cli.md)
- [Configuration](configuration.md)
- [Deployment](deployment.md)
- [Operations](operations.md)
- [Model quality gate](model-quality.md)
- [Security](../SECURITY.md)
