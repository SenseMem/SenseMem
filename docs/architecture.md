# SenseMem Architecture

SenseMem is a streaming-native, agentic-native unified omni-modal context OS inside one embedded runtime. It preserves immutable multi-rate raw evidence in SQLite and content-addressed storage (`evidence_blobs/`), tracks evolvable provenanced beliefs in a reversible claim graph, bounds compute and retention through salience-driven scheduling, and exposes every modality codec, perception model, external tool, and read policy through one unified plugin runtime.

The Option 3-A convergence away from the legacy dual-brain spine is complete: `Memory` and `AsyncMemory` now execute directly over the four-primitive microkernel, `UnifiedRecall`, and `MemoryBridge` backed by SQLite Schema v31 (17 tables). See [deployment](deployment.md) for process topologies, [operations](operations.md) for backup and recovery runbooks, and [the documentation index](README.md) for API references.

## Product Decisions

| Decision area | Choice | Operational implication |
| --- | --- | --- |
| Target hardware envelope | Hardware-agnostic 4-primitive kernel; `mobile` default profile; `DeviceProfileConfig` switching for `glasses` and `edge_host` | Zero heavy model dependencies in the kernel; `glasses` offloads heavy plugins while keeping local `EvidenceAxis` + `batch_1s`; `edge_host` enables local `process` hot-standby (`max_standby=1`) |
| Public contract convergence | Clean Option 3-A cutover deleting legacy spine interfaces (`AGENTS.md` rule) | No compatibility shims across `Memory`, `AsyncMemory`, `/v1` REST, MCP, or CLI; legacy spine modules and tables are removed |
| Biometrics and raw evidence | Immutable `EvidenceAxis` (capacity-tiered only); opt-in biometric analysis and backfill | `unregister_plugin(..., revoke_claims=True)` and `revoke_plugin_claims()` retract beliefs in `ClaimGraph` without erasing underlying raw bytes; biometric matching and historical backfill require explicit opt-in |
| Plugin trust model | Developer-owned local code; `thread` default isolation with opt-in `process` (`SIGKILL` + `waitpid`) fault recovery | Zero extra worker RSS by default on mobile/glasses; blocking or crashing native C/ONNX plugins declare `isolation="process"` for killable fault recovery rather than OS sandboxing |

## Four-Primitive Microkernel and Option 3-A Bridge

Four orthogonal microkernel primitives own all durable invariants, paired with `UnifiedRecall`, `MemoryBridge`, and one rebuildable `ZvecIndex` projection. `src/sensemem/kernel/` comprises 16 Python files totaling 7,315 lines (`__init__.py`, `answer_evidence.py`, `claim_graph.py`, `content.py`, `contracts.py`, `evidence_axis.py`, `execution.py`, `lifecycle.py`, `memory_bridge.py`, `plugin_runtime.py`, `runtime.py`, `salience_scheduler.py`, `settings.py`, `tracing.py`, `unified_recall.py`, and `validation.py`).

```mermaid
flowchart LR
    stream["Dual-clock StreamFrame (open MIME)"] --> axis["EvidenceAxis (CAS blobs + batch_1s chunks)"]
    sdk["Memory / AsyncMemory (MemoryBridge)"] --> axis
    axis --> span["Immutable EventSpan + rollups"]
    span --> runtime["PluginRuntime (OmniPlugin + ReadPolicyPlugin + MCPPluginAdapter)"]
    runtime --> graph["ClaimGraph (bitemporal claims + Unicode FTS5 + BFS revocation)"]
    sdk --> graph
    axis --> sched["SalienceBudgetScheduler (split WAL heap + token bucket)"]
    sched --> runtime
    sdk --> proj["Rebuildable ZvecIndex (SQLite embeddings)"]
    graph --> recall["UnifiedRecall + search() / ask() + ReadPolicyPlugin"]
    proj --> recall
    sched --> recall
```

### 1. EvidenceAxis

`EvidenceAxis` owns raw multi-rate capture (`text`, `image`, `video`, `audio`, `100Hz IMU`, `1Hz GPS`, or any open MIME type) under dual clocks (`mono_ns`, `wall_utc_ns`).

- **Storage authority**: open-MIME `evidence_blobs/` CAS staged via atomic `os.fsync` + `os.replace`, paired with `channels` keyed by composite `(stream_id, channel_id)`, `batch_1s` packed `float32` `sensor_chunks` under `PRAGMA synchronous=FULL`, `span_blobs` retaining `channel_id`, and immutable `EventSpan` + `channel_rollups`.
- **Clock integrity**: watermark min-heap reordering handles out-of-order arrivals; `_update_clock` and `_drain_heap` compute monotonically slewed `wall_utc_ns` per frame without clamping historical frames to future `max_mono_ns` timestamps; durable watermarks are acknowledged only after `SQLite` commit.

### 2. ClaimGraph

`ClaimGraph` is the single bitemporal belief and identity store replacing the removed `entities`, `entity_relations`, `memory_records`, and `writeback` tables.

- **Schema and indexing**: append-only `claims` (`plugin_id`, `plugin_version`, `evidence_refs`, `valid_from_ns`, `valid_until_ns`, `known_at_ns`, `epoch`), `claim_edges` indexed on both `parent_claim_id` and `child_claim_id` (`claim_edges_child_idx`) for constant-degree traversal, `claim_status_log`, `claim_views`, and `claims_fts` (`fts5` with `tokenize='unicode61'`).
- **Monotone lattice and concurrency**: status transitions follow `active < contested < retracted < plugin_revoked` under a process-local `RLock` protecting the connected-component identity cache. Conflicting active labels transition `claim_views` to `contested` instead of silently picking a single winner.
- **Evidence-gated cross-modal linking**: atomic observations (`face_obs`, `voice_obs`, `name_mention`) stay separate from cross-modal link hypotheses (`same_as`, `named_as`). Multi-face frames emit `same_as` only when active-speaker mouth motion passes explicit absolute and margin gates; off-screen speech degrades to non-merging `candidate_link` claims.

### 3. SalienceBudgetScheduler

`SalienceBudgetScheduler` coordinates foreground-preempted idle backfill, lazy read-time zoom, and capacity-bounded `HOT` to `WARM` retention without holding the hot-path write lock during queue selection.

- **Lock-free scheduling**: reads pending backfill candidates over a dedicated read-only WAL connection into an in-memory priority heap, enforcing foreground preemption and a CPU-ms token bucket.
- **Pure kernel scheduling**: visual/gyro surprise estimation moves out of the scheduler kernel into `VisualSurprisePlugin` (`OmniPlugin`) emitting `PluginOutput.surprise_signal`.

### 4. PluginRuntime and Unified Manifest

All extensions converge onto one registry, one declarative `PluginManifest` (open `capabilities`, open MIME patterns, `TriggerTier`, `timeout_ms`, `isolation`, `cost_units`, `role`), and one boundary-enforcing `PluginRuntime`:

- **Persisted wall-clock breaker**: `_CircuitBreaker` persists `opened_at_ns` in `plugin_breakers` using `wall_utc_ns` rather than `time.monotonic_ns()` (preventing permanent `circuit_open` lockups after host reboot) and gates `half_open` to a single probe.
- **Two typed execution roles**:
  - `OmniPlugin` (`process(tier, PluginInput) -> PluginOutput`, `role="stream"`): hosts built-in perception (`FacePlugin`, `VoiceprintPlugin`, `ASRPlugin`, `OCRPlugin`, `GroundingPlugin`, `CrossModalIdentityPlugin`, `VisualSurprisePlugin`) and external MCP tools via `MCPPluginAdapter`. Boundary validation (`validate_plugin_output`) rejects unknown `evidence_refs` and non-active `depends_on` targets.
  - `ReadPolicyPlugin` (`rank(ReadContext) -> ReadProposal`, `role="read_policy"`): hosts pure query rewriting and candidate ranking directly over typed `ReadContext` snapshots.
- **Auto-routing and crystallization**: hot/write paths route deterministically by `PluginManifest` capability and MIME match. Bounded LLM argument mapping in `MCPPluginAdapter` triggers only when needed and crystallizes validated argument mappings after repeated successes.

### 5. MemoryBridge, UnifiedRecall, and Rebuildable Projection

`MemoryBridge` implements `Memory` / `AsyncMemory` CRUD, `search()`, `ask()`, `ask_stream()`, `reindex()`, and `optimize()` directly over `EvidenceAxis`, `ClaimGraph`, `SalienceBudgetScheduler`, `PluginRuntime`, `UnifiedRecall`, SQLite `embeddings`, and `ZvecIndex`. `UnifiedRecall` powers `search_context()` and `ask_context()`, combining 4-axis `ClaimGraph` associative recall, Unicode/CJK `claims_fts` lexical matching, multi-space `ZvecIndex` dense search, salience scoring, and optional `ReadPolicyPlugin` reranking. `ZvecIndex` remains strictly disposable and rebuildable from SQLite at any time.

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
| Wave 3 (Option 3-A cutover) | Deleted legacy spine modules (`live_window`, `perception`, `identity`, `evolution`, `capability_bus`, `events`, `ingestion`, `retention`, `writeback`, `zoom_planning`, `stream_values`, `tool_adapters`, `api/mcp_client`, `examples/live`) and legacy tables; converged `Memory`, `AsyncMemory`, `/v1` REST, 19 MCP tools, `--config` CLI, and benchmarks onto Schema v31 (`MemoryBridge` + 4-primitive kernel) | Completed |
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
