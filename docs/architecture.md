# SenseMem Architecture

SenseMem is a streaming-native, agentic-native unified omni-modal context OS inside one embedded runtime. It preserves immutable multi-rate raw evidence in SQLite and content-addressed storage (`evidence_blobs/`), tracks evolvable provenanced beliefs in a reversible claim graph, bounds compute and retention through salience-driven scheduling, and exposes every modality codec, perception model, external tool, and read policy through one unified plugin runtime.

The Option 3-A convergence away from the legacy dual-brain spine is complete: `Memory` and `AsyncMemory` now execute directly over the four-primitive microkernel, `UnifiedRecall`, and `MemoryBridge` backed by SQLite Schema v33 (19 tables). See [deployment](deployment.md) for process topologies, [operations](operations.md) for backup and recovery runbooks, and [the documentation index](README.md) for API references.

## Product Decisions

| Decision area | Choice | Operational implication |
| --- | --- | --- |
| Target hardware envelope | Hardware-agnostic 4-primitive kernel; `edge_host` default `DeviceProfile` (`DeviceProfileConfig`) wired end-to-end across `MemorySpec`, `MemorySettings`, `EvidenceAxis`, `PluginRuntime`, and `SalienceBudgetScheduler`, with `mobile` and `glasses` profiles | `edge_host` configures `batch_window_ns=1_000_000_000`, `backfill_rate_ms_per_s=200.0`, `backfill_capacity_ms=2_000.0`, `default_isolation="thread"`, and `max_standby=1`; `glasses` offloads heavy biometric built-in defaults (keeping only `GroundingPlugin` and `VisualSurprisePlugin`), sets `default_isolation="thread"` (downgrading `"process"` plugins), caps `max_standby=0`, and disables `backfill_queue` inserts (`0.0 ms/s`) |
| Conflict convergence policy | Predicate-tiered Option C (`ConflictPolicyTier`: `evolvable_single`, `multi_valued`, `conservative_identity`) in `ClaimGraph` | `evolvable_single` facts automatically supersede stale active values with `temporal_supersede` + BFS closure; `multi_valued` predicates keep concurrent active claims; `conservative_identity` transitions conflicts to `pending_confirmation` / `contested` |
| Biometrics, redaction, and raw evidence | Zero-sensor default (`enable_default_plugins=False`); immutable `EvidenceAxis` (capacity-tiered only); `redact_biometrics_for_remote=True` | Built-in perception and identity plugins (`FacePlugin`, `VoiceprintPlugin`, `ASRPlugin`, `OCRPlugin`, `GroundingPlugin`, `VisualSurprisePlugin`, `ContactSheetPlugin`, `AffectiveProsodyPlugin`, `DoAPlugin`, `AgenticIdentityPlugin`) are opt-in via `enable_default_plugins=True` or explicit registration; each is replaceable by `plugin_id` or revocable via `unregister_plugin(..., revoke_claims=True)`; remote/OpenAI answerers and duplex endpoints receive biometric-redacted context (`[person_redacted]`) |
| Model placement & protocols | User-controlled local vs cloud placement via industry-standard protocols under the unified Plugin ABI | Model inference dominates compute; users place each capability locally or remotely (`OpenAI` API, `vLLM`, `Sentence Transformers`, `FunASR`, `OpenCV`, `Qwen3-VL`, or custom `Anthropic`/`transformers` `RuntimePlugin` / `factory` adapters) without changing the zero-weight kernel or memory API |
| Single unified Plugin ABI & trust | Single 6-role Plugin ABI (`stream`, `agent_tool`, `policy`, `read_policy`, `embedding`, `generation`); `MemorySpec` declares `stream_plugins`, `read_policies`, and `plugins` via `PluginConfig`; developer-owned trusted code default (`thread`), opt-in `process` (`SIGKILL` + async standby replenishment) | Foundation model slots (`embedder`, `answerer`, `reranker`, `vision_describer`, `transcriber`) and standalone plugins in `MemoryPlugins(plugins=...)` dispatch through `PluginRuntime` manifests, persisted breakers, and timeouts; `FacePlugin`, `VoiceprintPlugin`, `DoAPlugin`, and `AgenticIdentityPlugin` compose purely via `plugins` with `PluginManifest.supported_profiles`, capability-driven authority, and `ToolSpec.ephemeral_handles`; `isolation="process"` recovers hung native workers without stalling hot paths |

## Four-Primitive Microkernel and Option 3-A Bridge

Four orthogonal microkernel primitives own all durable invariants, paired with `UnifiedRecall`, `MemoryBridge`, and one rebuildable `ZvecIndex` projection. `src/sensemem/kernel/` comprises 21 Python modules (`__init__.py`, `answer_evidence.py`, `claim_graph.py`, `content.py`, `context_compiler.py`, `context_ir.py`, `contracts.py`, `epistemic.py`, `evidence_axis.py`, `execution.py`, `latent_cause.py`, `lifecycle.py`, `memory_bridge.py`, `plugin_runtime.py`, `runtime.py`, `salience_scheduler.py`, `settings.py`, `tool_projector.py`, `tracing.py`, `unified_recall.py`, and `validation.py`).

```mermaid
flowchart LR
    stream["Dual-clock StreamFrame (open MIME)"] --> axis["EvidenceAxis (backpressure + async WAL + AdaptiveSpanCutter)"]
    sdk["Memory / AsyncMemory (MemoryBridge)"] --> axis
    axis --> span["Immutable EventSpan + rollups"]
    span --> runtime["PluginRuntime (6-role ABI + DAG waves + MCPPluginAdapter)"]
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

- **Storage authority**: open-MIME `evidence_blobs/` CAS staged via atomic `os.fsync` + `os.replace`, paired with `channels` keyed by composite `(stream_id, channel_id)` persisting `channels.backpressure_policy`, bounded single-writer batched async WAL queueing (`_WAL_BATCH_LIMIT = 64`) with durability barriers on `flush()`, `seal_span()`, `load_window()`, `raw_digest()`, and `close()`, `batch_1s` packed `float32` `sensor_chunks` under `PRAGMA synchronous=FULL`, `span_blobs`, and immutable `EventSpan` + `channel_rollups`.
- **Per-channel backpressure and adaptive segmentation**: high-rate `sensor/imu` channels default to `drop_oldest`, `image/*` and `video/*` default to `drop_non_keyframe`, and lossless channels default to `spill_wal`, configurable and persisted via `configure_channel_backpressure()` and observable via `backpressure_stats()`. When `auto_span_segmentation=True`, `AdaptiveSpanCutter` observes incoming frames—visual patches and encoded `image/*` byte-histogram diffs gated by IMU gyro norm (`< 2.5 rad/s`), IMU mode transitions, and audio PCM/WAV VAD silence (`>= 800 ms`)—alongside `hot_path` `surprise_signal` to auto-seal `EventSpan` windows between `[2s, 15s]` (cutting at `>= 2s` on hard spikes and `>= 5s` on mode/VAD transitions).
- **Clock integrity**: watermark min-heap reordering handles out-of-order arrivals; `_update_clock` and `_drain_heap` compute monotonically slewed `wall_utc_ns` per frame without clamping historical frames to future `max_mono_ns` timestamps; durable watermarks are acknowledged only after `SQLite` commit.

### 2. ClaimGraph

`ClaimGraph` is the single bitemporal belief and identity store replacing legacy entity, relation, and writeback tables.

- **Schema and indexing**: append-only `claims`, `claim_edges` indexed on both `parent_claim_id` and `child_claim_id` (`claim_edges_child_idx`), `claim_status_log`, `claim_views`, and `claims_fts` (`fts5` with `tokenize='unicode61'`). `fetch_active_claims_for_recall()` projects recall-relevant active claims without full-table scans.
- **Predicate-tiered evolution and monotone lattice**: status transitions follow `active < contested < pending_confirmation < retracted < plugin_revoked` under a process-local `RLock` protecting the connected-component identity cache. `classify_conflict_policy()` routes beliefs across `evolvable_single` (automatic `temporal_supersede`), `multi_valued` (coexisting active facts), and `conservative_identity` (`pending_confirmation` / `contested` conflicts).
- **3-way evidence-gated linking and rollback**: `face_obs`, `voice_obs`, and `speech_transcript` / `name_mention` stay separate from link claims; strict `mouth_activity` gates prevent false merges during off-screen speech (`candidate_same_as` + multi-hit promotion), 30s cross-span discourse windows ignore third-person mentions during delayed naming, and contradictions emit `supersedes_claim_ids` executed through `inject_counter_evidence(..., reason="contradiction_supersede")`.

### 3. SalienceBudgetScheduler

`SalienceBudgetScheduler` coordinates foreground-preempted idle backfill, lazy read-time zoom, and capacity-bounded `HOT` to `WARM` retention without holding the hot-path write lock during queue selection.

- **Lock-free scheduling**: reads pending backfill candidates over a dedicated read-only WAL connection into an in-memory priority heap, enforcing foreground preemption and a hardware-profile-configured CPU-ms token bucket (`200.0 ms/s` and `2_000.0 ms` burst under `edge_host`).
- **Pure kernel scheduling**: visual/gyro surprise estimation runs outside the scheduler in `VisualSurprisePlugin` (`hot_path` / `seal_time`), feeding `PluginOutput.surprise_signal` into adaptive cuts and backfill priority.

### 4. PluginRuntime and Unified Manifest

All perception plugins, external MCP tools, read policies, and foundation model backends converge onto one registry, one declarative `PluginManifest` (`capabilities`, `depends_on_capabilities`, `produces_predicates`, open MIME patterns, `TriggerTier`, `timeout_ms`, `isolation`, `role`), and one boundary-enforcing `PluginRuntime`.

- **Persisted wall-clock breaker and async standby**: `_CircuitBreaker` persists `opened_at_ns` in `plugin_breakers` using `wall_utc_ns` and gates `half_open` to a single probe (enforced across stream, read-policy, embedding, generation, and streaming answerer calls); `_ProcessExecutor` replenishes pre-warmed standby workers asynchronously after `SIGKILL` recovery (`max_standby=1` on `edge_host`, capped at `0` on `glasses` where `default_isolation="thread"` also downgrades `"process"` plugins).
- **Six unified execution roles and DAG waves**:
  - `OmniPlugin` (`role="stream"`): hosts built-in perception, `VisualSurprisePlugin`, `VisionCaptionPlugin`, and `MCPPluginAdapter`. `PluginRuntime.execution_waves()` topologically sorts `depends_on_capabilities` -> `capabilities` dependencies per trigger tier, rejects cycles at registration, and executes independent plugins within each wave concurrently via `run_wave_tasks()` while preserving deterministic order.
  - `AgentToolPlugin` (`role="agent_tool"`): projects declared `ToolSpec` entries (including external `MCPPluginAdapter` tools and core duplex memory tools) into agentic and full-duplex sessions.
  - `PolicyPlugin` (`role="policy"`): hosts swappable kernel and duplex policies (`span_cutter`, `consolidation`, `conflict_resolution`, `proactive_gate`, `kv_paging`).
  - `ReadPolicyPlugin` (`role="read_policy"`): hosts pure query policies and `RerankerReadPolicyPlugin` inside `UnifiedRecall`.
  - `EmbeddingPlugin` (`role="embedding"`) and `GenerationPlugin` (`role="generation"`): execute foundation model backends (as well as standalone `EmbeddingPlugin` / `GenerationPlugin` instances passed via `MemoryPlugins(plugins=...)` or `MemorySpec.plugins`) under the same manifest, timeout, and breaker lifecycle.
- **MCP discovery and skill crystallization**: `MCPCapabilityDiscovery.from_client_session()` introspects an async MCP `ClientSession` via `list_tools()` and bridges `call_tool()`; `Memory.attach_mcp_discovery()` and `discover_mcp_plugins()` inspect uncovered open-MIME frames/spans, instantiate `MCPPluginAdapter`s automatically, persist learned `skill_plan` entries in `ClaimGraph` across restarts (revoking/retiring them on `unregister_plugin()`), and trigger bounded schema-drift re-learning when inputs fail validation.

### 5. Model Placement and Standard Protocols

Because model inference accounts for nearly all compute and memory overhead, keeping the four-primitive microkernel weight-free allows SenseMem to run on glasses, mobile devices, or edge hosts without changing its storage invariants or memory API. Users choose per capability whether to run inference locally or call a cloud or LAN model server based on available hardware compute.

Every model backend attaches through the same 6-role `PluginRuntime` ABI using industry-standard protocols and runtimes rather than proprietary serving formats. Bundled adapters cover OpenAI-compatible HTTP APIs (`openai`, supporting cloud endpoints as well as local/LAN servers via `base_url`), `vllm`, `sentence-transformers`, `qwen3-vl`, `funasr`, and `opencv`, while other standard stacks such as the Anthropic API or Hugging Face `transformers` plug into the same `RuntimePlugin` ABI or declarative `factory` surface.

### 6. MemoryBridge, UnifiedRecall, and Rebuildable Projection

`MemoryBridge` implements `Memory` / `AsyncMemory` CRUD, `search()`, `compile_context()`, `ask()`, `ask_stream()`, `reindex()`, and `optimize()` directly over the four-primitive microkernel, embedding both `add()` documents and stream `PluginDerivedView` outputs via `PluginRuntime` into SQLite `embeddings` and `ZvecIndex`. `UnifiedRecall` implements anytime L0–L3 virtual memory recall (`max_tier` and `deadline_ms` on `AssociativeQuery`): an O(1) bounded LRU L0 working-memory cache, L1 `BLCI-CMR` (`LatentCauseIndex` with incremental O(K) downdates and `float16` cold vectors) + `claims_fts` + `ZvecIndex` + 4-axis `ClaimGraph`, and L2 `ReadPolicyPlugin` reranking. `OmniContextCompiler` (`context_compiler.py`) compiles recalled candidates into immutable `CompiledContext` IR (`context_ir.py`) with consumer-aware modality budgets and bundle lifting, while `epistemic.py` provides pure dual-process conformal risk control (`DP-CRC`) scoring and hysteresis gating. In `ask()` / `ask_stream()`, `_stream_answer_with_breaker()` enforces the persisted generation circuit breaker, `redact_biometrics_for_remote` strips biometric context (`[person_redacted]`) before remote/OpenAI answerers, and `writeback=True` records access reinforcement and commits `kind="answer_writeback"` `grounded_answer` claims in `ClaimGraph`.

### 7. Storage Schema (v33)

SQLite `SCHEMA_VERSION = 33` enforces 19 tables (`REQUIRED_TABLES`) including `stream_blobs` for durable unsealed CAS references and `claim_span_refs` for indexed span-to-claim lookups:

| Table family | Tables (19 total) |
| --- | --- |
| Metadata & vector store | `store_metadata`, `embeddings` |
| `EvidenceAxis` & `PluginRuntime` | `evidence_blobs`, `stream_blobs`, `channels`, `sensor_chunks`, `event_spans`, `span_blobs`, `channel_rollups`, `clock_offsets`, `plugin_breakers` |
| `ClaimGraph` & `SalienceBudgetScheduler` | `claims`, `claim_span_refs`, `claim_edges`, `claim_status_log`, `claim_views`, `claims_fts`, `span_salience`, `backfill_queue` |

### 8. Full-Duplex Everything-is-a-Plugin & Desktop-Robot Identity Suite

`PluginRole` spans 6 unified roles (`stream`, `agent_tool`, `policy`, `read_policy`, `embedding`, `generation`). All 5 kernel and duplex policies (`span_cutter`, `consolidation`, `conflict_resolution`, `proactive_gate`, `kv_paging`) are registered as swappable `PolicyPlugin` instances via `src/sensemem/builtin_plugins/policies.py`. `PluginToolProjector` (`src/sensemem/kernel/tool_projector.py`) projects declared `ToolSpec` entries (including external `MCPPluginAdapter` tools and core duplex memory tools) into `DuplexMemorySession` with KV-prefix-stable progressive disclosure, phase-aware deferral during speech, and declarative `ToolSpec.ephemeral_handles` redaction. The desktop-robot flagship suite lives inside `builtin_plugins/` (`MicArrayGeometry` and lazy GCC-PHAT/SRP-PHAT `DoAPlugin`, open-set clustering in `FacePlugin`/`VoiceprintPlugin`, and log-odds factor-graph `AgenticIdentityPlugin`), declaring `supported_profiles` on each `PluginManifest` and registering through `plugins` or bundled factories (`sensemem.plugin.face`, `sensemem.plugin.voiceprint`, `sensemem.plugin.doa`, `sensemem.plugin.agentic_identity`).

## System Invariants

1. **Physical isolation**: one `data_dir` has at most one live owner protected by `.sensemem.lock`. Metadata is application payload, never an authorization or tenant boundary.
2. **Untrusted plugin boundary**: plugin inputs and retrieved evidence are untrusted data. Kernel validators check `evidence_refs` membership, `depends_on` dependency liveness, and `supersedes_claim_ids` ownership (allowing a plugin to supersede only active claims it authored or shared `identity_binding` / `candidate_link` / `entity_label` claims, rejecting forged cross-plugin supersession) before committing any `ClaimDraft`.
3. **Zero modality lock-in**: `sensemem.kernel` contains no codec imports, no closed modality switch trees, and no model-specific prompt templates.

## Convergence Status

| Wave / Gate | Scope | Status |
| --- | --- | --- |
| Wave 1 | Microkernel fixes (`channels` composite PK, `_drain_heap` wall-clock slew, `wall_utc_ns` circuit breaker, `ClaimGraph` `RLock` + `claim_edges_child_idx` + Unicode `claims_fts`, split WAL scheduler connection, `ReadPolicyPlugin`, `MCPPluginAdapter`) | Completed |
| Wave 2 | Built-in `OmniPlugin` wiring (`default_builtin_plugins`, `VisualSurprisePlugin`, `DoAPlugin`, `AgenticIdentityPlugin`, `MCPPluginAdapter`) and `UnifiedRecall` integration | Completed |
| Wave 3 (Option 3-A cutover) | Deleted legacy spine modules (`live_window`, `perception`, `identity`, `evolution`, `capability_bus`, `events`, `ingestion`, `retention`, `writeback`, `zoom_planning`, `stream_values`, `tool_adapters`, `api/mcp_client`, `examples/live`) and legacy tables; converged `Memory`, `AsyncMemory`, `/v1` REST, 19 MCP tools, `--config` CLI, and benchmarks onto Schema v33 (`MemoryBridge` + 4-primitive kernel) | Completed |
| Architecture Convergence (Waves A–D) | `edge_host` default profile end-to-end, zero-sensor default (`enable_default_plugins=False`), single 6-role Plugin ABI merging model backends and kernel/duplex policies, predicate-tiered conflict evolution (`evolvable_single` / `multi_valued` / `conservative_identity`), per-channel backpressure + bounded async WAL + `AdaptiveSpanCutter`, DAG `execution_waves()`, 3-way identity linking + contradiction rollback, stream `derived_views` dense indexing, and `MCPCapabilityDiscovery` persistence | Completed |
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
