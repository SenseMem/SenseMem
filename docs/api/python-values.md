# Python public values

Look up the fields returned by memory and microkernel operations and the values accepted by typed inputs. These immutable records, literal aliases, and enums are re-exported from `sensemem`. Use the [SDK index](python-sdk.md) to find the methods that consume or return them.

`MemoryRecord.content` stores only raw caller text; machine-derived outputs (transcripts, visual descriptions, OCR text, facts, and plugin derivations) attach as `DerivedView` entries in `MemoryRecord.derived_views` and `SearchHit.derived_views` backed by `ClaimGraph` `derived_view` claims. Original media remains content-addressed in `evidence_blobs/`.

## Records and retrieval

| Value | Fields |
| --- | --- |
| `Blob` | `data`, `media_type`, `name` |
| `ContentPart` | `kind` (`text`, `asset`, `audio_transcript`, `visual_description`, `model_interpretation`) and `value`; ordered text and asset IDs |
| `DerivedView` | `kind`, `text`, `asset_id`, `source`; machine-derived views (`audio_transcript`, `visual_description`, `facts`, `speech_identities`, `face_identities`, `model_interpretation`, `stage_interpretation`, `tool_output`) stored separately from caller `content` |
| `AssetRef` | `id`, `modality`, `media_type`, `size_bytes`, `sha256`, `name`, `path`; `is_resolved` property |
| `MemoryRecord` | `id`, `content`, `created_at`, `occurred_at`, `occurred_end`, `metadata`, `assets`, `modality`, `memory_type`, `event_level`, `stream_id`, `source_event_ids`, `retention_tier`, `place_id`, `forgotten_at`, ordered `parts`, `derived_views`, `valid_from`, `valid_until`, `superseded_by`, `confidence`, `access_count`, `spatial` |
| `SearchHit` | `id`, `content`, `score`, `created_at`, `occurred_at`, `occurred_end`, `metadata`, `assets`, `modality`, `memory_type`, `event_level`, `stream_id`, `source_event_ids`, `retention_tier`, `place_id`, `forgotten_at`, `parts`, `derived_views`, `is_live` |
| `AnswerResult` | `answer`, `hits`, `abstained`, `abstention_reason` |
| `AnswerChunk` | exactly one of `text`, `result`, or `status` |
| `Page` | `items`, `next_cursor` |
| `SearchResult` | `hits`, optional `trace=None` |
| `RetrievalTrace` | `candidates`, `candidate_limit`, `exhaustive`, `ambiguous` |
| `RetrievalCandidateTrace` | `memory_id`, `index_ids`, `dense_relevance`, `dense_confidence`, `lexical_relevance`, `lexical_rerank_bonus`, `lexical_match`, `gate_relevance`, `base_relevance`, `reinforcement_factor`, `temporal_factor`, `retention_factor`, `final_score`, `reranking_score=None`, `rank`, `rejected_by` |
| `RetrievalMode` | `hybrid`, `dense`, `lexical` instance candidate policy |

## Microkernel ABI values

| Value | Fields and role |
| --- | --- |
| `StreamFrame` | `stream_id`, `channel_id`, `mono_ns`, `wall_utc_ns`, `media_type`, `payload`, `mono_end_ns`, `sample_count`, `axis_count`, `sample_rate_hz`, `metadata`; `StreamFrame.from_samples(...)` packs 1D/2D `float32` sensor arrays |
| `ChannelSlice` | `channel_id`, `media_type`, `mono_start_ns`, `mono_end_ns`, `wall_start_ns`, `wall_end_ns`, `blob_ids`, `sample_count`, `axis_count`, `samples_bytes`, `wall_ns_bytes`, `rollup`; `samples_array()` and `wall_ns_array()` return read-only NumPy views |
| `EventSpan` | `span_id`, `stream_id`, `mono_start_ns`, `mono_end_ns`, `wall_start_ns`, `wall_end_ns`, `retention_tier`, `consolidated`, `created_at_ns`, `blob_ids` |
| `ClockReport` | `stream_id`, `max_mono_ns`, `watermark_ns`, `clock_jumps`, `late_frames` |
| `EvidenceFlushReport` | `sensor_chunks_committed`, `blobs_committed`, `durable_watermarks_ns` |
| `ClaimView` (`Claim`) | `claim_id`, `kind`, `subject_id`, `predicate`, `object_value`, `plugin_id`, `plugin_version`, `confidence`, `evidence_refs`, `event_time_ns`, `valid_from_ns`, `valid_until_ns`, `known_at_ns`, `status`, `epoch` |
| `ClaimDraft` | `kind`, `subject_id`, `predicate`, `object_value`, `confidence`, `evidence_refs`, `event_time_ns`, `valid_from_ns`, `valid_until_ns`, `depends_on` |
| `ReduceStats` | `keys_reduced`, `clusters_reduced`, `claims_read`, `epoch` |
| `RevocationReport` | `revoked_claim_ids`, `contested_claim_ids`, `retracted_claim_ids`, `reduce_stats` |
| `AssociativeQuery` | `text`, `embedding`, `mono_from_ns`, `mono_until_ns`, `place`, `trajectory`, `activity`, `co_present_entities`, `entity_ids`, `limit`, `max_tier`, `deadline_ms`, `include_history`, `valid_at_ns` |
| `RecallHit` | `span_id`, `score`, `matched_axes`, `evidence_refs`, `summary` |
| `SalienceSnapshot` | `span_id`, `initial_surprise`, `boost_score`, `access_count`, `salience`, `pinned`, `updated_at_ns` |
| `BackfillReport` | `executed`, `succeeded`, `failed`, `preempted`, `remaining`, `budget_exhausted` |
| `RetentionOutcome` | `kept_hot`, `demoted_warm`, `deferred_unconsolidated`, `hot_bytes_after` |
| `PluginManifest` | `plugin_id`, `version`, `capabilities`, `accepted_media_types`, `produced_media_types`, `fidelity_loss_rank`, `trigger_tiers`, `isolation`, `timeout_ms`, `max_concurrency`, `cost_units`, `embedding_space_id`, `max_standby`, `role`, `depends_on_capabilities`, `produces_predicates` |
| `PluginInput` | `span_id`, `mono_window_ns`, `wall_window_ns`, `channel_slices`, `env_bucket`, `existing_claims`; `allowed_evidence_refs()` |
| `PluginDerivedView` | `kind`, `text`, `evidence_refs`, `metadata` |
| `PluginOutput` | `claims`, `surprise_signal`, `derived_views`; `is_empty` property |
| `PluginExecutionResult` | `plugin_id`, `version`, `tier`, `ok`, `output`, `error_code`, `error_detail`, `elapsed_ms`, `breaker_state`, `killed_on_timeout` |
| `BreakerSnapshot` | `plugin_id`, `state`, `consecutive_failures`, `opened_at_ns`, `total_calls`, `total_timeouts`, `latency_ewma_ms` |
| `ReadCandidate` | `span_id`, `dense_score`, `lexical_score`, `salience`, `matched_axes`, `summary`, `evidence_refs` |
| `ReadContext` | `query_text`, `candidates`, `limit`, `metadata` |
| `ReadProposal` | `ranked_scores`, `expanded_query` |
| `DeviceProfileConfig` | `profile`, `default_isolation`, `max_standby`, `batch_window_ns`, `backfill_rate_ms_per_s`, `backfill_capacity_ms`; `for_profile("glasses" \| "mobile" \| "edge_host" \| "voice_companion" \| "embodied_robot" \| "desktop_assistant")` |

## Context, scope, and perception

| Value | Fields |
| --- | --- |
| `SpatialContext` | `frame_id`, `anchor`, `x`, `y`, `z`, `orientation_xyzw`, `position_uncertainty_m` |
| `ObservationContext` | `basis`, `source_id`, `confidence`, `valid_from`, `valid_until`, `spatial`, `place_id` |
| `RetrievalScope` | `valid_at`, `known_at`, `near`, `radius_m`, `place_id`, `identity_id` |
| `SpeakerName` | `speaker_label`, `name` |
| `VisualDescription` | `text`, `facts`, `speaker_names` |

## Composition values

| Value | Fields |
| --- | --- |
| `EmbeddingRoute` | exact `modalities`, `max_assets_per_modality=None` |
| `MemorySettings` | `index_quantization`, `retrieval_mode`, `minimum_relevance`, `ambiguity_margin`, `evidence_budget_chars`, `decay_half_life_days`, `writeback`, `access_reinforcement`, `progressive_zoom`, `device_profile` (`DeviceProfile \| DeviceProfileConfig`, default `"edge_host"`), `enable_default_plugins` (default `False`), `auto_span_segmentation`, `redact_biometrics_for_remote` (default `False`) |
| `MemorySpec` | `data_dir`, `embedding`, `embedding_routes`, `generation`, `reranking`, `vision`, `speech`, `stream_plugins`, `read_policies`, `plugins`, `device_profile` (`DeviceProfile \| DeviceProfileConfig \| None`), `settings` |
| `MemoryCapabilities` | `embedding`, `embedding_model`, `embedding_space`, `embedding_dimension`, `embedding_routes`, `embedding_spaces`, `generation`, `generation_routes`, `transcription`, `vision`, `reranking`, `reranking_model`, `generation_model`, `transcription_space`, `vision_model`, `dynamic_capabilities`; `operations` property, `supports_embedding(modalities, assets_per_modality=1)`, `supports_generation(modalities)` and `document()` |

## Abstention signal

`abstained` is a protocol signal, not a refusal rate. The bundled grounded prompt asks for the opaque token `[insufficient_evidence]`, and the adapter reports `abstained` when that bracketed token appears anywhere in the answer, when the bare token is the whole answer, or when the answer starts with the English fallback sentence. A model that refuses in its own words some other way is still an ordinary answer. `abstention_reason` is `no_evidence` when retrieval returned nothing and `insufficient_evidence` when hits were retrieved but could not ground an answer; the reported `answer` is the readable fallback sentence rather than the token. Measure refusal rate separately if that is the quantity needed.

## Enums and literal aliases

| Type | Values |
| --- | --- |
| `Modality` | `text`, `image`, `video`, `audio`, `omni` |
| `AnswerPolicy` (literal alias) | `strict`, `best_effort` |
| `MemoryCategory` | `semantic`, `episodic`, `procedural` |
| `EventLevel` | `raw`, `atomic`, `episode`, `day`, `state` |
| `RetentionTier` | `hot`, `warm`, `cold` |
| `ZoomResolution` | `clip`, `audio`, `high_fps_frames` |
| `RetrievalMode` | `hybrid`, `dense`, `lexical` |
| `IndexQuantization` | `none`, `fp16`, `int8`, `rabitq` |
| `AbstentionReason` | `no_evidence`, `insufficient_evidence` |
| `RetrievalRejection` | `stale_index`, `occurrence_range`, `missing_memory`, `memory_type`, `minimum_relevance`, `ambiguity`, `limit` |
| `CapabilityKind` | `embedding`, `generation`, `speech`, `vision_description`, `face_identity`, `ocr`, `reranking`, `event_segmentation`, `custom` |
| `StreamBackpressurePolicy` | `drop_oldest`, `drop_non_keyframe`, `spill_wal`, `reject` |
| `EmbedTask` | `retrieval.query`, `retrieval.document` |
| `SpatialAnchor` | `observer`, `subject` |
| `TriggerTier` (literal alias) | `hot_path`, `seal_time`, `idle_backfill`, `lazy_read_time` |
| `IsolationMode` (literal alias) | `inline`, `thread`, `process` |
| `PluginRole` (literal alias) | `stream`, `agent_tool`, `policy`, `read_policy`, `embedding`, `generation` |
| `DeviceProfile` (literal alias) | `glasses`, `mobile`, `edge_host`, `voice_companion`, `embodied_robot`, `desktop_assistant` (`DEFAULT_DEVICE_PROFILE = "edge_host"`) |
| `BackpressurePolicy` (literal alias) | `drop_oldest`, `drop_non_keyframe`, `spill_wal`, `reject` |
| `ConflictPolicyTier` (literal alias) | `evolvable_single`, `multi_valued`, `conservative_identity` |
| `BreakerStatus` (literal alias) | `closed`, `open`, `half_open` |
| `ClaimStatus` (literal alias) | `active`, `contested`, `pending_confirmation`, `retracted`, `plugin_revoked` |

## Memory capabilities

`capabilities` publishes what the composition declared — the modality set each backend accepts, the embedding model, space and dimension, the optional model identities, and whether speaker recognition is available. It also publishes `reranking` and `reranking_model`, including when reranking is absent. It is a field read: it cannot raise or block. It returns the immutable snapshot assembled when opening `Memory`, also used by internal routing. Changing plugin declarations requires closing and reopening the instance. `generation` lists atomic modalities; `generation_routes` lists the native coverage of each executable route. `supports_generation(frozenset({Modality.TEXT, Modality.IMAGE}))` checks whether one route covers that entire combination. Separate T+I and T+V routes do not advertise T+I+V. This is native coverage before source-backed caption/transcript conversion, which can fail.

`embedding_routes` contains `EmbeddingRoute(modalities, max_assets_per_modality=None)` values. Unlike generation route coverage, each embedding route names one **exact** native combination. `None` means no declared per-modality asset count limit; `1` permits one image and one video, but not two images. Use `capabilities.supports_embedding(modalities, assets_per_modality=1)` to check a native aggregate; the count is the maximum number of assets of any one media kind. A text-only input has count zero. This uses the same immutable declaration as the embedding plane. An unsupported aggregate may still be indexed and searched through supported atomic keys.

```python
from sensemem import Modality

joint = frozenset({Modality.TEXT, Modality.IMAGE})
native_joint = memory.capabilities.supports_embedding(joint)
native_two_images = memory.capabilities.supports_embedding(joint, assets_per_modality=2)
```

`document()` is the shared JSON-ready renderer for SDK/doctor, REST health, and MCP instructions. Network surfaces narrow operations to those they serve; SDK and doctor retain the full declaration.

## Root import inventory

The supported names exported by `sensemem` (`sensemem.__all__`) are:

| Group | Names |
| --- | --- |
| `Memory` | `Memory`, `AsyncMemory` |
| Composition | `MemorySpec`, `MemoryComposition`, `MemorySettings`, `MemoryPlugins`, `PluginConfig`, `PluginFactory`, `build_memory_composition` |
| Microkernel ABI | `DEFAULT_DEVICE_PROFILE`, `AssociativeQuery`, `BackfillReport`, `BackpressurePolicy`, `BreakerSnapshot`, `BreakerStatus`, `ChannelSlice`, `Claim`, `ClaimDraft`, `ClaimStatus`, `ClaimView`, `ClockReport`, `ConflictPolicyTier`, `DeviceProfile`, `DeviceProfileConfig`, `EmbeddingPlugin`, `EventSpan`, `EvidenceFlushReport`, `GenerationPlugin`, `IsolationMode`, `OmniPlugin`, `PluginDerivedView`, `PluginExecutionResult`, `PluginInput`, `PluginManifest`, `PluginOutput`, `PluginRole`, `ReadCandidate`, `ReadContext`, `ReadPolicyPlugin`, `ReadProposal`, `RecallHit`, `ReduceStats`, `RetentionOutcome`, `RevocationReport`, `RuntimePlugin`, `SalienceSnapshot`, `StreamFrame`, `TriggerTier`, `validate_plugin_output` |
| Built-in & backend plugins | `ASRPlugin`, `AdaptiveSpanCutterPolicyPlugin`, `AgenticIdentityPlugin`, `BLCICMRConsolidationPlugin`, `DoAPlugin`, `EmbeddingBackendPlugin`, `FacePlugin`, `GenerationBackendPlugin`, `GroundingPlugin`, `MCPCapabilityDiscovery`, `MCPPluginAdapter`, `MCPToolDescriptor`, `OCRPlugin`, `PhaseVoIGatePolicyPlugin`, `PredicateTieredConflictPolicyPlugin`, `RerankerReadPolicyPlugin`, `SalienceKVPagerPolicyPlugin`, `VisionCaptionPlugin`, `VisualSurprisePlugin`, `VoiceprintPlugin`, `default_builtin_plugins` |
| Tools and agents | `Tool`, `RegisteredTool`, `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolError`, `ToolRegistry`, `AgentBackend`, `AgentStep`, `AgentTurn`, `AgentResult`, `AgentRunner`, `OpenAIAgent` |
| Content and records | `ContentAtom`, `ContentInput`, `ContentPart`, `DerivedView`, `Blob`, `AssetRef`, `MemoryRecord`, `SearchHit`, `AnswerResult`, `AnswerChunk`, `Page`, `ObservationContext`, `RetrievalScope`, `SpatialContext`, `SpeakerName`, `VisualDescription`, `SpeechTurn`, `SpeakerEmbedding`, `SpeechAnalysis`, `FaceEmbedding`, `FaceAnalysis`, `MemoryCapabilities`, `PendingCapture`, `SearchResult`, `RetrievalTrace`, `RetrievalCandidateTrace`, `VisualRetrievalMatch`, `TimelineEntry`, `LiveWindowSnapshot`, `ZoomResult`, `EntityState`, `EntityMergeRecord`, `EntityMergeResult`, `EntityRelation`, `IdentityMatch`, `BoundaryDecision`, `CompactionReport`, `EventChunk`, `EventObservation`, `EventSegment`, `RetentionPolicy`, `RetentionReport`, `EvidenceOperationOutcome`, `operate_over_hits`, `ProceduralSkill`, `BeliefRevision`, `EvolutionReport`, `SpeculativeRecallSnapshot` |
| Enums and literal aliases | `AnswerPolicy`, `Modality`, `MemoryCategory`, `EventLevel`, `RetentionTier`, `ZoomResolution`, `SpatialAnchor`, `AbstentionReason`, `IndexQuantization`, `RetrievalMode`, `RetrievalRejection`, `EmbedTask`, `CapabilityKind`, `StreamBackpressurePolicy` |
| Backend protocols | `EmbeddingBackend`, `EmbeddingRoute`, `RerankingBackend`, `GenerationBackend`, `StreamingGenerationBackend`, `RecallPlanningBackend`, `TranscriptionBackend`, `SpeechBackend`, `VisionDescriptionBackend`, `VisionAnalysisBackend`, `EmbeddingInputSupport`, `MediaSelectionBackend`, `SourceMetadataBackend`, `GenerationMediaBackend`, `GenerationRoutingBackend`, `FaceBackend`, `EventSegmentationBackend`, `ModelInput` |
| Bundled adapters | `SentenceTransformersEmbedder`, `SentenceTransformersReranker`, `Qwen3VLReranker`, `VLLMReranker`, `OpenAIEmbedder`, `OpenAITranscriber`, `OpenAICompletion`, `GenerationRouter`, `EmbeddingRouter`, `EvidenceGeneration`, `GazetteerEnricher`, `OfflineGazetteer`, `OpenCVFaceAnalyzer`, `FunASRTranscriber`, `FunASRRecipe`, `DEFAULT_FUNASR_MODEL_ID`, `DEFAULT_FUNASR_RECIPE` |
| Exceptions | `SenseMemError`, `ValidationError`, `MemoryNotFoundError`, `ModelError`, `ModelOutputTruncatedError`, `StorageError`, `IndexUnavailableError` |

## Full-duplex, policy, tool-projection, and identity exports

- Policy and consolidation protocols: `PolicyKind`, `PolicyPlugin`, `SpanCutterPolicy`, `ConsolidationPolicy`, `ConsolidationIndex`, `ConsolidationHit`, `ConsolidationResult`, `ConflictPolicy`, `ProactiveGatePolicy`, `KVPagingPolicy`.
- Agent tool and recall types: `AgentToolContext`, `AgentToolPlugin`, `EphemeralHandleMode`, `PluginToolProjector`, `ToolPhase`, `ToolSpec`, `RecallTier`, `RecallTelemetry`.
- Full-duplex session and realtime client: `DuplexMemorySession`, `DuplexSessionConfig`, `DuplexSessionMetrics`, `DuplexUnitInput`, `MiniCPMO5RealtimeClient`, `MiniCPMO5SessionConfig`.
- Built-in spatial and identity exports: `MicArrayGeometry`, `AGENTIC_IDENTITY_PLUGIN_ID`, `DOA_PLUGIN_ID`, `egocentric_to_allocentric`, `allocentric_to_egocentric`.
- Context compilation, serving, and GWCC exports: `AffectiveArcAtom`, `AffectiveProsodyPlugin`, `ClaimAtom`, `CompiledContext`, `CompilerCandidate`, `ConsumerCapabilities`, `ContactSheetPlugin`, `ContextFrame`, `GWCCConfig`, `GWCCResult`, `IdentityAtom`, `MediaAtom`, `OmniContextCompiler`, `RealtimeProtocol`, `SpatialDoAAtom`, `WireDialect`, `compile_to_cascade_prompt`, `compile_to_mcp_result`, `compile_to_openai_messages`, `compile_to_realtime_payload`, `extract_multimodal_uuids`, `gwcc_ask`.
