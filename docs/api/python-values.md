# Python public values

Look up the fields returned by memory operations and the values accepted by typed inputs.
These immutable records, literal aliases, and enums are re-exported from `sensemem`.
Use the [SDK index](python-sdk.md) to find the methods that consume or return them.

`MemoryRecord.content` preserves caller text at the front, followed by derived sections marked
`[transcript:<asset_id>]`, `[visual description:<asset_id>]`, `[facts:<asset_id>]`, or
`[speech identities:<asset_id>]`. `add()` derives before its first write; `settle()` appends after
`capture()`. Original media remains content-addressed in `assets/`.

## Records and retrieval

| Value | Fields |
| --- | --- |
| `Blob` | `data`, `media_type`, `name` |
| `ContentPart` | `kind` (`text`, `asset`, `audio_transcript`, `visual_description`, `model_interpretation`) and `value`; ordered text and asset IDs, with model-derived sections distinguished from original text |
| `AssetRef` | `id`, `modality`, `media_type`, `size_bytes`, `sha256`, `name`, `path`; `is_resolved` property |
| `StreamInput` | `content`, `occurred_at`, `occurred_end`, `metadata`, `memory_type`, `context`, `transcript`, `description`, `interpretation` |
| `MemoryRecord` | `id`, `content`, `created_at`, `occurred_at`, `occurred_end`, `metadata`, `assets`, `modality`, `memory_type`, `event_level`, `stream_id`, `source_event_ids`, `retention_tier`, `place_id`, `forgotten_at`, ordered `parts` |
| `PendingCapture` | `memory_id`, `enqueued_at`, `attempts`, `last_error`, `awaiting`; `cursor` property |
| `SearchHit` | all `MemoryRecord` fields plus `score` and `is_live` |
| `AnswerResult` | `answer`, `hits`, `abstained`, `abstention_reason` |
| `AnswerChunk` | `text`, `result` |
| `Page` | `items`, `next_cursor` |
| `SearchResult` | `hits`, optional `trace=None` |
| `RetrievalTrace` | `candidates`, `candidate_limit`, `exhaustive`, `ambiguous` |
| `RetrievalCandidateTrace` | `memory_id`, `index_ids`, `dense_relevance`, `dense_confidence`, `lexical_relevance`, `lexical_rerank_bonus`, `lexical_match`, `gate_relevance`, `base_relevance`, `reinforcement_factor`, `temporal_factor`, `retention_factor`, `final_score`, `reranking_score=None`, `rank`, `rejected_by` |
| `RetrievalMode` | `hybrid`, `dense`, `lexical` instance candidate policy |

## Progressive recall, events, retention, and entities

| Value | Fields |
| --- | --- |
| `TimelineEntry` | `id`, `level`, `stream_id`, `occurred_at`, `occurred_end`, `summary`, `thumbnail_asset_id`, `retention_tier`, `source_event_ids`, `is_live` |
| `LiveWindowSnapshot` | `stream_id`, `open_event_id`, `started_at`, `updated_at`, `chunk_count`, `summary`, `recent_text`, `asset_ids`, `duration_ms` |
| `ZoomResult` | `event_id`, `resolution`, `start_ms`, `end_ms`, `retention_tier`, `degraded`, `assets`, `transcript`, `metadata` |
| `EvidenceOperationOutcome` | `status` (`executed` or `needs_evidence`), `answer`, `hits`, `reason`, `missing`, `scope_assurance` |
| `BoundaryDecision` | `should_seal`, `score`, `reason` |
| `CompactionReport` | `episodes_created`, `days_created`, `atomic_compacted`, `episodes_compacted` |
| `RetentionPolicy` | `max_hot_bytes`, `max_warm_bytes`, `hot_ttl_seconds`, `warm_ttl_seconds` |
| `RetentionReport` | `demoted_to_warm`, `demoted_to_cold`, `bytes_reclaimed`, `hot_bytes`, `warm_bytes` |
| `EntityState` | `entity_id`, `label`, `state`, `created_at`, `updated_at` |

## Context, scope, and perception

| Value | Fields |
| --- | --- |
| `SpatialContext` | `frame_id`, `anchor`, `x`, `y`, `z`, `orientation_xyzw`, `position_uncertainty_m` |
| `ObservationContext` | `basis`, `source_id`, `confidence`, `valid_from`, `valid_until`, `spatial`, `place_id` |
| `RetrievalScope` | `valid_at`, `known_at`, `near`, `radius_m`, `place_id`, `identity_id` |
| `SpeakerSegment` | `asset_id`, `start_ms`, `end_ms`, `text`, `speaker_id`, `speaker_name`, `identity_score` |
| `SpeakerName` | `speaker_label`, `name` |
| `FaceObservation` | `asset_id`, `bounding_box`, `identity_id`, `identity_name`, `identity_score`, `observed_at_ms` |
| `VisualDescription` | `text`, `facts`, `speaker_names` |

## Stream packets and results

| Value | Fields |
| --- | --- |
| `StreamChunk` | `stream_id`, `occurred_at`, `occurred_end`, `text`, `media`, `metadata`, `embedding` |
| `StreamEvent` | `phase`, `item`, `stream_id` |
| `EventChunk` | `content` as one media `Blob` or two blobs pairing audio with image/video, timezone-aware `occurred_at` and `occurred_end`, `stream_id="default"`, `context=None`; normalized `media` tuple |
| `EventObservation` | backend-ready `content: ModelInput`, `occurred_at`, `occurred_end` |
| `EventSegment` | exclusive observation `end_chunk` offset, nonempty `summary`, `complete=True`; a final `complete=False` item carries unfinished context |
| `StreamCommit` | `record`, `prefetch`, `retrieval_error`, `stream_id`, `pending_settlement` |
| `PCMChunk` | `data`, `sample_rate_hz`, `channels`, `sample_width_bytes`, `stream_id`, `occurred_at` |
| `VADPacket` | `active`, `stream_id`, `occurred_at` |
| `ASRPartial` | `text`, `stream_id`, `occurred_at` |
| `AcousticBoundary` | `boundary`, `stream_id`, `occurred_at` |
| `VisionFrame` | `image`, `stream_id`, `occurred_at` |
| `VisionPartial` | `text`, `stream_id`, `occurred_at` |
| `SceneBoundary` | `boundary`, `stream_id`, `occurred_at` |

## Composition values

| Value | Fields |
| --- | --- |
| `EmbeddingRoute` | exact `modalities`, `max_assets_per_modality=None` |
| `MemoryCapabilities` | `embedding`, `embedding_model`, `embedding_space`, `embedding_dimension`, `embedding_routes`, `generation`, `generation_routes`, `transcription`, `vision`, `face`, `reranking`, `reranking_model`, `generation_model`, `transcription_space`, `vision_model`, `face_model`, `speaker_recognition`; `operations` property, `supports_embedding(modalities, assets_per_modality=1)`, `supports_generation(modalities)` and `document()` |

## Abstention signal

`abstained` is a protocol signal, not a refusal rate. The bundled grounded prompt asks for the
opaque token `[insufficient_evidence]`, and the adapter reports `abstained` when that bracketed
token appears anywhere in the answer, when the bare token is the whole answer, or when the answer
starts with the English fallback sentence. A model that refuses in its own words some other way is
still an ordinary answer. `abstention_reason` is `no_evidence` when retrieval returned nothing and
`insufficient_evidence` when hits were retrieved but could not ground an answer; the reported
`answer` is the readable fallback sentence rather than the token. Measure refusal rate separately
if that is the quantity needed.

## Enums

| Enum | Values |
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
| `EmbedTask` | `retrieval.query`, `retrieval.document` |
| `SpatialAnchor` | `observer`, `subject` |
| `StreamPhase` | `update`, `final`, `cancel` |
| `AudioBoundary` | `start`, `end`, `cancel` |
| `VisionBoundary` | `start`, `end`, `cancel` |

## Memory capabilities

`capabilities` publishes what the composition declared — the modality set each backend accepts,
the embedding model, space and dimension, the optional model identities, and whether speaker
recognition is available. It also publishes `reranking` and `reranking_model`, including when
reranking is absent. It is a field read: it cannot raise or block.
It returns the immutable snapshot assembled when opening `Memory`, also used by internal routing.
Changing plugin declarations requires closing and reopening the instance.
`generation` lists atomic modalities; `generation_routes` lists the native coverage of each
executable route. `supports_generation(frozenset({Modality.TEXT, Modality.IMAGE}))` checks whether
one route covers that entire combination. Separate T+I and T+V routes do not advertise T+I+V.
This is native coverage before source-backed caption/transcript conversion, which can fail.

`embedding_routes` contains `EmbeddingRoute(modalities, max_assets_per_modality=None)` values.
Unlike generation route coverage, each embedding route names one **exact** native combination.
`None` means no declared per-modality asset count limit; `1` permits one image and one video,
but not two images. Use `capabilities.supports_embedding(modalities, assets_per_modality=1)`
to check a native aggregate; the count is the maximum number of assets of any one media kind.
A text-only input has count zero. This uses the same immutable declaration as the embedding plane.
An unsupported aggregate may still be indexed and searched through supported atomic keys.

```python
from sensemem import Modality

joint = frozenset({Modality.TEXT, Modality.IMAGE})
native_joint = memory.capabilities.supports_embedding(joint)
native_two_images = memory.capabilities.supports_embedding(joint, assets_per_modality=2)
```

`document()` is the shared JSON-ready renderer for SDK/doctor, REST health, and MCP instructions.
Network surfaces narrow operations to those they serve; SDK and doctor retain the full declaration.

## Root import inventory

The supported names exported by `sensemem` are:

| Group | Names |
| --- | --- |
| `Memory` | `Memory`, `AsyncMemory`, `AsyncCaptureStream`, `AsyncAudioStream`, `AsyncVisionStream`, `AsyncEventStream`, `StreamContext`, `StreamSink`, `ingest_live_stream`, `ingest_live_async_stream` |
| Composition | `MemorySpec`, `MemoryComposition`, `MemorySettings`, `MemoryPlugins`, `PluginConfig`, `PluginFactory`, `build_memory_composition` |
| Ingestion stages | `IngestionStage`, `StageResult` |
| Retrieval scoring | `RankingPolicy`, `DefaultRankingPolicy`, `RankingRequest`, `RankingCandidate`, `RankingMemory`, `RankingScore` |
| Query planning | `QueryPolicy`, `DefaultQueryPolicy`, `QueryRequest`, `QueryRepresentationPlan` |
| Candidate discovery | `CandidateSource`, `DefaultCandidateSource`, `CandidateRequest`, `CandidateReadPort`, `CandidateQuery`, `CandidateBatch`, `CandidateHit`, `MemoryCandidate` |
| Tools and agents | `Tool`, `RegisteredTool`, `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolError`, `ToolRegistry`, `memory_tools`, `transcription_tool`, `AgentBackend`, `AgentStep`, `AgentTurn`, `AgentResult`, `AgentRunner`, `OpenAIAgent` |
| Content and records | `ContentAtom`, `ContentInput`, `ContentPart`, `Blob`, `AssetRef`, `StreamInput`, `MemoryRecord`, `SearchHit`, `AnswerResult`, `AnswerChunk`, `Page`, `ObservationContext`, `RetrievalScope`, `SpatialContext`, `SpeakerSegment`, `FaceObservation`, `MemoryCapabilities`, `PendingCapture`, `StreamCommit`, `SearchResult`, `RetrievalTrace`, `RetrievalCandidateTrace`, `TimelineEntry`, `LiveWindowSnapshot`, `ZoomResult`, `EntityState`, `BoundaryDecision`, `CompactionReport`, `RetentionPolicy`, `RetentionReport`, `EvidenceOperationOutcome`, `operate_over_hits` |
| Stream input | `StreamChunk`, `AudioStreamPacket`, `PCMChunk`, `VADPacket`, `ASRPartial`, `AcousticBoundary`, `VisionStreamPacket`, `VisionFrame`, `VisionPartial`, `SceneBoundary`, `StreamEvent`, `EventChunk` |
| Enums and literal aliases | `AnswerPolicy`, `Modality`, `MemoryCategory`, `EventLevel`, `RetentionTier`, `ZoomResolution`, `SpatialAnchor`, `AbstentionReason`, `IndexQuantization`, `RetrievalMode`, `RetrievalRejection`, `StreamPhase`, `AudioBoundary`, `VisionBoundary`, `EmbedTask` |
| Backend protocols and values | `EmbeddingBackend`, `EmbeddingRoute`, `RerankingBackend`, `GenerationBackend`, `StreamingGenerationBackend`, `RecallPlanningBackend`, `TranscriptionBackend`, `SpeechBackend`, `VisionDescriptionBackend`, `VisionAnalysisBackend`, `EmbeddingInputSupport`, `MediaSelectionBackend`, `SourceMetadataBackend`, `GenerationMediaBackend`, `GenerationRoutingBackend`, `VisualDescription`, `SpeakerName`, `FaceBackend`, `EventSegmentationBackend`, `EventObservation`, `EventSegment`, `ModelInput`, `VisualRetrievalMatch`, `SpeechTurn`, `SpeakerEmbedding`, `SpeechAnalysis`, `FaceEmbedding`, `FaceAnalysis` |
| Bundled adapters | `SentenceTransformersEmbedder`, `SentenceTransformersReranker`, `Qwen3VLReranker`, `VLLMReranker`, `OpenAIEmbedder`, `OpenAITranscriber`, `OpenAICompletion`, `GenerationRouter`, `EmbeddingRouter`, `EvidenceGeneration`, `GazetteerEnricher`, `OfflineGazetteer`, `OpenCVFaceAnalyzer`, `FunASRTranscriber`, `FunASRRecipe`, `DEFAULT_FUNASR_MODEL_ID`, `DEFAULT_FUNASR_RECIPE` |
| Exceptions | `SenseMemError`, `ValidationError`, `MemoryNotFoundError`, `ModelError`, `ModelOutputTruncatedError`, `StorageError`, `IndexUnavailableError` |
