# Runtime settings

Control how SenseMem retrieves, packs evidence, ranks memories, buffers live streams, and applies tiered retention through the `settings` mapping. Each setting below lists its default and effect.

For direct construction, pass `settings=MemorySettings(...)` to `Memory` or `Memory.from_plugins`. Tracing uses the separate `tracer=` argument. [Configuration](../configuration.md) covers model slots.

## Retrieval and grounding

| Field | Default | Meaning |
| --- | --- | --- |
| `retrieval_mode` | `hybrid` | Dense+lexical, dense only, or lexical only |
| `index_quantization` | `none` | `none`, `fp16`, unrotated `int8`, or `rabitq`; rebuilds from stored vectors on change |
| `minimum_relevance` | `0.10` | Query-relevance gate before decay |
| `ambiguity_margin` | `0.01` | Minimum base margin for top-one retrieval; a reranker can resolve a close pair |
| `evidence_budget_chars` | `24000` | Soft answer-grounding expansion allowance; `None` disables ranked-tail expansion |
| `query_vision` | `False` | Temporary query description/OCR routes using the vision slot |
| `index_speech` | `True` | Optional persisted speech analysis when using a `SpeechBackend` |
| `decay_half_life_days` | `None` | Positive query-time recency decay half-life in days |

Changing `retrieval_mode` on reopen needs no reindex or re-embedding; use separate directories for simultaneous comparisons. `lexical` skips query embedding while speech/vision query preparation can still run and ingestion continues to store embeddings.

Thresholds and margins accept `[0, 1]`. Zero disables `minimum_relevance` or `ambiguity_margin`. `minimum_relevance` compares against `gate_relevance` (including observation confidence and temporal boost, excluding decay); inspect `search(..., explain=True)` to tune it.

`index_speech` reuses `SpeechBackend` analysis without another call and does nothing with a plain transcriber. Disabling it suppresses optional add-time speaker matching while preserving required transcript fallback.

## Evidence budgets

The ordinary answer window protects the first `limit` hits (with a best-hit modality floor). `evidence_budget_chars` can append ranked tail records, pricing each image/audio/video asset at 2000/4000/12000 characters. Mandatory raw records survive an undersized budget. Setting `evidence_budget_chars=None` disables ranked-tail expansion; enabled planning/linked expansion can still add records. See [answer grounding](../api/python-memory.md#answer-grounding).

Character prices are packing estimates, not provider token counts. OpenAI answer text also enforces a 4 MiB safety ceiling plus inline-media bounds; provider context overflow raises permanent `context_length_exceeded` (HTTP 413). See [request-byte fitting](providers.md#media-selection-and-byte-limits).

## Recall planning

| Field | Default | Meaning |
| --- | --- | --- |
| `recall_planning` | `False` | Ask the answerer for a bounded recall program for `ask()` |
| `recall_set_budget_chars` | `30000` | Supplemental matched/semantic allowance after mandatory evidence |
| `recall_set_max_rows` | `60` | Cap matched set/sequence/entity rows, retaining earliest rows |
| `recall_rounds` | `2` | Answer-attempt ceiling (`1` disables follow-up) |
| `recall_query_expansion` | `False` | Enable distinct planner semantic searches (requires `recall_planning=True`) |
| `recall_max_queries` | `6` | Additional searches across steps/rounds (`1`–`32`) |

An answerer without `plan_recall` warns once at open and falls back to ordinary retrieval. Either answer policy can replan after abstention when an earlier plan was usable and attempts remain; with query expansion disabled, follow-up plans can still change predicate reads. A non-abstained answer or fallback to ordinary ranking ends the operation, and replaceable rounds buffer instead of leaking intermediate streamed text.

### Matched reads and completeness

Matched sets supplement the mandatory ranked window under the lower of `recall_set_budget_chars` and `evidence_budget_chars`, capped at `recall_set_max_rows` and `2 * limit` supplemental media rows. Visibility and valid/known time filter match/window reads before row limits; predicates matching more than 20% of active records (or `4 * limit` in a small corpus) contribute no matched rows so ranking remains intact.

### Semantic query expansion

With `recall_query_expansion=True`, distinct planner queries cache 100-hit rankings across rounds within the same `ask()` under the shared `recall_max_queries` ceiling, preserving caller scope, type, reference time, inferred temporal intent, and query media. Routes contribute novel hits in round-robin order (up to `limit` per query) ahead of the ranked tail, bounded by `2 * limit` supplemental media rows.

## Evidence expansion

| Field | Default | Meaning |
| --- | --- | --- |
| `evidence_expansion` | `False` | Follow exact query-media context and existing structural links |
| `evidence_expansion_max_rows` | `24` | Combined cap on exact-source context and linked additions (`1`–`500`) |

No extra model call is made. Query media matching a scoped-ranked source by exact asset ID and SHA can add immediate corpus neighbors, followed after the ranked tail by selective capture, place, and source-event edges within remaining character, row, and `2 * limit` supplemental media caps.

## Streaming and boundary settings

| Field | Default | Meaning |
| --- | --- | --- |
| `live_max_chunks_per_stream` | `128` | Max buffered chunks per stream in `LiveWindow` |
| `live_max_bytes_per_stream` | `67108864` | Max buffered bytes (64 MiB) per stream in `LiveWindow` |
| `live_max_streams` | `16` | Max concurrent streams retained in `LiveWindow` |
| `boundary_min_event_seconds` | `5.0` | Minimum duration before stage-1 boundary sealing |
| `boundary_max_event_seconds` | `60.0` | Maximum open duration before forced stage-1 seal (`>= boundary_min_event_seconds`) |
| `boundary_max_event_bytes` | `16777216` | Maximum open event byte budget (16 MiB) before forced seal |
| `retention` | Empty `RetentionPolicy` | Optional `max_hot_bytes`, `max_warm_bytes`, `hot_ttl_seconds`, `warm_ttl_seconds` |

See [streaming and retention configuration](lifecycle.md) for how `LiveWindow`, `EventEngine`, and `TieredRetention` use these bounds.

## Entity matching thresholds

| Field | Default |
| --- | --- |
| `speaker_similarity` | `0.78` |
| `speaker_margin` | `0.05` |
| `face_similarity` | `0.363` |
| `face_margin` | `0.05` |

Calibrate matching thresholds for your target devices, environment, and bank size. Margins reject ambiguous competitors. Similarity scores are matching signals, not host authentication or access control.
