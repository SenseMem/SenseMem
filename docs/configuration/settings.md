# Runtime settings

Control how SenseMem retrieves, packs evidence, quantizes the rebuildable vector index, and grounds answers through the `settings` mapping. Each setting below lists its default and effect.

For direct construction, pass `settings=MemorySettings(...)` to `Memory` or `Memory.from_plugins`. Tracing uses the separate `tracer=` argument. [Configuration](../configuration.md) covers model slots. For hardware-specific streaming, batching, and idle backfill budgets (`glasses`, `mobile`, `edge_host`), use [`DeviceProfileConfig`](../api/python-values.md#microkernel-abi-values).

## Retrieval and grounding

| Field | Default | Meaning |
| --- | --- | --- |
| `retrieval_mode` | `hybrid` | Dense+lexical, dense only, or lexical only (`RetrievalMode`) |
| `index_quantization` | `none` | `none`, `fp16`, unrotated `int8`, or `rabitq`; rebuilds from stored vectors on change (`IndexQuantization`) |
| `minimum_relevance` | `0.10` | Query-relevance gate before decay |
| `ambiguity_margin` | `0.01` | Minimum base margin for top-one retrieval; a reranker can resolve a close pair |
| `evidence_budget_chars` | `24000` | Soft answer-grounding expansion allowance; `None` disables ranked-tail expansion |
| `decay_half_life_days` | `None` | Positive query-time recency decay half-life in days |
| `writeback` | `True` | Default `writeback` flag for `ask()` / `ask_stream()` |
| `access_reinforcement` | `True` | Increment access counts on retrieval hits and apply salience/reinforcement boost |
| `progressive_zoom` | `"reactive"` | Default zoom strategy (`"reactive"` or `"plan"`) for `ask()` / `ask_stream()` |

Changing `retrieval_mode` on reopen needs no reindex or re-embedding; use separate directories for simultaneous comparisons. `lexical` skips query embedding while writes continue to store embeddings when an embedder is configured.

`minimum_relevance` and `ambiguity_margin` accept `[0, 1]`. Zero disables `minimum_relevance` or `ambiguity_margin`. `minimum_relevance` compares against `gate_relevance` (including observation confidence and temporal boost, excluding decay); inspect `search(..., explain=True)` to tune it.

## Evidence budgets

The ordinary answer window protects the first `limit` hits (with a best-hit modality floor). `evidence_budget_chars` can append ranked tail records, pricing each image/audio/video asset at 2000/4000/12000 characters. Mandatory raw records survive an undersized budget. Setting `evidence_budget_chars=None` disables ranked-tail expansion. See [answer grounding](../api/python-memory.md#answer-grounding).

Character prices are packing estimates, not provider token counts. OpenAI answer text also enforces a 4 MiB safety ceiling plus inline-media bounds; provider context overflow raises permanent `context_length_exceeded` (HTTP 413). See [request-byte fitting](providers.md#media-selection-and-byte-limits).
