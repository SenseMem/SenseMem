# Observability

See where time and model usage go across capture, retrieval, generation, and transport delivery.
SenseMem emits OpenTelemetry spans with stable stage names, exact reported usage, and provider
request IDs while keeping memory content out of ordinary traces.

This reference explains setup and attributes. [Operations](operations.md) covers lifecycle
and recovery.

## Enable tracing

SenseMem depends on `opentelemetry-api`; without an SDK, spans are no-ops. Install the existing
observability extra and configure a provider before constructing `Memory`, or inject a tracer:

```bash
uv add "sensemem[local,observability]"
```

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from sensemem import SentenceTransformersEmbedder, Memory

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)

with Memory(
    "./data",
    embedder=SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2",
    ),
) as memory:
    memory.add("Remember this")
    memory.search("Remember")

provider.shutdown()
```

## Span hierarchy

Every span sets `sensemem.span.kind` to `operation`, `stage`, `model`, or `transport`.

| Level | Useful span names |
| --- | --- |
| Operation | `sensemem.add_many` (`add` / `add_many`), `.get`, `.read_asset`, `.list`, `.delete`, `.search`, `.ask`, `.stats`, `.reindex`, `.optimize` |
| Stage | `sensemem.model.*` stages and transport middleware |
| Model | `sensemem.model.embedding`, `.transcription`, `.face`, `.generation`, `.vision`, `.reranking` |
| Transport | `sensemem.http.request`, `sensemem.mcp.request` |

`AsyncMemory` preserves tracing context across its worker thread. Both buffered `AsyncMemory.ask()` and `AsyncMemory.ask_stream()` record their initial executor queue delay (`sensemem.async.queue_time_ms`).

## Retrieval diagnostics

`search(..., explain=True)` returns candidate IDs, score components, and rejection reasons in `SearchResult.trace`; without it, `trace` is `None`. The [value reference](api/python-values.md#records-and-retrieval) lists its fields. `rejected_by` names `stale_index`, `occurrence_range`, `missing_memory`, `memory_type`, `minimum_relevance`, `ambiguity`, or `limit`. Evidence content is omitted.

`candidate_limit` is the final depth requested per native route. `exhaustive` means every route returned fewer candidates than its bound; approximate search remains approximate. `ambiguous` reports suppression of a close tie.

The returned hit `score` is the final ranking score; the relevance gate uses `gate_relevance`. Set `minimum_relevance` and `ambiguity_margin` on the owner, using the trace to distinguish threshold rejection from query or filter problems. REST and MCP cannot override these settings per request.

## Model usage and provenance

Model spans include request model, module, batch size, modalities, and
`sensemem.model.request_count`. Provider-reported usage is recorded without estimation:

`sensemem.model.request_count` counts logical adapter calls issued by SenseMem. Retries hidden
inside a third-party SDK transport remain included in latency, but cannot be counted separately;
token totals and completeness cover observable logical responses, not an earlier hidden attempt for
which the provider returned no usage.

| Attribute | Meaning |
| --- | --- |
| `sensemem.token_usage.expected_request_count` | Requests expected to report token usage. |
| `sensemem.token_usage.reported_request_count` | Requests that supplied usage. |
| `sensemem.token_usage.complete` | Every expected request supplied a usable total. |
| `sensemem.token_usage.total_tokens` | Exact total when complete; otherwise only an exact reported lower bound. |
| `sensemem.token_usage.input_tokens.complete` | Every expected request supplied an input-token component. |
| `sensemem.token_usage.output_tokens.complete` | Every expected request supplied an output-token component. |
| `sensemem.token_usage.cached_input_tokens.complete` | Every expected request supplied a cached-input component. |
| `sensemem.token_usage.reasoning_output_tokens.complete` | Every expected request supplied a reasoning-output component. |
| `sensemem.token_usage.input_tokens.<modality>` | Exact input tokens for text, image, video, audio, or unattributed input. |
| `sensemem.token_usage.output_tokens.<modality>` | Exact output tokens for the same modality set. |
| `gen_ai.usage.cache_read.input_tokens` | Provider-reported cached input tokens. |
| `gen_ai.usage.reasoning.output_tokens` | Provider-reported reasoning output tokens. |
| `sensemem.token_usage.audio_seconds` | Provider- or runtime-reported processed audio duration. |

Operation spans roll up descendant model usage. Local backends report request counts and available
audio duration but do not invent token counts. Cached-input and reasoning-output tokens participate
in the same model-to-operation rollup. Embedding model spans set `sensemem.embedding.task` to
`retrieval.document` or `retrieval.query`, so ingest and retrieval inference can be separated.

OpenAI-compatible model spans record the response model and system fingerprint when supplied,
including in a stream's final usage chunk. `gen_ai.response.model` and
`gen_ai.openai.response.system_fingerprint` hold a single value or `mixed` when responses differ;
`sensemem.model.response_models` and `sensemem.model.response_system_fingerprints` retain all
distinct values when one span covers several responses.

Provider request IDs are recorded as `gen_ai.request.id` for a single request and collected in
`sensemem.model.request_ids` when one model span covers multiple requests. They are taken from
the SDK response or provider error, including failure paths. A local trace ID identifies the
SenseMem operation, while the provider request ID identifies the upstream call for support.
Keep both in protected operator telemetry.

## First output and transport timing

The first-output clocks deliberately use different scopes and units:

| Attribute | Unit | Boundary |
| --- | --- | --- |
| `sensemem.operation.time_to_first_token_ms` | Milliseconds | Start of the complete `sensemem.ask` operation through its first non-empty visible text yield, including retrieval and generation setup. Absent if no visible text is yielded. |
| `sensemem.model.time_to_first_token` | Seconds | Generation-model request through its first non-empty text delta. This preserves the generation-only model baseline and is absent when no model token is produced. |
| `gen_ai.response.time_to_first_chunk` | Seconds | OpenAI-compatible streaming request through the first provider chunk, even when that chunk carries no visible text. |
| `sensemem.async.queue_time_ms` | Milliseconds | Initial buffered or streaming `AsyncMemory.ask*` executor queue delay. It is also included in the operation TTFT, while remaining available for decomposition. |

Transport spans measure server-side delivery separately from model and operation timing:

| Transport | Attributes and boundary |
| --- | --- |
| REST | `sensemem.http.request` records the low-cardinality `http.route` template, `sensemem.transport.response_mode`, `sensemem.transport.server_time_to_headers_ms`, `sensemem.transport.server_time_to_first_body_byte_ms` when a non-empty body is sent, and `sensemem.transport.server_total_ms`. All three times are milliseconds from server request handling; they are not client-observed network latency. |
| MCP | `sensemem.mcp.request` records buffered `sensemem.transport.server_total_ms` in milliseconds. MCP does not stream tool results, so it does not claim TTFT, first-chunk, or first-body timing. |

Providers may also record `gen_ai.response.finish_reasons` on generation model spans.

## Degradation and recognition

Watch these degradation and recognition attributes:

- `sensemem.grounding.media_diagnosis.valid`, `.selected`, and `.truncated` describe on-demand
  selection; `.error_reason` is present when the failure has a classified reason. Invalid or
  truncated diagnosis adds no media.
- `sensemem.embedding.elided_parts` counts retrieval keys rejected because media exceeded the
  embedding model's inline limit.
- `sensemem.embedding.video_sampled_inputs` counts video inputs embedded as four ordered stills
  because the model's prompt exceeded its context.
- `sensemem.grounding.media_elided_hits` and `sensemem.grounding.dropped_hits` count evidence
  removed from OpenAI grounding requests.
- `sensemem.recall.shape`, `sensemem.recall.ops`, `sensemem.recall.exhaustive_rows`,
  `sensemem.recall.complete`, `sensemem.recall.replan`, and `sensemem.recall.fallback`
  describe one `sensemem.recall` stage, present only when `recall_planning` is on. Every
  planning failure resolves to the same fallback plan, so `fallback` is the only signal that the
  planner did not decide that question, and `complete` is what licenses a count over the set.
- Experimental `recall_query_expansion` adds a `sensemem.recall.ground` stage.
  `sensemem.recall.query_count`, `query_failures`, and `query_limited` are cumulative per ask;
  use the final round rather than summing them. Other `sensemem.recall.query_*` counts describe
  that round: `candidates` is the distinct returned query hits, `new_candidates` excludes the
  original ranked pool, `selected` counts novel hits offered after per-query row caps,
  `grounded` counts actual additions, `budget_dropped` counts selected hits rejected by character
  or media caps, and `omitted` counts all novel query hits left out. A zero `new_candidates`
  means no expansion beyond the original pool, not proof of corpus completeness. These counts
  precede provider-side media packing and cannot establish correct reader use.

## Trace content

Ordinary spans omit memory text, media bytes, paths, metadata, request and response bodies, and
provider exception details. Grounding diagnostics can record memory and asset IDs; treat exported
traces as private operational data. Failed spans receive a generic error status. Use
`search(..., explain=True)` for one retrieval investigation and the structured error envelope for
failures.
