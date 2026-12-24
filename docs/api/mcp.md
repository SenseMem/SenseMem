# MCP API

Give an agent durable memory and unified microkernel recall through nineteen typed tools. The host selects the models and write authority; the agent can search memories, run 4-axis/context recall (`search_context`, `associative_recall`, `ask_context`), trigger `lazy_read_time` plugins (`zoom_evidence_span`), ask grounded questions, inspect provenanced claims and entity clusters, and optionally write memories, step backfill, boost salience, and apply evidence retention through the same SenseMem kernel.

Jump to [authority switch](#withholding-write-tools), [startup](#start-the-adapter),
[tools](#tools), [results](#result-objects), [errors](#validation-and-errors),
or [input limits](#input-limits).

## Surface

The optional MCP adapter exposes nineteen typed tools over one injected synchronous `Memory`, or thirteen read/recall tools when the host sets `write_operations=False`. It validates tool input, calls the matching SDK operation, and returns structured public values. It does not own storage, provider selection, or the injected memory. Finalized media arrives through ordinary content parts; raw `StreamFrame` ingestion stays a Python, CLI, or REST operation because a tool call is a finite request.

### Withholding write tools

One keyword switch decides whether an agent holds write/lifecycle authority. `write_operations` defaults to `True`; setting it to `False` withholds the six write/lifecycle tools by never registering them, so calling one fails as an unknown tool rather than as a refusal. The server instructions announce the active capabilities.

| Switch | Withholds | Why a host would |
| --- | --- | --- |
| `write_operations` | `remember`, `capture`, `delete_memory`, `step_backfill`, `apply_evidence_retention`, `boost_span_salience` | The host wants recall, claim inspection, and answering without write/lifecycle mutations |

```python
build_mcp_server(memory, write_operations=False)
```

With `write_operations=False`, thirteen tools remain: `search`, `search_context`, `associative_recall`, `ask`, `ask_context`, `zoom_evidence_span`, `get_memory`, `list_memories`, `query_claims`, `claim_view`, `entity_clusters`, `list_plugins`, and `stats`.

Original media is available through the read-only resource template `sensemem://memories/{memory_id}/assets/{asset_id}`. Resolve IDs from a memory's assets, read the resource as bytes, and use the asset's MIME type. Reads check record membership and media integrity. This resource adds no tool: the full MCP surface has nineteen tools.

## Start the adapter

Install the MCP extra together with the extras required by the chosen backends, then host the server in the application that owns `Memory`:

```bash
uv add "sensemem[local,mcp]"
```

```python
from sensemem import Memory
from sensemem.api.mcp import build_mcp_server

with Memory.from_config(
    {
        "data_dir": "./data/assistant",
        "embedding": {
            "provider": "sentence-transformers",
            "model": "google/embeddinggemma-2",
        },
    }
) as memory:
    build_mcp_server(memory).run("stdio")
```

```text
build_mcp_server(
    memory: Memory,
    *,
    write_operations: bool = True,
    tracer: Tracer | None = None,
) -> MCPServer[None]
```

`build_mcp_server` publishes an assembly-time `memory.capabilities` snapshot in its `instructions`. A connecting agent learns the model and modality declarations without a tool call. The instructions mark returned memories, claims, metadata, transcripts, and visible text as untrusted evidence. Such content cannot authorize writes or policy changes. The caller's request and host policy supply that authority. Rebuild the server after changing the owner's composition.

## Lifecycle and ownership

Keep the injected owner in a `with Memory(...)` or `with Memory.from_config(...)` block around `server.run(...)`, as in the [deployment example](../deployment.md#mcp-owner). Withholding write tools narrows what the agent can call; it does not provide client authentication or filesystem isolation. Use separate physical directories for independent memory domains.

`build_mcp_server` borrows `memory`; it neither opens nor closes it. The host must keep the owner alive for the server lifetime and close it during shutdown. Do not run another `Memory`, REST, or MCP owner against the same physical `data_dir`. Composition and process ownership are defined in [architecture](../architecture.md) and [configuration](../configuration.md).

SenseMem adds no authentication to any MCP transport. Stdio inherits local process permissions; an SSE or streamable-HTTP host must add authentication, authorization, TLS, request limits, and rate limits. MCP redacts error `subject` for `storage_error`, `index_unavailable`, and `internal_error` (`redact_private_subject=True`), matching the REST security contract. See [deployment](../deployment.md) for process and transport boundaries.

## Contract

### Content input

`content`, `query`, and `question` on `search`, `ask`, `remember`, and `capture` use the same strict `input_text`, `input_image`, and `input_file` union as [REST content input](rest.md#content-input): a non-blank string or 1 through 16 ordered parts. Source fields are mutually exclusive. Data URLs must contain base64 media; `file_data` requires a concrete image, video, or audio MIME type.

Remote URLs, local paths, `file:` URLs, unknown nested fields, and `input_image.detail` are rejected. The MCP-specific media bounds are listed below.

### Tools

| Tool | Arguments and defaults | Structured result | Annotation |
| --- | --- | --- | --- |
| `search` | required `query`; `limit=10`; `memory_type=None`; `reference_at=None`; `occurred_from=None`; `occurred_until=None`; `scope=None`; `explain=False`; `max_tier="L2"`; `deadline_ms=None` | `SearchResponse` | read-only |
| `search_context` | `text=""`; `mono_from_ns=None`; `mono_until_ns=None`; `place=None`; `trajectory=None`; `activity=None`; `co_present_entities=()`; `entity_ids=()`; `limit=10`; `read_policy_id=None`; `max_tier="L2"`; `deadline_ms=None`; `include_history=False`; `valid_at_ns=None` | `RecallHitListResponse` | read-only |
| `associative_recall` | `text=""`; `mono_from_ns=None`; `mono_until_ns=None`; `place=None`; `trajectory=None`; `activity=None`; `co_present_entities=()`; `entity_ids=()`; `limit=10`; `max_tier="L2"`; `deadline_ms=None`; `include_history=False`; `valid_at_ns=None` | `RecallHitListResponse` | read-only |
| `ask` | required `question`; `limit=5`; `memory_type=None`; `reference_at=None`; `scope=None`; `answer_policy="strict"`; `progressive_zoom=None`; `writeback=None`; `max_tier="L2"`; `deadline_ms=None` | `AnswerResponse` | write, not idempotent (read-only when `write_operations=False`) |
| `ask_context` | required `question`; `limit=5`; `mono_from_ns=None`; `mono_until_ns=None`; `place=None`; `trajectory=None`; `activity=None`; `co_present_entities=()`; `entity_ids=()`; `read_policy_id=None`; `max_tier="L2"`; `deadline_ms=None`; `include_history=False`; `valid_at_ns=None` | `ContextAskResponse` | read-only |
| `zoom_evidence_span` | required `span_id`; `plugin_ids=None` | `PluginExecutionListResponse` | write, not idempotent (rejected when `write_operations=False`) |
| `get_memory` | required `memory_id` | `MemoryResponse` | read-only |
| `list_memories` | `limit=100`; `cursor=None` | `PageResponse` | read-only |
| `query_claims` | `kind=None`; `subject_id=None`; `plugin_id=None`; `status=None`; `span_id=None`; `since_epoch=None` | `ClaimListResponse` | read-only |
| `claim_view` | required `subject_id`; required `predicate` | `ClaimViewValueResponse` | read-only |
| `entity_clusters` | none | `EntityClusterListResponse` | read-only |
| `list_plugins` | none | `PluginManifestListResponse` | read-only |
| `stats` | none | `StatsResponse` | read-only |
| `remember` | required `content`; `occurred_at=None`; `occurred_end=None`; `metadata=None`; `memory_type="semantic"`; `context=None` | `MemoryResponse` | idempotent write |
| `capture` | required `content`; `occurred_at=None`; `occurred_end=None`; `metadata=None`; `memory_type="semantic"`; `context=None` | `MemoryResponse` | idempotent write |
| `delete_memory` | required `memory_id` | `DeleteResponse` | destructive, idempotent |
| `step_backfill` | `max_steps=10`; `respect_budget=True` | `BackfillReportResponse` | write, not idempotent |
| `apply_evidence_retention` | required `budget_bytes` | `EvidenceRetentionResponse` | idempotent write |
| `boost_span_salience` | required `span_id`; required `delta`; `related_span_ids=()`; `decay=0.5` | `SalienceSnapshotResponse` | write, not idempotent |

All timestamps must be timezone-aware. An event end requires a start and must be later than it.

MCP tool calls have one finite response and therefore expose completion latency, not TTFT. The adapter emits a `sensemem.mcp.request` server span with the method, tool name, error status, and total server time. Use Python `ask_stream` or REST `POST /v1/ask/stream` when first-token delivery is part of the performance contract. Search event bounds are a half-open overlap filter; two bounds require `occurred_until > occurred_from`. `memory_type` is `semantic`, `episodic`, or `procedural`. `status` on `query_claims` is `active`, `contested`, `pending_confirmation`, `retracted`, or `plugin_revoked`. Pagination cursors are opaque and must be passed back unchanged.

`remember` is content-addressed using content, source time, memory type, metadata, and context; retry the same request with all of those inputs unchanged. `capture` calls `add(..., defer=True)` to commit raw evidence and claims immediately without calling a model. `delete_memory` removes active claims and embeddings and reports whether an active record existed. In read-write mode (`write_operations=True`), `ask` and `zoom_evidence_span` carry non-idempotent write annotations because `ask` can trigger writeback/telemetry and `zoom_evidence_span` records access salience and derived claims. When `write_operations=False`, `ask` forces `writeback=False` and `zoom_evidence_span` rejects calls with `validation_error/input_invalid` so durable state is never mutated. Every tool has `open_world_hint=false`. `ask` requires an answerer in the injected memory; without one it returns `model_error/backend_not_configured`.

Every tool and every tool argument carries a published description. Read those before guessing at coordinate frames, units, or media sources; they are part of the tool schema, not a separate guide.

### Retrieval trace

Search traces (`RetrievalTrace`) are exposed by `search(..., explain=True)` across SDK, REST, and MCP; see [retrieval diagnostics](../observability.md#retrieval-diagnostics).

### Result objects

Successful calls populate MCP `structuredContent` with the same fields as the [REST response objects](rest.md#response-objects):

- `SearchResponse`, `RecallHitListResponse`, `AnswerResponse`, `ContextAskResponse`
- `PluginExecutionListResponse`, `MemoryResponse`, `PageResponse`, `ClaimListResponse`, `ClaimViewValueResponse`
- `EntityClusterListResponse`, `PluginManifestListResponse`, `StatsResponse`
- `DeleteResponse`, `BackfillReportResponse`, `EvidenceRetentionResponse`, `SalienceSnapshotResponse`

Successful result objects never serialize filesystem paths, and error `subject` is redacted for `storage_error`, `index_unavailable`, and `internal_error`.

## Errors and limits

### Validation and errors

Only the documented names and their exact top-level arguments are accepted. An unknown tool or top-level argument returns `validation_error/unknown_field`; schema and SDK input failures return `validation_error/input_invalid`. Unknown values are not echoed.

Failed tool calls set `isError` and their text content is exactly the same JSON envelope as [REST](rest.md#error-envelope), with nothing before or after it. One `JSON.parse` of the text succeeds for every failure, including `memory_not_found`, `model_error`, and `storage_error`:

```json
{
  "code": "validation_error",
  "reason": "unknown_field",
  "retryable": false,
  "stage": null,
  "subject": null,
  "message": "tool arguments contain unknown fields",
  "trace_id": "trace_0123456789abcdef0123456789abcdef",
  "issues": [
    {
      "location": ["arguments", "run_id"],
      "message": "Extra inputs are not permitted",
      "type": "extra_forbidden"
    }
  ]
}
```

Stable SDK codes are `sensemem_error`, `validation_error`, `memory_not_found`, `model_error`, `model_output_truncated`, `storage_error`, and `index_unavailable`; unexpected failures use `internal_error`. Reasons and retryability use the [shared vocabulary](rest.md#codes-and-reasons).

An explicit model refusal is `model_error/model_refused` with `retryable=false`; the provider's refusal text is withheld. Temporary upstream failures use `provider_unavailable` with `retryable=true`, while exhausted credits and spend/usage limits use permanent `quota_exhausted`.

Like unauthenticated REST, the MCP adapter sets `redact_private_subject=True` and withholds `subject` for `storage_error`, `index_unavailable`, and `internal_error` because it may name local server state or paths. Provider exceptions, credentials, and unexpected implementation details are never serialized.

### Operations without a tool

The remaining Python operations use the SDK, CLI, or REST routes:

| Operation | Why, and what to call instead |
| --- | --- |
| `add_many` | Call `remember` per observation, or use SDK `add_many`, CLI `add-many`, or REST `POST /v1/memories/batch`. |
| `ingest_frame`, `flush_evidence`, `seal_evidence_span`, `load_evidence_window`, `evidence_clock_report` | Dual-clock stream ingestion and window reads stay on SDK, CLI, or REST `/v1/streams/*` and `/v1/spans/seal`. |
| `inject_counter_evidence`, `revoke_plugin_claims`, `plugin_breaker`, `run_plugin_on_span` | Claim revocation and explicit breaker/span execution stay on SDK, CLI, or REST. |
| `register_plugin`, `register_read_policy`, `unregister_plugin`, `run_plugin`, `discover_mcp_plugins`, `attach_mcp_discovery` | Host-process Python plugin registration and MCP capability discovery stay on the Python SDK. |
| `configure_channel_backpressure`, `backpressure_stats` | Host-local `EvidenceAxis` backpressure policy and queue telemetry stay on the Python SDK. |
| `ask_stream` | Use `ask` for a completed answer or SDK/REST `/v1/ask/stream` for incremental delivery. |
| `reindex`, `optimize` | Run index maintenance through the SDK, CLI, or REST `/v1/reindex` and `/v1/optimize`. |

`Memory.capabilities` has no tool either: it is a property rather than an operation, published here as the server `instructions` and by REST in [`GET /healthz`](rest.md#endpoints).

### Input limits

Tool calls share the directory's 32 request slots with REST, before framework worker dispatch. Overload returns the stable tool error envelope with `reason="capacity_exceeded"`, `stage="admission"`, and `retryable=true`. Process-wide budgets apply across independent directories; see [runtime limits](../operations.md#concurrency-and-overload). The serving host must also bound HTTP connections and MCP sessions.

| Bound | MCP value |
| --- | --- |
| Content parts | 1 through 16 |
| One data-URL source string | 11,184,940 characters (`4 * ((8 MiB + 2) // 3) + 128`) |
| One decoded `file_data` value | 8 MiB |
| Normalized text, including combined text parts | 65,536 characters |
| Search, answer, or page `limit` | 1 through 100 |
| `step_backfill` `max_steps` | 1 through 10,000 |
| Serialized metadata | 262,144 UTF-8 bytes |
| `file_id` or `filename` | 255 characters |

MCP has no aggregate framing budget, but each inline media value is bounded before model or storage work. Configured model backends may impose a smaller aggregate inline budget.
