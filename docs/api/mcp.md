# MCP API

Give an agent durable memory and progressive recall through thirteen typed tools. The host selects
the models and write authority; the agent can browse timelines, search events across closed storage
and live windows, zoom into high-resolution media slices, execute deterministic evidence operations,
ask grounded questions, and optionally write/compact/retain memories through the same SenseMem kernel.

Jump to [authority switch](#withholding-write-tools), [startup](#start-the-adapter),
[tools](#tools), [results](#result-objects), [errors](#validation-and-errors),
or [input limits](#input-limits).

## Surface

The optional MCP adapter exposes thirteen typed tools over one injected synchronous `Memory`, or
eight read/recall tools when the host sets `write_operations=False`.
It validates tool input, calls the matching SDK operation, and returns structured public values.
It does not own storage, provider selection, or the injected memory. Finalized media arrives
through ordinary content parts; live audio and vision packet ingestion and `StreamChunk` buffering
stay Python or REST operations because a tool call is a finite request.

### Withholding write tools

One keyword switch decides whether an agent holds write/lifecycle authority. `write_operations`
defaults to `True`; setting it to `False` withholds the five write/lifecycle tools by never
registering them, so calling one fails as an unknown tool rather than as a refusal. The server
instructions announce the active capabilities.

| Switch | Withholds | Why a host would |
| --- | --- | --- |
| `write_operations` | `remember`, `capture`, `delete_memory`, `compact_events`, `apply_retention` | The host wants read-only progressive recall and grounded answering |

```python
build_mcp_server(memory, write_operations=False)
```

With `write_operations=False`, eight tools remain: `browse_timeline`, `search_events`,
`live_window`, `zoom_in`, `operate`, `ask`, `get_memory`, and `list_memories`.

Original media is available through the read-only resource template
`sensemem://memories/{memory_id}/assets/{asset_id}`. Resolve IDs from a memory's assets, read the
resource as bytes, and use the asset's MIME type. Reads check record membership and media integrity.
This resource adds no tool: the full MCP surface still has thirteen tools.

## Start the adapter

Install the MCP extra together with the extras required by the chosen backends, then host the
server in the application that owns `Memory`:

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

`build_mcp_server` publishes an assembly-time `memory.capabilities` snapshot in its
`instructions`. A connecting agent learns the model and modality declarations without a tool call.
The instructions mark returned memories, metadata, transcripts, and visible text as untrusted
evidence. Such content cannot authorize writes or policy changes. The caller's request and host
policy supply that authority. Rebuild the server after changing the owner's composition.

## Lifecycle and ownership

Keep the injected owner in a `with Memory(...)` or `with Memory.from_config(...)` block around
`server.run(...)`, as in the [deployment example](../deployment.md#mcp-owner). Withholding write
tools narrows what the agent can call; it does not provide client authentication or filesystem
isolation. Use separate physical directories for independent memory domains.

`build_mcp_server` borrows `memory`; it neither opens nor closes it. The host must keep the owner
alive for the server lifetime and close it during shutdown. Do not run another `Memory`, REST, or
MCP owner against the same physical `data_dir`. Composition and process ownership are defined in
[architecture](../architecture.md) and [configuration](../configuration.md).

SenseMem adds no authentication to any MCP transport. Stdio inherits local process permissions;
an SSE or streamable-HTTP host must add authentication, authorization, TLS, request limits, and
rate limits. MCP error `subject` is unredacted and may contain an owner-local path. See
[deployment](../deployment.md) for process and transport boundaries.

## Contract

### Content input

`content`, `query`, and `question` use the same strict `input_text`, `input_image`, and `input_file`
union as [REST content input](rest.md#content-input): a non-blank string or 1 through 16 ordered
parts. Source fields are mutually exclusive. Data URLs must contain base64 media; `file_data`
requires a concrete image, video, or audio MIME type.

Remote URLs, local paths, `file:` URLs, unknown nested fields, and `input_image.detail` are
rejected. The MCP-specific media bounds are listed below.

### Tools

| Tool | Arguments and defaults | Structured result | Annotation |
| --- | --- | --- | --- |
| `browse_timeline` | `start=None`; `end=None`; `level=None`; `stream_id=None`; `include_live=True`; `limit=50` | `TimelineResponse` | read-only |
| `search_events` | required `query`; `limit=10`; `level=None`; `occurred_from=None`; `occurred_until=None`; `stream_id=None`; `include_live=True` | `SearchResponse` | write, not idempotent |
| `live_window` | `stream_id=None` | `LiveWindowResponse` | read-only |
| `zoom_in` | required `event_id`; `start_ms=None`; `end_ms=None`; `resolution="clip"`; `fps=2.0`; `max_frames=16` | `ZoomResponse` | read-only |
| `operate` | required `operation`; `evidence_ids=None`; `query=""` | `OperateResponse` | read-only |
| `ask` | required `question`; `limit=5`; `memory_type=None`; `reference_at=None`; `scope=None`; `answer_policy="strict"` | `AnswerResponse` | write, not idempotent |
| `get_memory` | required `memory_id` | `MemoryResponse` | read-only |
| `list_memories` | `limit=100`; `cursor=None` | `PageResponse` | read-only |
| `remember` | required `content`; `occurred_at=None`; `occurred_end=None`; `metadata=None`; `memory_type="semantic"`; `context=None` | `MemoryResponse` | idempotent write |
| `capture` | required `content`; `occurred_at=None`; `occurred_end=None`; `metadata=None`; `memory_type="semantic"`; `context=None` | `MemoryResponse` | idempotent write |
| `delete_memory` | required `memory_id` | `DeleteResponse` | destructive, idempotent |
| `compact_events` | `stream_id=None`; `episode_gap_seconds=300.0`; `min_atomic_per_episode=2` | `CompactionResponse` | idempotent write |
| `apply_retention` | `max_hot_bytes=None`; `max_warm_bytes=None`; `hot_ttl_seconds=None`; `warm_ttl_seconds=None`; `now=None` | `RetentionResponse` | idempotent write |

All timestamps must be timezone-aware. An event end requires a start and must be later than it.

MCP tool calls have one finite response and therefore expose completion latency, not TTFT. The
adapter emits a `sensemem.mcp.request` server span with the method, tool name, error status and
total server time. Use Python `ask_stream` or REST `POST /v1/ask/stream` when first-token
delivery is part of the performance contract.
Search event bounds are a half-open overlap filter; two bounds require
`occurred_until > occurred_from`. `memory_type` is `semantic`, `episodic`, or `procedural`.
`level` is `raw`, `atomic`, `episode`, `day`, or `state`. `resolution` is `clip`, `audio`, or
`high_fps_frames`. Pagination cursors are opaque and must be passed back unchanged.

`remember` is content-addressed using content, source time, memory type, metadata, and context;
retry the same request with all of those inputs unchanged. `capture` commits immediately without
calling a model so `settle()` can enrich and index later. `delete_memory` reports whether a
record existed. `search_events` and `ask` carry write/non-idempotent annotations because their SDK
path can cache spoken-query transcripts and bounded recall diagnostics. Every tool has
`open_world_hint=false`. `ask` requires an answerer in the injected memory; without one it returns
`model_error/backend_not_configured`.

Every tool and every tool argument carries a published description. Read those before guessing at
coordinate frames, units, or media sources; they are part of the tool schema, not a separate guide.

### Retrieval trace

Search traces (`RetrievalTrace`) are exposed by SDK `search(..., explain=True)` and REST
`POST /v1/search` with `explain=true`; see [retrieval diagnostics](../observability.md#retrieval-diagnostics).

### Result objects

Successful calls populate MCP `structuredContent` with the same fields as the
[REST response objects](rest.md#response-objects):

- `TimelineResponse`, `SearchResponse`, `LiveWindowResponse`, `ZoomResponse`, `OperateResponse`
- `AnswerResponse`, `MemoryResponse`, `PageResponse`, `DeleteResponse`
- `CompactionResponse`, `RetentionResponse`

Successful result objects never serialize filesystem paths; error `subject` is the exception
described above.

## Errors and limits

### Validation and errors

Only the documented names and their exact top-level arguments are accepted. An unknown
tool or top-level argument returns `validation_error/unknown_field`; schema and SDK input failures return
`validation_error/input_invalid`. Unknown values are not echoed.

Failed tool calls set `isError` and their text content is exactly the same JSON envelope as
[REST](rest.md#error-envelope), with nothing before or after it. One `JSON.parse` of the text
succeeds for every failure, including `memory_not_found`, `model_error`, and `storage_error`:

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

Stable SDK codes are `sensemem_error`, `validation_error`, `memory_not_found`, `model_error`,
`model_output_truncated`, `storage_error`, and `index_unavailable`; unexpected failures use
`internal_error`. Reasons and retryability use the [shared vocabulary](rest.md#codes-and-reasons).

An explicit model refusal is `model_error/model_refused` with `retryable=false`; the provider's
refusal text is withheld. Temporary upstream failures use `provider_unavailable` with
`retryable=true`, while exhausted credits and spend/usage limits use permanent `quota_exhausted`.

Unlike unauthenticated REST, the MCP adapter retains `subject` for every SDK code to support owner
diagnostics. That is safe only for trusted clients; a network host must protect or redact the error
envelope at its outer boundary. Provider exceptions, credentials, and unexpected implementation
details are still never serialized.

### Operations without a tool

The remaining Python operations use the SDK, local CLI, or REST routes:

| Operation | Why, and what to call instead |
| --- | --- |
| `add_stream`, `add_many` | Call `remember` for each observation, or use SDK `add_stream`/`add_many`. |
| `ingest_chunk`, `flush_stream` | Use SDK `ingest_chunk`/`flush_stream` or REST `POST /v1/streams/chunk` and `POST /v1/streams/{stream_id}/flush`. |
| `settle`, `pending_captures` | Schedule deferred enrichment through the SDK, CLI, or REST `/v1/memories/settle`. |
| `upsert_entity`, `get_entity`, `list_entities`, `delete_entity` | Use the SDK, CLI `entities`, or REST `/v1/entities`. |
| `ask_stream` | Use `ask` for a completed answer or SDK/REST `/v1/ask/stream` for incremental delivery. |
| `reindex`, `optimize` | Run index maintenance through the SDK or local CLI in the owning process. |

`Memory.capabilities` has no tool either: it is a property rather than an operation, published
here as the server `instructions` and by REST in [`GET /healthz`](rest.md#endpoints).

### Input limits

Tool calls share the directory's 32 request slots with REST, before framework worker dispatch.
Overload returns the stable tool error envelope with `reason="capacity_exceeded"`,
`stage="admission"`, and `retryable=true`. Process-wide budgets apply across independent
directories; see [runtime limits](../operations.md#concurrency-and-overload). The serving host
must also bound HTTP connections and MCP sessions.

| Bound | MCP value |
| --- | --- |
| Content parts | 1 through 16 |
| One data-URL source string | 8,192 characters |
| One decoded `file_data` value | 8 MiB |
| Normalized text, including combined text parts | 65,536 characters |
| Search, answer, or page `limit` | 1 through 100 |
| `browse_timeline` `limit` | 1 through 1,000 |
| `zoom_in` `max_frames` | 1 through 64 |
| Serialized metadata | 262,144 UTF-8 bytes |
| `file_id` or `filename` | 255 characters |

MCP has no aggregate framing budget, but each inline media value is bounded before model or storage
work. Configured model backends may impose a smaller aggregate budget, including the
[OpenAI inline limits](python-adapters.md#openai-request-behavior).
