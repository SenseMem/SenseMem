# Command-line API

Operate memory from a shell or script. The `sensemem` command opens a local composition or calls an existing REST owner, returning one JSON document per invocation.

Jump to [invocation](#invoke-the-cli), [recipes](#bundled-recipes), [commands](#commands), [content and JSONL](#content-and-jsonl-input), [output](#output), [diagnostics](#doctor-and-explain), or [exit codes](#exit-codes).

## Surface

Each `sensemem` invocation runs one command in one process and emits one JSON result. Local commands dispatch to the corresponding `Memory` method (except `doctor`); remote commands forward to a running owner's `/v1` route. Benchmark commands belong to `sensemem-bench`, documented in [benchmarking](../benchmarking.md).

`read_asset`, `prepare_input`, and `call_tool` are Python SDK methods without CLI commands.

## Invoke the CLI

```text
sensemem [GLOBAL_OPTIONS] COMMAND [COMMAND_OPTIONS]
```

The console entry point calls `sensemem.cli.main(argv: Sequence[str] | None = None) -> int`. Choose exactly one composition per invocation:

```bash
sensemem --app my_application:build_memory search "where is the spare key"
sensemem --embedder openai add "The spare key is in the blue toolbox."
sensemem --url http://127.0.0.1:8000 list
```

Global options precede the command. Use `sensemem COMMAND --help` for command-specific flags.

| Option | Meaning |
| --- | --- |
| `--app MODULE:ATTR` | `Memory` instance or zero-argument callable returning one |
| `--embedder NAME` | Construct a bundled embedding recipe |
| `--url URL` | Address a running owner over `/v1` |
| `--data-dir PATH` | Local directory for `--embedder` (default `.sensemem`) |
| `--timeout SECONDS` | Positive finite remote timeout for `--url` (default `30`) |
| `--answerer NAME` | Generation recipe for `--embedder` |
| `--transcriber NAME` | Speech recipe for `--embedder` |
| `--vision NAME` | Visual description recipe for `--embedder` (omit to disable) |
| `--index-speech`, `--no-index-speech` | Enable or disable transcript indexing (default enabled) |
| `--minimum-relevance FLOAT` | Relevance floor (default `0.10`) |
| `--ambiguity-margin FLOAT` | Top-two gate when `limit=1` (default `0.01`) |
| `--decay-half-life-days FLOAT` | Optional positive recency half-life |
| `--explain` | Print resolved composition and execute no operation |
| `-q`, `--quiet` | Suppress the composition banner on stderr |
| `-V`, `--version` | Print the installed version |

`--data-dir`, backend options, and tuning options apply only to `--embedder`; `--timeout` applies only to `--url`. Use `--app MODULE:ATTR` for index quantization, face analysis, custom thresholds, custom backends, or retention policies. The product CLI uses the SDK's `strict` answer policy; use the Python SDK or REST `AnswerRequest` for `best_effort`. See [configuration](../configuration.md).

## Lifecycle and ownership

Local `--app` and `--embedder` commands open one `Memory`, perform one operation, and close it before exit. One physical `data_dir` allows only one live owner; when another process owns it, use `--url` or a different directory.

## Contract

### Bundled recipes

| Recipe | Allowed slot | Default identity |
| --- | --- | --- |
| `funasr` | `--transcriber` | Pinned FunASR model and component revisions |
| `openai` | `--embedder`, `--answerer`, `--transcriber`, `--vision` | `text-embedding-3-small`, `gpt-5-mini-2025-08-07`, `whisper-1` |

Use a model suffix with `openai`, such as `--answerer openai:gpt-5-mini-2025-08-07`:

```bash
sensemem --embedder openai --answerer openai --vision openai add @panel.png
```

### Commands

| Command | Operands and options | JSON result | `--url` |
| --- | --- | --- | --- |
| `add` | content; `--occurred-at`; `--occurred-end`; `--metadata`; `--memory-type`; `--context` | memory object | yes |
| `add-many` | optional JSONL source; `--memory-type` | `{"memories":[...]}` | no |
| `add-stream` | optional JSONL source; `--memory-type`; `--capture` | `{"memories":[...]}` | no |
| `capture` | same operands and options as `add` | memory object | yes |
| `settle` | optional `MEMORY_ID...`; `--limit`; `--max-attempts` | `{"settled":int}` | yes |
| `pending-captures` | optional `MEMORY_ID...`; `--limit` | `{"pending":[...]}` | no |
| `search` | content; `--explain`; `--limit`; `--memory-type`; `--reference-at`; `--scope`; `--occurred-from`; `--occurred-until` | `{"hits":[...],"trace":null}` | yes |
| `ask` | content; `--limit`; `--memory-type`; `--reference-at`; `--scope` | answer object | yes |
| `get` | `MEMORY_ID` | memory object | yes |
| `list` | `--limit`; `--cursor` | `{"items":[...],"next_cursor":...}` | yes |
| `delete` | `MEMORY_ID` | `{"deleted":bool}` | yes |
| `stats` | none | store counts, tier totals, and live stream counts | yes |
| `timeline` | `--start`; `--end`; `--level`; `--stream-id`; `--include-live`; `--limit` | `{"entries":[...]}` | yes |
| `search-events` | content; `--limit`; `--level`; `--occurred-from`; `--occurred-until`; `--stream-id`; `--include-live` | `{"hits":[...],"trace":null}` | yes |
| `live-window` | `--stream-id` | `{"snapshots":[...]}` | yes |
| `zoom` | `EVENT_ID`; `--start-ms`; `--end-ms`; `--resolution`; `--fps`; `--max-frames` | zoom result object | yes |
| `operate` | `--operation` (required JSON); repeatable `--evidence-id`; `--query` | operate outcome object | yes |
| `compact` | `--stream-id`; `--episode-gap-seconds`; `--min-atomic-per-episode` | compaction report | yes |
| `retention` | `--max-hot-bytes`; `--max-warm-bytes`; `--hot-ttl-seconds`; `--warm-ttl-seconds`; `--now` | retention report | yes |
| `entities` | subcommands: `list`, `get ENTITY_ID`, `upsert ENTITY_ID`, `delete ENTITY_ID` | entity list / object / delete result | yes |
| `ingest-chunk` | `--stream-id`; `--occurred-at`; `--occurred-end`; `--text`; `--media`; `--metadata` | `{"snapshot":...,"sealed":...}` | yes |
| `flush-stream` | `STREAM_ID` | `{"sealed":...}` | yes |
| `rebuild-index` / `reindex` | none | `{"memories":int}` | no |
| `optimize` | none | `{}` | no |
| `doctor` | none | composition and loader report | yes |

#### Defaults and options

Defaults match the SDK: `memory_type=semantic`; `search` and `search-events` `limit=10`; `ask` `limit=5`; `timeline` `limit=50`; `list`, `settle`, `pending-captures`, and `entities list` `limit=100`; `settle` `max-attempts=3`; `compact` `episode-gap-seconds=300.0` and `min-atomic-per-episode=2`; `zoom` `resolution=clip`, `fps=2.0`, and `max-frames=16`. Timestamps must be timezone-aware ISO 8601 values, and cursors are opaque.

### Content and JSONL input

Content commands (`add`, `capture`, `search`, `search-events`, `ask`) accept either:

- Positional atoms: bare values are text, `@PATH` is a local file, `@@TEXT` escapes a leading `@`, and `-` reads stdin.
- `--content-json VALUE`: a JSON string or REST-shaped content-parts array (`VALUE` is literal JSON, `@PATH`, or `-`).

Local `--content-json` also accepts `{"type":"input_file","path":"./media/panel.png"}`; `input_file.path` and `@PATH` are rejected under `--url` (send inline base64 media per [REST content input](rest.md#content-input)).

`--metadata`, `--context`, `--scope`, `--operation`, and `--state` accept literal JSON, `@PATH`, or `-`. `add-many` and `add-stream` read JSONL objects containing required `content` and optional `occurred_at`, `occurred_end`, `metadata`, and `context`:

```bash
sensemem --app my_application:build_memory add "The mug is on the table" \
  --context '{"basis":"observation","source_id":"camera-1:42","confidence":0.94}'

sensemem --app my_application:build_memory search "Where is the mug?" \
  --scope '{"near":{"frame_id":"home/map","anchor":"subject","x":2,"y":1},"radius_m":0.75}'
```

### Operations without a command

`ask_stream` is not a CLI command because each invocation returns one JSON document; use `ask` for completed answers or SDK `ask_stream()` / REST `POST /v1/ask/stream` for streaming.

### Output

On success, stdout receives one JSON document and a trailing newline matching the [REST response vocabulary](rest.md#response-objects), with UTC timestamps rendered with a trailing `Z`. Unless `--quiet` is passed, stderr prints the resolved composition JSON before execution. Runtime failures write one [shared error envelope](rest.md#error-envelope) to stderr and nothing to stdout.

### Doctor and explain

`--explain` prints the resolved composition without running the command. `doctor` reports installed versions and composition checks: `--embedder` exercises each recipe's loader probe and prints `capabilities` without opening storage; `--app` resolves the target without invoking factories; `--url` calls `GET /v1/health`.

## Errors and limits

### Exit codes

| Exit | `code` | Meaning |
| --- | --- | --- |
| 0 | — | Success |
| 1 | `internal_error` or unmapped code | Unexpected failure |
| 2 | — | Argparse syntax or type error |
| 3 | `validation_error` | Input rejected |
| 4 | `memory_not_found` | Memory does not exist |
| 6 | `model_error` | Inspect `reason` and `retryable` |
| 7 | `storage_error` | Storage or remote request failure |
| 8 | `index_unavailable` | Vector index unavailable |
| 9 | `storage_error/data_dir_in_use` | Another live process owns the directory; use `--url` |
| 10 | `configuration_error` | Composition or remote-capability failure |
| 11 | `model_output_truncated` | Generation hit its output limit |
| 130 | — | Interrupted |

### Operations without a remote route

Six local commands exit 10 with `unsupported_in_remote_mode` under `--url` because they have no `/v1` route:

- Batch and local stream ingestion: `add-many`, `add-stream`, `pending-captures`.
- Local index maintenance: `rebuild-index`, `reindex`, `optimize`.

### Input limits

Local mode applies Python bounds (128 content parts, 65,536 characters, 262,144 metadata bytes, 512 MiB per local asset, `add-many` up to 1,024 items, search/answer/page limits 1–100). Remote `--url` mode applies REST bounds (16 content parts, 8 MiB request body).
