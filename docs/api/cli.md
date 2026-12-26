# Command-line API

Operate memory from a shell or script. The `sensemem` command opens a local composition or calls an existing REST owner, returning one JSON document per invocation.

Jump to [invocation](#invoke-the-cli), [commands](#commands), [content and JSONL](#content-and-jsonl-input), [output](#output), [diagnostics](#doctor-and-explain), or [exit codes](#exit-codes).

## Surface

Each `sensemem` invocation runs one command in one process and emits one JSON result. Local commands dispatch to the corresponding `Memory` method (except `doctor`); remote commands forward to a running owner's `/v1` route. Benchmark commands belong to `sensemem-bench`, documented in [benchmarking](../benchmarking.md).

`ask_stream`, `read_asset`, `register_plugin`, `register_read_policy`, `unregister_plugin`, `run_plugin`, `discover_mcp_plugins`, `attach_mcp_discovery`, `configure_channel_backpressure`, and `backpressure_stats` are Python SDK methods without CLI commands.

## Invoke the CLI

```text
sensemem [GLOBAL_OPTIONS] COMMAND [COMMAND_OPTIONS]
```

The console entry point calls `sensemem.cli.main(argv: Sequence[str] | None = None) -> int`. Choose exactly one composition per invocation (`--app`, `--config`, or `--url` — there is no default and no environment fallback):

```bash
sensemem --app my_application:build_memory search "where is the spare key"
sensemem --config @config.json add "The spare key is in the blue toolbox."
sensemem --url http://127.0.0.1:8000 list
```

Global options precede the command. Use `sensemem COMMAND --help` for command-specific flags.

| Option | Meaning |
| --- | --- |
| `--app MODULE:ATTR` | `Memory` instance or zero-argument callable returning one |
| `--config JSON` | `MemorySpec` JSON object, `@PATH`, or `-` (stdin) |
| `--url URL` | Address a running owner over `/v1` |
| `--data-dir PATH` | Local directory override for `--config` (default `.sensemem`) |
| `--timeout SECONDS` | Positive finite remote timeout for `--url` (default `30`) |
| `--minimum-relevance FLOAT` | Relevance floor override for `--config` (default `0.10`) |
| `--ambiguity-margin FLOAT` | Top-two gate when `limit=1` override for `--config` (default `0.01`) |
| `--decay-half-life-days FLOAT` | Optional positive recency half-life override for `--config` |
| `--explain` | Print resolved composition and execute no operation |
| `-q`, `--quiet` | Suppress the composition banner on stderr |
| `-V`, `--version` | Print the installed version |

`--data-dir` and tuning options (`--minimum-relevance`, `--ambiguity-margin`, `--decay-half-life-days`) apply only to `--config` compositions; `--timeout` applies only to `--url`. Use `--app MODULE:ATTR` when registering host Python `stream_plugins`, `read_policies`, or custom backends. See [configuration](../configuration.md).

## Lifecycle and ownership

Local `--app` and `--config` commands open one `Memory`, perform one operation, and close it before exit. One physical `data_dir` allows only one live owner; when another process owns it, use `--url` or a different directory.

## Contract

### Commands

#### Core memory and maintenance

| Command | Operands and options | JSON result | `--url` |
| --- | --- | --- | --- |
| `add` | content; `--occurred-at`; `--occurred-end`; `--metadata`; `--context`; `--defer`; `--memory-type` | memory object | yes |
| `add-many` | optional JSONL source (`@PATH` or `-`); `--defer`; `--memory-type` | `{"memories":[...]}` | yes |
| `search` | content; `--limit`; `--memory-type`; `--reference-at`; `--scope`; `--explain`; `--occurred-from`; `--occurred-until`; `--max-tier`; `--deadline-ms` | `{"hits":[...],"trace":null}` | yes |
| `ask` | content; `--limit`; `--memory-type`; `--reference-at`; `--scope`; `--answer-policy`; `--writeback`/`--no-writeback`; `--progressive-zoom`; `--max-tier`; `--deadline-ms` | answer object | yes |
| `get` | `MEMORY_ID` | memory object | yes |
| `list` | `--limit`; `--cursor` | `{"items":[...],"next_cursor":...}` | yes |
| `delete` | `MEMORY_ID` | `{"deleted":bool}` | yes |
| `stats` | none | microkernel counts across `EvidenceAxis`, `ClaimGraph`, `PluginRuntime`, and `Zvec` | yes |
| `reindex` | none | `{"memories":int}` | yes |
| `optimize` | none | `{"ok":true}` | yes |
| `doctor` | none | composition and loader report | yes |

#### EvidenceAxis and SalienceBudgetScheduler

| Command | Operands and options | JSON result | `--url` |
| --- | --- | --- | --- |
| `ingest-frame` | `--stream-id`; `--channel-id`; `--mono-ns`; `--wall-utc-ns`; `--media-type`; `--payload-base64` or `--samples-json`; `--mono-end-ns`; `--sample-count`; `--axis-count`; `--sample-rate-hz`; `--metadata`; `--auto-seal` / `--no-auto-seal` | `{"ok":true}` | yes |
| `flush-evidence` | `--stream-id`; `--before-mono-ns` | flush report | yes |
| `clocks` | none | `{"clocks":{...}}` | yes |
| `seal-span` | `--stream-id`; `--mono-start-ns`; `--mono-end-ns`; `--span-id`; `--initial-surprise`; `--run-plugins` | event span object | yes |
| `load-window` | `STREAM_ID`; `--mono-start-ns`; `--mono-end-ns`; repeatable `--channel` | `{"slices":{...}}` | yes |
| `zoom-span` | `SPAN_ID`; repeatable `--plugin-id` | `{"results":[...]}` | yes |
| `boost-salience` | `SPAN_ID`; `--delta`; repeatable `--related-span-id`; `--decay` | salience snapshot | yes |
| `apply-retention` | `--budget-bytes`; `--span-sizes` | retention outcome | yes |
| `step-backfill` | `--max-steps`; `--respect-budget`/`--no-respect-budget` | backfill report | yes |

#### ClaimGraph, recall, and PluginRuntime

| Command | Operands and options | JSON result | `--url` |
| --- | --- | --- | --- |
| `claims` | `--kind`; `--subject-id`; `--plugin-id`; `--status` (`active`, `contested`, `pending_confirmation`, `retracted`, `plugin_revoked`); `--span-id`; `--since-epoch` | `{"claims":[...]}` | yes |
| `claim-view` | `SUBJECT_ID` `PREDICATE` | `{"subject_id":...,"predicate":...,"value":...}` | yes |
| `counter-evidence` | `--source-id`; repeatable `--target-claim-id`; `--replacement-drafts`; `--reason` | revocation report | yes |
| `clusters` | none | `{"clusters":[...]}` | yes |
| `associative-recall` | `--text`; `--mono-from-ns`; `--mono-until-ns`; `--place`; `--trajectory-from`; `--trajectory-to`; `--activity`; repeatable `--co-present-entity`; repeatable `--entity-id`; `--limit`; `--max-tier`; `--deadline-ms`; `--include-history`; `--valid-at-ns` | `{"hits":[...]}` | yes |
| `search-context` | associative recall options + `--read-policy-id` | `{"hits":[...]}` | yes |
| `ask-context` | `QUESTION`; associative recall options + `--read-policy-id` | `{"abstained":bool,"answer":...,"hits":[...]}` | yes |
| `compile-context` | `QUERY`; `--accept`; `--max-tokens`; `--max-media-items`; `--limit`; `--ordering`; `--max-tier`; `--format` (`ir` or `cascade`) | compiled context IR or cascade prompt JSON | yes |
| `plugins` | none | `{"plugins":[...]}` | yes |
| `plugin-breaker` | `PLUGIN_ID` | `{"breaker":...}` | yes |
| `run-plugin-span` | `PLUGIN_ID` `SPAN_ID`; `--tier`; `--env-bucket` | plugin execution result | yes |
| `revoke-plugin` | `PLUGIN_ID`; `--plugin-version`; `--reason` | revocation report | yes |

#### Defaults and options

Defaults match the SDK: `memory_type=semantic`; `search`, `associative-recall`, and `search-context` `limit=10`; `ask` and `ask-context` `limit=5`; `list` `limit=100`; `ask` `answer_policy=strict`; `step-backfill` `max_steps=10` and `respect_budget=true`; `boost-salience` `decay=0.5`; `run-plugin-span` `tier=seal_time` and `env_bucket=default`; `revoke-plugin` `reason=plugin_unloaded`; `counter-evidence` `reason=counter_evidence`. Timestamps must be timezone-aware ISO 8601 values, and cursors are opaque. `--trajectory-from` and `--trajectory-to` must be passed together.

### Content and JSONL input

Content commands (`add`, `search`, and `ask`) accept either:

- Positional atoms: bare values are text, `@PATH` is a local file, `@@TEXT` escapes a leading `@`, and `-` reads stdin.
- `--content-json VALUE`: a JSON string or REST-shaped content-parts array (`VALUE` is literal JSON, `@PATH`, or `-`).

Local `--content-json` also accepts `{"type":"input_file","path":"./media/panel.png"}`; `input_file.path` and `@PATH` are rejected under `--url` (send inline base64 media per [REST content input](rest.md#content-input)). Pass `add --defer` to commit raw `EvidenceAxis` and `ClaimGraph` state without model inference (in `--url` mode, `add --defer` targets `POST /v1/memories/capture`).

`--metadata`, `--context`, `--scope`, `--samples-json`, `--span-sizes`, and `--replacement-drafts` accept literal JSON, `@PATH`, or `-`. `add-many` reads JSONL objects containing required `content` and optional `occurred_at`, `occurred_end`, `metadata`, and `context`:

```bash
sensemem --app my_application:build_memory add "The mug is on the table" \
  --context '{"basis":"observation","source_id":"camera-1:42","confidence":0.94}'

sensemem --app my_application:build_memory search "Where is the mug?" \
  --scope '{"near":{"frame_id":"home/map","anchor":"subject","x":2,"y":1},"radius_m":0.75}'
```

### Operations without a command

`ask_stream` is not a CLI command because each invocation returns one JSON document; use `ask` for completed answers or SDK `ask_stream()` / REST `POST /v1/ask/stream` for streaming. `append_claims`, `register_plugin`, `register_read_policy`, `unregister_plugin`, `run_plugin`, `discover_mcp_plugins`, `attach_mcp_discovery`, `configure_channel_backpressure`, `backpressure_stats`, `inspect_raw`, `query_bitemporal`, `scan_timeline`, and `read_asset` remain Python SDK operations.

### Output

On success, stdout receives one JSON document and a trailing newline matching the [REST response vocabulary](rest.md#response-objects), with UTC timestamps rendered with a trailing `Z`. Unless `--quiet` is passed, stderr prints the resolved composition JSON before execution with secret-like keys (`api_key`, `token`, `secret`, `password`, `authorization`) masked as `***`. Runtime failures write one [shared error envelope](rest.md#error-envelope) to stderr and nothing to stdout. `--url` must use `http://` or `https://` with a host.

### Doctor and explain

`--explain` prints the resolved composition without running the command. `doctor` reports installed versions and composition checks: `--config` validates `MemorySpec` and builds `MemoryComposition` to inspect `capabilities` without opening SQLite/Zvec; `--app` resolves the target without invoking factories; `--url` calls `GET /healthz`.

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

### Input limits

Local mode applies Python bounds (128 content parts, 65,536 characters, 262,144 metadata bytes, 512 MiB per local asset, `add-many` up to 1,024 items, search/answer/page limits 1–100). Remote `--url` mode applies REST bounds (16 content parts, 8 MiB request body).
