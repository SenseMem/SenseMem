# SenseMem documentation

Build agents that remember across sessions and streams through one streaming-native runtime. SenseMem connects durable multimodal memory, live ring buffers, dual-rate hierarchical events, multi-resolution retention, and progressive agentic recall.

## Start here

1. **[Quick start](quickstart.md):** install SenseMem, store a fact, and retrieve it.
2. **[Core concepts](concepts.md):** understand observations, live windows, hierarchical events, models, and a memory domain.
3. **[Configuration](configuration.md):** choose models and enable the capabilities you need.
4. **[Integrate](api/python-sdk.md):** connect your application through the SDK, REST, MCP, or CLI.

## Choose by task

| I want to… | Read |
| --- | --- |
| Track what changed across live calls and check the source | [Best practices](best-practices.md) |
| Replay timed audio/video, form events, and play recalled media | [Best practices notebook](../examples/best_practices.ipynb) |
| Browse timelines, search live and stored events, and zoom into media | [Memory operations](api/python-memory.md#progressive-recall) |
| Remember events, preferences, and time-bounded facts | [Memory types, time, and decay](memory-types-time-and-decay.md) |
| Compact events, apply tiered retention, or manage entity clusters | [Memory management](memory-management.md) |
| Capture live audio, vision, or interaction chunks | [Streaming and interaction memory](omni-streaming-and-interaction-memory.md) |
| Try a continuous webcam and voice conversation | [Local audio/video demo](live-demo.md) |
| Share progressive-recall tools between a pipeline and an agent | [Tools](api/python-tools.md) · [Agents](api/python-agents.md) · [Plugin factories](configuration/plugins.md) |
| Serve EmbeddingGemma 2 through vLLM | [Model server](deployment.md#embeddinggemma-2-model-server) · [Client configuration](configuration/models.md#embeddinggemma-2-through-vllm) |
| Add text or multimodal reranking | [Semantic reranking](configuration/models.md#semantic-reranking) |
| Evaluate my own setup on benchmarks | [Benchmarking](benchmarking.md) · [Evaluation template](examples/eval.example.yaml) |
| Deploy, back up, or recover memory | [Deployment](deployment.md) · [Operations](operations.md) |
| Diagnose an error or empty search | [Troubleshooting](troubleshooting.md) |

## Understand memory

- [Core concepts](concepts.md) — content, records, live windows, hierarchical events, model capabilities, and directory ownership.
- [Memory types, time, and decay](memory-types-time-and-decay.md) — cognitive roles, event time, validity windows, spatial scope, and ranking decay.
- [Memory management](memory-management.md) — dual-rate event compaction, Hot/Warm/Cold tiered retention, lightweight `EntityState` clusters, and physical deletion.
- [Streaming and interaction memory](omni-streaming-and-interaction-memory.md) — non-blocking `LiveWindow` chunk ingestion, stage-1 boundary detection, completed observations, and explicit update/final/cancel lifecycles.

## Configure and integrate

- [Configuration](configuration.md) — installation, model slots, composition, and resource ownership. Detailed references: [provider fields](configuration/providers.md), [model setup](configuration/models.md), [runtime settings](configuration/settings.md), and [streaming and retention](configuration/lifecycle.md).
- [Application plugin factories](configuration/plugins.md) — configure third-party backends, extension rules, and tools.
- [Computation plugins](api/python-policies.md) — replace query planning, candidate discovery, retrieval scoring, and ordered ingestion stages.
- [SDK reference](api/python-sdk.md) — construction, lifecycle, content, errors, and API navigation. Detailed references: [memory operations](api/python-memory.md), [async and streams](api/python-streams.md), [public values](api/python-values.md), [backend protocols](api/python-backends.md), and [bundled adapters](api/python-adapters.md).
- [Python tools](api/python-tools.md) — register typed computations and expose progressive recall tools.
- [Optional agents](api/python-agents.md) — choose a core model and compose tool calls with async context.
- [REST API](api/rest.md) — 22 routes under `/v1` and `/healthz`, request/response shapes, SSE, errors, and limits.
- [MCP tools](api/mcp.md) — thirteen tools, `write_operations` authority switch, schemas, and transport behavior.
- [Command line](api/cli.md) — local and remote operations, JSON input/output, diagnostics, and exit codes.

## Deploy and operate

- [Deployment](deployment.md) — embedded, REST, and MCP topologies and model-service placement.
- [Operations](operations.md) — lifecycle, capture backlog, backup, restore, index maintenance, and tiered retention.
- [Runtime limits](runtime-limits.md) — admission budgets, workers, cancellation, and sizing.
- [Observability](observability.md) — traces, stage timing, tokens, provenance, and diagnostics.
- [Troubleshooting](troubleshooting.md) — concrete actions for startup, retrieval, media, and model errors.
- [Security](../SECURITY.md) — private reporting, trust boundaries, data handling, and deployment controls.

## Evaluate quality

- [Benchmarking](benchmarking.md) — configure, run, interpret, and compare an evaluation.
- [Benchmark tasks](benchmarks/tasks.md) — workload selection, data requirements, and scoring protocols.
- [Evaluation reference](benchmarks/reference.md) — run controls, baseline arms, diagnostics, performance, resume, and exports.
- [Local measurements](benchmarks/local.md) — index storage and SDK concurrency.
- [Model quality gate](model-quality.md) — focused real-model checks and CI configuration.

## Understand and extend the runtime

- [Architecture](architecture.md) — 4-layer code layout, storage authority, write/retrieval paths, and concurrency.
- [Maintain prompts](prompts.md) — runtime components, official benchmark wording, and validation.

For development setup, documentation conventions, and quality gates, read [Contributing](../CONTRIBUTING.md).
