# SenseMem documentation

Build agents that remember across sessions and continuous multi-rate streams through one unified omni-modal context OS. SenseMem combines immutable dual-clock `EvidenceAxis` capture, a provenanced reversible `ClaimGraph`, salience-budgeted scheduling, a unified `PluginRuntime`, and a rebuildable `ZvecIndex` projection.

## Start here

1. **[Architecture](architecture.md):** four-primitive microkernel, `MemoryBridge`, unified `PluginRuntime`, and Schema v31.
2. **[Quick start](quickstart.md):** install SenseMem, store a fact, and retrieve it.
3. **[Configuration](configuration.md):** choose models and enable the capabilities you need.
4. **[Integrate](api/python-sdk.md):** connect your application through the SDK, REST, MCP, or CLI.

## Choose by task

| I want to… | Read |
| --- | --- |
| Understand the 4-primitive microkernel | [Architecture](architecture.md) |
| Capture dual-clock streams, run plugins, and query claims | [Memory operations](api/python-memory.md#microkernel-and-plugin-operations) |
| Serve EmbeddingGemma 2 through vLLM | [Model server](deployment.md#embeddinggemma-2-model-server) · [Client configuration](configuration/models.md#embeddinggemma-2-through-vllm) |
| Add text or multimodal reranking | [Semantic reranking](configuration/models.md#semantic-reranking) |
| Evaluate my own setup on benchmarks | [Benchmarking](benchmarking.md) · [Evaluation template](examples/eval.example.yaml) |
| Deploy, back up, or recover memory | [Deployment](deployment.md) · [Operations](operations.md) |
| Diagnose an error or empty search | [Troubleshooting](troubleshooting.md) |

## Configure and integrate

- [Configuration](configuration.md) — installation, model slots, composition, and resource ownership. Detailed references: [provider fields](configuration/providers.md), [model setup](configuration/models.md), and [runtime settings](configuration/settings.md).
- [SDK reference](api/python-sdk.md) — construction, lifecycle, content, errors, and API navigation. Detailed references: [memory operations](api/python-memory.md) and [public values](api/python-values.md).
- [REST API](api/rest.md) — routes under `/v1` plus `/healthz`, request/response shapes, SSE, errors, and limits.
- [MCP tools](api/mcp.md) — 19 MCP server tools, schemas, and transport behavior.
- [Command line](api/cli.md) — local (`--config`, `--app`) and remote (`--url`) operations, JSON input/output, diagnostics, and exit codes.

## Deploy and operate

- [Deployment](deployment.md) — embedded, REST, and MCP topologies and model-service placement.
- [Operations](operations.md) — lifecycle, backup, restore, index maintenance, and retention.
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

- [Architecture](architecture.md) — 4-primitive microkernel, unified `PluginManifest`, convergence status, and invariants.
- [Maintain prompts](prompts.md) — runtime components, official benchmark wording, and validation.

For development setup, documentation conventions, and quality gates, read [Contributing](../CONTRIBUTING.md).
