<!-- markdownlint-disable MD033 -->
<h1 align="center">
  <img src="docs/assets/sensemem-banner.png" alt="SenseMem — Smarter. Stronger. Swifter. Omnimodal memory and context for AI agents." width="960">
</h1>

<p align="center">
  <a href="https://github.com/SenseMem/SenseMem/actions/workflows/ci.yml">
    <img src="https://github.com/SenseMem/SenseMem/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-3DA639.svg" alt="License: Apache 2.0">
  </a>
</p>

<p align="center">
  <strong>Give your agents streaming-native multimodal memory—and unified microkernel recall that scales.</strong>
</p>

<p align="center">
  SenseMem is a unified streaming-native context OS for agents. It preserves immutable multi-rate observations (`text`, `image`, `audio`, `video`, and open-MIME sensor frames) in `EvidenceAxis`, tracks provenanced beliefs in a reversible `ClaimGraph`, bounds compute and storage with `SalienceBudgetScheduler`, and unifies retrieval through `PluginRuntime` and `UnifiedRecall`.
</p>

<p align="center">
  <strong>Capture dual-clock evidence. Derive provenanced claims. Recall across every axis.</strong>
</p>

<p align="center">
  <a href="docs/quickstart.md">Quick start</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/api/python-sdk.md">API reference</a> ·
  <a href="docs/benchmarking.md">Benchmarking</a>
</p>
<!-- markdownlint-enable MD033 -->

An assistant should remember where you left the spare key, record dual-clock audio, video, and sensor streams into immutable `EventSpan` windows, and resolve conflicting evidence without losing raw media. SenseMem gives you the building blocks for that continuity: preserve raw evidence across `HOT` and `WARM` tiers, run isolated perception and read-policy plugins, retrieve across semantic, temporal, spatial, and entity axes, and deliver evidence your agent can verify.

![Multimodal observations become immutable evidence spans, provenanced claims, and grounded recall.](docs/assets/tech-report/memory-lifecycle.png)

## Why SenseMem

- **One memory for every modality.** Store ordered text, images, audio, and video together with `add()`, or ingest dual-clock open-MIME and packed `float32` sensor frames (`StreamFrame`) into `EvidenceAxis` (`ingest_frame`, `flush_evidence`, `seal_evidence_span`, `load_evidence_window`).
- **Provenanced, reversible belief graph.** `ClaimGraph` stores bitemporal claims, tracks `claim_views` and connected-component `entity_clusters`, indexes text with Unicode/CJK `claims_fts`, and supports local BFS rollback via `inject_counter_evidence()` and `revoke_plugin_claims()` without mutating raw evidence.
- **Unified plugin runtime and read policies.** Register `OmniPlugin` instances (`FacePlugin`, `VoiceprintPlugin`, `ASRPlugin`, `OCRPlugin`, `GroundingPlugin`, `DoAPlugin`, `AgenticIdentityPlugin`, `VisualSurprisePlugin`, and external `MCPPluginAdapter` tools) and `ReadPolicyPlugin` rankers under persisted circuit-breaker and `thread`/`process` isolation.
- **Unified multi-axis recall and grounded answering.** Combine dense `ZvecIndex` vectors, Unicode `claims_fts`, 4-axis spatiotemporal/entity `associative_recall()`, `search_context()`, `ask_context()`, lazy `zoom_evidence_span()`, and grounded `ask()` / `ask_stream()`.
- **Salience-budgeted backfill and retention.** Prioritize idle historical backfill (`step_backfill()`) under foreground preemption and enforce byte budgets (`apply_evidence_retention()`) across `HOT` and `WARM` tiers without erasing raw evidence bytes.
- **Own your data and model choices.** Run embedded with SQLite Schema v33 (19 tables in `state.sqlite3`) and `evidence_blobs/` CAS; `ZvecIndex` rebuilds from stored embeddings without another embedding pass.

The SDK, REST (`/v1`), MCP (19 tools), and CLI (`--config`, `--app`, `--url`) share one four-primitive microkernel. Start embedded, connect an agent through MCP, or serve HTTP clients from the same runtime.

## Get started

Install the local model integration:

```bash
pip install "sensemem[local]"
```

Store a fact and retrieve it—no database service or model API key required:

```python
from sensemem import Memory

with Memory.from_config(
    {
        "data_dir": "./data/my-agent",
        "embedding": {
            "provider": "sentence-transformers",
            "model": "google/embeddinggemma-2",
        },
    }
) as memory:
    memory.add("The spare key is in the blue toolbox.")
    hits = memory.search("Where is the spare key?", limit=3).hits
    print(hits[0].content)
```

```text
The spare key is in the blue toolbox.
```

The first run downloads the embedding model. Your memory persists in `data_dir`; run the example again to reopen it. Repeating the same input returns the existing record.

The [quick start](docs/quickstart.md) takes you through persistence, grounded answers, and multimodal input. To use a model endpoint, install `sensemem[openai]` and follow [configuration](docs/configuration.md). Use `uv add` in place of `pip install` in a uv project. Runtime requirements and the full extra catalog live in the [installation guide](docs/configuration.md#1-install-only-the-surfaces-you-use).

## From stored evidence to agent recall

Choose the retrieval and answering path your application needs:

| Operation | What your agent gets | Use it for |
| --- | --- | --- |
| `search(query)` | Ranked memory hits with source assets and optional `RetrievalTrace` | Hybrid dense/lexical/claim retrieval and downstream agent logic |
| `search_context(query)` / `associative_recall(query)` | Ranked `RecallHit` spans across semantic, temporal, spatial, and entity axes | 4-axis context recall with optional `ReadPolicyPlugin` ranking |
| `load_evidence_window(stream_id, ...)` / `zoom_evidence_span(span_id)` | Aligned `ChannelSlice` streams and `lazy_read_time` plugin derivations | Inspecting multi-rate sensor windows or running read-time zoom plugins |
| `query_claims(...)` / `claim_view(...)` / `entity_clusters()` | Active/contested `ClaimView` rows and resolved identity clusters | Inspecting provenanced beliefs and entity identity graphs |
| `ask(question)` / `ask_context(question)` | Grounded answer, evidence hits, and abstention state | Grounded question answering with strict evidence discipline |

All paths share the same authoritative SQLite hydration and visibility rules. Your application chooses the models, plugins, goals, and prompts; SenseMem manages dual-clock capture, provenanced claims, salience-budgeted retention, and grounded delivery.

## Built for real applications

**Personal assistants** retain preferences, commitments, and events across sessions. **Multimodal agents** connect conversations with photos, recordings, and continuous streams through `EvidenceAxis`, `ClaimGraph`, and `UnifiedRecall`. **Device applications** capture dual-clock open-MIME media and multi-rate telemetry (`StreamFrame`) with bounded `DeviceProfileConfig` policies (`glasses`, `mobile`, `edge_host`).

Time-aware memory separates when an event happened (`occurred_at`/`occurred_end`), when an observation was valid (`valid_from`/`valid_until` / `valid_from_ns`), and when the system recorded it (`created_at` / `known_at_ns`). Provenanced `ClaimGraph` views and connected-component `entity_clusters()` let applications track identities and reversible beliefs cleanly.

Deploy one owner per physical data directory. Share that owner through a transport when several clients need access. For a network deployment, configure authentication and TLS at the host boundary. See [architecture](docs/architecture.md), [deployment](docs/deployment.md), and [security](SECURITY.md).

## Find your next step

| Goal | Guide |
| --- | --- |
| Store and retrieve your first memory | [Quick start](docs/quickstart.md) |
| Understand the 4-primitive microkernel | [Architecture](docs/architecture.md) |
| Choose models and optional capabilities | [Configuration](docs/configuration.md) |
| Integrate an agent or application | [SDK](docs/api/python-sdk.md) · [REST](docs/api/rest.md) · [MCP](docs/api/mcp.md) · [CLI](docs/api/cli.md) |
| Evaluate your own configuration | [Benchmarking](docs/benchmarking.md) |
| Operate and recover an instance | [Operations](docs/operations.md) · [Troubleshooting](docs/troubleshooting.md) |

Browse the [documentation index](docs/README.md) for the complete learning and reference paths.

## Contribute

Help improve memory quality, integrations, examples, and documentation. [Contributing](CONTRIBUTING.md) covers development setup and validation. Participation follows the [Code of Conduct](CODE_OF_CONDUCT.md); report vulnerabilities through [Security](SECURITY.md).

## Cite SenseMem

If you use SenseMem in research or technical work, cite the version you evaluated:

```bibtex
@software{sensemem_2026,
  author  = {{SenseMem contributors}},
  title   = {SenseMem: A Unified Context and Memory Layer for Agents},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/SenseMem/SenseMem}
}
```

## Acknowledgements

SenseMem builds on SQLite, Zvec, PyAV, Pydantic, OpenTelemetry, and the model and transport projects listed in [configuration](docs/configuration.md). We thank their maintainers and research communities. Benchmark attributions are preserved in the [scorer notices](src/sensemem/benchmarks/_official/NOTICE.md).

## License

SenseMem-authored code and documentation use the [Apache License 2.0](LICENSE). Models, datasets, and vendored benchmark material retain their own terms.
