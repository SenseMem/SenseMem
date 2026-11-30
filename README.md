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
  <strong>Give your agents streaming-native multimodal memory—and progressive recall that scales.</strong>
</p>

<p align="center">
  SenseMem is a unified streaming-native memory layer for agents. It turns conversations, images, audio, and video into durable, searchable hierarchical events, then lets agents browse, search, zoom into original media, and answer from grounded evidence.
</p>

<p align="center">
  <strong>Stream continuously. Compact hierarchically. Recall progressively.</strong>
</p>

<p align="center">
  <a href="docs/quickstart.md">Quick start</a> ·
  <a href="docs/best-practices.md">Best practices</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/api/python-sdk.md">API reference</a> ·
  <a href="docs/benchmarking.md">Benchmarking</a>
</p>
<!-- markdownlint-enable MD033 -->

An assistant should remember where you left the spare key, observe live audio and video without blocking, and zoom back into the exact clip or frame when details matter. SenseMem gives you the building blocks for that continuity: preserve original observations across hot/warm/cold tiers, organize continuous streams into hierarchical events, retrieve by meaning and time, and deliver evidence your agent can verify.

![Multimodal observations become hierarchical events and evidence-backed task recall.](docs/assets/tech-report/memory-lifecycle.png)

## Why SenseMem

- **One memory for every modality.** Store ordered text, images, audio, and video together. Original media stays attached to its observation, so progressive recall can zoom back into the source clip, audio slice, or high-FPS frames.
- **Streaming-native live window and dual-rate events.** Append chunks to a zero-blocking `LiveWindow` ring buffer (`ingest_chunk`), seal atomic events with fast stage-1 boundary detection, and compact them offline into episodes and day summaries (`compact_events`).
- **Progressive agentic recall.** Browse coarse timelines (`browse_timeline`), search closed and live events together (`search_events`), inspect in-flight streams (`live_window`), extract on-demand media slices (`zoom_in`), run deterministic evidence operations (`operate`), or generate grounded answers (`ask`).
- **Recall by meaning, time, place, and entity.** Combine hybrid dense/lexical search with event intervals, valid/known time, symbolic `place_id`, metric spatial radius, semantic reranking, and lightweight `EntityState` clusters.
- **Multi-resolution tiered retention.** Manage storage budgets with `apply_retention()` across `HOT`, `WARM`, and `COLD` tiers, degrading `zoom_in` gracefully when high-resolution media ages out.
- **Own your data and model choices.** Run embedded with local storage and local or remote model backends. SQLite and `assets/` preserve authoritative state; the Zvec index rebuilds from stored embeddings without another embedding pass.

The SDK, REST, MCP, and CLI share one memory kernel. Start embedded, connect an agent through MCP, or serve HTTP clients from the same runtime.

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

## Watch audio/video become memory

Open the [best practices notebook](examples/best_practices.ipynb), configure its API key and model settings, and execute the cells from the beginning. Use the [repository environment](CONTRIBUTING.md#setup) with `ffmpeg` available. The replay, event formation, retrieval, and playback code runs directly in the notebook.

The bundled 52-second Sintel trailer includes **14 prepared, timestamped audio/video input windows**. Each window pairs an independently playable MP4 with sound and synchronized WAV audio. Three async tasks accept these windows, form searchable events, and query the growing memory concurrently. `append()` durably accepts a window; `process()` asks the model to group consecutive windows into complete events. Each event retains its source interval, summary, and original media.

After processing, the event table shows which input windows belong to each event. The notebook then combines semantic queries with `occurred_from` / `occurred_until` bounds:

```python
result = await async_memory.search(
    text,
    memory_type=MemoryCategory.EPISODIC,
    occurred_from=start,
    occurred_until=end,
    limit=10,
)
```

The notebook plays the matching original audio/video retrieved through `read_asset()`. Time filters return complete overlapping events, and the notebook also exercises an empty time window and an event's exclusive end boundary.

The [included media](examples/media/README.md) contains the Sintel trailer and a public speech recording. Sintel is an animated film: © copyright Blender Foundation | durian.blender.org, [CC BY 3.0](https://durian.blender.org/sharing/).

## From stored evidence to agent recall

Choose the retrieval and answering path your application needs:

| Operation | What your agent gets | Use it for |
| --- | --- | --- |
| `search(query)` / `search_events(query)` | Ranked memory hits and live-window matches with source assets | Retrieval, inspection, and downstream agent logic |
| `browse_timeline()` / `live_window()` | Coarse hierarchical anchors (`RAW`, `ATOMIC`, `EPISODE`, `DAY`, `STATE`) and active streams | Chronological navigation across persisted and live events |
| `zoom_in(event_id)` | On-demand clip, mono 16 kHz WAV audio, or high-FPS JPEG frames | Inspecting original high-fidelity media for a specific interval |
| `operate(operation)` | Deterministic witnessed source selection, counting, or arithmetic | Verifiable operations over hydrated evidence hits |
| `ask(question)` | An answer, evidence hits, and abstention state | Grounded question answering with a configured generation model |

All paths share the same authoritative SQLite hydration and visibility rules. Your application chooses the models, goals, prompts, and actions; SenseMem manages streaming capture, hierarchical events, tiered media, and grounded delivery.

## Built for real applications

**Personal assistants** retain preferences, commitments, and events across sessions. **Multimodal agents** connect conversations with photos, recordings, and continuous video via `LiveWindow`, `browse_timeline`, and `zoom_in`. **Device applications** stream observations from tools, cameras, glasses, or robots with GOP-aligned PyAV segmentation and tiered storage budgets.

Time-aware memory separates when an event happened (`occurred_at`/`occurred_end`), when an observation was valid (`valid_from`/`valid_until`), and when the system recorded it (`created_at`). Lightweight `EntityState` clusters let applications track speaker or visual entities and their mutable JSON state cleanly.

Deploy one owner per physical data directory. Share that owner through a transport when several clients need access. For a network deployment, configure authentication and TLS at the host boundary. See [core concepts](docs/concepts.md), [deployment](docs/deployment.md), and [security](SECURITY.md).

## Find your next step

| Goal | Guide |
| --- | --- |
| Store and retrieve your first memory | [Quick start](docs/quickstart.md) |
| Track what changed across live calls and check the source | [Best practices](docs/best-practices.md) |
| Run memory recipes and concurrent audio/video recall | [Best practices notebook](examples/best_practices.ipynb) |
| Understand the memory model | [Core concepts](docs/concepts.md) |
| Choose models and optional capabilities | [Configuration](docs/configuration.md) |
| Integrate an agent or application | [SDK](docs/api/python-sdk.md) · [REST](docs/api/rest.md) · [MCP](docs/api/mcp.md) · [CLI](docs/api/cli.md) |
| Compact events, retain media tiers, and manage entities | [Memory management](docs/memory-management.md) |
| Capture continuous input and use live-window recall | [Streaming and interaction memory](docs/omni-streaming-and-interaction-memory.md) |
| Try a live microphone and camera conversation | [Local audio/video demo](docs/live-demo.md) |
| Evaluate your own configuration | [Benchmarking](docs/benchmarking.md) |
| Operate and recover an instance | [Operations](docs/operations.md) · [Troubleshooting](docs/troubleshooting.md) |
| Understand or extend the kernel | [Architecture](docs/architecture.md) · [Application plugin factories](docs/configuration/plugins.md) |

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
