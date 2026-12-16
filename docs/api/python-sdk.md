# Python SDK

Store observations, ingest dual-clock `StreamFrame` evidence, track provenanced claims, register `OmniPlugin` / `ReadPolicyPlugin` extensions, and recall across semantic, temporal, spatial, and entity axes through one SDK. Import public values from `sensemem`. Use `Memory` for synchronous calls and `AsyncMemory` (defined in `sensemem.async_memory` and re-exported from `sensemem`) for the same operations in an async application.

## Find an API

| Task | Reference |
| --- | --- |
| Construct, configure, or close an instance | [Construction](#construction), [lifecycle](#lifecycle-and-ownership) |
| Supply text/media or per-item metadata | [Content contract](#content-contract) |
| Write, search, ask, or manage records | [Memory operations](python-memory.md) |
| Ingest frames, query claims, or run plugins | [Microkernel and plugin operations](python-memory.md#microkernel-and-plugin-operations) |
| Look up returned fields, enums, or root exports | [Public values](python-values.md) |
| Understand the 4-primitive microkernel and runtime | [Architecture](../architecture.md) |
| Handle failures and input bounds | [Errors and limits](#errors-and-limits) |

## First use

Install the [local extra](../configuration.md#1-install-only-the-surfaces-you-use) for this example:

```python
from sensemem import Memory, SentenceTransformersEmbedder

with Memory(
    "./data/assistant",
    embedder=SentenceTransformersEmbedder(model_id="google/embeddinggemma-2"),
) as memory:
    record = memory.add("The spare key is in the blue toolbox.")
    hits = memory.search("Where is the spare key?").hits
```

For declarative files/providers, follow [Configuration](../configuration.md).

## Construction

```text
Memory(
    data_dir: str | Path = ".sensemem",
    *,
    embedder: EmbeddingBackend | None = None,
    answerer: GenerationBackend | None = None,
    transcriber: SpeechBackend | TranscriptionBackend | None = None,
    vision_describer: VisionDescriptionBackend | None = None,
    face_analyzer: FaceBackend | None = None,
    reranker: RerankingBackend | None = None,
    stream_plugins: tuple[OmniPlugin, ...] = (),
    read_policies: tuple[ReadPolicyPlugin, ...] = (),
    plugins: tuple[RuntimePlugin, ...] = (),
    settings: MemorySettings | None = None,
    tracer: opentelemetry.trace.Tracer | None = None,
) -> None

Memory.from_plugins(
    data_dir: str | Path = ".sensemem",
    *,
    plugins: MemoryPlugins,
    settings: MemorySettings | None = None,
    tracer: Tracer | None = None,
    close_plugins: bool = True,
) -> Memory

Memory.from_config(
    config: MemorySpec | Mapping[str, object],
    *,
    factories: Mapping[str, PluginFactory] | None = None,
    tracer: Tracer | None = None,
) -> Memory

build_memory_composition(
    spec: MemorySpec | Mapping[str, object],
    *,
    factories: Mapping[str, PluginFactory] | None = None,
) -> MemoryComposition
```

Every backend and plugin slot is optional (`embedder` is required only when computing dense vector embeddings or opening `ZvecIndex`). `stream_plugins`, `read_policies`, and `plugins` attach `OmniPlugin`, `ReadPolicyPlugin`, `EmbeddingPlugin`, and `GenerationPlugin` extensions at startup; additional plugins can also be registered dynamically after open. An omitted slot does not inherit another slot's capability. `MemorySettings` carries value-only policies; `tracer` is a separate dependency.

`MemoryPlugins` is a value bundle carrying the same backend slots and declarative `stream_plugins`, `read_policies`, and `plugins` sequences. Construction validates protocols and declarations before storage opens. `Memory.from_config` constructs bundled providers or host-registered factories (`AsyncMemory.from_config` returns a `Memory`-backed `AsyncMemory` with the same declarative shape). `build_memory_composition` validates the specification and constructs the adapters, returning a `MemoryComposition(data_dir, plugins, settings)` without opening storage. Construction may load models and allocate clients; close the composition unless its plugins have been transferred to an owner.

See [runtime settings](../configuration/settings.md) for defaults and [Architecture](../architecture.md) for the converged plugin runtime. Answer evidence budgets and grounding rules are defined with [ask](python-memory.md#answer-grounding).

## Lifecycle and ownership

One physical directory has one live owner. A second raises `StorageError(reason="data_dir_in_use")`. Use separate directories or send requests to the existing REST owner. Metadata provides no logical account/request isolation. An instance belongs to the process that opened it and cannot cross fork.

`Memory` owns supplied backends and plugin resources from construction, including failed construction, and closes each distinct resource once; an adapter may document separate ownership of a caller-supplied provider client. Use a context manager or close explicitly; repeated closes are harmless.

```text
close(*, timeout_seconds: float = 30.0) -> None
```

Timeout must be positive and finite. Expiration raises retryable `StorageError(reason="timeout", stage="close")` while cleanup continues with ownership retained. New work is rejected once closing begins. Another close waits for the same cleanup. Provider timeouts remain necessary for running synchronous calls.

## Content contract

```python
ContentAtom = str | pathlib.Path | Blob | AssetRef
ContentInput = ContentAtom | Sequence[ContentAtom]
```

| Input | Meaning |
| --- | --- |
| `str` | Text, including strings resembling paths or URLs |
| `Path` | Local regular media file; suffix determines media type |
| `Blob` | Nonempty bytes with any concrete `type/subtype` media type (REST `InputFile` still narrows to image/video/audio) and optional name |
| `AssetRef` | Existing media in the same directory, identified by lowercase 64-character SHA-256 |
| Ordered sequence | One composite record preserving text/media order |

SenseMem does not fetch remote URLs. Returned asset references include modality, media type, size, digest, name, and local path. Metadata must be JSON-compatible with nonempty string keys. Event timestamps are timezone-aware; end requires an earlier start. Roles are semantic/episodic/procedural. Stable IDs cover canonical ordered content, media, metadata, event bounds, role, and observation context. Repeating completed canonical input returns the existing record without duplicating storage; deferred records missing embeddings are embedded and indexed when re-added with `defer=False`.

## Errors and limits

All stable exceptions derive from `SenseMemError`:

| Exception | Code | Default reason |
| --- | --- | --- |
| `SenseMemError` | `sensemem_error` | `None` |
| `ValidationError` | `validation_error` | `input_invalid` |
| `MemoryNotFoundError` | `memory_not_found` | `memory_not_found` |
| `ModelError` | `model_error` | `None` |
| `ModelOutputTruncatedError` | `model_output_truncated` | `output_truncated` |
| `StorageError` | `storage_error` | `None` |
| `IndexUnavailableError` | `index_unavailable` | `None` |

Errors may carry reason, stage, and subject. Retryability comes only from the stable reason: `capacity_exceeded`, `connection_failed`, `data_dir_in_use`, `flush_failed`, `index_missing`, `provider_unavailable`, `rate_limited`, or `timeout`. It is never inferred from message text. Truncation is a model error; index unavailability is a storage error.

Provider refusals map to `model_refused` without exposing refusal text. Quota exhaustion requires operator action; `provider_unavailable` follows the SDK retry budget. `context_length_exceeded` is permanent provider context overflow; `payload_too_large` is a byte limit or HTTP 413, including non-JSON proxy responses. Neither silently trims selected evidence for a retry. Output truncation is separate. See [the shared error vocabulary](rest.md#codes-and-reasons).

| Input bound | Value |
| --- | --- |
| Ordered content parts | 128 |
| Normalized combined text | 65,536 characters |
| Serialized metadata per memory | 262,144 UTF-8 bytes |
| Local media asset | 512 MiB |
| Search/answer/list limit | 1–100 |
| Add-many inputs | 1,024 |

For the four-primitive microkernel (`EvidenceAxis`, `ClaimGraph`, `SalienceBudgetScheduler`, `PluginRuntime`) and the built-in `OmniPlugin` implementations (`FacePlugin`, `VoiceprintPlugin`, `ASRPlugin`, `OCRPlugin`, `GroundingPlugin`, `CrossModalIdentityPlugin`, `VisualSurprisePlugin`, and `MCPPluginAdapter`), see [python-memory](python-memory.md) and [architecture](../architecture.md).

These are local ceilings; backend and REST/MCP limits may be narrower. One operation/process shares a 512 MiB materialization budget. Oversized input is invalid; contention raises retryable `capacity_exceeded`. [Runtime limits](../runtime-limits.md) defines worker, store, and connection admission and cancellation.
