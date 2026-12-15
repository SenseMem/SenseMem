# Runtime limits

Bound producer concurrency and size the host using SenseMem's admission, worker, and input budgets. The tables below distinguish per-directory limits from process-wide budgets shared across directories.

For overload handling and sizing procedures, see [Operations](operations.md#concurrency-and-overload).

## Admission limits

Each physical `data_dir` owns its admission limits and worker leases. Process budgets are shared across directories. The fixed runtime bounds are:

| Resource | Limit |
| --- | --- |
| Active memory operations across SDK, REST, and MCP | 32 per directory; 128 per process |
| Operations that can invoke a model | 28 per directory and per process |
| Submitted asynchronous SDK calls | 32 per directory; 128 per process |
| Pinned answer-stream workers shared by `AsyncMemory` and REST | 8 per directory; 32 per process |
| SQLite connections, including borrowed and idle handles | 32 per directory; 128 per process |
| REST `/v1` requests and MCP tool calls sharing one directory | 32 per directory; 128 per process |
| Open local stores | 16 per process |
| Materialized input text and media retained by active operations | 512 MiB per operation and per process |
| Inputs in one SDK `add_many()` | 1,024 |

Admission is immediate: overload raises `StorageError(reason="capacity_exceeded", stage="admission")`, which is retryable. REST returns the shared 503 envelope with `Retry-After: 1`; MCP reports the same reason and retryability. Apply bounded backoff when retrying. `/healthz` remains outside request admission.

## Worker and cancellation behavior

Model work leaves four of a directory's operation slots available to lightweight reads. The process model budget also leaves room in shared SDK and framework worker pools; it does not guarantee progress through backend locks or unrelated host work. Local model adapters retain their inference safety locks.

REST reads a request body within 30 seconds total and allows at most 30 seconds for each response send. Body timeout returns the usual retryable 503 `timeout` envelope. A send timeout ends the response and returns request capacity. A terminal answer releases its pinned worker before network delivery. MCP tool admission runs before framework worker dispatch; HTTP connection and MCP session limits still belong to the serving host.

Parent asynchronous calls use a separate pool (`async_calls`) so they cannot occupy child model/index workers. Cancelling an asynchronous waiter retains capacity until its synchronous work actually stops. Stream workers remain pinned through queued cleanup and are reusable before the terminal result is delivered. Close an abandoned stream with `close()` or `aclose()`.

All pooled thread executors live in one process-wide module (`sensemem._executors`): 64 asynchronous parent threads (`async_calls`), 16 index threads (`index`), 8 speech threads (`speech`), 16 perception threads (`perception`), 8 seal threads (`seal`), 2 live-identity threads (`live_id`), 4 rate-limited boundary-probe threads (`boundary`), 16 shared model-work threads (`model_work`, running nested submissions inline to avoid self-deadlock), and at most 32 pinned stream threads (`streams`), created as needed and reused across directories (with FIFO `SerialLane` scheduling where ordering is required). Closing one directory waits for its own jobs without shutting down another directory's workers.

File-descriptor exhaustion is reported as `capacity_exceeded`, including during open, rather than as a missing search index. SQLite connection opens and native index allocations share one descriptor admission lock and preserve filesystem descriptor headroom (`128` FDs reserved) before allocating. SQLite retains at most 64 idle connections across the process; each directory's first four idle handles are protected from idle-budget eviction, and active requests can reclaim idle handles before reporting process overload.

## What the bounds cover

These bounds cover SenseMem-owned submissions, workers, stores, and SQLite handles. The byte budget charges UTF-8 text and media sizes before materialization and releases them on operation exit. Inputs whose own cumulative size exceeds 512 MiB raise `ValidationError`; contention for otherwise valid input raises retryable `capacity_exceeded`. This is not an RSS or GPU-memory ceiling. Caller-owned buffers and threads, framework bodies, decoded media, native model/Zvec allocations, backend request sizes, and provider quotas still need host sizing.

Choose producer concurrency from measurements within these bounds. Use the [local SDK load test](benchmarks/local.md#measure-local-sdk-concurrency) to measure throughput, tail latency, and overload rejections for a physical store before tuning its producers. Use backend timeouts and bound the host's own producers. At the HTTP server boundary, Uvicorn's [concurrency limit](https://uvicorn.dev/server-behavior/#resource-limits) can also reject excess requests based on open connections and in-flight tasks. Python's [executor documentation](https://docs.python.org/3/library/concurrent.futures.html) also describes nested-pool deadlocks and cancellation limits.
