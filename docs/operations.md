# Operations

Keep memory available and recoverable with explicit lifecycle, backup, and index-maintenance procedures. Run these operations through the process that owns the data directory. [Deployment](deployment.md) covers topology; [troubleshooting](troubleshooting.md) covers errors.

| Task | Procedure |
| --- | --- |
| Start, stop, or check liveness | [Lifecycle](#start-and-stop), [health](#health) |
| Handle load or capacity errors | [Concurrency](#concurrency-and-overload), [capacity](#capacity) |
| Preserve or recover data | [Backup](#backup), [restore](#restore) |
| Repair derived search state | [Index maintenance](#index-maintenance-and-repair) |
| Change models or runtime | [Representation changes](#changing-the-runtime-or-stored-representations) |
| Inspect timing, usage, or quality | [Observability](observability.md), [model quality](model-quality.md) |

## Start and stop

Open one owner with the store's compatible embedding spaces and index configuration. Startup validates Schema v31 (`17` tables), opens or creates `zvec/`, and checks stored embedding space metadata.

Use a context manager or call `Memory.close()`. Close rejects new work, waits for active calls, flushes `EvidenceAxis` and closes `PluginRuntime`, releases resources, and releases `.sensemem.lock`. The lock file may remain on disk; its operating-system lock determines ownership.

`close(timeout_seconds=30.0)` bounds the full caller wait, including backend cleanup and flush. Timeout raises `StorageError(reason="timeout", stage="close")` while cleanup continues and retains ownership; call close again to wait for completion. Never delete `.sensemem.lock` to bypass ownership. Configure finite provider timeouts because running synchronous calls cannot be forcibly cancelled.

Before deployment changes, use [doctor](api/cli.md#doctor-and-explain) to check configuration and loaders without writing memory. Remote doctor checks REST liveness.

## Concurrency and overload

Fixed directory and process budgets bound operations, model work, async submissions, stream workers, SQLite connections, input materialization, and requests; see [runtime limits](runtime-limits.md).

Overload raises retryable `StorageError(reason="capacity_exceeded", stage="admission")`. REST returns 503 with `Retry-After: 1`; MCP preserves reason and retryability. Bound producers and retry with bounded backoff. Health checks stay outside admission.

Close abandoned streams; cancelling an async waiter retains capacity until synchronous work stops. Measure throughput, tail latency, and rejections with [the local SDK load test](benchmarks/local.md#measure-local-sdk-concurrency) before sizing producers.

## Health

```bash
curl --fail http://127.0.0.1:8000/healthz
```

The unauthenticated endpoint proves process liveness and reports configured capabilities narrowed to REST operations. It calls no model and performs no retrieval. Run end-to-end canaries in a separate directory.

## Backup

### Flush buffered evidence before a snapshot

Before copying files on a live owner that uses `ingest_frame()`, flush buffered frames to SQLite WAL with `flush_evidence()`:

```python
report = memory.flush_evidence()
print(report.sensor_chunks_committed, report.blobs_committed, report.durable_watermarks_ns)
```

For records added with `add(..., defer=True)`, re-add the canonical input with `defer=False` (or run `step_backfill()` for queued `OmniPlugin` span work) when your host schedules model inference.

### Stopped-owner copy

1. Close the owner and verify no process holds its directory lock.
2. Copy the complete directory, including any SQLite side files.
3. Record the SenseMem version and model/index configuration.
4. Restore the copy to a temporary path and verify known text and media records.
5. Restart the original owner.

`state.sqlite3` and `evidence_blobs/` are required. `zvec/` can be omitted if restore capacity permits rebuilding it. For online backups, use a SQLite-aware snapshot mechanism rather than copying a live database file alone.

## Restore

Restore into a new empty path while the target service is stopped:

1. Restore the complete snapshot, or `state.sqlite3` plus `evidence_blobs/` with `zvec/` absent.
2. Apply the service account's ownership and restrictive permissions.
3. Open one owner with the recorded runtime, embedding, and index configuration.
4. Verify `get`/`list` results, `claims` / `spans`, and representative text and media searches.
5. Route traffic only after verification.

When `zvec/` is absent, run `memory.reindex()` to rebuild `ZvecIndex` from authoritative SQLite `embeddings` without re-embedding historical content. Incompatible embedding spaces fail on open.

## Index maintenance and repair

Use the live owner for normal maintenance:

```python
count = memory.reindex()
memory.optimize()
print(f"reindexed {count} memories")
```

`reindex()` rebuilds `ZvecIndex` from SQLite FP32 vectors in `embeddings`, and `optimize()` flushes/optimizes `ZvecIndex` and checkpoints SQLite WAL. Neither repairs missing media nor converts an embedding space.

If Zvec cannot open or is corrupt:

1. Stop the owner and retain a tested backup.
2. Move only `zvec/` aside; keep `state.sqlite3` and `evidence_blobs/`.
3. Start one owner with its original configuration and run `memory.reindex()`.
4. Verify searches before removing the old index.

Never replace the index or move authoritative files while an owner is live. Do not delete RocksDB journal files with filename globs.

### Space and quantization

In-place optimization merges without replacing the collection; interrupted compaction cleans up on next open. Supported quantization modes are `none`, `fp16`, `int8` (unrotated), and `rabitq` (64–4095 dimensions). Changing quantization rebuilds Zvec from stored FP32 vectors without model calls, and quantized candidates receive exact local FP32 rescoring within the discovered pool.

Applications can configure Zvec process resources once before constructing `Memory`:

```python
import zvec

zvec.init(query_threads=4, optimize_threads=2, memory_limit_mb=2048)
```

## Capacity

Salience-aware evidence retention runs when the host calls `apply_evidence_retention(budget_bytes)`:

```python
outcome = memory.apply_evidence_retention(512 * 1024 * 1024)
print(outcome.kept_hot, outcome.demoted_warm, outcome.hot_bytes_after)
```

Demotion from `HOT` to `WARM` updates span retention metadata for consolidated spans under `SalienceBudgetScheduler` without erasing immutable `evidence_blobs/` bytes, while protecting unconsolidated spans in `deferred_unconsolidated`.

Monitor SQLite, `evidence_blobs/`, and `zvec/` disk usage, free inodes, headroom for a second index, file descriptors, operation and model latency, error codes, backfill queue depth, and tested recovery time.

## Changing the runtime or stored representations

1. Create and restore-test a backup.
2. Stop the owner.
3. Update code and configuration together.
4. Reopen with compatible embedding spaces or ingest observations into a fresh directory.
5. Verify records, media, claims, retrieval, and telemetry before routing traffic.

Startup validates store metadata and Schema v31 markers rather than migrating legacy schemas in place:

| Change | Required action |
| --- | --- |
| Embedding space or dimension | Ingest into a fresh directory |
| Index quantization | Reopen to rebuild Zvec from stored FP32 vectors |
| Missing Zvec | Reopen and run `reindex()` to rebuild from SQLite `embeddings` |
| Storage schema | Read with the matching runtime and ingest into a fresh directory |

Do not edit `state.sqlite3` schema metadata by hand. Run the [model quality gate](model-quality.md) for model or prompt changes and verify the deployed path with [observability](observability.md).
