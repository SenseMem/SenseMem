# Streaming, compaction, and retention configuration

Configure live-window ring buffers, fast boundary detection, offline event compaction, and multi-resolution `HOT` -> `WARM` -> `COLD` tiered retention.

[Configuration](../configuration.md) covers construction and [memory management](../memory-management.md) explains how compaction and retention operate at runtime.

## Live window and stage-1 boundary settings

Configure live ring-buffer capacity and zero-LLM boundary triggers under `settings`:

```yaml
settings:
  live_max_chunks_per_stream: 128
  live_max_bytes_per_stream: 67108864
  live_max_streams: 16
  boundary_min_event_seconds: 5.0
  boundary_max_event_seconds: 60.0
  boundary_max_event_bytes: 16777216
```

- `live_max_chunks_per_stream` (default `128`) and `live_max_bytes_per_stream` (default `64 MiB`) bound buffered chunks per stream in `LiveWindow`.
- `live_max_streams` (default `16`) bounds concurrent active streams in the ring buffer.
- `boundary_min_event_seconds` (default `5.0`), `boundary_max_event_seconds` (default `60.0`), and `boundary_max_event_bytes` (default `16 MiB`) govern when `FastBoundaryDetector` seals an open window into a durable `ATOMIC` event.

Direct construction sets the same fields on `MemorySettings(...)`.

## Event compaction

Call `memory.compact_events()` on your schedule to roll uncompacted `ATOMIC` events into `EPISODE` summaries and `EPISODE` records into `DAY` summaries:

```python
report = memory.compact_events(
    stream_id="camera-1",
    episode_gap_seconds=300.0,
    min_atomic_per_episode=2,
)
```

When a `generation` backend is configured, `EventEngine` uses it to synthesize episode and day summaries; otherwise it joins child summaries deterministically. Compaction is idempotent and also exposed via `POST /v1/events/compact`, the `compact_events` MCP tool, and `sensemem compact`.

## Tiered retention policy

Retention thresholds live under `settings.retention`:

```yaml
settings:
  retention:
    max_hot_bytes: 536870912
    max_warm_bytes: 2147483648
    hot_ttl_seconds: 3600.0
    warm_ttl_seconds: 86400.0
```

| Field | Default | Effect when the host calls `apply_retention()` |
| --- | --- | --- |
| `max_hot_bytes` | `None` | Demotes oldest `HOT` events to `WARM` until `HOT` media bytes fit within budget |
| `max_warm_bytes` | `None` | Demotes oldest `WARM` events to `COLD` until `WARM` media bytes fit within budget |
| `hot_ttl_seconds` | `None` | Demotes `HOT` events older than this age in seconds to `WARM` |
| `warm_ttl_seconds` | `None` | Demotes `WARM` events older than this age in seconds to `COLD` |

Nothing runs automatically: the host calls `memory.apply_retention(policy, now=...)`, `POST /v1/retention/apply`, the `apply_retention` MCP tool, or `sensemem retention` on its own schedule. When media is reclaimed during `WARM` -> `COLD` demotion, `bytes_reclaimed` counts reclaimed bytes while searchable summaries and transcripts stay intact. Calling `zoom_in()` on a demoted event sets `degraded=True` alongside `retention_tier`.

Direct construction uses `MemorySettings(retention=RetentionPolicy(...))` or passes `RetentionPolicy(...)` directly to `memory.apply_retention(...)`.
