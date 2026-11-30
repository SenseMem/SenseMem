# Memory management

Keep memory bounded and organized as streams accumulate. SenseMem 2.0 manages memory through four explicit, host-scheduled mechanisms:

1. **Dual-rate hierarchical compaction (`compact_events`)** aggregates fine-grained `ATOMIC` events into `EPISODE` and `DAY` summaries.
2. **Multi-resolution tiered retention (`apply_retention`)** demotes aged or over-budget media across `HOT`, `WARM`, and `COLD` tiers while keeping summaries and transcripts searchable.
3. **Entity state management (`upsert_entity`, `get_entity`, `list_entities`, `delete_entity`)** tracks lightweight speaker or visual entity clusters and their mutable application state.
4. **Physical deletion (`delete`)** removes individual records and unreferenced assets from SQLite and Zvec.

## Compact hierarchical events

Continuous stream chunks ingested via `ingest_chunk()` seal into `ATOMIC` event records when stage-1 boundary detection triggers (or on `flush_stream()`). Call `compact_events()` on your schedule to roll uncompacted `ATOMIC` events into `EPISODE` records and `EPISODE` records into `DAY` summaries:

```python
report = memory.compact_events(
    stream_id="camera-1",
    episode_gap_seconds=300.0,
    min_atomic_per_episode=2,
)
print(
    report.episodes_created,
    report.days_created,
    report.atomic_compacted,
    report.episodes_compacted,
)
```

`compact_events()` is idempotent: already-compacted events are not re-compacted, and every created `EPISODE` or `DAY` record preserves `source_event_ids` pointing to its child events. When a `GenerationBackend` is configured, compaction uses it to synthesize summaries; otherwise it combines child summaries deterministically.

## Apply tiered retention

Configure default bounds under `MemorySettings.retention` (`RetentionPolicy`), or pass an explicit `RetentionPolicy` to `apply_retention()`:

```python
from sensemem import RetentionPolicy

report = memory.apply_retention(
    RetentionPolicy(
        max_hot_bytes=512 * 1024 * 1024,
        max_warm_bytes=2 * 1024 * 1024 * 1024,
        hot_ttl_seconds=3600.0,
        warm_ttl_seconds=86400.0,
    )
)
print(report.demoted_to_warm, report.demoted_to_cold, report.bytes_reclaimed)
```

- **`HOT` -> `WARM`:** records keep their primary searchable summaries and derived transcripts, while heavy high-resolution media budgets trigger demotion.
- **`WARM` -> `COLD`:** media assets beyond warm TTL or byte budgets are reclaimed (`bytes_reclaimed`), while text summaries remain indexed and searchable.
- **`zoom_in()` degradation:** zooming into a `WARM` or `COLD` event returns `degraded=True` with `retention_tier` indicating the current tier and any remaining transcript or metadata.

See [streaming and retention configuration](configuration/lifecycle.md#tiered-retention-policy) for declarative settings.

## Manage entity clusters

Store and update lightweight `EntityState` records for recurring speakers, people, or tracked objects:

```python
entity = memory.upsert_entity(
    "speaker-maya",
    label="Maya",
    state={"role": "owner", "preferred_room": "workshop"},
)
fetched = memory.get_entity("speaker-maya")
all_entities = memory.list_entities(limit=50)
```

`upsert_entity()` creates or updates the label and JSON-compatible `state` mapping. `delete_entity(entity_id)` removes the entity row and returns whether it existed.

## Delete a record

```python
removed = memory.delete(memory_id)
```

`delete()` physically removes the record, its embeddings, and any orphaned media assets no remaining record or active lease references, enqueuing Zvec deletion through the durable outbox. Repeated deletion returns `False`. Deletion is irreversible; backups and SQLite WAL files retain prior state until purged separately. See [memory operations](api/python-memory.md#delete).
