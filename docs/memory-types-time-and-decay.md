# Memory types, time, and decay

Recall what happened, when it was true, and when it was recorded. SenseMem separates memory roles, hierarchical event levels, event time, validity windows, and ranking decay so your application can control each independently.

Choose a role when writing, attach known times, and apply strict filters when a task requires them. Decay adjusts ranking at query time. [Memory management](memory-management.md) covers event compaction, tiered retention, entities, and deletion.

## Choose a memory type

| Type | Use for |
| --- | --- |
| `MemoryCategory.SEMANTIC` | Facts and stable knowledge; the default |
| `MemoryCategory.EPISODIC` | Events and observations, usually with event time |
| `MemoryCategory.PROCEDURAL` | Instructions and routines, returned as evidence and never executed |

The caller chooses the role. Memory type participates in stable identity, so identical content with different types has different IDs.

The snippets below assume an open `memory`:

```python
from datetime import datetime, timezone

from sensemem import MemoryCategory

memory.add(
    "The deployment failed because the token expired.",
    memory_type=MemoryCategory.EPISODIC,
    occurred_at=datetime(2026, 8, 20, 9, tzinfo=timezone.utc),
)
memory.add(
    "Refresh the token, retry once, then escalate.",
    memory_type=MemoryCategory.PROCEDURAL,
)
episodes = memory.search(
    "What failed last week?",
    memory_type=MemoryCategory.EPISODIC,
    reference_at=datetime(2026, 8, 27, 12, tzinfo=timezone.utc),
).hits
```

Types and metadata provide no access control. Independent security domains need separate directories.

## Hierarchical event levels

Every `MemoryRecord`, `SearchHit`, and `TimelineEntry` carries an `EventLevel`:

| Level | Meaning |
| --- | --- |
| `EventLevel.RAW` | Direct `add()` or `capture()` observation (the default) |
| `EventLevel.ATOMIC` | Stage-1 sealed event produced by `ingest_chunk()` or `flush_stream()` |
| `EventLevel.EPISODE` | Offline compacted episode aggregating `ATOMIC` events |
| `EventLevel.DAY` | Offline compacted daily summary aggregating `EPISODE` events |
| `EventLevel.STATE` | Application or state-level event entry |

Use `browse_timeline(level=...)` and `search_events(level=...)` to navigate coarsely at `DAY` or `EPISODE` level before calling `zoom_in()` on specific `ATOMIC` or `RAW` intervals.

## Choose a time control

| Control | Meaning |
| --- | --- |
| `occurred_at` / `occurred_end` | When a captured event happened |
| `occurred_from` / `occurred_until` | Strict search overlap with event time |
| Temporal words in the query | Soft ranking preference relative to `reference_at` |
| `valid_from` / `valid_until` | World-validity interval on `ObservationContext`, filtered via `RetrievalScope(valid_at=...)` |
| `known_at` | Transaction-time filter via `RetrievalScope(known_at=...)` excluding records created after that instant |
| `decay_half_life_days` | Soft query-time recency decay; no content deletion |

### Event time and strict filters

Event times must be timezone-aware. `occurred_end` requires a start and is exclusive and later. `created_at` is storage time and does not substitute for missing event time.

`search(occurred_from=..., occurred_until=...)` and `search_events(...)` apply half-open event-overlap filters. Either bound may be omitted; two bounds require an increasing interval. Any bound excludes records without event time. An event ending at the lower bound or starting at the upper bound does not match. Instants are treated as one-microsecond intervals. Zvec filters candidates and SQLite rechecks them.

### Temporal phrases

Natural-language dates boost in-range records while retaining relevant global candidates, including those with missing event times. Use explicit bounds for strict exclusion.

The parser recognizes ISO dates/ranges; English month-years, Chinese year-months, years 1900–2199; today/yesterday/tomorrow and adjacent two-day phrases; last/this/next weeks, months, and years; and rolling `N`-day/week/month/year spans in English and Chinese. `N` can be a digit or English one–twelve. Bare past week/month/year works; vague phrases such as recent years do not. Rolling months/years use calendar shifts with the day clamped.

Pass a timezone-aware `reference_at` for reproducibility. Without it, an explicit `Today is <date>` can anchor the query; supported forms are ISO, Month D YYYY, Month, D YYYY, D Month YYYY, and the Dth of Month YYYY. Otherwise the current UTC time is used.

`ask()` appends the resolved clock after routing whenever the reader receives text, including transcribed speech. A duration question can therefore use the clock even if the retrieval parser found no temporal phrase. Inputs routed without text remain unchanged.

## Valid time and transaction time

Records store `occurred_at`/`occurred_end` for event time, `created_at` for storage recording time, and optional `valid_from`/`valid_until` from `ObservationContext`:

```python
from datetime import datetime, timezone

from sensemem import RetrievalScope

hits = memory.search(
    "What drink did Alex prefer?",
    scope=RetrievalScope(
        valid_at=datetime(2026, 8, 20, tzinfo=timezone.utc),
        known_at=datetime(2026, 8, 27, tzinfo=timezone.utc),
    ),
).hits
```

Both scopes select half-open intervals. Records created after `known_at` are excluded. Default search returns active visible records. `get` and `list` return stored records regardless of validity expiry.

### Expiring a memory without deleting it

```python
from datetime import datetime, timedelta, timezone

from sensemem import ObservationContext

now = datetime.now(timezone.utc)
memory.add(
    "The guest wifi password is swordfish.",
    context=ObservationContext(valid_from=now, valid_until=now + timedelta(days=1)),
)
```

`valid_until` requires a beginning and must be later; its end is exclusive. After expiry, default search/ask omit the record, while `get`/`list` and an in-window `valid_at` still reach it. Content, assets, and embeddings remain stored. Use physical deletion (`delete()`) for removal.

## Spatial scope

`ObservationContext(place_id="kitchen")` records a trimmed symbolic place. `RetrievalScope(place_id="kitchen")` requires indexed equality and excludes unlabelled records.

Metric scope uses `near=SpatialContext(...)` with `radius_m`; both must be supplied together. It compares only the same coordinate frame and anchor, with uncertainty expanding the conservative intersection. No coordinate transform is inferred. Symbolic and metric filters both apply when combined. See [the SDK search contract](api/python-memory.md#search).

## Decay

Decay is off by default. A positive `decay_half_life_days` in `MemorySettings` applies exponential query-time recency decay with a nonzero floor. Its anchor is the latest event end, event start, or creation timestamp. Public scores stay in `[0, 1]`; no record, media, embedding, or outbox row is rewritten.

## Choose a form of removal

| Mechanism | Effect | Reversible? |
| --- | --- | --- |
| Expiring validity | Omits a record outside its world interval | Historical `valid_at` scope can still read it |
| Ranking decay | Downranks older records at query time | Changes no stored content |
| Tiered retention (`apply_retention`) | Demotes aged/over-budget media from `HOT` -> `WARM` -> `COLD` | No; summaries and transcripts remain |
| `delete()` | Physically removes the record and orphaned media | No; backups/WAL need separate erasure policy |

See [physical deletion](api/python-memory.md#delete) and [tiered retention](memory-management.md#apply-tiered-retention) for exact behavior.
