"""The current SQLite schema (v33) and its structural validation for SenseMem."""

from __future__ import annotations

import sqlite3

from sensemem.infrastructure.local.store._codec import row_text
from sensemem.infrastructure.local.store.errors import UnsupportedSchemaError

SCHEMA_VERSION = 33


REQUIRED_TABLES = frozenset(
    {
        "store_metadata",
        "evidence_blobs",
        "stream_blobs",
        "channels",
        "sensor_chunks",
        "event_spans",
        "span_blobs",
        "channel_rollups",
        "clock_offsets",
        "plugin_breakers",
        "claims",
        "claim_span_refs",
        "claim_edges",
        "claim_status_log",
        "claim_views",
        "claims_fts",
        "span_salience",
        "backfill_queue",
        "embeddings",
    }
)


_EVIDENCE_AXIS_SCHEMA = """
CREATE TABLE evidence_blobs (
    blob_id TEXT PRIMARY KEY,
    media_type TEXT NOT NULL CHECK (instr(media_type, '/') > 1),
    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
    sha256 TEXT NOT NULL UNIQUE CHECK (
        length(sha256) = 64
        AND sha256 NOT GLOB '*[^0-9a-f]*'
        AND blob_id = sha256
    ),
    relative_path TEXT NOT NULL UNIQUE CHECK (length(trim(relative_path)) > 0),
    retention_tier TEXT NOT NULL DEFAULT 'hot' CHECK (retention_tier IN ('hot', 'warm', 'cold')),
    parent_blob_id TEXT REFERENCES evidence_blobs (blob_id) ON DELETE SET NULL,
    created_at_ns INTEGER NOT NULL CHECK (created_at_ns >= 0)
);

CREATE TABLE channels (
    stream_id TEXT NOT NULL CHECK (length(trim(stream_id)) > 0),
    channel_id TEXT NOT NULL CHECK (length(trim(channel_id)) > 0),
    media_type TEXT NOT NULL CHECK (instr(media_type, '/') > 1),
    sample_rate_hz REAL CHECK (sample_rate_hz IS NULL OR sample_rate_hz > 0.0),
    axis_count INTEGER CHECK (axis_count IS NULL OR axis_count > 0),
    dtype TEXT,
    backpressure_policy TEXT NOT NULL DEFAULT 'drop_oldest'
        CHECK (backpressure_policy IN ('drop_oldest', 'drop_non_keyframe', 'spill_wal', 'reject')),
    PRIMARY KEY (stream_id, channel_id)
);

CREATE TABLE sensor_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    stream_id TEXT NOT NULL CHECK (length(trim(stream_id)) > 0),
    channel_id TEXT NOT NULL CHECK (length(trim(channel_id)) > 0),
    mono_start_ns INTEGER NOT NULL CHECK (mono_start_ns >= 0),
    mono_end_ns INTEGER NOT NULL CHECK (mono_end_ns >= mono_start_ns),
    wall_start_ns INTEGER NOT NULL CHECK (wall_start_ns >= 0),
    sample_count INTEGER NOT NULL CHECK (sample_count >= 1),
    late INTEGER NOT NULL DEFAULT 0 CHECK (late IN (0, 1)),
    payload_blob BLOB NOT NULL,
    wall_blob BLOB NOT NULL,
    FOREIGN KEY (stream_id, channel_id) REFERENCES channels (stream_id, channel_id)
);

CREATE INDEX sensor_chunks_mono_idx
    ON sensor_chunks (stream_id, channel_id, mono_start_ns, mono_end_ns);
CREATE INDEX sensor_chunks_stream_mono_idx
    ON sensor_chunks (stream_id, mono_end_ns, mono_start_ns);

CREATE TABLE event_spans (
    span_id TEXT PRIMARY KEY CHECK (length(trim(span_id)) > 0),
    stream_id TEXT NOT NULL CHECK (length(trim(stream_id)) > 0),
    mono_start_ns INTEGER NOT NULL CHECK (mono_start_ns >= 0),
    mono_end_ns INTEGER NOT NULL CHECK (mono_end_ns >= mono_start_ns),
    wall_start_ns INTEGER NOT NULL CHECK (wall_start_ns >= 0),
    wall_end_ns INTEGER NOT NULL CHECK (wall_end_ns >= 0),
    retention_tier TEXT NOT NULL DEFAULT 'hot' CHECK (retention_tier IN ('hot', 'warm', 'cold')),
    consolidated INTEGER NOT NULL DEFAULT 0 CHECK (consolidated IN (0, 1)),
    created_at_ns INTEGER NOT NULL CHECK (created_at_ns >= 0)
);

CREATE INDEX event_spans_mono_idx ON event_spans (stream_id, mono_start_ns, mono_end_ns);
CREATE INDEX event_spans_mono_start_idx ON event_spans (mono_start_ns, span_id);

CREATE TABLE stream_blobs (
    stream_id TEXT NOT NULL CHECK (length(trim(stream_id)) > 0),
    channel_id TEXT NOT NULL CHECK (length(trim(channel_id)) > 0),
    blob_id TEXT NOT NULL REFERENCES evidence_blobs (blob_id) ON DELETE RESTRICT,
    media_type TEXT NOT NULL CHECK (instr(media_type, '/') > 1),
    mono_start_ns INTEGER NOT NULL CHECK (mono_start_ns >= 0),
    mono_end_ns INTEGER NOT NULL CHECK (mono_end_ns >= mono_start_ns),
    wall_start_ns INTEGER NOT NULL DEFAULT 0 CHECK (wall_start_ns >= 0),
    wall_end_ns INTEGER NOT NULL DEFAULT 0 CHECK (wall_end_ns >= 0),
    PRIMARY KEY (stream_id, channel_id, mono_start_ns, blob_id)
);

CREATE INDEX stream_blobs_window_idx
    ON stream_blobs (stream_id, mono_start_ns, mono_end_ns);

CREATE TABLE span_blobs (
    span_id TEXT NOT NULL REFERENCES event_spans (span_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    blob_id TEXT NOT NULL REFERENCES evidence_blobs (blob_id) ON DELETE RESTRICT,
    channel_id TEXT NOT NULL DEFAULT '',
    mono_start_ns INTEGER NOT NULL CHECK (mono_start_ns >= 0),
    mono_end_ns INTEGER NOT NULL CHECK (mono_end_ns >= mono_start_ns),
    wall_start_ns INTEGER NOT NULL DEFAULT 0 CHECK (wall_start_ns >= 0),
    wall_end_ns INTEGER NOT NULL DEFAULT 0 CHECK (wall_end_ns >= 0),
    PRIMARY KEY (span_id, position)
);

CREATE TABLE channel_rollups (
    span_id TEXT NOT NULL REFERENCES event_spans (span_id) ON DELETE CASCADE,
    channel_id TEXT NOT NULL CHECK (length(trim(channel_id)) > 0),
    mean_json TEXT NOT NULL CHECK (json_valid(mean_json)),
    std_json TEXT NOT NULL CHECK (json_valid(std_json)),
    min_json TEXT NOT NULL CHECK (json_valid(min_json)),
    max_json TEXT NOT NULL CHECK (json_valid(max_json)),
    p95_json TEXT NOT NULL CHECK (json_valid(p95_json)),
    summary_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(summary_json)),
    PRIMARY KEY (span_id, channel_id)
);

CREATE TABLE clock_offsets (
    stream_id TEXT NOT NULL CHECK (length(trim(stream_id)) > 0),
    mono_ns INTEGER NOT NULL CHECK (mono_ns >= 0),
    offset_ns INTEGER NOT NULL,
    PRIMARY KEY (stream_id, mono_ns)
);

CREATE TABLE plugin_breakers (
    plugin_id TEXT PRIMARY KEY CHECK (length(trim(plugin_id)) > 0),
    state TEXT NOT NULL DEFAULT 'closed' CHECK (state IN ('closed', 'open', 'half_open')),
    consecutive_failures INTEGER NOT NULL DEFAULT 0 CHECK (consecutive_failures >= 0),
    opened_at_ns INTEGER,
    total_calls INTEGER NOT NULL DEFAULT 0 CHECK (total_calls >= 0),
    total_timeouts INTEGER NOT NULL DEFAULT 0 CHECK (total_timeouts >= 0),
    latency_ewma_ms REAL NOT NULL DEFAULT 0.0 CHECK (latency_ewma_ms >= 0.0)
);
"""


_CLAIM_GRAPH_AND_SCHEDULER_SCHEMA = """
CREATE TABLE claims (
    claim_id TEXT PRIMARY KEY CHECK (length(trim(claim_id)) > 0),
    kind TEXT NOT NULL CHECK (length(trim(kind)) > 0),
    subject_id TEXT NOT NULL CHECK (length(trim(subject_id)) > 0),
    predicate TEXT NOT NULL CHECK (length(trim(predicate)) > 0),
    object_json TEXT NOT NULL CHECK (json_valid(object_json)),
    plugin_id TEXT NOT NULL CHECK (length(trim(plugin_id)) > 0),
    plugin_version TEXT NOT NULL CHECK (length(trim(plugin_version)) > 0),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    evidence_refs TEXT NOT NULL CHECK (json_valid(evidence_refs)),
    event_time_ns INTEGER CHECK (event_time_ns IS NULL OR event_time_ns >= 0),
    valid_from_ns INTEGER NOT NULL CHECK (valid_from_ns >= 0),
    valid_until_ns INTEGER CHECK (valid_until_ns IS NULL OR valid_until_ns >= valid_from_ns),
    known_at_ns INTEGER NOT NULL CHECK (known_at_ns >= 0),
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (
            status IN ('active', 'contested', 'pending_confirmation', 'retracted', 'plugin_revoked')
        ),
    epoch INTEGER NOT NULL CHECK (epoch >= 1)
);

CREATE INDEX claims_plugin_idx ON claims (plugin_id, plugin_version, status);
CREATE INDEX claims_plugin_status_idx ON claims (plugin_id, status);
CREATE INDEX claims_key_idx ON claims (subject_id, predicate, status, valid_from_ns);
CREATE INDEX claims_subject_status_kind_idx ON claims (subject_id, status, kind);
CREATE INDEX claims_kind_valid_idx ON claims (kind, status, valid_from_ns, valid_until_ns);
CREATE INDEX claims_status_valid_idx ON claims (status, valid_from_ns, valid_until_ns);
CREATE INDEX claims_predicate_status_valid_idx ON claims (predicate, status, valid_from_ns, valid_until_ns);
CREATE INDEX claims_event_time_idx ON claims (event_time_ns);
CREATE INDEX claims_epoch_idx ON claims (epoch);

CREATE TABLE claim_span_refs (
    span_id TEXT NOT NULL CHECK (length(trim(span_id)) > 0),
    claim_id TEXT NOT NULL REFERENCES claims (claim_id) ON DELETE CASCADE,
    PRIMARY KEY (span_id, claim_id)
);

CREATE INDEX claim_span_refs_claim_idx ON claim_span_refs (claim_id);

CREATE TABLE claim_edges (
    parent_claim_id TEXT NOT NULL REFERENCES claims (claim_id),
    child_claim_id TEXT NOT NULL REFERENCES claims (claim_id),
    PRIMARY KEY (parent_claim_id, child_claim_id)
);

CREATE INDEX claim_edges_child_idx ON claim_edges (child_claim_id);

CREATE VIRTUAL TABLE claims_fts USING fts5(
    claim_id UNINDEXED,
    span_id UNINDEXED,
    subject_id,
    predicate,
    text,
    tokenize='unicode61'
);

CREATE TABLE claim_status_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL REFERENCES claims (claim_id),
    status TEXT NOT NULL CHECK (
        status IN ('active', 'contested', 'pending_confirmation', 'retracted', 'plugin_revoked')
    ),
    epoch INTEGER NOT NULL CHECK (epoch >= 1),
    reason TEXT NOT NULL
);

CREATE INDEX claim_status_log_epoch_idx ON claim_status_log (epoch);
CREATE INDEX claim_status_log_claim_idx ON claim_status_log (claim_id);

CREATE TABLE claim_views (
    subject_id TEXT NOT NULL,
    predicate TEXT NOT NULL,
    kind TEXT NOT NULL,
    value_json TEXT NOT NULL CHECK (json_valid(value_json)),
    winning_claim_id TEXT NOT NULL REFERENCES claims (claim_id),
    status TEXT NOT NULL CHECK (
        status IN ('active', 'contested', 'pending_confirmation', 'retracted', 'plugin_revoked')
    ),
    epoch INTEGER NOT NULL CHECK (epoch >= 1),
    PRIMARY KEY (subject_id, predicate)
);

CREATE INDEX claim_views_epoch_idx ON claim_views (epoch);
CREATE INDEX claim_views_status_idx ON claim_views (status, kind, predicate);

CREATE TABLE span_salience (
    span_id TEXT PRIMARY KEY CHECK (length(trim(span_id)) > 0),
    initial_surprise REAL NOT NULL DEFAULT 0.0,
    boost_score REAL NOT NULL DEFAULT 0.0,
    access_count INTEGER NOT NULL DEFAULT 0 CHECK (access_count >= 0),
    salience REAL NOT NULL DEFAULT 0.0,
    pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    updated_at_ns INTEGER NOT NULL CHECK (updated_at_ns >= 0)
);

CREATE TABLE backfill_queue (
    span_id TEXT NOT NULL CHECK (length(trim(span_id)) > 0),
    plugin_id TEXT NOT NULL CHECK (length(trim(plugin_id)) > 0),
    plugin_version TEXT NOT NULL CHECK (length(trim(plugin_version)) > 0),
    priority REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'done', 'failed')),
    enqueued_at_ns INTEGER NOT NULL CHECK (enqueued_at_ns >= 0),
    PRIMARY KEY (span_id, plugin_id, plugin_version)
);

CREATE INDEX backfill_queue_ready_idx
    ON backfill_queue (status, priority DESC, enqueued_at_ns);
CREATE INDEX backfill_queue_plugin_status_idx
    ON backfill_queue (plugin_id, status);
CREATE INDEX backfill_queue_span_status_idx
    ON backfill_queue (span_id, status);
"""


_SCHEMA_CURRENT = f"""
BEGIN IMMEDIATE;

CREATE TABLE store_metadata (
    key TEXT PRIMARY KEY CHECK (length(trim(key)) > 0),
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE embeddings (
    embedding_id TEXT PRIMARY KEY CHECK (length(trim(embedding_id)) > 0),
    span_id TEXT NOT NULL CHECK (length(trim(span_id)) > 0),
    model_id TEXT NOT NULL CHECK (length(trim(model_id)) > 0),
    space_id TEXT NOT NULL CHECK (length(trim(space_id)) > 0),
    task TEXT NOT NULL CHECK (length(trim(task)) > 0),
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    vector_blob BLOB NOT NULL CHECK (length(vector_blob) = dimension * 4),
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    memory_type TEXT NOT NULL DEFAULT 'semantic'
        CHECK (memory_type IN ('semantic', 'episodic', 'procedural')),
    occurred_at INTEGER,
    occurred_end INTEGER,
    place_id TEXT,
    entity_ids_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(entity_ids_json)),
    object_part INTEGER NOT NULL DEFAULT 0 CHECK (object_part >= 0),
    plugin_id TEXT,
    created_at_ns INTEGER NOT NULL
);

CREATE INDEX embeddings_span_idx ON embeddings (span_id);
CREATE INDEX embeddings_plugin_idx ON embeddings (plugin_id);

{_EVIDENCE_AXIS_SCHEMA}

{_CLAIM_GRAPH_AND_SCHEDULER_SCHEMA}

PRAGMA user_version = {SCHEMA_VERSION};
COMMIT;
"""


def user_version(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def table_names(connection: sqlite3.Connection) -> frozenset[str]:
    rows = connection.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
        """
    ).fetchall()
    return frozenset(row_text(row, "name") for row in rows)


def create_schema(
    connection: sqlite3.Connection,
    existing_tables: frozenset[str],
) -> None:
    if existing_tables:
        raise UnsupportedSchemaError("local data directory contains an unversioned SQLite schema")
    try:
        connection.executescript(_SCHEMA_CURRENT)
    except BaseException:
        if connection.in_transaction:
            connection.rollback()
        raise
