"""The current SQLite schema (v26) and its structural validation for SenseMem 2.0."""

from __future__ import annotations

import sqlite3

from sensemem.infrastructure.local.store._codec import row_text
from sensemem.infrastructure.local.store.errors import UnsupportedSchemaError

SCHEMA_VERSION = 26


REQUIRED_TABLES = frozenset(
    {
        "memory_records",
        "memory_sources",
        "media_assets",
        "memory_assets",
        "embeddings",
        "embedding_text_selectors",
        "embedding_text_span_pieces",
        "search_index_queue",
        "capture_queue",
        "entities",
        "entity_exemplars",
        "speech_analyses",
        "speech_segments",
        "face_analyses",
        "face_observations",
        "visual_descriptions",
        "store_metadata",
    }
)


_TEXT_SELECTOR_SCHEMA = """
CREATE TABLE embedding_text_selectors (
    embedding_id TEXT NOT NULL REFERENCES embeddings (embedding_id) ON DELETE CASCADE,
    selector_position INTEGER NOT NULL CHECK (selector_position >= 0),
    parent_content_sha256 TEXT NOT NULL CHECK (
        length(parent_content_sha256) = 64
        AND parent_content_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    embedding_input_sha256 TEXT NOT NULL CHECK (
        length(embedding_input_sha256) = 64
        AND embedding_input_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    recipe_version TEXT NOT NULL CHECK (length(trim(recipe_version)) > 0),
    PRIMARY KEY (embedding_id, selector_position)
);

CREATE TABLE embedding_text_span_pieces (
    embedding_id TEXT NOT NULL,
    selector_position INTEGER NOT NULL,
    piece_position INTEGER NOT NULL CHECK (piece_position >= 0),
    role TEXT NOT NULL CHECK (role IN ('context', 'body')),
    start_codepoint INTEGER NOT NULL CHECK (start_codepoint >= 0),
    end_codepoint INTEGER NOT NULL CHECK (end_codepoint > start_codepoint),
    piece_sha256 TEXT NOT NULL CHECK (
        length(piece_sha256) = 64
        AND piece_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    PRIMARY KEY (embedding_id, selector_position, piece_position),
    FOREIGN KEY (embedding_id, selector_position)
      REFERENCES embedding_text_selectors (embedding_id, selector_position) ON DELETE CASCADE
);
"""


_ASSET_SCHEMA = """
CREATE TABLE media_assets (
    asset_id TEXT PRIMARY KEY,
    modality TEXT NOT NULL CHECK (modality IN ('image', 'video', 'audio')),
    mime_type TEXT NOT NULL CHECK (length(trim(mime_type)) > 0),
    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
    sha256 TEXT NOT NULL UNIQUE CHECK (
        length(sha256) = 64
        AND sha256 NOT GLOB '*[^0-9a-f]*'
        AND asset_id = sha256
    ),
    relative_path TEXT NOT NULL UNIQUE CHECK (length(trim(relative_path)) > 0),
    name TEXT,
    transcript TEXT,
    retention_tier TEXT NOT NULL DEFAULT 'hot' CHECK (retention_tier IN ('hot', 'warm', 'cold')),
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    keyframe_index_json TEXT,
    parent_asset_id TEXT REFERENCES media_assets (asset_id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    CHECK (name IS NULL OR length(trim(name)) > 0)
);

CREATE INDEX media_assets_tier_idx ON media_assets (retention_tier, created_at, asset_id);

CREATE TABLE memory_assets (
    memory_id TEXT NOT NULL REFERENCES memory_records (memory_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    asset_id TEXT NOT NULL REFERENCES media_assets (asset_id) ON DELETE RESTRICT,
    start_ms INTEGER CHECK (start_ms IS NULL OR start_ms >= 0),
    end_ms INTEGER CHECK (
        end_ms IS NULL OR (start_ms IS NOT NULL AND end_ms > start_ms)
    ),
    PRIMARY KEY (memory_id, position)
);

CREATE INDEX memory_assets_asset_idx ON memory_assets (asset_id);
"""


_INDEX_TRIGGERS = """
CREATE TRIGGER embeddings_queue_insert
AFTER INSERT ON embeddings
BEGIN
    INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
    VALUES (NEW.embedding_id, 'upsert', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));
END;

CREATE TRIGGER embeddings_queue_update
AFTER UPDATE ON embeddings
BEGIN
    INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
    VALUES (NEW.embedding_id, 'upsert', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));
END;

CREATE TRIGGER embeddings_queue_delete
AFTER DELETE ON embeddings
BEGIN
    INSERT INTO search_index_queue (embedding_id, action, enqueued_at)
    VALUES (OLD.embedding_id, 'delete', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));
END;
"""


_ENTITY_SCHEMA = """
CREATE TABLE entities (
    entity_id TEXT PRIMARY KEY CHECK (length(trim(entity_id)) > 0),
    label TEXT CHECK (label IS NULL OR length(trim(label)) > 0),
    state_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(state_json)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL CHECK (updated_at >= created_at)
);

CREATE TABLE entity_exemplars (
    entity_id TEXT NOT NULL REFERENCES entities (entity_id) ON DELETE CASCADE,
    modality TEXT NOT NULL CHECK (modality IN ('face', 'voice')),
    position INTEGER NOT NULL CHECK (position >= 0),
    model_id TEXT NOT NULL CHECK (length(trim(model_id)) > 0),
    space_id TEXT NOT NULL CHECK (length(trim(space_id)) > 0),
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    vector BLOB NOT NULL CHECK (length(vector) = dimension * 4),
    created_at TEXT NOT NULL,
    PRIMARY KEY (entity_id, modality, position)
);

CREATE INDEX entity_exemplars_space_idx
    ON entity_exemplars (modality, space_id, dimension, entity_id, position);

CREATE TABLE speech_analyses (
    asset_id TEXT PRIMARY KEY REFERENCES media_assets (asset_id) ON DELETE CASCADE,
    model_id TEXT NOT NULL CHECK (length(trim(model_id)) > 0),
    space_id TEXT NOT NULL CHECK (length(trim(space_id)) > 0),
    transcript TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE speech_segments (
    asset_id TEXT NOT NULL REFERENCES speech_analyses (asset_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    start_ms INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
    transcript TEXT NOT NULL CHECK (length(trim(transcript)) > 0),
    entity_id TEXT REFERENCES entities (entity_id) ON DELETE SET NULL,
    identity_score REAL CHECK (
        identity_score IS NULL OR (identity_score >= 0.0 AND identity_score <= 1.0)
    ),
    PRIMARY KEY (asset_id, position)
);

CREATE INDEX speech_segments_entity_idx ON speech_segments (entity_id);

CREATE TABLE face_analyses (
    asset_id TEXT PRIMARY KEY REFERENCES media_assets (asset_id) ON DELETE CASCADE,
    model_id TEXT NOT NULL CHECK (length(trim(model_id)) > 0),
    space_id TEXT NOT NULL CHECK (length(trim(space_id)) > 0),
    created_at TEXT NOT NULL
);

CREATE TABLE face_observations (
    asset_id TEXT NOT NULL REFERENCES face_analyses (asset_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    observed_at_ms INTEGER CHECK (observed_at_ms IS NULL OR observed_at_ms >= 0),
    box_x REAL NOT NULL CHECK (box_x >= 0.0 AND box_x <= 1.0),
    box_y REAL NOT NULL CHECK (box_y >= 0.0 AND box_y <= 1.0),
    box_width REAL NOT NULL CHECK (box_width > 0.0 AND box_x + box_width <= 1.0),
    box_height REAL NOT NULL CHECK (box_height > 0.0 AND box_y + box_height <= 1.0),
    entity_id TEXT REFERENCES entities (entity_id) ON DELETE SET NULL,
    identity_score REAL CHECK (
        identity_score IS NULL OR (identity_score >= 0.0 AND identity_score <= 1.0)
    ),
    PRIMARY KEY (asset_id, position)
);

CREATE INDEX face_observations_entity_idx ON face_observations (entity_id);
"""


_SCHEMA_CURRENT = f"""
BEGIN IMMEDIATE;

CREATE TABLE memory_records (
    memory_id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    parts_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(parts_json)),
    modality TEXT NOT NULL CHECK (modality IN ('text', 'image', 'video', 'audio', 'omni')),
    memory_type TEXT NOT NULL DEFAULT 'semantic'
        CHECK (memory_type IN ('semantic', 'episodic', 'procedural')),
    event_level TEXT NOT NULL DEFAULT 'raw'
        CHECK (event_level IN ('raw', 'atomic', 'episode', 'day', 'state')),
    stream_id TEXT CHECK (
        stream_id IS NULL OR (length(stream_id) > 0 AND stream_id = trim(stream_id))
    ),
    retention_tier TEXT NOT NULL DEFAULT 'hot'
        CHECK (retention_tier IN ('hot', 'warm', 'cold')),
    metadata_json TEXT NOT NULL,
    occurred_at TEXT,
    occurred_end TEXT CHECK (
        occurred_end IS NULL OR (occurred_at IS NOT NULL AND occurred_end > occurred_at)
    ),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL CHECK (updated_at >= created_at),
    place_id TEXT CHECK (
        place_id IS NULL OR (length(place_id) > 0 AND place_id = trim(place_id))
    ),
    forgotten_at TEXT
);

CREATE INDEX memory_records_created_idx
    ON memory_records (created_at DESC, memory_id DESC);
CREATE INDEX memory_records_timeline_idx
    ON memory_records (event_level, COALESCE(occurred_at, created_at), memory_id);
CREATE INDEX memory_records_stream_idx
    ON memory_records (stream_id, COALESCE(occurred_at, created_at), memory_id)
    WHERE stream_id IS NOT NULL;
CREATE INDEX memory_records_place_idx
    ON memory_records (place_id, memory_id)
    WHERE place_id IS NOT NULL;

CREATE TABLE memory_sources (
    memory_id TEXT NOT NULL REFERENCES memory_records (memory_id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES memory_records (memory_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (memory_id, source_id),
    CHECK (memory_id <> source_id)
);

CREATE INDEX memory_sources_source_idx ON memory_sources (source_id, memory_id);

CREATE TABLE embeddings (
    embedding_id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES memory_records (memory_id) ON DELETE CASCADE,
    object_part INTEGER NOT NULL DEFAULT 0 CHECK (object_part >= 0),
    model_id TEXT NOT NULL CHECK (length(trim(model_id)) > 0),
    space_id TEXT NOT NULL CHECK (length(trim(space_id)) > 0),
    task TEXT NOT NULL CHECK (length(trim(task)) > 0),
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    normalized INTEGER NOT NULL CHECK (normalized IN (0, 1)),
    vector BLOB NOT NULL CHECK (length(vector) = dimension * 4),
    created_at TEXT NOT NULL,
    UNIQUE (memory_id, object_part, model_id, task)
);

CREATE INDEX embeddings_memory_idx ON embeddings (memory_id);

{_TEXT_SELECTOR_SCHEMA}

{_ASSET_SCHEMA}
{_ENTITY_SCHEMA}

CREATE TABLE capture_queue (
    memory_id TEXT PRIMARY KEY REFERENCES memory_records (memory_id) ON DELETE CASCADE,
    enqueued_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    last_error TEXT CHECK (last_error IS NULL OR length(trim(last_error)) > 0)
);

CREATE TABLE store_metadata (
    key TEXT PRIMARY KEY CHECK (length(trim(key)) > 0),
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE search_index_queue (
    operation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    embedding_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('upsert', 'delete')),
    enqueued_at TEXT NOT NULL
);

{_INDEX_TRIGGERS}

CREATE TABLE visual_descriptions (
    asset_id TEXT NOT NULL REFERENCES media_assets (asset_id) ON DELETE CASCADE,
    space_id TEXT NOT NULL CHECK (length(trim(space_id)) > 0),
    model_id TEXT NOT NULL CHECK (length(trim(model_id)) > 0),
    description TEXT NOT NULL CHECK (length(trim(description)) > 0),
    created_at TEXT NOT NULL,
    PRIMARY KEY (asset_id, space_id)
);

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
