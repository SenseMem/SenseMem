"""SQLite source of truth for the local SenseMem runtime."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from sensemem.infrastructure.local.store._codec import datetime_text, row_text
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.claim_graph import ClaimGraphStore
from sensemem.infrastructure.local.store.embeddings import EmbeddingProjectionStore
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.infrastructure.local.store.evidence_axis import EvidenceAxisStore
from sensemem.infrastructure.local.store.rows import require_identifier
from sensemem.infrastructure.local.store.salience_scheduler import SalienceSchedulerStore

EMBEDDING_SPACES_METADATA_KEY = "embedding_spaces_json"


class LocalStore:
    """Own one data directory and expose its transactional storage surface by table family."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self._connections = Connections(self.data_dir)
        self.database_path = self._connections.database_path
        self.evidence_axis = EvidenceAxisStore(
            connections=self._connections,
            data_dir=self.data_dir,
        )
        self.claim_graph = ClaimGraphStore(connections=self._connections)
        self.salience = SalienceSchedulerStore(connections=self._connections)
        self.embeddings = EmbeddingProjectionStore(connections=self._connections)

    def __enter__(self) -> LocalStore:
        self._connections.require_open()
        return self

    def __exit__(self, *_error: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the pooled connections and the directory; repeated calls are harmless."""
        self._connections.close()

    def update_metadata(self, values: Mapping[str, str | None]) -> None:
        """Commit marker changes together; a value of None removes a marker."""
        for key in values:
            require_identifier(key, "metadata key")
        with self._connections.transaction() as connection:
            now = datetime_text(datetime.now(timezone.utc))
            for key, value in values.items():
                if value is None:
                    connection.execute("DELETE FROM store_metadata WHERE key = ?", (key,))
                    continue
                connection.execute(
                    """
                    INSERT INTO store_metadata (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT (key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, now),
                )

    def get_metadata(self, key: str) -> str | None:
        """Read one store-level identity or setting."""
        require_identifier(key, "metadata key")
        with self._connections.connection() as connection:
            row = connection.execute(
                "SELECT value FROM store_metadata WHERE key = ?",
                (key,),
            ).fetchone()
        return None if row is None else row_text(row, "value")

    def write_embedding_spaces(self, spaces: Sequence[tuple[str, int]]) -> None:
        """Persist multi-space `(space_id, dimension)` declarations in `store_metadata`."""
        validated: list[list[object]] = []
        seen: set[tuple[str, int]] = set()
        for space_id, dimension in spaces:
            require_identifier(space_id, "space_id")
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
                raise ValueError("embedding dimension must be a positive integer")
            pair = (space_id, dimension)
            if pair not in seen:
                seen.add(pair)
                validated.append([space_id, dimension])
        encoded = json.dumps(validated, ensure_ascii=False, separators=(",", ":"))
        self.update_metadata({EMBEDDING_SPACES_METADATA_KEY: encoded})

    def read_embedding_spaces(self) -> tuple[tuple[str, int], ...]:
        """Read multi-space `(space_id, dimension)` pairs, falling back to legacy keys."""
        raw = self.get_metadata(EMBEDDING_SPACES_METADATA_KEY)
        if raw is not None:
            try:
                decoded: object = json.loads(raw)
            except ValueError as error:
                raise StoredDataError("stored embedding_spaces_json is invalid JSON") from error
            if not isinstance(decoded, list):
                raise StoredDataError("stored embedding_spaces_json must be a JSON array")
            parsed: list[tuple[str, int]] = []
            for entry in decoded:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise StoredDataError(
                        "stored embedding_spaces_json entries must be [space_id, dimension] pairs"
                    )
                space_id, dimension = entry
                if (
                    not isinstance(space_id, str)
                    or not space_id
                    or space_id != space_id.strip()
                    or isinstance(dimension, bool)
                    or not isinstance(dimension, int)
                    or dimension <= 0
                ):
                    raise StoredDataError("stored embedding_spaces_json entry is invalid")
                parsed.append((space_id, dimension))
            return tuple(dict.fromkeys(parsed))

        legacy_space = self.get_metadata("embedding.space_id")
        legacy_dim = self.get_metadata("embedding.dimension")
        if legacy_space is None or legacy_dim is None:
            return ()
        try:
            dimension = int(legacy_dim)
        except ValueError as error:
            raise StoredDataError("stored embedding.dimension is invalid") from error
        if dimension <= 0:
            raise StoredDataError("stored embedding.dimension must be positive")
        return ((legacy_space, dimension),)
