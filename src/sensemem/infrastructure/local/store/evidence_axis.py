"""SQLite + CAS persistence for EvidenceAxis and PluginRuntime breaker state."""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import sqlite3
import tempfile
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from sensemem.infrastructure.local.store._codec import (
    optional_row_text,
    row_blob,
    row_float,
    row_int,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.plugin_abi import BreakerSnapshot, BreakerStatus, EventSpan, json_ready_value
from sensemem.types import RetentionTier


@dataclass(frozen=True, slots=True)
class StoredSensorChunk:
    """One persisted multi-sample sensor chunk row."""

    chunk_id: int
    stream_id: str
    channel_id: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    sample_count: int
    late: bool
    payload_blob: bytes
    wall_blob: bytes


@dataclass(frozen=True, slots=True)
class StoredEvidenceBlob:
    """One persisted open-MIME evidence blob row."""

    blob_id: str
    media_type: str
    size_bytes: int
    sha256: str
    relative_path: str
    retention_tier: RetentionTier
    parent_blob_id: str | None
    created_at_ns: int


@dataclass(frozen=True, slots=True)
class PendingSensorChunk:
    """Uncommitted packed sensor chunk ready for batch WAL commit."""

    stream_id: str
    channel_id: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    sample_count: int
    late: bool
    payload_blob: bytes
    wall_blob: bytes


@dataclass(frozen=True, slots=True)
class ChannelRollupRow:
    """Per-span per-channel statistical rollup."""

    span_id: str
    channel_id: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]
    p95: tuple[float, ...]
    summary: Mapping[str, object]

    def document(self) -> dict[str, object]:
        """Return a JSON-ready summary dictionary."""
        return {
            "mean": list(self.mean),
            "std": list(self.std),
            "min": list(self.minimum),
            "max": list(self.maximum),
            "p95": list(self.p95),
            "summary": json_ready_value(self.summary),
        }


@dataclass(frozen=True, slots=True)
class SpanBlobLink:
    """One blob reference attached to an EventSpan."""

    blob_id: str
    channel_id: str
    media_type: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int = 0
    wall_end_ns: int = 0
    span_id: str = ""


def _row_to_span_blob_link(row: sqlite3.Row) -> SpanBlobLink:
    cols = frozenset(row.keys())
    sb_wall_start = row_int(row, "sb_wall_start_ns") if "sb_wall_start_ns" in cols else 0
    sb_wall_end = row_int(row, "sb_wall_end_ns") if "sb_wall_end_ns" in cols else 0
    if sb_wall_start > 0 or sb_wall_end > 0:
        wall_start = sb_wall_start
        wall_end = max(sb_wall_start, sb_wall_end)
    else:
        created_ns = row_int(row, "created_at_ns")
        span_wall_start = row_int(row, "wall_start_ns")
        span_wall_end = row_int(row, "wall_end_ns")
        if span_wall_start <= created_ns <= span_wall_end:
            blob_wall = created_ns
        elif span_wall_end >= span_wall_start:
            blob_wall = max(span_wall_start, min(span_wall_end, created_ns))
        else:
            blob_wall = created_ns
        wall_start = blob_wall
        wall_end = blob_wall
    return SpanBlobLink(
        blob_id=row_text(row, "blob_id"),
        channel_id=row_text(row, "channel_id"),
        media_type=row_text(row, "media_type"),
        mono_start_ns=row_int(row, "mono_start_ns"),
        mono_end_ns=row_int(row, "mono_end_ns"),
        wall_start_ns=wall_start,
        wall_end_ns=wall_end,
        span_id=row_text(row, "span_id"),
    )


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _breaker_status(value: str) -> BreakerStatus:
    if value == "closed":
        return "closed"
    if value == "open":
        return "open"
    if value == "half_open":
        return "half_open"
    raise StoredDataError(f"invalid breaker state: {value}")


def _decode_float_list(raw: str) -> tuple[float, ...]:
    decoded: object = json.loads(raw)
    if not isinstance(decoded, list) or any(
        isinstance(item, bool) or not isinstance(item, int | float) for item in decoded
    ):
        raise StoredDataError("rollup float list is invalid")
    return tuple(float(item) for item in decoded)


def _decode_summary_map(raw: str) -> dict[str, object]:
    decoded: object = json.loads(raw)
    if not isinstance(decoded, dict):
        raise StoredDataError("rollup summary_json must be a JSON object")
    return dict(decoded)


class EvidenceAxisStore:
    """Transactional SQLite + CAS store for immutable multi-rate streaming evidence."""

    def __init__(self, *, connections: Connections, data_dir: Path) -> None:
        self._connections = connections
        self._data_dir = data_dir
        self._blobs_dir = data_dir / "evidence_blobs"
        self._staging_dir = data_dir / ".evidence-staging"
        self._blob_lock = threading.Lock()
        for directory in (self._blobs_dir, self._staging_dir):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if os.name != "nt":
                os.chmod(directory, 0o700)

    def ensure_channel(
        self,
        *,
        channel_id: str,
        stream_id: str,
        media_type: str,
        sample_rate_hz: float | None = None,
        axis_count: int | None = None,
        dtype: str | None = None,
        backpressure_policy: str = "drop_oldest",
    ) -> None:
        """Idempotently register a channel descriptor."""
        with self._connections.transaction() as connection:
            self._upsert_channel(
                connection,
                channel_id=channel_id,
                stream_id=stream_id,
                media_type=media_type,
                sample_rate_hz=sample_rate_hz,
                axis_count=axis_count,
                dtype=dtype,
                backpressure_policy=backpressure_policy,
            )

    def _upsert_channel(
        self,
        connection: sqlite3.Connection,
        *,
        channel_id: str,
        stream_id: str,
        media_type: str,
        sample_rate_hz: float | None,
        axis_count: int | None,
        dtype: str | None,
        backpressure_policy: str | None,
    ) -> None:
        policy_update = (
            "backpressure_policy = excluded.backpressure_policy"
            if backpressure_policy is not None
            else "backpressure_policy = channels.backpressure_policy"
        )
        effective_policy = "drop_oldest" if backpressure_policy is None else backpressure_policy
        connection.execute(
            f"""
            INSERT INTO channels (
                stream_id, channel_id, media_type, sample_rate_hz,
                axis_count, dtype, backpressure_policy
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (stream_id, channel_id) DO UPDATE SET
                media_type = excluded.media_type,
                sample_rate_hz = COALESCE(excluded.sample_rate_hz, channels.sample_rate_hz),
                axis_count = COALESCE(excluded.axis_count, channels.axis_count),
                dtype = COALESCE(excluded.dtype, channels.dtype),
                {policy_update}
            """,
            (
                stream_id,
                channel_id,
                media_type,
                sample_rate_hz,
                axis_count,
                dtype,
                effective_policy,
            ),
        )

    def load_channel_policies(self) -> dict[tuple[str, str], str]:
        """Return persisted `(stream_id, channel_id) -> backpressure_policy` mappings."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                "SELECT stream_id, channel_id, backpressure_policy FROM channels"
            ).fetchall()
        return {
            (row_text(row, "stream_id"), row_text(row, "channel_id")): row_text(
                row, "backpressure_policy"
            )
            for row in rows
        }

    def update_channel_backpressure(self, stream_id: str, channel_id: str, policy: str) -> None:
        """Persist an updated backpressure_policy for an existing channel row."""
        with self._connections.transaction() as connection:
            connection.execute(
                """
                UPDATE channels
                SET backpressure_policy = ?
                WHERE stream_id = ? AND channel_id = ?
                """,
                (policy, stream_id, channel_id),
            )

    def _materialize_cas_file(
        self, payload: bytes, *, fsync_file: bool = True, fsync_dir: bool = True
    ) -> tuple[str, str, Path | None]:
        digest = hashlib.sha256(payload).hexdigest()
        relative_path = f"evidence_blobs/{digest[:2]}/{digest}"
        destination = self._data_dir / relative_path
        if destination.exists():
            return digest, relative_path, None
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._blob_lock:
            if destination.exists():
                return digest, relative_path, None
            fd, temp_name = tempfile.mkstemp(
                prefix="evblob-", suffix=".part", dir=self._staging_dir
            )
            temp_path = Path(temp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    if fsync_file:
                        os.fsync(handle.fileno())
                if os.name != "nt":
                    os.chmod(temp_path, 0o600)
                os.replace(temp_path, destination)
                if fsync_dir:
                    _fsync_directory(destination.parent)
            finally:
                with suppress(FileNotFoundError):
                    temp_path.unlink()
        return digest, relative_path, None if fsync_dir else destination.parent

    def store_blob(
        self,
        payload: bytes,
        *,
        media_type: str,
        created_at_ns: int,
        retention_tier: RetentionTier = RetentionTier.HOT,
        parent_blob_id: str | None = None,
    ) -> StoredEvidenceBlob:
        """Persist raw bytes in CAS and index in evidence_blobs."""
        digest, relative_path, _ = self._materialize_cas_file(payload, fsync_dir=True)
        size_bytes = len(payload)
        with self._connections.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO evidence_blobs (
                    blob_id, media_type, size_bytes, sha256, relative_path,
                    retention_tier, parent_blob_id, created_at_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    digest,
                    media_type,
                    size_bytes,
                    digest,
                    relative_path,
                    retention_tier.value,
                    parent_blob_id,
                    created_at_ns,
                ),
            )
            row = connection.execute(
                """
                SELECT blob_id, media_type, size_bytes, sha256, relative_path,
                       retention_tier, parent_blob_id, created_at_ns
                FROM evidence_blobs WHERE blob_id = ?
                """,
                (digest,),
            ).fetchone()
        if row is None:
            raise StoredDataError(f"failed to persist evidence blob {digest}")
        return StoredEvidenceBlob(
            blob_id=row_text(row, "blob_id"),
            media_type=row_text(row, "media_type"),
            size_bytes=row_int(row, "size_bytes"),
            sha256=row_text(row, "sha256"),
            relative_path=row_text(row, "relative_path"),
            retention_tier=RetentionTier(row_text(row, "retention_tier")),
            parent_blob_id=optional_row_text(row, "parent_blob_id"),
            created_at_ns=row_int(row, "created_at_ns"),
        )

    def store_blob_batch(
        self,
        items: Sequence[tuple[bytes, str, int]],
        *,
        channels_meta: Mapping[
            tuple[str, str], tuple[str, float | None, int | None, str | None, str]
        ]
        | None = None,
        retention_tier: RetentionTier = RetentionTier.HOT,
    ) -> tuple[str, ...]:
        """Persist a batch of `(payload, media_type, created_at_ns)` blobs in one transaction."""
        if not items:
            return ()
        dirty_dirs: set[Path] = set()
        rows: list[tuple[str, str, int, str, str, str, None, int]] = []
        blob_ids: list[str] = []
        for payload, media_type, created_at_ns in items:
            digest, relative_path, parent_dir = self._materialize_cas_file(
                payload, fsync_file=True, fsync_dir=False
            )
            if parent_dir is not None:
                dirty_dirs.add(parent_dir)
            rows.append(
                (
                    digest,
                    media_type,
                    len(payload),
                    digest,
                    relative_path,
                    retention_tier.value,
                    None,
                    created_at_ns,
                )
            )
            blob_ids.append(digest)
        for parent_dir in dirty_dirs:
            _fsync_directory(parent_dir)
        with self._connections.transaction() as connection:
            if channels_meta:
                for (stream_id, channel_id), (
                    mtype,
                    rate,
                    axes,
                    dtype,
                    policy,
                ) in channels_meta.items():
                    self._upsert_channel(
                        connection,
                        channel_id=channel_id,
                        stream_id=stream_id,
                        media_type=mtype,
                        sample_rate_hz=rate,
                        axis_count=axes,
                        dtype=dtype,
                        backpressure_policy=policy,
                    )
            connection.executemany(
                """
                INSERT OR IGNORE INTO evidence_blobs (
                    blob_id, media_type, size_bytes, sha256, relative_path,
                    retention_tier, parent_blob_id, created_at_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return tuple(blob_ids)

    def blob_path(self, blob_id: str) -> Path | None:
        """Return the resolved filesystem path for an immutable evidence blob, if present."""
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                "SELECT relative_path FROM evidence_blobs WHERE blob_id = ?",
                (blob_id,),
            ).fetchone()
        if row is None:
            return None
        return self._data_dir / row_text(row, "relative_path")

    def record_stream_blobs(
        self,
        rows: Sequence[tuple[str, str, str, str, int, int, int, int]],
    ) -> None:
        """Persist durable unsealed stream_blobs associations across restarts and overlapping spans."""
        if not rows:
            return
        with self._connections.transaction() as connection:
            connection.executemany(
                """
                INSERT OR IGNORE INTO stream_blobs (
                    stream_id, channel_id, blob_id, media_type,
                    mono_start_ns, mono_end_ns, wall_start_ns, wall_end_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def load_stream_blobs(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
    ) -> tuple[tuple[str, str, str, int, int, int, int], ...]:
        """Return `(blob_id, channel_id, media_type, mono_s, mono_e, wall_s, wall_e)` for a window."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT blob_id, channel_id, media_type,
                       mono_start_ns, mono_end_ns, wall_start_ns, wall_end_ns
                FROM stream_blobs
                WHERE stream_id = ? AND mono_end_ns >= ? AND mono_start_ns <= ?
                ORDER BY mono_start_ns ASC, mono_end_ns ASC, channel_id ASC
                """,
                (stream_id, mono_start_ns, mono_end_ns),
            ).fetchall()
        return tuple(
            (
                row_text(row, "blob_id"),
                row_text(row, "channel_id"),
                row_text(row, "media_type"),
                row_int(row, "mono_start_ns"),
                row_int(row, "mono_end_ns"),
                row_int(row, "wall_start_ns"),
                row_int(row, "wall_end_ns"),
            )
            for row in rows
        )

    def read_blob_bytes(self, blob_id: str) -> bytes:
        """Read immutable CAS bytes for one evidence blob."""
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                "SELECT relative_path FROM evidence_blobs WHERE blob_id = ?",
                (blob_id,),
            ).fetchone()
        if row is None:
            raise StoredDataError(f"evidence blob not found: {blob_id}")
        path = self._data_dir / row_text(row, "relative_path")
        return path.read_bytes()

    def _materialize_chunk_blobs(
        self,
        chunks: Sequence[PendingSensorChunk],
        channels_meta: Mapping[
            tuple[str, str],
            tuple[str, float | None, int | None, str | None]
            | tuple[str, float | None, int | None, str | None, str],
        ]
        | None,
    ) -> list[tuple[str, str, int, str, str, str, None, int]]:
        dirty_dirs: set[Path] = set()
        blob_rows: list[tuple[str, str, int, str, str, str, None, int]] = []
        for item in chunks:
            if not item.payload_blob:
                continue
            digest, relative_path, parent_dir = self._materialize_cas_file(
                item.payload_blob, fsync_file=False, fsync_dir=False
            )
            if parent_dir is not None:
                dirty_dirs.add(parent_dir)
            meta = channels_meta.get((item.stream_id, item.channel_id)) if channels_meta else None
            media_type = meta[0] if meta is not None else "application/octet-stream"
            blob_rows.append(
                (
                    digest,
                    media_type,
                    len(item.payload_blob),
                    digest,
                    relative_path,
                    RetentionTier.HOT.value,
                    None,
                    item.wall_start_ns,
                )
            )
        for parent_dir in dirty_dirs:
            _fsync_directory(parent_dir)
        return blob_rows

    def append_sensor_chunks_batch(
        self,
        chunks: Sequence[PendingSensorChunk],
        *,
        channels_meta: Mapping[
            tuple[str, str],
            tuple[str, float | None, int | None, str | None]
            | tuple[str, float | None, int | None, str | None, str],
        ]
        | None = None,
    ) -> tuple[int, ...]:
        """Commit packed sensor chunks in one WAL transaction and return chunk IDs."""
        if not chunks:
            return ()
        with self._connections.transaction() as connection:
            if channels_meta:
                for (s_id, ch_id), meta in channels_meta.items():
                    policy: str | None
                    if len(meta) == 5:
                        mtype, rate, axes, dtype, policy = meta
                    else:
                        mtype, rate, axes, dtype = meta
                        policy = None
                    self._upsert_channel(
                        connection,
                        channel_id=ch_id,
                        stream_id=s_id,
                        media_type=mtype,
                        sample_rate_hz=rate,
                        axis_count=axes,
                        dtype=dtype,
                        backpressure_policy=policy,
                    )
            chunk_ids: list[int] = []
            for item in chunks:
                cursor = connection.execute(
                    """
                    INSERT INTO sensor_chunks (
                        stream_id, channel_id, mono_start_ns, mono_end_ns,
                        wall_start_ns, sample_count, late, payload_blob, wall_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.stream_id,
                        item.channel_id,
                        item.mono_start_ns,
                        item.mono_end_ns,
                        item.wall_start_ns,
                        item.sample_count,
                        1 if item.late else 0,
                        item.payload_blob,
                        item.wall_blob,
                    ),
                )
                row_id = cursor.lastrowid
                if not isinstance(row_id, int):
                    raise RuntimeError("sensor_chunks insert did not return rowid")
                chunk_ids.append(row_id)
        return tuple(chunk_ids)

    def record_clock_offset(self, stream_id: str, mono_ns: int, offset_ns: int) -> None:
        """Persist a detected wall-clock vs monotonic-clock offset jump."""
        with self._connections.transaction() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO clock_offsets (stream_id, mono_ns, offset_ns)
                VALUES (?, ?, ?)
                """,
                (stream_id, mono_ns, offset_ns),
            )

    def list_clock_offsets(self, stream_id: str) -> tuple[tuple[int, int], ...]:
        """Return `(mono_ns, offset_ns)` pairs sorted by monotonic timestamp."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT mono_ns, offset_ns
                FROM clock_offsets
                WHERE stream_id = ?
                ORDER BY mono_ns ASC
                """,
                (stream_id,),
            ).fetchall()
        return tuple((row_int(row, "mono_ns"), row_int(row, "offset_ns")) for row in rows)

    def load_all_clock_offsets(self) -> dict[str, tuple[tuple[int, int], ...]]:
        """Return persisted `(mono_ns, offset_ns)` offset histories for all streams."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT stream_id, mono_ns, offset_ns
                FROM clock_offsets
                ORDER BY stream_id ASC, mono_ns ASC
                """
            ).fetchall()
        grouped: dict[str, list[tuple[int, int]]] = {}
        for row in rows:
            sid = row_text(row, "stream_id")
            grouped.setdefault(sid, []).append((row_int(row, "mono_ns"), row_int(row, "offset_ns")))
        return {sid: tuple(items) for sid, items in grouped.items()}

    def write_span(
        self,
        span: EventSpan,
        *,
        blob_links: Sequence[SpanBlobLink | tuple[str, str, int, int]],
        rollups: Sequence[ChannelRollupRow],
    ) -> EventSpan:
        """Persist an EventSpan with its blob links and channel rollups in one transaction."""
        with self._connections.transaction() as connection:
            connection.execute(
                """
                INSERT INTO event_spans (
                    span_id, stream_id, mono_start_ns, mono_end_ns,
                    wall_start_ns, wall_end_ns, retention_tier, consolidated, created_at_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span.span_id,
                    span.stream_id,
                    span.mono_start_ns,
                    span.mono_end_ns,
                    span.wall_start_ns,
                    span.wall_end_ns,
                    span.retention_tier.value,
                    1 if span.consolidated else 0,
                    span.created_at_ns,
                ),
            )
            for position, link in enumerate(blob_links):
                if isinstance(link, SpanBlobLink):
                    blob_id = link.blob_id
                    channel_id = link.channel_id
                    m_start = link.mono_start_ns
                    m_end = link.mono_end_ns
                    w_start = link.wall_start_ns
                    w_end = max(w_start, link.wall_end_ns)
                else:
                    blob_id, channel_id, m_start, m_end = link
                    w_start = span.wall_start_ns
                    w_end = span.wall_end_ns
                connection.execute(
                    """
                    INSERT INTO span_blobs (
                        span_id, position, blob_id, channel_id,
                        mono_start_ns, mono_end_ns, wall_start_ns, wall_end_ns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (span.span_id, position, blob_id, channel_id, m_start, m_end, w_start, w_end),
                )
            for rollup in rollups:
                connection.execute(
                    """
                    INSERT INTO channel_rollups (
                        span_id, channel_id, mean_json, std_json,
                        min_json, max_json, p95_json, summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rollup.span_id,
                        rollup.channel_id,
                        json.dumps(list(rollup.mean), separators=(",", ":")),
                        json.dumps(list(rollup.std), separators=(",", ":")),
                        json.dumps(list(rollup.minimum), separators=(",", ":")),
                        json.dumps(list(rollup.maximum), separators=(",", ":")),
                        json.dumps(list(rollup.p95), separators=(",", ":")),
                        json.dumps(json_ready_value(rollup.summary), separators=(",", ":")),
                    ),
                )
        return span

    def get_span(self, span_id: str) -> EventSpan | None:
        """Fetch one EventSpan and its linked blob IDs."""
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                """
                SELECT span_id, stream_id, mono_start_ns, mono_end_ns,
                       wall_start_ns, wall_end_ns, retention_tier, consolidated, created_at_ns
                FROM event_spans WHERE span_id = ?
                """,
                (span_id,),
            ).fetchone()
            if row is None:
                return None
            blob_rows = connection.execute(
                "SELECT blob_id FROM span_blobs WHERE span_id = ? ORDER BY position ASC",
                (span_id,),
            ).fetchall()
        return EventSpan(
            span_id=row_text(row, "span_id"),
            stream_id=row_text(row, "stream_id"),
            mono_start_ns=row_int(row, "mono_start_ns"),
            mono_end_ns=row_int(row, "mono_end_ns"),
            wall_start_ns=row_int(row, "wall_start_ns"),
            wall_end_ns=row_int(row, "wall_end_ns"),
            retention_tier=RetentionTier(row_text(row, "retention_tier")),
            consolidated=bool(row_int(row, "consolidated")),
            created_at_ns=row_int(row, "created_at_ns"),
            blob_ids=tuple(row_text(item, "blob_id") for item in blob_rows),
        )

    def list_spans(
        self,
        *,
        stream_id: str | None = None,
        limit: int = 1000,
        newest_first: bool = False,
    ) -> tuple[EventSpan, ...]:
        """List sealed EventSpans in monotonic order (or newest-first when requested)."""
        clauses = ["1 = 1"]
        params: list[object] = []
        if stream_id is not None:
            clauses.append("stream_id = ?")
            params.append(stream_id)
        params.append(limit)
        order_sql = (
            "mono_start_ns DESC, span_id DESC" if newest_first else "mono_start_ns ASC, span_id ASC"
        )
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                f"""
                SELECT span_id, stream_id, mono_start_ns, mono_end_ns,
                       wall_start_ns, wall_end_ns, retention_tier, consolidated, created_at_ns
                FROM event_spans
                WHERE {" AND ".join(clauses)}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            span_ids = [row_text(row, "span_id") for row in rows]
            if span_ids:
                marks = ", ".join("?" for _ in span_ids)
                blob_rows = connection.execute(
                    f"""
                    SELECT span_id, blob_id
                    FROM span_blobs
                    WHERE span_id IN ({marks})
                    ORDER BY span_id ASC, position ASC
                    """,
                    tuple(span_ids),
                ).fetchall()
            else:
                blob_rows = []
        blobs_by_span: dict[str, list[str]] = {}
        for item in blob_rows:
            blobs_by_span.setdefault(row_text(item, "span_id"), []).append(
                row_text(item, "blob_id")
            )
        return tuple(
            EventSpan(
                span_id=row_text(row, "span_id"),
                stream_id=row_text(row, "stream_id"),
                mono_start_ns=row_int(row, "mono_start_ns"),
                mono_end_ns=row_int(row, "mono_end_ns"),
                wall_start_ns=row_int(row, "wall_start_ns"),
                wall_end_ns=row_int(row, "wall_end_ns"),
                retention_tier=RetentionTier(row_text(row, "retention_tier")),
                consolidated=bool(row_int(row, "consolidated")),
                created_at_ns=row_int(row, "created_at_ns"),
                blob_ids=tuple(blobs_by_span.get(row_text(row, "span_id"), ())),
            )
            for row in rows
        )

    def mark_span_consolidated(self, span_id: str) -> None:
        """Mark one sealed EventSpan as consolidated after plugin execution."""
        with self._connections.transaction() as connection:
            connection.execute(
                "UPDATE event_spans SET consolidated = 1 WHERE span_id = ?",
                (span_id,),
            )

    def update_span_tiers(self, span_ids: Sequence[str], tier: RetentionTier) -> int:
        """Update retention_tier for the given sealed EventSpans."""
        if not span_ids:
            return 0
        placeholders = ", ".join("?" for _ in span_ids)
        with self._connections.transaction() as connection:
            cursor = connection.execute(
                f"UPDATE event_spans SET retention_tier = ? WHERE span_id IN ({placeholders})",
                (tier.value, *span_ids),
            )
        return cursor.rowcount

    @staticmethod
    def _sweep_stream_span_bytes(
        s_list: Sequence[tuple[int, int, str]],
        c_list: Sequence[tuple[int, int, int]],
        totals: dict[str, int],
    ) -> None:
        c_idx = 0
        c_len = len(c_list)
        active_chunks: list[tuple[int, int, int]] = []
        active_chunk_bytes = 0
        prev_s_end = -1
        for s_start, s_end, sid in s_list:
            while active_chunks and active_chunks[0][0] < s_start:
                _c_end, _c_start, c_bytes = heapq.heappop(active_chunks)
                active_chunk_bytes -= c_bytes
            while c_idx < c_len and c_list[c_idx][0] <= s_end:
                c_start, c_end, c_bytes = c_list[c_idx]
                c_idx += 1
                if c_end < s_start:
                    continue
                heapq.heappush(active_chunks, (c_end, c_start, c_bytes))
                active_chunk_bytes += c_bytes
            if s_start <= prev_s_end:
                totals[sid] += sum(
                    c_bytes for _c_end, c_start, c_bytes in active_chunks if c_start <= s_end
                )
            else:
                totals[sid] += active_chunk_bytes
            if s_end > prev_s_end:
                prev_s_end = s_end

    def estimate_span_bytes(self) -> dict[str, int]:
        """Estimate total stored bytes per sealed EventSpan using O((S+C) log(S+C)) interval sweep."""
        with self._connections.read_transaction() as connection:
            span_rows = connection.execute(
                """
                SELECT span_id, stream_id, mono_start_ns, mono_end_ns
                FROM event_spans
                ORDER BY stream_id ASC, mono_start_ns ASC, mono_end_ns ASC
                """
            ).fetchall()
            blob_rows = connection.execute(
                """
                SELECT sb.span_id, COALESCE(SUM(eb.size_bytes), 0) AS total_bytes
                FROM span_blobs AS sb
                JOIN evidence_blobs AS eb ON eb.blob_id = sb.blob_id
                GROUP BY sb.span_id
                """
            ).fetchall()
            chunk_rows = connection.execute(
                """
                SELECT stream_id, mono_start_ns, mono_end_ns,
                       length(payload_blob) + length(wall_blob) AS total_bytes
                FROM sensor_chunks
                ORDER BY stream_id ASC, mono_start_ns ASC, mono_end_ns ASC
                """
            ).fetchall()
        totals: dict[str, int] = {row_text(row, "span_id"): 256 for row in span_rows}
        for row in blob_rows:
            sid = row_text(row, "span_id")
            totals[sid] = totals.get(sid, 0) + row_int(row, "total_bytes")

        spans_by_stream: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for s_row in span_rows:
            spans_by_stream[row_text(s_row, "stream_id")].append(
                (
                    row_int(s_row, "mono_start_ns"),
                    row_int(s_row, "mono_end_ns"),
                    row_text(s_row, "span_id"),
                )
            )
        chunks_by_stream: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for c_row in chunk_rows:
            chunks_by_stream[row_text(c_row, "stream_id")].append(
                (
                    row_int(c_row, "mono_start_ns"),
                    row_int(c_row, "mono_end_ns"),
                    row_int(c_row, "total_bytes"),
                )
            )

        for stream_id, s_list in spans_by_stream.items():
            c_list = chunks_by_stream.get(stream_id)
            if c_list:
                self._sweep_stream_span_bytes(s_list, c_list, totals)
        return totals

    def load_sensor_chunks(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
        *,
        channels: Sequence[str] | None = None,
    ) -> tuple[StoredSensorChunk, ...]:
        """Load packed sensor chunks intersecting `[mono_start_ns, mono_end_ns]`."""
        clauses = ["stream_id = ?", "mono_end_ns >= ?", "mono_start_ns <= ?"]
        params: list[object] = [stream_id, mono_start_ns, mono_end_ns]
        if channels:
            placeholders = ", ".join("?" for _ in channels)
            clauses.append(f"channel_id IN ({placeholders})")
            params.extend(channels)
        sql = f"""
            SELECT chunk_id, stream_id, channel_id, mono_start_ns, mono_end_ns,
                   wall_start_ns, sample_count, late, payload_blob, wall_blob
            FROM sensor_chunks
            WHERE {" AND ".join(clauses)}
            ORDER BY channel_id ASC, mono_start_ns ASC, chunk_id ASC
        """
        with self._connections.read_transaction() as connection:
            rows = connection.execute(sql, tuple(params)).fetchall()
        return tuple(
            StoredSensorChunk(
                chunk_id=row_int(row, "chunk_id"),
                stream_id=row_text(row, "stream_id"),
                channel_id=row_text(row, "channel_id"),
                mono_start_ns=row_int(row, "mono_start_ns"),
                mono_end_ns=row_int(row, "mono_end_ns"),
                wall_start_ns=row_int(row, "wall_start_ns"),
                sample_count=row_int(row, "sample_count"),
                late=bool(row_int(row, "late")),
                payload_blob=row_blob(row, "payload_blob"),
                wall_blob=row_blob(row, "wall_blob"),
            )
            for row in rows
        )

    def load_channel_metadata(self, stream_id: str) -> dict[str, tuple[str, int | None]]:
        """Return `{channel_id: (media_type, axis_count)}` for a stream."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                "SELECT channel_id, media_type, axis_count FROM channels WHERE stream_id = ?",
                (stream_id,),
            ).fetchall()
        result: dict[str, tuple[str, int | None]] = {}
        for row in rows:
            raw_axes = row["axis_count"]
            axes = None if raw_axes is None else row_int(row, "axis_count")
            result[row_text(row, "channel_id")] = (row_text(row, "media_type"), axes)
        return result

    def load_rollups_for_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
    ) -> dict[str, tuple[ChannelRollupRow, ...]]:
        """Load all channel rollups per channel intersecting a monotonic window."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT r.span_id, r.channel_id, r.mean_json, r.std_json,
                       r.min_json, r.max_json, r.p95_json, r.summary_json
                FROM channel_rollups AS r
                JOIN event_spans AS s ON s.span_id = r.span_id
                WHERE s.stream_id = ? AND s.mono_end_ns >= ? AND s.mono_start_ns <= ?
                ORDER BY s.mono_start_ns ASC, s.span_id ASC
                """,
                (stream_id, mono_start_ns, mono_end_ns),
            ).fetchall()
        grouped: dict[str, list[ChannelRollupRow]] = {}
        for row in rows:
            cid = row_text(row, "channel_id")
            grouped.setdefault(cid, []).append(
                ChannelRollupRow(
                    span_id=row_text(row, "span_id"),
                    channel_id=cid,
                    mean=_decode_float_list(row_text(row, "mean_json")),
                    std=_decode_float_list(row_text(row, "std_json")),
                    minimum=_decode_float_list(row_text(row, "min_json")),
                    maximum=_decode_float_list(row_text(row, "max_json")),
                    p95=_decode_float_list(row_text(row, "p95_json")),
                    summary=_decode_summary_map(row_text(row, "summary_json")),
                )
            )
        return {cid: tuple(items) for cid, items in grouped.items()}

    def load_span_blobs(self, span_id: str) -> tuple[SpanBlobLink, ...]:
        """Return ordered SpanBlobLink records attached to one EventSpan."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT sb.blob_id, sb.channel_id, eb.media_type, sb.span_id,
                       sb.mono_start_ns, sb.mono_end_ns,
                       sb.wall_start_ns AS sb_wall_start_ns, sb.wall_end_ns AS sb_wall_end_ns,
                       eb.created_at_ns, es.wall_start_ns, es.wall_end_ns
                FROM span_blobs AS sb
                JOIN event_spans AS es ON es.span_id = sb.span_id
                JOIN evidence_blobs AS eb ON eb.blob_id = sb.blob_id
                WHERE sb.span_id = ?
                ORDER BY sb.position ASC
                """,
                (span_id,),
            ).fetchall()
        return tuple(_row_to_span_blob_link(row) for row in rows)

    def load_blobs_for_window(
        self,
        stream_id: str,
        mono_start_ns: int,
        mono_end_ns: int,
    ) -> tuple[SpanBlobLink, ...]:
        """Return ordered SpanBlobLink records intersecting `[mono_start_ns, mono_end_ns]`."""
        with self._connections.read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT sb.blob_id, sb.channel_id, eb.media_type, sb.span_id,
                       sb.mono_start_ns, sb.mono_end_ns,
                       sb.wall_start_ns AS sb_wall_start_ns, sb.wall_end_ns AS sb_wall_end_ns,
                       eb.created_at_ns, es.wall_start_ns, es.wall_end_ns
                FROM span_blobs AS sb
                JOIN event_spans AS es ON es.span_id = sb.span_id
                JOIN evidence_blobs AS eb ON eb.blob_id = sb.blob_id
                WHERE es.stream_id = ?
                  AND es.mono_end_ns >= ? AND es.mono_start_ns <= ?
                  AND sb.mono_end_ns >= ? AND sb.mono_start_ns <= ?
                ORDER BY sb.mono_start_ns ASC, sb.position ASC
                """,
                (stream_id, mono_start_ns, mono_end_ns, mono_start_ns, mono_end_ns),
            ).fetchall()
        return tuple(_row_to_span_blob_link(row) for row in rows)

    def load_breaker(self, plugin_id: str) -> BreakerSnapshot | None:
        """Load persisted CircuitBreaker state for one plugin."""
        with self._connections.read_transaction() as connection:
            row = connection.execute(
                """
                SELECT plugin_id, state, consecutive_failures, opened_at_ns,
                       total_calls, total_timeouts, latency_ewma_ms
                FROM plugin_breakers WHERE plugin_id = ?
                """,
                (plugin_id,),
            ).fetchone()
        if row is None:
            return None
        raw_opened = row["opened_at_ns"]
        opened = None if raw_opened is None else row_int(row, "opened_at_ns")
        return BreakerSnapshot(
            plugin_id=row_text(row, "plugin_id"),
            state=_breaker_status(row_text(row, "state")),
            consecutive_failures=row_int(row, "consecutive_failures"),
            opened_at_ns=opened,
            total_calls=row_int(row, "total_calls"),
            total_timeouts=row_int(row, "total_timeouts"),
            latency_ewma_ms=row_float(row, "latency_ewma_ms"),
        )

    def save_breaker(self, snapshot: BreakerSnapshot) -> None:
        """Persist updated CircuitBreaker state in SQLite WAL."""
        with self._connections.transaction() as connection:
            connection.execute(
                """
                INSERT INTO plugin_breakers (
                    plugin_id, state, consecutive_failures, opened_at_ns,
                    total_calls, total_timeouts, latency_ewma_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (plugin_id) DO UPDATE SET
                    state = excluded.state,
                    consecutive_failures = excluded.consecutive_failures,
                    opened_at_ns = excluded.opened_at_ns,
                    total_calls = excluded.total_calls,
                    total_timeouts = excluded.total_timeouts,
                    latency_ewma_ms = excluded.latency_ewma_ms
                """,
                (
                    snapshot.plugin_id,
                    snapshot.state,
                    snapshot.consecutive_failures,
                    snapshot.opened_at_ns,
                    snapshot.total_calls,
                    snapshot.total_timeouts,
                    snapshot.latency_ewma_ms,
                ),
            )

    def raw_digest(self) -> tuple[int, int, str]:
        """Return `(blob_count, sensor_chunk_count, sha256_digest)` for immutability checks."""
        with self._connections.read_transaction() as connection:
            blob_rows = connection.execute(
                "SELECT blob_id, media_type, size_bytes FROM evidence_blobs ORDER BY blob_id ASC"
            ).fetchall()
            chunk_rows = connection.execute(
                """
                SELECT chunk_id, channel_id, mono_start_ns, mono_end_ns, sample_count
                FROM sensor_chunks ORDER BY chunk_id ASC
                """
            ).fetchall()
        hasher = hashlib.sha256()
        for row in blob_rows:
            line = (
                f"B:{row_text(row, 'blob_id')}:{row_text(row, 'media_type')}:"
                f"{row_int(row, 'size_bytes')}\n"
            )
            hasher.update(line.encode("utf-8"))
        for row in chunk_rows:
            line = (
                f"C:{row_int(row, 'chunk_id')}:{row_text(row, 'channel_id')}:"
                f"{row_int(row, 'mono_start_ns')}:{row_int(row, 'mono_end_ns')}:"
                f"{row_int(row, 'sample_count')}\n"
            )
            hasher.update(line.encode("utf-8"))
        return len(blob_rows), len(chunk_rows), hasher.hexdigest()

    def integrity_ok(self) -> bool:
        """Run PRAGMA integrity_check on the SQLite store."""
        with self._connections.read_transaction() as connection:
            row = connection.execute("PRAGMA integrity_check").fetchone()
        return row is not None and str(row[0]).lower() == "ok"
