"""Media descriptors, cached analyses, and multi-tier asset lifecycle."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from sensemem.infrastructure.local.store._codec import (
    SQLITE_PARAMETER_BATCH,
    asset_from_row,
    datetime_text,
    normalized_vector,
    optional_datetime_text,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.entities import (
    delete_unobserved_entities,
    match_or_create_entity,
)
from sensemem.infrastructure.local.store.errors import StaleOperationError
from sensemem.infrastructure.local.store.index import queue_asset_entity_projection
from sensemem.infrastructure.local.store.rows import (
    RETENTION_TIERS,
    SpeechPlan,
    StoredAsset,
    require_aware,
    require_identifier,
    validated_sha256,
)
from sensemem.perception import FaceAnalysis, FaceObservation, SpeakerSegment, SpeechAnalysis

_ASSET_COLUMNS = """
    asset_id, modality, mime_type, size_bytes, sha256,
    relative_path, name, transcript, retention_tier,
    duration_ms, keyframe_index_json, parent_asset_id, created_at
"""


def write_asset(connection: sqlite3.Connection, asset: StoredAsset) -> None:
    connection.execute(
        """
        INSERT INTO media_assets (
            asset_id, modality, mime_type, size_bytes, sha256,
            relative_path, name, transcript, retention_tier,
            duration_ms, keyframe_index_json, parent_asset_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (asset_id) DO NOTHING
        """,
        (
            asset.asset_id,
            asset.modality,
            asset.mime_type,
            asset.size_bytes,
            asset.sha256,
            asset.relative_path,
            asset.name,
            asset.transcript,
            asset.retention_tier,
            asset.duration_ms,
            asset.keyframe_index_json,
            asset.parent_asset_id,
            datetime_text(asset.created_at),
        ),
    )
    row = connection.execute(
        f"SELECT {_ASSET_COLUMNS} FROM media_assets WHERE asset_id = ?",
        (asset.asset_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError("asset upsert did not produce a row")
    stored = asset_from_row(row)
    immutable = ("modality", "mime_type", "size_bytes", "sha256", "relative_path")
    if any(getattr(stored, field) != getattr(asset, field) for field in immutable):
        raise ValueError(f"asset {asset.asset_id!r} conflicts with stored metadata")
    name = stored.name if stored.name is not None else asset.name
    transcript = asset.transcript if asset.transcript is not None else stored.transcript
    if name != stored.name or transcript != stored.transcript:
        connection.execute(
            "UPDATE media_assets SET name = ?, transcript = ? WHERE asset_id = ?",
            (name, transcript, asset.asset_id),
        )


def read_unreferenced_assets(
    connection: sqlite3.Connection,
    asset_ids: Sequence[str],
) -> tuple[StoredAsset, ...]:
    if not asset_ids:
        return ()
    found: dict[str, StoredAsset] = {}
    for offset in range(0, len(asset_ids), SQLITE_PARAMETER_BATCH):
        batch = asset_ids[offset : offset + SQLITE_PARAMETER_BATCH]
        placeholders = ", ".join("?" for _asset_id in batch)
        rows = connection.execute(
            f"""
            SELECT a.asset_id, a.modality, a.mime_type, a.size_bytes, a.sha256,
                   a.relative_path, a.name, a.transcript, a.retention_tier,
                   a.duration_ms, a.keyframe_index_json, a.parent_asset_id, a.created_at
            FROM media_assets AS a
            WHERE a.asset_id IN ({placeholders})
              AND NOT EXISTS (
                  SELECT 1 FROM memory_assets AS ma WHERE ma.asset_id = a.asset_id
              )
            """,
            tuple(batch),
        ).fetchall()
        found.update((row_text(row, "asset_id"), asset_from_row(row)) for row in rows)
    return tuple(found[asset_id] for asset_id in asset_ids if asset_id in found)


def _read_speech(connection: sqlite3.Connection, asset_id: str) -> tuple[SpeakerSegment, ...]:
    rows = connection.execute(
        """
        SELECT s.start_ms, s.end_ms, s.transcript, s.entity_id,
               e.label AS speaker_name, s.identity_score
        FROM speech_segments AS s
        LEFT JOIN entities AS e ON e.entity_id = s.entity_id
        WHERE s.asset_id = ?
        ORDER BY s.position
        """,
        (asset_id,),
    ).fetchall()
    return tuple(
        SpeakerSegment(
            asset_id=asset_id,
            start_ms=int(row["start_ms"]),
            end_ms=int(row["end_ms"]),
            text=row_text(row, "transcript"),
            speaker_id=(None if row["entity_id"] is None else row_text(row, "entity_id")),
            speaker_name=(None if row["speaker_name"] is None else row_text(row, "speaker_name")),
            identity_score=(
                None if row["identity_score"] is None else float(row["identity_score"])
            ),
        )
        for row in rows
    )


def _read_faces(connection: sqlite3.Connection, asset_id: str) -> tuple[FaceObservation, ...]:
    rows = connection.execute(
        """
        SELECT f.observed_at_ms, f.box_x, f.box_y, f.box_width, f.box_height,
               f.entity_id, e.label AS entity_name, f.identity_score
        FROM face_observations AS f
        JOIN entities AS e ON e.entity_id = f.entity_id
        WHERE f.asset_id = ?
        ORDER BY f.position
        """,
        (asset_id,),
    ).fetchall()
    return tuple(
        FaceObservation(
            asset_id=asset_id,
            observed_at_ms=(None if row["observed_at_ms"] is None else int(row["observed_at_ms"])),
            bounding_box=(
                float(row["box_x"]),
                float(row["box_y"]),
                float(row["box_width"]),
                float(row["box_height"]),
            ),
            identity_id=row_text(row, "entity_id"),
            identity_name=(None if row["entity_name"] is None else row_text(row, "entity_name")),
            identity_score=(
                None if row["identity_score"] is None else float(row["identity_score"])
            ),
        )
        for row in rows
    )


def _write_speech(
    connection: sqlite3.Connection,
    asset_id: str,
    analysis: SpeechAnalysis,
    *,
    model_id: str,
    space_id: str,
    minimum_similarity: float,
    minimum_margin: float,
    now: datetime | None = None,
    planned_entity_ids: Mapping[str, str] | None = None,
) -> tuple[SpeakerSegment, ...]:
    validated_sha256(asset_id)
    require_identifier(model_id, "speech model_id")
    require_identifier(space_id, "speech space_id")
    speakers = {speaker.speaker_label: speaker.values for speaker in analysis.speakers}
    if len(speakers) != len(analysis.speakers):
        raise ValueError("speaker labels must be unique within one analysis")
    labels = {turn.speaker_label for turn in analysis.turns if turn.speaker_label is not None}
    if labels - speakers.keys():
        raise ValueError("every speaker turn label must have an exemplar")
    dimensions = {len(values) for values in speakers.values()}
    if 0 in dimensions or len(dimensions) > 1:
        raise ValueError("speaker exemplars must share one non-zero dimension")
    normalized = {
        label: (normalized_vector(values, "speaker exemplar"),)
        for label, values in speakers.items()
        if label in labels
    }
    now = now or datetime.now(timezone.utc)
    transcript = "\n".join(turn.text for turn in analysis.turns)
    cached = connection.execute(
        "SELECT 1 FROM speech_analyses WHERE asset_id = ? AND space_id = ?",
        (asset_id, space_id),
    ).fetchone()
    if cached is not None:
        return _read_speech(connection, asset_id)
    if (
        connection.execute(
            "SELECT 1 FROM media_assets WHERE asset_id = ?",
            (asset_id,),
        ).fetchone()
        is None
    ):
        raise ValueError("speech analysis requires a stored media asset")

    entities = match_or_create_entity(
        connection,
        normalized,
        modality="voice",
        model_id=model_id,
        space_id=space_id,
        minimum_similarity=float(minimum_similarity),
        minimum_margin=float(minimum_margin),
        now=now,
        planned_entity_ids=planned_entity_ids,
    )
    connection.execute("DELETE FROM speech_analyses WHERE asset_id = ?", (asset_id,))
    connection.execute(
        """
        INSERT INTO speech_analyses (asset_id, model_id, space_id, transcript, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (asset_id, model_id, space_id, transcript, datetime_text(now)),
    )
    connection.executemany(
        """
        INSERT INTO speech_segments (
            asset_id, position, start_ms, end_ms, transcript, entity_id, identity_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            (
                asset_id,
                position,
                turn.start_ms,
                turn.end_ms,
                turn.text,
                None if turn.speaker_label is None else entities[turn.speaker_label][0],
                None if turn.speaker_label is None else entities[turn.speaker_label][1],
            )
            for position, turn in enumerate(analysis.turns)
        ),
    )
    connection.execute(
        "UPDATE media_assets SET transcript = ? WHERE asset_id = ?",
        (transcript, asset_id),
    )
    queue_asset_entity_projection(connection, asset_id)
    return _read_speech(connection, asset_id)


def commit_speech_plans(connection: sqlite3.Connection, plans: Sequence[SpeechPlan]) -> None:
    """Recheck speaker clusters in the same SQLite transaction as records and vectors."""
    for plan in plans:
        actual = _write_speech(
            connection,
            plan.asset.asset_id,
            plan.analysis,
            model_id=plan.model_id,
            space_id=plan.space_id,
            minimum_similarity=plan.minimum_similarity,
            minimum_margin=plan.minimum_margin,
            planned_entity_ids=dict(plan.entities),
        )
        if actual != plan.segments:
            raise StaleOperationError("speech entity matches changed before commit")


class MediaAnalyses:
    """Asset descriptors, cached analyses, and retention-tier transitions."""

    def __init__(self, *, connections: Connections) -> None:
        self._connections = connections

    def read_asset(self, asset_id: str) -> StoredAsset | None:
        validated_sha256(asset_id)
        with self._connections.connection() as connection:
            row = connection.execute(
                f"SELECT {_ASSET_COLUMNS} FROM media_assets WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()
        return None if row is None else asset_from_row(row)

    def read_assets(self, asset_ids: Sequence[str]) -> tuple[StoredAsset, ...]:
        if not asset_ids:
            return ()
        for asset_id in asset_ids:
            validated_sha256(asset_id)
        rows: list[sqlite3.Row] = []
        unique_ids = tuple(dict.fromkeys(asset_ids))
        with self._connections.connection() as connection:
            for offset in range(0, len(unique_ids), SQLITE_PARAMETER_BATCH):
                batch = unique_ids[offset : offset + SQLITE_PARAMETER_BATCH]
                placeholders = ", ".join("?" for _asset_id in batch)
                rows.extend(
                    connection.execute(
                        f"SELECT {_ASSET_COLUMNS} FROM media_assets WHERE asset_id IN ({placeholders})",
                        tuple(batch),
                    ).fetchall()
                )
        by_id = {row_text(row, "asset_id"): asset_from_row(row) for row in rows}
        return tuple(by_id[asset_id] for asset_id in asset_ids if asset_id in by_id)

    def write_asset(self, asset: StoredAsset) -> None:
        with self._connections.transaction() as connection:
            write_asset(connection, asset)

    def read_unreferenced_assets(self, asset_ids: Sequence[str]) -> tuple[StoredAsset, ...]:
        for asset_id in asset_ids:
            validated_sha256(asset_id)
        with self._connections.connection() as connection:
            return read_unreferenced_assets(connection, tuple(dict.fromkeys(asset_ids)))

    def set_asset_transcripts(self, values: Sequence[tuple[str, str]]) -> int:
        supplied = tuple(values)
        if len({asset_id for asset_id, _text in supplied}) != len(supplied):
            raise ValueError("asset transcript IDs must be unique")
        for asset_id, text in supplied:
            validated_sha256(asset_id)
            if not isinstance(text, str):
                raise ValueError("asset transcript must be text")
        if not supplied:
            return 0
        with self._connections.transaction() as connection:
            cursor = connection.executemany(
                "UPDATE media_assets SET transcript = ? WHERE asset_id = ?",
                ((text, asset_id) for asset_id, text in supplied),
            )
        return cursor.rowcount

    def read_visual_descriptions(
        self, asset_ids: Sequence[str], *, space_id: str
    ) -> dict[str, str]:
        require_identifier(space_id, "vision space_id")
        for asset_id in asset_ids:
            validated_sha256(asset_id)
        if not asset_ids:
            return {}
        unique_ids = tuple(dict.fromkeys(asset_ids))
        found: dict[str, str] = {}
        with self._connections.connection() as connection:
            for offset in range(0, len(unique_ids), SQLITE_PARAMETER_BATCH):
                batch = unique_ids[offset : offset + SQLITE_PARAMETER_BATCH]
                placeholders = ", ".join("?" for _asset_id in batch)
                found.update(
                    (row_text(row, "asset_id"), row_text(row, "description"))
                    for row in connection.execute(
                        f"""
                        SELECT asset_id, description
                        FROM visual_descriptions
                        WHERE space_id = ? AND asset_id IN ({placeholders})
                        """,
                        (space_id, *batch),
                    ).fetchall()
                )
        return found

    def write_visual_descriptions(
        self,
        descriptions: Mapping[str, str],
        *,
        model_id: str,
        space_id: str,
    ) -> int:
        require_identifier(model_id, "vision model_id")
        require_identifier(space_id, "vision space_id")
        for asset_id, description in descriptions.items():
            validated_sha256(asset_id)
            if not isinstance(description, str) or not description.strip():
                raise ValueError("visual description must not be blank")
        if not descriptions:
            return 0
        now = datetime_text(datetime.now(timezone.utc))
        with self._connections.transaction() as connection:
            cursor = connection.executemany(
                """
                INSERT INTO visual_descriptions (
                    asset_id, space_id, model_id, description, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (asset_id, space_id) DO NOTHING
                """,
                (
                    (asset_id, space_id, model_id, description, now)
                    for asset_id, description in descriptions.items()
                ),
            )
        return cursor.rowcount

    def read_speech(self, asset_id: str, *, space_id: str) -> tuple[SpeakerSegment, ...] | None:
        validated_sha256(asset_id)
        require_identifier(space_id, "speech space_id")
        with self._connections.connection() as connection:
            analysis = connection.execute(
                "SELECT 1 FROM speech_analyses WHERE asset_id = ? AND space_id = ?",
                (asset_id, space_id),
            ).fetchone()
            if analysis is None:
                return None
            return _read_speech(connection, asset_id)

    def write_speech(
        self,
        asset_id: str,
        analysis: SpeechAnalysis,
        *,
        model_id: str,
        space_id: str,
        minimum_similarity: float = 0.78,
        minimum_margin: float = 0.05,
    ) -> tuple[SpeakerSegment, ...]:
        with self._connections.transaction() as connection:
            return _write_speech(
                connection,
                asset_id,
                analysis,
                model_id=model_id,
                space_id=space_id,
                minimum_similarity=minimum_similarity,
                minimum_margin=minimum_margin,
            )

    def plan_speech(
        self,
        values: Sequence[tuple[StoredAsset, SpeechAnalysis]],
        *,
        model_id: str,
        space_id: str,
        minimum_similarity: float,
        minimum_margin: float,
    ) -> tuple[SpeechPlan, ...]:
        plans = []
        with self._connections.transaction() as connection:
            connection.execute("SAVEPOINT speech_plan")
            try:
                for asset, analysis in values:
                    write_asset(connection, asset)
                    segments = _write_speech(
                        connection,
                        asset.asset_id,
                        analysis,
                        model_id=model_id,
                        space_id=space_id,
                        minimum_similarity=minimum_similarity,
                        minimum_margin=minimum_margin,
                    )
                    entities = tuple(
                        {
                            turn.speaker_label: segment.speaker_id
                            for turn, segment in zip(analysis.turns, segments, strict=True)
                            if turn.speaker_label is not None and segment.speaker_id is not None
                        }.items()
                    )
                    plans.append(
                        SpeechPlan(
                            asset,
                            analysis,
                            segments,
                            entities,
                            model_id,
                            space_id,
                            minimum_similarity,
                            minimum_margin,
                        )
                    )
            finally:
                connection.execute("ROLLBACK TO speech_plan")
                connection.execute("RELEASE speech_plan")
        return tuple(plans)

    def has_face_analyses(self) -> bool:
        with self._connections.connection() as connection:
            return connection.execute("SELECT 1 FROM face_analyses LIMIT 1").fetchone() is not None

    def has_transcription_derivations(self) -> bool:
        with self._connections.connection() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM speech_analyses UNION ALL "
                    "SELECT 1 FROM media_assets WHERE transcript IS NOT NULL LIMIT 1"
                ).fetchone()
                is not None
            )

    def read_faces(self, asset_id: str, *, space_id: str) -> tuple[FaceObservation, ...] | None:
        validated_sha256(asset_id)
        require_identifier(space_id, "face space_id")
        with self._connections.connection() as connection:
            analysis = connection.execute(
                "SELECT 1 FROM face_analyses WHERE asset_id = ? AND space_id = ?",
                (asset_id, space_id),
            ).fetchone()
            if analysis is None:
                return None
            return _read_faces(connection, asset_id)

    def write_faces(
        self,
        asset_id: str,
        analysis: FaceAnalysis,
        *,
        model_id: str,
        space_id: str,
        analysis_space_id: str | None = None,
        minimum_similarity: float = 0.363,
        minimum_margin: float = 0.05,
    ) -> tuple[FaceObservation, ...]:
        validated_sha256(asset_id)
        require_identifier(model_id, "face model_id")
        require_identifier(space_id, "face space_id")
        selected_analysis_space = space_id if analysis_space_id is None else analysis_space_id
        require_identifier(selected_analysis_space, "face analysis_space_id")
        dimensions = {len(face.values) for face in analysis.faces}
        if 0 in dimensions or len(dimensions) > 1:
            raise ValueError("face exemplars must share one non-zero dimension")
        observations = {
            face.face_label: (normalized_vector(face.values, "face exemplar"),)
            for face in analysis.faces
        }
        now = datetime.now(timezone.utc)
        with self._connections.transaction() as connection:
            cached = connection.execute(
                "SELECT 1 FROM face_analyses WHERE asset_id = ? AND space_id = ?",
                (asset_id, selected_analysis_space),
            ).fetchone()
            if cached is not None:
                return _read_faces(connection, asset_id)
            if (
                connection.execute(
                    "SELECT 1 FROM media_assets WHERE asset_id = ?",
                    (asset_id,),
                ).fetchone()
                is None
            ):
                raise ValueError("face analysis requires a stored media asset")
            matches = match_or_create_entity(
                connection,
                observations,
                modality="face",
                model_id=model_id,
                space_id=space_id,
                minimum_similarity=float(minimum_similarity),
                minimum_margin=float(minimum_margin),
                now=now,
            )
            connection.execute("DELETE FROM face_analyses WHERE asset_id = ?", (asset_id,))
            connection.execute(
                """
                INSERT INTO face_analyses (asset_id, model_id, space_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (asset_id, model_id, selected_analysis_space, datetime_text(now)),
            )
            connection.executemany(
                """
                INSERT INTO face_observations (
                    asset_id, position, observed_at_ms, box_x, box_y,
                    box_width, box_height, entity_id, identity_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        asset_id,
                        position,
                        face.observed_at_ms,
                        *face.bounding_box,
                        matches[face.face_label][0],
                        matches[face.face_label][1],
                    )
                    for position, face in enumerate(analysis.faces)
                ),
            )
            queue_asset_entity_projection(connection, asset_id)
            return _read_faces(connection, asset_id)

    def list_unreferenced_assets(self, *, limit: int = 100) -> tuple[StoredAsset, ...]:
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        with self._connections.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT {_ASSET_COLUMNS}
                FROM media_assets AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM memory_assets AS ma WHERE ma.asset_id = a.asset_id
                )
                ORDER BY a.created_at, a.asset_id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return tuple(asset_from_row(row) for row in rows)

    def tier_byte_totals(self) -> dict[str, int]:
        """Return total size_bytes currently held in each retention_tier."""
        totals = {"hot": 0, "warm": 0, "cold": 0}
        with self._connections.connection() as connection:
            rows = connection.execute(
                "SELECT retention_tier, COALESCE(SUM(size_bytes), 0) AS total "
                "FROM media_assets GROUP BY retention_tier"
            ).fetchall()
        for row in rows:
            tier = row_text(row, "retention_tier")
            if tier in totals:
                totals[tier] = int(row["total"])
        return totals

    def list_assets_by_tier(
        self,
        tier: str,
        *,
        created_before: datetime | None = None,
        limit: int = 500,
    ) -> tuple[StoredAsset, ...]:
        if tier not in RETENTION_TIERS:
            raise ValueError("retention_tier must be hot, warm, or cold")
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        if created_before is not None:
            require_aware(created_before, "created_before")
        with self._connections.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT {_ASSET_COLUMNS}
                FROM media_assets
                WHERE retention_tier = ? AND (? IS NULL OR created_at < ?)
                ORDER BY created_at, asset_id
                LIMIT ?
                """,
                (
                    tier,
                    optional_datetime_text(created_before),
                    optional_datetime_text(created_before),
                    limit,
                ),
            ).fetchall()
        return tuple(asset_from_row(row) for row in rows)

    def asset_memory_ids(self, asset_ids: Sequence[str]) -> tuple[str, ...]:
        selected = tuple(dict.fromkeys(asset_ids))
        for asset_id in selected:
            validated_sha256(asset_id)
        if not selected:
            return ()
        found: list[str] = []
        with self._connections.connection() as connection:
            for offset in range(0, len(selected), SQLITE_PARAMETER_BATCH):
                batch = selected[offset : offset + SQLITE_PARAMETER_BATCH]
                placeholders = ", ".join("?" for _asset_id in batch)
                found.extend(
                    row_text(row, "memory_id")
                    for row in connection.execute(
                        f"""
                        SELECT DISTINCT memory_id FROM memory_assets
                        WHERE asset_id IN ({placeholders})
                        ORDER BY memory_id
                        """,
                        batch,
                    ).fetchall()
                )
        return tuple(dict.fromkeys(found))

    def transition_memory_to_warm(
        self,
        memory_id: str,
        warm_assets: Sequence[StoredAsset],
    ) -> tuple[StoredAsset, ...]:
        """Atomically swap a memory's hot media links for warm proxy assets in SQLite."""
        require_identifier(memory_id, "memory_id")
        now = datetime_text(datetime.now(timezone.utc))
        with self._connections.transaction() as connection:
            old_ids = [
                row_text(row, "asset_id")
                for row in connection.execute(
                    "SELECT asset_id FROM memory_assets WHERE memory_id = ? ORDER BY position",
                    (memory_id,),
                ).fetchall()
            ]
            for asset in warm_assets:
                write_asset(connection, asset)
            connection.execute("DELETE FROM memory_assets WHERE memory_id = ?", (memory_id,))
            connection.executemany(
                "INSERT INTO memory_assets (memory_id, position, asset_id) VALUES (?, ?, ?)",
                ((memory_id, pos, asset.asset_id) for pos, asset in enumerate(warm_assets)),
            )
            modality = _derive_modality(warm_assets)
            connection.execute(
                """
                UPDATE memory_records
                SET retention_tier = 'warm', modality = ?, updated_at = ?
                WHERE memory_id = ?
                """,
                (modality, now, memory_id),
            )
            new_ids = {asset.asset_id for asset in warm_assets}
            candidates = tuple(dict.fromkeys(aid for aid in old_ids if aid not in new_ids))
            return read_unreferenced_assets(connection, candidates)

    def transition_memory_to_cold(self, memory_id: str) -> tuple[StoredAsset, ...]:
        """Atomically strip warm/hot media links from a memory and mark it cold."""
        require_identifier(memory_id, "memory_id")
        now = datetime_text(datetime.now(timezone.utc))
        with self._connections.transaction() as connection:
            old_ids = [
                row_text(row, "asset_id")
                for row in connection.execute(
                    "SELECT asset_id FROM memory_assets WHERE memory_id = ? ORDER BY position",
                    (memory_id,),
                ).fetchall()
            ]
            connection.execute("DELETE FROM memory_assets WHERE memory_id = ?", (memory_id,))
            connection.execute(
                """
                UPDATE memory_records
                SET retention_tier = 'cold', modality = 'text', updated_at = ?
                WHERE memory_id = ?
                """,
                (now, memory_id),
            )
            return read_unreferenced_assets(connection, tuple(dict.fromkeys(old_ids)))

    def delete_asset_if_unreferenced(self, asset_id: str) -> bool:
        validated_sha256(asset_id)
        with self._connections.transaction() as connection:
            observed = tuple(
                row_text(row, "entity_id")
                for row in connection.execute(
                    """
                    SELECT entity_id FROM face_observations
                    WHERE asset_id = ? AND entity_id IS NOT NULL
                    UNION
                    SELECT entity_id FROM speech_segments
                    WHERE asset_id = ? AND entity_id IS NOT NULL
                    """,
                    (asset_id, asset_id),
                ).fetchall()
            )
            cursor = connection.execute(
                """
                DELETE FROM media_assets
                WHERE asset_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM memory_assets WHERE memory_assets.asset_id = media_assets.asset_id
                  )
                """,
                (asset_id,),
            )
            if cursor.rowcount > 0:
                delete_unobserved_entities(connection, observed)
        return cursor.rowcount > 0


def _derive_modality(assets: Sequence[StoredAsset]) -> str:
    kinds = {asset.modality for asset in assets}
    if not kinds:
        return "text"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "omni"
