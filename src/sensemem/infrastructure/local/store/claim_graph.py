"""Transactional SQLite store for the append-only ClaimGraph plane."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from sensemem.infrastructure.local.store._codec import (
    batched_ids,
    recall_fold,
    row_float,
    row_int,
    row_text,
)
from sensemem.infrastructure.local.store._connections import Connections
from sensemem.infrastructure.local.store.errors import StoredDataError
from sensemem.plugin_abi import ClaimStatus, ClaimView, json_ready_value

STATUS_RANK: dict[ClaimStatus, int] = {
    "active": 0,
    "pending_confirmation": 1,
    "contested": 1,
    "retracted": 2,
    "plugin_revoked": 3,
}

_STATUS_CASE_SQL = (
    "CASE status "
    "WHEN 'active' THEN 0 "
    "WHEN 'pending_confirmation' THEN 1 "
    "WHEN 'contested' THEN 1 "
    "WHEN 'retracted' THEN 2 "
    "WHEN 'plugin_revoked' THEN 3 "
    "ELSE 99 END"
)

_CLAIM_COLUMNS = (
    "claim_id, kind, subject_id, predicate, object_json, plugin_id, plugin_version, "
    "confidence, evidence_refs, event_time_ns, valid_from_ns, valid_until_ns, "
    "known_at_ns, status, epoch"
)

_CJK_RANGE = (
    r"\u1100-\u11ff\u3040-\u30ff\u3100-\u318f\u3400-\u4dbf"
    r"\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff65-\uff9f\U00020000-\U0002ebef"
)
_TOKEN_PART_RE = re.compile(
    rf"([{_CJK_RANGE}]+)|([^\W_{_CJK_RANGE}]+)",
    re.UNICODE,
)


def tokenize_unicode_text(text: str) -> tuple[str, ...]:
    """Tokenize Unicode text into NFKC-folded words and CJK unigrams/bigrams."""
    folded = recall_fold(text)
    tokens: list[str] = []
    for cjk_run, word in _TOKEN_PART_RE.findall(folded):
        if word:
            tokens.append(word)
        elif cjk_run:
            chars = list(cjk_run)
            tokens.extend(chars)
            for idx in range(len(chars) - 1):
                tokens.append(chars[idx] + chars[idx + 1])
    return tuple(tokens)


def _extract_fts_fragments(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [str(value)]
    if isinstance(value, Mapping):
        parts: list[str] = []
        for item in value.values():
            parts.extend(_extract_fts_fragments(item))
        return parts
    if isinstance(value, list | tuple):
        parts = []
        for item in value:
            parts.extend(_extract_fts_fragments(item))
        return parts
    return []


def _derive_claim_span_id(item: PendingClaim) -> str:
    if item.span_id is not None:
        return item.span_id
    if item.kind == "context_primitive":
        return item.subject_id
    for ref in item.evidence_refs:
        if ref.startswith("span:"):
            return ref[5:]
        if ":" in ref:
            prefix = ref.split(":", 1)[0]
            if prefix.startswith("span"):
                return prefix
        if ref.startswith("span"):
            return ref
    if item.evidence_refs:
        first_ref = item.evidence_refs[0]
        return first_ref.split(":", 1)[0] if ":" in first_ref else first_ref
    return item.subject_id


def _extract_claim_span_refs(item: PendingClaim) -> tuple[str, ...]:
    refs: set[str] = set()
    derived = _derive_claim_span_id(item)
    if derived:
        refs.add(derived)
    if item.span_id:
        refs.add(item.span_id)
    if item.subject_id:
        refs.add(item.subject_id)
    for raw_ref in item.evidence_refs:
        if not raw_ref:
            continue
        refs.add(raw_ref)
        if raw_ref.startswith("span:"):
            stripped = raw_ref[5:]
            if stripped:
                refs.add(stripped)
        elif ":" in raw_ref:
            prefix = raw_ref.split(":", 1)[0]
            if prefix:
                refs.add(prefix)
    return tuple(sorted(refs))


def _fts_row_for_claim(item: PendingClaim) -> tuple[str, str, str, str, str]:
    subject_tokens = " ".join(tokenize_unicode_text(item.subject_id))
    predicate_tokens = " ".join(tokenize_unicode_text(item.predicate))
    fragments = _extract_fts_fragments(item.object_value)
    text_tokens = " ".join(tok for frag in fragments for tok in tokenize_unicode_text(frag))
    return (
        item.claim_id,
        _derive_claim_span_id(item),
        subject_tokens,
        predicate_tokens,
        text_tokens,
    )


_CANDIDATE_LINK_PREDICATES = ("candidate_link", "candidate_same_as")
_CANDIDATE_TARGET_KEYS = (
    "target",
    "target_id",
    "same_as",
    "entity_id",
    "object_id",
    "id",
    "alias",
    "value",
)


def _candidate_link_targets(value: object) -> set[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return {stripped} if stripped else set()
    if isinstance(value, Mapping):
        targets: set[str] = set()
        for key in _CANDIDATE_TARGET_KEYS:
            raw = value.get(key)
            if isinstance(raw, str) and raw.strip():
                targets.add(raw.strip())
        return targets
    return set()


@dataclass(frozen=True, slots=True, kw_only=True)
class PendingClaim:
    """Validated claim payload ready for insertion into `claims`."""

    claim_id: str
    kind: str
    subject_id: str
    predicate: str
    object_value: object
    plugin_id: str
    plugin_version: str
    confidence: float
    evidence_refs: tuple[str, ...]
    valid_from_ns: int
    valid_until_ns: int | None
    known_at_ns: int
    event_time_ns: int | None = None
    status: ClaimStatus = "active"
    status_reason: str | None = None
    span_id: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredClaimView:
    """Materialized winning view row in `claim_views` for one `(subject_id, predicate)` key."""

    subject_id: str
    predicate: str
    kind: str
    value: object
    winning_claim_id: str
    status: ClaimStatus
    epoch: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaimStatusLogEntry:
    """One append-only status transition row from `claim_status_log`."""

    log_id: int
    claim_id: str
    status: ClaimStatus
    epoch: int
    reason: str


def _parse_status(value: str) -> ClaimStatus:
    if value == "active":
        return "active"
    if value == "pending_confirmation":
        return "pending_confirmation"
    if value == "contested":
        return "contested"
    if value == "retracted":
        return "retracted"
    if value == "plugin_revoked":
        return "plugin_revoked"
    raise StoredDataError(f"invalid claim status: {value!r}")


def _encode_json(value: object) -> str:
    return json.dumps(
        json_ready_value(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _decode_json(raw: str, label: str) -> object:
    try:
        return json.loads(raw)
    except ValueError as error:
        raise StoredDataError(f"stored {label} is invalid JSON") from error


def _decode_evidence_refs(raw: str) -> tuple[str, ...]:
    decoded = _decode_json(raw, "evidence_refs")
    if not isinstance(decoded, list) or any(not isinstance(item, str) for item in decoded):
        raise StoredDataError("stored evidence_refs must be a JSON string array")
    return tuple(decoded)


def _optional_row_int(row: sqlite3.Row, column: str) -> int | None:
    return None if row[column] is None else row_int(row, column)


def _claim_from_row(row: sqlite3.Row) -> ClaimView:
    return ClaimView(
        claim_id=row_text(row, "claim_id"),
        kind=row_text(row, "kind"),
        subject_id=row_text(row, "subject_id"),
        predicate=row_text(row, "predicate"),
        object_value=_decode_json(row_text(row, "object_json"), "object_json"),
        plugin_id=row_text(row, "plugin_id"),
        plugin_version=row_text(row, "plugin_version"),
        confidence=row_float(row, "confidence"),
        evidence_refs=_decode_evidence_refs(row_text(row, "evidence_refs")),
        event_time_ns=_optional_row_int(row, "event_time_ns"),
        valid_from_ns=row_int(row, "valid_from_ns"),
        valid_until_ns=_optional_row_int(row, "valid_until_ns"),
        known_at_ns=row_int(row, "known_at_ns"),
        status=_parse_status(row_text(row, "status")),
        epoch=row_int(row, "epoch"),
    )


def _view_from_row(row: sqlite3.Row) -> StoredClaimView:
    return StoredClaimView(
        subject_id=row_text(row, "subject_id"),
        predicate=row_text(row, "predicate"),
        kind=row_text(row, "kind"),
        value=_decode_json(row_text(row, "value_json"), "value_json"),
        winning_claim_id=row_text(row, "winning_claim_id"),
        status=_parse_status(row_text(row, "status")),
        epoch=row_int(row, "epoch"),
    )


def _collapse_status_updates(
    updates: Mapping[str, ClaimStatus] | Sequence[tuple[str, ClaimStatus]],
) -> dict[str, ClaimStatus]:
    items = updates.items() if isinstance(updates, Mapping) else updates
    collapsed: dict[str, ClaimStatus] = {}
    for claim_id, target_status in items:
        existing = collapsed.get(claim_id)
        if existing is None or STATUS_RANK[target_status] > STATUS_RANK[existing]:
            collapsed[claim_id] = target_status
    return collapsed


def _claim_filter_clause(
    *,
    kind: str | None = None,
    subject_id: str | None = None,
    plugin_id: str | None = None,
    status: ClaimStatus | None = None,
    since_epoch: int | None = None,
    alias: str = "",
) -> tuple[str, list[object]]:
    prefix = f"{alias}." if alias else ""
    clauses: list[str] = []
    params: list[object] = []
    if kind is not None:
        clauses.append(f"{prefix}kind = ?")
        params.append(kind)
    if subject_id is not None:
        clauses.append(f"{prefix}subject_id = ?")
        params.append(subject_id)
    if plugin_id is not None:
        clauses.append(f"{prefix}plugin_id = ?")
        params.append(plugin_id)
    if status is not None:
        clauses.append(f"{prefix}status = ?")
        params.append(status)
    if since_epoch is not None:
        clauses.append(f"{prefix}epoch > ?")
        params.append(since_epoch)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _temporal_overlap_clause(
    mono_from_ns: int | None,
    mono_until_ns: int | None,
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if mono_from_ns is not None:
        clauses.append("(valid_until_ns IS NULL OR valid_until_ns >= ?)")
        params.append(mono_from_ns)
    if mono_until_ns is not None:
        clauses.append("valid_from_ns <= ?")
        params.append(mono_until_ns)
    if not clauses:
        return "", []
    return " AND " + " AND ".join(clauses), params


class ClaimGraphStore:
    """Transactional SQLite store for claims, dependency edges, status log, and views."""

    def __init__(self, connections: Connections) -> None:
        self._connections = connections

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Open a serialized write transaction over the shared connection pool."""
        with self._connections.transaction() as connection:
            yield connection

    @contextmanager
    def read_transaction(self) -> Iterator[sqlite3.Connection]:
        """Open a consistent WAL read snapshot over the shared connection pool."""
        with self._connections.read_transaction() as connection:
            yield connection

    def next_epoch(self, connection: sqlite3.Connection) -> int:
        """Allocate the next strictly monotonic write epoch inside an active transaction."""
        return self._max_epoch_conn(connection) + 1

    def current_epoch(self, *, connection: sqlite3.Connection | None = None) -> int:
        """Return the highest committed epoch across claim tables, or 0 if empty."""
        if connection is not None:
            return self._max_epoch_conn(connection)
        with self._connections.read_transaction() as conn:
            return self._max_epoch_conn(conn)

    @staticmethod
    def _max_epoch_conn(connection: sqlite3.Connection) -> int:
        row = connection.execute(
            """
            SELECT COALESCE(MAX(max_epoch), 0) AS epoch
            FROM (
                SELECT COALESCE(MAX(epoch), 0) AS max_epoch FROM claims
                UNION ALL
                SELECT COALESCE(MAX(epoch), 0) AS max_epoch FROM claim_status_log
                UNION ALL
                SELECT COALESCE(MAX(epoch), 0) AS max_epoch FROM claim_views
            )
            """
        ).fetchone()
        return 0 if row is None else row_int(row, "epoch")

    def insert_claims(
        self,
        claims: Sequence[PendingClaim],
        *,
        edges: Sequence[tuple[str, str]] = (),
        reason: str = "appended",
        epoch: int | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Insert claims, status-log rows, and dependency edges atomically."""
        if not claims and not edges:
            return ()
        if connection is not None:
            return self._insert_claims_conn(
                connection, claims, edges=edges, reason=reason, epoch=epoch
            )
        with self._connections.transaction() as conn:
            return self._insert_claims_conn(conn, claims, edges=edges, reason=reason, epoch=epoch)

    def _insert_claims_conn(
        self,
        connection: sqlite3.Connection,
        claims: Sequence[PendingClaim],
        *,
        edges: Sequence[tuple[str, str]],
        reason: str,
        epoch: int | None,
    ) -> tuple[ClaimView, ...]:
        write_epoch = self.next_epoch(connection) if epoch is None else epoch
        claim_rows = [
            (
                item.claim_id,
                item.kind,
                item.subject_id,
                item.predicate,
                _encode_json(item.object_value),
                item.plugin_id,
                item.plugin_version,
                item.confidence,
                _encode_json(list(item.evidence_refs)),
                item.event_time_ns,
                item.valid_from_ns,
                item.valid_until_ns,
                item.known_at_ns,
                item.status,
                write_epoch,
            )
            for item in claims
        ]
        if claim_rows:
            connection.executemany(
                f"INSERT INTO claims ({_CLAIM_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                claim_rows,
            )
            span_ref_rows = [
                (span_ref, item.claim_id)
                for item in claims
                for span_ref in _extract_claim_span_refs(item)
            ]
            if span_ref_rows:
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO claim_span_refs (span_id, claim_id)
                    VALUES (?, ?)
                    """,
                    span_ref_rows,
                )
            connection.executemany(
                """
                INSERT INTO claim_status_log (claim_id, status, epoch, reason)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        item.claim_id,
                        item.status,
                        write_epoch,
                        reason if item.status_reason is None else item.status_reason,
                    )
                    for item in claims
                ],
            )
            fts_candidates = [
                item for item in claims if item.status in {"active", "pending_confirmation"}
            ]
            if fts_candidates:
                cids = [item.claim_id for item in fts_candidates]
                rowid_by_cid: dict[str, int] = {}
                for batch, marks in batched_ids(cids):
                    for r in connection.execute(
                        f"SELECT rowid, claim_id FROM claims WHERE claim_id IN ({marks})",
                        tuple(batch),
                    ).fetchall():
                        rowid_by_cid[str(r[1])] = int(r[0])
                fts_rows = [
                    (rowid_by_cid[item.claim_id], *_fts_row_for_claim(item))
                    for item in fts_candidates
                    if item.claim_id in rowid_by_cid
                ]
                if fts_rows:
                    connection.executemany(
                        """
                        INSERT INTO claims_fts (
                            rowid, claim_id, span_id, subject_id, predicate, text
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        fts_rows,
                    )
        if edges:
            self._insert_edges_conn(connection, edges)
        return tuple(
            ClaimView(
                claim_id=item.claim_id,
                kind=item.kind,
                subject_id=item.subject_id,
                predicate=item.predicate,
                object_value=_decode_json(_encode_json(item.object_value), "object_json"),
                plugin_id=item.plugin_id,
                plugin_version=item.plugin_version,
                confidence=item.confidence,
                evidence_refs=item.evidence_refs,
                event_time_ns=item.event_time_ns,
                valid_from_ns=item.valid_from_ns,
                valid_until_ns=item.valid_until_ns,
                known_at_ns=item.known_at_ns,
                status=item.status,
                epoch=write_epoch,
            )
            for item in claims
        )

    def insert_edges(
        self,
        edges: Sequence[tuple[str, str]],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> int:
        """Insert `(parent_claim_id, child_claim_id)` dependency edges."""
        if not edges:
            return 0
        if connection is not None:
            return self._insert_edges_conn(connection, edges)
        with self._connections.transaction() as conn:
            return self._insert_edges_conn(conn, edges)

    @staticmethod
    def _insert_edges_conn(
        connection: sqlite3.Connection,
        edges: Sequence[tuple[str, str]],
    ) -> int:
        cursor = connection.executemany(
            "INSERT OR IGNORE INTO claim_edges (parent_claim_id, child_claim_id) VALUES (?, ?)",
            edges,
        )
        return max(cursor.rowcount, 0)

    def update_statuses(
        self,
        updates: Mapping[str, ClaimStatus] | Sequence[tuple[str, ClaimStatus]],
        *,
        reason: str,
        epoch: int | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[tuple[str, ClaimStatus], ...]:
        """Monotonically climb claim statuses and append corresponding `claim_status_log` rows."""
        collapsed = _collapse_status_updates(updates)
        if not collapsed:
            return ()
        if connection is not None:
            return self._update_statuses_conn(connection, collapsed, reason=reason, epoch=epoch)
        with self._connections.transaction() as conn:
            return self._update_statuses_conn(conn, collapsed, reason=reason, epoch=epoch)

    def _update_statuses_conn(
        self,
        connection: sqlite3.Connection,
        updates: Mapping[str, ClaimStatus],
        *,
        reason: str,
        epoch: int | None,
    ) -> tuple[tuple[str, ClaimStatus], ...]:
        write_epoch = self.next_epoch(connection) if epoch is None else epoch
        changed: list[tuple[str, ClaimStatus]] = []
        for claim_id in sorted(updates):
            target_status = updates[claim_id]
            target_rank = STATUS_RANK[target_status]
            cursor = connection.execute(
                f"""
                UPDATE claims
                SET status = ?, epoch = ?
                WHERE claim_id = ? AND ({_STATUS_CASE_SQL}) < ?
                """,
                (target_status, write_epoch, claim_id, target_rank),
            )
            if cursor.rowcount > 0:
                connection.execute(
                    """
                    INSERT INTO claim_status_log (claim_id, status, epoch, reason)
                    VALUES (?, ?, ?, ?)
                    """,
                    (claim_id, target_status, write_epoch, reason),
                )
                changed.append((claim_id, target_status))
        if changed and reason != "temporal_supersede":
            to_delete_fts = [
                cid
                for cid, new_status in changed
                if new_status not in {"contested", "pending_confirmation"}
            ]
            for batch, marks in batched_ids(to_delete_fts):
                rowids = [
                    (int(r[0]),)
                    for r in connection.execute(
                        f"SELECT rowid FROM claims WHERE claim_id IN ({marks})",
                        tuple(batch),
                    ).fetchall()
                ]
                if rowids:
                    connection.executemany(
                        "DELETE FROM claims_fts WHERE rowid = ?",
                        rowids,
                    )
        return tuple(changed)

    def close_valid_until(
        self,
        updates: Mapping[str, int],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> int:
        """Close open or later `valid_until_ns` bounds without mutating claim status or content."""
        if not updates:
            return 0
        if connection is not None:
            return self._close_valid_until_conn(connection, updates)
        with self._connections.transaction() as conn:
            return self._close_valid_until_conn(conn, updates)

    @staticmethod
    def _close_valid_until_conn(
        connection: sqlite3.Connection,
        updates: Mapping[str, int],
    ) -> int:
        changed = 0
        for claim_id in sorted(updates):
            new_until = updates[claim_id]
            cursor = connection.execute(
                """
                UPDATE claims
                SET valid_until_ns = ?
                WHERE claim_id = ?
                  AND valid_from_ns <= ?
                  AND (valid_until_ns IS NULL OR valid_until_ns > ?)
                """,
                (new_until, claim_id, new_until, new_until),
            )
            changed += max(cursor.rowcount, 0)
        return changed

    def reopen_valid_until(
        self,
        claim_ids: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> int:
        """Reopen `valid_until_ns = NULL` when a superseding claim is revoked or retracted."""
        unique_ids = sorted(set(claim_ids))
        if not unique_ids:
            return 0
        if connection is not None:
            return self._reopen_valid_until_conn(connection, unique_ids)
        with self._connections.transaction() as conn:
            return self._reopen_valid_until_conn(conn, unique_ids)

    @staticmethod
    def _reopen_valid_until_conn(
        connection: sqlite3.Connection,
        claim_ids: Sequence[str],
    ) -> int:
        changed = 0
        for batch, marks in batched_ids(claim_ids):
            cursor = connection.execute(
                f"UPDATE claims SET valid_until_ns = NULL WHERE claim_id IN ({marks})",
                tuple(batch),
            )
            changed += max(cursor.rowcount, 0)
        return changed

    def latest_status_reasons(
        self,
        claim_ids: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, str]:
        """Return the latest `claim_status_log.reason` for each requested `claim_id`."""
        unique_ids = sorted(set(claim_ids))
        if not unique_ids:
            return {}
        if connection is not None:
            return self._latest_status_reasons_conn(connection, unique_ids)
        with self._connections.read_transaction() as conn:
            return self._latest_status_reasons_conn(conn, unique_ids)

    @staticmethod
    def _latest_status_reasons_conn(
        connection: sqlite3.Connection,
        claim_ids: Sequence[str],
    ) -> dict[str, str]:
        reasons: dict[str, str] = {}
        for batch, marks in batched_ids(claim_ids):
            rows = connection.execute(
                f"""
                SELECT l.claim_id, l.reason
                FROM claim_status_log AS l
                JOIN (
                    SELECT claim_id, MAX(log_id) AS max_id
                    FROM claim_status_log
                    WHERE claim_id IN ({marks})
                    GROUP BY claim_id
                ) AS latest ON latest.max_id = l.log_id
                """,
                tuple(batch),
            ).fetchall()
            for row in rows:
                reasons[row_text(row, "claim_id")] = row_text(row, "reason")
        return reasons

    def restore_claims(
        self,
        claim_ids: Sequence[str],
        *,
        reason: str,
        epoch: int | None = None,
        allowed_prior_reasons: frozenset[str] = frozenset(
            {"temporal_supersede", "temporal_superseded_on_arrival", "dependent:temporal_supersede"}
        ),
        connection: sqlite3.Connection | None = None,
    ) -> tuple[str, ...]:
        """Restore temporal-superseded claims back to `active` and re-index in `claims_fts`."""
        unique_ids = sorted(set(claim_ids))
        if not unique_ids:
            return ()
        if connection is not None:
            return self._restore_claims_conn(
                connection,
                unique_ids,
                reason=reason,
                epoch=epoch,
                allowed_prior_reasons=allowed_prior_reasons,
            )
        with self._connections.transaction() as conn:
            return self._restore_claims_conn(
                conn,
                unique_ids,
                reason=reason,
                epoch=epoch,
                allowed_prior_reasons=allowed_prior_reasons,
            )

    def _restore_claims_conn(
        self,
        connection: sqlite3.Connection,
        claim_ids: Sequence[str],
        *,
        reason: str,
        epoch: int | None,
        allowed_prior_reasons: frozenset[str],
    ) -> tuple[str, ...]:
        prior_reasons = self._latest_status_reasons_conn(connection, claim_ids)
        eligible = [cid for cid in claim_ids if prior_reasons.get(cid) in allowed_prior_reasons]
        if not eligible:
            return ()
        write_epoch = self.next_epoch(connection) if epoch is None else epoch
        claims = self._fetch_claims_conn(connection, eligible)
        restored: list[str] = []
        fts_rows: list[tuple[str, str, str, str, str]] = []
        for claim in claims:
            if claim.status != "retracted":
                continue
            cursor = connection.execute(
                """
                UPDATE claims
                SET status = 'active', epoch = ?
                WHERE claim_id = ? AND status = 'retracted'
                """,
                (write_epoch, claim.claim_id),
            )
            if cursor.rowcount > 0:
                connection.execute(
                    """
                    INSERT INTO claim_status_log (claim_id, status, epoch, reason)
                    VALUES (?, 'active', ?, ?)
                    """,
                    (claim.claim_id, write_epoch, reason),
                )
                restored.append(claim.claim_id)
                fts_rows.append(
                    _fts_row_for_claim(
                        PendingClaim(
                            claim_id=claim.claim_id,
                            kind=claim.kind,
                            subject_id=claim.subject_id,
                            predicate=claim.predicate,
                            object_value=claim.object_value,
                            plugin_id=claim.plugin_id,
                            plugin_version=claim.plugin_version,
                            confidence=claim.confidence,
                            evidence_refs=claim.evidence_refs,
                            valid_from_ns=claim.valid_from_ns,
                            valid_until_ns=claim.valid_until_ns,
                            known_at_ns=claim.known_at_ns,
                            status="active",
                        )
                    )
                )
        if fts_rows:
            connection.executemany(
                """
                INSERT INTO claims_fts (claim_id, span_id, subject_id, predicate, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                fts_rows,
            )
        return tuple(restored)

    def fetch_claims(
        self,
        claim_ids: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch claims by ID in deterministic `claim_id` order."""
        unique_ids = sorted(set(claim_ids))
        if not unique_ids:
            return ()
        if connection is not None:
            return self._fetch_claims_conn(connection, unique_ids)
        with self._connections.read_transaction() as conn:
            return self._fetch_claims_conn(conn, unique_ids)

    @staticmethod
    def _fetch_claims_conn(
        connection: sqlite3.Connection,
        claim_ids: Sequence[str],
    ) -> tuple[ClaimView, ...]:
        results: list[ClaimView] = []
        for batch, marks in batched_ids(claim_ids):
            rows = connection.execute(
                f"SELECT {_CLAIM_COLUMNS} FROM claims WHERE claim_id IN ({marks})",
                tuple(batch),
            ).fetchall()
            results.extend(_claim_from_row(row) for row in rows)
        results.sort(key=lambda item: item.claim_id)
        return tuple(results)

    def fetch_claims_by_plugin(
        self,
        plugin_id: str,
        *,
        plugin_version: str | None = None,
        exclude_statuses: Sequence[ClaimStatus] = (),
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch claims emitted by one plugin (and optional version) via `claims_plugin_idx`."""
        if connection is not None:
            return self._fetch_claims_by_plugin_conn(
                connection,
                plugin_id,
                plugin_version=plugin_version,
                exclude_statuses=exclude_statuses,
            )
        with self._connections.read_transaction() as conn:
            return self._fetch_claims_by_plugin_conn(
                conn,
                plugin_id,
                plugin_version=plugin_version,
                exclude_statuses=exclude_statuses,
            )

    @staticmethod
    def _fetch_claims_by_plugin_conn(
        connection: sqlite3.Connection,
        plugin_id: str,
        *,
        plugin_version: str | None,
        exclude_statuses: Sequence[ClaimStatus],
    ) -> tuple[ClaimView, ...]:
        clauses = ["plugin_id = ?"]
        params: list[object] = [plugin_id]
        if plugin_version is not None:
            clauses.append("plugin_version = ?")
            params.append(plugin_version)
        if exclude_statuses:
            marks = ", ".join("?" for _ in exclude_statuses)
            clauses.append(f"status NOT IN ({marks})")
            params.extend(exclude_statuses)
        rows = connection.execute(
            f"""
            SELECT {_CLAIM_COLUMNS}
            FROM claims
            WHERE {" AND ".join(clauses)}
            ORDER BY claim_id
            """,
            tuple(params),
        ).fetchall()
        return tuple(_claim_from_row(row) for row in rows)

    def fetch_claims_for_keys(
        self,
        keys: Sequence[tuple[str, str]],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch all claims for the exact `(subject_id, predicate)` keys via `claims_key_idx`."""
        unique_keys = sorted(set(keys))
        if not unique_keys:
            return ()
        if connection is not None:
            return self._fetch_claims_for_keys_conn(connection, unique_keys)
        with self._connections.read_transaction() as conn:
            return self._fetch_claims_for_keys_conn(conn, unique_keys)

    @staticmethod
    def _fetch_claims_for_keys_conn(
        connection: sqlite3.Connection,
        keys: Sequence[tuple[str, str]],
    ) -> tuple[ClaimView, ...]:
        results: list[ClaimView] = []
        for subject_id, predicate in keys:
            rows = connection.execute(
                f"""
                SELECT {_CLAIM_COLUMNS}
                FROM claims
                WHERE subject_id = ? AND predicate = ?
                ORDER BY claim_id
                """,
                (subject_id, predicate),
            ).fetchall()
            results.extend(_claim_from_row(row) for row in rows)
        return tuple(results)

    def fetch_claims_for_subjects(
        self,
        subject_ids: Sequence[str],
        *,
        status: ClaimStatus | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch claims for specific `subject_id` values via `claims_key_idx`."""
        unique_subjects = sorted(set(subject_ids))
        if not unique_subjects:
            return ()
        if connection is not None:
            return self._fetch_claims_for_subjects_conn(connection, unique_subjects, status=status)
        with self._connections.read_transaction() as conn:
            return self._fetch_claims_for_subjects_conn(conn, unique_subjects, status=status)

    @staticmethod
    def _fetch_claims_for_subjects_conn(
        connection: sqlite3.Connection,
        subject_ids: Sequence[str],
        *,
        status: ClaimStatus | None,
    ) -> tuple[ClaimView, ...]:
        results: list[ClaimView] = []
        status_sql = " AND status = ?" if status is not None else ""
        for batch, marks in batched_ids(subject_ids):
            params: list[object] = list(batch)
            if status is not None:
                params.append(status)
            rows = connection.execute(
                f"SELECT {_CLAIM_COLUMNS} FROM claims INDEXED BY claims_key_idx "
                f"WHERE subject_id IN ({marks}){status_sql}",
                tuple(params),
            ).fetchall()
            results.extend(_claim_from_row(row) for row in rows)
        results.sort(key=lambda item: item.claim_id)
        return tuple(results)

    def fetch_active_claims_for_recall(
        self,
        *,
        mono_from_ns: int | None = None,
        mono_until_ns: int | None = None,
        subjects: Sequence[str] = (),
        kinds: Sequence[str] = (),
        fts_claim_ids: Sequence[str] = (),
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch active claims matching recall cues via indexed SQL lookups."""
        if connection is not None:
            return self._fetch_active_claims_for_recall_conn(
                connection,
                mono_from_ns=mono_from_ns,
                mono_until_ns=mono_until_ns,
                subjects=subjects,
                kinds=kinds,
                fts_claim_ids=fts_claim_ids,
            )
        with self._connections.read_transaction() as conn:
            return self._fetch_active_claims_for_recall_conn(
                conn,
                mono_from_ns=mono_from_ns,
                mono_until_ns=mono_until_ns,
                subjects=subjects,
                kinds=kinds,
                fts_claim_ids=fts_claim_ids,
            )

    @staticmethod
    def _fetch_active_claims_for_recall_conn(
        connection: sqlite3.Connection,
        *,
        mono_from_ns: int | None,
        mono_until_ns: int | None,
        subjects: Sequence[str],
        kinds: Sequence[str],
        fts_claim_ids: Sequence[str],
    ) -> tuple[ClaimView, ...]:
        unique_claim_ids = sorted(set(fts_claim_ids))
        unique_subjects = sorted(set(subjects))
        unique_kinds = sorted(set(kinds))
        temp_sql, temp_params = _temporal_overlap_clause(mono_from_ns, mono_until_ns)
        by_id: dict[str, ClaimView] = {}

        def _collect(sql: str, params: Sequence[object]) -> None:
            for row in connection.execute(sql, tuple(params)).fetchall():
                claim = _claim_from_row(row)
                by_id.setdefault(claim.claim_id, claim)

        for batch, marks in batched_ids(unique_claim_ids):
            _collect(
                f"SELECT {_CLAIM_COLUMNS} FROM claims "
                f"WHERE claim_id IN ({marks}) AND status = 'active'",
                batch,
            )
        for batch, marks in batched_ids(unique_subjects):
            _collect(
                f"SELECT {_CLAIM_COLUMNS} FROM claims INDEXED BY claims_key_idx "
                f"WHERE subject_id IN ({marks}) AND status = 'active'",
                batch,
            )
        for batch, marks in batched_ids(unique_kinds):
            _collect(
                f"SELECT {_CLAIM_COLUMNS} FROM claims INDEXED BY claims_kind_valid_idx "
                f"WHERE kind IN ({marks}) AND status = 'active'",
                batch,
            )
        if temp_sql:
            _collect(
                f"SELECT {_CLAIM_COLUMNS} FROM claims INDEXED BY claims_status_valid_idx "
                f"WHERE status = 'active'{temp_sql}",
                temp_params,
            )
        return tuple(by_id[cid] for cid in sorted(by_id))

    def fetch_claims_by_predicate_window(
        self,
        predicates: Sequence[str],
        *,
        mono_from_ns: int | None = None,
        mono_until_ns: int | None = None,
        status: ClaimStatus | None = "active",
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch claims matching `predicates` and optional status/temporal window via index."""
        unique_predicates = sorted(set(predicates))
        if not unique_predicates:
            return ()
        if connection is not None:
            return self._fetch_claims_by_predicate_window_conn(
                connection,
                unique_predicates,
                mono_from_ns=mono_from_ns,
                mono_until_ns=mono_until_ns,
                status=status,
            )
        with self._connections.read_transaction() as conn:
            return self._fetch_claims_by_predicate_window_conn(
                conn,
                unique_predicates,
                mono_from_ns=mono_from_ns,
                mono_until_ns=mono_until_ns,
                status=status,
            )

    @staticmethod
    def _fetch_claims_by_predicate_window_conn(
        connection: sqlite3.Connection,
        predicates: Sequence[str],
        *,
        mono_from_ns: int | None,
        mono_until_ns: int | None,
        status: ClaimStatus | None,
    ) -> tuple[ClaimView, ...]:
        temp_sql, temp_params = _temporal_overlap_clause(mono_from_ns, mono_until_ns)
        status_sql = " AND status = ?" if status is not None else ""
        results: list[ClaimView] = []
        for batch, marks in batched_ids(predicates):
            params: list[object] = list(batch)
            if status is not None:
                params.append(status)
            params.extend(temp_params)
            rows = connection.execute(
                f"SELECT {_CLAIM_COLUMNS} FROM claims INDEXED BY claims_predicate_status_valid_idx "
                f"WHERE predicate IN ({marks}){status_sql}{temp_sql}",
                tuple(params),
            ).fetchall()
            results.extend(_claim_from_row(row) for row in rows)
        results.sort(key=lambda item: item.claim_id)
        return tuple(results)

    def list_active_candidate_links(
        self,
        subjects: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch active `candidate_link` / `candidate_same_as` claims involving `subjects`."""
        subject_set = {item.strip() for item in subjects if item.strip()}
        if not subject_set:
            return ()
        if connection is not None:
            return self._list_active_candidate_links_conn(connection, subject_set)
        with self._connections.read_transaction() as conn:
            return self._list_active_candidate_links_conn(conn, subject_set)

    @staticmethod
    def _list_active_candidate_links_conn(
        connection: sqlite3.Connection,
        subject_set: set[str],
    ) -> tuple[ClaimView, ...]:
        by_id: dict[str, ClaimView] = {}
        marks = ", ".join("?" for _ in _CANDIDATE_LINK_PREDICATES)
        subj_list = sorted(subject_set)
        subj_marks = ", ".join("?" for _ in subj_list)
        pred_rows = connection.execute(
            f"""
            SELECT {_CLAIM_COLUMNS}
            FROM claims INDEXED BY claims_predicate_status_valid_idx
            WHERE predicate IN ({marks}) AND status = 'active'
            """,
            _CANDIDATE_LINK_PREDICATES,
        ).fetchall()
        kind_rows = connection.execute(
            f"""
            SELECT {_CLAIM_COLUMNS}
            FROM claims INDEXED BY claims_kind_valid_idx
            WHERE kind = 'candidate_link' AND status = 'active' AND subject_id IN ({subj_marks})
            """,
            tuple(subj_list),
        ).fetchall()
        for row in (*pred_rows, *kind_rows):
            claim = _claim_from_row(row)
            if claim.claim_id in by_id:
                continue
            if claim.subject_id in subject_set or bool(
                _candidate_link_targets(claim.object_value) & subject_set
            ):
                by_id[claim.claim_id] = claim
        return tuple(by_id[cid] for cid in sorted(by_id))

    def fetch_children_edges(
        self,
        parent_claim_ids: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Return `{parent_claim_id: (child_claim_id, ...)}` via `claim_edges_parent_idx`."""
        unique_parents = sorted(set(parent_claim_ids))
        if not unique_parents:
            return {}
        if connection is not None:
            return self._fetch_children_edges_conn(connection, unique_parents)
        with self._connections.read_transaction() as conn:
            return self._fetch_children_edges_conn(conn, unique_parents)

    @staticmethod
    def _fetch_children_edges_conn(
        connection: sqlite3.Connection,
        parent_claim_ids: Sequence[str],
    ) -> dict[str, tuple[str, ...]]:
        grouped: dict[str, list[str]] = {}
        for batch, marks in batched_ids(parent_claim_ids):
            rows = connection.execute(
                f"""
                SELECT parent_claim_id, child_claim_id
                FROM claim_edges
                WHERE parent_claim_id IN ({marks})
                ORDER BY parent_claim_id, child_claim_id
                """,
                tuple(batch),
            ).fetchall()
            for row in rows:
                grouped.setdefault(row_text(row, "parent_claim_id"), []).append(
                    row_text(row, "child_claim_id")
                )
        return {parent: tuple(children) for parent, children in grouped.items()}

    def fetch_parent_statuses(
        self,
        child_claim_ids: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, dict[str, ClaimStatus]]:
        """Return `{child_claim_id: {parent_claim_id: parent_status}}` via `claim_edges_child_idx`."""
        unique_children = sorted(set(child_claim_ids))
        if not unique_children:
            return {}
        if connection is not None:
            return self._fetch_parent_statuses_conn(connection, unique_children)
        with self._connections.read_transaction() as conn:
            return self._fetch_parent_statuses_conn(conn, unique_children)

    @staticmethod
    def _fetch_parent_statuses_conn(
        connection: sqlite3.Connection,
        child_claim_ids: Sequence[str],
    ) -> dict[str, dict[str, ClaimStatus]]:
        result: dict[str, dict[str, ClaimStatus]] = {cid: {} for cid in child_claim_ids}
        for batch, marks in batched_ids(child_claim_ids):
            rows = connection.execute(
                f"""
                SELECT e.child_claim_id, e.parent_claim_id, c.status
                FROM claim_edges AS e
                JOIN claims AS c ON c.claim_id = e.parent_claim_id
                WHERE e.child_claim_id IN ({marks})
                ORDER BY e.child_claim_id, e.parent_claim_id
                """,
                tuple(batch),
            ).fetchall()
            for row in rows:
                child_id = row_text(row, "child_claim_id")
                parent_id = row_text(row, "parent_claim_id")
                result.setdefault(child_id, {})[parent_id] = _parse_status(row_text(row, "status"))
        return result

    def upsert_claim_views(
        self,
        views: Sequence[StoredClaimView],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> None:
        """Persist materialized winning views in `claim_views`."""
        if not views:
            return
        if connection is not None:
            self._upsert_claim_views_conn(connection, views)
            return
        with self._connections.transaction() as conn:
            self._upsert_claim_views_conn(conn, views)

    @staticmethod
    def _upsert_claim_views_conn(
        connection: sqlite3.Connection,
        views: Sequence[StoredClaimView],
    ) -> None:
        connection.executemany(
            """
            INSERT INTO claim_views (
                subject_id, predicate, kind, value_json, winning_claim_id, status, epoch
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (subject_id, predicate) DO UPDATE SET
                kind = excluded.kind,
                value_json = excluded.value_json,
                winning_claim_id = excluded.winning_claim_id,
                status = excluded.status,
                epoch = excluded.epoch
            """,
            [
                (
                    view.subject_id,
                    view.predicate,
                    view.kind,
                    _encode_json(view.value),
                    view.winning_claim_id,
                    view.status,
                    view.epoch,
                )
                for view in views
            ],
        )

    def read_claim_view(
        self,
        subject_id: str,
        predicate: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> StoredClaimView | None:
        """Read one materialized view row from `claim_views`."""
        if connection is not None:
            return self._read_claim_view_conn(connection, subject_id, predicate)
        with self._connections.read_transaction() as conn:
            return self._read_claim_view_conn(conn, subject_id, predicate)

    @staticmethod
    def _read_claim_view_conn(
        connection: sqlite3.Connection,
        subject_id: str,
        predicate: str,
    ) -> StoredClaimView | None:
        row = connection.execute(
            """
            SELECT subject_id, predicate, kind, value_json, winning_claim_id, status, epoch
            FROM claim_views
            WHERE subject_id = ? AND predicate = ?
            """,
            (subject_id, predicate),
        ).fetchone()
        return None if row is None else _view_from_row(row)

    def list_claim_views(
        self,
        *,
        subject_id: str | None = None,
        predicate: str | None = None,
        status: ClaimStatus | None = None,
        kind: str | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[StoredClaimView, ...]:
        """List materialized rows from `claim_views` with optional exact filters."""
        if connection is not None:
            return self._list_claim_views_conn(
                connection, subject_id=subject_id, predicate=predicate, status=status, kind=kind
            )
        with self._connections.read_transaction() as conn:
            return self._list_claim_views_conn(
                conn, subject_id=subject_id, predicate=predicate, status=status, kind=kind
            )

    @staticmethod
    def _list_claim_views_conn(
        connection: sqlite3.Connection,
        *,
        subject_id: str | None,
        predicate: str | None,
        status: ClaimStatus | None,
        kind: str | None,
    ) -> tuple[StoredClaimView, ...]:
        clauses: list[str] = []
        params: list[object] = []
        if subject_id is not None:
            clauses.append("subject_id = ?")
            params.append(subject_id)
        if predicate is not None:
            clauses.append("predicate = ?")
            params.append(predicate)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = connection.execute(
            f"""
            SELECT subject_id, predicate, kind, value_json, winning_claim_id, status, epoch
            FROM claim_views
            {where_sql}
            ORDER BY subject_id, predicate
            """,
            tuple(params),
        ).fetchall()
        return tuple(_view_from_row(row) for row in rows)

    def list_active_claims(
        self,
        *,
        kind: str | None = None,
        subject_id: str | None = None,
        plugin_id: str | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """List active claims with optional kind, subject, or plugin filters."""
        return self.query_claims(
            kind=kind,
            subject_id=subject_id,
            plugin_id=plugin_id,
            status="active",
            connection=connection,
        )

    def query_claims(
        self,
        *,
        kind: str | None = None,
        subject_id: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
        span_id: str | None = None,
        since_epoch: int | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query claims using exact optional filters in deterministic `claim_id` order."""
        if connection is not None:
            return self._query_claims_conn(
                connection,
                kind=kind,
                subject_id=subject_id,
                plugin_id=plugin_id,
                status=status,
                span_id=span_id,
                since_epoch=since_epoch,
            )
        with self._connections.read_transaction() as conn:
            return self._query_claims_conn(
                conn,
                kind=kind,
                subject_id=subject_id,
                plugin_id=plugin_id,
                status=status,
                span_id=span_id,
                since_epoch=since_epoch,
            )

    def query_claims_for_subjects(
        self,
        subject_ids: Sequence[str],
        *,
        kind: str | None = None,
        plugin_id: str | None = None,
        status: ClaimStatus | None = None,
    ) -> tuple[ClaimView, ...]:
        """Query claims for many subjects without one SQLite transaction per subject."""
        ids = tuple(dict.fromkeys(subject_ids))
        if not ids:
            return ()
        claims: list[ClaimView] = []
        with self._connections.read_transaction() as connection:
            for batch, placeholders in batched_ids(ids):
                clauses = ["subject_id IN (" + placeholders + ")"]
                params: list[object] = list(batch)
                if kind is not None:
                    clauses.append("kind = ?")
                    params.append(kind)
                if plugin_id is not None:
                    clauses.append("plugin_id = ?")
                    params.append(plugin_id)
                if status is not None:
                    clauses.append("status = ?")
                    params.append(status)
                rows = connection.execute(
                    f"""
                    SELECT {_CLAIM_COLUMNS}
                    FROM claims
                    WHERE {" AND ".join(clauses)}
                    ORDER BY claim_id
                    """,
                    tuple(params),
                ).fetchall()
                claims.extend(_claim_from_row(row) for row in rows)
        claims.sort(key=lambda claim: claim.claim_id)
        return tuple(claims)

    @staticmethod
    def _query_claims_conn(
        connection: sqlite3.Connection,
        *,
        kind: str | None,
        subject_id: str | None,
        plugin_id: str | None,
        status: ClaimStatus | None,
        span_id: str | None = None,
        since_epoch: int | None = None,
    ) -> tuple[ClaimView, ...]:
        if span_id is not None:
            where_sql, params = _claim_filter_clause(
                kind=kind,
                subject_id=subject_id,
                plugin_id=plugin_id,
                status=status,
                since_epoch=since_epoch,
                alias="c",
            )
            prefixed_cols = ", ".join(f"c.{col.strip()}" for col in _CLAIM_COLUMNS.split(","))
            extra = "AND" if where_sql else "WHERE"
            rows = connection.execute(
                f"""
                SELECT {prefixed_cols}
                FROM claim_span_refs AS csr
                JOIN claims AS c ON c.claim_id = csr.claim_id
                {where_sql} {extra} csr.span_id = ?
                ORDER BY c.claim_id
                """,
                (*params, span_id),
            ).fetchall()
            return tuple(_claim_from_row(row) for row in rows)
        where_sql, params = _claim_filter_clause(
            kind=kind,
            subject_id=subject_id,
            plugin_id=plugin_id,
            status=status,
            since_epoch=since_epoch,
        )
        order_clause = (
            "ORDER BY epoch, claim_id" if since_epoch is not None else "ORDER BY claim_id"
        )
        rows = connection.execute(
            f"SELECT {_CLAIM_COLUMNS} FROM claims {where_sql} {order_clause}",
            tuple(params),
        ).fetchall()
        return tuple(_claim_from_row(row) for row in rows)

    def search_fts(
        self,
        query_text: str,
        *,
        limit: int = 50,
        include_history: bool = False,
        connection: sqlite3.Connection | None = None,
    ) -> list[tuple[str, str, float]]:
        """Search claims in `claims_fts` via Unicode61 FTS5 and BM25 ranking."""
        if limit <= 0:
            return []
        unique_tokens = tuple(dict.fromkeys(tokenize_unicode_text(query_text)))
        tokens = unique_tokens[-256:] if len(unique_tokens) > 256 else unique_tokens
        if not tokens:
            return []
        match_expr = " OR ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)
        if connection is not None:
            return self._search_fts_conn(
                connection, match_expr, limit=limit, include_history=include_history
            )
        with self._connections.read_transaction() as conn:
            return self._search_fts_conn(
                conn, match_expr, limit=limit, include_history=include_history
            )

    @staticmethod
    def _search_fts_conn(
        connection: sqlite3.Connection,
        match_expr: str,
        *,
        limit: int,
        include_history: bool = False,
    ) -> list[tuple[str, str, float]]:
        status_filter = "" if include_history else " AND c.status = 'active'"
        rows = connection.execute(
            f"""
            SELECT f.claim_id, f.span_id, -bm25(claims_fts) AS score
            FROM claims_fts AS f
            JOIN claims AS c ON c.claim_id = f.claim_id
            WHERE claims_fts MATCH ?{status_filter}
            ORDER BY bm25(claims_fts) ASC, f.claim_id ASC
            LIMIT ?
            """,
            (match_expr, limit),
        ).fetchall()
        return [
            (row_text(row, "claim_id"), row_text(row, "span_id"), max(0.0, row_float(row, "score")))
            for row in rows
        ]

    def get_claims_by_ids(
        self,
        claim_ids: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch claims by primary key without scanning the claims table."""
        unique_ids = sorted({cid.strip() for cid in claim_ids if cid.strip()})
        if not unique_ids:
            return ()
        marks = ", ".join("?" for _ in unique_ids)
        sql = f"SELECT {_CLAIM_COLUMNS} FROM claims WHERE claim_id IN ({marks}) ORDER BY claim_id"
        if connection is not None:
            rows = connection.execute(sql, tuple(unique_ids)).fetchall()
            return tuple(_claim_from_row(row) for row in rows)
        with self._connections.read_transaction() as conn:
            rows = conn.execute(sql, tuple(unique_ids)).fetchall()
        return tuple(_claim_from_row(row) for row in rows)

    def list_active_identity_claims(
        self,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimView, ...]:
        """Fetch active identity claims (excluding non-merging candidate links) via indexes."""
        if connection is not None:
            return self._list_active_identity_claims_conn(connection)
        with self._connections.read_transaction() as conn:
            return self._list_active_identity_claims_conn(conn)

    @staticmethod
    def _list_active_identity_claims_conn(
        connection: sqlite3.Connection,
    ) -> tuple[ClaimView, ...]:
        rows = connection.execute(
            f"""
            SELECT {_CLAIM_COLUMNS}
            FROM (
                SELECT {_CLAIM_COLUMNS}
                FROM claims
                WHERE status = 'active'
                  AND kind = 'identity_binding'
                  AND predicate NOT IN ('candidate_link', 'candidate_same_as')
                UNION
                SELECT {_CLAIM_COLUMNS}
                FROM claims
                WHERE status = 'active'
                  AND predicate IN ('same_as', 'observed_as')
            )
            ORDER BY claim_id
            """
        ).fetchall()
        return tuple(_claim_from_row(row) for row in rows)

    def list_status_log(
        self,
        *,
        claim_id: str | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[ClaimStatusLogEntry, ...]:
        """List append-only status transitions from `claim_status_log`."""
        if connection is not None:
            return self._list_status_log_conn(connection, claim_id=claim_id)
        with self._connections.read_transaction() as conn:
            return self._list_status_log_conn(conn, claim_id=claim_id)

    @staticmethod
    def _list_status_log_conn(
        connection: sqlite3.Connection,
        *,
        claim_id: str | None,
    ) -> tuple[ClaimStatusLogEntry, ...]:
        if claim_id is None:
            rows = connection.execute(
                "SELECT log_id, claim_id, status, epoch, reason FROM claim_status_log ORDER BY log_id"
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT log_id, claim_id, status, epoch, reason
                FROM claim_status_log
                WHERE claim_id = ?
                ORDER BY log_id
                """,
                (claim_id,),
            ).fetchall()
        return tuple(
            ClaimStatusLogEntry(
                log_id=row_int(row, "log_id"),
                claim_id=row_text(row, "claim_id"),
                status=_parse_status(row_text(row, "status")),
                epoch=row_int(row, "epoch"),
                reason=row_text(row, "reason"),
            )
            for row in rows
        )

    def count_claims(
        self,
        *,
        status: ClaimStatus | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> int:
        """Count persisted claims, optionally filtered by status."""
        if connection is not None:
            return self._count_claims_conn(connection, status=status)
        with self._connections.read_transaction() as conn:
            return self._count_claims_conn(conn, status=status)

    @staticmethod
    def _count_claims_conn(
        connection: sqlite3.Connection,
        *,
        status: ClaimStatus | None,
    ) -> int:
        if status is None:
            row = connection.execute("SELECT COUNT(*) AS cnt FROM claims").fetchone()
        else:
            row = connection.execute(
                "SELECT COUNT(*) AS cnt FROM claims WHERE status = ?",
                (status,),
            ).fetchone()
        return 0 if row is None else row_int(row, "cnt")

    def evidence_refs_exist(
        self,
        refs: Sequence[str],
        *,
        connection: sqlite3.Connection | None = None,
    ) -> set[str]:
        """Return the subset of ``refs`` present in `event_spans`, `evidence_blobs`, or `claims`."""
        unique = tuple(dict.fromkeys(r for r in refs if r))
        if not unique:
            return set()
        if connection is not None:
            return self._evidence_refs_exist_conn(connection, unique)
        with self._connections.read_transaction() as conn:
            return self._evidence_refs_exist_conn(conn, unique)

    @staticmethod
    def _classify_evidence_refs(
        refs: Sequence[str],
    ) -> tuple[
        dict[str, list[str]],
        dict[str, list[str]],
        dict[str, list[str]],
        dict[tuple[str, str], list[str]],
        dict[str, list[str]],
    ]:
        span_refs: dict[str, list[str]] = {}
        blob_refs: dict[str, list[str]] = {}
        claim_refs: dict[str, list[str]] = {}
        channel_refs: dict[tuple[str, str], list[str]] = {}
        untyped_refs: dict[str, list[str]] = {}
        for ref in refs:
            if ref.startswith("span:"):
                span_refs.setdefault(ref[5:], []).append(ref)
            elif ref.startswith("blob:"):
                blob_refs.setdefault(ref[5:], []).append(ref)
            elif ref.startswith("claim:"):
                claim_refs.setdefault(ref[6:], []).append(ref)
            elif ":" in ref:
                left, right = ref.split(":", 1)
                if left and right:
                    channel_refs.setdefault((left, right), []).append(ref)
            else:
                untyped_refs.setdefault(ref, []).append(ref)
        return span_refs, blob_refs, claim_refs, channel_refs, untyped_refs

    @staticmethod
    def _match_table_refs(
        connection: sqlite3.Connection,
        mapping: Mapping[str, list[str]],
        table: str,
        column: str,
        *,
        extra_where: str = "",
    ) -> tuple[set[str], set[str]]:
        matched_refs: set[str] = set()
        matched_keys: set[str] = set()
        if not mapping:
            return matched_refs, matched_keys
        for batch, marks in batched_ids(list(mapping)):
            rows = connection.execute(
                f"SELECT {column} FROM {table} WHERE {column} IN ({marks}){extra_where}",
                tuple(batch),
            ).fetchall()
            for row in rows:
                key = row_text(row, column)
                matched_keys.add(key)
                matched_refs.update(mapping[key])
        return matched_refs, matched_keys

    @staticmethod
    def _match_channel_refs(
        connection: sqlite3.Connection,
        channel_refs: Mapping[tuple[str, str], list[str]],
    ) -> set[str]:
        if not channel_refs:
            return set()
        span_ids = list({sid for sid, _ in channel_refs})
        valid_pairs: set[tuple[str, str]] = set()
        for batch, marks in batched_ids(span_ids):
            for sql in (
                f"SELECT span_id, channel_id FROM span_blobs WHERE span_id IN ({marks})",
                f"SELECT span_id, channel_id FROM channel_rollups WHERE span_id IN ({marks})",
            ):
                for row in connection.execute(sql, tuple(batch)).fetchall():
                    valid_pairs.add((row_text(row, "span_id"), row_text(row, "channel_id")))
        found: set[str] = set()
        for pair, orig_list in channel_refs.items():
            if pair in valid_pairs:
                found.update(orig_list)
        return found

    @classmethod
    def _evidence_refs_exist_conn(
        cls,
        connection: sqlite3.Connection,
        refs: Sequence[str],
    ) -> set[str]:
        span_refs, blob_refs, claim_refs, channel_refs, untyped_refs = cls._classify_evidence_refs(
            refs
        )
        found_refs: set[str] = set()
        for mapping, table, column, extra_where in (
            (span_refs, "event_spans", "span_id", ""),
            (blob_refs, "evidence_blobs", "blob_id", ""),
            (claim_refs, "claims", "claim_id", " AND status = 'active'"),
        ):
            hits, _ = cls._match_table_refs(
                connection, mapping, table, column, extra_where=extra_where
            )
            found_refs.update(hits)
        found_refs.update(cls._match_channel_refs(connection, channel_refs))

        remaining = dict(untyped_refs)
        for table, column, extra_where in (
            ("event_spans", "span_id", ""),
            ("evidence_blobs", "blob_id", ""),
            ("claims", "claim_id", " AND status = 'active'"),
        ):
            if not remaining:
                break
            hits, hit_keys = cls._match_table_refs(
                connection, remaining, table, column, extra_where=extra_where
            )
            found_refs.update(hits)
            for key in hit_keys:
                remaining.pop(key, None)
        return found_refs

    def fetch_latest_prior_place_claim(
        self,
        span_id: str,
        mono_start_ns: int,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> ClaimView | None:
        """Return the most recent active Place claim at or before ``mono_start_ns``."""
        if connection is not None:
            return self._fetch_latest_prior_place_claim_conn(connection, span_id, mono_start_ns)
        with self._connections.read_transaction() as conn:
            return self._fetch_latest_prior_place_claim_conn(conn, span_id, mono_start_ns)

    @staticmethod
    def _fetch_latest_prior_place_claim_conn(
        connection: sqlite3.Connection,
        span_id: str,
        mono_start_ns: int,
    ) -> ClaimView | None:
        row = connection.execute(
            f"""
            SELECT {_CLAIM_COLUMNS}
            FROM claims
            WHERE kind = 'context_primitive'
              AND status = 'active'
              AND predicate IN ('Place', 'place', 'context.place', 'at_place', 'location')
              AND subject_id != ?
              AND valid_from_ns <= ?
            ORDER BY valid_from_ns DESC, known_at_ns DESC, claim_id DESC
            LIMIT 1
            """,
            (span_id, mono_start_ns),
        ).fetchone()
        return None if row is None else _claim_from_row(row)
