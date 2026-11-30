"""SQLite answer and judge caches with run-local write shards."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from sensemem.benchmarks.eval_results import EvidenceInterval


@dataclass(frozen=True, slots=True)
class CachedAnswer:
    """The stable answer fields evaluation artifacts retain."""

    prediction: str
    confidence: float
    memory_ids: tuple[str, ...]
    evidence: tuple[EvidenceInterval, ...] = ()
    abstained: bool = False
    abstention_reason: str | None = None
    # None means this answer surface does not expose ranked candidates. An empty tuple is an
    # observed retrieval that returned no candidates; those two cases score differently.
    ranked_source_ids: tuple[str, ...] | None = None
    generation_evidence: tuple[EvidenceInterval, ...] | None = None
    trace_id: str | None = None
    answer_span_id: str | None = None
    excerpt_evidence: tuple[EvidenceInterval, ...] = ()
    projection_evidence: tuple[EvidenceInterval, ...] = ()


class ResponseCache:
    """Read a shared cache and write through a run-local SQLite shard."""

    def __init__(self, path: Path, run_id: str, namespace: str) -> None:
        requested = path.expanduser().resolve()
        layered = requested.name == "cache.db" or requested.suffix != ".db"
        directory = requested.parent if requested.name == "cache.db" else requested
        self.root_path = directory / "cache.db" if layered else requested
        self.write_path = directory / "runs" / run_id / "cache.db" if layered else self.root_path
        self.namespace = namespace
        self._closed = False
        self._root = _open(self.root_path, _RESPONSES_DDL)
        self._write = self._root if not layered else _open(self.write_path, _RESPONSES_DDL)

    def get(self, task: str, unit_id: str, question_id: str) -> CachedAnswer | None:
        key = self._key(task, unit_id, question_id)
        row = self._write.execute(
            "SELECT payload FROM responses WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None and self._write is not self._root:
            row = self._root.execute(
                "SELECT payload FROM responses WHERE cache_key = ?", (key,)
            ).fetchone()
        return None if row is None else _answer(str(row[0]))

    def put(self, task: str, unit_id: str, question_id: str, answer: CachedAnswer) -> None:
        key = self._key(task, unit_id, question_id)
        payload = json.dumps(
            {
                "prediction": answer.prediction,
                "confidence": answer.confidence,
                "memory_ids": answer.memory_ids,
                "evidence": tuple(item.json() for item in answer.evidence),
                "abstained": answer.abstained,
                "abstention_reason": answer.abstention_reason,
                "ranked_source_ids": answer.ranked_source_ids,
                "generation_evidence": (
                    None
                    if answer.generation_evidence is None
                    else tuple(item.json() for item in answer.generation_evidence)
                ),
                "trace_id": answer.trace_id,
                "answer_span_id": answer.answer_span_id,
                "excerpt_evidence": tuple(item.json() for item in answer.excerpt_evidence),
                "projection_evidence": tuple(item.json() for item in answer.projection_evidence),
            },
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        self._write.execute(
            "INSERT OR REPLACE INTO responses(cache_key, payload) VALUES (?, ?)",
            (key, payload),
        )
        if self._write is not self._root:
            self._root.execute(
                "INSERT OR IGNORE INTO responses(cache_key, payload) VALUES (?, ?)",
                (key, payload),
            )

    def close(self) -> None:
        if self._closed:
            return
        if self._write is not self._root:
            self._write.close()
        self._root.close()
        self._closed = True

    def _key(self, task: str, unit_id: str, question_id: str) -> str:
        encoded = json.dumps(
            (self.namespace, task, unit_id, question_id),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


_RESPONSES_DDL = (
    "CREATE TABLE IF NOT EXISTS responses ("
    "cache_key TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL) WITHOUT ROWID"
)
_DESCRIPTIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS descriptions ("
    "cache_key TEXT PRIMARY KEY NOT NULL, description TEXT NOT NULL) WITHOUT ROWID"
)


SQLITE_BUSY_TIMEOUT_SECONDS = 60


def _open(path: Path, ddl: str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    connection = sqlite3.connect(
        path,
        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        isolation_level=None,
        check_same_thread=check_same_thread,
    )
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(ddl)
    if os.name == "posix":
        os.chmod(path, 0o600)
    return connection


_ANSWER_FIELDS = frozenset(
    {
        "prediction",
        "confidence",
        "memory_ids",
        "evidence",
        "abstained",
        "abstention_reason",
        "ranked_source_ids",
        "generation_evidence",
        "trace_id",
        "answer_span_id",
        "excerpt_evidence",
        "projection_evidence",
    }
)


class _EvidencePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_id: StrictStr
    source_id: StrictStr | None
    start_seconds: StrictInt | StrictFloat | None
    end_seconds: StrictInt | StrictFloat | None

    def interval(self) -> EvidenceInterval:
        return EvidenceInterval(
            self.memory_id,
            self.source_id,
            None if self.start_seconds is None else float(self.start_seconds),
            None if self.end_seconds is None else float(self.end_seconds),
        )


class _CachedAnswerPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction: StrictStr
    confidence: Annotated[StrictInt | StrictFloat, Field(ge=0, le=1)]
    memory_ids: tuple[StrictStr, ...]
    evidence: tuple[_EvidencePayload, ...]
    abstained: StrictBool
    abstention_reason: StrictStr | None
    ranked_source_ids: tuple[StrictStr, ...] | None
    generation_evidence: tuple[_EvidencePayload, ...] | None
    trace_id: StrictStr | None
    answer_span_id: StrictStr | None
    excerpt_evidence: tuple[_EvidencePayload, ...]
    projection_evidence: tuple[_EvidencePayload, ...]

    @model_validator(mode="after")
    def validate_fields(self) -> _CachedAnswerPayload:
        if self.abstained != (self.abstention_reason is not None):
            raise ValueError("response cache abstention fields are inconsistent")
        _trace_identifier(self.trace_id, 32)
        _trace_identifier(self.answer_span_id, 16)
        return self


def _answer(payload: str) -> CachedAnswer:
    value = json.loads(payload)
    if not isinstance(value, dict) or value.keys() != _ANSWER_FIELDS:
        raise ValueError("response cache payload must use the current answer fields")
    parsed = _CachedAnswerPayload.model_validate(value)
    return CachedAnswer(
        parsed.prediction,
        float(parsed.confidence),
        parsed.memory_ids,
        tuple(item.interval() for item in parsed.evidence),
        parsed.abstained,
        parsed.abstention_reason,
        parsed.ranked_source_ids,
        (
            None
            if parsed.generation_evidence is None
            else tuple(item.interval() for item in parsed.generation_evidence)
        ),
        parsed.trace_id,
        parsed.answer_span_id,
        tuple(item.interval() for item in parsed.excerpt_evidence),
        tuple(item.interval() for item in parsed.projection_evidence),
    )


def _trace_identifier(value: str | None, length: int) -> None:
    if value is None:
        return
    if (
        len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
        or int(value, 16) == 0
    ):
        raise ValueError("invalid trace identifier")


class DescriptionCache:
    """Persist one visual description per asset content hash, shared by every run.

    A caption becomes indexed text, and the measured generation endpoint returns a different
    completion for the same image on every call even at temperature 0 with a fixed seed. Two
    ingests of one corpus would therefore build different libraries, which makes a paired arm
    incomparable with itself. Keying on the asset's own SHA-256 plus the describer's vision space
    makes the second ingest reproduce the first exactly and spend nothing. The space, not the
    model, is the key the store itself uses: a cache keyed on the model alone would serve captions
    written under an older prompt forever, so editing the prompt would measure a no-op.
    """

    def __init__(self, path: Path, space: str) -> None:
        if not space:
            raise ValueError("description cache space must not be empty")
        self.path = path.expanduser().resolve()
        self.space = space
        self.hits = 0
        self.misses = 0
        self._closed = False
        # Unlike ResponseCache, which every unit opens for itself, one description cache serves
        # the whole run from the thread that built the backend pool while units ingest on worker
        # threads. SQLite's per-thread binding is lifted and the calls are serialised here instead.
        self._lock = threading.Lock()
        self._connection = _open(self.path, _DESCRIPTIONS_DDL, check_same_thread=False)

    def get(self, digest: str) -> str | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT description FROM descriptions WHERE cache_key = ?",
                (self._key(digest),),
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
        return str(row[0])

    def put(self, digest: str, description: str) -> None:
        self.put_many(((digest, description),))

    def put_many(self, items: Sequence[tuple[str, str]]) -> None:
        """Write one batch of captions in one transaction.

        synchronous=FULL costs an fsync per commit, and a described batch is written as a
        batch, so committing each caption on its own made the cache slower than the endpoint.
        """
        rows = []
        for digest, description in items:
            if not description.strip():
                raise ValueError("description must not be blank")
            rows.append((self._key(digest), description))
        if not rows:
            return
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.executemany(
                    "INSERT OR REPLACE INTO descriptions(cache_key, description) VALUES (?, ?)",
                    rows,
                )
                self._connection.execute("COMMIT")
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True

    def _key(self, digest: str) -> str:
        if not digest:
            raise ValueError("description cache digest must not be empty")
        encoded = json.dumps((self.space, digest), ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()
