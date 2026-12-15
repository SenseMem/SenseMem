"""Rebuildable Zvec search index for the local runtime."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Condition, RLock, get_ident
from types import ModuleType
from typing import NoReturn

import zvec
from zvec import (
    Collection,
    CollectionSchema,
    CollectionStats,
    Doc,
    FtsIndexParam,
    HnswIndexParam,
    HnswRabitqIndexParam,
    InvertIndexParam,
    Status,
)

from sensemem.infrastructure.local._capacity import FILE_DESCRIPTOR_LOCK
from sensemem.infrastructure.local._capacity import (
    file_descriptor_usage as _file_descriptor_usage,
)
from sensemem.infrastructure.local.store.rows import IndexDocument
from sensemem.types import IndexQuantization

_COLLECTION_NAME = "sensemem_memory_index"
_CONTENT_FIELD = "content"
_CONTENT_NGRAM_FIELD = "content_ngram"
_MEMORY_ID_FIELD = "memory_id"
_MEMORY_TYPE_FIELD = "memory_type"
_OCCURRED_AT_FIELD = "occurred_at"
_OCCURRED_END_FIELD = "occurred_end"
_SPACE_FIELD = "space_id"
_TASK_FIELD = "task"
_PLACE_FIELD = "place_id"
_IDENTITY_FIELD = "entity_ids"
_VECTOR_FIELD = "embedding"
# Zvec has no null scalars, so "this memory has no place" is the empty string. It is not a legal
# place_id (the store rejects blank and untrimmed values), so it can never collide with one.
_MISSING_PLACE = ""
_SCALAR_FIELDS = frozenset(
    {
        _CONTENT_FIELD,
        _CONTENT_NGRAM_FIELD,
        _MEMORY_ID_FIELD,
        _MEMORY_TYPE_FIELD,
        _OCCURRED_AT_FIELD,
        _OCCURRED_END_FIELD,
        _SPACE_FIELD,
        _TASK_FIELD,
        _PLACE_FIELD,
        _IDENTITY_FIELD,
    }
)
_MISSING_OCCURRED_AT = -(2**63)
_SPACES_DIR = "spaces"
_HNSW_M = 50
_HNSW_EF_CONSTRUCTION = 500
_RABITQ_TOTAL_BITS = 7
_RABITQ_NUM_CLUSTERS = 16
_INDEX_RECIPE_PREFIX = (
    "zvec-0.8:hnsw-cosine-m50-efc500:fts-bigram-fused:grouped-range:context-keys-v13"
)


def index_recipe_for(quantization: IndexQuantization) -> str:
    """Return the versioned Zvec index recipe identifier for one quantization mode."""
    return f"{_INDEX_RECIPE_PREFIX}:quantization-{quantization.value}"


# Zvec's native HNSW refuses a larger candidate list outright ("ef_search must be greater than 0
# and less than or equal to 2048"), and the refusal surfaces as a Gandiva execution error from the
# query rather than as a validation error, so every ef this module sends is clamped here.
_MAX_EF_SEARCH = 2048
# Searching at a smaller candidate list silently loses true nearest neighbours, and nothing in the
# index reports it: doc_count and index_completeness both read healthy. Measured on two shipped
# 2048-dimension video stores (50 queries, exhaustive fp32 cosine as truth): at ef 300 a collection
# whose vectors sit in an HNSW graph returned 0.53 of the true top-100 on 24,271 keys and 0.71 on
# 50,642; at this bound it returns 0.95 and 0.94. Ranking the first store's 200 recorded questions
# through Memory.search(limit=100) moves the share that retrieve a gold clip in the top twelve
# 0.235 -> 0.400, against 0.430 for an exhaustive scan, and its search p50 24.1 ms -> 30.7 ms. The
# index-only cost grows with the corpus: on a 2048-dimension synthetic graph, p50 6.3 -> 14.4 ms at
# 20,000 documents and 8.0 -> 29.0 ms at 100,000, with resident memory unchanged. Collections small
# enough that no graph was ever built answer every query by brute force and are unaffected either
# way -- three such stores reproduced their rankings exactly at the same p50 -- so the cost is paid
# only where the loss is.
_DEFAULT_EF_SEARCH = _MAX_EF_SEARCH
_LEXICAL_RANK_CONSTANT = 60
_DEFAULT_REBUILD_BATCH_SIZE = 1_024
# Zvec's native writer refuses a batch above this many documents, and does not expose the limit as
# a Python value to check against -- it surfaces only as ValueError: Too many docs: N exceeds max
# write batch size of 1024. Refusing one is not a failure a caller can retry past: one outbox
# drain becomes one upsert, its rows are already committed to SQLite, and nothing acknowledges
# them, so every later drain re-reads the same batch and re-raises. Both native write paths chunk
# on this, which is what lets _OUTBOX_BATCH_SIZE and rebuild's public batch_size be chosen
# for flush cost alone.
_MAX_WRITE_BATCH = 1_024
_AUTO_OPTIMIZE_UNINDEXED_DOCUMENTS = 100_000
# Durable segments left unmerged are the dominant cost of a search, and the cost is per segment
# rather than per document: the grouped dense query that opens every retrieval measured 6.0 ms at
# 4 segments, 19.7 ms at 16 and 80.1 ms at 63, and 2.4-3.2 ms at any corpus size once merged. So
# this bound is also the read tax, and 64 is a deliberate choice of the write side of that trade,
# not an oversight. Lowering it to 8 moved the median search on a 16 000-memory interleaved
# workload from 53.4 ms to 21.1 ms, and cost 120 single add calls on an 8 000-memory store 7.31 s
# to 13.88 s with p90 latency 74 ms to 452 ms, because at the time one add made one segment
# however little it carried and optimize costs the same ~530 ms whether it merges eight documents
# or eight thousand. Break-even was around three and a half searches per memory written. The
# kernel now flushes once per batch of applied outbox rows rather than per write, so segments
# accrue per flush rather than per add; the merge cadence below still counts flushes.
_AUTO_OPTIMIZE_FLUSHES = 64
_AUTO_COMPACT_FLUSHES = 256
_FILE_DESCRIPTOR_RESERVE = 128
# Maintenance temporarily opens files before it can close old segments. Keep at least one native
# collection's measured opening footprint beyond the hard safety reserve, but do not reserve more
# than half of a small process limit or a fixed 256 descriptors in a large process. This makes the
# pressure signal useful at 256, 512, and 1024 rather than permanently true at the smallest limit.
_FILE_DESCRIPTOR_COMPACTION_HEADROOM = 32
_FILE_DESCRIPTOR_MAINTENANCE_RESERVE_MAX = _FILE_DESCRIPTOR_RESERVE * 2
_PRESSURE_OPTIMIZE_FLUSHES = 8
_PRESSURE_COMPACT_FLUSHES = 1
_INDEX_MAINTENANCE_LOCK = FILE_DESCRIPTOR_LOCK
_FILE_DESCRIPTOR_FAILURE = re.compile(r"(?:too many open files|\bemfile\b)", re.IGNORECASE)
_GROUP_OVERSAMPLE = 2
_GROUP_FALLBACK_MINIMUM = 50
_MAX_EMBEDDINGS_PER_MEMORY = 129
# Two full-text views of the same content, fused by reciprocal rank when both can answer. The
# stemmed field answers space-delimited scripts; the character-bigram field gives Han, kana,
# Thai, Lao, Khmer and Myanmar an additional route without language-specific word segmentation.
# Embedded Jieba is available in Zvec 0.8, but has not demonstrated a gain over these two fields.
#
# Choosing one field per query by detecting the query's script used to replace the fusion, and it
# failed three ways. A single CJK character anywhere in a query sent the whole query to the
# bigram field, so "Alice 星期二 bakery" could not reach a Latin-only memory at all even though
# "Alice bakery" matched it exactly. Documents were admitted to the bigram field only when they
# contained a listed script, so a query had nothing to match in an unlisted one. And the listed
# scripts were an open set that never included Thai, whose documents were therefore unreachable
# by any query at all.
#
# What each field holds is now decided by what the stemmed field can already answer rather than
# by which script it is. Bigrams over Latin words are close to information-free -- "kitchen" and
# "the garden at noon" share "he" and "en" -- so they buy no recall the stemmer does not have and
# cost precision on every English query; _ngram_text strips them from both what is written to
# the bigram field and what is asked of it, and keeps everything else. A query left with nothing
# for the bigram field runs the single stemmed route it always did. The failure direction is
# inverted from the script test: a script this misjudges keeps its bigrams, which is noise, where
# the script test made whole languages silently unreachable.
_STEMMED_WORD = re.compile(r"[A-Za-z0-9]+")
# What survives that strip and can still become a bigram: a run of two or more of the letters and
# digits the ngram tokenizer accepts. Anything shorter is dropped so the field and the sub-query
# are empty rather than punctuation -- "What did Alice buy?" would otherwise leave "?", which is
# truthy, and cost every punctuated English query a second FTS route that tokenizes to nothing.
_NGRAM_RUN = re.compile(r"[^\W_]{2,}")
# ponytail: bigrams only, so a one-character query matches nothing in the bigram field. Add
# "ngram_min": 1 if single-character recall ever matters more than the precision it costs.
_FTS_FIELDS = (
    (_CONTENT_FIELD, "standard", ("lowercase", "ascii_folding", "stemmer"), ""),
    (
        _CONTENT_NGRAM_FIELD,
        "ngram",
        ("lowercase",),
        '{"ngram_min": 2, "ngram_max": 2, "token_chars": ["letter", "digit"]}',
    ),
)


class ZvecWriteError(RuntimeError):
    """Raised when any operation in a Zvec write batch fails."""


def validate_index_configuration(
    dimension: int,
    quantization: IndexQuantization,
) -> None:
    """Validate options before either SQLite metadata or Zvec can be mutated."""
    if dimension <= 0:
        raise ValueError("dimension must be a positive integer")
    if quantization is IndexQuantization.RABITQ and not 64 <= dimension <= 4_095:
        raise ValueError("RABITQ requires an embedding dimension between 64 and 4095")


class _CollectionGate:
    """Lease a live handle; lifecycle and maintenance operations take the exclusive side.

    Zvec 0.8 synchronizes ordinary queries, mutations and flushes internally. Replacement and
    close still invalidate the handle, and maintenance needs a stable source while copying it.
    An exclusive owner may re-enter either side to perform nested maintenance.
    """

    def __init__(self) -> None:
        self._condition = Condition()
        self._readers = 0
        self._writer: int | None = None
        self._waiting_writers = 0

    @contextmanager
    def read(self) -> Iterator[None]:
        if self._writer == get_ident():
            yield
            return
        with self._condition:
            while self._writer is not None or self._waiting_writers:
                self._condition.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if not self._readers:
                    self._condition.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        me = get_ident()
        if self._writer == me:
            yield
            return
        with self._condition:
            self._waiting_writers += 1
            try:
                while self._writer is not None or self._readers:
                    self._condition.wait()
                self._writer = me
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._condition:
                self._writer = None
                self._condition.notify_all()


@dataclass(frozen=True, slots=True)
class IndexHit:
    """One index-only result; SQLite must hydrate and authorize the ID."""

    id: str
    relevance: float
    """Higher is always better and the value is normalized to ``[0, 1]``."""
    confidence: float | None = None
    """Calibratable dense evidence strength, independent of rank fusion."""
    lexical_match: bool = False
    lexical_score: float | None = None
    """Unnormalized single-field BM25 score; absent for rank-fused or zero-score results."""
    lexical_route: str | None = None
    """The pushed memory type, or None for the unfiltered lexical route."""

    def __post_init__(self) -> None:
        if self.confidence is None:
            object.__setattr__(self, "confidence", self.relevance)


def _space_slug(space_id: str) -> str:
    """Return a collision-free, filesystem-safe directory slug for ``space_id``."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", space_id).strip("._-") or "space"
    digest = hashlib.sha256(space_id.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned[:48]}-{digest}"


class ZvecIndex:
    """Own one primary cosine/FTS collection plus optional heterogeneous per-space collections."""

    def __init__(
        self,
        path: str | Path,
        dimension: int,
        *,
        ef_search: int = _DEFAULT_EF_SEARCH,
        quantization: IndexQuantization = IndexQuantization.NONE,
        primary_space_id: str | None = None,
        spaces: Mapping[str, int] | None = None,
        _is_child: bool = False,
    ) -> None:
        validate_index_configuration(dimension, quantization)
        if isinstance(ef_search, bool) or not 1 <= ef_search <= _MAX_EF_SEARCH:
            raise ValueError(f"ef_search must be between 1 and {_MAX_EF_SEARCH}")

        self.path = Path(path).expanduser().resolve()
        self.dimension = dimension
        self.ef_search = ef_search
        self.quantization = quantization
        self._is_child = _is_child
        self._primary_space_id = primary_space_id
        self._spaces: dict[str, ZvecIndex] = {}
        self._entity_spaces: dict[str, ZvecIndex] = {}
        self._spaces_lock = RLock()
        self._gate = _CollectionGate()
        self._zvec: ModuleType = zvec
        self._schema = self._build_schema()
        # A compaction that was killed leaves behind a complete second copy of the collection.
        # Removing it rests on the storage invariant that one physical data_dir has one live
        # owner -- held by the store's .sensemem.lock -- so no live compaction can own a
        # workspace here; the glob is scoped to this collection's own name regardless.
        for debris in self.path.parent.glob(f".{self.path.name}.compact-*"):
            with suppress(FileNotFoundError):
                rmtree(debris)
        with _INDEX_MAINTENANCE_LOCK:
            _require_file_descriptor_headroom(_persisted_index_file_count(self.path))
            option = self._zvec.CollectionOption(read_only=False, enable_mmap=True)
            inherited = self.path.exists()
            if inherited:
                self._collection: Collection | None = self._zvec.open(str(self.path), option=option)
            else:
                self._collection = self._zvec.create_and_open(
                    str(self.path),
                    schema=self._schema,
                    option=option,
                )
        try:
            if inherited:
                self._validate_schema(self._require_collection().schema)
            self._optimization_watermark = _indexed_document_count(self._require_collection().stats)
            persisted_segments = _persisted_segment_count(self.path)
            self._flushes_since_optimization = persisted_segments
            self._flushes_since_compaction = persisted_segments
            if not self._is_child:
                self._initialize_spaces(spaces)
        except BaseException:
            self.close()
            raise

    def _initialize_spaces(self, spaces: Mapping[str, int] | None) -> None:
        self._open_existing_spaces()
        if not spaces:
            return
        if self._primary_space_id is None:
            self._primary_space_id = next(
                (sp for sp, dim in spaces.items() if dim == self.dimension),
                next(iter(spaces)),
            )
        for space_id, space_dim in spaces.items():
            if space_id != self._primary_space_id:
                self.ensure_space(space_id, space_dim)

    def __enter__(self) -> ZvecIndex:
        self._require_collection()
        return self

    def __exit__(self, *_error: object) -> None:
        self.close()

    def _child_spaces(self) -> dict[str, ZvecIndex]:
        return getattr(self, "_spaces", {})

    def _entity_child_spaces(self) -> dict[str, ZvecIndex]:
        return getattr(self, "_entity_spaces", {})

    def _all_child_spaces(self) -> tuple[ZvecIndex, ...]:
        return (*self._child_spaces().values(), *self._entity_child_spaces().values())

    def _open_existing_spaces(self) -> None:
        spaces_root = self.path / _SPACES_DIR
        if not spaces_root.is_dir():
            return
        for marker in sorted(spaces_root.glob("*.json")):
            payload = json.loads(marker.read_text(encoding="utf-8"))
            space_id = str(payload["space_id"])
            space_dim = int(payload["dimension"])
            if payload.get("kind") == "entity" or space_id.startswith(("face:", "voice:")):
                self._ensure_entity_space(space_id, space_dim)
            else:
                self.ensure_space(space_id, space_dim)

    def _ensure_entity_space(self, space_id: str, dimension: int) -> ZvecIndex:
        """Return or create the dedicated ANN collection for entity exemplar ``space_id``."""
        if getattr(self, "_is_child", False):
            raise RuntimeError("child space collection cannot own entity spaces")
        if not space_id or space_id != space_id.strip():
            raise ValueError("entity space_id must be non-empty and trimmed")
        if isinstance(dimension, bool) or dimension <= 0:
            raise ValueError("entity exemplar dimension must be a positive integer")
        primary = getattr(self, "_primary_space_id", None)
        if primary is not None and space_id == primary:
            raise ValueError(f"entity space {space_id!r} collides with primary memory space")
        lock = getattr(self, "_spaces_lock", None)
        if lock is None:
            lock = RLock()
            self._spaces_lock = lock
        with lock:
            if space_id in self._child_spaces():
                raise ValueError(f"entity space {space_id!r} collides with memory space")
            existing = self._entity_child_spaces().get(space_id)
            if existing is not None:
                if existing.dimension != dimension:
                    raise ValueError(
                        f"entity space {space_id!r} expects dimension {existing.dimension}, "
                        f"got {dimension}"
                    )
                return existing
            spaces_root = self.path / _SPACES_DIR
            spaces_root.mkdir(parents=True, exist_ok=True)
            slug = _space_slug(space_id)
            child = ZvecIndex(
                spaces_root / slug,
                dimension=dimension,
                ef_search=self.ef_search,
                quantization=self.quantization,
                primary_space_id=space_id,
                _is_child=True,
            )
            marker = spaces_root / f"{slug}.json"
            if not marker.exists():
                marker.write_text(
                    json.dumps(
                        {"space_id": space_id, "dimension": dimension, "kind": "entity"},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    encoding="utf-8",
                )
            self._entity_spaces[space_id] = child
            return child

    def ensure_space(self, space_id: str, dimension: int) -> ZvecIndex:
        """Return or create the dedicated collection for ``space_id`` with ``dimension``."""
        if getattr(self, "_is_child", False):
            raise RuntimeError("child space collection cannot own nested spaces")
        primary = getattr(self, "_primary_space_id", None)
        if primary is not None and space_id == primary:
            if dimension != self.dimension:
                raise ValueError(
                    f"primary space {space_id!r} expects dimension {self.dimension}, got {dimension}"
                )
            return self
        lock = getattr(self, "_spaces_lock", None)
        if lock is None:
            lock = RLock()
            self._spaces_lock = lock
        with lock:
            existing = self._spaces.get(space_id)
            if existing is not None:
                if existing.dimension != dimension:
                    raise ValueError(
                        f"space {space_id!r} expects dimension {existing.dimension}, got {dimension}"
                    )
                return existing
            spaces_root = self.path / _SPACES_DIR
            spaces_root.mkdir(parents=True, exist_ok=True)
            slug = _space_slug(space_id)
            child = ZvecIndex(
                spaces_root / slug,
                dimension=dimension,
                ef_search=self.ef_search,
                quantization=self.quantization,
                primary_space_id=space_id,
                _is_child=True,
            )
            marker = spaces_root / f"{slug}.json"
            if not marker.exists():
                marker.write_text(
                    json.dumps(
                        {"space_id": space_id, "dimension": dimension},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    encoding="utf-8",
                )
            self._spaces[space_id] = child
            return child

    def register_spaces(self, spaces: Sequence[tuple[str, int]]) -> None:
        """Register primary and secondary ``(space_id, dimension)`` collections on open."""
        if getattr(self, "_is_child", False) or not spaces:
            return
        primary_space, primary_dim = spaces[0]
        if primary_dim != self.dimension:
            raise ValueError(
                f"primary space {primary_space!r} expects dimension {self.dimension}, got {primary_dim}"
            )
        if getattr(self, "_primary_space_id", None) is None:
            self._primary_space_id = primary_space
        for space_id, space_dim in spaces[1:]:
            self.ensure_space(space_id, space_dim)

    @property
    def space_ids(self) -> tuple[str, ...]:
        """Return registered non-primary spaces (or primary + secondary when declared)."""
        primary = getattr(self, "_primary_space_id", None)
        children = tuple(self._child_spaces().keys())
        return (primary, *children) if primary is not None else children

    @property
    def doc_count(self) -> int:
        """Return the number of documents currently visible across all spaces in Zvec."""
        with self._gate.read():
            collection = self._require_collection()
            total = int(collection.stats.doc_count)
        for child in tuple(self._child_spaces().values()):
            total += child.doc_count
        return total

    def upsert(self, documents: Sequence[IndexDocument]) -> None:
        """Idempotently apply a batch, routing each vector into its space collection."""
        if not documents:
            return
        if getattr(self, "_is_child", False):
            self._upsert_local(documents)
            return
        spaces = self._child_spaces()
        primary = getattr(self, "_primary_space_id", None)
        if (
            not spaces
            and primary is None
            and all(len(doc.embedding.values) == self.dimension for doc in documents)
        ):
            self._upsert_local(documents)
            return
        root_docs: list[IndexDocument] = []
        by_space: dict[str, list[IndexDocument]] = {}
        for document in documents:
            space_id = document.embedding.space_id
            dim = len(document.embedding.values)
            if space_id in spaces:
                by_space.setdefault(space_id, []).append(document)
            elif dim != self.dimension or (primary is not None and space_id != primary):
                self.ensure_space(space_id, dim)
                by_space.setdefault(space_id, []).append(document)
            else:
                root_docs.append(document)
        if root_docs:
            self._upsert_local(root_docs)
        for space_id, child_docs in by_space.items():
            self._spaces[space_id]._upsert_local(child_docs)

    def _upsert_local(self, documents: Sequence[IndexDocument]) -> None:
        if not documents:
            return
        docs = []
        ids = []
        for document in documents:
            embedding = document.embedding
            self._validate_vector(embedding.values)
            # No filter-grammar check here. These are stored field values, not filter syntax:
            # IndexDocument already validated every one of them, and the outbox row this
            # batch drains is committed, so a refusal on the write path is unrecoverable --
            # the row never acks and every later drain re-raises the same rejection.
            ids.append(embedding.embedding_id)
            docs.append(
                self._zvec.Doc(
                    id=embedding.embedding_id,
                    fields={
                        # Only the aggregate vector participates in BM25. Repeating one memory's
                        # text for every part would let multi-vector records crowd out neighbors.
                        _CONTENT_FIELD: document.content if embedding.object_part == 0 else "",
                        _CONTENT_NGRAM_FIELD: (
                            _ngram_text(document.content) if embedding.object_part == 0 else ""
                        ),
                        _MEMORY_ID_FIELD: embedding.memory_id,
                        _MEMORY_TYPE_FIELD: document.memory_type,
                        _OCCURRED_AT_FIELD: _timestamp(document.occurred_at),
                        _OCCURRED_END_FIELD: _end_timestamp(
                            document.occurred_at,
                            document.occurred_end,
                        ),
                        _SPACE_FIELD: embedding.space_id,
                        _TASK_FIELD: embedding.task,
                        _PLACE_FIELD: document.place_id or _MISSING_PLACE,
                        _IDENTITY_FIELD: list(document.entity_ids),
                    },
                    vectors={_VECTOR_FIELD: list(embedding.values)},
                )
            )
        # Chunked because the native writer refuses a batch above _MAX_WRITE_BATCH, and
        # refusing one is unrecoverable rather than retryable. rebuild reaches the same guard,
        # so its caller-supplied batch_size cannot exceed the writer either. The chunks are one
        # write as far as the maintenance lock is concerned: another writer's segments must not
        # land between two chunks of one drain.
        written: list[tuple[list[str], Sequence[Status]]] = []
        with _INDEX_MAINTENANCE_LOCK, self._gate.read():
            _require_file_descriptor_headroom()
            collection = self._require_collection()
            for start in range(0, len(docs), _MAX_WRITE_BATCH):
                end = start + _MAX_WRITE_BATCH
                raw_statuses = collection.upsert(docs[start:end])
                written.append(
                    (
                        ids[start:end],
                        [raw_statuses] if isinstance(raw_statuses, Status) else raw_statuses,
                    )
                )
        for batch_ids, statuses in written:
            self._check_statuses("upsert", batch_ids, statuses)

    def delete(self, ids: Sequence[str]) -> None:
        """Idempotently delete IDs across all spaces, accepting Zvec's NOT_FOUND status."""
        if not ids:
            return
        self._delete_local(ids)
        for child in tuple(self._child_spaces().values()):
            child._delete_local(ids)

    def has_entity_space(self, space_id: str) -> bool:
        """Return True iff ``space_id`` exists in entity spaces with a non-empty collection."""
        if not space_id or space_id != space_id.strip():
            raise ValueError("entity space_id must be non-empty and trimmed")
        child = self._entity_child_spaces().get(space_id)
        if child is None:
            return False
        with child._gate.read():
            collection = child._require_collection()
            return int(collection.stats.doc_count) > 0

    def upsert_exemplar(self, space_id: str, exemplar_id: str, vector: Sequence[float]) -> None:
        """Upsert one entity biometric exemplar vector into its dedicated ANN collection."""
        if not exemplar_id or exemplar_id != exemplar_id.strip():
            raise ValueError("exemplar_id must be non-empty and trimmed")
        if not vector or not all(map(math.isfinite, vector)):
            raise ValueError("exemplar vector must be non-empty and finite")
        child = self._ensure_entity_space(space_id, len(vector))
        child._validate_vector(vector)
        doc = child._zvec.Doc(
            id=exemplar_id,
            fields={
                _CONTENT_FIELD: "",
                _CONTENT_NGRAM_FIELD: "",
                _MEMORY_ID_FIELD: exemplar_id,
                _MEMORY_TYPE_FIELD: "entity_exemplar",
                _OCCURRED_AT_FIELD: _MISSING_OCCURRED_AT,
                _OCCURRED_END_FIELD: _MISSING_OCCURRED_AT,
                _SPACE_FIELD: space_id,
                _TASK_FIELD: "entity.exemplar",
                _PLACE_FIELD: _MISSING_PLACE,
                _IDENTITY_FIELD: [],
            },
            vectors={_VECTOR_FIELD: list(vector)},
        )
        with _INDEX_MAINTENANCE_LOCK, child._gate.read():
            _require_file_descriptor_headroom()
            collection = child._require_collection()
            raw_statuses = collection.upsert([doc])
        statuses = [raw_statuses] if isinstance(raw_statuses, Status) else raw_statuses
        child._check_statuses("upsert_exemplar", [exemplar_id], statuses)

    def delete_exemplars(self, space_id: str, exemplar_ids: Sequence[str]) -> None:
        """Idempotently remove entity exemplar vectors from ``space_id``."""
        if not space_id or space_id != space_id.strip():
            raise ValueError("entity space_id must be non-empty and trimmed")
        if not exemplar_ids:
            return
        child = self._entity_child_spaces().get(space_id)
        if child is None:
            return
        child._delete_local(exemplar_ids)

    def search_exemplars(
        self, space_id: str, vector: Sequence[float], *, limit: int
    ) -> tuple[tuple[str, float], ...]:
        """Return nearest ``(exemplar_id, cosine_similarity)`` pairs in ``space_id``."""
        if not space_id or space_id != space_id.strip():
            raise ValueError("entity space_id must be non-empty and trimmed")
        _require_positive(limit, "limit")
        if not vector or not all(map(math.isfinite, vector)):
            raise ValueError("exemplar query vector must be non-empty and finite")
        child = self._entity_child_spaces().get(space_id)
        if child is None:
            return ()
        child._validate_vector(vector)
        with child._gate.read():
            collection = child._require_collection()
            ef = min(_MAX_EF_SEARCH, max(child.ef_search, limit))
            query = child._zvec.Query(
                field_name=_VECTOR_FIELD,
                vector=list(vector),
                param=child._query_param(ef=ef, exact=False),
            )
            docs = collection.query(
                queries=query,
                topk=limit,
                include_vector=False,
                output_fields=[],
            )
        scored = [
            (_required_id(doc), max(-1.0, min(1.0, 1.0 - _required_score(doc)))) for doc in docs
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return tuple(scored[:limit])

    def _delete_local(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        for document_id in ids:
            if not document_id or document_id != document_id.strip():
                raise ValueError("index document IDs must be non-empty and trimmed")
        deleted: list[tuple[list[str], Sequence[Status]]] = []
        with _INDEX_MAINTENANCE_LOCK, self._gate.read():
            _require_file_descriptor_headroom()
            collection = self._require_collection()
            for start in range(0, len(ids), _MAX_WRITE_BATCH):
                batch = list(ids[start : start + _MAX_WRITE_BATCH])
                raw_statuses = collection.delete(batch)
                deleted.append(
                    (batch, [raw_statuses] if isinstance(raw_statuses, Status) else raw_statuses)
                )
        for batch, statuses in deleted:
            self._check_statuses("delete", batch, statuses, allow_not_found=True)

    def search(
        self,
        values: Sequence[float],
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        ef: int | None = None,
        exact: bool = False,
    ) -> tuple[IndexHit, ...]:
        """Return nonnegative cosine relevance and separately rescaled confidence."""
        if space_id is not None and (child := self._child_spaces().get(space_id)) is not None:
            return child.search(
                values,
                limit=limit,
                space_id=space_id,
                task=task,
                memory_type=memory_type,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                place_id=place_id,
                identity_id=identity_id,
                ef=ef,
                exact=exact,
            )
        with self._gate.read():
            docs = self._dense_query(
                values,
                limit=limit,
                space_id=space_id,
                task=task,
                memory_type=memory_type,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                place_id=place_id,
                identity_id=identity_id,
                ef=ef,
                exact=exact,
            )
        hits = tuple((_required_id(doc), _required_score(doc)) for doc in docs)
        return tuple(
            IndexHit(
                id=document_id,
                relevance=max(0.0, min(1.0, 1.0 - distance)),
                confidence=max(0.0, min(1.0, 1.0 - distance / 2.0)),
            )
            for document_id, distance in hits
        )

    def search_dense(
        self,
        values: Sequence[float],
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        ef: int | None = None,
        exact: bool = False,
    ) -> tuple[IndexHit, ...]:
        """Single-space dense cosine search alias preserving ``search`` behavior."""
        return self.search(
            values,
            limit=limit,
            space_id=space_id,
            task=task,
            memory_type=memory_type,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            place_id=place_id,
            identity_id=identity_id,
            ef=ef,
            exact=exact,
        )

    def search_dense_spaces(
        self,
        queries_by_space: Mapping[str, Sequence[float]],
        *,
        limit: int = 10,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        ef: int | None = None,
        exact: bool = False,
    ) -> tuple[tuple[str, float], ...]:
        """Search matching embedding spaces and fuse hits via calibrated RRF.

        Returns ``(embedding_id, fused_score)`` pairs (top ``embedding_id`` per fused
        ``memory_id``) sorted by descending fused score.
        """
        _require_positive(limit, "limit")
        if not queries_by_space:
            return ()
        children = self._child_spaces()
        primary = getattr(self, "_primary_space_id", None)
        space_limit = max(limit * 3, 50)
        space_results: list[list[tuple[str, str, float]]] = []
        for space_id, vector in queries_by_space.items():
            target = children.get(space_id)
            if target is None:
                if len(vector) != self.dimension or (primary is not None and space_id != primary):
                    continue
                target = self
            with target._gate.read():
                ranked = target._dense_query_by_memory(
                    vector,
                    limit=space_limit,
                    space_id=space_id,
                    task=task,
                    memory_type=memory_type,
                    occurred_from=occurred_from,
                    occurred_until=occurred_until,
                    place_id=place_id,
                    identity_id=identity_id,
                    ef=ef,
                    exact=exact,
                )
            if ranked:
                space_results.append(ranked)
        if not space_results:
            return ()
        active_spaces = len(space_results)
        fused_scores: dict[str, float] = {}
        best_embedding: dict[str, tuple[float, str]] = {}
        for ranked in space_results:
            for rank, (memory_id, embedding_id, relevance) in enumerate(ranked, start=1):
                contribution = (
                    (_LEXICAL_RANK_CONSTANT + 1.0) / (_LEXICAL_RANK_CONSTANT + rank)
                ) * relevance
                fused_scores[memory_id] = fused_scores.get(memory_id, 0.0) + contribution
                prev = best_embedding.get(memory_id)
                if prev is None or contribution > prev[0]:
                    best_embedding[memory_id] = (contribution, embedding_id)
        normalized = (
            (
                best_embedding[memory_id][1],
                min(1.0, max(0.0, total / active_spaces)),
            )
            for memory_id, total in fused_scores.items()
        )
        ordered = sorted(normalized, key=lambda item: (-item[1], item[0]))
        return tuple(ordered[:limit])

    def lexical_search(
        self,
        text: str,
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> tuple[IndexHit, ...]:
        """Return full-text matches with fused scores normalized against the best candidate.

        A query that has something for both full-text fields runs both, and Zvec fuses them by
        reciprocal rank, so a score here is a fusion score rather than one field's BM25. Only the
        ratio to the best candidate leaves this method, and _LEXICAL_RANK_CONSTANT sets both the
        fusion constant and the rank fallback below, so the two agree on how fast rank stops
        mattering.
        """
        if not text.strip():
            raise ValueError("lexical query text must not be empty")
        _require_positive(limit, "limit")
        with self._gate.read():
            docs = self._lexical_query(
                text,
                limit=limit,
                space_id=space_id,
                task=task,
                memory_type=memory_type,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                place_id=place_id,
                identity_id=identity_id,
            )
        scores = tuple(max(0.0, _required_score(doc)) for doc in docs)
        maximum = max(scores, default=0.0)
        comparable_scores = not _ngram_text(text) and maximum > 0.0
        return tuple(
            IndexHit(
                id=_required_id(doc),
                relevance=(
                    score / maximum
                    if maximum > 0.0
                    else (_LEXICAL_RANK_CONSTANT + 1) / (_LEXICAL_RANK_CONSTANT + rank)
                ),
                confidence=0.0,
                lexical_match=True,
                lexical_score=score if comparable_scores else None,
                lexical_route=memory_type,
            )
            for rank, (doc, score) in enumerate(zip(docs, scores, strict=True), start=1)
        )

    def flush(self) -> None:
        """Make prior Zvec writes durable before SQLite acknowledges its outbox."""
        # Acquire the process lock before any handle lease throughout the mutation paths.
        # Release the shared lease before requesting exclusive maintenance, retaining the
        # process lock so another writer cannot consume the remaining FD recovery headroom.
        with _INDEX_MAINTENANCE_LOCK:
            with self._gate.read():
                _require_file_descriptor_headroom()
                collection = self._require_collection()
                collection.flush()
                self._flushes_since_optimization += 1
                self._flushes_since_compaction += 1
            self._maintain_under_pressure()
        for child in self._all_child_spaces():
            child.flush()

    def optimize(self, *, concurrency: int = 0) -> None:
        """Merge pending vectors in place; Zvec 0.8 preserves deleted-row mappings."""
        if concurrency < 0:
            raise ValueError("concurrency must be a non-negative integer")
        with _INDEX_MAINTENANCE_LOCK, self._gate.write():
            collection = self._require_collection()
            collection.optimize(self._zvec.OptimizeOption(concurrency=concurrency))
            self._optimization_watermark = int(collection.stats.doc_count)
            self._flushes_since_optimization = 0
        for child in self._all_child_spaces():
            child.optimize(concurrency=concurrency)

    def optimize_if_needed(
        self,
        *,
        minimum_unindexed: int = _AUTO_OPTIMIZE_UNINDEXED_DOCUMENTS,
        minimum_flushes: int = _AUTO_OPTIMIZE_FLUSHES,
    ) -> bool:
        """Run maintenance after a meaningful flat-buffer or durable-segment buildup."""
        _require_positive(minimum_unindexed, "minimum_unindexed")
        _require_positive(minimum_flushes, "minimum_flushes")
        local_ran = False
        # Every collection shares one process FD table. Serializing maintenance prevents several
        # otherwise-isolated stores from all opening replacement segments at the same pressure
        # boundary. Reads of other collections remain independent.
        with _INDEX_MAINTENANCE_LOCK:
            # Zvec optimize compacts search segments but leaves one idmap SST per durable flush.
            if self._flushes_since_compaction >= _AUTO_COMPACT_FLUSHES:
                self._compact()
                local_ran = True
            elif self._maintain_under_pressure():
                local_ran = True
            else:
                with self._gate.read():
                    collection = self._require_collection()
                    stats = collection.stats
                    document_count = int(stats.doc_count)
                    self._optimization_watermark = min(self._optimization_watermark, document_count)
                    indexed = _indexed_document_count(stats)
                if (
                    self._flushes_since_optimization >= minimum_flushes
                    or document_count - max(indexed, self._optimization_watermark)
                    >= minimum_unindexed
                ):
                    self.optimize()
                    local_ran = True
        child_ran = False
        for child in self._all_child_spaces():
            if child.optimize_if_needed(
                minimum_unindexed=minimum_unindexed,
                minimum_flushes=minimum_flushes,
            ):
                child_ran = True
        return local_ran or child_ran

    def _maintain_under_pressure(self) -> bool:
        """Reclaim process FD capacity while the caller owns the maintenance lock."""
        under_pressure = _file_descriptor_pressure()
        if not under_pressure:
            return False
        maintained = False
        # Optimizing a new one-segment collection opens its complete HNSW and scalar-index set and
        # can consume more descriptors than it releases. Only use it once there are enough staged
        # segments to merge; replacement is the bounded recovery for a younger collection.
        if self._flushes_since_optimization >= _PRESSURE_OPTIMIZE_FLUSHES:
            with self._gate.write():
                self.optimize()
            maintained = True
            under_pressure = _file_descriptor_pressure()
        if under_pressure and self._flushes_since_compaction >= _PRESSURE_COMPACT_FLUSHES:
            self._compact()
            return True
        return maintained

    def _compact(self, *, concurrency: int = 0) -> None:
        """Copy visible documents into one flushed collection, then atomically replace it."""
        _require_file_descriptor_headroom()
        with TemporaryDirectory(
            prefix=f".{self.path.name}.compact-",
            dir=self.path.parent,
            ignore_cleanup_errors=True,
        ) as workspace:
            temporary = Path(workspace) / "new"
            backup = Path(workspace) / "old"
            target: Collection | None = None
            try:
                target = self._zvec.create_and_open(
                    str(temporary),
                    schema=self._schema,
                    option=self._zvec.CollectionOption(read_only=False, enable_mmap=True),
                )
                copied = 0
                with self._gate.read():
                    source = self._require_collection()
                    batch = []
                    with source.iter_docs() as documents:
                        for document in documents:
                            batch.append(document)
                            if len(batch) == _DEFAULT_REBUILD_BATCH_SIZE:
                                self._upsert_native(target, batch, action="compact")
                                copied += len(batch)
                                batch.clear()
                    if batch:
                        self._upsert_native(target, batch, action="compact")
                        copied += len(batch)
                written = int(target.stats.doc_count)
                if written != copied:
                    # Every visible source document must survive the replacement exactly once.
                    raise ZvecWriteError(
                        f"compaction copied {copied} documents into a collection holding "
                        f"{written}; refusing to merge it"
                    )
                if written:
                    target.optimize(self._zvec.OptimizeOption(concurrency=concurrency))
                target.flush()
                target.close()
                target = None
                self._replace_compacted_collection(source, temporary, backup)
            finally:
                if target is not None:
                    with suppress(OSError, RuntimeError):
                        target.close()

    def _replace_compacted_collection(
        self,
        source: Collection,
        temporary: Path,
        backup: Path,
    ) -> None:
        with self._gate.write():
            source.close()
            self._collection = None
            spaces_dir = self.path / _SPACES_DIR
            moved_spaces = not getattr(self, "_is_child", False) and spaces_dir.exists()
            staged_spaces = temporary / _SPACES_DIR
            if moved_spaces:
                spaces_dir.replace(staged_spaces)
            # If the process stops between renames, the missing canonical path makes the
            # authoritative SQLite store rebuild this disposable index on the next open.
            try:
                self.path.replace(backup)
            except BaseException:
                if moved_spaces and staged_spaces.exists():
                    staged_spaces.replace(spaces_dir)
                self._collection = self._zvec.open(
                    str(self.path),
                    option=self._zvec.CollectionOption(read_only=False, enable_mmap=True),
                )
                raise
            try:
                temporary.replace(self.path)
            except BaseException:
                backup.replace(self.path)
                if moved_spaces and staged_spaces.exists():
                    staged_spaces.replace(spaces_dir)
                self._collection = self._zvec.open(
                    str(self.path),
                    option=self._zvec.CollectionOption(read_only=False, enable_mmap=True),
                )
                raise
            replacement: Collection | None = None
            try:
                replacement = self._zvec.open(
                    str(self.path),
                    option=self._zvec.CollectionOption(read_only=False, enable_mmap=True),
                )
                replacement_watermark = _indexed_document_count(replacement.stats)
            except BaseException:
                if replacement is not None:
                    with suppress(OSError, RuntimeError):
                        replacement.close()
                self.path.replace(temporary)
                backup.replace(self.path)
                if moved_spaces and staged_spaces.exists():
                    staged_spaces.replace(spaces_dir)
                self._collection = self._zvec.open(
                    str(self.path),
                    option=self._zvec.CollectionOption(read_only=False, enable_mmap=True),
                )
                raise
            self._collection = replacement
            self._optimization_watermark = replacement_watermark
            self._flushes_since_optimization = 0
            self._flushes_since_compaction = 0

    def _upsert_native(
        self, collection: Collection, documents: Sequence[Doc], *, action: str
    ) -> None:
        """Copy already-native documents, in batches the writer will accept.

        Only _compact reaches this, and its documents come from iter_docs, so each carries
        the id the status check reports. upsert keeps its own list instead: the ids it needs are
        on the IndexDocument, not on the native document it builds from one.
        """
        for start in range(0, len(documents), _MAX_WRITE_BATCH):
            batch = list(documents[start : start + _MAX_WRITE_BATCH])
            ids = [str(document.id) for document in batch]
            statuses = collection.upsert(batch)
            self._check_statuses(
                action, ids, [statuses] if isinstance(statuses, Status) else statuses
            )

    def rebuild(
        self,
        documents: Iterable[IndexDocument],
        *,
        batch_size: int = _DEFAULT_REBUILD_BATCH_SIZE,
        optimize_concurrency: int = 0,
    ) -> int:
        """Replace this disposable collection (and any child spaces) from authoritative SQLite."""
        _require_positive(batch_size, "batch_size")
        if optimize_concurrency < 0:
            raise ValueError("optimize_concurrency must be a non-negative integer")

        with _INDEX_MAINTENANCE_LOCK, self._gate.write():
            self._reset_for_rebuild()
            count = 0
            batch: list[IndexDocument] = []
            for document in documents:
                batch.append(document)
                if len(batch) == batch_size:
                    self.upsert(batch)
                    count += len(batch)
                    batch.clear()
            if batch:
                self.upsert(batch)
                count += len(batch)
            if count:
                self.optimize(concurrency=optimize_concurrency)
            self.flush()
            return count

    def _stage_entity_spaces(self, stage_path: Path) -> dict[str, int]:
        entity_spaces = {sp: child.dimension for sp, child in self._entity_child_spaces().items()}
        spaces_dir = self.path / _SPACES_DIR
        for sp in entity_spaces:
            slug = _space_slug(sp)
            for name in (slug, f"{slug}.json"):
                src = spaces_dir / name
                if src.exists():
                    src.replace(stage_path / name)
        return entity_spaces

    def _restore_entity_spaces(self, entity_spaces: Mapping[str, int], stage_path: Path) -> None:
        if not entity_spaces:
            return
        spaces_dir = self.path / _SPACES_DIR
        spaces_dir.mkdir(parents=True, exist_ok=True)
        for sp, dim in entity_spaces.items():
            slug = _space_slug(sp)
            for name in (slug, f"{slug}.json"):
                staged = stage_path / name
                if staged.exists():
                    staged.replace(spaces_dir / name)
            self._ensure_entity_space(sp, dim)

    def _reset_for_rebuild(self) -> None:
        declared_spaces: dict[str, int] = {}
        entity_spaces: dict[str, int] = {}
        spaces_dir = self.path / _SPACES_DIR
        with TemporaryDirectory(
            prefix=f".{self.path.name}.rebuild-entities-",
            dir=self.path.parent,
            ignore_cleanup_errors=True,
        ) as entity_stage:
            stage_path = Path(entity_stage)
            if not getattr(self, "_is_child", False):
                children = self._child_spaces()
                declared_spaces = {sp: child.dimension for sp, child in children.items()}
                for child in self._all_child_spaces():
                    child.close()
                if hasattr(self, "_spaces"):
                    self._spaces.clear()
                entity_spaces = self._stage_entity_spaces(stage_path)
                if hasattr(self, "_entity_spaces"):
                    self._entity_spaces.clear()
                if spaces_dir.exists():
                    rmtree(spaces_dir)
            collection = self._require_collection()
            collection.destroy()
            self._collection = None
            self._collection = self._zvec.create_and_open(
                str(self.path),
                schema=self._schema,
                option=self._zvec.CollectionOption(read_only=False, enable_mmap=True),
            )
            self._optimization_watermark = 0
            self._flushes_since_optimization = 0
            self._flushes_since_compaction = 0
            self._restore_entity_spaces(entity_spaces, stage_path)
            for space_id, dim in declared_spaces.items():
                self.ensure_space(space_id, dim)

    def close(self) -> None:
        """Close and release Zvec's native file lock across all spaces; repeated calls are safe."""
        for child in self._all_child_spaces():
            child.close()
        with _INDEX_MAINTENANCE_LOCK, self._gate.write():
            if self._collection is None:
                return
            collection = self._collection
            self._collection = None
            collection.close()

    def _dense_query_by_memory(
        self,
        values: Sequence[float],
        *,
        limit: int,
        space_id: str | None,
        task: str | None,
        memory_type: str | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        place_id: str | None,
        identity_id: str | None,
        ef: int | None,
        exact: bool,
    ) -> list[tuple[str, str, float]]:
        self._validate_vector(values)
        _require_positive(limit, "limit")
        selected_ef = self.ef_search if ef is None else ef
        _require_positive(selected_ef, "ef")
        collection = self._require_collection()
        query = self._zvec.Query(
            field_name=_VECTOR_FIELD,
            vector=list(values),
            param=self._query_param(ef=min(_MAX_EF_SEARCH, max(selected_ef, limit)), exact=exact),
        )
        filter_expression = _filter_expression(
            space_id=space_id,
            task=task,
            memory_type=memory_type,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            place_id=place_id,
            identity_id=identity_id,
        )
        groups = collection.group_by_query(
            query=query,
            group_by_field_name=_MEMORY_ID_FIELD,
            group_count=(
                limit * _GROUP_OVERSAMPLE if self.quantization is IndexQuantization.NONE else limit
            ),
            topk_per_group=1,
            filter=filter_expression,
            include_vector=False,
            output_fields=[],
        )
        by_memory: dict[str, tuple[str, Doc]] = {
            str(group.group_by_value): (str(group.group_by_value), group.docs[0])
            for group in groups
            if group.docs
        }
        if len(by_memory) < limit:
            topk = max(_GROUP_FALLBACK_MINIMUM, limit * 4)
            ceiling = max(topk, limit * _MAX_EMBEDDINGS_PER_MEMORY)
            while len(by_memory) < limit:
                docs = collection.query(
                    queries=query,
                    topk=topk,
                    filter=filter_expression,
                    include_vector=False,
                    output_fields=[_MEMORY_ID_FIELD],
                )
                for doc in docs:
                    memory_id = _required_field(doc, _MEMORY_ID_FIELD)
                    current = by_memory.get(memory_id)
                    if current is None or _required_score(doc) < _required_score(current[1]):
                        by_memory[memory_id] = (memory_id, doc)
                if len(docs) < topk or topk >= ceiling:
                    break
                topk = min(topk * 2, ceiling)
        ordered = sorted(
            by_memory.values(),
            key=lambda entry: (_required_score(entry[1]), _required_id(entry[1])),
        )[:limit]
        return [
            (
                memory_id,
                _required_id(doc),
                max(0.0, min(1.0, 1.0 - _required_score(doc))),
            )
            for memory_id, doc in ordered
        ]

    def _dense_query(
        self,
        values: Sequence[float],
        *,
        limit: int,
        space_id: str | None,
        task: str | None,
        memory_type: str | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        place_id: str | None,
        identity_id: str | None,
        ef: int | None,
        exact: bool,
    ) -> list[Doc]:
        self._validate_vector(values)
        _require_positive(limit, "limit")
        selected_ef = self.ef_search if ef is None else ef
        _require_positive(selected_ef, "ef")
        collection = self._require_collection()
        query = self._zvec.Query(
            field_name=_VECTOR_FIELD,
            vector=list(values),
            param=self._query_param(ef=min(_MAX_EF_SEARCH, max(selected_ef, limit)), exact=exact),
        )
        filter_expression = _filter_expression(
            space_id=space_id,
            task=task,
            memory_type=memory_type,
            occurred_from=occurred_from,
            occurred_until=occurred_until,
            place_id=place_id,
            identity_id=identity_id,
        )
        groups = collection.group_by_query(
            query=query,
            group_by_field_name=_MEMORY_ID_FIELD,
            # The kernel already widens quantized routes for SQLite FP32 reranking. Keep
            # those parents instead of searching twice that pool and truncating by lossy
            # distances again. Unquantized routes retain their native-score oversampling.
            group_count=(
                limit * _GROUP_OVERSAMPLE if self.quantization is IndexQuantization.NONE else limit
            ),
            topk_per_group=1,
            filter=filter_expression,
            include_vector=False,
            output_fields=[],
        )
        by_memory = {str(group.group_by_value): group.docs[0] for group in groups if group.docs}
        if len(by_memory) >= limit:
            return _best_documents(by_memory.values(), limit)

        # Zvec documents group-by as best effort. Fill missing groups from progressively wider
        # ordinary results, bounded by SenseMem's maximum vectors per parent memory.
        topk = max(_GROUP_FALLBACK_MINIMUM, limit * 4)
        ceiling = max(topk, limit * _MAX_EMBEDDINGS_PER_MEMORY)
        while len(by_memory) < limit:
            docs = collection.query(
                queries=query,
                topk=topk,
                filter=filter_expression,
                include_vector=False,
                output_fields=[_MEMORY_ID_FIELD],
            )
            for doc in docs:
                memory_id = _required_field(doc, _MEMORY_ID_FIELD)
                current = by_memory.get(memory_id)
                if current is None or _required_score(doc) < _required_score(current):
                    by_memory[memory_id] = doc
            if len(docs) < topk or topk >= ceiling:
                break
            topk = min(topk * 2, ceiling)
        return _best_documents(by_memory.values(), limit)

    def _lexical_query(
        self,
        text: str,
        *,
        limit: int,
        space_id: str | None,
        task: str | None,
        memory_type: str | None,
        occurred_from: datetime | None,
        occurred_until: datetime | None,
        place_id: str | None,
        identity_id: str | None,
    ) -> list[Doc]:
        ngram_text = _ngram_text(text)
        queries = [
            self._zvec.Query(field_name=name, fts=self._zvec.Fts(match_string=match))
            for name, match in (
                (_CONTENT_FIELD, text),
                (_CONTENT_NGRAM_FIELD, ngram_text),
            )
            if match
        ]
        output_fields: list[str] = []
        if occurred_from is not None or occurred_until is not None:
            # Persisted FTS plans in Zvec 0.8 need their time-filter columns in the result
            # projection to keep Arrow's batch and schema aligned.
            output_fields.extend((_OCCURRED_AT_FIELD, _OCCURRED_END_FIELD))
        return self._require_collection().query(
            queries=queries,
            topk=limit,
            reranker=(
                self._zvec.RrfReRanker(rank_constant=_LEXICAL_RANK_CONSTANT)
                if len(queries) > 1
                else None
            ),
            filter=_filter_expression(
                space_id=space_id,
                task=task,
                memory_type=memory_type,
                occurred_from=occurred_from,
                occurred_until=occurred_until,
                place_id=place_id,
                identity_id=identity_id,
            ),
            include_vector=False,
            output_fields=output_fields,
        )

    def _build_schema(self) -> object:
        schema: object = self._zvec.CollectionSchema(
            name=_COLLECTION_NAME,
            fields=[
                *(
                    self._zvec.FieldSchema(
                        name=name,
                        data_type=self._zvec.DataType.STRING,
                        nullable=False,
                        index_param=self._zvec.FtsIndexParam(
                            tokenizer_name=tokenizer,
                            filters=list(filters),
                            extra_params=extra_params,
                        ),
                    )
                    for name, tokenizer, filters, extra_params in _FTS_FIELDS
                ),
                self._zvec.FieldSchema(
                    name=_MEMORY_ID_FIELD,
                    data_type=self._zvec.DataType.STRING,
                    nullable=False,
                ),
                self._zvec.FieldSchema(
                    name=_MEMORY_TYPE_FIELD,
                    data_type=self._zvec.DataType.STRING,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(),
                ),
                self._zvec.FieldSchema(
                    name=_OCCURRED_AT_FIELD,
                    data_type=self._zvec.DataType.INT64,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(enable_range_optimization=True),
                ),
                self._zvec.FieldSchema(
                    name=_OCCURRED_END_FIELD,
                    data_type=self._zvec.DataType.INT64,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(enable_range_optimization=True),
                ),
                self._zvec.FieldSchema(
                    name=_SPACE_FIELD,
                    data_type=self._zvec.DataType.STRING,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(),
                ),
                self._zvec.FieldSchema(
                    name=_TASK_FIELD,
                    data_type=self._zvec.DataType.STRING,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(),
                ),
                self._zvec.FieldSchema(
                    name=_PLACE_FIELD,
                    data_type=self._zvec.DataType.STRING,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(),
                ),
                # One memory can be about several people, so this is the one array field.
                # Zvec filters arrays only through contain_any/contain_all, which is
                # exactly the predicate an identity scope needs.
                self._zvec.FieldSchema(
                    name=_IDENTITY_FIELD,
                    data_type=self._zvec.DataType.ARRAY_STRING,
                    nullable=False,
                    index_param=self._zvec.InvertIndexParam(),
                ),
            ],
            vectors=[
                self._zvec.VectorSchema(
                    name=_VECTOR_FIELD,
                    data_type=self._zvec.DataType.VECTOR_FP32,
                    dimension=self.dimension,
                    index_param=self._vector_index_param(),
                )
            ],
        )
        return schema

    def _validate_schema(self, schema: CollectionSchema) -> None:  # noqa: C901 - one persisted schema
        if schema.name != _COLLECTION_NAME:
            _schema_mismatch(f"collection name is {schema.name!r}")
        fields = {field.name: field for field in schema.fields}
        if fields.keys() != _SCALAR_FIELDS:
            _schema_mismatch("scalar fields differ")
        for name, tokenizer, filters, extra_params in _FTS_FIELDS:
            content = fields[name]
            content_index = content.index_param
            if (
                content.data_type != self._zvec.DataType.STRING
                or content.nullable
                or not isinstance(content_index, FtsIndexParam)
                or content_index.type != self._zvec.IndexType.FTS
                or content_index.tokenizer_name != tokenizer
                or tuple(content_index.filters) != filters
                or content_index.extra_params != extra_params
            ):
                _schema_mismatch(f"{name} FTS field differs")
        identity = fields[_IDENTITY_FIELD]
        if (
            identity.data_type != self._zvec.DataType.ARRAY_STRING
            or identity.nullable
            or identity.index_param is None
            or identity.index_param.type != self._zvec.IndexType.INVERT
        ):
            _schema_mismatch(f"{_IDENTITY_FIELD} scalar field differs")
        for name in (
            _MEMORY_ID_FIELD,
            _MEMORY_TYPE_FIELD,
            _SPACE_FIELD,
            _TASK_FIELD,
            _PLACE_FIELD,
        ):
            field = fields[name]
            if (
                field.data_type != self._zvec.DataType.STRING
                or field.nullable
                or (name == _MEMORY_ID_FIELD and field.index_param is not None)
                or (
                    name != _MEMORY_ID_FIELD
                    and (
                        field.index_param is None
                        or field.index_param.type != self._zvec.IndexType.INVERT
                    )
                )
            ):
                _schema_mismatch(f"{name} scalar field differs")
        for name in (_OCCURRED_AT_FIELD, _OCCURRED_END_FIELD):
            field = fields[name]
            range_index = field.index_param
            if (
                field.data_type != self._zvec.DataType.INT64
                or field.nullable
                or not isinstance(range_index, InvertIndexParam)
                or range_index.type != self._zvec.IndexType.INVERT
                or not range_index.enable_range_optimization
            ):
                _schema_mismatch(f"{name} filter field differs")

        vectors = {vector.name: vector for vector in schema.vectors}
        if vectors.keys() != {_VECTOR_FIELD}:
            _schema_mismatch("vector fields differ")
        vector = vectors[_VECTOR_FIELD]
        index = vector.index_param
        expected_type = (
            self._zvec.IndexType.HNSW_RABITQ
            if self.quantization is IndexQuantization.RABITQ
            else self._zvec.IndexType.HNSW
        )
        expected_quantization = {
            IndexQuantization.NONE: self._zvec.QuantizeType.UNDEFINED,
            IndexQuantization.FP16: self._zvec.QuantizeType.FP16,
            IndexQuantization.INT8: self._zvec.QuantizeType.INT8,
            IndexQuantization.RABITQ: self._zvec.QuantizeType.RABITQ,
        }[self.quantization]
        if (
            vector.data_type != self._zvec.DataType.VECTOR_FP32
            or vector.dimension != self.dimension
            or not isinstance(index, (HnswIndexParam, HnswRabitqIndexParam))
            or index.type != expected_type
            or index.metric_type != self._zvec.MetricType.COSINE
            or index.m != _HNSW_M
            or index.ef_construction != _HNSW_EF_CONSTRUCTION
            or index.quantize_type != expected_quantization
            or (
                self.quantization is IndexQuantization.INT8
                and isinstance(index, HnswIndexParam)
                and index.quantizer_param.enable_rotate
            )
            or (
                self.quantization is IndexQuantization.RABITQ
                and (
                    not isinstance(index, HnswRabitqIndexParam)
                    or index.total_bits != _RABITQ_TOTAL_BITS
                    or index.num_clusters != _RABITQ_NUM_CLUSTERS
                    or index.sample_count != 0
                )
            )
        ):
            _schema_mismatch("FP32 cosine vector index differs")

    def _vector_index_param(self) -> object:
        if self.quantization is IndexQuantization.RABITQ:
            return self._zvec.HnswRabitqIndexParam(
                metric_type=self._zvec.MetricType.COSINE,
                m=_HNSW_M,
                ef_construction=_HNSW_EF_CONSTRUCTION,
                total_bits=_RABITQ_TOTAL_BITS,
                num_clusters=_RABITQ_NUM_CLUSTERS,
            )
        quantize_type = {
            IndexQuantization.NONE: self._zvec.QuantizeType.UNDEFINED,
            IndexQuantization.FP16: self._zvec.QuantizeType.FP16,
            IndexQuantization.INT8: self._zvec.QuantizeType.INT8,
        }[self.quantization]
        return self._zvec.HnswIndexParam(
            metric_type=self._zvec.MetricType.COSINE,
            m=_HNSW_M,
            ef_construction=_HNSW_EF_CONSTRUCTION,
            quantize_type=quantize_type,
            # Zvec's rotated INT8 cosine path returns unrelated neighbors even on a linear scan.
            quantizer_param=self._zvec.QuantizerParam(enable_rotate=False),
        )

    def _query_param(self, *, ef: int, exact: bool) -> object:
        param_type = (
            self._zvec.HnswRabitqQueryParam
            if self.quantization is IndexQuantization.RABITQ
            else self._zvec.HnswQueryParam
        )
        return param_type(ef=ef, is_linear=exact)

    def _validate_vector(self, values: Sequence[float]) -> None:
        if len(values) != self.dimension:
            raise ValueError(f"vector must contain exactly {self.dimension} values")
        if not all(map(math.isfinite, values)):
            raise ValueError("vector values must be finite")

    def _check_statuses(
        self,
        action: str,
        ids: Sequence[str],
        statuses: Sequence[Status],
        *,
        allow_not_found: bool = False,
    ) -> None:
        if len(statuses) != len(ids):
            raise ZvecWriteError(
                f"Zvec {action} returned {len(statuses)} statuses for {len(ids)} documents"
            )
        failures = []
        for document_id, status in zip(ids, statuses, strict=False):
            if status.ok() or (
                allow_not_found and status.code() == self._zvec.StatusCode.NOT_FOUND
            ):
                continue
            message = str(status.message())
            if _FILE_DESCRIPTOR_FAILURE.search(message):
                raise OSError(
                    errno.EMFILE,
                    "Zvec could not open an index file because the process "
                    "file-descriptor limit was reached",
                )
            failures.append(f"{document_id}: {status.code().name}: {message}")
        if failures:
            raise ZvecWriteError(f"Zvec {action} failed: {'; '.join(failures)}")

    def _require_collection(self) -> Collection:
        if self._collection is None:
            raise RuntimeError("Zvec index is closed")
        return self._collection


def _require_file_descriptor_headroom(required: int = 0) -> None:
    usage = _file_descriptor_usage()
    if usage is None:
        return
    opened, soft_limit = usage
    if opened + required + _FILE_DESCRIPTOR_RESERVE <= soft_limit:
        return
    raise OSError(
        errno.EMFILE,
        "Zvec operation refused before file descriptor exhaustion: "
        f"{opened} descriptors are open, {required} persisted index files may be opened, "
        f"and the soft limit is {soft_limit}; rebuild the disposable index to compact segments",
    )


def _file_descriptor_pressure() -> bool:
    usage = _file_descriptor_usage()
    if usage is None:
        return False
    opened, soft_limit = usage
    reserve = min(
        _FILE_DESCRIPTOR_MAINTENANCE_RESERVE_MAX,
        max(
            _FILE_DESCRIPTOR_RESERVE + _FILE_DESCRIPTOR_COMPACTION_HEADROOM,
            soft_limit // 2,
        ),
    )
    return opened + reserve > soft_limit


def _persisted_index_file_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        file.suffix in {".ipc", ".proxima", ".sst", ".wal"}
        for file in path.rglob("*")
        if file.is_file() and _SPACES_DIR not in file.relative_to(path).parts
    )


def _persisted_segment_count(path: Path) -> int:
    if not path.exists():
        return 0
    return max(
        sum(1 for file in path.rglob("*.ipc") if _SPACES_DIR not in file.relative_to(path).parts),
        sum(
            1 for file in path.rglob("*.proxima") if _SPACES_DIR not in file.relative_to(path).parts
        ),
        sum(1 for _file in (path / "idmap.0").glob("*.sst")),
    )


def _filter_expression(
    *,
    space_id: str | None = None,
    task: str | None = None,
    memory_type: str | None = None,
    occurred_from: datetime | None = None,
    occurred_until: datetime | None = None,
    place_id: str | None = None,
    identity_id: str | None = None,
) -> str | None:
    clauses = []
    if space_id is not None:
        clauses.append(f"{_SPACE_FIELD} = {_filter_literal(space_id, _SPACE_FIELD)}")
    if task is not None:
        clauses.append(f"{_TASK_FIELD} = {_filter_literal(task, _TASK_FIELD)}")
    if memory_type is not None:
        clauses.append(f"{_MEMORY_TYPE_FIELD} = {_filter_literal(memory_type, _MEMORY_TYPE_FIELD)}")
    clauses.extend(_scope_clauses(place_id, identity_id))
    if occurred_from is not None or occurred_until is not None:
        clauses.append(f"{_OCCURRED_AT_FIELD} > {_MISSING_OCCURRED_AT}")
    if occurred_from is not None:
        clauses.append(f"{_OCCURRED_END_FIELD} > {_timestamp(occurred_from)}")
    if occurred_until is not None:
        clauses.append(f"{_OCCURRED_AT_FIELD} < {_timestamp(occurred_until)}")
    if occurred_from is not None and occurred_until is not None and occurred_until <= occurred_from:
        raise ValueError("occurred_until must be later than occurred_from")
    return " AND ".join(clauses) or None


def _scope_clauses(place_id: str | None, identity_id: str | None) -> list[str]:
    """The caller-supplied predicates, each omitted when the grammar cannot spell its value."""
    clauses = []
    place_literal = None if place_id is None else _scope_literal(place_id, _PLACE_FIELD)
    if place_literal is not None:
        clauses.append(f"{_PLACE_FIELD} = {place_literal}")
    # contain_any with one value: Zvec's array grammar has no scalar equality, and one member is
    # what an identity scope asks. The index field is a projection, so a stale entry costs recall
    # only -- SQLite hydration reapplies the same predicate and decides.
    identity_literal = None if identity_id is None else _scope_literal(identity_id, _IDENTITY_FIELD)
    if identity_literal is not None:
        clauses.append(f"{_IDENTITY_FIELD} contain_any ({identity_literal})")
    return clauses


def _filter_literal(value: str, name: str) -> str:
    """Quote one value for Zvec's filter grammar, escaping rather than refusing an apostrophe.

    place_id is free text -- non-empty and trimmed is its whole contract -- so a room called
    "Ana's room" has to be expressible. Measured against a real 0.7 collection: the lexer treats
    a backslash as an escape only before an apostrophe, so \\' matches an apostrophe while every
    other backslash stands for itself (doubling one makes it match two). The two shapes the
    grammar therefore cannot spell are a backslash immediately before an apostrophe and one
    before the closing quote, and those are refused here -- at query time, where a refusal costs
    one search, never on the write path, where it would strand an already-committed outbox row.

    Internal fields (space, task, memory type) come from enumerated values, so a refusal is a
    bug. User scope values go through _scope_literal, which drops the predicate instead.
    """
    if not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty and trimmed")
    if value.endswith("\\") or "\\'" in value or any(ord(character) < 32 for character in value):
        raise ValueError(f"{name} contains characters unsupported by Zvec filters")
    return "'{}'".format(value.replace("'", "\\'"))


def _scope_literal(value: str, name: str) -> str | None:
    """Quote a caller's scope value, or drop its predicate when the grammar cannot spell it.

    A place or identity id the write path accepted -- attic\\, a name holding a tab -- has to
    be searchable: raising here turned a legal stored value into IndexUnavailableError, and a
    503 from REST. The pushdown is an optimisation, so omitting the clause is safe.

    # ponytail: an unrepresentable value narrows recall to whatever the post-filter window
    # holds, since SQLite hydration is what enforces the scope either way. Escaping the value
    # properly needs a grammar change in Zvec.
    """
    try:
        return _filter_literal(value, name)
    except ValueError:
        return None


def _timestamp(value: datetime | None) -> int:
    if value is None:
        return _MISSING_OCCURRED_AT
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("occurred_at filters must include a timezone")
    delta = value.astimezone(timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _end_timestamp(start: datetime | None, end: datetime | None) -> int:
    if end is not None:
        return _timestamp(end)
    timestamp = _timestamp(start)
    return timestamp if timestamp == _MISSING_OCCURRED_AT else timestamp + 1


def _required_score(document: Doc) -> float:
    if document.score is None:
        raise RuntimeError(f"Zvec query result {document.id!r} has no score")
    score = float(document.score)
    if not math.isfinite(score):
        raise RuntimeError(f"Zvec query result {document.id!r} has a non-finite score")
    return score


def _required_id(document: Doc) -> str:
    document_id = document.id
    if not document_id:
        raise RuntimeError("Zvec query result has no document ID")
    return document_id


def _required_field(document: Doc, name: str) -> str:
    value: object = document.field(name)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Zvec query result {_required_id(document)!r} has no {name}")
    return value


def _best_documents(documents: Iterable[Doc], limit: int) -> list[Doc]:
    return sorted(
        documents, key=lambda document: (_required_score(document), _required_id(document))
    )[:limit]


def _indexed_document_count(stats: CollectionStats) -> int:
    document_count = int(stats.doc_count)
    completeness = float(stats.index_completeness[_VECTOR_FIELD])
    if not math.isfinite(completeness) or not 0.0 <= completeness <= 1.0:
        raise RuntimeError("Zvec index completeness must be between zero and one")
    return round(document_count * completeness)


def _require_positive(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _ngram_text(text: str) -> str:
    """Drop the Latin words the stemmed field answers, leaving what only bigrams can reach."""
    return " ".join(_NGRAM_RUN.findall(_STEMMED_WORD.sub(" ", text)))


def _schema_mismatch(detail: str) -> NoReturn:
    raise ValueError(f"Zvec schema mismatch: {detail}; rebuild the disposable index")
