"""The derived search projection: applying SQLite truth to Zvec through the outbox."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from threading import local

from opentelemetry.trace import Tracer

from sensemem.exceptions import StorageError
from sensemem.infrastructure.local.store.rows import IndexDocument, IndexOperation
from sensemem.kernel.derived import SPEECH_IDENTITIES_PREFIX, retrieval_document
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.runtime import (
    Index,
    Storage,
    translate_index_errors,
    translate_storage_errors,
)
from sensemem.kernel.tracing import Traced

# Bound each outbox read to the native index's upsert batch size.
OUTBOX_BATCH_SIZE = 1_024


# Flush once applied rows reach this threshold, on deletion, or at explicit maintenance/close.
# Unflushed mutations are searchable, but their outbox rows remain durable in SQLite until the
# native flush succeeds. A batch can exceed this threshold; it is not a crash-replay size cap.
INDEX_FLUSH_OPERATIONS = 256


_REINDEX_PAGE_SIZE = 256


class _DeferralState(local):
    active: bool = False


class Projection(Traced):
    """Apply committed SQLite truth to the Zvec projection through the durable outbox."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        storage: Storage,
        index: Index,
        lifecycle: Lifecycle,
    ) -> None:
        super().__init__(tracer)
        self._store = storage.store
        self._write_lock = storage.write_lock
        self._index = index
        self._lifecycle = lifecycle
        self._unflushed_operations: set[IndexOperation] = set()
        # Whether this session ever made Zvec durable, which is also whether it can have left a
        # segment behind. The index's own flush counter cannot answer that: it is seeded from the
        # files on disk at open, so it reports the previous owner's debt as if this session had
        # incurred it, and a session that only searched would merge on the strength of it.
        self._flushed = False
        # Whether *this* thread is inside an add_stream item write, so a concurrent add on
        # another thread keeps flushing before it returns. Thread-local rather than one shared
        # slot: two threads streaming at once saved and restored each other's value, so the second
        # to finish handed the first thread's id back and pinned deferral on a thread that had left
        # the stream -- every later drain on it silently returned without flushing the index.
        self._deferral = _DeferralState()

    def flush_pending(self) -> None:
        """Flush applied rows and merge what a writing session leaves; close() calls this last."""
        if self._unflushed_operations:
            with self._trace("sensemem.index.sync", kind="stage"):
                self.flush()
        # Every durable segment is a cost every later search pays, and the write-side merge bound
        # is 64 flushes, so a store under roughly 65 000 rows per session was handed to its next
        # owner segmented: merging five real stores recovered 24-47 % of their Zvec bytes and
        # 14-45 pp of search p50 without changing a result. Close is the one moment no writer is
        # waiting, so a session that flushed merges here when two or more segments are persisted.
        # A session that never flushed does not, even on a store that is carrying debt: opening
        # someone else's store to read it must hand back the bytes it was given, and the debt is
        # paid by the next writer anyway -- which is what bounds the growth, because otherwise one
        # record per session grew a 481 MB store by a segment and 5 MB every time it was closed.
        if not self._flushed:
            return
        with translate_index_errors("optimize the search index"):
            self._index.optimize_if_needed(minimum_flushes=2)

    def drain(self, *, force: bool = False) -> None:
        """Apply current SQLite truth to Zvec; flush and acknowledge once enough has been applied.

        Skipped inside an add_stream group, whose own bounds force it. Skipping only leaves
        rows pending: they are still durable in SQLite and the next drain applies them.
        """
        if not force and self._deferring:
            return
        with self._trace("sensemem.index.sync", kind="stage"):
            self._apply_outbox()

    def _apply_outbox(self) -> None:
        while True:
            with self._trace(
                "sensemem.index.sync.sqlite.read",
                kind="stage",
                failure_stage="index.sync",
            ):
                # Rows already applied and waiting for the batched flush stay pending in SQLite
                # until that flush acknowledges them; they are always the oldest pending rows, so
                # reading past the newest of them reads exactly what is not applied yet.
                applied_through = max(
                    (operation.operation_id for operation in self._unflushed_operations),
                    default=0,
                )
                with translate_storage_errors("read the search-index outbox"):
                    operations = self._store.index.pending_index_operations(
                        limit=OUTBOX_BATCH_SIZE, after=applied_through
                    )
                if not operations:
                    break
                last_by_embedding = {operation.embedding_id: operation for operation in operations}
                current = sorted(
                    last_by_embedding.values(), key=lambda operation: operation.operation_id
                )
                with translate_storage_errors("hydrate the search-index outbox"):
                    hydrated = self._store.index.read_index_documents(
                        tuple(operation.embedding_id for operation in current)
                    )
                    identity_memory_ids = tuple(
                        dict.fromkeys(
                            document.embedding.memory_id
                            for document in hydrated
                            if SPEECH_IDENTITIES_PREFIX in document.content
                        )
                    )
                    memories = self._store.records.read_memories(identity_memory_ids)
            by_id = {document.embedding.embedding_id: document for document in hydrated}
            asset_ids = {
                memory.memory_id: frozenset(asset.asset_id for asset in memory.assets)
                for memory in memories
            }
            documents = [
                retrieval_document(
                    by_id[operation.embedding_id],
                    asset_ids.get(
                        by_id[operation.embedding_id].embedding.memory_id,
                        frozenset(),
                    ),
                )
                for operation in current
                if operation.embedding_id in by_id
            ]
            deleted_ids = [
                operation.embedding_id
                for operation in current
                if operation.embedding_id not in by_id
            ]
            with (
                self._trace(
                    "sensemem.index.sync.zvec.apply",
                    kind="stage",
                    failure_stage="index.sync",
                ),
                translate_index_errors("update the search index"),
            ):
                if deleted_ids:
                    self._index.delete(deleted_ids)
                if documents:
                    self._index.upsert(documents)
            self._unflushed_operations.update(operations)
            # A deletion is made durable before its call returns: an erased record must not stay
            # in the index, nor be named by a pending outbox row, for the sake of write latency.
            if deleted_ids or len(self._unflushed_operations) >= INDEX_FLUSH_OPERATIONS:
                self.flush()
        # A flush that failed in an earlier drain left the set at the bound; retry it here even
        # when no new row arrived, so a read-only workload also heals the index.
        if len(self._unflushed_operations) >= INDEX_FLUSH_OPERATIONS:
            self.flush()

    def flush(self) -> None:
        """Make the applied Zvec changes durable, then acknowledge exactly their outbox rows."""
        if not self._unflushed_operations:
            return
        operations = tuple(self._unflushed_operations)
        with (
            self._trace(
                "sensemem.index.sync.zvec.flush",
                kind="stage",
                failure_stage="index.sync",
            ),
            translate_index_errors("update the search index"),
        ):
            self._index.flush()
        self._flushed = True
        # A failed flush above keeps the set, so the next drain retries without re-applying. Cleared
        # here, before optimize and acknowledge: if either fails the rows are re-applied (idempotent
        # upsert or delete) and acknowledged by the next drain, and a compaction inside
        # optimize_if_needed never runs over unflushed documents.
        self._unflushed_operations.clear()
        with (
            self._trace(
                "sensemem.index.sync.zvec.optimize",
                kind="stage",
                failure_stage="index.sync",
            ),
            translate_index_errors("update the search index"),
        ):
            self._index.optimize_if_needed()
        with (
            self._trace(
                "sensemem.index.sync.sqlite.ack",
                kind="stage",
                failure_stage="index.sync",
            ),
            translate_storage_errors("acknowledge the search-index outbox"),
        ):
            acknowledged = self._store.index.acknowledge_index_operations(operations)
        if acknowledged != len(operations):
            raise StorageError(
                "search-index outbox changed while it was being acknowledged",
                reason="flush_failed",
            )

    def _index_documents(self) -> Iterator[IndexDocument]:
        after: tuple[datetime, str] | None = None
        while True:
            with translate_storage_errors("read memories for reindexing"):
                memories = self._store.records.list_memories(limit=_REINDEX_PAGE_SIZE, after=after)
            if not memories:
                return
            asset_ids = {
                memory.memory_id: frozenset(asset.asset_id for asset in memory.assets)
                for memory in memories
            }
            with translate_storage_errors("hydrate memories for reindexing"):
                yield from (
                    retrieval_document(
                        document,
                        asset_ids[document.embedding.memory_id],
                    )
                    for document in self._store.index.read_memory_index_documents(
                        tuple(memory.memory_id for memory in memories)
                    )
                )
            last = memories[-1]
            after = (last.created_at, last.memory_id)

    @contextmanager
    def deferred(self, *, defer: bool) -> Iterator[None]:
        """Defer the calling thread's index commits for the block when defer.

        Scoped to the item write rather than the whole stream because add_stream is a
        generator: its body runs on whichever thread calls next, so a consumer that hands the
        iterator between workers opened the group on one thread and left it on another. Entering
        and leaving on the same thread within one resumption keeps every thread the stream ran on
        clear of a deferral nothing would ever lift, and a consumer's own writes between two
        yields flush the way they would outside the stream.
        """
        if not defer:
            yield
            return
        outer = self._deferring
        self._deferral.active = True
        try:
            yield
        finally:
            self._deferral.active = outer

    @property
    def _deferring(self) -> bool:
        """Whether the calling thread is inside a deferred add_stream item write."""
        return self._deferral.active

    def reindex(self) -> int:
        with (
            self._trace("sensemem.reindex", kind="operation"),
            self._lifecycle.operation(),
            self._write_lock,
        ):
            # Flushed and acknowledged first: the checkpoint below queues every embedding that has
            # no pending row, so an applied-but-unacknowledged row would otherwise keep its
            # embedding out of the rebuild's replay if the rebuild fails.
            self.drain()
            self.flush()
            with translate_storage_errors("checkpoint a search-index rebuild"):
                self._store.index.queue_all_embeddings()
            memory_count = 0

            def documents() -> Iterator[IndexDocument]:
                nonlocal memory_count
                for document in self._index_documents():
                    if document.embedding.object_part == 0:
                        memory_count += 1
                    yield document

            with translate_index_errors("rebuild the search index"):
                self._index.rebuild(documents(), batch_size=_REINDEX_PAGE_SIZE)
            # Adds may commit SQLite while the rebuild owns the Zvec boundary. Replay instead of
            # blindly acknowledging so records committed after its SQLite scan cannot be lost.
            self.drain()
            self.flush()
            # That replay writes the whole checkpoint a second time, one durable segment per
            # flush-sized page, over the merged collection rebuild just wrote -- measured on a
            # 578 MB store as Zvec +143 % and search p50 7.8x. Merge them, or the repair the
            # operations guide recommends leaves the index worse than doing nothing.
            self._merge_segments()
            return memory_count

    def optimize(self) -> None:
        with (
            self._trace("sensemem.optimize", kind="operation"),
            self._lifecycle.operation(),
            self._write_lock,
        ):
            self.drain()
            self.flush()
            self._merge_segments()

    def _merge_segments(self) -> None:
        with translate_index_errors("optimize the search index"):
            self._index.optimize()
            self._index.flush()
