"""Authoritative read projections must reject invalid writes, drop stale index IDs, preserve
SQLite snapshots, and rebuild a missing index without embedding stored content again."""

from __future__ import annotations

import math
import shutil
import sqlite3
import struct
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event

import pytest

import sensemem.infrastructure.local.store.semantics as semantics_module
from sensemem import EmbedTask, Memory, ModelInput
from sensemem._corroboration import EvidenceNode
from sensemem.exceptions import ModelError
from sensemem.infrastructure.local import LocalStore, StoredAsset, StoredEmbedding, StoredMemory
from sensemem.infrastructure.local.store import index as index_module
from sensemem.infrastructure.local.store._codec import optional_datetime_from_row
from sensemem.infrastructure.local.store._corroboration import _load_nodes
from sensemem.infrastructure.local.store.records import MemoryRecords
from sensemem.semantics import RecordSemantics
from sensemem.types import EvidenceBasis, Modality, RecordKind

_NOW = datetime(2026, 9, 2, 12, 0, 0, tzinfo=timezone.utc)


def _memory(memory_id: str, content: str) -> StoredMemory:
    return StoredMemory(
        memory_id=memory_id,
        content=content,
        metadata_json="{}",
        created_at=_NOW,
        updated_at=_NOW,
    )


def _embedding(
    embedding_id: str,
    memory_id: str,
    *,
    values: tuple[float, ...] = (0.6, 0.8),
    normalized: bool = True,
) -> StoredEmbedding:
    return StoredEmbedding(
        embedding_id=embedding_id,
        memory_id=memory_id,
        values=values,
        model_id="read-path-probe",
        space_id="read-path-probe:2",
        task="retrieval.document",
        created_at=_NOW,
        normalized=normalized,
    )


def _store_one(store: LocalStore, suffix: str, content: str) -> tuple[str, str]:
    memory_id = f"memory-{suffix}"
    embedding_id = f"embedding-{suffix}"
    store.records.write_memory(_memory(memory_id, content))
    store.index.write_embedding(_embedding(embedding_id, memory_id))
    return memory_id, embedding_id


def test_candidate_decoding_leaves_connection_available_to_another_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = Event(), Event()

    def decode(row: sqlite3.Row, key: str) -> datetime | None:
        entered.set()
        assert release.wait(5)
        return optional_datetime_from_row(row, key)

    with LocalStore(tmp_path) as store:
        memory_id, embedding_id = _store_one(store, "live", "a candidate")
        _stale_memory, stale_id = _store_one(store, "stale", "a deleted candidate")
        assert store.records.delete_memory("memory-stale")
        with store._connections.connection() as warm:
            pass
        monkeypatch.setattr(index_module, "optional_datetime_from_row", decode)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                store.index.read_index_candidates, (stale_id, embedding_id, "absent", embedding_id)
            )
            try:
                assert entered.wait(2)
                with store._connections.connection() as borrowed:
                    assert borrowed is warm
                    assert borrowed.execute("SELECT 1").fetchone()[0] == 1
            finally:
                release.set()
            candidates = future.result(timeout=2)
        assert tuple(candidate.memory_id for candidate in candidates) == (memory_id, memory_id)


def test_hydration_does_not_re_validate_a_stored_vector(tmp_path: Path) -> None:
    """A candidate hydrates on identity and text alone, whatever the stored vector holds.

    The vector is overwritten out of band with a non-finite, non-unit payload of the same byte
    length, which is the one corruption the length(vector) = dimension * 4 CHECK cannot see. A
    search must not spend an O(dimension) loop discovering it, because a search never reads it.
    """
    directory = tmp_path / "data"
    directory.mkdir()
    with LocalStore(directory) as store:
        _memory_id, embedding_id = _store_one(store, "corrupt", "the kitchen at dusk")
        database_path = store.database_path

    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE embeddings SET vector = ? WHERE embedding_id = ?",
            (struct.pack("<2f", float("nan"), 9.0), embedding_id),
        )
        connection.commit()
    with LocalStore(directory) as store:
        documents = store.index.read_index_documents((embedding_id,))
        assert len(documents) == 1
        assert documents[0].content == "the kitchen at dusk"
        assert documents[0].embedding.embedding_id == embedding_id


def test_writing_an_embedding_still_refuses_a_vector_it_must_not_store(tmp_path: Path) -> None:
    """The check hydration no longer repeats still guards the one place a vector arrives."""
    directory = tmp_path / "data"
    directory.mkdir()
    with LocalStore(directory) as store:
        store.records.write_memory(_memory("memory-guard", "the garden at noon"))
        non_finite = _embedding(
            "embedding-non-finite",
            "memory-guard",
            values=(float("nan"), 0.0),
            normalized=False,
        )
        with pytest.raises(ValueError, match="finite"):
            store.index.write_embedding(non_finite)

        empty_dimension = _embedding("embedding-empty", "memory-guard", values=(), normalized=False)
        with pytest.raises(ValueError, match="non-empty"):
            store.index.write_embedding(empty_dimension)

        not_unit_length = _embedding(
            "embedding-not-unit",
            "memory-guard",
            values=(0.6, 0.6),
            normalized=True,
        )
        with pytest.raises(ValueError, match="unit length"):
            store.index.write_embedding(not_unit_length)

        # Nothing partial was left behind, so the refusal is a refusal and not a rollback bug.
        assert (
            store.index.read_index_documents(
                ("embedding-non-finite", "embedding-empty", "embedding-not-unit")
            )
            == ()
        )


def test_hydration_drops_index_ids_sqlite_no_longer_knows(tmp_path: Path) -> None:
    """Zvec lags SQLite by design, so hydration is what removes an ID SQLite has dropped."""
    directory = tmp_path / "data"
    directory.mkdir()
    with LocalStore(directory) as store:
        live_memory, live = _store_one(store, "live", "the kitchen at dusk")
        stale_memory, stale = _store_one(store, "stale", "the garden at noon")

        assert [
            document.embedding.embedding_id
            for document in store.index.read_index_documents((live, stale))
        ] == [live, stale]

        assert store.records.delete_memory(stale_memory) is True

        # Order is still the caller's order, and the vanished ID is simply absent rather than
        # raising or shifting a neighbour into its place.
        hydrated = store.index.read_index_documents((stale, live, "embedding-never-existed"))
        assert [document.embedding.embedding_id for document in hydrated] == [live]
        assert store.index.read_index_documents((stale,)) == ()
        assert store.index.read_memory_index_documents(
            (stale_memory, live_memory)
        ) == store.index.read_index_documents((live,))


class _CountingEmbedder:
    """A deterministic embedder that can refuse to embed documents but still answer queries."""

    embedding_model = "read-path-probe"
    embedding_space = "read-path-probe:2:test"
    embedding_dimension = 2
    embedding_capabilities = frozenset({Modality.TEXT})

    def __init__(self) -> None:
        self.document_calls = 0
        self.refuse_documents = False

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        batch = tuple(inputs)
        if task is EmbedTask.DOCUMENT:
            self.document_calls += 1
            if self.refuse_documents:
                raise ModelError(
                    "the embedder was asked to re-embed stored content",
                    reason="server_error",
                )
        return tuple(_unit_vector(value.text or "") for value in batch)

    def close(self) -> None:
        return None


def _unit_vector(text: str) -> tuple[float, ...]:
    angle = float(sum(text.encode("utf-8")) % 360) * math.pi / 180.0
    return (math.cos(angle), math.sin(angle))


def test_a_missing_index_rebuilds_from_stored_vectors_without_re_embedding(
    tmp_path: Path,
) -> None:
    """Zvec is derived: deleting it must cost a hydration, never a model call.

    The embedder raises on any document embed once ingest is over, so the reopen below can only
    succeed by reading the FP32 vectors SQLite kept -- and the search that follows proves the
    rebuilt index holds real vectors rather than an empty collection.
    """
    embedder = _CountingEmbedder()
    with Memory(tmp_path, embedder=embedder) as memory:
        kitchen = memory.add("the kitchen at dusk")
        memory.add("the garden at noon")
    ingest_calls = embedder.document_calls
    assert ingest_calls > 0

    shutil.rmtree(tmp_path / "zvec")
    embedder.refuse_documents = True

    with Memory(tmp_path, embedder=embedder) as memory:
        results = memory.search("the kitchen at dusk", limit=2).hits
        assert kitchen.id in {result.id for result in results}

    assert embedder.document_calls == ingest_calls


def test_a_search_that_cannot_widen_does_not_count_survivors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The survivor count is only asked for where it can still change the widening decision.

    count_memories applies every scope predicate over the whole candidate window, and its one
    caller uses the number for nothing but deciding whether to rank deeper. A store holding fewer
    memories than one route returns has already exhausted its routes, so the answer cannot change
    the decision and the pass is pure cost -- on every search such a store ever serves.
    """
    counted: list[int] = []
    real_count = MemoryRecords.count_memories

    def counting(store: LocalStore, memory_ids: Sequence[str], **scope: object) -> int:
        counted.append(len(memory_ids))
        return real_count(store, memory_ids, **scope)  # type: ignore[arg-type]

    with Memory(tmp_path, embedder=_CountingEmbedder()) as memory:
        kitchen = memory.add("the kitchen at dusk")
        memory.add("the garden at noon")
        monkeypatch.setattr(MemoryRecords, "count_memories", counting)
        results = memory.search("the kitchen at dusk", limit=2).hits

    assert kitchen.id in {result.id for result in results}
    assert counted == []


def test_reindex_rebuilds_from_stored_vectors_without_re_embedding(tmp_path: Path) -> None:
    """The explicit rebuild entry point reads the same stored vectors as the implicit one."""
    embedder = _CountingEmbedder()
    with Memory(tmp_path, embedder=embedder) as memory:
        kitchen = memory.add("the kitchen at dusk")
        ingest_calls = embedder.document_calls
        embedder.refuse_documents = True

        assert memory.reindex() == 1
        results = memory.search("the kitchen at dusk", limit=2).hits
        assert kitchen.id in {result.id for result in results}
        assert embedder.document_calls == ingest_calls


def test_identity_evidence_memory_ids_chunks_beyond_sqlite_parameter_limit(tmp_path: Path) -> None:
    """Reading identity evidence for >1,000 memories must chunk cleanly instead of raising."""
    with LocalStore(tmp_path) as store:
        with store._connections.transaction() as connection:
            connection.execute(
                """
                INSERT INTO identities (identity_id, created_at, updated_at)
                VALUES ('person-1', ?, ?)
                """,
                (_NOW.isoformat(), _NOW.isoformat()),
            )
        memory_ids = tuple(f"mem-{index:04d}" for index in range(1_050))
        result = store.identities.identity_evidence_memory_ids("person-1", memory_ids)
        assert result == ()


def test_event_checkpoint_rejects_invalid_and_traversal_digests(tmp_path: Path) -> None:
    """Both CheckpointBlob construction and EventCheckpoint.verify reject traversal digests."""
    from pydantic import ValidationError as PydanticValidationError

    from sensemem.exceptions import ValidationError
    from sensemem.infrastructure.local.event_checkpoint import (
        CheckpointBlob,
        CheckpointChunk,
        EventCheckpoint,
    )

    with pytest.raises(PydanticValidationError, match="digest"):
        CheckpointBlob(
            digest="../outside",
            media_type="image/png",
            name="evil.png",
            size_bytes=4,
        )

    checkpoint = EventCheckpoint(tmp_path / "checkpoint.json", data_dir=tmp_path)
    forged_blob = CheckpointBlob.model_construct(
        digest="../outside",
        media_type="image/png",
        name="evil.png",
        size_bytes=4,
    )
    forged_chunk = CheckpointChunk.model_construct(
        media=(forged_blob,),
        occurred_at=_NOW,
        occurred_end=_NOW,
        stream_id="stream-1",
        context=None,
    )
    with pytest.raises(ValidationError, match="digest"):
        checkpoint.verify(forged_chunk)
    with pytest.raises(ValidationError, match="digest"):
        checkpoint.unpack(forged_chunk)


def test_delivery_evidence_keeps_snapshot_during_concurrent_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 10, 8, tzinfo=timezone.utc)
    with LocalStore(tmp_path) as store:
        store.records.write_memory(
            StoredMemory(
                memory_id="root",
                content="Original supporting observation.",
                metadata_json="{}",
                created_at=now,
                updated_at=now,
            )
        )

        def load_then_delete(
            connection: sqlite3.Connection, memory_id: str
        ) -> tuple[dict[str, EvidenceNode], bool]:
            nodes, truncated = _load_nodes(connection, memory_id)
            assert store.records.delete_memory(memory_id)
            return nodes, truncated

        monkeypatch.setattr(semantics_module, "_load_nodes", load_then_delete)
        nodes, records, truncated = store.semantics.delivery_evidence("root")
        assert tuple(nodes) == ("root",)
        assert not truncated
        assert tuple(record.content for record in records) == ("Original supporting observation.",)
        assert store.records.read_memory("root") is None


def test_unknown_semantic_version_cannot_hide_an_older_eligible_history(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    known_before = start + timedelta(days=2)
    with LocalStore(tmp_path) as store:
        store.records.write_memory(
            StoredMemory(
                memory_id="older",
                content="An earlier observation.",
                metadata_json="{}",
                created_at=start,
                updated_at=start,
            )
        )
        store.records.write_memory(
            StoredMemory(
                memory_id="later-claim",
                content="A claim not yet recorded at the cutoff.",
                metadata_json="{}",
                created_at=start + timedelta(days=1),
                updated_at=start + timedelta(days=3),
                context=RecordSemantics(
                    kind=RecordKind.EVENT,
                    basis=EvidenceBasis.MODEL_INFERENCE,
                    confidence=0.8,
                    valid_from=None,
                    valid_until=None,
                    recorded_at=start + timedelta(days=3),
                ),
            )
        )
        background = store.records.formation_history(
            known_before=known_before, exclude_ids=(), limit=1
        )
        assert tuple(record.memory_id for record in background) == ("older",)
        assert background[0].context is None


@pytest.mark.parametrize("place_id", (None, "selected", "absent"))
def test_scoped_hydration_reads_related_rows_only_for_selected_memories(
    tmp_path: Path, place_id: str | None
) -> None:
    now = datetime(2026, 10, 27, tzinfo=timezone.utc)
    memories = tuple(
        StoredMemory(
            memory_id=f"memory-{index}",
            content=f"source {index}",
            metadata_json="{}",
            created_at=now,
            updated_at=now,
            place_id="selected" if index == 0 else "excluded",
            modality="image",
            assets=(
                StoredAsset(
                    asset_id=f"{index:064x}",
                    modality="image",
                    mime_type="image/png",
                    size_bytes=1,
                    sha256=f"{index:064x}",
                    relative_path=f"assets/00/{index:064x}",
                    created_at=now,
                ),
            ),
        )
        for index in range(4)
    )
    statements: list[str] = []
    with LocalStore(tmp_path) as store:
        store.records.write_memories(memories)
        with store._connections.connection() as connection:
            connection.set_trace_callback(statements.append)
        result = store.records.read_memories(
            (*tuple(memory.memory_id for memory in reversed(memories)), "missing"),
            place_id=place_id,
        )
        expected = (
            tuple(reversed(memories))
            if place_id is None
            else (memories[0],)
            if place_id == "selected"
            else ()
        )
        assert result == expected
        related_reads = [
            statement
            for statement in statements
            if "FROM memory_assets AS ma" in statement or "FROM memory_semantics" in statement
        ]
        assert all("missing" not in statement for statement in related_reads)
        if place_id is not None:
            for memory_id in ("memory-1", "memory-2", "memory-3"):
                assert all(memory_id not in statement for statement in related_reads)
        if place_id == "absent":
            assert related_reads == []
