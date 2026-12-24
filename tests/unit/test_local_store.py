"""LocalStore schema v31, lock ownership, metadata, and EmbeddingProjectionStore tests."""

from __future__ import annotations

import multiprocessing
import os
import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from sensemem.infrastructure.local import (
    DataDirectoryInUseError,
    IndexDocument,
    LocalStore,
    LocalStoreClosedError,
    StoredEmbedding,
    UnsupportedSchemaError,
    ZvecIndex,
)
from sensemem.infrastructure.local.store._schema import (
    REQUIRED_TABLES,
    SCHEMA_VERSION,
    table_names,
    user_version,
)
from sensemem.types import IndexQuantization


def _attempt_store_open(data_dir: str, sender: Connection) -> None:
    try:
        with LocalStore(data_dir):
            sender.send("opened")
    except DataDirectoryInUseError:
        sender.send("locked")
    finally:
        sender.close()


def _open_result(data_dir: Path) -> str:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_attempt_store_open, args=(str(data_dir), sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(10):
            process.terminate()
            pytest.fail("child process did not report its lock result")
        result = receiver.recv()
    finally:
        receiver.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(10)
    assert process.exitcode == 0
    assert isinstance(result, str)
    return result


def _document(
    embedding_id: str = "embedding-1",
    memory_id: str = "memory-1",
    *,
    values: tuple[float, ...] = (0.6, 0.8),
    space_id: str = "test-space",
    content: str = "A red tool is in drawer two",
) -> IndexDocument:
    return IndexDocument(
        embedding=StoredEmbedding(
            embedding_id=embedding_id,
            memory_id=memory_id,
            values=values,
            model_id="test-embedder",
            space_id=space_id,
            task="retrieval.document",
            created_at=datetime(2026, 8, 27, 1, 2, 3, tzinfo=timezone.utc),
            normalized=True,
        ),
        content=content,
        metadata_json='{"priority":2,"room":"workshop"}',
        memory_type="semantic",
        occurred_at=datetime(2026, 8, 27, 0, 2, 3, tzinfo=timezone.utc),
        occurred_end=datetime(2026, 8, 27, 0, 32, 3, tzinfo=timezone.utc),
        place_id="workshop",
    )


def test_data_directory_has_one_process_owner(tmp_path: Path) -> None:
    first_path = tmp_path / "first"
    second_path = tmp_path / "second"

    with LocalStore(first_path):
        with pytest.raises(DataDirectoryInUseError, match="already in use"):
            LocalStore(first_path)
        assert _open_result(first_path) == "locked"
        assert _open_result(second_path) == "opened"

    with LocalStore(first_path):
        pass


def test_distinct_directories_operate_concurrently(tmp_path: Path) -> None:
    dirs = [tmp_path / f"dir-{i}" for i in range(4)]

    def _run(idx: int) -> int:
        with LocalStore(dirs[idx]) as store:
            store.embeddings.upsert((_document(f"emb-{idx}", f"mem-{idx}"),))
            return store.embeddings.count()

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(_run, range(4)))
    assert counts == [1, 1, 1, 1]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits are not available")
def test_store_secures_existing_directory_and_created_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "shared"
    data_dir.mkdir(mode=0o755)
    data_dir.chmod(0o755)

    with LocalStore(data_dir) as store:
        assert stat.S_IMODE(data_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(store.database_path.stat().st_mode) == 0o600

    created_dir = tmp_path / "created"
    with LocalStore(created_dir):
        assert stat.S_IMODE(created_dir.stat().st_mode) == 0o700


def test_schema_v31_has_required_17_tables_and_enforces_foreign_keys(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 33
    assert len(REQUIRED_TABLES) == 19

    with LocalStore(tmp_path) as store:
        with closing(sqlite3.connect(store.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            assert user_version(connection) == SCHEMA_VERSION
            assert table_names(connection) >= REQUIRED_TABLES
            schema = "\n".join(
                str(row[0])
                for row in connection.execute(
                    "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
                )
            )
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert "tenant" not in schema.casefold()
        assert store.evidence_axis is not None
        assert store.claim_graph is not None
        assert store.salience is not None
        assert store.embeddings is not None


@pytest.mark.parametrize("version", [1, SCHEMA_VERSION - 1, SCHEMA_VERSION + 1])
def test_other_schema_versions_are_refused_without_changing_durable_data(
    tmp_path: Path, version: int
) -> None:
    doc = _document()
    with LocalStore(tmp_path) as store:
        store.embeddings.upsert((doc,))
    with closing(sqlite3.connect(tmp_path / "state.sqlite3")) as connection:
        connection.execute(f"PRAGMA user_version = {version}")
        connection.commit()
        before = tuple(connection.iterdump())

    with pytest.raises(UnsupportedSchemaError, match=f"unsupported local schema version {version}"):
        LocalStore(tmp_path)

    with closing(sqlite3.connect(tmp_path / "state.sqlite3")) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == version
        assert tuple(connection.iterdump()) == before
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    with LocalStore(tmp_path) as store:
        assert store.embeddings.list_embedding_ids(doc.embedding.memory_id) == (
            doc.embedding.embedding_id,
        )


def test_missing_required_table_at_current_version_is_refused(tmp_path: Path) -> None:
    with LocalStore(tmp_path):
        pass
    with closing(sqlite3.connect(tmp_path / "state.sqlite3")) as connection:
        connection.execute("DROP TABLE backfill_queue")
        connection.commit()

    with pytest.raises(UnsupportedSchemaError, match="missing required tables"):
        LocalStore(tmp_path)


def test_embedding_projection_store_and_zvec_round_trip(tmp_path: Path) -> None:
    first = _document("emb-1", "mem-1", values=(0.6, 0.8), content="blue wrench")
    second = _document("emb-2", "mem-1", values=(0.0, 1.0), content="spare valve")

    with LocalStore(tmp_path) as store:
        store.embeddings.upsert((first, second))
        assert store.embeddings.count() == 2
        assert store.embeddings.list_embedding_ids("mem-1") == ("emb-1", "emb-2")
        docs = store.embeddings.list_documents()
        assert [doc.embedding.embedding_id for doc in docs] == ["emb-1", "emb-2"]
        assert docs[0].place_id == "workshop"
        assert docs[0].embedding.values == pytest.approx((0.6, 0.8))

        with ZvecIndex(
            tmp_path / "zvec",
            dimension=2,
            quantization=IndexQuantization.NONE,
            primary_space_id="test-space",
        ) as index:
            assert index.rebuild(docs) == 2
            hits = index.search((0.6, 0.8), limit=2, space_id="test-space")
            assert hits[0].id == "emb-1"

        assert store.embeddings.delete_by_ids(("emb-2",)) == 1
        assert store.embeddings.list_embedding_ids("mem-1") == ("emb-1",)
        assert store.embeddings.delete_for_span("mem-1") == ("emb-1",)
        assert store.embeddings.count() == 0

    with pytest.raises(LocalStoreClosedError, match="closed"):
        store.embeddings.count()


def test_metadata_and_embedding_spaces_round_trip_and_rollback(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        store.update_metadata({"embedding.dimension": "2", "retired.marker": "pending"})
        assert store.get_metadata("embedding.dimension") == "2"

        store.write_embedding_spaces((("space-a", 4), ("space-b", 8), ("space-a", 4)))
        assert store.read_embedding_spaces() == (("space-a", 4), ("space-b", 8))

        with closing(sqlite3.connect(store.database_path)) as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_dim BEFORE UPDATE ON store_metadata
                WHEN NEW.key = 'embedding.dimension'
                BEGIN SELECT RAISE(ABORT, 'failed marker commit'); END
                """
            )
            connection.commit()

        with pytest.raises(sqlite3.IntegrityError, match="failed marker commit"):
            store.update_metadata(
                {
                    "retired.marker": None,
                    "embedding.dimension": "4",
                }
            )
        assert store.get_metadata("retired.marker") == "pending"
        assert store.get_metadata("embedding.dimension") == "2"


def test_list_active_identity_claims_uses_indexes_not_full_scan(tmp_path: Path) -> None:
    from sensemem.infrastructure.local.store.claim_graph import ClaimGraphStore
    from sensemem.infrastructure.local.store.evidence_axis import EvidenceAxisStore

    with LocalStore(tmp_path / "plan_check") as store:
        cg = ClaimGraphStore(store._connections)
        with store._connections.read_transaction() as conn:
            plan = conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT claim_id FROM (
                    SELECT claim_id FROM claims
                    WHERE status = 'active' AND kind = 'identity_binding'
                      AND predicate NOT IN ('candidate_link', 'candidate_same_as')
                    UNION
                    SELECT claim_id FROM claims
                    WHERE status = 'active' AND predicate IN ('same_as', 'face_observed')
                )
                """
            ).fetchall()
        details = " ".join(str(row["detail"]) for row in plan)
        assert "claims_kind_valid_idx" in details
        assert "SCAN claims" not in details
        assert "claims_predicate_status_valid_idx" in details
        assert cg.get_claims_by_ids([]) == ()
        axis_store = EvidenceAxisStore(
            connections=store._connections, data_dir=tmp_path / "plan_check"
        )
        assert axis_store.list_spans(limit=5) == ()


def test_process_executor_releases_slot_on_spawn_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from sensemem.builtin_plugins.doa import DoAPlugin
    from sensemem.kernel import plugin_runtime

    attempts = 0

    class _FlakyWorkerHandle:
        def __init__(self, plugin: object) -> None:
            nonlocal attempts
            del plugin
            attempts += 1
            if attempts == 2:
                raise RuntimeError("spawn failed")

        def call(self, message: object, timeout_s: float) -> tuple[str, object, bool]:
            del message, timeout_s
            return "ok", {"ok": True}, False

        def kill(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(plugin_runtime, "_WorkerHandle", _FlakyWorkerHandle)
    executor = plugin_runtime._ProcessExecutor(DoAPlugin(), max_standby=0, max_concurrency=1)
    try:
        # Drain the initial idle handle so the next call hits the cold-spawn path.
        executor._idle.clear()
        with pytest.raises(RuntimeError, match="spawn failed"):
            executor.call(("ping",), timeout_s=0.5)
        kind, payload, killed = executor.call(("ping",), timeout_s=0.5)
        assert (kind, payload, killed) == ("ok", {"ok": True}, False)
        assert attempts == 3
    finally:
        executor.close()
