from __future__ import annotations

import math
import multiprocessing
import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

import sensemem.infrastructure.local.store.records as records_module
from sensemem import (
    FaceAnalysis,
    FaceEmbedding,
    SpeakerEmbedding,
    SpeechAnalysis,
    SpeechTurn,
)
from sensemem.infrastructure.local import (
    DataDirectoryInUseError,
    LocalStore,
    LocalStoreClosedError,
    StoredAsset,
    StoredEmbedding,
    StoredMemory,
    UnsupportedSchemaError,
)
from sensemem.infrastructure.local.store import SCHEMA_VERSION

_PARAMETER_BATCH_MODULES = (
    "_codec",
    "captures",
    "index",
    "media",
    "records",
)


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


def _memory(
    memory_id: str = "memory-1",
    content: str = "A red tool is in drawer two",
    *,
    created_at: datetime | None = None,
) -> StoredMemory:
    now = created_at or datetime(2026, 8, 27, 1, 2, 3, tzinfo=timezone.utc)
    return StoredMemory(
        memory_id=memory_id,
        content=content,
        metadata_json='{"room": "workshop", "priority": 2}',
        created_at=now,
        updated_at=now,
        occurred_at=now - timedelta(hours=1),
        occurred_end=now - timedelta(minutes=30),
    )


def _embedding(
    embedding_id: str = "embedding-1",
    memory_id: str = "memory-1",
    *,
    object_part: int = 0,
) -> StoredEmbedding:
    return StoredEmbedding(
        embedding_id=embedding_id,
        memory_id=memory_id,
        values=(0.6, 0.8),
        model_id="test-embedder",
        space_id="test-space",
        task="retrieval.document",
        created_at=datetime(2026, 8, 27, 1, 2, 3, tzinfo=timezone.utc),
        object_part=object_part,
        normalized=True,
    )


def _asset(
    content: bytes = b"image bytes",
    *,
    modality: str = "image",
    mime_type: str = "image/png",
    name: str | None = "image.png",
    transcript: str | None = None,
) -> StoredAsset:
    digest = sha256(content).hexdigest()
    return StoredAsset(
        asset_id=digest,
        modality=modality,
        mime_type=mime_type,
        size_bytes=len(content),
        sha256=digest,
        relative_path=f"assets/{digest[:2]}/{digest}",
        name=name,
        transcript=transcript,
        created_at=datetime(2026, 8, 27, 1, 2, 3, tzinfo=timezone.utc),
    )


def _video_asset(store: LocalStore, label: str) -> StoredAsset:
    """Write one memory that owns one fresh video asset."""
    asset = _asset(
        f"{label} frames".encode(),
        modality="video",
        mime_type="video/mp4",
        name=f"{label}.mp4",
    )
    store.records.write_memory(
        replace(_memory(label), content="", modality="video", assets=(asset,))
    )
    return asset


def _face_identity(store: LocalStore, asset: StoredAsset, vector: tuple[float, float]) -> str:
    return store.media.write_faces(
        asset.asset_id,
        FaceAnalysis((FaceEmbedding("face-0", vector, (0.1, 0.1, 0.4, 0.5)),)),
        model_id="sface",
        space_id="sface:test",
        minimum_similarity=0.99,
    )[0].identity_id


def _voice_identity(store: LocalStore, asset: StoredAsset, vector: tuple[float, float]) -> str:
    speaker_id = store.media.write_speech(
        asset.asset_id,
        SpeechAnalysis(
            turns=(SpeechTurn(0, 500, "hello", "0"),),
            speakers=(SpeakerEmbedding("0", vector),),
        ),
        model_id="cam++",
        space_id="cam++:test",
        minimum_similarity=0.99,
    )[0].speaker_id
    assert speaker_id is not None
    return speaker_id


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


def test_schema_is_local_and_enforces_foreign_keys(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        with closing(sqlite3.connect(store.database_path)) as connection:
            schema = "\n".join(
                str(row[0])
                for row in connection.execute(
                    "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
                )
            )
            assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert "tenant" not in schema.casefold()

        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            store.index.write_embedding(_embedding(memory_id="missing-memory"))


@pytest.mark.parametrize("version", [1, SCHEMA_VERSION - 1, SCHEMA_VERSION + 1])
def test_other_schema_versions_are_refused_without_changing_durable_data(
    tmp_path: Path, version: int
) -> None:
    with LocalStore(tmp_path) as store:
        store.records.write_memory(_memory(), (_embedding(),))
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
        assert store.records.read_memory(_memory().memory_id) is not None


def test_memory_embedding_and_outbox_round_trip(tmp_path: Path) -> None:
    memory = _memory()
    embedding = _embedding()

    with LocalStore(tmp_path) as store:
        assert store.records.write_memory(memory, (embedding,)) is True
        assert store.records.write_memory(memory, ()) is False

        stored_memory = store.records.read_memory(memory.memory_id)
        assert stored_memory is not None
        assert stored_memory.metadata_json == '{"priority":2,"room":"workshop"}'
        assert stored_memory.occurred_at == memory.occurred_at
        assert stored_memory.occurred_end == memory.occurred_end
        assert stored_memory.memory_type == "semantic"
        stored_embedding = store.index.read_embedding(embedding.embedding_id)
        assert stored_embedding is not None
        assert stored_embedding.values == pytest.approx(embedding.values)

        operations = store.index.pending_index_operations()
        assert [operation.action for operation in operations] == ["upsert"]
        assert store.index.pending_index_operations(after=operations[0].operation_id) == ()
        assert (
            store.index.pending_index_operations(after=operations[0].operation_id - 1) == operations
        )
        with pytest.raises(ValueError, match="after"):
            store.index.pending_index_operations(after=-1)
        assert store.index.acknowledge_index_operations(operations) == 1

        changed = replace(
            memory,
            content="A red tool is now on the workbench",
            updated_at=memory.updated_at + timedelta(seconds=1),
        )
        assert store.records.write_memory(changed) is False
        changed_operation = store.index.pending_index_operations()
        assert len(changed_operation) == 1
        assert changed_operation[0].action == "upsert"

        (document,) = store.index.read_index_documents((embedding.embedding_id,))
        assert document.content == changed.content
        assert document.memory_type == "semantic"
        assert document.occurred_at == changed.occurred_at
        assert document.occurred_end == changed.occurred_end
        assert document.embedding.embedding_id == embedding.embedding_id

        assert store.index.acknowledge_index_operations(changed_operation) == 1
        assert store.records.delete_memory(memory.memory_id) is True
        assert store.records.read_memory(memory.memory_id) is None
        assert store.index.read_embedding(embedding.embedding_id) is None
        assert store.index.read_index_documents((embedding.embedding_id,)) == ()
        deletion = store.index.pending_index_operations()
        assert len(deletion) == 1
        assert deletion[0].embedding_id == embedding.embedding_id
        assert deletion[0].action == "delete"

        store.update_metadata({"embedding.dimension": "2"})
        assert store.get_metadata("embedding.dimension") == "2"
        store.update_metadata({"embedding.dimension": None})
        assert store.get_metadata("embedding.dimension") is None

    with pytest.raises(LocalStoreClosedError, match="closed"):
        store.records.read_memory(memory.memory_id)


def test_read_memory_index_documents_returns_every_part_in_order(tmp_path: Path) -> None:
    memory = _memory()
    aggregate = _embedding(memory_id=memory.memory_id)
    child = _embedding("embedding-2", memory.memory_id, object_part=1)

    with LocalStore(tmp_path) as store:
        store.records.write_memory(memory, (child, aggregate))

        documents = store.index.read_memory_index_documents((memory.memory_id, "missing"))

    assert [document.embedding.embedding_id for document in documents] == [
        aggregate.embedding_id,
        child.embedding_id,
    ]


def test_read_memory_embedding_vectors_returns_matching_parts_in_parent_order(
    tmp_path: Path,
) -> None:
    first = _memory("memory-first")
    second = _memory("memory-second")
    first_aggregate = _embedding("first-aggregate", first.memory_id)
    first_child = replace(
        _embedding("first-child", first.memory_id, object_part=1),
        values=(1.0, 0.0),
    )
    second_aggregate = replace(
        _embedding("second-aggregate", second.memory_id),
        values=(0.0, 1.0),
    )
    other_space = replace(
        _embedding("other-space", first.memory_id, object_part=2),
        space_id="other-space",
    )

    with LocalStore(tmp_path) as store:
        store.records.write_memories(
            (first, second),
            (first_child, other_space, second_aggregate, first_aggregate),
        )

        vectors = tuple(
            store.index.iter_memory_embedding_vectors(
                (second.memory_id, "missing", first.memory_id),
                space_id="test-space",
                task="retrieval.document",
            )
        )

    by_memory: dict[str, list[tuple[float, ...]]] = {}
    for memory_id, vector in vectors:
        by_memory.setdefault(memory_id, []).append(vector)
    assert set(by_memory) == {first.memory_id, second.memory_id}
    assert len(by_memory[second.memory_id]) == 1
    assert by_memory[second.memory_id][0] == pytest.approx(second_aggregate.values)
    assert len(by_memory[first.memory_id]) == 2
    assert any(
        vector == pytest.approx(first_aggregate.values) for vector in by_memory[first.memory_id]
    )
    assert any(vector == pytest.approx(first_child.values) for vector in by_memory[first.memory_id])


def test_memory_and_embeddings_commit_atomically(tmp_path: Path) -> None:
    memory = _memory()
    first = _embedding("embedding-1")
    conflicting = _embedding("embedding-2")

    with LocalStore(tmp_path) as store:
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            store.records.write_memory(memory, (first, conflicting))

        assert store.records.read_memory(memory.memory_id) is None
        assert store.index.read_embedding(first.embedding_id) is None
        assert store.index.pending_index_operations() == ()


def test_batch_write_ranked_hydration_and_keyset_listing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base = datetime(2026, 8, 27, 1, 2, 3, tzinfo=timezone.utc)
    oldest = _memory("memory-a", created_at=base)
    newer_a = _memory("memory-b", created_at=base + timedelta(seconds=1))
    newer_b = _memory("memory-c", created_at=base + timedelta(seconds=1))
    # Every family module binds the bound by name at import, so each copy is lowered.
    for module in _PARAMETER_BATCH_MODULES:
        monkeypatch.setattr(
            f"sensemem.infrastructure.local.store.{module}.SQLITE_PARAMETER_BATCH", 2
        )

    with LocalStore(tmp_path) as store:
        assert store.records.write_memories((oldest, newer_a, newer_b)) == (True, True, True)
        hydrated = store.records.read_memories(
            (newer_a.memory_id, "missing", oldest.memory_id, newer_a.memory_id)
        )
        assert [memory.memory_id for memory in hydrated] == [
            newer_a.memory_id,
            oldest.memory_id,
            newer_a.memory_id,
        ]

        first_page = store.records.list_memories(limit=2)
        assert [memory.memory_id for memory in first_page] == ["memory-c", "memory-b"]
        cursor = (first_page[-1].created_at, first_page[-1].memory_id)
        second_page = store.records.list_memories(limit=2, after=cursor)
        assert [memory.memory_id for memory in second_page] == ["memory-a"]


def test_media_assets_round_trip_in_order_and_cache_transcript(tmp_path: Path) -> None:
    first = _asset()
    second = _asset(b"second image", name="second.png")
    memory = replace(
        _memory(),
        content="",
        modality="image",
        assets=(second, first),
    )

    with LocalStore(tmp_path) as store:
        embedding = _embedding(memory_id=memory.memory_id)
        assert store.records.write_memory(memory, (embedding,)) is True
        assert store.records.read_memory(memory.memory_id) == memory
        assert store.records.read_memories((memory.memory_id,)) == (memory,)
        assert store.records.list_memories() == (memory,)
        (document,) = store.index.read_index_documents((embedding.embedding_id,))
        assert document.content == ""
        assert store.media.read_assets((first.asset_id, "0" * 64, first.asset_id)) == (
            first,
            first,
        )
        assert store.media.set_asset_transcripts(((first.asset_id, "a red workbench"),)) == 1
        assert store.media.read_asset(first.asset_id) == replace(
            first,
            transcript="a red workbench",
        )
        assert store.media.set_asset_transcripts(((first.asset_id, ""),)) == 1
        assert store.media.read_asset(first.asset_id) == replace(first, transcript="")
        assert store.media.set_asset_transcripts((("f" * 64, "missing"),)) == 0


def test_visual_descriptions_are_keyed_by_asset_and_space(tmp_path: Path) -> None:
    """One caption per (asset content, vision space), so a new recipe cannot serve an old caption.

    media_assets enforces asset_id = sha256, so this key is the picture's own digest: a second
    memory over the same bytes reads the row the first one wrote.
    """
    first = _asset()
    second = _asset(b"second image", name="second.png")
    memory = replace(_memory(), content="", modality="image", assets=(first, second))

    with LocalStore(tmp_path) as store:
        store.records.write_memory(memory, (_embedding(memory_id=memory.memory_id),))
        assert store.media.read_visual_descriptions((), space_id="caption-v1") == {}
        assert store.media.read_visual_descriptions((first.asset_id,), space_id="caption-v1") == {}

        written = store.media.write_visual_descriptions(
            {first.asset_id: "a red bicycle", second.asset_id: "a blue door"},
            model_id="describer",
            space_id="caption-v1",
        )
        assert written == 2
        assert store.media.read_visual_descriptions(
            (second.asset_id, first.asset_id, "0" * 64),
            space_id="caption-v1",
        ) == {first.asset_id: "a red bicycle", second.asset_id: "a blue door"}

        # A different recipe shares no captions with the first, and does not evict it.
        assert store.media.read_visual_descriptions((first.asset_id,), space_id="caption-v2") == {}
        store.media.write_visual_descriptions(
            {first.asset_id: "a bicycle against a fence"},
            model_id="describer",
            space_id="caption-v2",
        )
        assert store.media.read_visual_descriptions((first.asset_id,), space_id="caption-v1") == {
            first.asset_id: "a red bicycle"
        }
        assert store.media.read_visual_descriptions((first.asset_id,), space_id="caption-v2") == {
            first.asset_id: "a bicycle against a fence"
        }

        # Re-describing an asset keeps the stored caption: identical documents is the whole point.
        assert (
            store.media.write_visual_descriptions(
                {first.asset_id: "something else entirely"},
                model_id="describer",
                space_id="caption-v1",
            )
            == 0
        )
        assert store.media.read_visual_descriptions((first.asset_id,), space_id="caption-v1") == {
            first.asset_id: "a red bicycle"
        }

        for blank in ("", "   "):
            with pytest.raises(ValueError, match="must not be blank"):
                store.media.write_visual_descriptions(
                    {first.asset_id: blank},
                    model_id="describer",
                    space_id="caption-v1",
                )
        with pytest.raises(ValueError):
            store.media.write_visual_descriptions(
                {first.asset_id: "orphan"},
                model_id="describer",
                space_id="   ",
            )
        # The foreign key is the asset: a caption for media this store never stored is refused.
        with pytest.raises(sqlite3.IntegrityError):
            store.media.write_visual_descriptions(
                {"0" * 64: "never stored"},
                model_id="describer",
                space_id="caption-v1",
            )


def test_visual_descriptions_outlive_the_memory_and_die_with_the_asset(tmp_path: Path) -> None:
    """Deleting a memory must not make re-adding the same picture pay for a caption again."""
    picture = _asset()
    memory = replace(_memory(), content="", modality="image", assets=(picture,))

    with LocalStore(tmp_path) as store:
        store.records.write_memory(memory, (_embedding(memory_id=memory.memory_id),))
        store.media.write_visual_descriptions(
            {picture.asset_id: "a red bicycle"},
            model_id="describer",
            space_id="caption-v1",
        )
        deleted, orphaned = store.records.delete_memory_with_assets(memory.memory_id)
        assert deleted is True
        assert tuple(asset.asset_id for asset in orphaned) == (picture.asset_id,)
        assert store.media.read_visual_descriptions((picture.asset_id,), space_id="caption-v1") == {
            picture.asset_id: "a red bicycle"
        }

        # It is the asset row that owns the caption, so erasing the asset cascades.
        with closing(sqlite3.connect(store.database_path)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("DELETE FROM media_assets WHERE asset_id = ?", (picture.asset_id,))
            connection.commit()
        assert (
            store.media.read_visual_descriptions((picture.asset_id,), space_id="caption-v1") == {}
        )


def test_a_store_missing_the_caption_table_at_the_current_version_is_refused(
    tmp_path: Path,
) -> None:
    """Required tables prevent an incomplete database from opening and writing."""
    with LocalStore(tmp_path):
        pass
    with closing(sqlite3.connect(tmp_path / "state.sqlite3")) as connection:
        connection.executescript("DROP TABLE visual_descriptions;")

    with pytest.raises(UnsupportedSchemaError, match="visual_descriptions"):
        LocalStore(tmp_path).close()


def test_speech_identity_is_stable_across_assets(tmp_path: Path) -> None:
    first = _asset(b"first voice", modality="audio", mime_type="audio/wav", name="first.wav")
    second = _asset(
        b"second voice",
        modality="audio",
        mime_type="audio/wav",
        name="second.wav",
    )
    first_memory = replace(_memory("first"), content="", modality="audio", assets=(first,))
    second_memory = replace(_memory("second"), content="", modality="audio", assets=(second,))

    with LocalStore(tmp_path) as store:
        store.records.write_memories((first_memory, second_memory))
        first_segments = store.media.write_speech(
            first.asset_id,
            SpeechAnalysis(
                turns=(
                    SpeechTurn(0, 800, "hello", "0"),
                    SpeechTurn(800, 1_600, "second speaker", "1"),
                ),
                speakers=(
                    SpeakerEmbedding("0", (1.0, 0.0)),
                    SpeakerEmbedding("1", (0.0, 1.0)),
                ),
            ),
            model_id="cam++",
            space_id="cam++:test",
        )
        second_segments = store.media.write_speech(
            second.asset_id,
            SpeechAnalysis(
                turns=(SpeechTurn(20, 900, "hello again", "0"),),
                speakers=(SpeakerEmbedding("0", (0.99, 0.1)),),
            ),
            model_id="cam++",
            space_id="cam++:test",
        )

        speaker_id = first_segments[0].speaker_id
        assert speaker_id is not None
        assert first_segments[1].speaker_id != first_segments[0].speaker_id
        assert second_segments[0].speaker_id == speaker_id
        assert first_segments[0].identity_score == 1.0
        assert second_segments[0].identity_score is not None
        assert second_segments[0].identity_score > 0.99
        store.entities.upsert_entity(speaker_id, label="Alice")
        renamed = store.media.read_speech(first.asset_id, space_id="cam++:test")
        assert renamed is not None and renamed[0].speaker_name == "Alice"
        store.entities.upsert_entity(speaker_id, label="Alicia")
        renamed = store.media.read_speech(second.asset_id, space_id="cam++:test")
        assert renamed is not None and renamed[0].speaker_name == "Alicia"
        assert store.media.read_asset(second.asset_id) == replace(second, transcript="hello again")


def test_speech_identity_uses_max_over_bounded_exemplars(tmp_path: Path) -> None:
    assets = tuple(
        _asset(
            f"voice-{index}".encode(),
            modality="audio",
            mime_type="audio/wav",
            name=f"voice-{index}.wav",
        )
        for index in range(4)
    )
    memories = tuple(
        replace(_memory(f"memory-{index}"), content="", modality="audio", assets=(asset,))
        for index, asset in enumerate(assets)
    )
    vectors = (
        (1.0, 0.0),
        (math.sqrt(3) / 2, 0.5),
        (0.5, math.sqrt(3) / 2),
        (0.5, math.sqrt(3) / 2),
    )

    with LocalStore(tmp_path) as store:
        store.records.write_memories(memories)
        identities = []
        scores = []
        for asset, vector in zip(assets, vectors, strict=True):
            segment = store.media.write_speech(
                asset.asset_id,
                SpeechAnalysis(
                    turns=(SpeechTurn(0, 500, "voice", "0"),),
                    speakers=(SpeakerEmbedding("0", vector),),
                ),
                model_id="cam++",
                space_id="cam++:test",
                minimum_similarity=0.8,
            )[0]
            identities.append(segment.speaker_id)
            scores.append(segment.identity_score)
        with closing(sqlite3.connect(store.database_path)) as connection:
            exemplars = connection.execute(
                "SELECT COUNT(*) FROM entity_exemplars WHERE modality = 'voice'"
            ).fetchone()[0]

    assert len(set(identities)) == 1
    assert scores[2] == pytest.approx(math.sqrt(3) / 2)
    assert exemplars == 4


def test_voice_exemplar_collection_keeps_a_hard_twenty_vector_bound(tmp_path: Path) -> None:
    assets = tuple(
        _asset(
            f"bounded-voice-{index}".encode(),
            modality="audio",
            mime_type="audio/wav",
            name=f"voice-{index}.wav",
        )
        for index in range(21)
    )
    memories = tuple(
        replace(_memory(f"bounded-{index}"), content="", modality="audio", assets=(asset,))
        for index, asset in enumerate(assets)
    )

    with LocalStore(tmp_path) as store:
        store.records.write_memories(memories)
        identity_ids = []
        for index, asset in enumerate(assets):
            angle = math.radians(index * 10)
            segment = store.media.write_speech(
                asset.asset_id,
                SpeechAnalysis(
                    turns=(SpeechTurn(0, 500, "voice", "0"),),
                    speakers=(SpeakerEmbedding("0", (math.cos(angle), math.sin(angle))),),
                ),
                model_id="cam++",
                space_id="cam++:test",
                minimum_similarity=0.98,
            )[0]
            identity_ids.append(segment.speaker_id)
        with closing(sqlite3.connect(store.database_path)) as connection:
            exemplar_count = connection.execute(
                "SELECT COUNT(*) FROM entity_exemplars WHERE modality = 'voice'"
            ).fetchone()[0]

    assert len(set(identity_ids)) == 1
    assert exemplar_count == 20


def test_face_trajectory_matching_preserves_observation_order(tmp_path: Path) -> None:
    video = _asset(
        b"ordered faces",
        modality="video",
        mime_type="video/mp4",
        name="ordered.mp4",
    )
    memory = replace(_memory(), content="", modality="video", assets=(video,))

    with LocalStore(tmp_path) as store:
        store.records.write_memory(memory)
        observations = store.media.write_faces(
            video.asset_id,
            FaceAnalysis(
                (
                    FaceEmbedding("face_0", (1.0, 0.0), (0.1, 0.1, 0.2, 0.2), 0),
                    FaceEmbedding(
                        "face_2",
                        (math.sqrt(3) / 2, 0.5),
                        (0.1, 0.1, 0.2, 0.2),
                        1_000,
                    ),
                    FaceEmbedding(
                        "face_10",
                        (0.5, math.sqrt(3) / 2),
                        (0.1, 0.1, 0.2, 0.2),
                        2_000,
                    ),
                )
            ),
            model_id="sface",
            space_id="sface:test",
            minimum_similarity=0.8,
            minimum_margin=0.05,
        )

    assert len({observation.identity_id for observation in observations}) == 1


def _drop_asset(store: LocalStore, label: str, asset: StoredAsset) -> None:
    """Delete the memory that owns one asset and then collect the orphaned asset."""
    deleted, unreferenced = store.records.delete_memory_with_assets(label)
    assert deleted is True
    assert [row.asset_id for row in unreferenced] == [asset.asset_id]
    assert store.media.delete_asset_if_unreferenced(asset.asset_id) is True


def _entity_rows(store: LocalStore) -> tuple[set[str], set[tuple[str, str]]]:
    with closing(sqlite3.connect(store.database_path)) as connection:
        entities = {str(row[0]) for row in connection.execute("SELECT entity_id FROM entities")}
        exemplars = {
            (str(row[0]), str(row[1]))
            for row in connection.execute("SELECT entity_id, modality FROM entity_exemplars")
        }
    return entities, exemplars


def test_an_entity_another_asset_still_observes_survives_the_collection(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        first = _video_asset(store, "first")
        second = _video_asset(store, "second")
        face_id = _face_identity(store, first, (1.0, 0.0))
        voice_id = _voice_identity(store, first, (0.0, 1.0))
        # The same person recorded twice resolves to the same entity both times.
        assert _face_identity(store, second, (1.0, 0.0)) == face_id
        assert _voice_identity(store, second, (0.0, 1.0)) == voice_id

        # face_observations.entity_id RESTRICTs, so a regression raises here, but
        # speech_segments.speaker_id only SET NULLs, so the speaker has to be read back.
        _drop_asset(store, "first", first)
        entities, _ = _entity_rows(store)
        faces = store.media.read_faces(second.asset_id, space_id="sface:test")
        speech = store.media.read_speech(second.asset_id, space_id="cam++:test")

    assert entities == {face_id, voice_id}
    assert faces is not None and faces[0].identity_id == face_id
    assert speech is not None and speech[0].speaker_id == voice_id


def test_memory_hydration_uses_one_wal_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = _asset()
    expected = replace(_memory(), content="", modality="image", assets=(asset,))

    with LocalStore(tmp_path) as store:
        store.records.write_memory(expected)
        original = records_module._read_memory_assets
        deleted = False

        def delete_between_selects(
            connection: sqlite3.Connection,
            memory_ids: tuple[str, ...],
        ) -> dict[str, tuple[StoredAsset, ...]]:
            nonlocal deleted
            if not deleted:
                deleted = True
                with closing(sqlite3.connect(store.database_path, isolation_level=None)) as writer:
                    writer.execute("PRAGMA foreign_keys = ON")
                    writer.execute(
                        "DELETE FROM memory_records WHERE memory_id = ?",
                        (expected.memory_id,),
                    )
            return original(connection, memory_ids)

        monkeypatch.setattr(records_module, "_read_memory_assets", delete_between_selects)
        assert store.records.read_memory(expected.memory_id) == expected
        assert store.records.read_memory(expected.memory_id) is None


@pytest.mark.parametrize(
    ("modality", "assets"),
    [
        ("text", (_asset(),)),
        ("image", ()),
        ("image", (_asset(modality="audio", mime_type="audio/wav"),)),
        ("omni", (_asset(),)),
    ],
)
def test_stored_memory_rejects_modality_asset_mismatches(
    modality: str,
    assets: tuple[StoredAsset, ...],
) -> None:
    with pytest.raises(ValueError, match=r"memories|modality|assets"):
        replace(_memory(), modality=modality, assets=assets)


def test_shared_assets_are_collected_only_after_the_last_reference(tmp_path: Path) -> None:
    asset = _asset()
    first = replace(_memory("memory-1"), modality="image", assets=(asset,))
    second = replace(_memory("memory-2"), modality="image", assets=(asset,))

    with LocalStore(tmp_path) as store:
        assert store.records.write_memories((first, second)) == (True, True)
        assert store.media.delete_asset_if_unreferenced(asset.asset_id) is False
        assert store.records.delete_memory_with_assets(first.memory_id) == (True, ())
        deleted, unreferenced = store.records.delete_memory_with_assets(second.memory_id)
        assert deleted is True
        assert unreferenced == (asset,)
        assert store.media.list_unreferenced_assets() == (asset,)
        assert store.media.delete_asset_if_unreferenced(asset.asset_id) is True
        assert store.media.delete_asset_if_unreferenced(asset.asset_id) is False


def test_conflicting_asset_metadata_rolls_back_the_memory_write(tmp_path: Path) -> None:
    image = _asset()
    audio = replace(image, modality="audio", mime_type="audio/wav", name="audio.wav")
    first = replace(_memory("memory-1"), modality="image", assets=(image,))
    conflicting = replace(_memory("memory-2"), modality="audio", assets=(audio,))

    with LocalStore(tmp_path) as store:
        store.records.write_memory(first)
        with pytest.raises(ValueError, match="conflicts with stored metadata"):
            store.records.write_memory(conflicting)
        assert store.records.read_memory(conflicting.memory_id) is None
        assert store.records.read_memory(first.memory_id) == first


def test_index_candidates_project_the_columns_ranking_reads(tmp_path: Path) -> None:
    with LocalStore(tmp_path / "state.sqlite3") as store:
        store.records.write_memories(
            (_memory("first", content="winter"), _memory("second", content="summer")),
            (
                _embedding("embedding-first", "first"),
                _embedding("embedding-second", "second"),
            ),
        )
        # Input order is the ranking order, so the projection has to preserve it rather than
        # return whatever order SQLite chose, and an unknown id has to drop out silently the way
        # the full-document read does.
        candidates = store.index.read_index_candidates(
            ("embedding-second", "embedding-missing", "embedding-first")
        )
        documents = store.index.read_index_documents(("embedding-first",))

    assert [candidate.memory_id for candidate in candidates] == ["second", "first"]
    # The projection has to agree with the read it replaces on every column ranking consults.
    assert candidates[1].embedding_id == documents[0].embedding.embedding_id
    assert candidates[1].occurred_at == documents[0].occurred_at
    assert candidates[1].occurred_end == documents[0].occurred_end


def test_pending_captures_are_globally_oldest_first_across_id_chunks(tmp_path: Path) -> None:
    """More than 900 ids are queried in chunks; the oldest rows may all be in the last one."""
    enqueued_at = datetime(2026, 9, 4, 9, tzinfo=timezone.utc)
    recent = tuple(f"recent-{index:04d}" for index in range(900))
    oldest = tuple(f"oldest-{index}" for index in range(10))
    with LocalStore(tmp_path) as store:
        store.captures.write_captures(
            (_memory(memory_id) for memory_id in oldest),
            enqueued_at=enqueued_at,
        )
        store.captures.write_captures(
            (_memory(memory_id) for memory_id in recent),
            enqueued_at=enqueued_at + timedelta(hours=1),
        )
        # The recent ids fill the first chunk, so the oldest are only visible in the second.
        pending = store.captures.pending_captures(limit=5, memory_ids=(*recent, *oldest))

    assert [row.memory_id for row in pending] == list(oldest[:5])


@pytest.mark.parametrize(
    ("table", "query", "parameters", "primary_key"),
    (
        (
            "embedding_text_span_pieces",
            "SELECT embedding_id, selector_position, piece_position, role, "
            "start_codepoint, end_codepoint, piece_sha256 FROM embedding_text_span_pieces "
            "WHERE embedding_id IN (?) "
            "ORDER BY embedding_id, selector_position, piece_position",
            ("embedding-1",),
            "sqlite_autoindex_embedding_text_span_pieces_",
        ),
        (
            "search_index_queue",
            "SELECT operation_id, embedding_id, action FROM search_index_queue "
            "WHERE operation_id > ? ORDER BY operation_id LIMIT ?",
            (0, 100),
            "INTEGER PRIMARY KEY",
        ),
    ),
    ids=("selectors", "outbox"),
)
def test_selector_and_outbox_reads_need_only_primary_key_indexes(
    tmp_path: Path,
    table: str,
    query: str,
    parameters: tuple[str | int, ...],
    primary_key: str,
) -> None:
    with (
        LocalStore(tmp_path) as store,
        closing(sqlite3.connect(store.database_path)) as connection,
    ):
        indexes = connection.execute(f"PRAGMA index_list({table})").fetchall()
        plan = connection.execute(f"EXPLAIN QUERY PLAN {query}", parameters).fetchall()

    assert all(row[3] == "pk" for row in indexes)
    assert any(primary_key in str(row[3]) for row in plan)
    assert not any("TEMP B-TREE" in str(row[3]) for row in plan)


def _turn(
    memory_id: str,
    content: str,
    *,
    occurred_at: datetime,
    modality: str = "text",
    memory_type: str = "episodic",
    assets: tuple[StoredAsset, ...] = (),
) -> StoredMemory:
    """One dated conversational turn, which is what a recall program reads."""
    return replace(
        _memory(memory_id, content, created_at=occurred_at),
        modality=modality,
        memory_type=memory_type,
        occurred_at=occurred_at,
        occurred_end=None,
        assets=assets,
    )


def _recall_corpus(store: LocalStore) -> datetime:
    """Write six turns in turn order, two of them sharing one timestamp."""
    start = datetime(2024, 9, 10, 9, 0, tzinfo=timezone.utc)
    store.records.write_memories(
        (
            _turn("turn-1", "booked a flight to Cairo", occurred_at=start),
            _turn("turn-2", "the Café was closed", occurred_at=start + timedelta(hours=1)),
            _turn("turn-3", "mentioned the Cairo hotel", occurred_at=start + timedelta(hours=2)),
            _turn("turn-4", "packed a bag", occurred_at=start + timedelta(hours=2)),
            _turn("turn-5", "flew home from CAIRO", occurred_at=start + timedelta(days=40)),
            _turn("turn-6", "bought a lamp", occurred_at=start + timedelta(days=41)),
        )
    )
    return start


def test_match_memories_returns_every_folded_substring_hit_in_time_order(tmp_path: Path) -> None:
    """The exhaustive counterpart to search: a predicate, an order, and a bound.

    Folding is NFKC casefold on both sides, so CAIRO and a full-width spelling reach the same
    rows SQLite's ASCII-only lower() would have split.
    """
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)

        matched = store.recall.match_memories(("cairo",))
        accented = store.recall.match_memories(("café",))
        # Written as a codepoint shift so the fullwidth spelling survives an editor that
        # normalizes source, which is exactly the fold this predicate has to do itself.
        widened = store.recall.match_memories(
            ("".join(chr(ord(letter) + 0xFEE0) for letter in "CAIRO"),)
        )

        assert [memory.memory_id for memory in matched] == ["turn-1", "turn-3", "turn-5"]
        assert [memory.memory_id for memory in accented] == ["turn-2"]
        assert widened == matched


def test_match_memories_intersects_terms_and_bounds_the_row_count(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)

        any_of = store.recall.match_memories(("cairo", "lamp"))
        all_of = store.recall.match_memories(("cairo", "hotel"), any_of=False)
        bounded = store.recall.match_memories(("cairo",), max_rows=2)

        assert [memory.memory_id for memory in any_of] == [
            "turn-1",
            "turn-3",
            "turn-5",
            "turn-6",
        ]
        assert [memory.memory_id for memory in all_of] == ["turn-3"]
        assert [memory.memory_id for memory in bounded] == ["turn-1", "turn-3"]


def test_match_memories_filters_by_window_modality_and_type(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        start = _recall_corpus(store)
        store.records.write_memories(
            (
                _turn(
                    "clip-1",
                    "[visual description:asset] the Cairo skyline",
                    occurred_at=start + timedelta(hours=3),
                    modality="video",
                    memory_type="semantic",
                    assets=(
                        _asset(
                            b"clip frames",
                            modality="video",
                            mime_type="video/mp4",
                            name="clip.mp4",
                        ),
                    ),
                ),
            )
        )

        in_window = store.recall.match_memories(
            ("cairo",),
            occurred_from=start,
            occurred_until=start + timedelta(days=1),
        )
        video_only = store.recall.match_memories(("cairo",), modality="video")
        semantic_only = store.recall.match_memories(("cairo",), memory_type="semantic")

        assert [memory.memory_id for memory in in_window] == ["turn-1", "turn-3", "clip-1"]
        assert [memory.memory_id for memory in video_only] == ["clip-1"]
        assert [memory.memory_id for memory in semantic_only] == ["clip-1"]


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"terms": ("",)}, "every term must be non-empty text"),
        ({"terms": "cairo"}, "terms must be a sequence of strings"),
        ({"max_rows": 0}, "max_rows must be between 1 and 500"),
        ({"max_rows": 501}, "max_rows must be between 1 and 500"),
        ({"max_rows": True}, "max_rows must be between 1 and 500"),
        ({"modality": "hologram"}, "modality is invalid"),
        ({"memory_type": "reflexive"}, "memory_type is invalid"),
        (
            {
                "occurred_from": datetime(2024, 9, 10, 9, tzinfo=timezone.utc),
                "occurred_until": datetime(2024, 9, 10, 8, tzinfo=timezone.utc),
            },
            "occurred_until must be later than occurred_from",
        ),
        (
            {"occurred_from": datetime(2024, 9, 10, 9, tzinfo=timezone.utc).replace(tzinfo=None)},
            "occurred_from must be timezone-aware",
        ),
    ],
)
def test_match_memories_rejects_an_unusable_predicate(
    tmp_path: Path,
    arguments: dict[str, object],
    error: str,
) -> None:
    with LocalStore(tmp_path) as store, pytest.raises(ValueError, match=error):
        store.recall.match_memories(**arguments)  # type: ignore[arg-type]


def test_memories_in_window_requires_both_bounds_and_places_undated_records(
    tmp_path: Path,
) -> None:
    """An undated record still has a place on the timeline: when it was stored.

    A window that dropped it would make "everything that happened in September" wrong for a
    corpus that dates some records and not others, and the answer prompt already tells the
    reader that created_at stands in for a missing event time.
    """
    with LocalStore(tmp_path) as store:
        start = _recall_corpus(store)
        undated = replace(
            _memory("undated-1", "no event time", created_at=start + timedelta(minutes=30)),
            occurred_at=None,
            occurred_end=None,
        )
        store.records.write_memories((undated,))

        windowed = store.recall.memories_in_window(
            occurred_from=start,
            occurred_until=start + timedelta(hours=2),
        )

        assert [memory.memory_id for memory in windowed] == ["turn-1", "undated-1", "turn-2"]
        with pytest.raises(ValueError, match="occurred_from and occurred_until are required"):
            store.recall.memories_in_window(
                occurred_from=start,
                occurred_until=None,  # type: ignore[arg-type]
            )


def test_neighbor_memories_reads_corpus_order_and_breaks_ties_by_insertion(
    tmp_path: Path,
) -> None:
    """Two turns share a timestamp, so the rowid is what "just before that" means.

    memory_records is a rowid table and every adapter writes one turn per add in turn order,
    which is the assumption this pins: without the tie-break the pair would come back in an
    order SQLite is free to change.
    """
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)

        around = store.recall.neighbor_memories(("turn-4",), before=2, after=1)
        forward_only = store.recall.neighbor_memories(("turn-1",), before=0, after=2)
        first_row = store.recall.neighbor_memories(("turn-1",), before=3, after=0)

        assert [memory.memory_id for memory in around] == ["turn-2", "turn-3", "turn-5"]
        assert [memory.memory_id for memory in forward_only] == ["turn-2", "turn-3"]
        assert first_row == ()


def test_neighbor_memories_merges_anchors_without_repeating_them(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)

        merged = store.recall.neighbor_memories(("turn-3", "turn-4", "turn-3"), before=1, after=1)
        bounded = store.recall.neighbor_memories(
            ("turn-3", "turn-4"), before=1, after=1, max_rows=1
        )

        assert [memory.memory_id for memory in merged] == ["turn-2", "turn-5"]
        assert [memory.memory_id for memory in bounded] == ["turn-2"]


def test_recall_orders_selected_ids_by_event_time_and_insertion_across_sql_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sensemem.infrastructure.local.store._codec.SQLITE_PARAMETER_BATCH", 2)
    start = datetime(2024, 9, 10, 9, tzinfo=timezone.utc)
    with LocalStore(tmp_path) as store:
        store.records.write_memories(
            (
                _turn("z-first", "first", occurred_at=start),
                _turn("m-middle", "middle", occurred_at=start),
                _turn("a-last", "last", occurred_at=start),
                _turn("later", "later", occurred_at=start + timedelta(days=1)),
                _turn("earlier", "earlier", occurred_at=start - timedelta(days=1)),
            )
        )

        ordered = store.recall.order_memory_ids(
            ("later", "a-last", "missing", "m-middle", "z-first", "earlier", "a-last")
        )

        assert ordered == ("earlier", "z-first", "m-middle", "a-last", "later")
        assert store.recall.order_memory_ids(()) == ()


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"before": 0, "after": 0}, "before and after must not both be zero"),
        ({"max_rows": 0}, "max_rows must be between 1 and 500"),
    ],
)
def test_neighbor_memories_rejects_an_unusable_span(
    tmp_path: Path,
    arguments: dict[str, object],
    error: str,
) -> None:
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)
        with pytest.raises(ValueError, match=error):
            store.recall.neighbor_memories(("turn-3",), **arguments)  # type: ignore[arg-type]


def test_a_missing_anchor_contributes_nothing_and_an_empty_anchor_set_reads_nothing(
    tmp_path: Path,
) -> None:
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)

        assert store.recall.neighbor_memories(()) == ()
        assert [
            memory.memory_id
            for memory in store.recall.neighbor_memories(("gone", "turn-1"), after=1)
        ] == ["turn-2"]


def test_recall_primitives_scope_to_one_entity(tmp_path: Path) -> None:
    with LocalStore(tmp_path) as store:
        clip = _video_asset(store, "clip")
        voice_id = _voice_identity(store, clip, (1.0, 0.0))

        scoped = store.recall.match_memories((), entity_id=voice_id)
        unknown = store.recall.match_memories((), entity_id="entity-that-never-existed")

        # The clip is in scope because its asset carries the speech segment that entity was bound from.
        assert [memory.memory_id for memory in scoped] == ["clip"]
        assert unknown == ()


def test_a_recall_primitive_reports_what_it_selected_not_what_hydration_kept(
    tmp_path: Path,
) -> None:
    """max_rows is applied while IDs are selected; scope is applied while they are hydrated."""
    with LocalStore(tmp_path) as store:
        _recall_corpus(store)

        bounded = store.recall.match_memories(("cairo",), max_rows=2)
        nowhere = store.recall.match_memories(("cairo",), max_rows=2, place_id="elsewhere")
        neighbors = store.recall.neighbor_memories(
            ("turn-3", "turn-4"), before=1, after=1, max_rows=1
        )

    assert [memory.memory_id for memory in bounded] == ["turn-1", "turn-3"]
    assert bounded.selected == 2
    assert nowhere.selected == 0
    assert tuple(nowhere) == ()
    assert neighbors.selected == 1


def test_write_speech_enrols_only_the_speaker_centroids_a_turn_uses(tmp_path: Path) -> None:
    """A centroid no turn is labelled with carries no speech and would only mint an entity."""
    asset = _asset(b"voice", modality="audio", mime_type="audio/wav", name="voice.wav")
    memory = replace(_memory("voice"), content="", modality="audio", assets=(asset,))

    with LocalStore(tmp_path) as store:
        store.records.write_memories((memory,))
        segments = store.media.write_speech(
            asset.asset_id,
            SpeechAnalysis(
                turns=(SpeechTurn(0, 800, "hello", "1"),),
                speakers=(
                    SpeakerEmbedding("0", (1.0, 0.0)),
                    SpeakerEmbedding("1", (0.0, 1.0)),
                    SpeakerEmbedding("2", (0.6, 0.8)),
                ),
            ),
            model_id="cam++",
            space_id="cam++:test",
        )
        with closing(sqlite3.connect(store.database_path)) as connection:
            entities = connection.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
            exemplars = connection.execute("SELECT COUNT(*) FROM entity_exemplars").fetchone()[0]

    assert [segment.speaker_id for segment in segments] == [segments[0].speaker_id]
    assert segments[0].speaker_id is not None
    assert (entities, exemplars) == (1, 1)
