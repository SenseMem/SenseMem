"""Checks for the small public values and exception boundary."""

import pickle
from dataclasses import FrozenInstanceError, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sensemem import (
    FaceAnalysis,
    FaceEmbedding,
    IndexQuantization,
    MemoryPlugins,
    MemorySettings,
    ModelInput,
    PrefetchResult,
    SpeakerEmbedding,
    SpeechAnalysis,
    SpeechTurn,
    StreamInput,
    VisualRetrievalMatch,
    build_memory_composition,
)
from sensemem._resources import ResourceGroup, unique_resources
from sensemem.content import AssetRef, Blob
from sensemem.context_values import ContextUnknown, ContextUnknownKind
from sensemem.control_values import (
    MemoryIntent,
    MemoryOperation,
    MemoryOperationRecord,
    MemoryTrigger,
)
from sensemem.exceptions import (
    RETRYABLE_REASONS,
    IdentityNotFoundError,
    IndexUnavailableError,
    MemoryNotFoundError,
    ModelError,
    ModelOutputTruncatedError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.records import (
    AnswerChunk,
    AnswerResult,
    MemoryRecord,
    Page,
    PendingCapture,
    RetrievalCandidateTrace,
    RetrievalRejection,
    RetrievalTrace,
    SearchHit,
    SearchResult,
)
from sensemem.types import AbstentionReason, MemoryCategory, Modality

NOW = datetime(2026, 8, 27, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "value",
    [
        SpeechTurn(0, 100, "heard speech", "speaker_1"),
        SpeakerEmbedding("speaker_1", (1.0, 0.0)),
        SpeechAnalysis(
            (SpeechTurn(0, 100, "heard speech", "speaker_1"),),
            (SpeakerEmbedding("speaker_1", (1.0, 0.0)),),
        ),
        FaceEmbedding("face_1", (1.0, 0.0), (0.1, 0.2, 0.3, 0.4), 10),
        FaceAnalysis((FaceEmbedding("face_1", (1.0, 0.0), (0.1, 0.2, 0.3, 0.4)),)),
    ],
)
def test_perception_values_are_public_and_serializable(
    value: SpeechTurn | SpeakerEmbedding | SpeechAnalysis | FaceEmbedding | FaceAnalysis,
) -> None:
    assert type(value).__module__ == "sensemem.perception"
    restored = pickle.loads(pickle.dumps(value))
    assert type(restored) is type(value)
    assert restored == value


def test_visual_retrieval_match_is_validated_and_bound_to_a_query_image(tmp_path: Path) -> None:
    match = VisualRetrievalMatch("query", "memory", "source-image", 2, 0.8)
    assert pickle.loads(pickle.dumps(match)) == match
    assert asdict(match)["rank"] == 2
    with pytest.raises(FrozenInstanceError):
        match.rank = 1  # type: ignore[misc]
    with pytest.raises(ValidationError, match="rank"):
        VisualRetrievalMatch("query", "memory", "source-image", 0, 0.8)
    with pytest.raises(ValidationError, match="query image"):
        ModelInput(text="A text question", image_retrieval_matches=(match,))
    image = AssetRef(
        "query",
        modality=Modality.IMAGE,
        media_type="image/png",
        size_bytes=1,
        sha256="a" * 64,
        path=tmp_path / "image.png",
    )
    value = ModelInput(assets=(image,), image_retrieval_matches=(match,))
    assert value.image_retrieval_matches == (match,)


@pytest.mark.parametrize("cosine", [float("nan"), float("inf"), -1.01, 1.01, True])
def test_visual_retrieval_match_rejects_invalid_cosines(cosine: float) -> None:
    with pytest.raises(ValidationError, match="cosine"):
        VisualRetrievalMatch("query", "memory", "source-image", 1, cosine)


def test_index_quantization_is_a_stable_string_enum() -> None:
    assert tuple(mode.value for mode in IndexQuantization) == (
        "none",
        "fp16",
        "int8",
        "rabitq",
    )


def test_memory_record_metadata_is_detached_and_serializable() -> None:
    metadata = {"source": "camera"}
    memory = MemoryRecord(
        id="memory_1", content="A red screwdriver.", created_at=NOW, metadata=metadata
    )

    metadata["source"] = "microphone"

    assert memory.metadata == {"source": "camera"}
    assert memory.memory_type is MemoryCategory.SEMANTIC
    memory.metadata["source"] = "local edit"  # type: ignore[index]
    assert asdict(memory)["metadata"] == {"source": "local edit"}
    assert pickle.loads(pickle.dumps(memory)) == memory
    with pytest.raises(FrozenInstanceError):
        memory.content = "changed"  # type: ignore[misc]


def test_stream_input_snapshots_omni_parts_and_metadata() -> None:
    parts: list[str | Blob] = ["observation", Blob(b"image", "image/png")]
    metadata = {"source": "camera"}
    item = StreamInput(
        parts,
        occurred_at=NOW,
        occurred_end=NOW + timedelta(seconds=30),
        metadata=metadata,
        memory_type=MemoryCategory.EPISODIC,
    )

    parts[0] = "changed"
    metadata["source"] = "changed"

    assert item.content == ("observation", Blob(b"image", "image/png"))
    assert item.metadata == {"source": "camera"}
    assert pickle.loads(pickle.dumps(item)) == item
    with pytest.raises(ValidationError, match="timezone"):
        StreamInput("clip", occurred_at=NOW.replace(tzinfo=None))
    with pytest.raises(ValidationError, match="timezone"):
        StreamInput("clip", occurred_at="2026-08-31T09:00:00Z")  # type: ignore[arg-type]


def test_search_hit_is_flat_and_rejects_invalid_scores() -> None:
    hit = SearchHit(
        id="memory_1",
        content="A red screwdriver.",
        score=0.9,
        created_at=NOW,
        memory_type=MemoryCategory.EPISODIC,
    )

    assert hit.id == "memory_1"
    assert hit.content == "A red screwdriver."
    assert hit.memory_type is MemoryCategory.EPISODIC
    assert not hasattr(hit, "memory")
    with pytest.raises(ValidationError, match="between zero and one"):
        SearchHit(id="memory_1", content="A red screwdriver.", score=float("nan"), created_at=NOW)
    with pytest.raises(ValidationError, match="between zero and one"):
        SearchHit(id="memory_1", content="A red screwdriver.", score=1.1, created_at=NOW)
    with pytest.raises(ValidationError, match="memory_type"):
        MemoryRecord(
            id="memory_1",
            content="A red screwdriver.",
            created_at=NOW,
            memory_type="episodic",  # type: ignore[arg-type]
        )

    result = PrefetchResult(hits=(hit,))
    assert result.hits == (hit,)
    assert pickle.loads(pickle.dumps(result)) == result
    with pytest.raises(ValidationError, match="hits"):
        PrefetchResult(hits=(object(),))  # type: ignore[arg-type]


def test_retrieval_trace_values_are_immutable_and_bounded() -> None:
    hit = SearchHit(id="memory_1", content="memory", score=0.9, created_at=NOW)
    candidate = RetrievalCandidateTrace(
        memory_id=hit.id,
        index_ids=("embedding_1",),
        dense_relevance=0.9,
        dense_confidence=0.8,
        lexical_relevance=0.6,
        lexical_rerank_bonus=0.2,
        gate_relevance=0.8,
        base_relevance=0.9,
        reinforcement_factor=1.0,
        final_score=hit.score,
        rank=1,
    )
    result = SearchResult(
        hits=(hit,),
        trace=RetrievalTrace(
            candidates=(candidate,),
            candidate_limit=50,
            exhaustive=True,
        ),
    )

    assert pickle.loads(pickle.dumps(result)) == result
    assert tuple(reason.value for reason in RetrievalRejection) == (
        "stale_index",
        "occurrence_range",
        "missing_memory",
        "memory_type",
        "minimum_relevance",
        "ambiguity",
        "limit",
    )
    with pytest.raises(ValidationError, match="must not exceed one"):
        RetrievalCandidateTrace(
            memory_id=hit.id,
            index_ids=("embedding_1",),
            final_score=1.1,
        )


def test_media_inputs_are_explicit_immutable_values(tmp_path: Path) -> None:
    blob = Blob(b"image", "image/png", name="cat.png")
    opaque = AssetRef(id="asset_1", modality=Modality.IMAGE)
    resolved = _asset(tmp_path, "asset_1", Modality.IMAGE, "image/png")

    assert blob.media_type == "image/png"
    assert "data=" not in repr(blob)
    assert not opaque.is_resolved
    assert resolved.is_resolved
    assert str(resolved.path) not in repr(resolved)
    assert pickle.loads(pickle.dumps(resolved)) == resolved
    with pytest.raises(ValidationError, match="media_type"):
        Blob(b"image", "image/*")


def test_records_preserve_persisted_media_modality_and_allow_empty_derived_text(
    tmp_path: Path,
) -> None:
    image = _asset(tmp_path, "image_1", Modality.IMAGE, "image/png")
    audio = _asset(tmp_path, "audio_1", Modality.AUDIO, "audio/wav")

    image_record = MemoryRecord(
        id="memory_image",
        content="",
        created_at=NOW,
        assets=(image,),
        modality=Modality.IMAGE,
    )
    omni_hit = SearchHit(
        id="memory_omni",
        content="derived description",
        score=0.9,
        created_at=NOW,
        assets=(image, audio),
        modality=Modality.OMNI,
    )

    assert image_record.modality is Modality.IMAGE
    assert omni_hit.modality is Modality.OMNI
    with pytest.raises(ValidationError, match="content or media"):
        MemoryRecord(id="memory_1", content=" ", created_at=NOW)
    with pytest.raises(ValidationError, match="resolved"):
        MemoryRecord(
            id="memory_1",
            content="image",
            created_at=NOW,
            assets=(AssetRef("asset_1"),),
            modality=Modality.IMAGE,
        )


def test_public_values_reject_naive_times() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        MemoryRecord(id="memory_1", content="memory", created_at=NOW.replace(tzinfo=None))
    with pytest.raises(ValidationError, match="later than occurred_at"):
        MemoryRecord(
            id="memory_1",
            content="memory",
            created_at=NOW,
            occurred_at=NOW,
            occurred_end=NOW,
        )
    record = MemoryRecord(
        id="memory_1",
        content="memory",
        created_at=NOW,
        occurred_at=NOW,
        occurred_end=NOW + timedelta(minutes=5),
    )
    assert record.occurred_end == NOW + timedelta(minutes=5)


def test_answer_and_page_reuse_the_public_values() -> None:
    memory = MemoryRecord(id="memory_1", content="A red screwdriver.", created_at=NOW)
    hit = SearchHit(id=memory.id, content=memory.content, score=0.9, created_at=memory.created_at)

    assert AnswerResult(answer="It is in the toolbox.", hits=(hit,)).hits == (hit,)
    abstention = AnswerResult(
        answer="unknown",
        abstained=True,
        abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
    )
    assert abstention.abstention_reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    with pytest.raises(ValidationError, match="must agree"):
        AnswerResult(answer="unknown", abstained=True)
    assert Page(items=(memory,), next_cursor="cursor_1").items == (memory,)


def test_an_answer_chunk_is_either_a_delta_or_the_result_and_never_both() -> None:
    result = AnswerResult(answer="It is in the toolbox.")

    assert AnswerChunk(text="It is ").text == "It is "
    assert AnswerChunk(result=result).result is result
    assert AnswerChunk(text="It is ").result is None
    assert AnswerChunk(result=result).text == ""

    # Both shapes in one chunk, or neither, would make "join the deltas" and "wait for the
    # result" two different readings of the same stream.
    with pytest.raises(ValidationError, match="either text or a result"):
        AnswerChunk(text="It is ", result=result)
    with pytest.raises(ValidationError, match="either text or a result"):
        AnswerChunk()


def test_a_context_unknown_states_one_typed_reason() -> None:
    unknown = ContextUnknown(
        kind=ContextUnknownKind.SCOPE_EMPTY,
        detail="no memory matched the requested scope: place workshop",
    )

    assert unknown.kind is ContextUnknownKind.SCOPE_EMPTY
    for invalid in ({"kind": "scope_empty"}, {"detail": "  "}, {"detail": 7}):
        with pytest.raises(ValidationError):
            ContextUnknown(**{"kind": unknown.kind, "detail": unknown.detail, **invalid})  # type: ignore[arg-type]


def test_public_exceptions_have_stable_categories() -> None:
    assert issubclass(ValidationError, SenseMemError)
    assert issubclass(ValidationError, ValueError)
    assert issubclass(MemoryNotFoundError, SenseMemError)
    assert issubclass(MemoryNotFoundError, LookupError)
    assert issubclass(IndexUnavailableError, StorageError)
    assert issubclass(ModelOutputTruncatedError, ModelError)
    assert {
        ValidationError.code,
        MemoryNotFoundError.code,
        ModelError.code,
        ModelOutputTruncatedError.code,
        StorageError.code,
        IndexUnavailableError.code,
    } == {
        "validation_error",
        "memory_not_found",
        "model_error",
        "model_output_truncated",
        "storage_error",
        "index_unavailable",
    }


def test_public_errors_carry_optional_reason_stage_and_subject() -> None:
    plain = ModelError("embedding request failed")
    classified = ModelError(
        "embedding request failed",
        reason="rate_limited",
        stage="embed",
        subject="asset_image",
    )

    assert (plain.reason, plain.stage, plain.subject, plain.retryable) == (None, None, None, False)
    assert classified.reason == "rate_limited"
    assert classified.stage == "embed"
    assert classified.subject == "asset_image"
    assert classified.retryable is True
    assert str(classified) == "embedding request failed"


def test_retryability_is_a_lookup_on_reason_and_defaults_to_false() -> None:
    for reason in RETRYABLE_REASONS:
        assert ModelError("failed", reason=reason).retryable is True
    for reason in ("auth_failed", "request_rejected", "schema_unsupported", "invented_reason"):
        assert ModelError("failed", reason=reason).retryable is False


def test_single_condition_errors_default_their_own_reason() -> None:
    assert MemoryNotFoundError("missing").reason == "memory_not_found"
    assert IdentityNotFoundError("missing").reason == "identity_not_found"
    assert ValidationError("bad").reason == "input_invalid"
    assert ModelOutputTruncatedError("cut off").reason == "output_truncated"
    assert ModelOutputTruncatedError("cut off").retryable is False


def test_a_pending_capture_refuses_a_naive_clock_and_a_nonsense_attempt_count() -> None:
    assert PendingCapture(memory_id="a", enqueued_at=NOW).attempts == 0
    for enqueued_at in (None, NOW.replace(tzinfo=None)):
        with pytest.raises(ValidationError, match="enqueued_at must include a timezone"):
            PendingCapture(memory_id="a", enqueued_at=enqueued_at)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="attempts must not be negative"):
        PendingCapture(memory_id="a", enqueued_at=NOW, attempts=-1)
    # `bool` is an `int`, so a flag passed where a count belongs is rejected rather than counted.
    for attempts in (True, 1.0):
        with pytest.raises(ValidationError, match="attempts must be an integer"):
            PendingCapture(memory_id="a", enqueued_at=NOW, attempts=attempts)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="last_error must be text"):
        PendingCapture(memory_id="a", enqueued_at=NOW, last_error=7)  # type: ignore[arg-type]
    # The stage is the difference between "not searchable yet" and "searchable, owes formation",
    # so an unknown value is refused rather than reported as either.
    assert PendingCapture(memory_id="a", enqueued_at=NOW).awaiting == "enrichment"
    embedded = PendingCapture(memory_id="a", enqueued_at=NOW, awaiting="formation")
    assert embedded.awaiting == "formation"
    with pytest.raises(ValidationError, match="awaiting must be enrichment or formation"):
        PendingCapture(memory_id="a", enqueued_at=NOW, awaiting="indexing")  # type: ignore[arg-type]


def test_operation_record_superseded_names_a_version_per_memory() -> None:
    operation = MemoryOperation(intent=MemoryIntent.FORGET, target_ids=("a",))
    record = MemoryOperationRecord(
        operation_id=1,
        operation=operation,
        trigger=MemoryTrigger.MANUAL,
        applied_at=NOW,
        superseded=[("a", 1)],  # type: ignore[arg-type]
    )

    # The version is what makes the supersession reversible: a lineage rule may have split the
    # record's remaining validity, so restoring "whatever is newest" would restore the wrong one.
    assert record.superseded == (("a", 1),)
    assert (
        MemoryOperationRecord(
            operation_id=1, operation=operation, trigger=MemoryTrigger.MANUAL, applied_at=NOW
        ).superseded
        == ()
    )
    for version in (0, -1, True, 1.0):
        with pytest.raises(ValidationError, match="superseded version"):
            MemoryOperationRecord(
                operation_id=1,
                operation=operation,
                trigger=MemoryTrigger.MANUAL,
                applied_at=NOW,
                superseded=(("a", version),),  # type: ignore[arg-type]
            )
    with pytest.raises(ValidationError, match="superseded"):
        MemoryOperationRecord(
            operation_id=1,
            operation=operation,
            trigger=MemoryTrigger.MANUAL,
            applied_at=NOW,
            superseded=((" ", 1),),
        )


def test_search_hit_validates_place_id() -> None:
    hit = SearchHit(
        id="h1", content="keys on counter", score=0.9, created_at=NOW, place_id="kitchen"
    )
    assert hit.place_id == "kitchen"
    for invalid in ("", " ", " kitchen", "kitchen "):
        with pytest.raises(ValidationError, match="place_id must be non-empty and trimmed"):
            SearchHit(id="h1", content="keys", score=0.9, created_at=NOW, place_id=invalid)


def test_memory_settings_validates_bounds_on_construction() -> None:
    with pytest.raises(ValidationError, match="evidence_expansion_max_rows must be at most 500"):
        MemorySettings(evidence_expansion_max_rows=999)
    with pytest.raises(ValidationError, match="evidence_expansion_max_rows"):
        build_memory_composition(
            {
                "embedding": {"provider": "openai"},
                "settings": {"evidence_expansion_max_rows": 999},
            }
        )


def test_memory_plugins_exposes_resource_group() -> None:
    class _Resource:
        def close(self) -> None:
            pass

    embedder = _Resource()
    answerer = _Resource()
    plugins = MemoryPlugins(embedder=embedder, answerer=answerer)  # type: ignore[arg-type]
    assert isinstance(plugins, ResourceGroup)
    assert unique_resources((plugins,)) == (answerer, embedder)


def _asset(
    directory: Path,
    asset_id: str,
    modality: Modality,
    media_type: str,
) -> AssetRef:
    return AssetRef(
        id=asset_id,
        modality=modality,
        media_type=media_type,
        size_bytes=5,
        sha256="a" * 64,
        name=f"{asset_id}.bin",
        path=directory / asset_id,
    )
