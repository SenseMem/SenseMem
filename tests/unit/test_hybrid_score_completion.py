from __future__ import annotations

import struct
from datetime import datetime, timezone
from pathlib import Path
from random import Random

import pytest

from sensemem.infrastructure.local.scoring import max_cosine_scores
from sensemem.infrastructure.local.store import IndexDocument, StoredEmbedding
from sensemem.infrastructure.local.zvec_index import ZvecIndex
from sensemem.models.base import EmbedTask


def test_completed_scores_match_the_real_zvec_cosine_scale(tmp_path: Path) -> None:
    dimension = 8
    generator = Random(20260908)
    query_vectors = [
        tuple(generator.uniform(-7.0, 7.0) for _index in range(dimension)),
        (11.0, -3.0, 5.0, 2.0, -9.0, 4.0, 1.0, -6.0),
    ]
    raw_documents = [
        tuple(generator.uniform(-13.0, 13.0) for _index in range(dimension))
        for _document_index in range(6)
    ]
    raw_documents.extend((query_vectors[1], tuple(-value for value in query_vectors[1])))
    # SQLite persists FP32, so use the values the completion path would unpack rather than the
    # Python inputs that existed before the durable write.
    documents = [
        struct.unpack(f"<{dimension}f", struct.pack(f"<{dimension}f", *vector))
        for vector in raw_documents
    ]
    now = datetime(2026, 9, 8, tzinfo=timezone.utc)
    indexed = tuple(
        IndexDocument(
            embedding=StoredEmbedding(
                embedding_id=f"document-{index}",
                memory_id=f"memory-{index}",
                values=tuple(vector),
                model_id="scale-test",
                space_id="scale-test:8",
                task=EmbedTask.DOCUMENT.value,
                created_at=now,
            ),
            content=f"document {index}",
            metadata_json="{}",
        )
        for index, vector in enumerate(documents)
    )

    maximum_error = 0.0
    with ZvecIndex(tmp_path / "scale-index", dimension=dimension) as index:
        index.upsert(indexed)
        index.flush()
        for query in query_vectors:
            native: dict[str, tuple[float, float]] = {}
            for hit in index.search(
                query,
                limit=len(indexed),
                space_id="scale-test:8",
                task=EmbedTask.DOCUMENT.value,
                exact=True,
            ):
                assert hit.confidence is not None
                native[hit.id] = (hit.relevance, hit.confidence)
            completed = max_cosine_scores(
                (query,),
                (
                    (document.embedding.embedding_id, document.embedding.values)
                    for document in indexed
                ),
            )
            assert native.keys() == completed.keys()
            for document_id in native:
                error = max(
                    abs(native[document_id][component] - completed[document_id][component])
                    for component in (0, 1)
                )
                maximum_error = max(maximum_error, error)
                assert native[document_id] == pytest.approx(
                    completed[document_id], rel=2e-6, abs=2e-6
                )

    assert maximum_error < 2e-6
