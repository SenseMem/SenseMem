"""Evidence expansion: widening a grounded window along the edges the kernel already wrote.

The measured failure these tests pin is the one a ranking cannot fix on its own. A question needs
several records; similarity finds the one that shares its words and leaves the rest unreached --
the reply to a retrieved question, the other observation from the same capture. Expansion follows
an authoritative column instead of a cosine, so it costs one indexed read and no model call.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from _feature_support import TinyEmbedder

from sensemem import (
    AnswerPolicy,
    AnswerResult,
    AssetRef,
    EmbedTask,
    Memory,
    MemoryCategory,
    MemorySettings,
    Modality,
    ModelInput,
    ObservationContext,
    SearchHit,
)
from sensemem.exceptions import ValidationError
from sensemem.kernel.grounding import pack_grounding
from sensemem.recall import RECALL_MAX_ROWS

NOW = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)


class _ScriptedEmbedder:
    """Places records at chosen angles from the query, so a test can dictate the ranking.

    The gate compares linked rows against the candidates the ask ranked, and that pool is
    min(100, limit * 3) deep. A hash embedder cannot say which record lands inside it, so a test
    about the gate has to choose: text mapped to an angle, the query at zero, and cosine order is
    the order the angles were written.
    """

    embedding_capabilities = frozenset({Modality.TEXT})
    embedding_model = "scripted-test"
    embedding_space = "scripted-test:2:l2-v1"
    embedding_dimension = 2

    def __init__(self, angles: Mapping[str, float]) -> None:
        self._angles = dict(angles)

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        vectors = []
        for value in inputs:
            angle = next(
                (turn for text, turn in self._angles.items() if text in value.text),
                math.pi / 2,
            )
            vectors.append((math.cos(angle), math.sin(angle)))
        return tuple(vectors)

    def close(self) -> None:
        return None


class _RecordingAnswerer:
    """An answerer that reports exactly the evidence it was handed, in the order it arrived."""

    generation_capabilities = frozenset({Modality.TEXT})
    generation_model = "recording-answerer"

    def __init__(self) -> None:
        self.grounded: list[tuple[SearchHit, ...]] = []
        self.questions: list[ModelInput] = []

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        grounded = tuple(hits)
        self.questions.append(question)
        self.grounded.append(grounded)
        return AnswerResult(answer="answered", hits=grounded)

    def close(self) -> None:
        return None


def _memory(
    tmp_path: Path,
    answerer: _RecordingAnswerer,
    *,
    evidence_expansion: bool = False,
    evidence_budget_chars: int | None = 24_000,
    evidence_expansion_max_rows: int = 24,
    embedder: object | None = None,
) -> Memory:
    return Memory(
        tmp_path / "store",
        embedder=embedder or TinyEmbedder(),  # type: ignore[arg-type]
        answerer=answerer,
        settings=MemorySettings(
            minimum_relevance=0.0,
            ambiguity_margin=0.0,
            evidence_expansion=evidence_expansion,
            evidence_expansion_max_rows=evidence_expansion_max_rows,
            evidence_budget_chars=evidence_budget_chars,
        ),
    )


def _capture(memory: Memory, source: str, *texts: str, minute: int = 0) -> tuple[str, ...]:
    """Commit several observations under one capture, the way a host's own session does."""
    return tuple(
        memory.add(
            text,
            occurred_at=NOW + timedelta(minutes=minute + offset),
            context=ObservationContext(source_id=source),
        ).id
        for offset, text in enumerate(texts)
    )


def _grounded_ids(answerer: _RecordingAnswerer) -> tuple[str, ...]:
    return tuple(hit.id for hit in answerer.grounded[-1])


def test_supplemental_recall_preserves_requested_memory_type(tmp_path: Path) -> None:
    class NeighborAnswerer(_RecordingAnswerer):
        def plan_recall(
            self,
            question: str,
            *,
            reference_at: datetime,
            corpus_digest: str,
            attempted: str = "",
        ) -> str:
            return (
                '{"shape":"sequence","steps":[{"op":"match","terms":["anchor"]},'
                '{"op":"neighbors","of":"step:0","before":0,"after":2}]}'
            )

    answerer = NeighborAnswerer()
    with Memory(
        tmp_path,
        embedder=_ScriptedEmbedder({"anchor": 0, "excluded": math.pi, "partner": math.pi / 2}),
        answerer=answerer,
        settings=MemorySettings(
            recall_planning=True,
            minimum_relevance=0.1,
            ambiguity_margin=0,
            evidence_budget_chars=None,
        ),
    ) as memory:
        context = ObservationContext(source_id="capture")
        anchor = memory.add("anchor fact", context=context, occurred_at=NOW)
        excluded = memory.add(
            "excluded episode",
            memory_type=MemoryCategory.EPISODIC,
            context=context,
            occurred_at=NOW + timedelta(minutes=1),
        )
        partner = memory.add(
            "partner fact", context=context, occurred_at=NOW + timedelta(minutes=2)
        )

        result = memory.ask("What follows anchor?", limit=1, memory_type=MemoryCategory.SEMANTIC)

        assert set(_grounded_ids(answerer)) == {anchor.id, partner.id}
        assert {hit.id for hit in result.hits} == {anchor.id, partner.id}
        assert excluded.id not in _grounded_ids(answerer)


def test_expansion_is_off_by_default_and_changes_nothing(tmp_path: Path) -> None:
    """With the setting off the grounded window is exactly what it has always been."""
    answerer = _RecordingAnswerer()
    with _memory(tmp_path, answerer, evidence_budget_chars=None) as memory:
        question_id, _answer_id = _capture(
            memory,
            "S1",
            "how long have you been into red art",
            "seven years now",
        )
        memory.ask("how long into red art?", limit=1)

    assert _grounded_ids(answerer) == (question_id,)
    assert "linked to the evidence above" not in (answerer.questions[-1].text or "")


def test_an_edge_that_selects_the_corpus_is_dropped_whole(tmp_path: Path) -> None:
    """One capture holding the corpus says nothing about the question, so it contributes nothing."""
    answerer = _RecordingAnswerer()
    with _memory(tmp_path, answerer, evidence_expansion=True, evidence_budget_chars=None) as memory:
        ids = _capture(memory, "S1", *(f"record {index} about red things" for index in range(12)))

        memory.ask("red things?", limit=1)

    grounded = _grounded_ids(answerer)
    assert grounded[0] in ids
    # The ceiling is four times the ask's own limit, and this capture links to eleven more rows.
    assert "linked to the evidence above" not in (answerer.questions[-1].text or "")


def test_expansion_never_displaces_the_window_the_ranking_earned(tmp_path: Path) -> None:
    """The required window is mandatory: expansion competes with the budget's tail, never with it."""
    answerer = _RecordingAnswerer()
    with _memory(tmp_path, answerer, evidence_expansion=True, evidence_budget_chars=None) as memory:
        _capture(memory, "S1", "a red wrench", "a red hammer", minute=0)
        _capture(memory, "S2", "a plain wooden crate", "a tin of nails", minute=10)
        window = tuple(hit.id for hit in memory.search("red wrench?", limit=2).hits)

        memory.ask("red wrench?", limit=2)

    grounded = _grounded_ids(answerer)
    assert grounded[: len(window)] == window, "the ranked window keeps its place and its order"


def test_evidence_expansion_max_rows_must_be_positive(tmp_path: Path) -> None:
    """Policy is validated once, at wiring, like every other setting."""
    with pytest.raises(ValidationError):
        Memory(
            tmp_path / "store",
            embedder=TinyEmbedder(),
            settings=MemorySettings(evidence_expansion=True, evidence_expansion_max_rows=0),
        )


def test_evidence_expansion_max_rows_is_bounded_by_the_store_read_it_becomes(
    tmp_path: Path,
) -> None:
    """The value goes straight to a recall read's own max_rows, which refuses 501.

    Unbounded at wiring, a caller who set it high opened a memory that worked and then raised a
    bare store ValueError out of every ask -- policy failing at query time instead of once.
    """
    with pytest.raises(ValidationError):
        Memory(
            tmp_path / "store",
            embedder=TinyEmbedder(),
            settings=MemorySettings(
                evidence_expansion=True, evidence_expansion_max_rows=RECALL_MAX_ROWS + 1
            ),
        )


# One anchor whose capture partner and whose place-mate are both linked, and only one slot for
# them: the place-mate is older, so corpus order gives it the slot and the capture supplies
# nothing the reader ends up holding.
_ONE_SLOT = {
    "an older note from the kitchen": 0.8,
    "a red wrench on the bench": 0.0,
    "and a red hammer beside it": 1.2,
}


def test_a_saturated_budget_adds_nothing_and_says_nothing(tmp_path: Path) -> None:
    """The note counts what expansion admitted, not what it happened to be linked to.

    A linked record is usually also a ranked record, so intersecting the window with the
    expansion read credited expansion for every row the ranked tail had already admitted. On a
    budget the ranking fills, that was a prompt telling the reader linked records followed its
    evidence when none had been added.
    """
    answerer = _RecordingAnswerer()
    with _memory(tmp_path, answerer, evidence_expansion=True, evidence_budget_chars=40) as memory:
        _capture(memory, "S1", "a red wrench", "a red hammer", "a red clamp")

        memory.ask("red?", limit=1)

    # The budget fits the window and nothing more, so the ranked tail spends it and expansion
    # admits no row -- and the prompt must not claim otherwise.
    assert "linked to the evidence above" not in (answerer.questions[-1].text or "")


def _hit(identifier: str, *, media: bool = False) -> SearchHit:
    asset = AssetRef(
        id=f"asset-{identifier}",
        modality=Modality.IMAGE,
        media_type="image/png",
        size_bytes=1,
        sha256="0" * 64,
        path=Path(f"/nonexistent/{identifier}.png"),
    )
    return SearchHit(
        id=identifier,
        content=identifier,
        score=0.5,
        created_at=NOW,
        modality=Modality.IMAGE if media else Modality.TEXT,
        assets=(asset,) if media else (),
    )


def test_expansion_media_rows_stop_at_the_cap_a_plan_s_media_rows_stop_at() -> None:
    """Linked clips cost recognition writes exactly as a plan's matched clips do.

    A capture on a photo corpus is a day of photographs, so an unbounded expansion could follow a
    limit-row window with evidence_expansion_max_rows clips -- each one paying face and speech
    recognition before the answer call and again on every replan round, which is the cost
    _budgeted_recall already refuses to let a set read run up. The cap is a packing pass like
    every other bound here, so a text row behind a refused clip still gets in.
    """
    window = (_hit("w1"),)
    expansion = (_hit("m1", media=True), _hit("m2", media=True), _hit("t1"))

    packed, added = pack_grounding(window, expansion, (), None, media_limit=1)

    assert [hit.id for hit in packed] == ["w1", "m1", "t1"]
    assert added == 2, "the clip over the cap is refused; the text row behind it is not"


def test_the_media_cap_never_trims_the_window_or_the_budget_s_own_tail() -> None:
    """The cap bounds what expansion added. The ranking is never trimmed for carrying media."""
    window = (_hit("w1", media=True),)
    tail = (_hit("r1", media=True), _hit("r2", media=True))

    packed, added = pack_grounding(window, (), tail, 100_000, media_limit=0)

    assert [hit.id for hit in packed] == ["w1", "r1", "r2"]
    assert added == 0
