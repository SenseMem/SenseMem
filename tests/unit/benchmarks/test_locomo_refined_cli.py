"""Submission-export and model contract checks for LoCoMo-Refined."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from sensemem.benchmarks import locomo_refined
from sensemem.benchmarks.locomo_refined import (
    LoCoMoRefinedConversation,
    LoCoMoRefinedPrediction,
    LoCoMoRefinedQuestion,
    LoCoMoRefinedTurn,
    export_predictions,
)

NOW = datetime(2026, 8, 11, 12, 0, tzinfo=timezone.utc)


def _write_dataset(path: Path) -> str:
    payload = [
        {
            "sample_id": "conv-26",
            "conversation": {
                "session_1_date_time": "12:00 pm on 11 August, 2026",
                "session_1": [
                    {
                        "speaker": "Caroline",
                        "dia_id": "D1:1",
                        "text": "I started a new course.",
                        "blip_caption": "a classroom at sunrise",
                    }
                ],
            },
            "qa": [
                {
                    "question": "What did Caroline start?",
                    "answer": ["A new course."],
                    "evidence": ["D1:1"],
                    "category": 2,
                    "is_multi_modality": False,
                },
                {
                    "question": "What failed?",
                    "answer": ["Nothing"],
                    "evidence": ["D1:1"],
                    "category": 1,
                    "is_multi_modality": False,
                },
            ],
        }
    ]
    raw = json.dumps(payload).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _sample_row(
    dataset_sha256: str,
    *,
    question_id: str,
    prediction: str = "A new course.",
    confidence: float = 0.73,
    evidence: list[dict[str, object]] | None = None,
    error_code: str | None = None,
    ingest_failure_count: int = 0,
    task: str = "locomo-refined",
    arm: str = "sensemem",
) -> str:
    return json.dumps(
        {
            "task": task,
            "arm": arm,
            "unit_id": "conv-26",
            "question_id": question_id,
            "prediction": prediction,
            "confidence": confidence,
            "dataset_sha256": dataset_sha256,
            "evidence": [{"source_id": "D1:1"}] if evidence is None else evidence,
            "error_code": error_code,
            "ingest_failure_count": ingest_failure_count,
        }
    )


def test_export_predictions_writes_official_jsonl_and_guards_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "locomo_refined.json"
    digest = _write_dataset(dataset)
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        "\n".join(
            [
                _sample_row(digest, question_id="conv-26#q0000"),
                _sample_row(
                    digest,
                    question_id="conv-26#q0001",
                    prediction="",
                    confidence=0.0,
                    evidence=[],
                    error_code="model_error",
                    ingest_failure_count=1,
                ),
                # Non-product arm rows and other tasks are ignored cleanly.
                _sample_row(digest, question_id="conv-26#q0000", arm="blind"),
                _sample_row(digest, question_id="other#q0000", task="mosaic"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "artifacts" / "predictions.jsonl"

    assert (
        locomo_refined.main(
            [
                "export",
                "--dataset",
                str(dataset),
                "--samples",
                str(samples),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"predictions": str(output), "count": 2}

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "qa_id": "conv-26#q0000",
            "predicted_answer": "A new course.",
            "sensemem_answered": True,
            "sensemem_confidence": 0.73,
            "sensemem_prediction_context": ["D1:1"],
            "sensemem_error_code": None,
            "sensemem_ingest_failure_count": 0,
        },
        {
            "qa_id": "conv-26#q0001",
            "predicted_answer": "",
            "sensemem_answered": False,
            "sensemem_confidence": 0.0,
            "sensemem_prediction_context": [],
            "sensemem_error_code": "model_error",
            "sensemem_ingest_failure_count": 1,
        },
    ]

    with pytest.raises(FileExistsError, match="already exists"):
        export_predictions(dataset, samples, output)

    exported = export_predictions(dataset, samples, output, overwrite=True)
    assert len(exported) == 2
    assert isinstance(exported[0], LoCoMoRefinedPrediction)


def test_export_predictions_rejects_incomplete_duplicate_or_mismatched_samples(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "locomo_refined.json"
    digest = _write_dataset(dataset)
    output = tmp_path / "predictions.jsonl"

    incomplete = tmp_path / "incomplete.jsonl"
    incomplete.write_text(_sample_row(digest, question_id="conv-26#q0000") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="every conversation and question"):
        export_predictions(dataset, incomplete, output)

    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        "\n".join(
            [
                _sample_row(digest, question_id="conv-26#q0000"),
                _sample_row(digest, question_id="conv-26#q0000"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        export_predictions(dataset, duplicate, output)

    mismatched = tmp_path / "mismatched.jsonl"
    mismatched.write_text(
        _sample_row("0" * 64, question_id="conv-26#q0000") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not match"):
        export_predictions(dataset, mismatched, output)


def test_dataset_values_are_strict_and_frozen() -> None:
    conversation = LoCoMoRefinedConversation(
        sample_id="conv-26",
        turns=(
            LoCoMoRefinedTurn(
                dialog_id="D1:1",
                speaker="Caroline",
                text="I started a new course.",
                occurred_at=NOW,
                image_caption="a classroom at sunrise",
            ),
        ),
        questions=(
            LoCoMoRefinedQuestion(
                question_id="conv-26#q0000",
                question="What did Caroline start?",
                reference_answers=("A new course.",),
                evidence_dialog_ids=("D1:1",),
                category=2,
                is_multi_modality=False,
            ),
        ),
    )

    with pytest.raises(ValidationError):
        LoCoMoRefinedConversation(
            sample_id=cast(str, 26),
            turns=conversation.turns,
            questions=conversation.questions,
        )
    with pytest.raises(ValidationError):
        conversation.sample_id = "another"
