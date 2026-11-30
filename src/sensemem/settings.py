"""Value-only settings for one local memory instance."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Annotated

from pydantic import Field

from sensemem._validation import (
    positive_finite,
    positive_int,
    strict_bool,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.records import RetentionPolicy
from sensemem.types import IndexQuantization, RetrievalMode

MAX_RECALL_QUERIES = 32
_MAX_EVIDENCE_EXPANSION_ROWS = 500
_StrictBool = Annotated[bool, Field(strict=True)]
_UnitInterval = Annotated[float, Field(strict=True, ge=0, le=1)]
_PositiveFloat = Annotated[float, Field(strict=True, gt=0)]
_PositiveInt = Annotated[int, Field(strict=True, gt=0)]


@dataclass(frozen=True, slots=True, kw_only=True)
class MemorySettings:
    """Value-only local policy kept separate from runtime capability objects."""

    index_speech: _StrictBool = True
    index_quantization: IndexQuantization = IndexQuantization.NONE
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    minimum_relevance: _UnitInterval = 0.10
    ambiguity_margin: _UnitInterval = 0.01
    evidence_budget_chars: _PositiveInt | None = 24_000
    recall_planning: _StrictBool = False
    recall_query_expansion: _StrictBool = False
    recall_max_queries: Annotated[int, Field(strict=True, ge=1, le=MAX_RECALL_QUERIES)] = 6
    query_vision: _StrictBool = False
    recall_set_budget_chars: _PositiveInt = 30_000
    recall_set_max_rows: _PositiveInt = 60
    recall_rounds: _PositiveInt = 2
    evidence_expansion: _StrictBool = False
    evidence_expansion_max_rows: Annotated[
        int, Field(strict=True, gt=0, le=_MAX_EVIDENCE_EXPANSION_ROWS)
    ] = 24
    decay_half_life_days: _PositiveFloat | None = None
    speaker_similarity: _UnitInterval = 0.78
    speaker_margin: _UnitInterval = 0.05
    face_similarity: _UnitInterval = 0.363
    face_margin: _UnitInterval = 0.05
    # Streaming & dual-rate eventization defaults
    live_max_chunks_per_stream: _PositiveInt = 128
    live_max_bytes_per_stream: _PositiveInt = 64 * 1024 * 1024
    live_max_streams: _PositiveInt = 16
    boundary_min_event_seconds: _PositiveFloat = 5.0
    boundary_max_event_seconds: _PositiveFloat = 60.0
    boundary_max_event_bytes: _PositiveInt = 16 * 1024 * 1024
    retention: RetentionPolicy = field(default_factory=RetentionPolicy)

    def __post_init__(self) -> None:
        if not isinstance(self.index_quantization, IndexQuantization):
            raise ValidationError("index_quantization must be an IndexQuantization")
        if not isinstance(self.retrieval_mode, RetrievalMode):
            raise ValidationError("retrieval_mode must be a RetrievalMode")
        if not isinstance(self.retention, RetentionPolicy):
            raise ValidationError("retention must be a RetentionPolicy value")
        for name in (
            "index_speech",
            "recall_planning",
            "recall_query_expansion",
            "query_vision",
            "evidence_expansion",
        ):
            strict_bool(getattr(self, name), name)
        for name in (
            "minimum_relevance",
            "ambiguity_margin",
            "speaker_similarity",
            "speaker_margin",
            "face_similarity",
            "face_margin",
        ):
            object.__setattr__(self, name, unit_interval(getattr(self, name), name))
        self._validate_bounds()

    def _validate_bounds(self) -> None:
        for name in (
            "recall_max_queries",
            "recall_set_budget_chars",
            "recall_set_max_rows",
            "recall_rounds",
            "evidence_expansion_max_rows",
            "live_max_chunks_per_stream",
            "live_max_bytes_per_stream",
            "live_max_streams",
            "boundary_max_event_bytes",
        ):
            positive_int(getattr(self, name), name)
        if self.evidence_budget_chars is not None:
            positive_int(self.evidence_budget_chars, "evidence_budget_chars")
        for name, maximum in (
            ("recall_max_queries", MAX_RECALL_QUERIES),
            ("evidence_expansion_max_rows", _MAX_EVIDENCE_EXPANSION_ROWS),
        ):
            if getattr(self, name) > maximum:
                raise ValidationError(f"{name} must be at most {maximum}")
        if self.decay_half_life_days is not None:
            object.__setattr__(
                self,
                "decay_half_life_days",
                _bounded_duration(self.decay_half_life_days, "decay_half_life_days", unit="days"),
            )
        object.__setattr__(
            self,
            "boundary_min_event_seconds",
            _bounded_duration(
                self.boundary_min_event_seconds, "boundary_min_event_seconds", unit="seconds"
            ),
        )
        object.__setattr__(
            self,
            "boundary_max_event_seconds",
            _bounded_duration(
                self.boundary_max_event_seconds, "boundary_max_event_seconds", unit="seconds"
            ),
        )
        if self.boundary_max_event_seconds < self.boundary_min_event_seconds:
            raise ValidationError(
                "boundary_max_event_seconds must be >= boundary_min_event_seconds"
            )


def _bounded_duration(value: object, name: str, *, unit: str) -> float:
    amount = positive_finite(value, name)
    try:
        timedelta(**{unit: amount})
    except OverflowError:
        raise ValidationError(f"{name} is too large") from None
    return amount
