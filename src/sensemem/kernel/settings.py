"""Validated local policy for one open memory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from sensemem.control_values import RetentionPolicy
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.zvec_index import index_recipe_for
from sensemem.recall import RECALL_MAX_ROWS
from sensemem.settings import MemorySettings
from sensemem.types import IndexQuantization, RetrievalMode


@dataclass(frozen=True, slots=True)
class ResolvedSettings:
    """Validated local policy for one open memory, in the units the planes consume."""

    index_quantization: IndexQuantization
    index_recipe: str
    retrieval_mode: RetrievalMode
    speaker_similarity: float
    speaker_margin: float
    face_similarity: float
    face_margin: float
    index_speech: bool
    independent_evidence: bool
    formation_history_max_rows: int
    formation_history_budget: int
    minimum_relevance: float
    ambiguity_margin: float
    evidence_budget: int | None
    recall_planning: bool
    recall_query_expansion: bool
    recall_max_queries: int
    query_vision: bool
    recall_set_budget: int
    recall_set_max_rows: int
    recall_rounds: int
    evidence_expansion: bool
    evidence_expansion_max_rows: int
    decay_half_life: timedelta | None
    reinforce_on_answer: bool
    memory_budget_records: int | None
    query_failure_window: timedelta
    query_failure_history: int
    retention: RetentionPolicy


def resolve_settings(config: MemorySettings | None) -> ResolvedSettings:
    """Convert validated `MemorySettings` into the units and recipes the kernel planes consume."""
    if config is None:
        config = MemorySettings()
    elif not isinstance(config, MemorySettings):
        raise ValidationError("settings must be a MemorySettings value")
    if config.evidence_expansion_max_rows > RECALL_MAX_ROWS:
        raise ValidationError(f"evidence_expansion_max_rows must be at most {RECALL_MAX_ROWS}")
    return ResolvedSettings(
        index_quantization=config.index_quantization,
        index_recipe=index_recipe_for(config.index_quantization),
        retrieval_mode=config.retrieval_mode,
        speaker_similarity=config.speaker_similarity,
        speaker_margin=config.speaker_margin,
        face_similarity=config.face_similarity,
        face_margin=config.face_margin,
        index_speech=config.index_speech,
        independent_evidence=config.independent_evidence,
        formation_history_max_rows=config.formation_history_max_rows,
        formation_history_budget=config.formation_history_budget_chars,
        minimum_relevance=config.minimum_relevance,
        ambiguity_margin=config.ambiguity_margin,
        evidence_budget=config.evidence_budget_chars,
        recall_planning=config.recall_planning,
        recall_query_expansion=config.recall_query_expansion,
        recall_max_queries=config.recall_max_queries,
        query_vision=config.query_vision,
        recall_set_budget=config.recall_set_budget_chars,
        recall_set_max_rows=config.recall_set_max_rows,
        recall_rounds=config.recall_rounds,
        evidence_expansion=config.evidence_expansion,
        evidence_expansion_max_rows=config.evidence_expansion_max_rows,
        decay_half_life=(
            None
            if config.decay_half_life_days is None
            else timedelta(days=config.decay_half_life_days)
        ),
        reinforce_on_answer=config.reinforce_on_answer,
        memory_budget_records=config.memory_budget_records,
        query_failure_window=timedelta(seconds=config.query_failure_window_seconds),
        query_failure_history=config.query_failure_history,
        retention=config.retention,
    )
