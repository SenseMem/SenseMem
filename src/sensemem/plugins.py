"""Explicit capability composition for one local memory instance."""

from __future__ import annotations

from dataclasses import dataclass

from sensemem._resources import Closable, present_resources
from sensemem._validation import nonempty_text
from sensemem.candidate_sources import CandidateSource
from sensemem.exceptions import ValidationError
from sensemem.models.base import (
    EmbeddingBackend,
    FaceBackend,
    GenerationBackend,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
)
from sensemem.processing import IngestionStage
from sensemem.query_policy import QueryPolicy
from sensemem.ranking_policy import RankingPolicy
from sensemem.tools import ToolRegistry


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryPlugins:
    """Capability objects, validated at assembly and owned and closed by Memory."""

    embedder: EmbeddingBackend
    answerer: GenerationBackend | None = None
    transcriber: SpeechBackend | TranscriptionBackend | None = None
    vision_describer: VisionDescriptionBackend | None = None
    face_analyzer: FaceBackend | None = None
    reranker: RerankingBackend | None = None
    query_policy: QueryPolicy | None = None
    candidate_source: CandidateSource | None = None
    ranking_policy: RankingPolicy | None = None
    ingestion_stages: tuple[IngestionStage, ...] = ()
    tools: ToolRegistry | None = None

    def resources(self) -> tuple[Closable, ...]:
        """Return every configured plugin in canonical teardown order."""
        return present_resources(
            self.tools,
            self.query_policy,
            self.candidate_source,
            self.ranking_policy,
            *self.ingestion_stages,
            self.face_analyzer,
            self.vision_describer,
            self.transcriber,
            self.answerer,
            self.reranker,
            self.embedder,
        )


def validate_computation_plugins(
    ranking_policy: RankingPolicy | None,
    ingestion_stages: tuple[IngestionStage, ...],
    query_policy: QueryPolicy | None,
    candidate_source: CandidateSource | None,
) -> None:
    """Validate computation roles and ordered stage identities before opening local storage."""
    if ranking_policy is not None and not isinstance(ranking_policy, RankingPolicy):
        raise ValidationError("plugins.ranking_policy must implement RankingPolicy")
    if query_policy is not None and not isinstance(query_policy, QueryPolicy):
        raise ValidationError("plugins.query_policy must implement QueryPolicy")
    if candidate_source is not None:
        if not isinstance(candidate_source, CandidateSource):
            raise ValidationError("plugins.candidate_source must implement CandidateSource")
        if not isinstance(candidate_source.requires_embeddings, bool):
            raise ValidationError("candidate source requires_embeddings must be a boolean")
    stage_names: set[str] = set()
    for stage in ingestion_stages:
        if not isinstance(stage, IngestionStage):
            raise ValidationError("plugins.ingestion_stages must implement IngestionStage")
        name = nonempty_text(stage.name, "ingestion stage name")
        nonempty_text(stage.space, "ingestion stage space")
        if name in stage_names:
            raise ValidationError("ingestion stage names must be unique")
        stage_names.add(name)
