"""Explicit capability composition for one local memory instance."""

from __future__ import annotations

from dataclasses import dataclass

from sensemem._resources import Closable, present_resources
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
from sensemem.plugin_abi import OmniPlugin, ReadPolicyPlugin


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryPlugins:
    """Capability objects, validated at assembly and owned and closed by Memory."""

    embedder: EmbeddingBackend | None = None
    answerer: GenerationBackend | None = None
    transcriber: SpeechBackend | TranscriptionBackend | None = None
    vision_describer: VisionDescriptionBackend | None = None
    face_analyzer: FaceBackend | None = None
    reranker: RerankingBackend | None = None
    stream_plugins: tuple[OmniPlugin, ...] = ()
    read_policies: tuple[ReadPolicyPlugin, ...] = ()

    def resources(self) -> tuple[Closable, ...]:
        """Return every configured plugin in canonical teardown order."""
        return present_resources(
            *self.read_policies,
            *self.stream_plugins,
            self.face_analyzer,
            self.vision_describer,
            self.transcriber,
            self.answerer,
            self.reranker,
            self.embedder,
        )


def validate_runtime_plugins(
    stream_plugins: tuple[OmniPlugin, ...],
    read_policies: tuple[ReadPolicyPlugin, ...],
) -> None:
    """Validate declarative OmniPlugin and ReadPolicyPlugin sequences before opening storage."""
    for plugin in stream_plugins:
        if not isinstance(plugin, OmniPlugin):
            raise ValidationError("plugins.stream_plugins must implement OmniPlugin")
    for policy in read_policies:
        if not isinstance(policy, ReadPolicyPlugin):
            raise ValidationError("plugins.read_policies must implement ReadPolicyPlugin")
