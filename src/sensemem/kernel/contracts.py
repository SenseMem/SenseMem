"""Backend contracts and capability routing.

A backend declares atomic modalities and a space; this module validates the declaration once at
wiring time, folds it into an immutable Backends value, and answers the routing questions the
planes ask against declared capability rather than provider names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from sensemem._resources import Closable, present_resources, unique_resources
from sensemem._validation import nonempty_text, positive_int
from sensemem.capabilities import MemoryCapabilities
from sensemem.content import DerivedViewKind
from sensemem.exceptions import ModelError, ValidationError
from sensemem.kernel.content import PreparedContent, is_derived_only_text, prepared_modalities
from sensemem.models.base import (
    EmbeddingBackend,
    FaceBackend,
    GenerationBackend,
    GenerationRoutingBackend,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
    _modalities,
    embedding_routes,
)
from sensemem.types import Modality

_NO_TRANSCRIPTION_SPACE = "none:asr-v1"
_NO_FACE_SPACE = "none:face-v1"
_NO_EMBEDDING_SPACE = "none:embed-v1"
SPEECH_VIEW_KINDS: frozenset[DerivedViewKind] = frozenset({"audio_transcript", "speech_identities"})
VISUAL_VIEW_KINDS: frozenset[DerivedViewKind] = frozenset({"visual_description", "facts"})


@runtime_checkable
class _NamedGenerationBackend(Protocol):
    @property
    def generation_model(self) -> str | None: ...


@runtime_checkable
class _MultiSpaceEmbedder(Protocol):
    @property
    def embedding_spaces(self) -> tuple[tuple[str, int], ...]: ...


def generation_model_name(backend: object) -> str | None:
    """Return a backend's declared generation model name when its protocol exposes one."""
    if isinstance(backend, _NamedGenerationBackend) and isinstance(backend.generation_model, str):
        return backend.generation_model
    return None


def fallback_unsupported(
    prepared: PreparedContent,
    supported: frozenset[Modality],
    operation: str,
    *,
    rescuable: frozenset[Modality] = frozenset(),
) -> frozenset[Modality]:
    unsupported = prepared_modalities(prepared) - supported
    view_kinds = {view.kind for view in prepared.derived_views}
    fallback = {Modality.AUDIO}
    if any(asset.transcript is not None for asset in prepared.assets) or (
        view_kinds & SPEECH_VIEW_KINDS
    ):
        fallback.add(Modality.VIDEO)
    if prepared.visual_description or (view_kinds & VISUAL_VIEW_KINDS):
        fallback.update((Modality.IMAGE, Modality.VIDEO))
    # Before derived text exists, callers name modalities their configured perception can read.
    fallback.update(rescuable)
    fatal = set(unsupported - fallback)
    if Modality.TEXT not in supported:
        fatal.update(unsupported & fallback)
    if fatal == {Modality.TEXT} and is_derived_only_text(prepared):
        fatal.clear()
    if fatal:
        names = ", ".join(sorted(modality.value for modality in fatal))
        raise ModelError(
            f"configured {operation} model does not support: {names}",
            reason="unsupported_modality",
        )
    return unsupported


def _transcription_contract(
    transcriber: SpeechBackend | TranscriptionBackend | None,
) -> tuple[frozenset[Modality], str]:
    if transcriber is None:
        return frozenset(), _NO_TRANSCRIPTION_SPACE
    return _modalities(transcriber.transcription_capabilities, "transcription"), nonempty_text(
        transcriber.transcription_space,
        "transcription space",
    )


def _generation_contract(answerer: GenerationBackend | None) -> frozenset[Modality]:
    return (
        frozenset()
        if answerer is None
        else _modalities(answerer.generation_capabilities, "generation")
    )


def _vision_contract(
    describer: VisionDescriptionBackend | None,
) -> tuple[frozenset[Modality], str, str]:
    if describer is None:
        return frozenset(), "none", "none"
    capabilities = _modalities(describer.vision_capabilities, "vision")
    if not capabilities or capabilities - {Modality.IMAGE, Modality.VIDEO}:
        raise ValidationError("vision capabilities must contain image or video")
    return (
        capabilities,
        nonempty_text(describer.vision_model, "vision model"),
        nonempty_text(describer.vision_space, "vision space") + ":typed-v1",
    )


def _face_contract(
    analyzer: FaceBackend | None,
) -> tuple[frozenset[Modality], str, str, str]:
    if analyzer is None:
        return frozenset(), "none", _NO_FACE_SPACE, _NO_FACE_SPACE
    capabilities = _modalities(analyzer.face_capabilities, "face")
    if not capabilities or capabilities - {Modality.IMAGE, Modality.VIDEO}:
        raise ValidationError("face capabilities must contain image or video")
    return (
        capabilities,
        nonempty_text(analyzer.face_model, "face model"),
        _embedding_space(analyzer.face_space),
        _embedding_space(analyzer.face_analysis_space),
    )


def _embedding_contract(
    embedder: EmbeddingBackend | None,
) -> tuple[frozenset[Modality], str, str, int]:
    if embedder is None:
        return frozenset(), "none", _NO_EMBEDDING_SPACE, 1
    return (
        _modalities(embedder.embedding_capabilities, "embedding"),
        nonempty_text(embedder.embedding_model, "embedding model"),
        _embedding_space(embedder.embedding_space),
        positive_int(embedder.embedding_dimension, "embedder.embedding_dimension"),
    )


def _embedding_space(value: object) -> str:
    space = nonempty_text(value, "embedding space")
    if "'" in space or "\\" in space or any(ord(character) < 32 for character in space):
        raise ValidationError("embedding space contains characters unsupported by Zvec")
    return space


def declared_capabilities(
    *,
    embedder: EmbeddingBackend | None = None,
    answerer: GenerationBackend | None = None,
    transcriber: SpeechBackend | TranscriptionBackend | None = None,
    vision_describer: VisionDescriptionBackend | None = None,
    face_analyzer: FaceBackend | None = None,
    reranker: RerankingBackend | None = None,
) -> MemoryCapabilities:
    """Use the ordinary assembly boundary to inspect plugins without opening storage."""
    return resolve_backends(
        embedder=embedder,
        answerer=answerer,
        transcriber=transcriber,
        vision_describer=vision_describer,
        face_analyzer=face_analyzer,
        reranker=reranker,
    ).capabilities


@dataclass(frozen=True, slots=True)
class Backends:
    """The injected model backends and the contracts they declared, validated once."""

    embedder: EmbeddingBackend | None
    answerer: GenerationBackend | None
    transcriber: SpeechBackend | TranscriptionBackend | None
    vision_describer: VisionDescriptionBackend | None
    face_analyzer: FaceBackend | None
    embedding_capabilities: frozenset[Modality]
    embedding_model: str
    space_id: str
    embedding_dimension: int
    generation_capabilities: frozenset[Modality]
    transcription_capabilities: frozenset[Modality]
    transcription_space: str
    vision_capabilities: frozenset[Modality]
    vision_model: str
    vision_space: str
    face_capabilities: frozenset[Modality]
    face_model: str
    face_space: str
    face_analysis_space: str
    reranker: RerankingBackend | None = None
    reranking_capabilities: frozenset[Modality] = frozenset()

    capabilities: MemoryCapabilities = field(init=False)

    def __post_init__(self) -> None:
        native_embedding = (
            ()
            if self.embedder is None
            else embedding_routes(self.embedder, self.embedding_capabilities)
        )
        if self.embedding_capabilities and not native_embedding:
            raise ValidationError("embedding routes must not be empty for a configured embedder")
        routes = (
            self.answerer.generation_routes
            if isinstance(self.answerer, GenerationRoutingBackend)
            else (self.generation_capabilities,)
            if self.answerer is not None
            else ()
        )
        if self.generation_capabilities and not routes:
            raise ValidationError("generation routes must not be empty for a configured answerer")
        spaces = (
            ()
            if self.embedder is None
            else self.embedder.embedding_spaces
            if isinstance(self.embedder, _MultiSpaceEmbedder) and self.embedder.embedding_spaces
            else ((self.space_id, self.embedding_dimension),)
        )
        object.__setattr__(
            self,
            "capabilities",
            MemoryCapabilities(
                embedding=self.embedding_capabilities,
                embedding_model=self.embedding_model,
                embedding_space=self.space_id,
                embedding_dimension=self.embedding_dimension,
                embedding_routes=native_embedding,
                embedding_spaces=spaces,
                generation=self.generation_capabilities,
                generation_routes=routes,
                transcription=self.transcription_capabilities,
                vision=self.vision_capabilities,
                face=self.face_capabilities,
                reranking=self.reranking_capabilities,
                reranking_model=None if self.reranker is None else self.reranker.reranking_model,
                generation_model=generation_model_name(self.answerer),
                transcription_space=None if self.transcriber is None else self.transcription_space,
                vision_model=None if self.vision_describer is None else self.vision_model,
                face_model=None if self.face_analyzer is None else self.face_model,
                speaker_recognition=isinstance(self.transcriber, SpeechBackend),
            ),
        )

    def resources(self) -> tuple[Closable, ...]:
        """Every distinct backend that may hold a client, in closing order."""
        return unique_resources(
            present_resources(
                self.embedder,
                self.transcriber,
                self.vision_describer,
                self.face_analyzer,
                self.answerer,
                self.reranker,
            )
        )


def resolve_backends(
    *,
    embedder: EmbeddingBackend | None = None,
    answerer: GenerationBackend | None = None,
    transcriber: SpeechBackend | TranscriptionBackend | None = None,
    vision_describer: VisionDescriptionBackend | None = None,
    face_analyzer: FaceBackend | None = None,
    reranker: RerankingBackend | None = None,
) -> Backends:
    """Validate each backend's declared contract and fold the results into one value."""
    for name, backend, protocols in (
        ("embedder", embedder, (EmbeddingBackend,)),
        ("answerer", answerer, (GenerationBackend,)),
        ("transcriber", transcriber, (SpeechBackend, TranscriptionBackend)),
        ("vision_describer", vision_describer, (VisionDescriptionBackend,)),
        ("face_analyzer", face_analyzer, (FaceBackend,)),
        ("reranker", reranker, (RerankingBackend,)),
    ):
        if backend is None:
            continue
        if not isinstance(backend, protocols):
            expected = " or ".join(protocol.__name__ for protocol in protocols)
            raise ValidationError(f"plugins.{name} must implement {expected}")
    if reranker is not None:
        nonempty_text(reranker.reranking_model, "reranking model")
    reranking_capabilities = (
        frozenset()
        if reranker is None
        else _modalities(reranker.reranking_capabilities, "reranking")
    )
    embedding_capabilities, embedding_model, space_id, embedding_dimension = _embedding_contract(
        embedder
    )
    generation_capabilities = _generation_contract(answerer)
    transcription_capabilities, transcription_space = _transcription_contract(transcriber)
    vision_capabilities, vision_model, vision_space = _vision_contract(vision_describer)
    face_capabilities, face_model, face_space, face_analysis_space = _face_contract(face_analyzer)
    return Backends(
        embedder=embedder,
        answerer=answerer,
        transcriber=transcriber,
        vision_describer=vision_describer,
        face_analyzer=face_analyzer,
        reranker=reranker,
        reranking_capabilities=reranking_capabilities,
        embedding_capabilities=embedding_capabilities,
        embedding_model=embedding_model,
        space_id=space_id,
        embedding_dimension=embedding_dimension,
        generation_capabilities=generation_capabilities,
        transcription_capabilities=transcription_capabilities,
        transcription_space=transcription_space,
        vision_capabilities=vision_capabilities,
        vision_model=vision_model,
        vision_space=vision_space,
        face_capabilities=face_capabilities,
        face_model=face_model,
        face_space=face_space,
        face_analysis_space=face_analysis_space,
    )
