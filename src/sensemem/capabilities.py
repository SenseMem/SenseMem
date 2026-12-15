"""Capabilities values and pure operations for the public SDK."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from itertools import combinations

from sensemem._validation import non_negative_int, nonempty_text, positive_int
from sensemem.exceptions import ValidationError
from sensemem.types import Modality


@dataclass(frozen=True, slots=True)
class EmbeddingRoute:
    """One exact native input combination, with its repeated-media constraint."""

    modalities: frozenset[Modality]
    max_assets_per_modality: int | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.modalities, frozenset)
            or not self.modalities
            or any(
                not isinstance(value, Modality) or value is Modality.OMNI
                for value in self.modalities
            )
        ):
            raise ValidationError("embedding route must contain atomic modalities")
        if self.max_assets_per_modality is not None:
            positive_int(self.max_assets_per_modality, "max_assets_per_modality")

    @classmethod
    def combinations(
        cls, modalities: frozenset[Modality], *, max_assets_per_modality: int | None = None
    ) -> tuple[EmbeddingRoute, ...]:
        """Declare every non-empty subset when a backend has no joint-input restrictions."""
        ordered = sorted(modalities, key=lambda value: value.value)
        return tuple(
            cls(frozenset(values), max_assets_per_modality=max_assets_per_modality)
            for size in range(1, len(ordered) + 1)
            for values in combinations(ordered, size)
        )

    def supports(self, modalities: frozenset[Modality], *, assets_per_modality: int = 1) -> bool:
        """Match the exact combination and maximum asset count of any one media kind."""
        return modalities == self.modalities and (
            self.max_assets_per_modality is None
            or assets_per_modality <= self.max_assets_per_modality
        )


@dataclass(frozen=True, slots=True)
class MemoryCapabilities:
    """What one composition can actually do, declared by its backends rather than inferred.

    Routing is by declared capability, so this is the same information Memory routes on. It is
    published because a caller and an agent both need to know which modalities an operation will
    accept before sending one, and because the embedding identity is what decides whether stored
    vectors and a new backend belong to the same space.
    """

    embedding: frozenset[Modality]
    embedding_model: str
    embedding_space: str
    embedding_dimension: int
    embedding_routes: tuple[EmbeddingRoute, ...] = ()
    generation: frozenset[Modality] = frozenset()
    generation_routes: tuple[frozenset[Modality], ...] = ()
    transcription: frozenset[Modality] = frozenset()
    vision: frozenset[Modality] = frozenset()
    face: frozenset[Modality] = frozenset()
    reranking: frozenset[Modality] = frozenset()
    reranking_model: str | None = None
    generation_model: str | None = None
    transcription_space: str | None = None
    vision_model: str | None = None
    face_model: str | None = None
    # A TranscriptionBackend yields text; only a SpeechBackend resolves speakers, and the two
    # occupy the same slot, so whether speech perception will work is not visible from the modalities.
    speaker_recognition: bool = False
    embedding_spaces: tuple[tuple[str, int], ...] = ()
    dynamic_capabilities: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        nonempty_text(self.embedding_model, "embedding_model")
        nonempty_text(self.embedding_space, "embedding_space")
        positive_int(self.embedding_dimension, "embedding_dimension")
        normalized_spaces: list[tuple[str, int]] = []
        for entry in self.embedding_spaces:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValidationError(
                    "embedding_spaces entries must be (space_id, dimension) pairs"
                )
            space_id, dimension = entry
            normalized_spaces.append(
                (
                    nonempty_text(space_id, "embedding_spaces space_id"),
                    positive_int(dimension, "embedding_spaces dimension"),
                )
            )
        object.__setattr__(self, "embedding_spaces", tuple(dict.fromkeys(normalized_spaces)))
        if not isinstance(self.dynamic_capabilities, frozenset) or any(
            not isinstance(item, str) or not item.strip() for item in self.dynamic_capabilities
        ):
            raise ValidationError("dynamic_capabilities must be a frozenset of non-empty strings")
        object.__setattr__(
            self,
            "dynamic_capabilities",
            frozenset(item.strip() for item in self.dynamic_capabilities),
        )
        for name in (
            "embedding",
            "generation",
            "transcription",
            "vision",
            "face",
            "reranking",
        ):
            values = getattr(self, name)
            if not isinstance(values, frozenset) or any(
                not isinstance(value, Modality) or value is Modality.OMNI for value in values
            ):
                raise ValidationError(f"{name} capabilities must be a frozenset of modalities")
        if self.embedding_routes:
            embedding_routes = tuple(self.embedding_routes)
            if (
                any(not isinstance(route, EmbeddingRoute) for route in embedding_routes)
                or frozenset(
                    modality for route in embedding_routes for modality in route.modalities
                )
                != self.embedding
            ):
                raise ValidationError(
                    "embedding_routes must cover exactly the declared embedding modalities"
                )
            embedding_routes = tuple(dict.fromkeys(embedding_routes))
        else:
            embedding_routes = EmbeddingRoute.combinations(self.embedding)
        object.__setattr__(self, "embedding_routes", embedding_routes)
        if self.generation_routes:
            routes = tuple(self.generation_routes)
            if (
                any(
                    not isinstance(route, frozenset)
                    or not route
                    or any(not isinstance(modality, Modality) for modality in route)
                    or not route <= self.generation
                    for route in routes
                )
                or frozenset(modality for route in routes for modality in route) != self.generation
            ):
                raise ValidationError(
                    "generation_routes must cover exactly the declared generation modalities"
                )
            routes = tuple(dict.fromkeys(routes))
        else:
            routes = (self.generation,) if self.generation else ()
        object.__setattr__(self, "generation_routes", routes)

    def supports_embedding(
        self, modalities: frozenset[Modality], *, assets_per_modality: int = 1
    ) -> bool:
        """Whether one native embedding route accepts this combination, before atomic fallback."""
        if (
            not isinstance(modalities, frozenset)
            or not modalities
            or any(
                not isinstance(value, Modality) or value is Modality.OMNI for value in modalities
            )
        ):
            raise ValidationError(
                "modalities must be a non-empty frozenset of atomic Modality values"
            )
        non_negative_int(assets_per_modality, "assets_per_modality")
        return any(
            route.supports(modalities, assets_per_modality=assets_per_modality)
            for route in self.embedding_routes
        )

    def supports_generation(self, modalities: frozenset[Modality]) -> bool:
        """Whether one native route covers the full modality combination, before conversion."""
        if (
            not isinstance(modalities, frozenset)
            or not modalities
            or any(
                not isinstance(modality, Modality) or modality is Modality.OMNI
                for modality in modalities
            )
        ):
            raise ValidationError(
                "modalities must be a non-empty frozenset of atomic Modality values"
            )
        return any(modalities <= route for route in self.generation_routes)

    @property
    def operations(self) -> frozenset[str]:
        """Optional operations this composition can serve, derived from the backends above."""
        available = {
            "ask": bool(self.generation),
            "perceive": (self.speaker_recognition and bool(self.transcription)) or bool(self.face),
            "transcribe": bool(self.transcription),
            "describe_vision": bool(self.vision),
            "search": True,
            "search_context": True,
            "ask_context": True,
            "associative_recall": True,
            "apply_evidence_retention": True,
            "step_backfill": True,
            "zoom_evidence_span": True,
        }
        return frozenset(name for name, ready in available.items() if ready)

    def document(self, *, served: frozenset[str] | None = None) -> dict[str, object]:
        """Return the JSON-ready capability document every surface publishes.

        REST serves it from /healthz, the MCP server embeds it in its instructions, and
        sensemem doctor prints it, so the three cannot describe the same composition
        differently -- beyond the one narrowing below. Modality sets and operation names are
        sorted so the document is stable.

        served names the operations the publishing surface can actually route to, and
        operations is intersected with it. The SDK and sensemem doctor pass nothing and publish
        the full derivation.
        """
        values: dict[str, object] = {
            declared.name: (
                sorted(item.value if isinstance(item, Enum) else item for item in value)
                if isinstance(value := getattr(self, declared.name), frozenset)
                else value
            )
            for declared in fields(self)
        }
        operations = self.operations
        values["embedding_spaces"] = [
            [space_id, dimension] for space_id, dimension in self.embedding_spaces
        ]
        values["generation_routes"] = [
            sorted(value.value for value in route) for route in self.generation_routes
        ]
        values["embedding_routes"] = [
            {
                "modalities": sorted(value.value for value in route.modalities),
                "max_assets_per_modality": route.max_assets_per_modality,
            }
            for route in self.embedding_routes
        ]
        values["operations"] = sorted(operations if served is None else operations & served)
        return values
