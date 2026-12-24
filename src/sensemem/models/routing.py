"""Explicit compositions of model capabilities, with no registry or product-state access."""

from collections.abc import Collection, Generator, Mapping, Sequence
from datetime import datetime
from functools import partial
from types import MappingProxyType
from typing import Protocol

from sensemem._resources import unique_resources
from sensemem.exceptions import ModelError, ValidationError
from sensemem.models._concurrency import ordered_calls
from sensemem.models.base import (
    EmbeddingBackend,
    EmbedTask,
    GenerationBackend,
    GenerationRoutingBackend,
    ModelInput,
    RecallPlanningBackend,
    StreamingGenerationBackend,
    embedding_routes,
)
from sensemem.records import AnswerResult, SearchHit
from sensemem.types import AnswerPolicy, Modality


class _Closable(Protocol):
    def close(self) -> None: ...


def _close_routes(backends: Sequence[_Closable], message: str) -> None:
    failures: list[Exception] = []
    for backend in unique_resources(backends):
        try:
            backend.close()
        except Exception as error:
            failures.append(error)
    if failures:
        raise ModelError(message) from failures[0]


class GenerationRouter:
    """Select the narrowest native backend covering both question and supplied evidence.

    Caller order breaks ties. Model rejection never silently changes the selected backend.
    Every distinct child is owned and closed once by this composition.
    """

    def __init__(self, backends: Sequence[GenerationBackend]) -> None:
        self.backends: tuple[GenerationBackend, ...] = tuple(
            child
            for backend in backends
            for child in (backend.backends if isinstance(backend, GenerationRouter) else (backend,))
        )
        if not self.backends or any(
            not isinstance(item, GenerationBackend) for item in self.backends
        ):
            raise ValidationError("generation routes must contain GenerationBackend values")
        self.generation_capabilities = frozenset(
            modality for item in self.backends for modality in item.generation_capabilities
        )
        self._coverage = tuple(
            (
                item.generation_routes
                if isinstance(item, GenerationRoutingBackend)
                else (item.generation_capabilities,)
            )
            for item in self.backends
        )
        self.generation_routes = tuple(
            dict.fromkeys(route for routes in self._coverage for route in routes)
        )
        self.generation_model = "capability-routing"

    def select(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        convertible: frozenset[Modality] = frozenset(),
    ) -> GenerationBackend:
        required = question.modalities | frozenset(
            modality for hit in hits for modality in ModelInput(hit.content, hit.assets).modalities
        )
        candidates = []
        for item, routes in zip(self.backends, self._coverage, strict=True):
            if not any(
                required <= route or (Modality.TEXT in route and required - route <= convertible)
                for route in routes
            ):
                continue
            if isinstance(item, GenerationRoutingBackend):
                try:
                    item = item.select(question, hits, convertible=convertible)
                except ModelError as error:
                    if error.reason != "unsupported_modality":
                        raise
                    continue
                if not (
                    required <= item.generation_capabilities
                    or (
                        Modality.TEXT in item.generation_capabilities
                        and required - item.generation_capabilities <= convertible
                    )
                ):
                    continue
            candidates.append(item)
        if not candidates:
            raise ModelError("no generation route covers this input", reason="unsupported_modality")
        return min(
            candidates,
            key=lambda item: (
                len(required - item.generation_capabilities),
                len(item.generation_capabilities - required),
            ),
        )

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        return self.select(question, hits).answer(
            question,
            hits,
            answer_policy=answer_policy,
            exhaustive=exhaustive,
        )

    def stream_answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> Generator[str, None, AnswerResult]:
        backend = self.select(question, hits)
        if isinstance(backend, StreamingGenerationBackend):
            return (
                yield from backend.stream_answer(
                    question,
                    hits,
                    answer_policy=answer_policy,
                    exhaustive=exhaustive,
                )
            )
        result = backend.answer(question, hits, answer_policy=answer_policy, exhaustive=exhaustive)
        yield result.answer
        return result

    def plan_recall(
        self, question: str, *, reference_at: datetime, corpus_digest: str, attempted: str = ""
    ) -> str | None:
        for backend in self.backends:
            if (
                isinstance(backend, RecallPlanningBackend)
                and Modality.TEXT in backend.generation_capabilities
            ):
                return backend.plan_recall(
                    question,
                    reference_at=reference_at,
                    corpus_digest=corpus_digest,
                    attempted=attempted,
                )
        return None

    def resources(self) -> tuple[GenerationBackend, ...]:
        return self.backends

    @property
    def is_remote(self) -> bool:
        from sensemem.redaction import is_remote_plugin

        return any(is_remote_plugin(item) for item in self.backends)

    def close(self) -> None:
        _close_routes(self.backends, "failed to close generation routes")


class EmbeddingRouter:
    """Compose homogeneous or heterogeneous specialized encoders under capability routing."""

    def __init__(self, backends: Sequence[EmbeddingBackend]) -> None:
        self.backends: tuple[EmbeddingBackend, ...] = tuple(
            child
            for backend in backends
            for child in (backend.backends if isinstance(backend, EmbeddingRouter) else (backend,))
        )
        if not self.backends or any(
            not isinstance(item, EmbeddingBackend) for item in self.backends
        ):
            raise ValidationError("embedding routes must contain EmbeddingBackend values")
        space_dimensions: dict[str, int] = {}
        space_caps: dict[str, set[Modality]] = {}
        for item in self.backends:
            existing_dim = space_dimensions.get(item.embedding_space)
            if existing_dim is not None and existing_dim != item.embedding_dimension:
                raise ValidationError(
                    f"embedding space {item.embedding_space!r} cannot declare conflicting "
                    f"dimensions ({existing_dim} vs {item.embedding_dimension})"
                )
            space_dimensions[item.embedding_space] = item.embedding_dimension
            space_caps.setdefault(item.embedding_space, set()).update(item.embedding_capabilities)
        first = self.backends[0]
        self.embedding_space = first.embedding_space
        self.embedding_model = "capability-routing"
        self.embedding_dimension = first.embedding_dimension
        self.embedding_spaces: tuple[tuple[str, int], ...] = tuple(space_dimensions.items())
        self.space_modalities: Mapping[str, frozenset[Modality]] = MappingProxyType(
            {space_id: frozenset(mods) for space_id, mods in space_caps.items()}
        )
        declared = tuple(item.embedding_capabilities for item in self.backends)
        self.embedding_capabilities = frozenset(
            modality for modalities in declared for modality in modalities
        )
        self._coverage = tuple(
            embedding_routes(item, modalities)
            for item, modalities in zip(self.backends, declared, strict=True)
        )
        self.embedding_routes = tuple(
            dict.fromkeys(route for routes in self._coverage for route in routes)
        )

    def _candidates(self, value: ModelInput) -> tuple[EmbeddingBackend, ...]:
        modalities, asset_count = value.modalities, value.assets_per_modality
        return tuple(
            item
            for item, routes in zip(self.backends, self._coverage, strict=True)
            if any(route.supports(modalities, assets_per_modality=asset_count) for route in routes)
        )

    def model_for_space(self, space_id: str) -> str:
        """Return the representative embedding model name for ``space_id``."""
        for item in self.backends:
            if item.embedding_space == space_id:
                return item.embedding_model
        raise ValidationError(f"unknown embedding space: {space_id}")

    def is_cross_modal_space(self, space_id: str) -> bool:
        """Return True when ``space_id`` aligns TEXT with at least one media modality."""
        mods = self.space_modalities.get(space_id, frozenset())
        return Modality.TEXT in mods and bool(mods - {Modality.TEXT})

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        grouped: dict[int, list[tuple[int, ModelInput]]] = {}
        for position, value in enumerate(inputs):
            candidates = self._candidates(value)
            if not candidates:
                raise ModelError(
                    "no embedding route covers this input", reason="unsupported_modality"
                )
            primary_candidates = tuple(
                item for item in candidates if item.embedding_space == self.embedding_space
            )
            pool = primary_candidates or candidates
            backend = min(
                pool, key=lambda item: len(item.embedding_capabilities - value.modalities)
            )
            grouped.setdefault(self.backends.index(backend), []).append((position, value))
        groups = tuple(grouped.items())
        batches = ordered_calls(
            tuple(
                partial(self.backends[index].embed, tuple(value for _, value in rows), task=task)
                for index, rows in groups
            )
        )
        result: dict[int, tuple[float, ...]] = {}
        for (_, rows), vectors in zip(groups, batches, strict=True):
            if len(rows) != len(vectors):
                raise ModelError(
                    "embedding route returned invalid output", reason="response_invalid"
                )
            result.update(
                (position, vector) for (position, _), vector in zip(rows, vectors, strict=True)
            )
        return tuple(result[position] for position in range(len(inputs)))

    def _group_space_inputs(
        self,
        inputs: Sequence[ModelInput],
        *,
        allowed_spaces: frozenset[str] | None,
    ) -> dict[int, list[tuple[int, ModelInput]]]:
        grouped: dict[int, list[tuple[int, ModelInput]]] = {}
        for position, value in enumerate(inputs):
            candidates = self._candidates(value)
            if allowed_spaces is not None:
                candidates = tuple(c for c in candidates if c.embedding_space in allowed_spaces)
                if not candidates:
                    continue
            elif not candidates:
                raise ModelError(
                    "no embedding route covers this input", reason="unsupported_modality"
                )
            by_space: dict[str, list[EmbeddingBackend]] = {}
            for candidate in candidates:
                by_space.setdefault(candidate.embedding_space, []).append(candidate)
            for space_candidates in by_space.values():
                backend = min(
                    space_candidates,
                    key=lambda item: len(item.embedding_capabilities - value.modalities),
                )
                grouped.setdefault(self.backends.index(backend), []).append((position, value))
        return grouped

    def embed_by_space(
        self,
        inputs: Sequence[ModelInput],
        *,
        task: EmbedTask | str = EmbedTask.DOCUMENT,
        spaces: Collection[str] | None = None,
    ) -> dict[str, list[tuple[int, tuple[float, ...]]]]:
        """Route each input to the narrowest matching backend per space, keyed by ``space_id``."""
        resolved_task = EmbedTask(task) if isinstance(task, str) else task
        allowed_spaces = None if spaces is None else frozenset(spaces)
        if not inputs or (allowed_spaces is not None and not allowed_spaces):
            return {}
        grouped = self._group_space_inputs(inputs, allowed_spaces=allowed_spaces)
        if not grouped:
            return {}
        groups = tuple(grouped.items())
        batches = ordered_calls(
            tuple(
                partial(
                    self.backends[index].embed,
                    tuple(value for _, value in rows),
                    task=resolved_task,
                )
                for index, rows in groups
            )
        )
        by_space_results: dict[str, list[tuple[int, tuple[float, ...]]]] = {}
        for (backend_index, rows), vectors in zip(groups, batches, strict=True):
            if len(rows) != len(vectors):
                raise ModelError(
                    "embedding route returned invalid output", reason="response_invalid"
                )
            space_id = self.backends[backend_index].embedding_space
            entries = by_space_results.setdefault(space_id, [])
            for (position, _), vector in zip(rows, vectors, strict=True):
                entries.append((position, vector))
        for entries in by_space_results.values():
            entries.sort(key=lambda entry: entry[0])
        return by_space_results

    def resources(self) -> tuple[EmbeddingBackend, ...]:
        return self.backends

    @property
    def is_remote(self) -> bool:
        from sensemem.redaction import is_remote_plugin

        return any(is_remote_plugin(item) for item in self.backends)

    def close(self) -> None:
        _close_routes(self.backends, "failed to close embedding routes")
