"""The embedding plane: routing prepared content into the embedder and keying rows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone

from opentelemetry import trace
from opentelemetry.trace import Tracer

from sensemem._telemetry import EMBEDDING_PARTS_ELIDED, EMBEDDING_TASK, mark_model_requests
from sensemem.exceptions import ModelError, SenseMemError
from sensemem.infrastructure.local.store import NamingDocuments, NamingProjection
from sensemem.infrastructure.local.store.rows import StoredEmbedding, StoredMemory
from sensemem.kernel.content import (
    PreparedContent,
    PreparedMemory,
    asset_content,
    contextual_text_keys,
    embedding_row_id,
    prepared_modalities,
    text_content,
    text_selector_map,
)
from sensemem.kernel.contracts import Backends
from sensemem.kernel.derived import (
    OperationAssets,
    has_indexed_speech,
    prepared_from_stored,
    retrieval_content,
    route_input,
    section_marker,
)
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.runtime import Storage
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.speech import Speech
from sensemem.kernel.tracing import Traced
from sensemem.models.base import EmbedTask, ModelInput
from sensemem.types import Modality, RecordKind

DOCUMENT_TASK = EmbedTask.DOCUMENT.value


MAX_RETRIEVAL_KEYS = 128


# The reason an embedding backend reports when media does not fit one inline request.
_PAYLOAD_TOO_LARGE = "payload_too_large"


def _record_elided_parts(count: int) -> None:
    """Publish how many retrieval keys the embedding model could not carry, so no loss is silent."""
    if count <= 0:
        return
    span = trace.get_current_span()
    if span.is_recording():
        span.set_attribute(EMBEDDING_PARTS_ELIDED, count)


def _normalized_vector(values: Sequence[float], dimension: int) -> tuple[float, ...]:
    if len(values) != dimension or any(
        isinstance(value, bool) or not isinstance(value, int | float) for value in values
    ):
        raise ModelError(
            f"embedding model must return {dimension} numeric values", reason="response_invalid"
        )
    vector = tuple(float(value) for value in values)
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0.0:
        raise ModelError(
            "embedding model returned a non-finite or zero vector", reason="response_invalid"
        )
    if math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-12):
        return vector
    return tuple(value / norm for value in vector)


class Embedding(Traced):
    """Route prepared content into the embedder and key each stored row's vectors."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        storage: Storage,
        backends: Backends,
        settings: ResolvedSettings,
        hydrator: Hydrator,
        speech: Speech,
    ) -> None:
        super().__init__(tracer)
        del storage
        self._backends = backends
        self._settings = settings
        self._hydrator = hydrator
        self._speech = speech

    def embed(
        self,
        inputs: Sequence[ModelInput],
        *,
        task: EmbedTask,
    ) -> tuple[tuple[float, ...], ...]:
        with self._model_trace(
            "embedding",
            "embeddings",
            model=self._backends.embedding_model,
            batch_size=len(inputs),
            modalities=(modality for value in inputs for modality in value.modalities),
        ) as span:
            span.set_attribute(EMBEDDING_TASK, task.value)
            mark_model_requests(1)
            try:
                vectors = self._backends.embedder.embed(inputs, task=task)
            except SenseMemError:
                raise
            except Exception as error:
                raise ModelError("failed to embed memory input", reason="model_failed") from error
            if len(vectors) != len(inputs):
                raise ModelError(
                    "embedding model returned the wrong number of vectors",
                    reason="response_invalid",
                )
            return tuple(
                _normalized_vector(vector, self._backends.embedding_dimension) for vector in vectors
            )

    def embed_document_parts(
        self,
        parts: Sequence[tuple[PreparedMemory, int, ModelInput]],
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[PreparedMemory, int, ModelInput], ...]]:
        """Embed one write's retrieval keys, degrading a key the model cannot carry.

        A memory whose media exceeds what the embedding model accepts inline used to fail the
        whole write, which discards the memory rather than the route that could not take it.
        _embedding_inputs already produces one key per atomic part, so the oversized key can be
        dropped while the rest of the memory is stored and stays retrievable. A memory left with
        no key at all still fails, because then nothing would find it.
        """
        parts = tuple(parts)
        try:
            return self.embed(
                tuple(model_input for _memory, _part, model_input in parts),
                task=EmbedTask.DOCUMENT,
            ), parts
        except ModelError as error:
            if error.reason != _PAYLOAD_TOO_LARGE or len(parts) < 2:
                raise
        vectors: list[tuple[float, ...]] = []
        kept: list[tuple[PreparedMemory, int, ModelInput]] = []
        for entry in parts:
            try:
                vectors.extend(self.embed((entry[2],), task=EmbedTask.DOCUMENT))
            except ModelError as error:
                if error.reason != _PAYLOAD_TOO_LARGE:
                    raise
                continue
            kept.append(entry)
        # The index carries a memory's full-text document on its object_part == 0 row alone,
        # and part 0 is the aggregate key -- the one holding every asset, so the one an oversized
        # asset elides. Leaving the gap stores a memory with no lexical document at all, which is
        # a silent retrieval hole rather than the degradation this promises. Renumbering restores
        # the invariant; the part index orders a memory's keys and is not a handle on any input.
        renumbered: list[tuple[PreparedMemory, int, ModelInput]] = []
        next_part: dict[str, int] = {}
        for memory, _dropped_part, model_input in kept:
            position = next_part.get(memory.memory_id, 0)
            next_part[memory.memory_id] = position + 1
            renumbered.append((memory, position, model_input))
        kept = renumbered
        embedded = {entry[0].memory_id for entry in kept}
        unreachable = tuple(
            entry[0].memory_id for entry in parts if entry[0].memory_id not in embedded
        )
        if unreachable:
            raise ModelError(
                "every retrieval key for this memory exceeds what the embedding model accepts "
                "inline; supply smaller media or an embedding backend that uploads it",
                reason=_PAYLOAD_TOO_LARGE,
                subject=unreachable[0],
            )
        _record_elided_parts(len(parts) - len(kept))
        return tuple(vectors), tuple(kept)

    def route_input(self, prepared: PreparedContent) -> ModelInput:
        """Build one supported embedding input from leased content."""
        return route_input(
            prepared,
            self._hydrator.model_input(prepared),
            self._backends.embedding_capabilities,
            "embedding",
        )

    def with_transcript_fallback(
        self, prepared: PreparedContent, operation: OperationAssets
    ) -> PreparedContent:
        """Derive speech text required by this embedder and its transcription route."""
        missing = prepared_modalities(prepared) - self._backends.embedding_capabilities
        if missing & {Modality.AUDIO, Modality.VIDEO} or self._speech.derives_transcripts(
            prepared.assets
        ):
            return self._speech.with_audio_transcripts(prepared, operation)
        return prepared

    def build_retrieval_inputs(
        self,
        prepared: PreparedContent,
        *,
        maximum_keys: int = MAX_RETRIEVAL_KEYS,
    ) -> tuple[ModelInput, ...]:
        """Build ordered aggregate and atomic inputs used as retrieval keys."""
        prepared = retrieval_content(prepared)
        aggregate = self.route_input(prepared)
        text_parts = tuple(value for kind, value in prepared.canonical_parts if kind != "asset")
        if prepared.text and prepared.text != "\n\n".join(text_parts):
            text_parts = (*text_parts, prepared.text)
        # Aggregate routing already rejects unsupported original text. Native-only backends
        # may omit derivative text keys, including event interpretations, without losing it.
        if Modality.TEXT not in self._backends.embedding_capabilities:
            text_parts = ()
        text_keys = tuple(key for text in text_parts for key in contextual_text_keys(text))
        transcript_markers = {
            value.partition("\n")[0]
            for kind, value in prepared.canonical_parts
            if kind == "audio_transcript"
        }
        atomic = [
            *(self.route_input(text_content(text)) for text in text_keys),
            *(
                self.route_input(asset_content(asset))
                for asset in prepared.assets
                if Modality(asset.modality) in self._backends.embedding_capabilities
                # A typed record transcript already contributes its own text keys and can
                # supersede the asset cache. Reusing that cache would retain an old reading.
                or (
                    bool(asset.transcript and asset.transcript.strip())
                    and section_marker("transcript", asset.asset_id) not in transcript_markers
                )
            ),
        ]
        unique = tuple(dict.fromkeys(value for value in atomic if value != aggregate))
        if len(unique) > maximum_keys:
            unique = tuple(
                unique[round(index * (len(unique) - 1) / (maximum_keys - 1))]
                for index in range(maximum_keys)
            )
        modalities, asset_count = aggregate.modalities, aggregate.assets_per_modality
        if not any(
            route.supports(modalities, assets_per_modality=asset_count)
            for route in self._backends.capabilities.embedding_routes
        ):
            if unique:
                return unique
            raise ModelError(
                "embedding model cannot combine these input parts", reason="unsupported_modality"
            )
        return (aggregate, *unique)

    def image_parts(
        self,
        memory: StoredMemory,
        embeddings: Sequence[StoredEmbedding],
    ) -> tuple[tuple[str, StoredEmbedding], ...]:
        """Resolve bare-image keys only when the complete stored layout is reconstructable.

        Oversized inputs can elide and renumber keys. A shortened layout cannot establish
        which original asset a surviving position encoded, so it supplies no association.
        """
        inputs = self.build_retrieval_inputs(prepared_from_stored(memory).content)
        by_part = {embedding.object_part: embedding for embedding in embeddings}
        if len(by_part) != len(inputs) or set(by_part) != set(range(len(inputs))):
            return ()
        return tuple(
            (value.assets[0].id, by_part[index])
            for index, value in enumerate(inputs)
            if not value.text
            and len(value.assets) == 1
            and value.assets[0].modality is Modality.IMAGE
        )

    def prepare_document(
        self,
        memory: PreparedMemory,
        operation: OperationAssets,
    ) -> PreparedMemory:
        """Add speaker attribution and required transcripts before document embedding."""
        content = memory.content
        if self._settings.index_speech and self._speech.answer_speech_assets(content.assets):
            content = self._speech.with_speech_identities(content, operation)
        return replace(
            memory,
            content=self.with_transcript_fallback(content, operation),
        )

    def prepare_naming_documents(
        self, documents: NamingDocuments, operation: OperationAssets
    ) -> NamingProjection:
        """Compute a naming update after SQLite has rolled back its candidate mutation."""
        refreshed = self._speech.refresh_speech_contents(
            tuple(memory for memory in documents.memories if has_indexed_speech(memory)),
            speakers={identity_id: (identity_id, name) for identity_id, name in documents.names},
            operation=operation,
            update_operation=True,
            candidate_speech=dict(documents.speech),
        )
        memories, embeddings = self.embed_refreshed_memories(refreshed, operation)
        return NamingProjection(documents, memories, embeddings)

    def embed_refreshed_memories(
        self,
        memories: Sequence[tuple[StoredMemory, PreparedContent]],
        operation: OperationAssets,
    ) -> tuple[tuple[StoredMemory, ...], tuple[StoredEmbedding, ...]]:
        """Apply transcript fallback and rebuild embeddings for repainted stored memories."""
        prepared = tuple(
            (memory, self.with_transcript_fallback(content, operation))
            for memory, content in memories
        )
        parts = tuple(
            (memory, content, object_part, model_input)
            for memory, content in prepared
            for object_part, model_input in enumerate(self.build_retrieval_inputs(content))
        )
        selector_maps = {
            memory.memory_id: text_selector_map(
                content,
                raw_observation=(
                    memory.context is None or memory.context.kind is RecordKind.OBSERVATION
                ),
            )
            for memory, content in prepared
        }
        vectors = self.embed(
            tuple(model_input for _memory, _content, _part, model_input in parts),
            task=EmbedTask.DOCUMENT,
        )
        now = datetime.now(timezone.utc)
        updated = tuple(
            replace(memory, content=content.text, parts=content.parts, updated_at=now)
            for memory, content in prepared
        )
        embeddings = tuple(
            StoredEmbedding(
                embedding_id=embedding_row_id(memory.memory_id, object_part),
                memory_id=memory.memory_id,
                values=vector,
                model_id=self._backends.embedding_model,
                space_id=self._backends.space_id,
                task=DOCUMENT_TASK,
                created_at=now,
                object_part=object_part,
                normalized=True,
                text_selectors=selector_maps[memory.memory_id].get(model_input, ()),
            )
            for (memory, _content, object_part, model_input), vector in zip(
                parts,
                vectors,
                strict=True,
            )
        )
        return updated, embeddings
