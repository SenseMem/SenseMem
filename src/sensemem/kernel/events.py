"""Dual-rate online hierarchical event engine: fast sealing and offline compaction."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

from opentelemetry.trace import Tracer

from sensemem._telemetry import mark_model_requests
from sensemem._validation import (
    non_negative_finite,
    nonempty_text,
    positive_int,
    trimmed_text,
)
from sensemem.content import AssetRef, Blob, ContentPart
from sensemem.events import CompactionReport
from sensemem.exceptions import ModelError, SenseMemError, StorageError, ValidationError
from sensemem.infrastructure.local import media_codec
from sensemem.infrastructure.local.store._codec import normalized_vector
from sensemem.infrastructure.local.store.rows import StoredAsset, StoredEmbedding, StoredMemory
from sensemem.kernel.boundary import FastBoundaryDetector
from sensemem.kernel.content import (
    PreparedContent,
    embedding_row_id,
    encode_metadata,
    memory_modality,
)
from sensemem.kernel.contracts import Backends
from sensemem.kernel.derived import OperationAssets
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.lifecycle import Lifecycle, OperationLease
from sensemem.kernel.live_window import LiveWindow
from sensemem.kernel.materialization import Materializer
from sensemem.kernel.projection import Projection
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.speech import Speech
from sensemem.kernel.tracing import Traced
from sensemem.kernel.validation import MAX_TEXT_CHARACTERS
from sensemem.kernel.vision import Vision
from sensemem.models.base import (
    EmbedTask,
    EventObservation,
    EventSegmentationBackend,
    GenerationBackend,
    ModelInput,
)
from sensemem.prompts import events as event_prompts
from sensemem.records import LiveWindowSnapshot, MemoryRecord, SearchHit
from sensemem.stream_values import StreamChunk
from sensemem.types import EventLevel, MemoryCategory, Modality, RetentionTier

_DOCUMENT_TASK = EmbedTask.DOCUMENT.value
_MAX_COMPACTION_SCAN = 1_000
_MEDIA_BATCH_LIMIT = 128


class EventEngine(Traced):
    """Own online stage-1 boundary sealing and offline hierarchical episode/day compaction."""

    def __init__(
        self,
        tracer: Tracer,
        storage: Storage,
        backends: Backends,
        settings: ResolvedSettings,
        lifecycle: Lifecycle,
        hydrator: Hydrator,
        materializer: Materializer,
        live_window: LiveWindow,
        detector: FastBoundaryDetector,
        projection: Projection,
        segmenter: EventSegmentationBackend | None = None,
        speech: Speech | None = None,
        vision: Vision | None = None,
    ) -> None:
        super().__init__(tracer)
        self._storage = storage
        self._backends = backends
        self._settings = settings
        self._lifecycle = lifecycle
        self._hydrator = hydrator
        self._materializer = materializer
        self._live_window = live_window
        self._detector = detector
        self._segmenter = segmenter
        self._projection = projection
        self._speech = speech
        self._vision = vision

    def ingest_chunk(self, chunk: StreamChunk) -> tuple[LiveWindowSnapshot, MemoryRecord | None]:
        """Append ``chunk`` to the live window immediately and seal if stage-1 triggers."""
        self._lifecycle.require_open()
        if not isinstance(chunk, StreamChunk):
            raise ValidationError("chunk must be a StreamChunk")
        snapshot = self._live_window.append(chunk)
        accumulated_bytes = self._live_window.accumulated_bytes(chunk.stream_id)
        decision = self._detector.observe(
            chunk.stream_id,
            chunk,
            open_started_at=snapshot.started_at,
            accumulated_bytes=accumulated_bytes,
        )
        if not decision.should_seal:
            return snapshot, None
        return snapshot, self._seal_stream(chunk.stream_id)

    def flush_stream(self, stream_id: str) -> MemoryRecord | None:
        """Force-seal any open chunks in ``live_window`` for ``stream_id``."""
        self._lifecycle.require_open()
        normalized = nonempty_text(stream_id, "stream_id")
        if self._live_window.open_event_chunks(normalized) is None:
            self._detector.reset(normalized)
            return None
        return self._seal_stream(normalized)

    def _seal_stream(self, stream_id: str) -> MemoryRecord | None:
        """Two-phase seal: keep chunks live until durable SQLite and index writes complete."""
        sealed = self._live_window.begin_seal(stream_id)
        self._detector.reset(stream_id)
        if sealed is None:
            return None
        open_event_id, chunks = sealed
        try:
            record = self._persist_atomic_event(open_event_id, stream_id, chunks)
        except BaseException:
            self._live_window.abort_seal(open_event_id)
            raise
        self._live_window.complete_seal(open_event_id)
        return record

    def compact_events(
        self,
        *,
        stream_id: str | None = None,
        episode_gap_seconds: float = 300.0,
        min_atomic_per_episode: int = 2,
    ) -> CompactionReport:
        """Idempotently compact uncompacted atomic -> episode -> day hierarchical events."""
        self._lifecycle.require_open()
        normalized_stream = None if stream_id is None else trimmed_text(stream_id, "stream_id")
        gap = non_negative_finite(episode_gap_seconds, "episode_gap_seconds")
        min_atomic = positive_int(min_atomic_per_episode, "min_atomic_per_episode")

        with (
            self._trace("sensemem.event.compact", kind="operation"),
            self._lifecycle.operation(model_work=True),
        ):
            episodes_created, atomic_compacted = self._compact_atomic_to_episodes(
                stream_id=normalized_stream,
                gap_seconds=gap,
                min_atomic=min_atomic,
            )
            days_created, episodes_compacted = self._compact_episodes_to_days(
                stream_id=normalized_stream,
            )
            if episodes_created or days_created:
                with self._storage.write_lock:
                    self._projection.drain(force=True)
            return CompactionReport(
                episodes_created=episodes_created,
                days_created=days_created,
                atomic_compacted=atomic_compacted,
                episodes_compacted=episodes_compacted,
            )

    def _persist_atomic_event(
        self,
        open_event_id: str,
        stream_id: str,
        chunks: tuple[StreamChunk, ...],
    ) -> MemoryRecord:
        with (
            self._trace("sensemem.event.seal", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
        ):
            assets, text_items, merged_metadata = self._materialize_chunks(chunks, lease)
            operation = OperationAssets(lease)
            assets, derived_texts = self._perceive_atomic_media(assets, text_items, operation)
            if derived_texts:
                text_items = (*text_items, *derived_texts)
            occurred_at = min(chunk.occurred_at for chunk in chunks)
            occurred_end = max(chunk.occurred_end for chunk in chunks)
            summary = self._summarize_atomic(
                stream_id=stream_id,
                chunks=chunks,
                assets=assets,
                text_items=text_items,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                metadata=merged_metadata,
                lease=lease,
            )
            modality = memory_modality(assets)
            parts = (
                ContentPart("text", summary),
                *(ContentPart("asset", asset.sha256) for asset in assets),
            )
            now = datetime.now(timezone.utc)
            memory_id = open_event_id
            stored_memory = StoredMemory(
                memory_id=memory_id,
                content=summary,
                parts=parts,
                modality=modality.value,
                memory_type=MemoryCategory.EPISODIC.value,
                event_level=EventLevel.ATOMIC.value,
                stream_id=stream_id,
                retention_tier=RetentionTier.HOT.value,
                metadata_json=encode_metadata(merged_metadata),
                occurred_at=occurred_at,
                occurred_end=occurred_end if occurred_end > occurred_at else None,
                created_at=now,
                updated_at=now,
                assets=assets,
            )
            embeddings = self._build_atomic_embeddings(
                memory_id=memory_id,
                summary=summary,
                assets=assets,
                created_at=now,
                lease=lease,
            )
            with translate_storage_errors("write sealed atomic event"):
                self._storage.store.records.write_memories((stored_memory,), embeddings)
            lease.persisted.update(asset.asset_id for asset in assets)
            if self._speech is not None and (
                operation.transcript_updates or operation.speech_updates
            ):
                self._speech.persist_transcripts(operation)
            with self._storage.write_lock:
                self._projection.drain(force=True)
            with translate_storage_errors("hydrate sealed atomic event"):
                authoritative = self._storage.store.records.read_memory(memory_id)
            if authoritative is None:
                raise StorageError(
                    "sealed atomic event could not be read from SQLite",
                    reason="io_failed",
                )
            return self._hydrator.memory_record(authoritative)

    def _perceive_atomic_media(
        self,
        assets: tuple[StoredAsset, ...],
        text_items: tuple[str, ...],
        operation: OperationAssets,
    ) -> tuple[tuple[StoredAsset, ...], tuple[str, ...]]:
        if not assets:
            return assets, ()
        derived: list[str] = []
        if self._speech is not None and any(
            asset.modality in {"audio", "video"}
            and (
                Modality(asset.modality) not in self._backends.generation_capabilities
                or Modality(asset.modality) not in self._backends.embedding_capabilities
            )
            for asset in assets
        ):
            try:
                speech_prepared = self._speech.with_audio_transcripts(
                    PreparedContent(
                        text="",
                        assets=assets,
                        modality=memory_modality(assets),
                        canonical_parts=(),
                    ),
                    operation,
                )
                assets = speech_prepared.assets
                if speech_prepared.text.strip():
                    derived.append(speech_prepared.text.strip())
            except ModelError:
                pass
        if (
            self._vision is not None
            and not text_items
            and Modality.IMAGE not in self._backends.generation_capabilities
            and Modality.VIDEO not in self._backends.generation_capabilities
        ):
            descriptions = self._vision.pending_descriptions(
                (
                    PreparedContent(
                        text="",
                        assets=assets,
                        modality=memory_modality(assets),
                        canonical_parts=(),
                    ),
                ),
                operation,
            )
            for desc in descriptions.values():
                if desc.content:
                    derived.append(desc.content)
        return assets, tuple(derived)

    def _materialize_chunks(
        self,
        chunks: Sequence[StreamChunk],
        lease: OperationLease,
    ) -> tuple[tuple[StoredAsset, ...], tuple[str, ...], dict[str, object]]:
        assets_by_id: dict[str, StoredAsset] = {}
        text_items: list[str] = []
        merged_metadata: dict[str, object] = {}
        event_start = min(chunk.occurred_at for chunk in chunks)
        for chunk in chunks:
            c_start_ms = max(0, round((chunk.occurred_at - event_start).total_seconds() * 1000.0))
            c_end_ms = max(
                c_start_ms + 1,
                round((chunk.occurred_end - event_start).total_seconds() * 1000.0),
            )
            if chunk.text.strip():
                clean_text = chunk.text.strip()
                self._lifecycle.reserve_payload(lease, len(clean_text.encode("utf-8")))
                text_items.append(clean_text)
            for start in range(0, len(chunk.media), _MEDIA_BATCH_LIMIT):
                batch = chunk.media[start : start + _MEDIA_BATCH_LIMIT]
                prepared = self._materializer.materialize_content(batch, lease)
                for asset in prepared.assets:
                    existing = assets_by_id.get(asset.asset_id)
                    if existing is None:
                        if asset.start_ms is None and asset.end_ms is None:
                            asset = replace(asset, start_ms=c_start_ms, end_ms=c_end_ms)
                        assets_by_id[asset.asset_id] = asset
                    elif existing.start_ms is not None and existing.end_ms is not None:
                        assets_by_id[asset.asset_id] = replace(
                            existing,
                            start_ms=min(existing.start_ms, c_start_ms),
                            end_ms=max(existing.end_ms, c_end_ms),
                        )
            if chunk.metadata:
                merged_metadata.update(chunk.metadata)
        return tuple(assets_by_id.values()), tuple(text_items), merged_metadata

    def _summarize_atomic(
        self,
        *,
        stream_id: str,
        chunks: Sequence[StreamChunk],
        assets: tuple[StoredAsset, ...],
        text_items: tuple[str, ...],
        occurred_at: datetime,
        occurred_end: datetime,
        metadata: dict[str, object],
        lease: OperationLease,
    ) -> str:
        if self._segmenter is not None:
            segmented = self._segmenter_summary(self._segmenter, chunks, assets)
            if segmented is not None:
                return _clamp_summary(segmented)
        if (
            (answerer := self._backends.answerer) is not None
            and Modality.TEXT in self._backends.generation_capabilities
            and (
                text_items
                or _has_supported_assets(assets, self._backends.generation_capabilities)
                or (
                    Modality.IMAGE in self._backends.generation_capabilities
                    and any(asset.modality == "video" for asset in assets)
                )
            )
        ):
            generated = self._answerer_atomic_summary(
                answerer,
                stream_id=stream_id,
                chunks=chunks,
                assets=assets,
                text_items=text_items,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                lease=lease,
            )
            if generated is not None:
                return _clamp_summary(generated)
        return _clamp_summary(
            _fallback_atomic_summary(
                stream_id=stream_id,
                chunk_count=len(chunks),
                assets=assets,
                text_items=text_items,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                metadata=metadata,
            )
        )

    def _segmenter_summary(
        self,
        segmenter: EventSegmentationBackend,
        chunks: Sequence[StreamChunk],
        assets: tuple[StoredAsset, ...],
    ) -> str | None:
        asset_by_digest = {asset.sha256: self._hydrator.asset_ref(asset) for asset in assets}
        observations: list[EventObservation] = []
        for chunk in chunks:
            refs = _resolve_chunk_refs(chunk, asset_by_digest)
            text = chunk.text.strip()
            if not text and not refs:
                continue
            observations.append(
                EventObservation(
                    content=ModelInput(text=text, assets=refs),
                    occurred_at=chunk.occurred_at,
                    occurred_end=chunk.occurred_end,
                )
            )
        if not observations:
            return None
        try:
            with self._model_trace(
                "event_segmentation",
                "event.segment",
                model=segmenter.event_model,
                batch_size=len(observations),
                modalities=(m for obs in observations for m in obs.content.modalities),
            ):
                mark_model_requests(1)
                segments = segmenter.segment_events(tuple(observations), end_of_stream=True)
        except ModelError:
            return None
        joined = "\n".join(
            segment.summary.strip() for segment in segments if segment.summary.strip()
        )
        return joined or None

    def _answerer_atomic_summary(
        self,
        answerer: GenerationBackend,
        *,
        stream_id: str,
        chunks: Sequence[StreamChunk],
        assets: tuple[StoredAsset, ...],
        text_items: tuple[str, ...],
        occurred_at: datetime,
        occurred_end: datetime,
        lease: OperationLease,
    ) -> str | None:
        supported = self._backends.generation_capabilities
        supported_assets = [
            self._hydrator.asset_ref(asset)
            for asset in assets
            if Modality(asset.modality) in supported
        ]
        if Modality.IMAGE in supported and Modality.VIDEO not in supported:
            for asset in assets:
                if asset.modality != "video":
                    continue
                frames = media_codec.try_extract_sparse_keyframes(
                    self._storage.assets.resolve(asset), max_frames=4
                )
                if frames:
                    prepared = self._materializer.materialize_content(frames, lease)
                    supported_assets.extend(
                        self._hydrator.asset_ref(frame_asset) for frame_asset in prepared.assets
                    )
        if not text_items and not supported_assets:
            return None
        resolved_assets = tuple(supported_assets)
        content = "\n".join(_dedupe_consecutive(text_items)) or (
            f"Stream {stream_id} event ({len(chunks)} chunks)."
        )
        hit = SearchHit(
            id=f"pending:{stream_id}",
            content=content,
            score=1.0,
            created_at=occurred_end,
            occurred_at=occurred_at,
            occurred_end=occurred_end if occurred_end > occurred_at else None,
            assets=resolved_assets,
            modality=_refs_modality(resolved_assets),
            memory_type=MemoryCategory.EPISODIC,
            event_level=EventLevel.ATOMIC,
            stream_id=stream_id,
        )
        prompt = event_prompts.atomic_summary_prompt(
            stream_id=stream_id,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            chunk_count=len(chunks),
        )
        return self._generate_summary(answerer, prompt, (hit,))

    def _generate_summary(
        self,
        answerer: GenerationBackend,
        prompt: str,
        hits: Sequence[SearchHit],
    ) -> str | None:
        if Modality.TEXT not in self._backends.generation_capabilities:
            return None
        try:
            mark_model_requests(1)
            result = answerer.answer(
                ModelInput(text=prompt),
                tuple(hits),
                answer_policy="best_effort",
                exhaustive=False,
            )
        except ModelError:
            return None
        if result.abstained or not result.answer.strip():
            return None
        return result.answer.strip()

    def _build_atomic_embeddings(
        self,
        *,
        memory_id: str,
        summary: str,
        assets: tuple[StoredAsset, ...],
        created_at: datetime,
        lease: OperationLease,
    ) -> tuple[StoredEmbedding, ...]:
        asset_refs = [self._hydrator.asset_ref(asset) for asset in assets]
        supported = self._backends.embedding_capabilities
        has_audio_asset = any(asset.modality == "audio" for asset in assets)
        for asset in assets:
            if asset.modality != "video":
                continue
            resolved_path = self._storage.assets.resolve(asset)
            if Modality.VIDEO not in supported and Modality.IMAGE in supported:
                frames = media_codec.try_extract_sparse_keyframes(resolved_path, max_frames=2)
                if frames:
                    prepared = self._materializer.materialize_content(frames, lease)
                    asset_refs.extend(
                        self._hydrator.asset_ref(frame_asset) for frame_asset in prepared.assets
                    )
            if Modality.AUDIO in supported and not has_audio_asset:
                audio_blob = media_codec.try_extract_audio_wav(resolved_path)
                if audio_blob is not None:
                    prepared = self._materializer.materialize_content((audio_blob,), lease)
                    asset_refs.extend(
                        self._hydrator.asset_ref(audio_asset) for audio_asset in prepared.assets
                    )
                    has_audio_asset = True
        inputs = self._atomic_embedding_inputs(summary, tuple(asset_refs))
        try:
            vectors = self._embed_inputs(inputs)
        except ModelError as error:
            if (
                error.reason == "payload_too_large"
                and Modality.TEXT in self._backends.embedding_capabilities
                and inputs != (ModelInput(text=summary),)
            ):
                inputs = (ModelInput(text=summary),)
                vectors = self._embed_inputs(inputs)
            else:
                raise
        return tuple(
            StoredEmbedding(
                embedding_id=embedding_row_id(memory_id, object_part),
                memory_id=memory_id,
                values=vector,
                model_id=self._backends.embedding_model,
                space_id=self._backends.space_id,
                task=_DOCUMENT_TASK,
                created_at=created_at,
                object_part=object_part,
                normalized=True,
            )
            for object_part, vector in enumerate(vectors)
        )

    def _atomic_embedding_inputs(
        self, summary: str, asset_refs: tuple[AssetRef, ...]
    ) -> tuple[ModelInput, ...]:
        supported = self._backends.embedding_capabilities
        text_ok = Modality.TEXT in supported
        supported_assets = tuple(
            ref for ref in asset_refs if ref.modality is not None and ref.modality in supported
        )
        if text_ok and supported_assets:
            combined = ModelInput(text=summary, assets=supported_assets)
            if self._route_supports(combined):
                return (combined,)
        inputs: list[ModelInput] = []
        if text_ok:
            text_only = ModelInput(text=summary)
            if self._route_supports(text_only):
                inputs.append(text_only)
        for ref in supported_assets:
            single = ModelInput(assets=(ref,))
            if self._route_supports(single):
                inputs.append(single)
        if not inputs:
            raise ModelError(
                "configured embedding model has no supported route for this event",
                reason="unsupported_modality",
            )
        return tuple(inputs)

    def _route_supports(self, model_input: ModelInput) -> bool:
        modalities = model_input.modalities
        asset_count = model_input.assets_per_modality
        return any(
            route.supports(modalities, assets_per_modality=asset_count)
            for route in self._backends.capabilities.embedding_routes
        )

    def _embed_inputs(self, inputs: Sequence[ModelInput]) -> tuple[tuple[float, ...], ...]:
        with self._model_trace(
            "embedding",
            "embeddings",
            model=self._backends.embedding_model,
            batch_size=len(inputs),
            modalities=(modality for value in inputs for modality in value.modalities),
        ):
            mark_model_requests(1)
            try:
                raw_vectors = self._backends.embedder.embed(inputs, task=EmbedTask.DOCUMENT)
            except SenseMemError:
                raise
            except Exception as error:
                raise ModelError("failed to embed event summary", reason="model_failed") from error
        if len(raw_vectors) != len(inputs):
            raise ModelError(
                "embedding model returned the wrong number of vectors",
                reason="response_invalid",
            )
        dimension = self._backends.embedding_dimension
        result: list[tuple[float, ...]] = []
        for raw in raw_vectors:
            if len(raw) != dimension or any(
                isinstance(v, bool) or not isinstance(v, int | float) for v in raw
            ):
                raise ModelError(
                    f"embedding model must return {dimension} numeric values",
                    reason="response_invalid",
                )
            try:
                result.append(normalized_vector(raw, "embedding vector"))
            except ValueError as error:
                raise ModelError(
                    "embedding model returned a non-finite or zero vector",
                    reason="response_invalid",
                ) from error
        return tuple(result)

    def _compact_atomic_to_episodes(
        self,
        *,
        stream_id: str | None,
        gap_seconds: float,
        min_atomic: int,
    ) -> tuple[int, int]:
        with translate_storage_errors("list uncompacted atomic events"):
            atomics = self._storage.store.records.list_timeline(
                event_level=EventLevel.ATOMIC.value,
                uncompacted_only=True,
                stream_id=stream_id,
                limit=_MAX_COMPACTION_SCAN,
            )
        groups = _group_atomic_episodes(atomics, gap_seconds=gap_seconds, min_atomic=min_atomic)
        if not groups:
            return 0, 0

        now = datetime.now(timezone.utc)
        memories: list[StoredMemory] = []
        for group in groups:
            source_ids = tuple(event.memory_id for event in group)
            ep_stream = group[0].stream_id
            start_at = min(_effective_start(event) for event in group)
            end_at = max(_effective_end(event) for event in group)
            summary = self._summarize_episode(group, ep_stream, start_at, end_at)
            memories.append(
                StoredMemory(
                    memory_id=_compacted_event_id(EventLevel.EPISODE, ep_stream, source_ids),
                    content=summary,
                    parts=(ContentPart("text", summary),),
                    modality=Modality.TEXT.value,
                    memory_type=MemoryCategory.EPISODIC.value,
                    event_level=EventLevel.EPISODE.value,
                    stream_id=ep_stream,
                    source_event_ids=source_ids,
                    retention_tier=RetentionTier.HOT.value,
                    metadata_json="{}",
                    occurred_at=start_at,
                    occurred_end=end_at if end_at > start_at else None,
                    created_at=now,
                    updated_at=now,
                )
            )
        embeddings = self._embed_compacted_memories(memories, created_at=now)
        with translate_storage_errors("write compacted episodes"):
            self._storage.store.records.write_memories(memories, embeddings)
        return len(memories), sum(len(group) for group in groups)

    def _compact_episodes_to_days(self, *, stream_id: str | None) -> tuple[int, int]:
        with translate_storage_errors("list uncompacted episode events"):
            episodes = self._storage.store.records.list_timeline(
                event_level=EventLevel.EPISODE.value,
                uncompacted_only=True,
                stream_id=stream_id,
                limit=_MAX_COMPACTION_SCAN,
            )
        groups = _group_day_episodes(episodes)
        if not groups:
            return 0, 0

        now = datetime.now(timezone.utc)
        memories: list[StoredMemory] = []
        for (ep_stream, utc_day), day_group in groups:
            source_ids = tuple(episode.memory_id for episode in day_group)
            start_at = min(_effective_start(episode) for episode in day_group)
            end_at = max(_effective_end(episode) for episode in day_group)
            summary = self._summarize_day(day_group, ep_stream, utc_day)
            memories.append(
                StoredMemory(
                    memory_id=_compacted_event_id(EventLevel.DAY, ep_stream, source_ids),
                    content=summary,
                    parts=(ContentPart("text", summary),),
                    modality=Modality.TEXT.value,
                    memory_type=MemoryCategory.EPISODIC.value,
                    event_level=EventLevel.DAY.value,
                    stream_id=ep_stream,
                    source_event_ids=source_ids,
                    retention_tier=RetentionTier.HOT.value,
                    metadata_json="{}",
                    occurred_at=start_at,
                    occurred_end=end_at if end_at > start_at else None,
                    created_at=now,
                    updated_at=now,
                )
            )
        embeddings = self._embed_compacted_memories(memories, created_at=now)
        with translate_storage_errors("write compacted day events"):
            self._storage.store.records.write_memories(memories, embeddings)
        return len(memories), sum(len(group) for _, group in groups)

    def _embed_compacted_memories(
        self,
        memories: Sequence[StoredMemory],
        *,
        created_at: datetime,
    ) -> tuple[StoredEmbedding, ...]:
        if not memories or Modality.TEXT not in self._backends.embedding_capabilities:
            return ()
        inputs = tuple(ModelInput(text=memory.content) for memory in memories)
        vectors = self._embed_inputs(inputs)
        return tuple(
            StoredEmbedding(
                embedding_id=embedding_row_id(memory.memory_id, 0),
                memory_id=memory.memory_id,
                values=vector,
                model_id=self._backends.embedding_model,
                space_id=self._backends.space_id,
                task=_DOCUMENT_TASK,
                created_at=created_at,
                object_part=0,
                normalized=True,
            )
            for memory, vector in zip(memories, vectors, strict=True)
        )

    def _summarize_episode(
        self,
        group: Sequence[StoredMemory],
        stream_id: str | None,
        occurred_at: datetime,
        occurred_end: datetime,
    ) -> str:
        if (answerer := self._backends.answerer) is not None:
            hits = tuple(_text_search_hit(item) for item in group)
            prompt = event_prompts.episode_summary_prompt(
                stream_id=stream_id,
                occurred_at=occurred_at,
                occurred_end=occurred_end,
                atomic_count=len(group),
            )
            generated = self._generate_summary(answerer, prompt, hits)
            if generated is not None:
                return _clamp_summary(generated)
        lines = [f"[{_effective_start(item).isoformat()}] {item.content.strip()}" for item in group]
        return _clamp_summary("\n".join(lines))

    def _summarize_day(
        self,
        group: Sequence[StoredMemory],
        stream_id: str | None,
        utc_day: date,
    ) -> str:
        day_label = utc_day.isoformat()
        if (answerer := self._backends.answerer) is not None:
            hits = tuple(_text_search_hit(item) for item in group)
            prompt = event_prompts.day_summary_prompt(
                stream_id=stream_id,
                utc_date=day_label,
                episode_count=len(group),
            )
            generated = self._generate_summary(answerer, prompt, hits)
            if generated is not None:
                return _clamp_summary(generated)
        lines = [f"{day_label} ({stream_id or 'default'}):"]
        lines.extend(
            f"- [{_effective_start(item).isoformat()}] {item.content.strip()}" for item in group
        )
        return _clamp_summary("\n".join(lines))


def _resolve_chunk_refs(
    chunk: StreamChunk,
    asset_by_digest: dict[str, AssetRef],
) -> tuple[AssetRef, ...]:
    refs: list[AssetRef] = []
    for item in chunk.media:
        data = item.data if isinstance(item, Blob) else _read_path_bytes(item)
        if data is None:
            continue
        digest = hashlib.sha256(data).hexdigest()
        ref = asset_by_digest.get(digest)
        if ref is not None:
            refs.append(ref)
    return tuple(refs)


def _read_path_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _has_supported_assets(
    assets: tuple[StoredAsset, ...],
    capabilities: frozenset[Modality],
) -> bool:
    return any(Modality(asset.modality) in capabilities for asset in assets)


def _refs_modality(refs: tuple[AssetRef, ...]) -> Modality:
    kinds = {ref.modality for ref in refs if ref.modality is not None}
    if not kinds:
        return Modality.TEXT
    if len(kinds) == 1:
        return next(iter(kinds))
    return Modality.OMNI


def _dedupe_consecutive(items: Sequence[str]) -> tuple[str, ...]:
    deduped: list[str] = []
    for item in items:
        if not deduped or deduped[-1] != item:
            deduped.append(item)
    return tuple(deduped)


def _fallback_atomic_summary(
    *,
    stream_id: str,
    chunk_count: int,
    assets: tuple[StoredAsset, ...],
    text_items: tuple[str, ...],
    occurred_at: datetime,
    occurred_end: datetime,
    metadata: dict[str, object],
) -> str:
    if text_items:
        return "\n".join(_dedupe_consecutive(text_items))
    duration_s = (occurred_end - occurred_at).total_seconds()
    counts = Counter(asset.modality for asset in assets)
    modality_desc = (
        ", ".join(f"{counts[kind]} {kind}" for kind in sorted(counts)) if counts else "no media"
    )
    summary = (
        f"Event on stream '{stream_id}' from {occurred_at.isoformat()} to "
        f"{occurred_end.isoformat()} ({chunk_count} chunks, {duration_s:.1f}s, {modality_desc})."
    )
    if metadata:
        tags = ", ".join(f"{key}={metadata[key]}" for key in sorted(metadata)[:8])
        summary = f"{summary} Metadata: {tags}"
    return summary


def _clamp_summary(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) <= MAX_TEXT_CHARACTERS:
        return cleaned
    return cleaned[:MAX_TEXT_CHARACTERS].rstrip()


def _effective_start(memory: StoredMemory) -> datetime:
    return memory.occurred_at or memory.created_at


def _effective_end(memory: StoredMemory) -> datetime:
    return memory.occurred_end or memory.occurred_at or memory.created_at


def _group_atomic_episodes(
    atomics: Sequence[StoredMemory],
    *,
    gap_seconds: float,
    min_atomic: int,
) -> tuple[tuple[StoredMemory, ...], ...]:
    by_stream: dict[str | None, list[StoredMemory]] = {}
    for event in atomics:
        by_stream.setdefault(event.stream_id, []).append(event)

    qualifying: list[tuple[StoredMemory, ...]] = []
    for events in by_stream.values():
        ordered = sorted(events, key=_effective_start)
        current: list[StoredMemory] = []
        for event in ordered:
            if not current:
                current.append(event)
                continue
            gap = (_effective_start(event) - _effective_end(current[-1])).total_seconds()
            if gap <= gap_seconds:
                current.append(event)
            else:
                if len(current) >= min_atomic:
                    qualifying.append(tuple(current))
                current = [event]
        if len(current) >= min_atomic:
            qualifying.append(tuple(current))
    qualifying.sort(key=lambda group: _effective_start(group[0]))
    return tuple(qualifying)


def _group_day_episodes(
    episodes: Sequence[StoredMemory],
) -> tuple[tuple[tuple[str | None, date], tuple[StoredMemory, ...]], ...]:
    grouped: dict[tuple[str | None, date], list[StoredMemory]] = {}
    for episode in sorted(episodes, key=_effective_start):
        utc_day = _effective_start(episode).astimezone(timezone.utc).date()
        grouped.setdefault((episode.stream_id, utc_day), []).append(episode)
    return tuple((key, tuple(items)) for key, items in grouped.items())


def _compacted_event_id(
    level: EventLevel,
    stream_id: str | None,
    source_ids: Sequence[str],
) -> str:
    payload = json.dumps(
        {
            "level": level.value,
            "stream_id": stream_id,
            "source_event_ids": list(source_ids),
        },
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _text_search_hit(memory: StoredMemory) -> SearchHit:
    return SearchHit(
        id=memory.memory_id,
        content=memory.content,
        score=1.0,
        created_at=memory.created_at,
        occurred_at=memory.occurred_at,
        occurred_end=memory.occurred_end,
        modality=Modality.TEXT,
        memory_type=MemoryCategory(memory.memory_type),
        event_level=EventLevel(memory.event_level),
        stream_id=memory.stream_id,
        source_event_ids=memory.source_event_ids,
        retention_tier=RetentionTier(memory.retention_tier),
    )
