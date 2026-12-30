"""MemoryBridge: Option 3-A bridge backing SDK operations on the 4-primitive microkernel."""

from __future__ import annotations

import builtins
import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, NoReturn, Protocol, cast, runtime_checkable

from opentelemetry.trace import Tracer

from sensemem._telemetry import _record_generation_inputs, _record_retrieval_results
from sensemem._validation import encode_page_cursor
from sensemem.content import (
    _DERIVED_VIEW_KINDS,
    AssetRef,
    Blob,
    ContentAtom,
    ContentInput,
    ContentPart,
    DerivedView,
    DerivedViewKind,
    content_atoms,
)
from sensemem.exceptions import (
    MemoryNotFoundError,
    ModelError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.infrastructure.local.store._codec import datetime_text, optional_datetime_text
from sensemem.infrastructure.local.store.rows import IndexDocument, StoredAsset, StoredEmbedding
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.content import (
    ContentPartKind,
    PreparedContent,
    PreparedMemory,
    decode_spatial_context,
    embedding_row_id,
    media_hint,
    memory_modality,
    prepare_memory,
)
from sensemem.kernel.contracts import Backends
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.kernel.lifecycle import Lifecycle, OperationLease
from sensemem.kernel.plugin_runtime import PluginRuntime, run_wave_tasks
from sensemem.kernel.runtime import Index, Storage, translate_index_errors, translate_storage_errors
from sensemem.kernel.salience_scheduler import SalienceBudgetScheduler
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.tracing import Traced
from sensemem.kernel.unified_recall import (
    UnifiedRecall,
    _collect_span_biometric_context,
)
from sensemem.kernel.validation import (
    occurrence_overlaps,
    optional_memory_type,
    resolved_reference_at,
    search_occurrence_range,
    strict_bool,
    validate_answer_policy,
    validate_limit,
    validated_identifier,
    validated_memory_type,
    validated_retrieval_scope,
    validated_text,
)
from sensemem.models.base import (
    EmbedTask,
    GenerationRoutingBackend,
    ModelInput,
    StreamingGenerationBackend,
)
from sensemem.plugin_abi import (
    AssociativeQuery,
    ClaimDraft,
    ClaimView,
    ConsolidationIndex,
    EventSpan,
    PluginExecutionResult,
    PluginManifest,
    RecallHit,
    StreamFrame,
    TriggerTier,
    json_ready_value,
)
from sensemem.records import (
    AnswerChunk,
    AnswerResult,
    MemoryRecord,
    Page,
    RetrievalCandidateTrace,
    RetrievalTrace,
    SearchHit,
    SearchResult,
)
from sensemem.redaction import (
    REDACTED_PERSON,
    is_remote_plugin,
    redact_biometric_mapping,
    redact_biometric_text,
)
from sensemem.settings import ProgressiveZoomMode
from sensemem.spatial import ObservationContext, RetrievalScope, SpatialContext
from sensemem.types import (
    AbstentionReason,
    AnswerPolicy,
    EventLevel,
    MemoryCategory,
    Modality,
    RetentionTier,
    RetrievalMode,
)

_SDK_STREAM_ID = "_sdk_memory"
_SDK_MEMORY_PLUGIN_ID = "sensemem.sdk.memory"
_SDK_MEMORY_PLUGIN_VERSION = "1.0.0"
_MEMORY_RECORD_KIND = "memory_record"
_MEMORY_RECORD_PREDICATE = "memory.record"
_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_BATCH_INPUTS = 1_024
_EMBEDDING_PLUGIN_ID = "sensemem.model.embedding"
_GENERATION_PLUGIN_ID = "sensemem.model.generation"
_INSUFFICIENT_EVIDENCE_ANSWER = "I don't know based on the available memories."
_BIOMETRIC_VIEW_KINDS = frozenset(
    {"speech_identities", "face_identities", "face", "voice", "identity", "biometric"}
)


@runtime_checkable
class _ErrorCapturingPlugin(Protocol):
    def pop_last_error(self) -> SenseMemError | None: ...


def _datetime_to_ns(value: datetime) -> int:
    delta = value.astimezone(UTC) - _UNIX_EPOCH
    return ((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000


def _optional_iso(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _batch_values(
    values: Sequence[object] | None,
    count: int,
    name: str,
) -> tuple[object, ...]:
    if values is None:
        return (None,) * count
    if isinstance(values, (str, bytes, Mapping)):
        raise ValidationError(f"{name} must contain one value per content")
    try:
        batch = tuple(values)
    except TypeError:
        raise ValidationError(f"{name} must contain one value per content") from None
    if len(batch) != count:
        raise ValidationError(f"{name} must contain one value per content")
    return batch


def _spatial_matches(scope: RetrievalScope, spatial: SpatialContext | None) -> bool:
    if scope.near is None or scope.radius_m is None:
        return True
    if spatial is None:
        return False
    if spatial.frame_id != scope.near.frame_id or spatial.anchor != scope.near.anchor:
        return False
    dx = spatial.x - scope.near.x
    dy = spatial.y - scope.near.y
    dz = spatial.z - scope.near.z
    return (dx * dx + dy * dy + dz * dz) <= (scope.radius_m * scope.radius_m)


_ASSET_EVIDENCE_CHARS: Mapping[Modality, int] = {
    Modality.IMAGE: 2_000,
    Modality.AUDIO: 4_000,
    Modality.VIDEO: 12_000,
}
_DEFAULT_ASSET_EVIDENCE_CHARS = 4_000


def _evidence_cost(hit: SearchHit) -> int:
    return len(hit.content) + sum(
        _DEFAULT_ASSET_EVIDENCE_CHARS
        if asset.modality is None
        else _ASSET_EVIDENCE_CHARS.get(asset.modality, _DEFAULT_ASSET_EVIDENCE_CHARS)
        for asset in hit.assets
    )


def _pack_evidence_budget(
    ranked: tuple[SearchHit, ...],
    *,
    limit: int,
    budget_chars: int | None,
) -> tuple[SearchHit, ...]:
    selected = list(ranked[:limit])
    if budget_chars is None or len(ranked) <= limit:
        return tuple(selected)
    spent = sum(_evidence_cost(hit) for hit in selected)
    for hit in ranked[limit:]:
        cost = _evidence_cost(hit)
        if spent + cost > budget_chars:
            continue
        selected.append(hit)
        spent += cost
    return tuple(selected)


def _clamp_unit(score: float) -> float:
    if not math.isfinite(score):
        return 0.0
    return max(0.0, min(1.0, score))


class MemoryBridge(Traced):
    """Unified Option 3-A bridge over EvidenceAxis, ClaimGraph, PluginRuntime, and UnifiedRecall."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        storage: Storage,
        backends: Backends,
        settings: ResolvedSettings,
        lifecycle: Lifecycle,
        evidence_axis: EvidenceAxis,
        claim_graph: ClaimGraph,
        plugin_runtime: PluginRuntime,
        salience: SalienceBudgetScheduler,
        unified_recall: UnifiedRecall,
        index: Index | None,
        latent_cause: ConsolidationIndex | None = None,
        run_plugin_on_span: Callable[[str, str, TriggerTier], PluginExecutionResult] | None = None,
        backfill_enabled: bool = True,
        unknown_answer: str = "I don't know based on the available memories.",
    ) -> None:
        super().__init__(tracer)
        self._store = storage.store
        self._write_lock = storage.write_lock
        self._backends = backends
        self._settings = settings
        self._lifecycle = lifecycle
        self._evidence_axis = evidence_axis
        self._claim_graph = claim_graph
        self._plugin_runtime = plugin_runtime
        self._salience = salience
        self._unified_recall = unified_recall
        self._index = index
        self._latent_cause = latent_cause
        self._run_plugin_on_span = run_plugin_on_span
        self._backfill_enabled = bool(backfill_enabled)
        self._unknown_answer = unknown_answer
        self._mono_lock = threading.Lock()
        self._next_mono_ns: int | None = None

    def _allocate_mono_window(self) -> tuple[int, int]:
        with self._mono_lock:
            now_mono = time.monotonic_ns()
            if self._next_mono_ns is None:
                with self._store._connections.read_transaction() as conn:
                    row = conn.execute(
                        "SELECT COALESCE(MAX(mono_end_ns), 0) AS max_end FROM event_spans WHERE stream_id = ?",
                        (_SDK_STREAM_ID,),
                    ).fetchone()
                max_end = 0 if row is None else int(row["max_end"])
                self._next_mono_ns = max(now_mono, max_end + 1_000_000)
            start = max(now_mono, self._next_mono_ns)
            self._next_mono_ns = start + 1_000_000
            return start, start + 500_000

    def _cas_path(self, blob_id: str) -> Path:
        return self._store.data_dir / f"evidence_blobs/{blob_id[:2]}/{blob_id}"

    def _materialize_atoms(
        self,
        atoms: Sequence[ContentAtom],
        lease: OperationLease,
        *,
        now_dt: datetime,
    ) -> tuple[PreparedContent, list[tuple[bytes, Modality, str, str | None]]]:
        text_parts: list[str] = []
        media_items: list[tuple[bytes, Modality, str, str | None]] = []
        stored_assets: list[StoredAsset] = []
        canonical_parts: list[tuple[ContentPartKind, str]] = []

        for atom in atoms:
            if isinstance(atom, str):
                cleaned = validated_text(atom, "content")
                self._lifecycle.reserve_payload(lease, len(cleaned.encode("utf-8")))
                text_parts.append(cleaned)
                canonical_parts.append(("text", cleaned))
                continue

            if isinstance(atom, Blob):
                data = atom.data
                modality, mime_type = media_hint(atom.name, atom.media_type)
                name = atom.name
            elif isinstance(atom, Path):
                if not atom.exists() or not atom.is_file():
                    raise ValidationError(f"media file does not exist: {atom}")
                data = atom.read_bytes()
                if not data:
                    raise ValidationError(f"media file must not be empty: {atom}")
                modality, mime_type = media_hint(atom.name, None)
                name = atom.name
            elif isinstance(atom, AssetRef):
                if atom.path is None or not atom.path.exists() or not atom.path.is_file():
                    raise ValidationError(f"asset reference has no readable path: {atom.id}")
                data = atom.path.read_bytes()
                if not data:
                    raise ValidationError(f"asset file must not be empty: {atom.id}")
                modality, mime_type = media_hint(atom.name, atom.media_type)
                name = atom.name
            else:
                raise ValidationError("unsupported content atom")

            self._lifecycle.reserve_payload(lease, len(data))
            sha = hashlib.sha256(data).hexdigest()
            asset = StoredAsset(
                asset_id=sha,
                modality=modality.value,
                mime_type=mime_type,
                size_bytes=len(data),
                sha256=sha,
                relative_path=f"assets/{sha[:2]}/{sha}",
                created_at=now_dt,
                name=name,
            )
            media_items.append((data, modality, mime_type, name))
            stored_assets.append(asset)
            canonical_parts.append(("asset", sha))

        joined_text = "\n\n".join(text_parts)
        prepared = PreparedContent(
            text=joined_text,
            assets=tuple(stored_assets),
            modality=memory_modality(stored_assets),
            canonical_parts=tuple(canonical_parts),
        )
        return prepared, media_items

    def _build_record_claim_payload(
        self,
        prepared: PreparedMemory,
        *,
        created_at: datetime,
        assets_meta: Sequence[Mapping[str, object]],
    ) -> dict[str, object]:
        spatial_obj: object = None
        if prepared.spatial_json is not None:
            spatial_obj = json.loads(prepared.spatial_json)
        return {
            "text": prepared.content.text,
            "metadata": json.loads(prepared.metadata_json),
            "memory_type": prepared.memory_type.value,
            "modality": prepared.content.modality.value,
            "created_at": datetime_text(created_at),
            "occurred_at": optional_datetime_text(prepared.occurred_at),
            "occurred_end": optional_datetime_text(prepared.occurred_end),
            "place_id": prepared.place_id,
            "valid_from": optional_datetime_text(prepared.valid_from),
            "valid_until": optional_datetime_text(prepared.valid_until),
            "confidence": prepared.confidence,
            "spatial": spatial_obj,
            "parts": [[kind, value] for kind, value in prepared.content.canonical_parts],
            "assets": list(assets_meta),
        }

    def _decode_claim_assets(self, raw_assets: object) -> tuple[AssetRef, ...]:
        if not isinstance(raw_assets, Sequence) or isinstance(raw_assets, str | bytes):
            return ()
        assets: list[AssetRef] = []
        for entry in raw_assets:
            if not isinstance(entry, Mapping):
                continue
            aid = str(entry.get("asset_id", ""))
            if not aid:
                continue
            raw_name = entry.get("name")
            assets.append(
                AssetRef(
                    id=aid,
                    modality=Modality(str(entry["modality"])),
                    media_type=str(entry["media_type"]),
                    size_bytes=int(cast(int, entry["size_bytes"])),
                    sha256=str(entry["sha256"]),
                    name=str(raw_name) if isinstance(raw_name, str) and raw_name else None,
                    path=self._cas_path(aid),
                )
            )
        return tuple(assets)

    @staticmethod
    def _decode_claim_parts(raw_parts: object) -> tuple[ContentPart, ...]:
        if not isinstance(raw_parts, Sequence) or isinstance(raw_parts, str | bytes):
            return ()
        parts: list[ContentPart] = []
        for pair in raw_parts:
            if isinstance(pair, Sequence) and len(pair) == 2:
                p_val = str(pair[1])
                if p_val:
                    parts.append(ContentPart(kind=cast(ContentPartKind, str(pair[0])), value=p_val))
        return tuple(parts)

    def _record_from_claim(
        self,
        claim: ClaimView,
        *,
        span: EventSpan | None = None,
        derived_views: tuple[DerivedView, ...] = (),
    ) -> MemoryRecord:
        if not isinstance(claim.object_value, Mapping):
            raise StorageError("stored memory_record claim payload is invalid")
        payload = claim.object_value
        raw_meta = payload.get("metadata")
        raw_place = payload.get("place_id")
        raw_conf = payload.get("confidence", 1.0)
        confidence = (
            float(raw_conf)
            if not isinstance(raw_conf, bool) and isinstance(raw_conf, int | float)
            else 1.0
        )
        raw_spatial = payload.get("spatial")
        spatial = (
            decode_spatial_context(json.dumps(json_ready_value(raw_spatial), ensure_ascii=False))
            if isinstance(raw_spatial, Mapping)
            else None
        )
        return MemoryRecord(
            id=claim.subject_id,
            content=str(payload.get("text", "")),
            created_at=_optional_iso(payload.get("created_at")) or datetime.now(UTC),
            occurred_at=_optional_iso(payload.get("occurred_at")),
            occurred_end=_optional_iso(payload.get("occurred_end")),
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
            assets=self._decode_claim_assets(payload.get("assets")),
            modality=Modality(str(payload.get("modality", "text"))),
            memory_type=MemoryCategory(str(payload.get("memory_type", "semantic"))),
            event_level=EventLevel.RAW,
            stream_id=_SDK_STREAM_ID if span is None else span.stream_id,
            retention_tier=RetentionTier.HOT if span is None else span.retention_tier,
            place_id=raw_place if isinstance(raw_place, str) and raw_place.strip() else None,
            parts=self._decode_claim_parts(payload.get("parts")),
            derived_views=derived_views,
            valid_from=_optional_iso(payload.get("valid_from")),
            valid_until=_optional_iso(payload.get("valid_until")),
            confidence=confidence,
            spatial=spatial,
        )

    def _derived_views_for_span(self, span_id: str) -> tuple[DerivedView, ...]:
        claims = self._claim_graph.query_claims(
            kind="derived_view", subject_id=span_id, status="active"
        )
        views: list[DerivedView] = []
        for claim in claims:
            if not isinstance(claim.object_value, Mapping):
                continue
            raw_text = claim.object_value.get("text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue
            raw_kind = str(claim.object_value.get("kind", "model_interpretation"))
            kind: DerivedViewKind = (
                cast(DerivedViewKind, raw_kind)
                if raw_kind in _DERIVED_VIEW_KINDS
                else "model_interpretation"
            )
            views.append(
                DerivedView(
                    kind=kind,
                    text=raw_text.strip(),
                    source=claim.plugin_id,
                )
            )
        return tuple(views)

    def _embed_and_index_batch(
        self,
        items: Sequence[tuple[PreparedMemory, tuple[AssetRef, ...], datetime]],
    ) -> None:
        embedder = self._backends.embedder
        if embedder is None or not items:
            return
        supported = self._backends.embedding_capabilities
        inputs: list[ModelInput] = []
        targets: list[tuple[PreparedMemory, datetime]] = []
        for prepared, asset_refs, created_at in items:
            text = prepared.content.text
            supported_assets = tuple(
                asset
                for asset in asset_refs
                if asset.modality is not None and asset.modality in supported
            )
            use_text = text if Modality.TEXT in supported else ""
            if not use_text.strip() and not supported_assets:
                continue
            inputs.append(ModelInput(text=use_text, assets=supported_assets))
            targets.append((prepared, created_at))
        if not inputs:
            return
        with self._model_trace(
            "embedding",
            "embeddings",
            model=self._backends.embedding_model,
            batch_size=len(inputs),
            modalities=supported,
        ):
            vectors = self._invoke_embed_runtime(inputs, task=EmbedTask.DOCUMENT)
        if len(vectors) != len(inputs):
            raise ModelError("embedding backend returned unexpected vector count", stage="embed")
        docs: list[IndexDocument] = []
        for (prepared, created_at), vec in zip(targets, vectors, strict=True):
            docs.append(
                IndexDocument(
                    embedding=StoredEmbedding(
                        embedding_id=embedding_row_id(prepared.memory_id, 0),
                        memory_id=prepared.memory_id,
                        values=tuple(float(v) for v in vec),
                        model_id=self._backends.embedding_model,
                        space_id=self._backends.space_id,
                        task=EmbedTask.DOCUMENT.value,
                        created_at=created_at,
                    ),
                    content=prepared.content.text,
                    metadata_json=prepared.metadata_json,
                    memory_type=prepared.memory_type.value,
                    occurred_at=prepared.occurred_at,
                    occurred_end=prepared.occurred_end,
                    place_id=prepared.place_id,
                )
            )
        with translate_storage_errors("store memory embeddings"):
            self._store.embeddings.upsert(docs)
        if self._index is not None:
            with translate_index_errors("index memory embeddings"):
                self._index.upsert(docs)
        self._stream_docs_to_latent_cause(docs)

    def _stream_docs_to_latent_cause(self, docs: Sequence[IndexDocument]) -> None:
        if self._latent_cause is None:
            return
        dim = self._latent_cause.dimension
        space_id = self._backends.space_id
        for doc in docs:
            emb = doc.embedding
            if emb.space_id != space_id or len(emb.values) != dim:
                continue
            if sum(v * v for v in emb.values) <= 1e-18:
                continue
            ts_ns = _datetime_to_ns(doc.occurred_at or emb.created_at)
            self._latent_cause.ingest(
                emb.embedding_id,
                emb.values,
                occurred_at_ns=ts_ns,
                upsert=True,
            )

    def _rebuild_latent_cause(self, docs: Sequence[IndexDocument]) -> None:
        if self._latent_cause is None:
            return
        dim = self._latent_cause.dimension
        space_id = self._backends.space_id
        items = [
            (
                doc.embedding.embedding_id,
                doc.embedding.values,
                _datetime_to_ns(doc.occurred_at or doc.embedding.created_at),
            )
            for doc in docs
            if doc.embedding.space_id == space_id
            and len(doc.embedding.values) == dim
            and sum(v * v for v in doc.embedding.values) > 1e-18
        ]
        self._latent_cause.rebuild(items)

    def _raise_plugin_model_error(
        self,
        plugin_id: str,
        res: PluginExecutionResult,
        *,
        stage: str,
        default_message: str,
    ) -> NoReturn:
        plugin = self._plugin_runtime.get_plugin(plugin_id)
        if isinstance(plugin, _ErrorCapturingPlugin):
            captured = plugin.pop_last_error()
            if captured is not None:
                raise captured
        reason = "timeout" if res.error_code == "timeout" else "model_failed"
        raise ModelError(default_message, reason=reason, stage=stage)

    def _invoke_embed_runtime(
        self, inputs: Sequence[ModelInput], *, task: EmbedTask
    ) -> tuple[tuple[float, ...], ...]:
        emb_plugins = self._plugin_runtime.plugins_by_role("embedding")
        if emb_plugins:
            manifest = emb_plugins[0]
            pid = manifest.plugin_id
            preferred: TriggerTier = "hot_path" if task is EmbedTask.QUERY else "seal_time"
            tier: TriggerTier = (
                preferred
                if preferred in manifest.trigger_tiers
                else next(iter(sorted(manifest.trigger_tiers)))
            )
            ok, out, res = self._plugin_runtime.invoke_embedding(
                pid,
                inputs,
                task=task.value,
                tier=tier,
            )
            if ok and out is not None:
                return out
            self._raise_plugin_model_error(
                pid, res, stage="embed", default_message="embedding plugin failed"
            )
        raise ModelError(
            "embedding plugin is not registered",
            reason="backend_not_configured",
            stage="embed",
        )

    def _trigger_seal_plugins(self, span_id: str, media_types: Sequence[str]) -> None:
        run_plugin = self._run_plugin_on_span
        if run_plugin is None:
            return
        media_set = frozenset(media_types)
        waves = self._plugin_runtime.execution_waves("seal_time", media_set, role="stream")
        executed_seal_ids: set[str] = set()
        for wave in waves:
            if len(wave) >= 2:
                run_wave_tasks(
                    wave,
                    lambda manifest: run_plugin(manifest.plugin_id, span_id, "seal_time"),
                )
            else:
                for manifest in wave:
                    run_plugin(manifest.plugin_id, span_id, "seal_time")
            executed_seal_ids.update(manifest.plugin_id for manifest in wave)
        if self._backfill_enabled:
            for manifest in self._plugin_runtime.plugins_for(
                "idle_backfill", media_set, role="stream"
            ):
                if manifest.plugin_id in executed_seal_ids:
                    continue
                self._salience.enqueue_backfill((span_id,), manifest.plugin_id, manifest.version)

    def add(
        self,
        content: ContentInput,
        *,
        occurred_at: datetime | None = None,
        occurred_end: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: ObservationContext | None = None,
        defer: bool = False,
    ) -> MemoryRecord:
        records = self.add_many(
            (content,),
            occurred_at=(occurred_at,),
            occurred_end=(occurred_end,),
            metadata=(metadata,),
            memory_type=memory_type,
            context=(context,),
            defer=defer,
        )
        return records[0]

    def _ingest_prepared_item(
        self,
        prepared: PreparedMemory,
        media_items: Sequence[tuple[bytes, Modality, str, str | None]],
        *,
        now_dt: datetime,
        now_ns: int,
    ) -> tuple[MemoryRecord, tuple[AssetRef, ...], list[str]]:
        memory_id = prepared.memory_id
        mono_start, mono_end = self._allocate_mono_window()
        frame_media_types: list[str] = []
        offset = 0
        if prepared.content.text:
            self._evidence_axis.ingest(
                StreamFrame(
                    stream_id=_SDK_STREAM_ID,
                    channel_id="memory.text",
                    mono_ns=mono_start + offset,
                    wall_utc_ns=now_ns,
                    media_type="text/plain",
                    payload=prepared.content.text.encode("utf-8"),
                )
            )
            frame_media_types.append("text/plain")
            offset += 1
        asset_refs: list[AssetRef] = []
        assets_meta: list[dict[str, object]] = []
        for idx, (data, modality, mime_type, name) in enumerate(media_items):
            self._evidence_axis.ingest(
                StreamFrame(
                    stream_id=_SDK_STREAM_ID,
                    channel_id=f"media.{modality.value}.{idx}",
                    mono_ns=mono_start + offset,
                    wall_utc_ns=now_ns,
                    media_type=mime_type,
                    payload=data,
                    metadata={"keyframe": True, "durable": True},
                )
            )
            frame_media_types.append(mime_type)
            offset += 1
            sha = hashlib.sha256(data).hexdigest()
            asset_refs.append(
                AssetRef(
                    id=sha,
                    modality=modality,
                    media_type=mime_type,
                    size_bytes=len(data),
                    sha256=sha,
                    name=name,
                    path=self._cas_path(sha),
                )
            )
            assets_meta.append(
                {
                    "asset_id": sha,
                    "modality": modality.value,
                    "media_type": mime_type,
                    "size_bytes": len(data),
                    "sha256": sha,
                    "name": name,
                }
            )
        existing_span = self._evidence_axis.get_span(memory_id)
        if existing_span is not None:
            span = existing_span
        else:
            span = self._evidence_axis.seal_span(
                _SDK_STREAM_ID,
                mono_start,
                mono_end,
                span_id=memory_id,
            )
        event_time_ns = (
            max(0, _datetime_to_ns(prepared.occurred_at))
            if prepared.occurred_at is not None
            else now_ns
        )
        valid_from_ns = (
            max(0, _datetime_to_ns(prepared.valid_from))
            if prepared.valid_from is not None
            else now_ns
        )
        valid_until_ns = (
            max(valid_from_ns, _datetime_to_ns(prepared.valid_until))
            if prepared.valid_until is not None
            else None
        )
        record_payload = self._build_record_claim_payload(
            prepared,
            created_at=now_dt,
            assets_meta=assets_meta,
        )
        refs = tuple(dict.fromkeys([memory_id, *span.blob_ids]))
        drafts: list[ClaimDraft] = [
            ClaimDraft(
                kind=_MEMORY_RECORD_KIND,
                subject_id=memory_id,
                predicate=_MEMORY_RECORD_PREDICATE,
                object_value=record_payload,
                confidence=prepared.confidence,
                evidence_refs=refs,
                event_time_ns=event_time_ns,
                valid_from_ns=valid_from_ns,
                valid_until_ns=valid_until_ns,
            )
        ]
        if prepared.place_id is not None:
            drafts.append(
                ClaimDraft(
                    kind="context_primitive",
                    subject_id=memory_id,
                    predicate="Place",
                    object_value={"place": prepared.place_id},
                    confidence=prepared.confidence,
                    evidence_refs=(memory_id,),
                    event_time_ns=event_time_ns,
                    valid_from_ns=valid_from_ns,
                    valid_until_ns=valid_until_ns,
                )
            )
        committed = self._claim_graph.append_claims(
            _SDK_MEMORY_PLUGIN_ID,
            _SDK_MEMORY_PLUGIN_VERSION,
            drafts,
            known_at_ns=now_ns,
        )
        # Discrete model-free richness buckets preserve deterministic equal-score tiebreaking
        # for text records while prioritizing media-bearing spans under tight retention budgets.
        initial_surprise = 0.25
        if media_items:
            initial_surprise = 0.50 if len(media_items) == 1 else 0.70
        self._salience.record_span_salience(memory_id, initial_surprise)
        if prepared.content.text.strip():
            l0_text = prepared.content.text
        elif frame_media_types:
            l0_text = f"[media:{','.join(sorted(set(frame_media_types)))}]"
        else:
            l0_text = ""
        if l0_text:
            self._unified_recall.record_l0_entry(
                memory_id,
                l0_text,
                score_hint=max(0.5, min(0.95, 0.5 + initial_surprise * 0.5)),
            )
        return (
            self._record_from_claim(committed[0], span=span),
            tuple(asset_refs),
            frame_media_types,
        )

    @staticmethod
    def _normalize_batch(contents: Sequence[ContentInput]) -> tuple[ContentInput, ...]:
        if isinstance(contents, (str, bytes, Path, Blob, AssetRef, Mapping)):
            raise ValidationError("contents must be a sequence of memory inputs")
        try:
            batch = (
                tuple(contents[: _MAX_BATCH_INPUTS + 1])
                if isinstance(contents, builtins.list | tuple)
                else tuple(contents)
            )
        except TypeError:
            raise ValidationError("contents must be a sequence of memory inputs") from None
        if len(batch) > _MAX_BATCH_INPUTS:
            raise ValidationError(f"contents must not exceed {_MAX_BATCH_INPUTS} memory inputs")
        return batch

    def _enqueue_deferred_backfill(self, span_id: str, media_types: frozenset[str]) -> None:
        if not self._backfill_enabled:
            return
        emb_plugins = self._plugin_runtime.plugins_by_role("embedding")
        if emb_plugins:
            self._salience.enqueue_backfill(
                (span_id,), emb_plugins[0].plugin_id, emb_plugins[0].version
            )
        for manifest in self._plugin_runtime.plugins_for(
            "idle_backfill", media_types, role="stream"
        ):
            self._salience.enqueue_backfill((span_id,), manifest.plugin_id, manifest.version)

    def backfill_span_embedding(self, span_id: str) -> bool:
        """Compute and index embeddings for a previously deferred span during idle backfill."""
        record = self._get_optional(span_id)
        if record is None:
            return False
        if self._store.embeddings.list_embedding_ids(span_id):
            return True
        if not self._plugin_runtime.plugins_by_role("embedding"):
            return False
        prepared = prepare_memory(
            PreparedContent(
                text=record.content,
                assets=(),
                modality=record.modality,
                canonical_parts=tuple((p.kind, p.value) for p in record.parts),
                derived_views=record.derived_views,
            ),
            occurred_at=record.occurred_at,
            occurred_end=record.occurred_end,
            metadata=record.metadata,
            memory_type=record.memory_type,
        )
        prepared_with_id = replace(prepared, memory_id=record.id)
        self._embed_and_index_batch(((prepared_with_id, record.assets, record.created_at),))
        return True

    def add_many(  # noqa: C901 - single transaction batch ingest with seal-before-embed
        self,
        contents: Sequence[ContentInput],
        *,
        occurred_at: Sequence[datetime | None] | None = None,
        occurred_end: Sequence[datetime | None] | None = None,
        metadata: Sequence[Mapping[str, object] | None] | None = None,
        memory_type: MemoryCategory = MemoryCategory.SEMANTIC,
        context: Sequence[ObservationContext | None] | None = None,
        defer: bool = False,
    ) -> tuple[MemoryRecord, ...]:
        with (
            self._trace("sensemem.add_many", kind="operation"),
            self._lifecycle.operation(model_work=not strict_bool(defer, "defer")) as lease,
        ):
            defer_flag = strict_bool(defer, "defer")
            normalized_type = validated_memory_type(memory_type)
            batch = self._normalize_batch(contents)
            if not batch:
                return ()
            occurrences = _batch_values(occurred_at, len(batch), "occurred_at")
            occurrence_ends = _batch_values(occurred_end, len(batch), "occurred_end")
            metadata_values = _batch_values(metadata, len(batch), "metadata")
            context_values = _batch_values(context, len(batch), "context")

            now_dt = datetime.now(UTC)
            now_ns = time.time_ns()
            results: builtins.list[MemoryRecord] = []
            to_embed: builtins.list[tuple[PreparedMemory, tuple[AssetRef, ...], datetime]] = []
            seen_embed_ids: set[str] = set()
            plugins_to_run: builtins.list[tuple[str, builtins.list[str]]] = []

            for raw_content, raw_occ, raw_occ_end, raw_meta, raw_ctx in zip(
                batch,
                occurrences,
                occurrence_ends,
                metadata_values,
                context_values,
                strict=True,
            ):
                atoms = content_atoms(raw_content)
                prepared_content, media_items = self._materialize_atoms(atoms, lease, now_dt=now_dt)
                prepared = prepare_memory(
                    prepared_content,
                    occurred_at=cast(datetime | None, raw_occ),
                    occurred_end=cast(datetime | None, raw_occ_end),
                    metadata=cast(Mapping[str, object] | None, raw_meta),
                    memory_type=normalized_type,
                    context=cast(ObservationContext | None, raw_ctx),
                )
                with translate_storage_errors("store memory"):
                    existing = self._get_optional(prepared.memory_id)
                    if existing is not None:
                        if (
                            not defer_flag
                            and prepared.memory_id not in seen_embed_ids
                            and not self._store.embeddings.list_embedding_ids(prepared.memory_id)
                        ):
                            seen_embed_ids.add(prepared.memory_id)
                            to_embed.append((prepared, existing.assets, existing.created_at))
                        results.append(existing)
                        continue
                    rec, asset_refs, frame_media_types = self._ingest_prepared_item(
                        prepared,
                        media_items,
                        now_dt=now_dt,
                        now_ns=now_ns,
                    )
                if not defer_flag and prepared.memory_id not in seen_embed_ids:
                    seen_embed_ids.add(prepared.memory_id)
                    to_embed.append((prepared, asset_refs, now_dt))
                    plugins_to_run.append((prepared.memory_id, frame_media_types))
                elif defer_flag:
                    self._enqueue_deferred_backfill(
                        prepared.memory_id, frozenset(frame_media_types)
                    )
                results.append(rec)

            for span_id, media_types in plugins_to_run:
                self._trigger_seal_plugins(span_id, media_types)
            if to_embed:
                # Re-attach any seal-time derived views so media-only dumps on text-only
                # embedders become retrievable instead of unindexed black holes.
                enriched_to_embed: builtins.list[
                    tuple[PreparedMemory, tuple[AssetRef, ...], datetime]
                ] = []
                for prep, assets, created in to_embed:
                    dviews = self._derived_views_for_span(prep.memory_id)
                    if dviews and not prep.content.text.strip():
                        dv_text = "\n".join(dv.text for dv in dviews if dv.text.strip())
                        prep = replace(
                            prep,
                            content=replace(prep.content, text=dv_text, derived_views=dviews),
                        )
                    elif dviews:
                        prep = replace(prep, content=replace(prep.content, derived_views=dviews))
                    enriched_to_embed.append((prep, assets, created))
                self._embed_and_index_batch(enriched_to_embed)
            if not plugins_to_run:
                return tuple(results)
            return tuple(
                replace(rec, derived_views=dviews)
                if (dviews := self._derived_views_for_span(rec.id))
                else rec
                for rec in results
            )

    def _get_optional(self, memory_id: str) -> MemoryRecord | None:
        claims = self._claim_graph.query_claims(
            kind=_MEMORY_RECORD_KIND,
            subject_id=memory_id,
            plugin_id=_SDK_MEMORY_PLUGIN_ID,
            status="active",
        )
        if not claims:
            return None
        span = self._evidence_axis.get_span(memory_id)
        if span is None:
            return None
        return self._record_from_claim(
            claims[0],
            span=span,
            derived_views=self._derived_views_for_span(memory_id),
        )

    def get(self, memory_id: str) -> MemoryRecord:
        with self._trace("sensemem.get", kind="operation"), self._lifecycle.operation():
            normalized_id = validated_identifier(memory_id, "memory_id")
            with translate_storage_errors("read memory"):
                record = self._get_optional(normalized_id)
            if record is None:
                raise MemoryNotFoundError(f"memory does not exist: {normalized_id}")
            return record

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        with (
            self._trace("sensemem.read_asset", kind="operation"),
            self._lifecycle.operation() as lease,
        ):
            normalized_memory = validated_identifier(memory_id, "memory_id")
            normalized_asset = validated_identifier(asset_id, "asset_id")
            record = self._get_optional(normalized_memory)
            if record is None:
                raise MemoryNotFoundError(f"memory does not exist: {normalized_memory}")
            asset = next((item for item in record.assets if item.id == normalized_asset), None)
            if asset is None or asset.media_type is None or asset.sha256 is None:
                raise ValidationError("asset does not belong to this memory", subject="asset_id")
            if asset.size_bytes is not None:
                self._lifecycle.reserve_payload(lease, asset.size_bytes)
            with translate_storage_errors("read source media"):
                data = self._store.evidence_axis.read_blob_bytes(normalized_asset)
            if hashlib.sha256(data).hexdigest() != asset.sha256:
                raise StorageError(
                    "source media failed integrity verification", reason="asset_changed"
                )
            return Blob(data, asset.media_type, asset.name)

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        with (
            self._trace("sensemem.list", kind="operation"),
            self._lifecycle.operation(),
            translate_storage_errors("list memories"),
        ):
            validate_limit(limit, maximum=100)
            after = None if cursor is None else self._decode_cursor(cursor)
            claims = self._claim_graph.query_claims(
                kind=_MEMORY_RECORD_KIND,
                plugin_id=_SDK_MEMORY_PLUGIN_ID,
                status="active",
            )
            items_with_keys: list[tuple[datetime, str, MemoryRecord]] = []
            for claim in claims:
                span = self._evidence_axis.get_span(claim.subject_id)
                if span is None:
                    continue
                rec = self._record_from_claim(
                    claim,
                    span=span,
                    derived_views=self._derived_views_for_span(claim.subject_id),
                )
                items_with_keys.append((rec.created_at, rec.id, rec))
            items_with_keys.sort(key=lambda item: (item[0], item[1]), reverse=True)
            if after is not None:
                items_with_keys = [item for item in items_with_keys if (item[0], item[1]) < after]
            has_next = len(items_with_keys) > limit
            visible = [item[2] for item in items_with_keys[:limit]]
            next_cursor = self._encode_cursor(visible[-1]) if has_next else None
            return Page(items=tuple(visible), next_cursor=next_cursor)

    @staticmethod
    def _encode_cursor(record: MemoryRecord) -> str:
        return encode_page_cursor(record.created_at, record.id)

    @staticmethod
    def _decode_cursor(cursor: str) -> tuple[datetime, str]:
        from sensemem.kernel.validation import decode_cursor

        return decode_cursor(cursor)

    def delete(self, memory_id: str) -> bool:
        with self._trace("sensemem.delete", kind="operation"), self._lifecycle.operation():
            normalized_id = validated_identifier(memory_id, "memory_id")
            with translate_storage_errors("delete memory"):
                live_claims: dict[str, ClaimView] = {}
                for status in ("active", "contested", "pending_confirmation"):
                    for claim in self._claim_graph.query_claims(
                        subject_id=normalized_id, status=status
                    ):
                        live_claims[claim.claim_id] = claim
                    for claim in self._claim_graph.query_claims(
                        span_id=normalized_id, status=status
                    ):
                        live_claims[claim.claim_id] = claim
                active_claims = tuple(live_claims.values())
                emb_ids = self._store.embeddings.list_embedding_ids(normalized_id)
                if not active_claims and not emb_ids:
                    return False
                if active_claims:
                    self._claim_graph.retire_claims(
                        [c.claim_id for c in active_claims], reason="memory_deleted"
                    )
                deleted_emb_ids = self._store.embeddings.delete_for_span(normalized_id)
            if self._index is not None:
                zvec_ids = tuple(dict.fromkeys([normalized_id, *deleted_emb_ids]))
                with translate_index_errors("delete memory embeddings"):
                    self._index.delete(zvec_ids)
            if self._latent_cause is not None and deleted_emb_ids:
                self._latent_cause.remove(deleted_emb_ids)
            self._unified_recall.evict_l0_entry(normalized_id)
            self._salience.purge_span(normalized_id)
            return True

    def _prepare_query_input(
        self, query: ContentInput, lease: OperationLease
    ) -> tuple[str, tuple[AssetRef, ...]]:
        atoms = content_atoms(query, name="query")
        text_parts: list[str] = []
        assets: list[AssetRef] = []
        for atom in atoms:
            if isinstance(atom, str):
                cleaned = validated_text(atom, "query")
                self._lifecycle.reserve_payload(lease, len(cleaned.encode("utf-8")))
                text_parts.append(cleaned)
                continue
            if isinstance(atom, AssetRef) and atom.is_resolved:
                assets.append(atom)
                continue
            if isinstance(atom, Path):
                if not atom.exists() or not atom.is_file():
                    raise ValidationError(f"query media file does not exist: {atom}")
                resolved_path = atom.resolve()
                data = resolved_path.read_bytes()
                modality, mime_type = media_hint(atom.name, None)
                sha = hashlib.sha256(data).hexdigest()
                self._lifecycle.reserve_payload(lease, len(data))
                assets.append(
                    AssetRef(
                        id=sha,
                        modality=modality,
                        media_type=mime_type,
                        size_bytes=len(data),
                        sha256=sha,
                        name=atom.name,
                        path=resolved_path,
                    )
                )
                continue
            if isinstance(atom, Blob):
                data = atom.data
                modality, mime_type = media_hint(atom.name, atom.media_type)
                sha = hashlib.sha256(data).hexdigest()
                self._lifecycle.reserve_payload(lease, len(data))
                query_dir = self._store.data_dir / ".query_tmp"
                query_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                ext = Path(atom.name).suffix if atom.name else ""
                tmp_path = query_dir / f"{sha}{ext}"
                if not tmp_path.exists():
                    fd = os.open(
                        tmp_path,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                    )
                    try:
                        os.write(fd, data)
                    finally:
                        os.close(fd)
                assets.append(
                    AssetRef(
                        id=sha,
                        modality=modality,
                        media_type=mime_type,
                        size_bytes=len(data),
                        sha256=sha,
                        name=atom.name,
                        path=tmp_path,
                    )
                )
                continue
            raise ValidationError("query media AssetRef must be resolved")
        return "\n\n".join(text_parts), tuple(assets)

    def _embed_query_input(
        self, query_text: str, query_assets: tuple[AssetRef, ...]
    ) -> tuple[float, ...] | None:
        embedder = self._backends.embedder
        if embedder is None:
            return None
        supported = self._backends.embedding_capabilities
        supported_assets = tuple(
            asset
            for asset in query_assets
            if asset.modality is not None and asset.modality in supported
        )
        use_text = query_text if Modality.TEXT in supported else ""
        if not use_text.strip() and not supported_assets:
            return None
        with self._model_trace(
            "embedding",
            "embeddings",
            model=self._backends.embedding_model,
            batch_size=1,
            modalities=supported,
        ):
            vectors = self._invoke_embed_runtime(
                (ModelInput(text=use_text, assets=supported_assets),),
                task=EmbedTask.QUERY,
            )
        if not vectors or not vectors[0]:
            return None
        return tuple(float(v) for v in vectors[0])

    def _hit_from_recall(
        self,
        recall_hit: RecallHit,
        record: MemoryRecord | None,
        normalized_score: float,
    ) -> SearchHit | None:
        if record is not None:
            return SearchHit(
                id=record.id,
                content=record.content,
                score=normalized_score,
                created_at=record.created_at,
                occurred_at=record.occurred_at,
                occurred_end=record.occurred_end,
                metadata=record.metadata,
                assets=record.assets,
                modality=record.modality,
                memory_type=record.memory_type,
                event_level=record.event_level,
                stream_id=record.stream_id,
                source_event_ids=record.source_event_ids,
                retention_tier=record.retention_tier,
                place_id=record.place_id,
                parts=record.parts,
                derived_views=record.derived_views,
                is_live=False,
            )
        span = self._evidence_axis.get_span(recall_hit.span_id)
        span_assets = self._resolve_span_assets(span) if span is not None else ()
        text = recall_hit.summary.strip()
        if not text and not span_assets:
            return None
        created = (
            _UNIX_EPOCH + timedelta(microseconds=span.wall_start_ns // 1_000)
            if span is not None
            else datetime.now(UTC)
        )
        occurred_at = created if span is not None else None
        occurred_end = None
        if span is not None:
            end_dt = _UNIX_EPOCH + timedelta(microseconds=span.wall_end_ns // 1_000)
            if end_dt > created:
                occurred_end = end_dt
        return SearchHit(
            id=recall_hit.span_id,
            content=text,
            score=normalized_score,
            created_at=created,
            occurred_at=occurred_at,
            occurred_end=occurred_end,
            assets=span_assets,
            modality=span_assets[0].modality
            if span_assets and span_assets[0].modality
            else Modality.TEXT,
            memory_type=MemoryCategory.EPISODIC,
            stream_id=None if span is None else span.stream_id,
            retention_tier=RetentionTier.HOT if span is None else span.retention_tier,
            derived_views=self._derived_views_for_span(recall_hit.span_id),
            is_live=False,
        )

    def _resolve_span_assets(self, span: EventSpan) -> tuple[AssetRef, ...]:
        if not span.blob_ids:
            return ()
        resolved: list[AssetRef] = []
        links = self._store.evidence_axis.load_span_blobs(span.span_id)
        media_by_id = {link.blob_id: link.media_type for link in links}
        for blob_id in span.blob_ids:
            path = self._store.evidence_axis.blob_path(blob_id)
            if path is None or not path.is_file():
                continue
            media_type = media_by_id.get(blob_id, "application/octet-stream")
            top = media_type.split("/", 1)[0]
            try:
                modality = Modality(top)
            except ValueError:
                modality = Modality.OMNI
            if modality is Modality.TEXT:
                continue
            size_bytes = path.stat().st_size
            if size_bytes <= 0:
                continue
            resolved.append(
                AssetRef(
                    id=blob_id,
                    modality=modality,
                    media_type=media_type,
                    size_bytes=size_bytes,
                    sha256=blob_id,
                    path=path,
                )
            )
        return tuple(resolved)

    def search(
        self,
        query: ContentInput,
        *,
        limit: int = 10,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        scope: RetrievalScope | None = None,
        explain: bool = False,
        deadline_ms: float | None = None,
        max_tier: Literal["L0", "L1", "L2", "L3"] = "L2",
    ) -> SearchResult:
        with (
            self._trace("sensemem.search", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
        ):
            validate_limit(limit, maximum=100)
            norm_type = optional_memory_type(memory_type)
            resolved_reference_at(reference_at)
            occ_from, occ_until = search_occurrence_range(occurred_from, occurred_until)
            norm_scope = validated_retrieval_scope(scope)
            explain_flag = strict_bool(explain, "explain")

            query_text, query_assets = self._prepare_query_input(query, lease)
            return self._search_prepared(
                query_text=query_text,
                query_assets=query_assets,
                limit=limit,
                norm_type=norm_type,
                occ_from=occ_from,
                occ_until=occ_until,
                norm_scope=norm_scope,
                explain_flag=explain_flag,
                deadline_ms=deadline_ms,
                max_tier=max_tier,
            )

    def _span_matches_filters(
        self,
        span_id: str,
        matched_axes: tuple[str, ...],
        *,
        norm_type: MemoryCategory | None,
        occ_from: datetime | None,
        occ_until: datetime | None,
        norm_scope: RetrievalScope | None,
    ) -> bool:
        if norm_type is not None and norm_type is not MemoryCategory.EPISODIC:
            return False
        if norm_scope is not None:
            if norm_scope.near is not None and norm_scope.radius_m is not None:
                return False
            if norm_scope.identity_id is not None and "entity" not in matched_axes:
                return False
            if norm_scope.place_id is not None and "spatiotemporal" not in matched_axes:
                return False
        if occ_from is not None or occ_until is not None:
            span = self._evidence_axis.get_span(span_id)
            if span is None:
                return False
            span_start = _UNIX_EPOCH + timedelta(microseconds=span.wall_start_ns // 1_000)
            span_end = _UNIX_EPOCH + timedelta(microseconds=span.wall_end_ns // 1_000)
            return occurrence_overlaps(span_start, span_end, occ_from, occ_until)
        return True

    @staticmethod
    def _scope_matches_record(
        rec: MemoryRecord,
        matched_axes: tuple[str, ...],
        norm_scope: RetrievalScope,
    ) -> bool:
        if norm_scope.place_id is not None and rec.place_id != norm_scope.place_id:
            return False
        if norm_scope.identity_id is not None and "entity" not in matched_axes:
            return False
        if not _spatial_matches(norm_scope, rec.spatial):
            return False
        if norm_scope.valid_at is not None:
            if rec.valid_from is not None and norm_scope.valid_at < rec.valid_from:
                return False
            if rec.valid_until is not None and norm_scope.valid_at >= rec.valid_until:
                return False
        return not (norm_scope.known_at is not None and rec.created_at > norm_scope.known_at)

    def _record_matches_filters(
        self,
        span_id: str,
        matched_axes: tuple[str, ...],
        rec: MemoryRecord | None,
        *,
        norm_type: MemoryCategory | None,
        occ_from: datetime | None,
        occ_until: datetime | None,
        norm_scope: RetrievalScope | None,
    ) -> bool:
        if rec is None:
            return self._span_matches_filters(
                span_id,
                matched_axes,
                norm_type=norm_type,
                occ_from=occ_from,
                occ_until=occ_until,
                norm_scope=norm_scope,
            )
        if norm_type is not None and rec.memory_type is not norm_type:
            return False
        if not occurrence_overlaps(rec.occurred_at, rec.occurred_end, occ_from, occ_until):
            return False
        return norm_scope is None or self._scope_matches_record(rec, matched_axes, norm_scope)

    def _resolve_search_embedding(
        self,
        query_text: str,
        query_assets: tuple[AssetRef, ...],
        *,
        mode: RetrievalMode,
        max_tier: Literal["L0", "L1", "L2", "L3"],
        precomputed: tuple[float, ...] | None,
    ) -> tuple[float, ...] | None:
        if mode is RetrievalMode.LEXICAL or max_tier == "L0":
            return None
        if precomputed is not None:
            return precomputed
        return self._embed_query_input(query_text, query_assets)

    def _resolve_record_summaries(
        self,
        span_ids: Sequence[str],
    ) -> Mapping[str, str]:
        claims = self._claim_graph.query_claims_for_subjects(
            span_ids,
            kind=_MEMORY_RECORD_KIND,
            plugin_id=_SDK_MEMORY_PLUGIN_ID,
            status="active",
        )
        summaries: dict[str, str] = {}
        for claim in claims:
            if claim.subject_id in summaries:
                continue
            if not isinstance(claim.object_value, Mapping):
                raise StorageError("stored memory_record claim payload is invalid")
            summaries[claim.subject_id] = str(claim.object_value.get("text", ""))
        return summaries

    def _search_prepared(
        self,
        *,
        query_text: str,
        query_assets: tuple[AssetRef, ...],
        limit: int,
        norm_type: MemoryCategory | None,
        occ_from: datetime | None,
        occ_until: datetime | None,
        norm_scope: RetrievalScope | None,
        explain_flag: bool,
        ranked_limit: int | None = None,
        precomputed_query_embedding: tuple[float, ...] | None = None,
        deadline_ms: float | None = None,
        max_tier: Literal["L0", "L1", "L2", "L3"] = "L2",
    ) -> SearchResult:
        mode = self._settings.retrieval_mode
        query_embedding = self._resolve_search_embedding(
            query_text,
            query_assets,
            mode=mode,
            max_tier=max_tier,
            precomputed=precomputed_query_embedding,
        )
        place_filter = None if norm_scope is None else norm_scope.place_id
        identity_filter = (
            frozenset({norm_scope.identity_id})
            if norm_scope is not None and norm_scope.identity_id is not None
            else frozenset()
        )
        if (
            not query_text.strip()
            and query_embedding is None
            and place_filter is None
            and not identity_filter
        ):
            raise ModelError(
                "configured embedding model does not support the query modalities",
                reason="unsupported_modality",
                stage="embed",
            )
        output_limit = limit if ranked_limit is None else max(limit, ranked_limit)
        recall_limit = (
            max(output_limit * 4, 100) if ranked_limit is not None else max(limit * 4, 40)
        )
        assoc_query = AssociativeQuery(
            text=query_text,
            embedding=query_embedding,
            place=place_filter,
            entity_ids=identity_filter,
            limit=recall_limit,
            deadline_ms=deadline_ms,
            max_tier=max_tier,
        )
        record_cache: dict[str, MemoryRecord | None] = {}

        def _get_cached(span_id: str) -> MemoryRecord | None:
            if span_id not in record_cache:
                record_cache[span_id] = self._get_optional(span_id)
            return record_cache[span_id]

        def _candidate_filter(hit: RecallHit) -> bool:
            return self._record_matches_filters(
                hit.span_id,
                hit.matched_axes,
                _get_cached(hit.span_id),
                norm_type=norm_type,
                occ_from=occ_from,
                occ_until=occ_until,
                norm_scope=norm_scope,
            )

        has_record_filters = any(
            value is not None for value in (norm_type, occ_from, occ_until, norm_scope)
        )

        rerank_span = (
            (
                lambda batch_size: self._model_trace(
                    "reranking",
                    "reranks",
                    model=self._backends.capabilities.reranking_model,
                    batch_size=batch_size,
                    modalities=frozenset({Modality.TEXT}),
                )
            )
            if self._backends.reranker is not None
            and Modality.TEXT in self._backends.reranking_capabilities
            else None
        )
        recall_hits = self._unified_recall.search(
            assoc_query,
            query_embedding=query_embedding,
            candidate_filter=_candidate_filter if has_record_filters else None,
            summary_resolver=self._resolve_record_summaries,
            raise_reranker_errors=deadline_ms is None,
            rerank_span_factory=rerank_span,
            retrieval_mode=mode,
            minimum_relevance=self._settings.minimum_relevance,
        )
        for rhit in recall_hits:
            if "l3" in rhit.matched_axes:
                record_cache[rhit.span_id] = self._get_optional(rhit.span_id)
        return self._finalize_search_result(
            recall_hits,
            get_cached=_get_cached,
            output_limit=output_limit,
            recall_limit=recall_limit,
            explain_flag=explain_flag,
        )

    def _finalize_search_result(
        self,
        recall_hits: Sequence[RecallHit],
        *,
        get_cached: Callable[[str], MemoryRecord | None],
        output_limit: int,
        recall_limit: int,
        explain_flag: bool,
    ) -> SearchResult:
        candidates = [
            (rhit, rec)
            for rhit in recall_hits
            if (rec := get_cached(rhit.span_id)) is not None
            or rhit.summary.strip()
            or (
                (sp := self._evidence_axis.get_span(rhit.span_id)) is not None and bool(sp.blob_ids)
            )
        ]
        max_score = max((rhit.score for rhit, _ in candidates), default=0.0)
        divisor = max_score if max_score > 1.0 else 1.0
        hits: list[SearchHit] = []
        trace_rows: list[RetrievalCandidateTrace] = []
        for rank_idx, (rhit, rec) in enumerate(candidates[:output_limit], start=1):
            norm_score = _clamp_unit(rhit.score / divisor if divisor > 0.0 else rhit.score)
            search_hit = self._hit_from_recall(rhit, rec, norm_score)
            if search_hit is None:
                continue
            hits.append(search_hit)
            if explain_flag:
                trace_rows.append(
                    RetrievalCandidateTrace(
                        memory_id=search_hit.id,
                        index_ids=(rhit.span_id,),
                        final_score=norm_score,
                        rank=rank_idx,
                    )
                )
        trace = (
            RetrievalTrace(
                candidates=tuple(trace_rows),
                candidate_limit=recall_limit,
                exhaustive=False,
                ambiguous=False,
            )
            if explain_flag
            else None
        )
        return SearchResult(hits=tuple(hits), trace=trace)

    def ask(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
        writeback: bool | None = None,
        progressive_zoom: ProgressiveZoomMode | None = None,
        max_tier: Literal["L0", "L1", "L2", "L3"] = "L2",
        deadline_ms: float | None = None,
    ) -> AnswerResult:
        stream = self.ask_stream(
            question,
            limit=limit,
            memory_type=memory_type,
            reference_at=reference_at,
            scope=scope,
            answer_policy=answer_policy,
            writeback=writeback,
            progressive_zoom=progressive_zoom,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
        )
        while True:
            try:
                next(stream)
            except StopIteration as complete:
                assert isinstance(complete.value, AnswerResult)
                return complete.value

    def _redact_search_hits_for_remote(self, hits: tuple[SearchHit, ...]) -> tuple[SearchHit, ...]:
        redacted: list[SearchHit] = []
        for hit in hits:
            has_bio_claims, aliases = _collect_span_biometric_context(self._claim_graph, hit.id)
            clean_meta = redact_biometric_mapping(hit.metadata, aliases) if hit.metadata else {}
            clean_views: list[DerivedView] = []
            for view in hit.derived_views:
                if view.kind in _BIOMETRIC_VIEW_KINDS:
                    continue
                view_text = redact_biometric_text(view.text, aliases)
                if view_text:
                    clean_views.append(replace(view, text=view_text))
            clean_content = redact_biometric_text(hit.content, aliases) if hit.content else ""
            if not clean_content and not hit.assets and (has_bio_claims or hit.content):
                clean_content = REDACTED_PERSON
            clean_parts = tuple(
                replace(
                    part,
                    value=redact_biometric_text(part.value, aliases) or REDACTED_PERSON,
                )
                if part.kind != "asset"
                else part
                for part in hit.parts
                if not (has_bio_claims and part.kind == "asset")
            )
            redacted.append(
                replace(
                    hit,
                    content=clean_content,
                    metadata=clean_meta,
                    parts=clean_parts,
                    derived_views=tuple(clean_views),
                    assets=() if has_bio_claims else hit.assets,
                )
            )
        return tuple(redacted)

    def _finalize_stream_breaker(
        self,
        stream: Generator[str, None, AnswerResult] | None,
        *,
        plugin_id: str,
        start_ns: float,
        completed: bool,
        failed: bool,
        timed_out: bool,
    ) -> None:
        if completed or failed:
            self._plugin_runtime.finish_generation_stream(
                plugin_id, start_ns=start_ns, ok=completed, timed_out=timed_out
            )
        else:
            self._plugin_runtime.finish_generation_stream(
                plugin_id, start_ns=start_ns, ok=False, timed_out=False, aborted=True
            )
        if not completed and stream is not None:
            stream.close()

    def _stream_answer_with_breaker(
        self,
        routed: StreamingGenerationBackend,
        *,
        q_input: ModelInput,
        hits: tuple[SearchHit, ...],
        answer_policy: AnswerPolicy,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        gen_plugins = self._plugin_runtime.plugins_by_role("generation")
        plugin_id = gen_plugins[0].plugin_id if gen_plugins else _GENERATION_PLUGIN_ID
        allowed, _status, start_ns = self._plugin_runtime.check_generation_stream(plugin_id)
        if not allowed:
            raise ModelError(
                "generation circuit open",
                reason="model_failed",
                stage="generate",
            )
        stream: Generator[str, None, AnswerResult] | None = None
        completed = False
        failed = False
        timed_out = False
        try:
            stream = routed.stream_answer(q_input, hits, answer_policy=answer_policy)
            while True:
                try:
                    delta = next(stream)
                    if delta:
                        yield AnswerChunk(text=delta)
                except StopIteration as complete:
                    completed = True
                    return cast(AnswerResult, complete.value)
        except SenseMemError as err:
            failed = True
            timed_out = err.reason == "timeout"
            raise
        except TimeoutError:
            failed = True
            timed_out = True
            raise
        except Exception:
            failed = True
            raise
        finally:
            self._finalize_stream_breaker(
                stream,
                plugin_id=plugin_id,
                start_ns=start_ns,
                completed=completed,
                failed=failed,
                timed_out=timed_out,
            )

    def _coerce_plugin_answer_result(
        self, out: object, hits: tuple[SearchHit, ...]
    ) -> AnswerResult:
        if isinstance(out, AnswerResult):
            return out
        if isinstance(out, str):
            ans = out.strip()
            return AnswerResult(
                answer=ans or self._unknown_answer,
                hits=hits if ans else (),
                abstained=not bool(ans),
                abstention_reason=None if ans else AbstentionReason.INSUFFICIENT_EVIDENCE,
            )
        raw_ans = getattr(out, "answer", str(out))
        ans = raw_ans.strip() if isinstance(raw_ans, str) else str(raw_ans).strip()
        abstained = bool(getattr(out, "abstained", not bool(ans)))
        return AnswerResult(
            answer=ans or self._unknown_answer,
            hits=hits if not abstained else (),
            abstained=abstained,
            abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE if abstained else None,
        )

    def _run_answer_generation(
        self,
        *,
        q_input: ModelInput,
        hits: tuple[SearchHit, ...],
        answer_policy: AnswerPolicy,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        _record_generation_inputs(hits)
        gen_plugins = self._plugin_runtime.plugins_by_role("generation")
        if not gen_plugins:
            raise ModelError(
                "generation plugin is not registered",
                reason="backend_not_configured",
                stage="generate",
            )
        answerer = self._backends.answerer
        if answerer is not None and gen_plugins[0].plugin_id == _GENERATION_PLUGIN_ID:
            routed = (
                answerer.select(q_input, hits)
                if isinstance(answerer, GenerationRoutingBackend)
                else answerer
            )
            supported = routed.generation_capabilities
            if supported and not q_input.assets:
                adapted_hits: list[SearchHit] = []
                for hit in hits:
                    has_text_evidence = bool(hit.content.strip()) or any(
                        view.text.strip() for view in hit.derived_views
                    )
                    if (
                        has_text_evidence
                        and hit.assets
                        and any(asset.modality not in supported for asset in hit.assets)
                    ):
                        kept = tuple(asset for asset in hit.assets if asset.modality in supported)
                        kept_kinds = {
                            asset.modality for asset in kept if asset.modality is not None
                        }
                        new_modality = (
                            Modality.TEXT
                            if not kept_kinds
                            else next(iter(kept_kinds))
                            if len(kept_kinds) == 1
                            else Modality.OMNI
                        )
                        kept_ids = {asset.id for asset in kept}
                        new_parts = tuple(
                            part
                            for part in hit.parts
                            if part.kind != "asset" or part.value in kept_ids
                        )
                        adapted_hits.append(
                            replace(hit, assets=kept, modality=new_modality, parts=new_parts)
                        )
                    else:
                        adapted_hits.append(hit)
                hits = tuple(adapted_hits)
            if isinstance(routed, StreamingGenerationBackend):
                return (
                    yield from self._stream_answer_with_breaker(
                        routed, q_input=q_input, hits=hits, answer_policy=answer_policy
                    )
                )
        manifest = gen_plugins[0]
        pid = manifest.plugin_id
        tier: TriggerTier = (
            "lazy_read_time"
            if "lazy_read_time" in manifest.trigger_tiers
            else next(iter(sorted(manifest.trigger_tiers)))
        )
        ok, out, res = self._plugin_runtime.invoke_generation(
            pid,
            q_input,
            hits,
            answer_policy=answer_policy,
            tier=tier,
        )
        if not ok:
            self._raise_plugin_model_error(
                pid, res, stage="generate", default_message="generation plugin failed"
            )
        coerced = self._coerce_plugin_answer_result(out, hits)
        if coerced.answer:
            yield AnswerChunk(text=coerced.answer)
        return coerced

    def _zoom_span_waves(
        self,
        run_plugin: Callable[[str, str, TriggerTier], PluginExecutionResult],
        span_id: str,
    ) -> bool:
        span = self._evidence_axis.get_span(span_id)
        if span is None:
            return False
        slices = self._evidence_axis.load_window(
            span.stream_id, span.mono_start_ns, span.mono_end_ns
        )
        media_types = frozenset(sl.media_type for sl in slices.values())
        span_waves = self._plugin_runtime.execution_waves(
            "lazy_read_time", media_types, role="stream"
        )
        ran = False

        def _run_one(manifest: PluginManifest) -> PluginExecutionResult:
            return run_plugin(manifest.plugin_id, span_id, "lazy_read_time")

        for wave in span_waves:
            if len(wave) >= 2:
                results = run_wave_tasks(wave, _run_one)
            else:
                results = tuple(_run_one(manifest) for manifest in wave)
            if any(
                res.ok and res.output is not None and not res.output.is_empty for res in results
            ):
                ran = True
        self._salience.record_access(span_id)
        return ran

    def _has_pending_lazy_only_plugin(
        self,
        span: EventSpan,
        lazy_only: Sequence[PluginManifest],
    ) -> bool:
        slices = self._evidence_axis.load_window(
            span.stream_id, span.mono_start_ns, span.mono_end_ns
        )
        media_types = tuple(sl.media_type for sl in slices.values())
        matching_ids = {
            m.plugin_id
            for m in lazy_only
            if not media_types or any(m.accepts_media_type(mt) for mt in media_types)
        }
        if not matching_ids:
            return False
        existing = self._claim_graph.query_claims(subject_id=span.span_id, status="active")
        seen_plugins = {c.plugin_id for c in existing}
        return bool(matching_ids - seen_plugins)

    def _run_progressive_zoom(
        self,
        *,
        effective_zoom: ProgressiveZoomMode,
        hits: tuple[SearchHit, ...],
        limit: int,
    ) -> bool:
        run_plugin = self._run_plugin_on_span
        if run_plugin is None or not self._plugin_runtime.plugins_for(
            "lazy_read_time", role="stream"
        ):
            return False
        target_spans: list[str] = []
        if effective_zoom == "plan":
            target_spans.extend(hit.id for hit in hits[:limit])
        elif effective_zoom == "gwcc":
            target_spans.extend(
                hit.id for hit in hits[: min(limit, 4)] if hit.assets and not hit.derived_views
            )
        elif not hits:
            recent = self._evidence_axis.list_spans(limit=max(limit, 5), newest_first=True)
            lazy_only = [
                m
                for m in self._plugin_runtime.plugins_for("lazy_read_time", role="stream")
                if "seal_time" not in m.trigger_tiers
            ]
            for sp in recent:
                if not sp.consolidated or (
                    lazy_only and self._has_pending_lazy_only_plugin(sp, lazy_only)
                ):
                    target_spans.append(sp.span_id)
        ran = False
        for span_id in target_spans:
            if self._zoom_span_waves(run_plugin, span_id):
                ran = True
        return ran

    def _commit_answer_writeback(self, *, question_text: str, result: AnswerResult) -> None:
        if self._settings.access_reinforcement:
            for hit in result.hits:
                self._salience.record_access(hit.id)
        cited_spans: list[str] = []
        first_span: EventSpan | None = None
        for hit in result.hits:
            if hit.id in cited_spans:
                continue
            span_obj = self._evidence_axis.get_span(hit.id)
            if span_obj is not None:
                if first_span is None:
                    first_span = span_obj
                cited_spans.append(hit.id)
        clean_answer = result.answer.strip()
        if cited_spans and first_span is not None and clean_answer:
            self._claim_graph.append_claims(
                _SDK_MEMORY_PLUGIN_ID,
                _SDK_MEMORY_PLUGIN_VERSION,
                (
                    ClaimDraft(
                        kind="answer_writeback",
                        subject_id=cited_spans[0],
                        predicate="grounded_answer",
                        object_value={
                            "question": question_text,
                            "answer": clean_answer,
                            "cited_span_ids": cited_spans,
                        },
                        confidence=0.6,
                        evidence_refs=tuple(cited_spans),
                        valid_from_ns=first_span.mono_start_ns,
                    ),
                ),
            )

    def ask_stream(
        self,
        question: ContentInput,
        *,
        limit: int = 5,
        memory_type: MemoryCategory | None = None,
        reference_at: datetime | None = None,
        scope: RetrievalScope | None = None,
        answer_policy: AnswerPolicy = "strict",
        writeback: bool | None = None,
        progressive_zoom: ProgressiveZoomMode | None = None,
        max_tier: Literal["L0", "L1", "L2", "L3"] = "L2",
        deadline_ms: float | None = None,
    ) -> Generator[AnswerChunk, None, AnswerResult]:
        validate_limit(limit, maximum=100)
        validate_answer_policy(answer_policy)
        effective_writeback = (
            self._settings.writeback if writeback is None else strict_bool(writeback, "writeback")
        )
        effective_zoom = (
            self._settings.progressive_zoom if progressive_zoom is None else progressive_zoom
        )
        if effective_zoom not in {"reactive", "plan", "gwcc"}:
            raise ValidationError("progressive_zoom must be 'reactive', 'plan', or 'gwcc'")
        if (
            not self._plugin_runtime.plugins_by_role("generation")
            and self._backends.answerer is None
        ):
            raise ModelError(
                "answer backend is not configured",
                reason="backend_not_configured",
                stage="generate",
            )

        with (
            self._trace("sensemem.ask", kind="operation"),
            self._lifecycle.operation(model_work=True) as lease,
        ):
            ref = resolved_reference_at(reference_at) or datetime.now(UTC)
            norm_type = optional_memory_type(memory_type)
            norm_scope = validated_retrieval_scope(scope)
            q_text, q_assets = self._prepare_query_input(question, lease)
            q_embedding = (
                None
                if self._settings.retrieval_mode is RetrievalMode.LEXICAL
                else self._embed_query_input(q_text, q_assets)
            )
            ranked_limit = max(limit, 100)
            ranked_hits = self._search_prepared(
                query_text=q_text,
                query_assets=q_assets,
                limit=limit,
                norm_type=norm_type,
                occ_from=None,
                occ_until=None,
                norm_scope=norm_scope,
                explain_flag=False,
                ranked_limit=ranked_limit,
                precomputed_query_embedding=q_embedding,
                deadline_ms=deadline_ms,
                max_tier=max_tier,
            ).hits
            if self._run_progressive_zoom(
                effective_zoom=effective_zoom, hits=ranked_hits[:limit], limit=limit
            ):
                ranked_hits = self._search_prepared(
                    query_text=q_text,
                    query_assets=q_assets,
                    limit=limit,
                    norm_type=norm_type,
                    occ_from=None,
                    occ_until=None,
                    norm_scope=norm_scope,
                    explain_flag=False,
                    ranked_limit=ranked_limit,
                    precomputed_query_embedding=q_embedding,
                    deadline_ms=deadline_ms,
                    max_tier=max_tier,
                ).hits
            _record_retrieval_results(ranked_hits)
            hits = (
                self._gwcc_pack_hits(
                    q_text,
                    ranked_hits,
                    limit=limit,
                    norm_scope=norm_scope,
                )
                if effective_zoom == "gwcc"
                else _pack_evidence_budget(
                    ranked_hits,
                    limit=limit,
                    budget_chars=self._settings.evidence_budget,
                )
            )
            if not hits and answer_policy == "strict":
                result = AnswerResult(
                    answer=self._unknown_answer,
                    hits=(),
                    abstained=True,
                    abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
                )
                yield AnswerChunk(text=self._unknown_answer)
            else:
                gen_is_remote = self._settings.redact_biometrics_for_remote and is_remote_plugin(
                    self._backends.answerer
                )
                all_aliases = self._collect_remote_aliases() if gen_is_remote else ()
                effective_q_text = (
                    redact_biometric_text(q_text, all_aliases) if gen_is_remote else q_text
                )
                effective_q_assets = () if (gen_is_remote and all_aliases) else q_assets
                q_input = ModelInput(
                    text=effective_q_text,
                    assets=effective_q_assets,
                    source_metadata={"context": {"reference_time": datetime_text(ref)}},
                )
                gen_hits = self._redact_search_hits_for_remote(hits) if gen_is_remote else hits
                result = yield from self._run_answer_generation(
                    q_input=q_input,
                    hits=gen_hits,
                    answer_policy=answer_policy,
                )
                if effective_writeback and not result.abstained:
                    self._commit_answer_writeback(question_text=q_text, result=result)
        yield AnswerChunk(result=result)
        return result

    @staticmethod
    def _extract_spatial_fields(
        obj: Mapping[object, object],
        place_id: str | None,
        azimuth_deg: float | None,
        in_fov: bool | None,
    ) -> tuple[str | None, float | None, bool | None]:
        raw_place = obj.get("place_id", obj.get("place"))
        if place_id is None and isinstance(raw_place, str) and raw_place.strip():
            place_id = raw_place.strip()
        raw_az = obj.get("azimuth_deg", obj.get("visual_azimuth_deg"))
        if isinstance(raw_az, int | float) and not isinstance(raw_az, bool):
            azimuth_deg = float(raw_az)
        raw_fov = obj.get("in_fov")
        if isinstance(raw_fov, bool):
            in_fov = raw_fov
        return place_id, azimuth_deg, in_fov

    @staticmethod
    def _extract_span_claim_atoms(
        span_claims: Sequence[ClaimView],
        *,
        initial_place_id: str | None,
    ) -> tuple[
        builtins.list[object],
        builtins.list[object],
        builtins.list[object],
        str | None,
        float | None,
        bool | None,
    ]:
        from sensemem.kernel.context_ir import AffectiveArcAtom, ClaimAtom, IdentityAtom

        claim_atoms: list[object] = []
        aff_atoms: list[object] = []
        id_atoms: list[object] = []
        place_id = initial_place_id
        azimuth_deg: float | None = None
        in_fov: bool | None = None
        for c in span_claims:
            if c.kind == _MEMORY_RECORD_KIND:
                # Raw record JSON dicts belong on EvidenceAxis/claim_text, never raw repr spam.
                continue
            if c.kind == "affect" and isinstance(c.object_value, Mapping):
                aff_atoms.append(
                    AffectiveArcAtom(
                        label=str(c.object_value.get("label", "unknown")),
                        valence=float(c.object_value.get("valence", 0.0) or 0.0),
                        arousal=float(c.object_value.get("arousal", 0.0) or 0.0),
                        cue_source=str(c.object_value.get("cue_source", "lexical")),
                        valid_from_ns=c.valid_from_ns,
                        valid_until_ns=c.valid_until_ns,
                    )
                )
            elif c.kind in {"identity_binding", "entity_label"}:
                disp = (
                    str(c.object_value.get("name", c.object_value.get("label", "")))
                    if isinstance(c.object_value, Mapping)
                    else str(c.object_value)
                )
                id_atoms.append(
                    IdentityAtom(
                        entity_id=c.subject_id,
                        display_name=disp or None,
                        confidence=c.confidence,
                    )
                )
                if isinstance(c.object_value, Mapping):
                    place_id, azimuth_deg, in_fov = MemoryBridge._extract_spatial_fields(
                        c.object_value, place_id, azimuth_deg, in_fov
                    )
            elif c.kind in {"spatial", "doa", "spatial_doa"} or any(
                tok in c.predicate.lower() for tok in ("doa", "azimuth", "location", "place")
            ):
                if isinstance(c.object_value, Mapping):
                    place_id, azimuth_deg, in_fov = MemoryBridge._extract_spatial_fields(
                        c.object_value, place_id, azimuth_deg, in_fov
                    )
            else:
                val_txt = (
                    str(
                        c.object_value.get(
                            "text", c.object_value.get("content", c.object_value.get("summary", ""))
                        )
                    )
                    if isinstance(c.object_value, Mapping)
                    else str(c.object_value)
                ).strip()
                if not val_txt:
                    continue
                claim_atoms.append(
                    ClaimAtom(
                        claim_id=c.claim_id,
                        kind=c.kind,
                        predicate=c.predicate,
                        value_text=val_txt,
                        confidence=c.confidence,
                        status=c.status,
                        valid_from_ns=c.valid_from_ns,
                        valid_until_ns=c.valid_until_ns,
                        known_at_ns=c.known_at_ns,
                    )
                )
        return claim_atoms, aff_atoms, id_atoms, place_id, azimuth_deg, in_fov

    def _build_compiler_candidates(
        self,
        hits: Sequence[SearchHit],
        *,
        recall_voi: float = 0.0,
    ) -> Sequence[object]:
        from sensemem.kernel.context_compiler import CompilerCandidate
        from sensemem.kernel.context_ir import (
            AffectiveArcAtom,
            ClaimAtom,
            IdentityAtom,
            MediaAtom,
            SpatialDoAAtom,
        )

        candidates: builtins.list[CompilerCandidate] = []
        for hit in hits:
            span = self._evidence_axis.get_span(hit.id)
            occ_dt = hit.occurred_at or hit.created_at
            occ_ns = (
                _datetime_to_ns(occ_dt)
                if occ_dt is not None
                else (span.wall_start_ns if span is not None else 0)
            )
            media_atoms = tuple(
                MediaAtom(
                    blob_id=a.id,
                    media_type=a.media_type or "application/octet-stream",
                    modality=(a.modality.value if a.modality is not None else "omni"),
                    path=str(a.path) if a.path is not None else None,
                    size_bytes=a.size_bytes or 0,
                    duration_ms=(
                        float(raw_dur) * 1_000.0
                        if isinstance(
                            (raw_dur := hit.metadata.get("duration_seconds")), int | float
                        )
                        and not isinstance(raw_dur, bool)
                        else None
                    ),
                    content_sha256=a.sha256,
                )
                for a in hit.assets
            )
            span_claims = self._claim_graph.query_claims(subject_id=hit.id, status="active")
            retracted_claims = self._claim_graph.query_claims(subject_id=hit.id, status="retracted")
            has_conflict = bool(
                self._claim_graph.query_claims(subject_id=hit.id, status="contested")
            )
            supersedes_ids: builtins.list[str] = []
            for sc in retracted_claims:
                if sc.valid_until_ns is None:
                    continue
                for ref in sc.evidence_refs:
                    rid = ref.removeprefix("span:").split(":", 1)[0].strip()
                    if rid and rid != hit.id and rid not in supersedes_ids:
                        supersedes_ids.append(rid)
            for ac in span_claims:
                sup_by = (
                    ac.object_value.get("supersedes_span_id")
                    if isinstance(ac.object_value, Mapping)
                    else None
                )
                if isinstance(sup_by, str) and sup_by.strip() and sup_by.strip() != hit.id:
                    sid_clean = sup_by.strip()
                    if sid_clean not in supersedes_ids:
                        supersedes_ids.append(sid_clean)
            claim_atoms, aff_atoms, id_atoms, place_id, azimuth_deg, in_fov = (
                self._extract_span_claim_atoms(span_claims, initial_place_id=hit.place_id)
            )
            typed_ids = cast(tuple[IdentityAtom, ...], tuple(id_atoms))
            entity_ids = tuple(
                dict.fromkeys(
                    [
                        *(ia.entity_id for ia in typed_ids if ia.entity_id),
                        *(
                            str(raw_e).strip()
                            for c in span_claims
                            if isinstance(c.object_value, Mapping)
                            and isinstance((raw_e := c.object_value.get("entity_id")), str)
                            and raw_e.strip()
                        ),
                    ]
                )
            )
            rec = self._get_optional(hit.id)
            spatial = None if rec is None else rec.spatial
            sp_atom = (
                SpatialDoAAtom(
                    place_id=place_id,
                    azimuth_deg=azimuth_deg,
                    in_fov=in_fov,
                    frame_id=spatial.frame_id if spatial else None,
                    xyz=(spatial.x, spatial.y, spatial.z) if spatial else None,
                )
                if (place_id or azimuth_deg is not None or spatial is not None)
                else None
            )
            cid = (
                self._latent_cause.span_cause_of(hit.id) if self._latent_cause is not None else None
            )
            ptr = hit.content[:140].replace("\n", " ").strip()
            if not ptr and media_atoms:
                ptr = f"media:{media_atoms[0].media_type} ({len(media_atoms)} asset(s))"
            needs_zoom = bool(
                media_atoms and self._unified_recall._span_needs_modality_zoom(hit.id)
            )
            item_voi = (
                max(recall_voi, 0.45)
                if needs_zoom
                else (max(recall_voi * 0.5, 0.35) if has_conflict else 0.05)
            )
            candidates.append(
                CompilerCandidate(
                    span_id=hit.id,
                    relevance_score=hit.score,
                    voi_score=item_voi,
                    occurred_at_ns=occ_ns,
                    occurred_at_iso=datetime_text(occ_dt) if occ_dt is not None else None,
                    cause_id=-1 if cid is None else cid,
                    pointer_text=ptr,
                    claim_text=hit.content,
                    media_atoms=media_atoms,
                    claim_atoms=cast(tuple[ClaimAtom, ...], tuple(claim_atoms)),
                    spatial_doa=sp_atom,
                    identities=cast(tuple[IdentityAtom, ...], tuple(id_atoms)),
                    affective_arcs=cast(tuple[AffectiveArcAtom, ...], tuple(aff_atoms)),
                    has_conflict=has_conflict,
                    supersedes_span_ids=tuple(supersedes_ids),
                    entity_ids=entity_ids,
                )
            )
        return candidates

    def _find_preview_materializer(self, media_type: str) -> object | None:
        from sensemem.plugin_abi import PreviewMaterializer

        route = self._plugin_runtime.negotiate_modality_route(
            media_type, frozenset({"image/jpeg"}), max_loss_rank=1
        )
        for pid in route.steps:
            plugin = self._plugin_runtime.get_plugin(pid)
            if isinstance(plugin, PreviewMaterializer):
                return plugin
        # When source is already JPEG (native_passthrough) or no multi-hop route exists,
        # pick any active stream plugin advertising `preview.contact_sheet` on this profile.
        for manifest in self._plugin_runtime.list_plugins():
            if "preview.contact_sheet" not in manifest.capabilities:
                continue
            if not manifest.accepts_media_type(media_type):
                continue
            if self._plugin_runtime.profile.profile not in manifest.supported_profiles:
                continue
            plugin = self._plugin_runtime.get_plugin(manifest.plugin_id)
            if isinstance(plugin, PreviewMaterializer):
                return plugin
        return None

    def _materialize_compiled_routes(self, compiled: object) -> object:  # noqa: C901
        """Execute negotiated preview and non-native transduction routes lazily with memoization."""
        from sensemem.kernel.context_ir import CompiledContext, ContextFrame
        from sensemem.plugin_abi import PreviewMaterializer

        assert isinstance(compiled, CompiledContext)
        cache_dir = self._store.data_dir / "previews"
        updated_frames: builtins.list[ContextFrame] = []
        changed = False
        for frame in compiled.frames:
            if not frame.media_atoms:
                updated_frames.append(frame)
                continue
            cur_atoms = list(frame.media_atoms)
            frame_changed = False
            if compiled.consumer.accepts("image/jpeg"):
                for idx_a, atom in enumerate(cur_atoms):
                    needs_preview = (
                        (
                            atom.is_preview
                            or (
                                not compiled.consumer.accepts(atom.media_type)
                                and atom.modality.lower() in {"image", "video"}
                            )
                        )
                        and atom.preview_bytes_path is None
                        and atom.path is not None
                    )
                    if not needs_preview or atom.path is None:
                        continue
                    materializer = self._find_preview_materializer(atom.media_type)
                    if not isinstance(materializer, PreviewMaterializer):
                        continue
                    preview_path = materializer.materialize_preview(
                        Path(atom.path),
                        atom.media_type,
                        cache_dir,
                        content_sha256=atom.content_sha256 or atom.blob_id,
                    )
                    if preview_path is not None:
                        cur_atoms[idx_a] = replace(
                            atom,
                            is_preview=True,
                            preview_bytes_path=str(preview_path),
                        )
                        frame_changed = True
            if not frame.route_plugin_ids:
                if frame_changed:
                    changed = True
                    updated_frames.append(replace(frame, media_atoms=tuple(cur_atoms)))
                else:
                    updated_frames.append(frame)
                continue
            dviews = self._derived_views_for_span(frame.span_id)
            dv_by_plugin = {dv.text for dv in dviews if dv.text.strip()}
            if not dv_by_plugin and self._run_plugin_on_span is not None:
                for pid in frame.route_plugin_ids:
                    if self._plugin_runtime.get_plugin(pid) is None:
                        continue
                    res = self._run_plugin_on_span(pid, frame.span_id, "lazy_read_time")
                    if getattr(res, "ok", False):
                        dviews = self._derived_views_for_span(frame.span_id)
                        dv_by_plugin = {dv.text for dv in dviews if dv.text.strip()}
            transduced_summary = " | ".join(sorted(dv_by_plugin)) if dv_by_plugin else None
            if transduced_summary is None:
                if frame_changed:
                    changed = True
                    updated_frames.append(replace(frame, media_atoms=tuple(cur_atoms)))
                else:
                    updated_frames.append(frame)
                continue
            changed = True
            new_atoms = tuple(
                replace(atom, transduced_text=transduced_summary)
                if (not compiled.consumer.accepts(atom.media_type) and atom.transduced_text is None)
                else atom
                for atom in cur_atoms
            )
            merged_claim = (
                f"{frame.claim_text}\n[transduced]: {transduced_summary}".strip()
                if frame.claim_text
                else transduced_summary
            )
            updated_frames.append(replace(frame, media_atoms=new_atoms, claim_text=merged_claim))
        if not changed:
            return compiled
        return replace(compiled, frames=tuple(updated_frames))

    def compile_context(
        self,
        query: ContentInput,
        *,
        limit: int = 24,
        consumer: object | None = None,
        scope: RetrievalScope | None = None,
        max_tier: Literal["L0", "L1", "L2", "L3"] = "L2",
        deadline_ms: float | None = None,
    ) -> object:
        """Compile multi-axis memory recall into a Pareto-optimal `CompiledContext` IR."""
        from sensemem.kernel.context_compiler import CompilerCandidate, OmniContextCompiler
        from sensemem.kernel.context_ir import ConsumerCapabilities

        search_res = self.search(
            query,
            limit=limit,
            scope=scope,
            max_tier=max_tier,
            deadline_ms=deadline_ms,
        )
        if isinstance(consumer, ConsumerCapabilities):
            target = consumer
        else:
            caps = (
                self._backends.answerer.generation_capabilities
                if self._backends.answerer
                else frozenset({Modality.TEXT})
            )
            accept = frozenset(
                "*/*" if m is Modality.OMNI else f"{m.value}/*" for m in caps
            ) or frozenset({"text/*"})
            target = ConsumerCapabilities(accepted_media_types=accept)
        tel = self._unified_recall.last_search_telemetry
        candidates = cast(
            list[CompilerCandidate],
            self._build_compiler_candidates(
                search_res.hits,
                recall_voi=0.0 if tel is None else tel.voi_score,
            ),
        )
        compiler = OmniContextCompiler(self._plugin_runtime)
        meta_state: dict[str, object] = {}
        if tel is not None:
            meta_state = {
                "cue_familiarity": tel.cue_familiarity,
                "trace_accessibility": tel.trace_accessibility,
                "contested_ratio": tel.contested_ratio,
                "modality_coverage": tel.modality_coverage,
                "efe_action": tel.efe_action,
                "voi_score": tel.voi_score,
            }
        q_str = query if isinstance(query, str) else ""
        compiled = compiler.compile(
            q_str,
            candidates,
            target,
            stopped_at_tier=tel.stopped_at_tier if tel else max_tier,
            epistemic_margin=tel.epistemic_margin if tel else 0.0,
            metacognitive_state=meta_state,
        )
        return self._materialize_compiled_routes(compiled)

    def scan_timeline(
        self,
        *,
        anchor_span_id: str | None = None,
        stream_id: str | None = None,
        window: int = 6,
    ) -> tuple[MemoryRecord, ...]:
        """Read-only chronological neighborhood scan around an anchor span on EvidenceAxis."""
        spans = self._evidence_axis.list_spans(stream_id=stream_id, limit=5000, newest_first=False)
        if not spans:
            return ()
        if anchor_span_id is None:
            selected = spans[-max(1, window) :]
        else:
            idx = next((i for i, sp in enumerate(spans) if sp.span_id == anchor_span_id), -1)
            if idx < 0:
                return ()
            lo = max(0, idx - window)
            hi = min(len(spans), idx + window + 1)
            selected = spans[lo:hi]
        out: list[MemoryRecord] = []
        for sp in selected:
            rec = self._get_optional(sp.span_id)
            if rec is not None:
                out.append(rec)
        return tuple(out)

    def inspect_raw(self, span_id: str) -> tuple[AssetRef, ...]:
        """Read-only access to raw immutable media assets attached to `span_id`."""
        span = self._evidence_axis.get_span(span_id)
        if span is None:
            return ()
        return self._resolve_span_assets(span)

    def _gwcc_pack_hits(
        self,
        q_text: str,
        ranked_hits: tuple[SearchHit, ...],
        *,
        limit: int,
        norm_scope: RetrievalScope | None,
    ) -> tuple[SearchHit, ...]:
        """Cost-adaptive GWCC hit packing: chronological neighborhood for text-only cheap archives,
        RD-allocated native media priority for multimodal archives.
        """
        del q_text, norm_scope
        if not ranked_hits:
            return ()
        has_media = any(bool(h.assets) for h in ranked_hits[: max(limit * 2, 16)])
        if not has_media:
            # Regime A (cheap text-only): chronological expansion around top hits (MultiAxis_Chrono).
            anchors = [h.id for h in ranked_hits[: min(8, len(ranked_hits))]]
            spans = self._evidence_axis.list_spans(limit=5000, newest_first=False)
            pos_by_id = {sp.span_id: i for i, sp in enumerate(spans)}
            neighbor_ids: set[str] = {h.id for h in ranked_hits[: max(limit, 24)]}
            for aid in anchors:
                idx = pos_by_id.get(aid)
                if idx is None:
                    continue
                for j in range(max(0, idx - 3), min(len(spans), idx + 4)):
                    neighbor_ids.add(spans[j].span_id)
            by_id: dict[str, SearchHit] = {h.id: h for h in ranked_hits}
            expanded: list[SearchHit] = []
            for sid in neighbor_ids:
                if sid in by_id:
                    expanded.append(by_id[sid])
                else:
                    rec = self._get_optional(sid)
                    if rec is not None:
                        expanded.append(
                            SearchHit(
                                id=rec.id,
                                content=rec.content,
                                score=0.25,
                                metadata=rec.metadata,
                                occurred_at=rec.occurred_at,
                                occurred_end=rec.occurred_end,
                                created_at=rec.created_at,
                                modality=rec.modality,
                                assets=rec.assets,
                                parts=rec.parts,
                                memory_type=rec.memory_type,
                            )
                        )
            expanded.sort(
                key=lambda h: (
                    _datetime_to_ns(h.occurred_at or h.created_at)
                    if (h.occurred_at or h.created_at)
                    else 0,
                    h.id,
                )
            )
            return tuple(expanded[: max(limit, 48)])
        # Regime B (multimodal): preserve raw asset-bearing top hits cleanly within budget.
        return _pack_evidence_budget(
            ranked_hits,
            limit=limit,
            budget_chars=self._settings.evidence_budget,
        )

    def _collect_remote_aliases(self) -> tuple[str, ...]:
        all_aliases: list[str] = []
        for lbl in self._claim_graph.query_claims(kind="entity_label", status="active"):
            val = lbl.object_value
            if isinstance(val, str) and val.strip():
                all_aliases.append(val.strip())
            elif isinstance(val, Mapping):
                for k in ("name", "label", "alias", "value"):
                    raw = val.get(k)
                    if isinstance(raw, str) and raw.strip():
                        all_aliases.append(raw.strip())
        return tuple(dict.fromkeys(all_aliases))

    def stats(self) -> dict[str, object]:
        with self._trace("sensemem.stats", kind="operation"), self._lifecycle.operation():
            spans = self._evidence_axis.list_spans(limit=100_000)
            memory_claims = self._claim_graph.query_claims(
                kind=_MEMORY_RECORD_KIND, status="active"
            )
            all_claims = self._claim_graph.query_claims()
            active_claims = [c for c in all_claims if c.status == "active"]
            clusters = self._claim_graph.entity_clusters()
            plugins = self._plugin_runtime.list_plugins()
            embedding_count = self._store.embeddings.count()
            zvec_docs = 0 if self._index is None else int(getattr(self._index, "doc_count", 0))
            span_bytes = self._evidence_axis.span_byte_sizes()
            hot_bytes = sum(
                span_bytes.get(s.span_id, 0) for s in spans if s.retention_tier is RetentionTier.HOT
            )
            warm_bytes = sum(
                span_bytes.get(s.span_id, 0)
                for s in spans
                if s.retention_tier is RetentionTier.WARM
            )
            cold_bytes = sum(
                span_bytes.get(s.span_id, 0)
                for s in spans
                if s.retention_tier is RetentionTier.COLD
            )
            earliest: datetime | None = None
            latest: datetime | None = None
            modalities: set[str] = set()
            for claim in memory_claims:
                rec = self._record_from_claim(claim)
                modalities.add(rec.modality.value)
                ts = rec.occurred_at or rec.created_at
                if earliest is None or ts < earliest:
                    earliest = ts
                if latest is None or ts > latest:
                    latest = ts
            named_entities = sum(1 for c in clusters if c.get("label") is not None)
            clock_reports = self._evidence_axis.clock_report()
            bp_stats = self._evidence_axis.backpressure_stats()
            live_streams = len(clock_reports)
            live_chunks = int(bp_stats.get("pending_writes", 0))
            return {
                "records": len(memory_claims),
                "earliest": earliest,
                "latest": latest,
                "modalities": tuple(sorted(modalities)),
                "entities": len(clusters),
                "named_entities": named_entities,
                "hot_bytes": hot_bytes,
                "warm_bytes": warm_bytes,
                "cold_bytes": cold_bytes,
                "live_streams": live_streams,
                "live_chunks": live_chunks,
                "spans": len(spans),
                "claims": len(all_claims),
                "active_claims": len(active_claims),
                "plugins": len(plugins),
                "embeddings": embedding_count,
                "zvec_docs": zvec_docs,
            }

    def reindex(self) -> int:
        with self._trace("sensemem.reindex", kind="operation"), self._lifecycle.operation():
            with translate_storage_errors("read stored embeddings"):
                docs = self._store.embeddings.list_documents()
            self._rebuild_latent_cause(docs)
            if self._index is None:
                return 0
            with translate_index_errors("rebuild search index"):
                return self._index.rebuild(docs)

    def optimize(self) -> None:
        with self._trace("sensemem.optimize", kind="operation"), self._lifecycle.operation():
            if self._index is not None:
                with translate_index_errors("optimize search index"):
                    self._index.optimize()
            with (
                translate_storage_errors("optimize local store"),
                self._store._connections.connection() as conn,
            ):
                conn.execute("PRAGMA optimize")
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
