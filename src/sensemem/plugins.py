"""Explicit capability composition and unified runtime ABI adapters for Memory."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from sensemem._resources import Closable, present_resources
from sensemem.builtin_plugins import default_builtin_plugins
from sensemem.content import AssetRef
from sensemem.exceptions import ModelError, SenseMemError, ValidationError
from sensemem.models.base import (
    EmbeddingBackend,
    EmbedTask,
    FaceBackend,
    GenerationBackend,
    GenerationRoutingBackend,
    ModelInput,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
)
from sensemem.plugin_abi import (
    ClaimDraft,
    EmbeddingPlugin,
    GenerationPlugin,
    OmniPlugin,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ReadContext,
    ReadPolicyPlugin,
    ReadProposal,
    RecallHit,
    RuntimePlugin,
    TriggerTier,
)
from sensemem.prompts.generation import UNKNOWN_ANSWER, with_reference_time_line
from sensemem.records import AnswerResult, SearchHit
from sensemem.redaction import is_remote_plugin, redact_biometric_mapping, redact_biometric_text
from sensemem.types import AbstentionReason, AnswerPolicy, Modality

EMBEDDING_PLUGIN_ID = "sensemem.model.embedding"
GENERATION_PLUGIN_ID = "sensemem.model.generation"
RERANKER_PLUGIN_ID = "sensemem.model.reranker"
VISION_PLUGIN_ID = "sensemem.model.vision"


class EmbeddingBackendPlugin:
    """Adapt an EmbeddingBackend to the unified EmbeddingPlugin ABI."""

    def __init__(self, backend: EmbeddingBackend, *, owns_backend: bool = False) -> None:
        self._backend = backend
        self._owns_backend = bool(owns_backend)
        self._tls = threading.local()
        self._manifest = PluginManifest(
            plugin_id=EMBEDDING_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"embedding.encode"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"hot_path", "seal_time", "idle_backfill", "lazy_read_time"}),
            isolation="thread",
            timeout_ms=60_000,
            max_concurrency=4,
            embedding_space_id=backend.embedding_space,
            role="embedding",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def backend(self) -> EmbeddingBackend:
        return self._backend

    @property
    def embedding_dimension(self) -> int:
        return self._backend.embedding_dimension

    @property
    def embedding_space_id(self) -> str:
        return self._backend.embedding_space

    def pop_last_error(self) -> SenseMemError | None:
        err = getattr(self._tls, "last_error", None)
        self._tls.last_error = None
        return err if isinstance(err, SenseMemError) else None

    def embed(
        self, items: Sequence[object], *, task: str = "document"
    ) -> tuple[tuple[float, ...], ...]:
        self._tls.last_error = None
        embed_task = (
            EmbedTask.QUERY if task in {"query", EmbedTask.QUERY.value} else EmbedTask.DOCUMENT
        )
        inputs: list[ModelInput] = []
        remote = is_remote_plugin(self._backend)
        for item in items:
            if isinstance(item, ModelInput):
                if remote:
                    inputs.append(
                        ModelInput(
                            text=redact_biometric_text(item.text) if item.text else item.text,
                            assets=item.assets,
                            source_metadata=(
                                {
                                    k: redact_biometric_mapping(v)
                                    for k, v in item.source_metadata.items()
                                }
                                if item.source_metadata
                                else item.source_metadata
                            ),
                        )
                    )
                else:
                    inputs.append(item)
            elif isinstance(item, str):
                inputs.append(ModelInput(text=redact_biometric_text(item) if remote else item))
            else:
                raise ValidationError("embedding plugin inputs must be ModelInput or str")
        try:
            vectors = self._backend.embed(inputs, task=embed_task)
        except SenseMemError as error:
            self._tls.last_error = error
            raise RuntimeError(f"embed_failed:{error.reason or error.code}") from None
        return tuple(tuple(float(v) for v in vec) for vec in vectors)

    def close(self) -> None:
        if self._owns_backend:
            self._backend.close()


class GenerationBackendPlugin:
    """Adapt a GenerationBackend to the unified GenerationPlugin ABI."""

    def __init__(self, backend: GenerationBackend, *, owns_backend: bool = False) -> None:
        self._backend = backend
        self._owns_backend = bool(owns_backend)
        self._tls = threading.local()
        self._manifest = PluginManifest(
            plugin_id=GENERATION_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"generation.answer"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="thread",
            timeout_ms=120_000,
            max_concurrency=4,
            role="generation",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def backend(self) -> GenerationBackend:
        return self._backend

    def pop_last_error(self) -> SenseMemError | None:
        err = getattr(self._tls, "last_error", None)
        self._tls.last_error = None
        return err if isinstance(err, SenseMemError) else None

    def generate(
        self,
        prompt: object,
        hits: Sequence[object],
        *,
        answer_policy: str = "strict",
        redact_biometrics: bool = False,
        aliases: Sequence[str] = (),
    ) -> object:
        self._tls.last_error = None
        q_input = prompt if isinstance(prompt, ModelInput) else ModelInput(text=str(prompt))
        ctx_meta = q_input.source_metadata.get("context") if q_input.source_metadata else None
        if isinstance(ctx_meta, Mapping):
            ref_time = ctx_meta.get("reference_time")
            if isinstance(ref_time, str):
                q_input = ModelInput(
                    text=with_reference_time_line(q_input.text, ref_time),
                    assets=q_input.assets,
                    source_metadata=q_input.source_metadata,
                )
        now_utc = datetime.now(UTC)
        converted: list[SearchHit] = []
        for item in hits:
            if isinstance(item, SearchHit):
                converted.append(item)
            elif isinstance(item, RecallHit):
                raw_score = float(item.score)
                clamped_score = (
                    0.0 if not math.isfinite(raw_score) else max(0.0, min(1.0, raw_score))
                )
                text = item.summary.strip() or item.span_id
                refs = tuple(
                    ref for ref in item.evidence_refs if isinstance(ref, str) and ref.strip()
                )
                converted.append(
                    SearchHit(
                        id=item.span_id,
                        content=text,
                        score=clamped_score,
                        created_at=now_utc,
                        source_event_ids=refs,
                    )
                )
        if redact_biometrics or is_remote_plugin(self._backend):
            q_input = ModelInput(
                text=(
                    redact_biometric_text(q_input.text, aliases) if q_input.text else q_input.text
                ),
                assets=q_input.assets,
                source_metadata=(
                    {
                        k: redact_biometric_mapping(v, aliases)
                        for k, v in q_input.source_metadata.items()
                    }
                    if q_input.source_metadata
                    else q_input.source_metadata
                ),
            )
            converted = [
                replace(
                    hit,
                    content=(
                        redact_biometric_text(hit.content, aliases) if hit.content else hit.content
                    ),
                    metadata=(
                        redact_biometric_mapping(hit.metadata, aliases) if hit.metadata else {}
                    ),
                    parts=tuple(
                        part
                        if part.kind == "asset"
                        else replace(part, value=redact_biometric_text(part.value, aliases))
                        for part in hit.parts
                    ),
                    derived_views=tuple(
                        replace(view, text=redact_biometric_text(view.text, aliases))
                        for view in hit.derived_views
                    ),
                )
                for hit in converted
            ]
        typed_hits = tuple(converted)
        policy = cast(AnswerPolicy, answer_policy)
        routed = (
            self._backend.select(q_input, typed_hits)
            if isinstance(self._backend, GenerationRoutingBackend)
            else self._backend
        )
        try:
            return routed.answer(q_input, typed_hits, answer_policy=policy)
        except SenseMemError as error:
            self._tls.last_error = error
            raise RuntimeError(f"generation_failed:{error.reason or error.code}") from None

    def close(self) -> None:
        if self._owns_backend:
            self._backend.close()


class RerankerReadPolicyPlugin:
    """Adapt a RerankingBackend to the unified ReadPolicyPlugin ABI."""

    def __init__(
        self,
        backend: RerankingBackend,
        *,
        data_dir: Path | None = None,
        owns_backend: bool = False,
    ) -> None:
        self._backend = backend
        self._data_dir = data_dir
        self._owns_backend = bool(owns_backend)
        self._manifest = PluginManifest(
            plugin_id=RERANKER_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"read_policy.rerank"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="thread",
            timeout_ms=60_000,
            max_concurrency=4,
            role="read_policy",
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def backend(self) -> RerankingBackend:
        return self._backend

    @staticmethod
    def _parse_score(raw_score: object) -> float:
        try:
            score = float(raw_score)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise ModelError(
                "reranking model returned invalid scores",
                reason="response_invalid",
                stage="reranking",
            ) from error
        if not math.isfinite(score):
            raise ModelError(
                "reranking model returned invalid scores",
                reason="response_invalid",
                stage="reranking",
            )
        return score

    def _resolve_blob_asset(self, blob_id: str, supported: frozenset[Modality]) -> AssetRef | None:
        if self._data_dir is None or len(blob_id) < 2 or "/" in blob_id or "\\" in blob_id:
            return None
        candidate = self._data_dir / f"evidence_blobs/{blob_id[:2]}/{blob_id}"
        if not candidate.is_file():
            return None
        header = candidate.read_bytes()[:12]
        if header.startswith(b"\xff\xd8\xff"):
            modality, media_type = Modality.IMAGE, "image/jpeg"
        elif header.startswith(b"\x89PNG"):
            modality, media_type = Modality.IMAGE, "image/png"
        elif header.startswith(b"RIFF") and header[8:12] == b"WEBP":
            modality, media_type = Modality.IMAGE, "image/webp"
        elif header[4:8] == b"ftyp":
            modality, media_type = Modality.VIDEO, "video/mp4"
        else:
            return None
        if modality not in supported:
            return None
        return AssetRef(
            id=blob_id,
            modality=modality,
            media_type=media_type,
            size_bytes=candidate.stat().st_size,
            sha256=blob_id,
            path=candidate,
        )

    def _build_candidate_input(
        self,
        summary: str,
        evidence_refs: Sequence[str],
        supported: frozenset[Modality],
    ) -> ModelInput | None:
        assets: list[AssetRef] = []
        if Modality.IMAGE in supported or Modality.VIDEO in supported:
            for ref in evidence_refs:
                if (asset := self._resolve_blob_asset(ref, supported)) is not None:
                    assets.append(asset)
        text = summary if (summary and Modality.TEXT in supported) else ""
        if not text and not assets:
            return None
        return ModelInput(text=text, assets=tuple(assets))

    def rank(self, context: ReadContext) -> ReadProposal:
        supported = self._backend.reranking_capabilities
        if not context.query_text.strip() or len(context.candidates) <= 1 or not supported:
            return ReadProposal(ranked_scores=())
        doc_inputs: list[ModelInput] = []
        valid_ids: list[str] = []
        for cand in context.candidates:
            model_in = self._build_candidate_input(
                cand.summary.strip(), cand.evidence_refs, supported
            )
            if model_in is not None:
                doc_inputs.append(model_in)
                valid_ids.append(cand.span_id)
        if not doc_inputs:
            return ReadProposal(ranked_scores=())
        try:
            scores = self._backend.rerank(ModelInput(text=context.query_text), doc_inputs)
        except SenseMemError:
            raise
        except Exception as error:
            raise ModelError(
                "reranking model failed",
                reason="model_failed",
                stage="reranking",
            ) from error
        if len(scores) != len(valid_ids):
            raise ModelError(
                "reranking model returned invalid scores",
                reason="response_invalid",
                stage="reranking",
            )
        return ReadProposal(
            ranked_scores=tuple(
                (span_id, self._parse_score(raw_score))
                for span_id, raw_score in zip(valid_ids, scores, strict=True)
            )
        )

    def close(self) -> None:
        if self._owns_backend:
            self._backend.close()


class VisionCaptionPlugin:
    """Adapt a VisionDescriptionBackend to OmniPluginABI (role='stream')."""

    def __init__(
        self,
        backend: VisionDescriptionBackend,
        *,
        data_dir: Path | None = None,
        owns_backend: bool = False,
    ) -> None:
        self._backend = backend
        self._data_dir = data_dir
        self._owns_backend = bool(owns_backend)
        self._manifest = PluginManifest(
            plugin_id=VISION_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"perception.vision_caption"}),
            accepted_media_types=frozenset({"image/*", "video/*"}),
            trigger_tiers=frozenset({"idle_backfill", "lazy_read_time"}),
            isolation="thread",
            timeout_ms=60_000,
            max_concurrency=2,
            produces_predicates=frozenset({"visual_description"}),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def _extract_asset_paths(self, rollup: Mapping[str, object] | None) -> dict[str, Path]:
        if not isinstance(rollup, Mapping):
            return {}
        raw_paths = rollup.get("asset_paths")
        if not isinstance(raw_paths, Mapping):
            return {}
        return {
            k: Path(v)
            for k, v in raw_paths.items()
            if isinstance(k, str) and isinstance(v, str | Path)
        }

    def _resolve_blob_path(self, blob_id: str, path_map: Mapping[str, Path]) -> Path | None:
        resolved = path_map.get(blob_id)
        if resolved is None and self._data_dir is not None:
            candidate = self._data_dir / f"evidence_blobs/{blob_id[:2]}/{blob_id}"
            if candidate.exists():
                resolved = candidate
        if resolved is None or not resolved.exists():
            return None
        return resolved

    def _resolve_assets(self, plugin_input: PluginInput) -> tuple[AssetRef, ...]:
        assets: list[AssetRef] = []
        supported = self._backend.vision_capabilities
        for sl in plugin_input.channel_slices.values():
            if not sl.media_type.startswith(("image/", "video/")):
                continue
            modality = Modality.VIDEO if sl.media_type.startswith("video/") else Modality.IMAGE
            if modality not in supported:
                continue
            path_map = self._extract_asset_paths(sl.rollup)
            for bid in sl.blob_ids:
                resolved = self._resolve_blob_path(bid, path_map)
                if resolved is None:
                    continue
                assets.append(
                    AssetRef(
                        id=bid,
                        modality=modality,
                        media_type=sl.media_type,
                        size_bytes=resolved.stat().st_size,
                        sha256=bid,
                        path=resolved,
                    )
                )
        return tuple(assets)

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        assets = self._resolve_assets(plugin_input)
        if not assets:
            return PluginOutput()
        captions = self._backend.describe([ModelInput(assets=(asset,)) for asset in assets])
        claims: list[ClaimDraft] = []
        views: list[PluginDerivedView] = []
        mono_start, mono_end = plugin_input.mono_window_ns
        for asset, caption in zip(assets, captions, strict=False):
            clean = caption.strip()
            if not clean:
                continue
            claims.append(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="visual_description",
                    object_value={"text": clean, "asset_id": asset.id},
                    confidence=0.9,
                    evidence_refs=(plugin_input.span_id, asset.id),
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                )
            )
            views.append(
                PluginDerivedView(
                    kind="visual_description",
                    text=clean,
                    evidence_refs=(plugin_input.span_id, asset.id),
                    metadata={"asset_id": asset.id},
                )
            )
        return PluginOutput(claims=tuple(claims), derived_views=tuple(views))

    def close(self) -> None:
        if self._owns_backend:
            self._backend.close()


def _modalities_from_media_types(accepted: frozenset[str]) -> frozenset[Modality]:
    modalities: set[Modality] = set()
    for pattern in accepted:
        if pattern == "*/*" or pattern.startswith("text/"):
            modalities.add(Modality.TEXT)
        elif pattern.startswith("image/"):
            modalities.add(Modality.IMAGE)
        elif pattern.startswith("video/"):
            modalities.add(Modality.VIDEO)
        elif pattern.startswith("audio/"):
            modalities.add(Modality.AUDIO)
    return frozenset(modalities) if modalities else frozenset({Modality.TEXT})


class _PluginEmbeddingBackend:
    """Adapt a standalone EmbeddingPlugin to the EmbeddingBackend contract."""

    def __init__(self, plugin: EmbeddingPlugin, *, owns_plugin: bool = False) -> None:
        self._plugin = plugin
        self._owns_plugin = owns_plugin
        self._capabilities = _modalities_from_media_types(plugin.manifest.accepted_media_types)

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return self._capabilities

    @property
    def embedding_model(self) -> str:
        model_name = getattr(self._plugin, "embedding_model", None)
        return (
            model_name
            if isinstance(model_name, str) and model_name.strip()
            else self._plugin.manifest.plugin_id
        )

    @property
    def embedding_space(self) -> str:
        return self._plugin.embedding_space_id

    @property
    def embedding_dimension(self) -> int:
        return self._plugin.embedding_dimension

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        vectors = self._plugin.embed(inputs, task=task.value)
        return tuple(tuple(float(v) for v in vec) for vec in vectors)

    def close(self) -> None:
        if self._owns_plugin:
            self._plugin.close()


class _PluginGenerationBackend:
    """Adapt a standalone GenerationPlugin to the GenerationBackend contract."""

    def __init__(self, plugin: GenerationPlugin, *, owns_plugin: bool = False) -> None:
        self._plugin = plugin
        self._owns_plugin = owns_plugin
        self._capabilities = _modalities_from_media_types(plugin.manifest.accepted_media_types)

    @property
    def generation_capabilities(self) -> frozenset[Modality]:
        return self._capabilities

    @property
    def generation_model(self) -> str:
        model_name = getattr(self._plugin, "generation_model", None)
        return (
            model_name
            if isinstance(model_name, str) and model_name.strip()
            else self._plugin.manifest.plugin_id
        )

    def answer(
        self,
        question: ModelInput,
        hits: Sequence[SearchHit],
        *,
        answer_policy: AnswerPolicy = "strict",
        exhaustive: bool = False,
    ) -> AnswerResult:
        del exhaustive
        raw = self._plugin.generate(question, tuple(hits), answer_policy=answer_policy)
        if isinstance(raw, AnswerResult):
            return raw
        if isinstance(raw, str):
            text = raw.strip()
            return AnswerResult(
                answer=text or UNKNOWN_ANSWER,
                hits=tuple(hits) if text else (),
                abstained=not bool(text),
                abstention_reason=None if text else AbstentionReason.INSUFFICIENT_EVIDENCE,
            )
        raw_ans = getattr(raw, "answer", str(raw))
        text = raw_ans.strip() if isinstance(raw_ans, str) else str(raw_ans).strip()
        abstained = bool(getattr(raw, "abstained", not bool(text)))
        return AnswerResult(
            answer=text or UNKNOWN_ANSWER,
            hits=tuple(hits) if not abstained else (),
            abstained=abstained,
            abstention_reason=AbstentionReason.INSUFFICIENT_EVIDENCE if abstained else None,
        )

    def close(self) -> None:
        if self._owns_plugin:
            self._plugin.close()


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
    plugins: tuple[RuntimePlugin, ...] = ()

    def resources(self) -> tuple[Closable, ...]:
        """Return every configured plugin in canonical teardown order."""
        return present_resources(
            *self.plugins,
            *self.read_policies,
            *self.stream_plugins,
            self.face_analyzer,
            self.vision_describer,
            self.transcriber,
            self.answerer,
            self.reranker,
            self.embedder,
        )

    def effective_embedder(self) -> EmbeddingBackend | None:
        """Return the explicit embedder or a bridge over a standalone EmbeddingPlugin."""
        if self.embedder is not None:
            return self.embedder
        for item in self.plugins:
            if isinstance(item, EmbeddingPlugin):
                return _PluginEmbeddingBackend(item, owns_plugin=False)
        return None

    def effective_answerer(self) -> GenerationBackend | None:
        """Return the explicit answerer or a bridge over a standalone GenerationPlugin."""
        if self.answerer is not None:
            return self.answerer
        for item in self.plugins:
            if isinstance(item, GenerationPlugin):
                return _PluginGenerationBackend(item, owns_plugin=False)
        return None

    def _perception_runtime_plugins(self) -> tuple[RuntimePlugin, ...]:
        if self.face_analyzer is None and self.transcriber is None:
            return ()
        wanted_ids: set[str] = set()
        if self.face_analyzer is not None:
            wanted_ids.add("sensemem.builtin.face")
        if self.transcriber is not None:
            wanted_ids.add("sensemem.builtin.asr")
            if isinstance(self.transcriber, SpeechBackend):
                wanted_ids.add("sensemem.builtin.voiceprint")
        kept: list[RuntimePlugin] = []
        for builtin in default_builtin_plugins(
            transcriber=self.transcriber,
            face_analyzer=self.face_analyzer,
        ):
            if builtin.manifest.plugin_id in wanted_ids:
                kept.append(builtin)
            else:
                builtin.close()
        return tuple(kept)

    def _backend_runtime_plugins(self, *, data_dir: Path | None) -> tuple[RuntimePlugin, ...]:
        candidates: list[RuntimePlugin] = []
        if self.embedder is not None:
            candidates.append(EmbeddingBackendPlugin(self.embedder, owns_backend=False))
        if self.answerer is not None:
            candidates.append(GenerationBackendPlugin(self.answerer, owns_backend=False))
        if self.reranker is not None:
            candidates.append(
                RerankerReadPolicyPlugin(self.reranker, data_dir=data_dir, owns_backend=False)
            )
        if self.vision_describer is not None:
            candidates.append(
                VisionCaptionPlugin(self.vision_describer, data_dir=data_dir, owns_backend=False)
            )
        candidates.extend(self._perception_runtime_plugins())
        return tuple(candidates)

    def unified_runtime_plugins(self, *, data_dir: Path | None = None) -> tuple[RuntimePlugin, ...]:
        """Adapt every configured capability slot and extension into unified RuntimePlugin instances."""
        adapted: list[RuntimePlugin] = []
        seen_ids: set[str] = set()
        for item in (
            *self.plugins,
            *self.stream_plugins,
            *self.read_policies,
            *self._backend_runtime_plugins(data_dir=data_dir),
        ):
            pid = item.manifest.plugin_id
            if pid not in seen_ids:
                seen_ids.add(pid)
                adapted.append(item)
        return tuple(adapted)


def validate_runtime_plugins(
    stream_plugins: tuple[OmniPlugin, ...],
    read_policies: tuple[ReadPolicyPlugin, ...],
    plugins: tuple[RuntimePlugin, ...] = (),
) -> None:
    """Validate declarative plugin sequences before opening storage."""
    for plugin in stream_plugins:
        if not isinstance(plugin, OmniPlugin):
            raise ValidationError("plugins.stream_plugins must implement OmniPlugin")
    for policy in read_policies:
        if not isinstance(policy, ReadPolicyPlugin):
            raise ValidationError("plugins.read_policies must implement ReadPolicyPlugin")
    for item in plugins:
        if not isinstance(item, RuntimePlugin):
            raise ValidationError("plugins.plugins entries must implement RuntimePlugin")
