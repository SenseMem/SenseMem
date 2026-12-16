"""Explicit capability composition and unified runtime ABI adapters for Memory."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    OmniPlugin,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ReadContext,
    ReadPolicyPlugin,
    ReadProposal,
    RuntimePlugin,
    TriggerTier,
)
from sensemem.records import SearchHit
from sensemem.types import AnswerPolicy, Modality

EMBEDDING_PLUGIN_ID = "sensemem.model.embedding"
GENERATION_PLUGIN_ID = "sensemem.model.generation"
RERANKER_PLUGIN_ID = "sensemem.model.reranker"
VISION_PLUGIN_ID = "sensemem.model.vision"


class EmbeddingBackendPlugin:
    """Adapt an EmbeddingBackend to the unified EmbeddingPlugin ABI."""

    def __init__(self, backend: EmbeddingBackend, *, owns_backend: bool = False) -> None:
        self._backend = backend
        self._owns_backend = bool(owns_backend)
        self._manifest = PluginManifest(
            plugin_id=EMBEDDING_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"embedding.encode"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"hot_path", "seal_time", "lazy_read_time"}),
            isolation="inline",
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

    def embed(
        self, items: Sequence[object], *, task: str = "document"
    ) -> tuple[tuple[float, ...], ...]:
        embed_task = (
            EmbedTask.QUERY if task in {"query", EmbedTask.QUERY.value} else EmbedTask.DOCUMENT
        )
        inputs: list[ModelInput] = []
        for item in items:
            if isinstance(item, ModelInput):
                inputs.append(item)
            elif isinstance(item, str):
                inputs.append(ModelInput(text=item))
            else:
                raise ValidationError("embedding plugin inputs must be ModelInput or str")
        vectors = self._backend.embed(inputs, task=embed_task)
        return tuple(tuple(float(v) for v in vec) for vec in vectors)

    def close(self) -> None:
        if self._owns_backend:
            self._backend.close()


class GenerationBackendPlugin:
    """Adapt a GenerationBackend to the unified GenerationPlugin ABI."""

    def __init__(self, backend: GenerationBackend, *, owns_backend: bool = False) -> None:
        self._backend = backend
        self._owns_backend = bool(owns_backend)
        self._manifest = PluginManifest(
            plugin_id=GENERATION_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"generation.answer"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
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

    def generate(
        self, prompt: object, hits: Sequence[object], *, answer_policy: str = "strict"
    ) -> object:
        q_input = prompt if isinstance(prompt, ModelInput) else ModelInput(text=str(prompt))
        typed_hits = tuple(item for item in hits if isinstance(item, SearchHit))
        policy = cast(AnswerPolicy, answer_policy)
        routed = (
            self._backend.select(q_input, typed_hits)
            if isinstance(self._backend, GenerationRoutingBackend)
            else self._backend
        )
        return routed.answer(q_input, typed_hits, answer_policy=policy)

    def close(self) -> None:
        if self._owns_backend:
            self._backend.close()


class RerankerReadPolicyPlugin:
    """Adapt a RerankingBackend to the unified ReadPolicyPlugin ABI."""

    def __init__(self, backend: RerankingBackend, *, owns_backend: bool = False) -> None:
        self._backend = backend
        self._owns_backend = bool(owns_backend)
        self._manifest = PluginManifest(
            plugin_id=RERANKER_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"read_policy.rerank"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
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

    def rank(self, context: ReadContext) -> ReadProposal:
        if (
            not context.query_text.strip()
            or len(context.candidates) <= 1
            or Modality.TEXT not in self._backend.reranking_capabilities
        ):
            return ReadProposal(ranked_scores=())
        doc_inputs = [
            ModelInput(text=summary)
            for cand in context.candidates
            if (summary := cand.summary.strip())
        ]
        valid_ids = [cand.span_id for cand in context.candidates if cand.summary.strip()]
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
            trigger_tiers=frozenset({"seal_time", "idle_backfill", "lazy_read_time"}),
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
        return tuple(
            builtin
            for builtin in default_builtin_plugins(
                transcriber=self.transcriber,
                face_analyzer=self.face_analyzer,
            )
            if builtin.manifest.plugin_id in wanted_ids
        )

    def _backend_runtime_plugins(self, *, data_dir: Path | None) -> tuple[RuntimePlugin, ...]:
        candidates: list[RuntimePlugin] = []
        if self.embedder is not None:
            candidates.append(EmbeddingBackendPlugin(self.embedder, owns_backend=False))
        if self.answerer is not None:
            candidates.append(GenerationBackendPlugin(self.answerer, owns_backend=False))
        if self.reranker is not None:
            candidates.append(RerankerReadPolicyPlugin(self.reranker, owns_backend=False))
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
