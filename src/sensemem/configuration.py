"""Typed declarative composition over SenseMem's existing backend protocols."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self, TypeVar, cast, overload, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SecretStr,
    StringConstraints,
    Tag,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic import (
    ValidationError as PydanticValidationError,
)

from sensemem._resources import Closable, close_quietly, present_resources, unique_resources
from sensemem._validation import absolute_http_url, server_base_url
from sensemem.builtin_plugins.agentic_identity import AgenticIdentityPlugin
from sensemem.builtin_plugins.doa import DoAPlugin, MicArrayGeometry
from sensemem.builtin_plugins.face import FacePlugin
from sensemem.builtin_plugins.grounding import GroundingPlugin
from sensemem.builtin_plugins.ocr import OCRPlugin
from sensemem.builtin_plugins.policies import (
    AdaptiveSpanCutter,
    AdaptiveSpanCutterPolicyPlugin,
    BLCICMRConsolidationPlugin,
    PhaseVoIGatePolicyPlugin,
    PredicateTieredConflictPolicyPlugin,
    SalienceKVPagerPolicyPlugin,
)
from sensemem.builtin_plugins.visual_surprise import VisualSurprisePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin, _SpeechAnalyzeCallable
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.gazetteer import (
    DEFAULT_GAZETTEER_BUDGET_CHARS,
    DEFAULT_GAZETTEER_LIMIT,
    DEFAULT_GAZETTEER_RADIUS_M,
    OfflineGazetteer,
)
from sensemem.infrastructure.local.source_metadata import GazetteerEnricher
from sensemem.kernel.answer_evidence import EvidenceGeneration
from sensemem.models._openai_protocol import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GENERATION_MODEL,
    DEFAULT_TRANSCRIPTION_MODEL,
)
from sensemem.models.base import (
    EmbeddingBackend,
    FaceBackend,
    GenerationBackend,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
)
from sensemem.models.funasr import FunASRTranscriber
from sensemem.models.openai_completion import OpenAICompletion
from sensemem.models.openai_embedding import OpenAIEmbedder
from sensemem.models.openai_speech import OpenAITranscriber
from sensemem.models.opencv_face import OpenCVFaceAnalyzer
from sensemem.models.qwen3_vl_reranking import Qwen3VLReranker
from sensemem.models.routing import EmbeddingRouter, GenerationRouter
from sensemem.models.sentence_transformers import (
    SentenceTransformersEmbedder,
    SentenceTransformersReranker,
)
from sensemem.models.vllm_reranking import VLLMReranker
from sensemem.plugin_abi import (
    DEFAULT_DEVICE_PROFILE,
    AgentToolPlugin,
    DeviceProfile,
    DeviceProfileConfig,
    EmbeddingPlugin,
    GenerationPlugin,
    OmniPlugin,
    PolicyPlugin,
    ReadPolicyPlugin,
    RuntimePlugin,
)
from sensemem.plugins import MemoryPlugins
from sensemem.settings import MemorySettings
from sensemem.types import ConsolidationMode, Modality

MAX_IMAGE_PIXELS = 64_000_000
DEFAULT_GENERATION_ANSWER_STYLE: Literal["default", "concise"] = "default"
DEFAULT_GENERATION_ANSWER_FORMAT: Literal["text", "structured"] = "text"
DEFAULT_IMAGE_SOURCE_PROSE: Literal["include", "context_when_supplied"] = "include"
DEFAULT_SOURCE_METADATA_KEY = "source_id"
DEFAULT_VIDEO_LIMIT = 8
DEFAULT_MEDIA_MAX_TOKENS = 8192
DEFAULT_VISION_VIDEO_FRAMES = 4

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_PositiveFloat = Annotated[float, Field(strict=True, gt=0)]
_PositiveInt = Annotated[int, Field(strict=True, gt=0)]
_NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
_Temperature = Annotated[float, Field(strict=True, ge=0, le=2)]
_Seed = Annotated[int, Field(strict=True, ge=0, lt=2**63)]
_UnitInterval = Annotated[float, Field(strict=True, ge=0, le=1)]
_ImageMaxPixels = Annotated[int, Field(strict=True, ge=1, le=MAX_IMAGE_PIXELS)]
_DISCRIMINATED_SLOTS = frozenset({"embedding", "reranking", "speech"})


class PluginFactory(Protocol):
    def __call__(self, options: Mapping[str, object], /) -> Closable: ...


_ConfigT = TypeVar("_ConfigT", bound=BaseModel)
_ProviderT = TypeVar("_ProviderT")
_CapabilityT = TypeVar("_CapabilityT")


class _ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    @field_serializer("modalities", check_fields=False, when_used="json")
    def _sorted_modalities(self, modalities: frozenset[Modality] | None) -> list[str] | None:
        # Serialized configurations enter benchmark cache and resume identities.
        return None if modalities is None else sorted(modality.value for modality in modalities)


class _OpenAIConfig(_ConfigModel):
    provider: Literal["openai"]
    base_url: _Text | None = None
    # Each OpenAI-compatible slot builds its own client, so each needs its own credential:
    # without this field a composition pointing embedding at a local server and generation at a
    # hosted one could only ever present the single key OPENAI_API_KEY names. SecretStr keeps
    # the value out of model_dump, repr, and therefore out of anything that serialises a
    # configuration. Leaving it unset falls back to the SDK's own environment lookup.
    api_key: SecretStr | None = None
    timeout: _PositiveFloat | None = None
    max_retries: _NonNegativeInt | None = None

    @field_validator("base_url")
    @classmethod
    def _absolute_http_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not absolute_http_url(value):
            raise ValueError("base_url must be an absolute HTTP or HTTPS URL")
        return value


class OpenAIEmbeddingConfig(_OpenAIConfig):
    model: _Text = DEFAULT_EMBEDDING_MODEL
    dimension: _PositiveInt = DEFAULT_EMBEDDING_DIMENSION
    space: _Text | None = None
    routes: tuple[EmbeddingProviderConfig, ...] = ()
    # An OpenAI-compatible server may host a multimodal embedding model. Declaring which
    # modalities it accepts is what lets routing send image, video, and audio memories to it
    # instead of failing the write; messages is the request shape those servers read media
    # parts from. Both already existed on the backend and were unreachable from configuration.
    # At least one: an empty set declares a model that can embed nothing, which builds a Memory
    # whose every write fails with "does not support: text". Configuration rejects out-of-range
    # values rather than deferring them to the first add.
    modalities: Annotated[frozenset[Modality], Field(min_length=1)] = frozenset({Modality.TEXT})
    request_format: Literal["input", "messages"] = "input"
    image_max_pixels: _ImageMaxPixels | None = None


class SentenceTransformersEmbeddingConfig(_ConfigModel):
    provider: Literal["sentence-transformers"]
    model: _Text
    revision: _Text | None = None
    dimension: _PositiveInt | None = None
    device: _Text | None = None
    batch_size: _PositiveInt = 32
    dtype: Literal["auto", "float32", "bfloat16"] = "auto"
    modalities: Annotated[frozenset[Modality], Field(min_length=1)] | None = None
    routes: tuple[EmbeddingProviderConfig, ...] = ()


class SentenceTransformersRerankingConfig(_ConfigModel):
    provider: Literal["sentence-transformers"]
    model: _Text
    revision: _Text | None = None
    device: _Text | None = None
    batch_size: _PositiveInt = 32
    max_length: _PositiveInt = 1024


class Qwen3VLRerankingConfig(_ConfigModel):
    provider: Literal["qwen3-vl"]
    model: _Text
    revision: _Text | None = None
    device: Literal["cuda"] | None = None
    batch_size: _PositiveInt = 32
    max_length: _PositiveInt = 8192
    gpu_memory_utilization: Annotated[float, Field(strict=True, gt=0, le=1)] = 0.9
    image_limit: _PositiveInt = 8
    video_limit: _PositiveInt = 2
    image_max_pixels: _PositiveInt = 262144
    video_frames: Annotated[int, Field(strict=True, ge=2, le=64)] = 8
    video_cache_bytes: _NonNegativeInt = 268435456


class VLLMRerankingConfig(_ConfigModel):
    provider: Literal["vllm"]
    model: _Text
    base_url: _Text
    api_key: SecretStr | None = None
    timeout: _PositiveFloat = 60.0
    batch_size: _PositiveInt = 32
    request_concurrency: _PositiveInt = 32
    media_candidates: _PositiveInt | None = None
    media_weight: Annotated[float, Field(strict=True, gt=0, le=1)] = 0.5
    modalities: Annotated[
        frozenset[Literal[Modality.TEXT, Modality.IMAGE, Modality.VIDEO]], Field(min_length=1)
    ] = frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO})

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return server_base_url(value)


class _OpenAICompletionConfig(_OpenAIConfig):
    """Knobs OpenAICompletion reads for any chat-completion role."""

    model: _Text = DEFAULT_GENERATION_MODEL
    modalities: frozenset[Modality] = frozenset({Modality.TEXT})
    temperature: _Temperature | None = None
    seed: _Seed | None = None
    max_tokens: _PositiveInt | None = None
    response_format: Literal["json_object", "json_schema"] = "json_schema"
    store: Annotated[bool, Field(strict=True)] = False
    extra_body: Mapping[str, object] | None = None
    stream: bool = False


class OfflineGazetteerConfig(_ConfigModel):
    """An explicitly pinned external-world map resource used only while answering."""

    index_path: Path
    index_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$", strict=True)]
    radius_m: Annotated[float, Field(strict=True, gt=0, le=DEFAULT_GAZETTEER_RADIUS_M)] = (
        DEFAULT_GAZETTEER_RADIUS_M
    )
    limit: Annotated[int, Field(strict=True, ge=1, le=DEFAULT_GAZETTEER_LIMIT)] = (
        DEFAULT_GAZETTEER_LIMIT
    )
    budget_chars: _PositiveInt = DEFAULT_GAZETTEER_BUDGET_CHARS


class OpenAIGenerationConfig(_OpenAICompletionConfig):
    routes: tuple[OpenAIGenerationConfig, ...] = ()
    request_max_bytes: _PositiveInt | None = None
    answer_style: Literal["default", "concise"] = DEFAULT_GENERATION_ANSWER_STYLE
    answer_format: Literal["text", "structured"] = DEFAULT_GENERATION_ANSWER_FORMAT
    image_source_prose: Literal["include", "context_when_supplied"] = DEFAULT_IMAGE_SOURCE_PROSE
    evidence_operation_tool: Annotated[bool, Field(strict=True)] = False
    source_metadata_key: _Text = DEFAULT_SOURCE_METADATA_KEY
    image_max_pixels: _ImageMaxPixels | None = None
    video_limit: _PositiveInt | None = DEFAULT_VIDEO_LIMIT
    # Below this duration a video is answered as four ordered stills instead. The option already
    # existed on OpenAICompletion and was unreachable from configuration, which left every caller
    # that builds its models from a file -- the benchmark harness included -- unable to set the
    # floor its endpoint needs. Answer-only, like video_limit.
    min_video_seconds: _PositiveFloat | None = None
    audio_data_url: Annotated[bool, Field(strict=True)] = False
    media_policy: Literal["all", "on_demand"] = "all"
    media_max_items: Annotated[int, Field(strict=True, ge=1, le=8)] = 2
    media_max_tokens: _PositiveInt = DEFAULT_MEDIA_MAX_TOKENS
    offline_gazetteer: OfflineGazetteerConfig | None = None

    @model_validator(mode="after")
    def _evidence_operation_answer_format(self) -> Self:
        if self.evidence_operation_tool and self.answer_format != "text":
            raise ValueError("evidence_operation_tool requires answer_format='text'")
        return self


class OpenAIVisionConfig(_OpenAICompletionConfig):
    """Chat-completion knobs for the adapter that captions visual memories for the text index.

    A memory whose content is one image has no words, so its full-text document is empty and the
    lexical half of retrieval cannot reach it however good the embedder is. This slot pays one
    chat completion per write batch to derive that text; the caption is unioned into the indexed
    document beside whatever the caller wrote, never substituted for it, and the asset is still
    embedded natively. Leaving the slot out keeps the write path exactly as cheap as it is today:
    no describer is constructed, and the derived-text branch returns its input unchanged.

    Separate from generation because captioning usually wants a smaller model than answering and
    because configuring an answerer must never start spending on writes. modalities is the visual
    capability set and accepts only image and video; an asset outside it is left undescribed.
    Video is described from four ordered stills decoded locally rather than by uploading the clip,
    so it costs four image parts per memory; that is why the default is image alone.
    """

    modalities: Annotated[frozenset[Modality], Field(min_length=1)] = frozenset({Modality.IMAGE})
    video_frames: Annotated[int, Field(strict=True, ge=2, le=64)] = DEFAULT_VISION_VIDEO_FRAMES
    image_max_pixels: _ImageMaxPixels | None = None

    @field_validator("modalities")
    @classmethod
    def _visual_modalities_only(cls, value: frozenset[Modality]) -> frozenset[Modality]:
        # Memory rejects the same set at construction. Rejecting it here means a host that
        # validates a document before opening storage sees it too.
        if value - {Modality.IMAGE, Modality.VIDEO}:
            raise ValueError("must contain only image or video")
        return value


class OpenAITranscriptionConfig(_OpenAIConfig):
    model: _Text = DEFAULT_TRANSCRIPTION_MODEL
    space: _Text | None = None


class FunASRSpeechConfig(_ConfigModel):
    provider: Literal["funasr"]
    device: _Text = "auto"
    ncpu: _PositiveInt = 4
    vad_device: _Text | None = None
    speaker_device: _Text | None = None


class OpenCVFaceConfig(_ConfigModel):
    provider: Literal["opencv"]
    detector_model: Path
    recognizer_model: Path
    score_threshold: _UnitInterval = 0.9
    nms_threshold: _UnitInterval = 0.3
    top_k: _PositiveInt = 5000
    frame_interval_ms: _PositiveInt = 1000
    max_video_frames: _PositiveInt = 300


EmbeddingProviderConfig = Annotated[
    OpenAIEmbeddingConfig | SentenceTransformersEmbeddingConfig,
    Field(discriminator="provider"),
]
OpenAIEmbeddingConfig.model_rebuild()
SentenceTransformersEmbeddingConfig.model_rebuild()
RerankingProviderConfig = Annotated[
    SentenceTransformersRerankingConfig | Qwen3VLRerankingConfig | VLLMRerankingConfig,
    Field(discriminator="provider"),
]
SpeechProviderConfig = Annotated[
    OpenAITranscriptionConfig | FunASRSpeechConfig,
    Field(discriminator="provider"),
]


class PluginConfig(_ConfigModel):
    """A named bundled or application factory, with factory-owned options."""

    factory: _Text
    options: Mapping[str, object] = Field(default_factory=dict)


def _declaration_kind(value: object) -> str:
    if isinstance(value, PluginConfig) or (isinstance(value, Mapping) and "factory" in value):
        return "factory"
    return "provider"


ProviderOrFactory = Annotated[
    Annotated[_ConfigT, Tag("provider")] | Annotated[PluginConfig, Tag("factory")],
    Discriminator(_declaration_kind),
]


class MemorySpec(_ConfigModel):
    """One declarative shape for bundled providers and host-registered factories."""

    data_dir: Path = Path(".sensemem")
    embedding: ProviderOrFactory[EmbeddingProviderConfig] | None = None
    embedding_routes: tuple[ProviderOrFactory[EmbeddingProviderConfig], ...] = ()
    generation: ProviderOrFactory[OpenAIGenerationConfig] | None = None
    reranking: ProviderOrFactory[RerankingProviderConfig] | None = None
    vision: ProviderOrFactory[OpenAIVisionConfig] | None = None
    speech: ProviderOrFactory[SpeechProviderConfig] | None = None
    stream_plugins: tuple[PluginConfig, ...] = ()
    read_policies: tuple[PluginConfig, ...] = ()
    plugins: tuple[PluginConfig, ...] = ()
    device_profile: DeviceProfile | DeviceProfileConfig | None = None
    settings: MemorySettings = Field(default_factory=MemorySettings)


@dataclass(frozen=True, slots=True)
class MemoryComposition:
    """Constructed plugins and settings whose resources the caller owns.

    Close the composition unless its plugins are transferred to a Memory instance.
    Building this value does not open local storage.
    """

    data_dir: Path
    plugins: MemoryPlugins
    settings: MemorySettings

    def close(self) -> None:
        """Release constructed plugins, including resources shared across slots."""
        failures: list[Exception] = []
        for resource in unique_resources(present_resources(self.plugins)):
            try:
                resource.close()
            except Exception as error:
                failures.append(error)
        if failures:
            raise failures[0]


def build_memory_composition(
    spec: MemorySpec | Mapping[str, object],
    *,
    factories: Mapping[str, PluginFactory] | None = None,
) -> MemoryComposition:
    """Validate a specification and construct its plugins without opening storage.

    Provider construction may load models and allocate clients. The caller must close the
    returned composition or transfer its plugins to a Memory instance.
    """
    config = _validated_config(spec)
    catalog = _builtin_factories()
    if factories:
        if factories.keys() & catalog.keys():
            raise ValidationError("application factories cannot replace bundled factories")
        catalog.update(factories)
    resources: list[Closable] = []
    with ExitStack() as cleanup:
        cleanup.callback(lambda: close_quietly(*resources))
        embedder: EmbeddingBackend | None = None
        if config.embedding is not None:
            embedder = (
                cast(
                    EmbeddingBackend,
                    _registered_plugin(config.embedding, catalog, (EmbeddingBackend,), resources),
                )
                if isinstance(config.embedding, PluginConfig)
                else _track(_build_embedding(config.embedding), resources)
            )
            if config.embedding_routes:
                route_embedders = [embedder]
                for route_spec in config.embedding_routes:
                    route_backend = (
                        cast(
                            EmbeddingBackend,
                            _registered_plugin(route_spec, catalog, (EmbeddingBackend,), resources),
                        )
                        if isinstance(route_spec, PluginConfig)
                        else _track(_build_embedding(route_spec), resources)
                    )
                    route_embedders.append(route_backend)
                embedder = EmbeddingRouter(route_embedders)
        elif config.embedding_routes:
            raise ValidationError("embedding_routes requires an embedding configuration")
        answerer = _resolve_slot(
            _build_generation, config.generation, catalog, (GenerationBackend,), resources
        )
        transcriber = (
            None
            if config.speech is None
            else cast(
                SpeechBackend | TranscriptionBackend,
                _registered_plugin(
                    config.speech, catalog, (SpeechBackend, TranscriptionBackend), resources
                ),
            )
            if isinstance(config.speech, PluginConfig)
            else _track(_build_speech(config.speech), resources)
        )
        vision = _resolve_slot(
            _build_vision, config.vision, catalog, (VisionDescriptionBackend,), resources
        )
        reranker = (
            None
            if config.reranking is None
            else cast(
                RerankingBackend,
                _registered_plugin(config.reranking, catalog, (RerankingBackend,), resources),
            )
            if isinstance(config.reranking, PluginConfig)
            else _track(_build_reranking(config.reranking), resources)
        )
        stream_plugins = tuple(
            cast(
                OmniPlugin,
                _registered_plugin(item, catalog, (OmniPlugin,), resources),
            )
            for item in config.stream_plugins
        )
        read_policies = tuple(
            cast(
                ReadPolicyPlugin,
                _registered_plugin(item, catalog, (ReadPolicyPlugin,), resources),
            )
            for item in config.read_policies
        )
        runtime_plugins = tuple(
            cast(
                RuntimePlugin,
                _registered_plugin(
                    item,
                    catalog,
                    (
                        OmniPlugin,
                        AgentToolPlugin,
                        PolicyPlugin,
                        ReadPolicyPlugin,
                        EmbeddingPlugin,
                        GenerationPlugin,
                    ),
                    resources,
                ),
            )
            for item in config.plugins
        )
        plugins = MemoryPlugins(
            embedder=embedder,
            answerer=answerer,
            transcriber=transcriber,
            vision_describer=vision,
            reranker=reranker,
            stream_plugins=stream_plugins,
            read_policies=read_policies,
            plugins=runtime_plugins,
        )
        cleanup.pop_all()
    if (
        config.device_profile is not None
        and config.settings.device_profile != DEFAULT_DEVICE_PROFILE
        and config.settings.device_profile != config.device_profile
    ):
        raise ValidationError(
            "conflicting device_profile specified on both MemorySpec and MemorySpec.settings"
        )
    resolved_settings = (
        replace(config.settings, device_profile=config.device_profile)
        if config.device_profile is not None
        else config.settings
    )
    return MemoryComposition(config.data_dir, plugins, resolved_settings)


def _track(plugin: _CapabilityT, resources: list[Closable]) -> _CapabilityT:
    resources.append(cast(Closable, plugin))
    return plugin


def _resolve_slot(
    build: Callable[[_ProviderT], _CapabilityT],
    declared: _ProviderT | PluginConfig | None,
    catalog: Mapping[str, PluginFactory],
    expected: tuple[type[object], ...],
    resources: list[Closable],
) -> _CapabilityT | None:
    if declared is None:
        return None
    if isinstance(declared, PluginConfig):
        return cast(_CapabilityT, _registered_plugin(declared, catalog, expected, resources))
    return _track(build(declared), resources)


def _registered_plugin(
    config: PluginConfig,
    factories: Mapping[str, PluginFactory],
    expected: tuple[type[object], ...],
    resources: list[Closable],
) -> Closable:
    factory = factories.get(config.factory)
    if factory is None:
        raise ValidationError(f"unregistered plugin factory: {config.factory}")
    plugin = factory(config.options)
    resources.append(plugin)
    if not isinstance(plugin, expected):
        raise ValidationError(
            f"plugin factory {config.factory} returned an incompatible capability"
        )
    return plugin


def _opt_int(opts: Mapping[str, object], key: str, default: int) -> int:
    if key not in opts:
        return default
    raw = opts[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValidationError(f"{key} must be an integer")
    return raw


def _opt_float(opts: Mapping[str, object], key: str, default: float) -> float:
    if key not in opts:
        return default
    raw = opts[key]
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValidationError(f"{key} must be a number")
    return float(raw)


def _opt_bool(opts: Mapping[str, object], key: str, default: bool) -> bool:
    if key not in opts:
        return default
    raw = opts[key]
    if not isinstance(raw, bool):
        raise ValidationError(f"{key} must be a boolean")
    return raw


def _opt_consolidation_mode(opts: Mapping[str, object]) -> ConsolidationMode:
    if "mode" not in opts:
        return "fan_ward"
    raw = opts["mode"]
    if raw == "fan_ward":
        return "fan_ward"
    if raw == "ward":
        return "ward"
    if raw == "cosine":
        return "cosine"
    raise ValidationError("mode must be one of 'fan_ward', 'ward', or 'cosine'")


def _build_span_cutter_policy(opts: Mapping[str, object]) -> AdaptiveSpanCutterPolicyPlugin:
    cutter = AdaptiveSpanCutter(
        min_window_ns=_opt_int(opts, "min_window_ns", 2_000_000_000),
        max_window_ns=_opt_int(opts, "max_window_ns", 15_000_000_000),
        soft_cut_min_ns=_opt_int(opts, "soft_cut_min_ns", 5_000_000_000),
        visual_z_threshold=_opt_float(opts, "visual_z_threshold", 8.0),
    )
    return AdaptiveSpanCutterPolicyPlugin(cutter)


def _build_consolidation_policy(opts: Mapping[str, object]) -> BLCICMRConsolidationPlugin:
    return BLCICMRConsolidationPlugin(
        max_causes=_opt_int(opts, "max_causes", 64),
        mode=_opt_consolidation_mode(opts),
        context_rho=_opt_float(opts, "context_rho", 0.65),
        context_weight=_opt_float(opts, "context_weight", 0.20),
        transition_weight=_opt_float(opts, "transition_weight", 0.12),
        contiguity_radius=_opt_int(opts, "contiguity_radius", 1),
        contiguity_anchors=_opt_int(opts, "contiguity_anchors", 6),
        lag_window=_opt_int(opts, "lag_window", 5),
        lag_decay=_opt_float(opts, "lag_decay", 0.7),
        backward_ratio=_opt_float(opts, "backward_ratio", 0.6),
    )


def _validate_allowed_keys(
    opts: Mapping[str, object], allowed: frozenset[str], factory_name: str
) -> None:
    unknown = sorted(set(opts) - allowed)
    if unknown:
        raise ValidationError(f"unsupported options for {factory_name}: {', '.join(unknown)}")


def _opt_optional_str(opts: Mapping[str, object], key: str) -> str | None:
    if key not in opts or opts[key] is None:
        return None
    raw = opts[key]
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError(f"{key} must be a non-empty string")
    return raw.strip()


def _opt_float_mapping(opts: Mapping[str, object], key: str) -> dict[str, float] | None:
    if key not in opts or opts[key] is None:
        return None
    raw = opts[key]
    if not isinstance(raw, Mapping):
        raise ValidationError(f"{key} must be a mapping")
    parsed: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValidationError(f"{key} keys must be non-empty strings")
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise ValidationError(f"{key}[{k!r}] must be a number")
        parsed[k] = float(v)
    return parsed


def _opt_vector_mapping(opts: Mapping[str, object], key: str) -> dict[str, list[float]] | None:
    if key not in opts or opts[key] is None:
        return None
    raw = opts[key]
    if not isinstance(raw, Mapping):
        raise ValidationError(f"{key} must be a mapping")
    parsed: dict[str, list[float]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValidationError(f"{key} keys must be non-empty strings")
        if not isinstance(v, Sequence) or isinstance(v, str | bytes):
            raise ValidationError(f"{key}[{k!r}] must be a numeric sequence")
        vec: list[float] = []
        for item in v:
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise ValidationError(f"{key}[{k!r}] must contain only numbers")
            vec.append(float(item))
        parsed[k] = vec
    return parsed


_FACE_BACKEND_KEYS = frozenset(
    {
        "detector_model",
        "recognizer_model",
        "score_threshold",
        "nms_threshold",
        "top_k",
        "frame_interval_ms",
        "max_video_frames",
    }
)
_FACE_PLUGIN_KEYS = frozenset(
    {
        "gallery",
        "similarity_threshold",
        "open_set_clustering",
        "camera_fov_deg",
        "embedding_space_id",
        "provider",
        *_FACE_BACKEND_KEYS,
    }
)
_VOICEPRINT_BACKEND_KEYS = frozenset({"device", "ncpu", "vad_device", "speaker_device"})
_VOICEPRINT_PLUGIN_KEYS = frozenset(
    {
        "voice_gallery_f0",
        "embedding_gallery",
        "similarity_threshold",
        "open_set_clustering",
        "emit_copresence",
        "sample_rate_hz",
        "frame_size",
        "f0_tolerance_ratio",
        "min_voiced_frames",
        "min_rms",
        "min_autocorr",
        "embedding_space_id",
        "provider",
        *_VOICEPRINT_BACKEND_KEYS,
    }
)
_DOA_PLUGIN_KEYS = frozenset(
    {
        "layout",
        "radius_m",
        "spacing_m",
        "sample_rate_hz",
        "camera_fov_deg",
        "camera_boresight_deg",
        "max_sources",
        "min_rms",
    }
)


def _build_face_plugin(opts: Mapping[str, object]) -> FacePlugin:
    _validate_allowed_keys(opts, _FACE_PLUGIN_KEYS, "sensemem.plugin.face")
    backend: FaceBackend | None = None
    if "provider" in opts:
        provider = opts["provider"]
        if provider != "opencv":
            raise ValidationError(f"unsupported face plugin provider: {provider!r}")
        backend_opts = {k: opts[k] for k in _FACE_BACKEND_KEYS if k in opts}
        try:
            cfg = OpenCVFaceConfig.model_validate({"provider": "opencv", **backend_opts})
        except PydanticValidationError:
            raise ValidationError("invalid opencv face plugin options") from None
        backend = _build_face(cfg)
    elif any(k in opts for k in _FACE_BACKEND_KEYS):
        raise ValidationError("face backend options require provider='opencv'")
    return FacePlugin(
        gallery=_opt_vector_mapping(opts, "gallery"),
        backend=backend,
        owns_backend=backend is not None,
        similarity_threshold=_opt_float(opts, "similarity_threshold", 0.6),
        open_set_clustering=_opt_bool(opts, "open_set_clustering", True),
        camera_fov_deg=_opt_float(opts, "camera_fov_deg", 90.0),
        embedding_space_id=_opt_optional_str(opts, "embedding_space_id"),
    )


def _build_voiceprint_plugin(opts: Mapping[str, object]) -> VoiceprintPlugin:
    _validate_allowed_keys(opts, _VOICEPRINT_PLUGIN_KEYS, "sensemem.plugin.voiceprint")
    backend: _SpeechAnalyzeCallable | None = None
    if "provider" in opts:
        provider = opts["provider"]
        if provider != "funasr":
            raise ValidationError(f"unsupported voiceprint plugin provider: {provider!r}")
        backend_opts = {k: opts[k] for k in _VOICEPRINT_BACKEND_KEYS if k in opts}
        try:
            cfg = FunASRSpeechConfig.model_validate({"provider": "funasr", **backend_opts})
        except PydanticValidationError:
            raise ValidationError("invalid funasr voiceprint plugin options") from None
        speech = _build_speech(cfg)
        if not isinstance(speech, _SpeechAnalyzeCallable):
            close_quietly(speech)
            raise ValidationError("voiceprint provider must implement analyze(assets)")
        backend = speech
    elif any(k in opts for k in _VOICEPRINT_BACKEND_KEYS):
        raise ValidationError("voiceprint backend options require provider='funasr'")
    return VoiceprintPlugin(
        voice_gallery_f0=_opt_float_mapping(opts, "voice_gallery_f0"),
        embedding_gallery=_opt_vector_mapping(opts, "embedding_gallery"),
        backend=backend,
        owns_backend=backend is not None,
        emit_copresence=_opt_bool(opts, "emit_copresence", True),
        sample_rate_hz=_opt_float(opts, "sample_rate_hz", 8000.0),
        frame_size=_opt_int(opts, "frame_size", 800),
        f0_tolerance_ratio=_opt_float(opts, "f0_tolerance_ratio", 0.12),
        similarity_threshold=_opt_float(opts, "similarity_threshold", 0.6),
        open_set_clustering=_opt_bool(opts, "open_set_clustering", True),
        min_voiced_frames=_opt_int(opts, "min_voiced_frames", 3),
        min_rms=_opt_float(opts, "min_rms", 0.01),
        min_autocorr=_opt_float(opts, "min_autocorr", 0.45),
        embedding_space_id=_opt_optional_str(opts, "embedding_space_id"),
    )


def _build_doa_plugin(opts: Mapping[str, object]) -> DoAPlugin:
    _validate_allowed_keys(opts, _DOA_PLUGIN_KEYS, "sensemem.plugin.doa")
    layout = opts.get("layout", "circular")
    sample_rate_hz = _opt_int(opts, "sample_rate_hz", 16_000)
    camera_fov_deg = _opt_float(opts, "camera_fov_deg", 90.0)
    camera_boresight_deg = _opt_float(opts, "camera_boresight_deg", 0.0)
    if layout == "circular":
        geometry = MicArrayGeometry.desktop_circular_4mic(
            radius_m=_opt_float(opts, "radius_m", 0.045),
            sample_rate_hz=sample_rate_hz,
            camera_fov_deg=camera_fov_deg,
            camera_boresight_deg=camera_boresight_deg,
        )
    elif layout == "linear":
        geometry = MicArrayGeometry.desktop_linear_4mic(
            spacing_m=_opt_float(opts, "spacing_m", 0.04),
            sample_rate_hz=sample_rate_hz,
            camera_fov_deg=camera_fov_deg,
            camera_boresight_deg=camera_boresight_deg,
        )
    else:
        raise ValidationError("layout must be 'circular' or 'linear'")
    return DoAPlugin(
        geometry=geometry,
        max_sources=_opt_int(opts, "max_sources", 2),
        min_rms=_opt_float(opts, "min_rms", 0.005),
    )


def _builtin_factories() -> dict[str, PluginFactory]:
    """Create an instance-local catalog; bundled factories follow the application contract."""

    def configured(
        schema: type[_ConfigT],
        build: Callable[[_ConfigT], Closable],
        provider: str | None = None,
    ) -> PluginFactory:
        def factory(options: Mapping[str, object]) -> Closable:
            values = dict(options) if provider is None else {"provider": provider, **options}
            try:
                declared = schema.model_validate(values)
            except PydanticValidationError:
                raise ValidationError("invalid bundled plugin options") from None
            return build(declared)

        return factory

    return {
        "sensemem.embedding.openai": configured(OpenAIEmbeddingConfig, _build_embedding, "openai"),
        "sensemem.embedding.sentence-transformers": configured(
            SentenceTransformersEmbeddingConfig, _build_embedding, "sentence-transformers"
        ),
        "sensemem.generation.openai": configured(
            OpenAIGenerationConfig, _build_generation, "openai"
        ),
        "sensemem.vision.openai": configured(OpenAIVisionConfig, _build_vision, "openai"),
        "sensemem.speech.openai": configured(OpenAITranscriptionConfig, _build_speech, "openai"),
        "sensemem.speech.funasr": configured(FunASRSpeechConfig, _build_speech, "funasr"),
        "sensemem.reranking.sentence-transformers": configured(
            SentenceTransformersRerankingConfig, _build_reranking, "sentence-transformers"
        ),
        "sensemem.reranking.qwen3-vl": configured(
            Qwen3VLRerankingConfig, _build_reranking, "qwen3-vl"
        ),
        "sensemem.reranking.vllm": configured(VLLMRerankingConfig, _build_reranking, "vllm"),
        "sensemem.policy.span_cutter": _build_span_cutter_policy,
        "sensemem.policy.consolidation": _build_consolidation_policy,
        "sensemem.policy.conflict_resolution": lambda _opts: PredicateTieredConflictPolicyPlugin(),
        "sensemem.policy.proactive_gate": lambda opts: PhaseVoIGatePolicyPlugin(
            listening_threshold=_opt_float(opts, "listening_threshold", 0.45),
            speaking_threshold=_opt_float(opts, "speaking_threshold", 0.80),
        ),
        "sensemem.policy.kv_paging": lambda opts: SalienceKVPagerPolicyPlugin(
            strategy="salience_aware" if opts.get("strategy") == "salience_aware" else "fifo",
        ),
        "sensemem.plugin.face": _build_face_plugin,
        "sensemem.plugin.voiceprint": _build_voiceprint_plugin,
        "sensemem.plugin.doa": _build_doa_plugin,
        "sensemem.plugin.agentic_identity": lambda _opts: AgenticIdentityPlugin(),
        "sensemem.plugin.ocr": lambda opts: OCRPlugin(
            min_confidence=_opt_float(opts, "min_confidence", 0.0),
            default_confidence=_opt_float(opts, "default_confidence", 0.85),
            timeout_ms=_opt_int(opts, "timeout_ms", 2000),
            max_concurrency=_opt_int(opts, "max_concurrency", 2),
            cost_units=_opt_float(opts, "cost_units", 1.5),
        ),
        "sensemem.plugin.grounding": lambda opts: GroundingPlugin(
            radius_m=_opt_float(opts, "radius_m", 200.0),
            imu_sample_rate_hz=_opt_float(opts, "imu_sample_rate_hz", 50.0),
            max_gps_accuracy_m=_opt_float(opts, "max_gps_accuracy_m", 100.0),
            emit_derived_view=_opt_bool(opts, "emit_derived_view", True),
        ),
        "sensemem.plugin.visual_surprise": lambda opts: VisualSurprisePlugin(
            gyro_gate_rad_s=_opt_float(opts, "gyro_gate_rad_s", 2.8),
            max_cached_channels=_opt_int(opts, "max_cached_channels", 128),
        ),
    }


@runtime_checkable
class _SdkClient(Protocol):
    def close(self) -> None: ...


_CONNECTION = ("base_url", "api_key", "timeout", "max_retries")


@overload
def _owned_openai(backend_type: type[OpenAIEmbedder], **controls: object) -> OpenAIEmbedder: ...


@overload
def _owned_openai(backend_type: type[OpenAICompletion], **controls: object) -> OpenAICompletion: ...


@overload
def _owned_openai(
    backend_type: type[OpenAITranscriber], **controls: object
) -> OpenAITranscriber: ...


def _owned_openai(
    backend_type: type[OpenAIEmbedder] | type[OpenAICompletion] | type[OpenAITranscriber],
    **controls: object,
) -> OpenAIEmbedder | OpenAICompletion | OpenAITranscriber:
    """Build one request adapter and transfer the created client's lifetime to it."""
    connection: dict[str, object] = {}
    for name in _CONNECTION:
        value = controls.pop(name, None)
        if value is not None:
            connection[name] = value
    factory: Callable[..., OpenAIEmbedder | OpenAICompletion | OpenAITranscriber] = backend_type
    client_cls: object = import_module("openai").OpenAI
    assert callable(client_cls)
    client = client_cls(**connection)
    assert isinstance(client, _SdkClient)
    try:
        return factory(client, owns_client=True, **controls)
    except BaseException:
        client.close()
        raise


def _build_reranking(config: RerankingProviderConfig) -> RerankingBackend:
    if isinstance(config, VLLMRerankingConfig):
        return VLLMReranker(
            model_id=config.model,
            base_url=config.base_url,
            api_key=None if config.api_key is None else config.api_key.get_secret_value(),
            timeout=config.timeout,
            batch_size=config.batch_size,
            request_concurrency=config.request_concurrency,
            modalities=config.modalities,
            media_candidates=config.media_candidates,
            media_weight=config.media_weight,
        )
    if isinstance(config, Qwen3VLRerankingConfig):
        return Qwen3VLReranker(
            model_id=config.model,
            revision=config.revision,
            device=config.device,
            batch_size=config.batch_size,
            max_length=config.max_length,
            gpu_memory_utilization=config.gpu_memory_utilization,
            image_limit=config.image_limit,
            video_limit=config.video_limit,
            image_max_pixels=config.image_max_pixels,
            video_frames=config.video_frames,
            video_cache_bytes=config.video_cache_bytes,
        )
    return SentenceTransformersReranker(
        model_id=config.model,
        revision=config.revision,
        device=config.device,
        batch_size=config.batch_size,
        max_length=config.max_length,
    )


def _validated_config(value: MemorySpec | Mapping[str, object]) -> MemorySpec:
    if isinstance(value, MemorySpec):
        return value
    if not isinstance(value, Mapping):
        raise ValidationError("config must be a MemorySpec or mapping")
    try:
        return MemorySpec.model_validate(value)
    except PydanticValidationError as error:
        issues = []
        for issue in error.errors(include_url=False, include_context=False, include_input=False):
            location = tuple(issue["loc"])
            if len(location) >= 2 and location[1] in {"provider", "factory"}:
                location = (location[0], *location[2:])
            if issue["type"] in {"union_tag_invalid", "union_tag_not_found"}:
                location = (*location, "provider")
            elif len(location) >= 2 and location[0] in _DISCRIMINATED_SLOTS:
                location = (location[0], *location[2:])
            path = ".".join(("config", *(str(part) for part in location)))
            issues.append(f"{path}: {issue['msg']}")
        raise ValidationError("; ".join(issues)) from None


def _openai_values(config: _OpenAIConfig) -> dict[str, object]:
    return {
        key: value
        for key, value in {
            "base_url": config.base_url,
            "api_key": None if config.api_key is None else config.api_key.get_secret_value(),
            "timeout": config.timeout,
            "max_retries": config.max_retries,
        }.items()
        if value is not None
    }


def _build_embedding(config: EmbeddingProviderConfig) -> EmbeddingBackend:
    if config.routes:
        with ExitStack() as cleanup:
            base = _build_native_embedding(config)
            cleanup.callback(base.close)
            backends = [base]
            for route in config.routes:
                backend = _build_embedding(route)
                cleanup.callback(backend.close)
                backends.append(backend)
            router = EmbeddingRouter(backends)
            cleanup.pop_all()
            return router
    return _build_native_embedding(config)


def _build_native_embedding(config: EmbeddingProviderConfig) -> EmbeddingBackend:
    if isinstance(config, OpenAIEmbeddingConfig):
        values = _openai_values(config)
        values.update(
            embedding_model=config.model,
            embedding_dimension=config.dimension,
            embedding_capabilities=config.modalities,
            embedding_request_format=config.request_format,
        )
        if config.space is not None:
            values["embedding_space"] = config.space
        if config.image_max_pixels is not None:
            values["image_max_pixels"] = config.image_max_pixels
        return _owned_openai(OpenAIEmbedder, **values)
    return SentenceTransformersEmbedder(
        model_id=config.model,
        revision=config.revision,
        dimension=config.dimension,
        device=config.device,
        batch_size=config.batch_size,
        dtype=config.dtype,
        modalities=config.modalities,
    )


def _completion_values(config: _OpenAICompletionConfig) -> dict[str, object]:
    values = _openai_values(config)
    values.update(
        generation_model=config.model,
        generation_capabilities=config.modalities,
        generation_response_format=config.response_format,
        generation_store=config.store,
    )
    optional = {
        "generation_temperature": config.temperature,
        "generation_seed": config.seed,
        "generation_max_tokens": config.max_tokens,
        "generation_extra_body": config.extra_body,
        "generation_stream": True if config.stream else None,
    }
    values.update((key, value) for key, value in optional.items() if value is not None)
    return values


def _build_generation(
    config: OpenAIGenerationConfig,
) -> GenerationBackend:
    if config.routes:
        with ExitStack() as cleanup:
            base = _build_native_generation(config)
            cleanup.callback(base.close)
            backends = [base]
            for route in config.routes:
                backend = _build_generation(route)
                cleanup.callback(backend.close)
                backends.append(backend)
            router = GenerationRouter(backends)
            cleanup.pop_all()
            return router
    return _build_native_generation(config)


_GENERATION_CONTROLS: tuple[tuple[str, str], ...] = (
    ("generation_request_max_bytes", "request_max_bytes"),
    ("generation_answer_format", "answer_format"),
    ("generation_image_source_prose", "image_source_prose"),
    ("generation_evidence_operation_tool", "evidence_operation_tool"),
    ("generation_source_metadata_key", "source_metadata_key"),
    ("generation_answer_style", "answer_style"),
    ("generation_media_max_tokens", "media_max_tokens"),
    ("image_max_pixels", "image_max_pixels"),
    ("generation_video_limit", "video_limit"),
    ("generation_min_video_seconds", "min_video_seconds"),
    ("generation_audio_data_url", "audio_data_url"),
)


def _non_default_controls(
    config: _ConfigModel,
    mapping: Sequence[tuple[str, str]],
) -> dict[str, object]:
    declared_fields = type(config).model_fields
    return {
        control: value
        for control, field_name in mapping
        if (value := getattr(config, field_name)) != declared_fields[field_name].default
    }


def _build_native_generation(config: OpenAIGenerationConfig) -> GenerationBackend:
    values = _completion_values(config)
    values.update(_non_default_controls(config, _GENERATION_CONTROLS))
    backend = _owned_openai(OpenAICompletion, **values)
    if config.media_policy == "all" and config.offline_gazetteer is None:
        return backend
    with ExitStack() as cleanup:
        cleanup.callback(backend.close)
        answerer = EvidenceGeneration(
            backend,
            selector=backend if config.media_policy == "on_demand" else None,
            enricher=GazetteerEnricher(OfflineGazetteer(**config.offline_gazetteer.model_dump()))
            if config.offline_gazetteer is not None
            else None,
            media_max_items=config.media_max_items,
        )
        cleanup.pop_all()
        return answerer


def _build_vision(config: OpenAIVisionConfig) -> VisionDescriptionBackend:
    # describe reads the same generation controls; its capability set is the visual one.
    values = _completion_values(config)
    values.update(
        _non_default_controls(
            config,
            (
                ("vision_video_frames", "video_frames"),
                ("image_max_pixels", "image_max_pixels"),
            ),
        )
    )
    return _owned_openai(OpenAICompletion, **values)


def _build_speech(config: SpeechProviderConfig) -> SpeechBackend | TranscriptionBackend:
    if isinstance(config, FunASRSpeechConfig):
        return FunASRTranscriber(
            device=config.device,
            ncpu=config.ncpu,
            vad_device=config.vad_device,
            speaker_device=config.speaker_device,
        )
    values = _openai_values(config)
    values["transcription_model"] = config.model
    if config.space is not None:
        values["transcription_space"] = config.space
    return _owned_openai(OpenAITranscriber, **values)


def _build_face(config: OpenCVFaceConfig) -> FaceBackend:
    return OpenCVFaceAnalyzer(
        config.detector_model,
        config.recognizer_model,
        score_threshold=config.score_threshold,
        nms_threshold=config.nms_threshold,
        top_k=config.top_k,
        frame_interval_ms=config.frame_interval_ms,
        max_video_frames=config.max_video_frames,
    )


__all__ = [
    "EmbeddingProviderConfig",
    "FunASRSpeechConfig",
    "MemoryComposition",
    "MemorySpec",
    "OpenAIEmbeddingConfig",
    "OpenAIGenerationConfig",
    "OpenAITranscriptionConfig",
    "OpenAIVisionConfig",
    "OpenCVFaceConfig",
    "PluginConfig",
    "PluginFactory",
    "Qwen3VLRerankingConfig",
    "RerankingProviderConfig",
    "SentenceTransformersEmbeddingConfig",
    "SentenceTransformersRerankingConfig",
    "SpeechProviderConfig",
    "VLLMRerankingConfig",
    "build_memory_composition",
]
