"""Dependency-light Sentence Transformers embedding and cross-encoder adapters."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

from sensemem._telemetry import mark_model_requests, record_unmetered_model_usage
from sensemem._validation import commit_revision, nonempty_text, optional_text, positive_int
from sensemem.capabilities import EmbeddingRoute
from sensemem.exceptions import ModelError, ValidationError
from sensemem.models._media import fetch_videos, load_mono_audio
from sensemem.models.base import EmbedTask, ModelInput, _modalities, prefix_model_input_text
from sensemem.models.reranking import reranking_inputs, reranking_scores
from sensemem.prompts.embedding import EMBEDDINGGEMMA2_MODEL
from sensemem.types import Modality

_ATOMIC_MODALITIES = (Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO)


def _effective_batch_size(configured: int, batch: Sequence[ModelInput]) -> int:
    if any(
        Modality.VIDEO in value.modalities or Modality.AUDIO in value.modalities for value in batch
    ):
        return min(configured, 4)
    return configured


_STANDARD_RECIPE = "sentence-transformers-ordered-input-v2"
_EMBEDDINGGEMMA2_DIMENSIONS = (128, 256, 512, 768)
_EMBEDDINGGEMMA2_RECIPE = "embeddinggemma2-ordered-text-prompts-pyav-audio16k-v3"
_JINA_V5_OMNI_DIMENSIONS = (32, 64, 128, 256, 512, 768, 1024)
_JINA_V5_OMNI_RECIPE = "jina-v5-omni-retrieval-cap8f-v1"
_MISSING = object()


class _ShapedArray(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...


def _load_video_frames_uint8(  # noqa: C901 - handles known/unknown frame counts cleanly
    path: Path, *, max_frames: int = 8, max_side: int = 448
) -> object:
    """Decode up to `max_frames` uniformly sampled RGB frames resized to `max_side`."""
    av = import_module("av")
    np = import_module("numpy")
    pil_mod = import_module("PIL.Image")
    frames: list[_ShapedArray] = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ModelError("embedding video has no video stream")
        stream = container.streams.video[0]
        total = int(stream.frames or 0)
        if total > max_frames:
            wanted = {int(i * (total - 1) / max(1, max_frames - 1)) for i in range(max_frames)}
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in wanted:
                    img = frame.to_image().convert("RGB")
                    img.thumbnail((max_side, max_side))
                    frames.append(cast(_ShapedArray, np.asarray(img, dtype=np.uint8)))
                if len(frames) >= max_frames:
                    break
        else:
            raw_imgs = [f.to_image().convert("RGB") for f in container.decode(video=0)]
            if not raw_imgs:
                raise ModelError("embedding video has no frames")
            if len(raw_imgs) > max_frames:
                idxs = [
                    int(i * (len(raw_imgs) - 1) / max(1, max_frames - 1)) for i in range(max_frames)
                ]
                raw_imgs = [raw_imgs[j] for j in idxs]
            for img in raw_imgs:
                img.thumbnail((max_side, max_side))
                frames.append(cast(_ShapedArray, np.asarray(img, dtype=np.uint8)))
    if not frames:
        raise ModelError("embedding video has no frames")
    # Ensure identical H, W across frames (in case of dynamic resolution) and stack (T, H, W, 3).
    first_shape = frames[0].shape[:2]
    normed: list[object] = []
    for arr in frames:
        if arr.shape[:2] != first_shape:
            im = pil_mod.fromarray(arr).resize((first_shape[1], first_shape[0]))
            normed.append(np.asarray(im, dtype=np.uint8))
        else:
            normed.append(arr)
    return np.stack(normed, axis=0)


def _is_jina_v5_omni_model(model_id: str) -> bool:
    low = model_id.lower()
    if "jina-embeddings-v5" in low and "omni" in low:
        return True
    p = Path(model_id)
    if p.is_dir():
        mod_file = p / "modules.json"
        if mod_file.is_file():
            try:
                raw = mod_file.read_text(encoding="utf-8")
                if (
                    "custom_st.Transformer" in raw
                    and (p / "modeling_jina_embeddings_v5_omni.py").is_file()
                ):
                    return True
            except OSError:
                return False
    return False


def _local_dir_revision(model_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ("config.json", "modules.json", "config_sentence_transformers.json"):
        fp = model_dir / name
        if fp.is_file():
            h.update(name.encode("utf-8"))
            h.update(fp.read_bytes())
    for fp in sorted(model_dir.glob("*.safetensors")):
        h.update(fp.name.encode("utf-8"))
        h.update(str(fp.stat().st_size).encode("utf-8"))
    return h.hexdigest()[:40]


@runtime_checkable
class _IndexedModules(Protocol):
    def __getitem__(self, index: int) -> object: ...


class _EmbeddingMatrix(Protocol):
    def tolist(self) -> object: ...


class _SentenceEncoder(Protocol):
    def supports(self, modality: str | tuple[str, ...]) -> bool: ...

    def get_embedding_dimension(self) -> int | None: ...

    def encode_query(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
    ) -> _EmbeddingMatrix: ...

    def encode_document(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
    ) -> _EmbeddingMatrix: ...


class _SentenceTransformerFactory(Protocol):
    def __call__(self, model_name_or_path: str, **kwargs: object) -> _SentenceEncoder: ...


class SentenceTransformersEmbedder:
    """Query/document encoder with standard ST inputs and pinned model adaptations."""

    def __init__(
        self,
        encoder: _SentenceEncoder | None = None,
        *,
        model_id: str,
        revision: str | None = None,
        dimension: int | None = None,
        device: str | None = None,
        batch_size: int = 32,
        dtype: Literal["auto", "float32", "bfloat16"] = "auto",
        modalities: Iterable[Modality] | None = None,
        trust_remote_code: bool = False,
        video_max_frames: int = 8,
    ) -> None:
        self._model_id = nonempty_text(model_id, "model_id")
        self._device = optional_text(device, "device")
        self._batch_size = positive_int(batch_size, "batch_size")
        self._is_jina_omni = _is_jina_v5_omni_model(self._model_id)
        self._trust_remote_code = bool(trust_remote_code) or self._is_jina_omni
        self._video_max_frames = positive_int(video_max_frames, "video_max_frames")
        if dtype not in ("auto", "float32", "bfloat16"):
            raise ValidationError("dtype must be auto, float32, or bfloat16")
        selected = None if modalities is None else _modalities(modalities, "embedding")
        if selected is not None and (not selected or self._model_id != EMBEDDINGGEMMA2_MODEL):
            raise ValidationError("modalities must be nonempty and select google/embeddinggemma-2")
        if encoder is not None and (dtype != "auto" or selected is not None):
            raise ValidationError("dtype and modalities configure loading, not injected encoders")
        if dimension is not None:
            positive_int(dimension, "dimension")
        self._revision = (
            commit_revision(_config_value(encoder, "_commit_hash"))
            if revision is None and encoder is not None
            else resolve_hf_revision(
                self._model_id, revision, kind="embedding", require_local_extra=True
            )
        )
        self._lock = threading.RLock()
        self._closed = False
        recipe = _STANDARD_RECIPE
        precision: str | None = None if dtype == "auto" else dtype
        if encoder is None:
            if (self._model_id == EMBEDDINGGEMMA2_MODEL or self._is_jina_omni) and dtype == "auto":
                precision, self._device = _embeddinggemma2_precision(self._device)
            encoder = _load_encoder(
                self._model_id,
                revision=self._revision,
                device=self._device,
                dtype=precision,
                modalities=selected,
                trust_remote_code=self._trust_remote_code,
                is_jina_omni=self._is_jina_omni,
                video_max_frames=self._video_max_frames,
            )
        self._encoder = encoder
        self._dimension, self._truncate_dim = _dimensions(encoder, dimension, self._model_id)
        encode = getattr(encoder, "encode", None)
        if callable(encode):
            object.__setattr__(encoder, "encode", encode)
        self._encode_query = encoder.encode_query
        self._encode_document = encoder.encode_document
        self._capabilities = self._discover_capabilities(selected)
        self._message_inputs = False if self._is_jina_omni else self._supports("message")
        combinations = EmbeddingRoute.combinations(
            self._capabilities,
            max_assets_per_modality=None if (self._message_inputs or self._is_jina_omni) else 1,
        )
        self._compound_inputs = frozenset(
            route.modalities
            for route in combinations
            if len(route.modalities) > 1
            and (
                self._is_jina_omni
                or self._supports(tuple(sorted(value.value for value in route.modalities)))
            )
        )
        self._embedding_routes = tuple(
            route
            for route in combinations
            if len(route.modalities) == 1
            or self._message_inputs
            or route.modalities in self._compound_inputs
        )
        if self._model_id == EMBEDDINGGEMMA2_MODEL:
            recipe = _EMBEDDINGGEMMA2_RECIPE
            # BF16 is a distinct numerical recipe even when all other input settings match.
            precision = None if precision == "float32" else precision
        elif self._is_jina_omni:
            recipe = _JINA_V5_OMNI_RECIPE
            precision = None if precision == "float32" else precision
        self._space_id = _recipe_space(
            recipe, self._model_id, self._revision, self._dimension, dtype=precision
        )

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return self._capabilities

    @property
    def embedding_model(self) -> str:
        return self._model_id

    @property
    def embedding_space(self) -> str:
        return self._space_id

    @property
    def embedding_dimension(self) -> int:
        return self._dimension

    @property
    def embedding_routes(self) -> tuple[EmbeddingRoute, ...]:
        return self._embedding_routes

    def embed(  # noqa: C901 - handles model-specific prompt/task routing
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        """Encode a batch through the retrieval-side method selected by task."""
        if isinstance(inputs, (str, bytes)):
            raise ValidationError("inputs must be a sequence of ModelInput values")
        try:
            batch = tuple(inputs)
        except TypeError:
            raise ValidationError("inputs must be a sequence of ModelInput values") from None
        if any(not isinstance(value, ModelInput) for value in batch):
            raise ValidationError("inputs must be a sequence of ModelInput values")
        try:
            selected_task = EmbedTask(task)
        except ValueError:
            raise ValidationError("embedding task is invalid") from None

        encoding_kwargs: dict[str, object] = {}
        if self._model_id == EMBEDDINGGEMMA2_MODEL:
            prompts = getattr(self._encoder, "prompts", None)
            name = "query" if selected_task is EmbedTask.QUERY else "document"
            if not isinstance(prompts, Mapping) or not isinstance(prefix := prompts.get(name), str):
                raise ModelError("EmbeddingGemma 2 does not declare its retrieval prompts")
            # ST applies batch prompts to media too; this model prefixes text only.
            batch = tuple(prefix_model_input_text(value, prefix) for value in batch)
            encoding_kwargs["prompt"] = ""
        elif self._is_jina_omni:
            encoding_kwargs["task"] = "retrieval"
        prepared = [self._prepare(value) for value in batch]
        mark_model_requests(1 if batch else 0, token_usage_expected=0)
        with self._lock:
            if self._closed:
                raise ModelError("embedding backend is closed")
            if not batch:
                return ()
            encode = cast(
                Callable[..., _EmbeddingMatrix],
                self._encode_query if selected_task is EmbedTask.QUERY else self._encode_document,
            )
            try:
                matrix = encode(
                    prepared,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    truncate_dim=self._truncate_dim,
                    batch_size=_effective_batch_size(self._batch_size, batch),
                    **encoding_kwargs,
                )
            except Exception:
                raise ModelError("embedding model failed") from None
        vectors = _vectors(matrix, len(batch), self._dimension)
        record_unmetered_model_usage()
        return vectors

    def close(self) -> None:
        """Stop new calls and release an encoder-owned resource when it exposes one."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self._encoder, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    raise ModelError("failed to close embedding model") from None

    def _discover_capabilities(self, selected: frozenset[Modality] | None) -> frozenset[Modality]:
        if self._is_jina_omni:
            capabilities = frozenset(_ATOMIC_MODALITIES)
        else:
            capabilities = frozenset(
                modality for modality in _ATOMIC_MODALITIES if self._supports(modality.value)
            )
        if not capabilities:
            raise ModelError("embedding model does not advertise a supported modality")
        if selected is not None and not selected <= capabilities:
            raise ModelError("embedding model does not support the selected modalities")
        return capabilities if selected is None else selected

    def _prepare(self, value: ModelInput) -> object:  # noqa: C901 - dispatches text/media/Jina inputs
        for kind in value.modalities:
            if kind not in self._capabilities:
                raise ModelError(f"embedding model does not support {kind.value} input")
        if self._is_jina_omni:
            jina_parts: list[object] = []
            for item in value.ordered_content:
                if isinstance(item, str):
                    if item.strip():
                        jina_parts.append(item)
                elif item.modality is Modality.IMAGE:
                    pil_mod = import_module("PIL.Image")
                    with pil_mod.open(cast(Path, item.path)) as img:
                        jina_parts.append(img.convert("RGB"))
                elif item.modality is Modality.AUDIO:
                    jina_parts.append(load_mono_audio(cast(Path, item.path), sampling_rate=16000))
                elif item.modality is Modality.VIDEO:
                    jina_parts.append(
                        _load_video_frames_uint8(
                            cast(Path, item.path), max_frames=self._video_max_frames
                        )
                    )
                else:
                    jina_parts.append(str(item.path))
            if not jina_parts:
                return ""
            return jina_parts[0] if len(jina_parts) == 1 else tuple(jina_parts)
        parts: list[tuple[str, object]] = []
        for item in value.ordered_content:
            if isinstance(item, str):
                parts.append((Modality.TEXT.value, item))
            else:
                parts.append(
                    (
                        cast(Modality, item.modality).value,
                        load_mono_audio(cast(Path, item.path), sampling_rate=16000)
                        if self._model_id == EMBEDDINGGEMMA2_MODEL
                        and item.modality is Modality.AUDIO
                        else str(item.path),
                    )
                )
        modalities = tuple(modality for modality, _ in parts)
        if len(parts) == 1:
            modality, part = parts[0]
            return part if modality == Modality.TEXT.value else {modality: part}

        compound = tuple(sorted(set(modalities)))
        if len(compound) == len(modalities) and value.modalities in self._compound_inputs:
            return dict(parts)
        if not self._message_inputs:
            raise ModelError("embedding model cannot combine these input parts")
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": modality,
                        "text" if modality == Modality.TEXT.value else modality: part,
                    }
                    for modality, part in parts
                ],
            }
        ]

    def _supports(self, modality: str | tuple[str, ...]) -> bool:
        supported = self._encoder.supports(modality)
        if not isinstance(supported, bool):
            raise ModelError(
                "embedding capability probe must return a boolean", reason="response_invalid"
            )
        return supported


def resolve_hf_revision(
    model_id: str,
    revision: str | None,
    *,
    kind: str,
    stage: str | None = None,
    require_local_extra: bool = False,
) -> str:
    """Resolve and validate an immutable Hugging Face commit revision."""
    if revision is not None:
        return commit_revision(revision)
    local_path = Path(model_id)
    if local_path.is_dir():
        return _local_dir_revision(local_path)
    try:
        hub = import_module("huggingface_hub")
    except ImportError:
        if require_local_extra:
            raise ModelError(
                "Hugging Face Hub is unavailable; install SenseMem with the local extra",
                stage=stage,
            ) from None
        raise ModelError(
            f"failed to resolve an immutable {kind} model revision", stage=stage
        ) from None
    try:
        return commit_revision(hub.model_info(model_id).sha)
    except Exception:
        # Offline fallback: resolve cached snapshot SHA from local HF hub refs/main.
        import os

        hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        ref_file = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
        if ref_file.is_file():
            cached_sha = ref_file.read_text(encoding="utf-8").strip()
            if cached_sha:
                return commit_revision(cached_sha)
        raise ModelError(
            f"failed to resolve an immutable {kind} model revision", stage=stage
        ) from None


def _embeddinggemma2_precision(device: str | None) -> tuple[str, str | None]:
    try:
        if device is None:
            device = cast(str, import_module("sentence_transformers.util").get_device_name())
        if device.split(":", 1)[0] == "cuda":
            cuda = import_module("torch").cuda
            # Query the selected GPU, which may differ from the current CUDA device.
            with cuda.device(device):
                if cuda.is_bf16_supported(including_emulation=False):
                    return "bfloat16", device
        return "float32", device
    except ImportError:
        raise ModelError(
            "Sentence Transformers is unavailable; install SenseMem with the local extra"
        ) from None
    except Exception:
        raise ModelError("failed to select embedding precision") from None


def _load_encoder(  # noqa: C901 - handles local dir, Jina v5 omni, and EmbeddingGemma 2
    model_id: str,
    *,
    revision: str,
    device: str | None,
    dtype: str | None,
    modalities: frozenset[Modality] | None,
    trust_remote_code: bool = False,
    is_jina_omni: bool = False,
    video_max_frames: int = 8,
) -> _SentenceEncoder:
    try:
        module = import_module("sentence_transformers")
        factory = cast(_SentenceTransformerFactory, module.SentenceTransformer)
    except (AttributeError, ImportError):
        raise ModelError(
            "Sentence Transformers is unavailable; install SenseMem with the local extra"
        ) from None

    try:
        config_kwargs: dict[str, object] = {}
        if modalities is not None:
            if not modalities & {Modality.IMAGE, Modality.VIDEO}:
                config_kwargs["vision_config"] = None
            if Modality.AUDIO not in modalities:
                config_kwargs["audio_config"] = None
        model_kwargs: dict[str, object] = {}
        if dtype is not None:
            model_kwargs["dtype"] = dtype
        if is_jina_omni:
            model_kwargs["default_task"] = "retrieval"
        load_kwargs: dict[str, object] = {
            "trust_remote_code": trust_remote_code,
            "device": device,
        }
        if not Path(model_id).is_dir():
            load_kwargs["revision"] = revision
        if model_kwargs:
            load_kwargs["model_kwargs"] = model_kwargs
        if config_kwargs:
            load_kwargs["config_kwargs"] = config_kwargs
        encoder = factory(model_id, **load_kwargs)
        if is_jina_omni:
            import sys

            first_mod = _first_module(encoder)
            if first_mod is not None:
                cmod = sys.modules.get(first_mod.__class__.__module__)
                if cmod is not None:
                    cmod.__dict__["EVAL_VIDEO_NUM_FRAMES"] = video_max_frames
                    cmod.__dict__["EVAL_VIDEO_MAX_PIXELS"] = video_max_frames * 256 * 256 * 2
        if model_id == EMBEDDINGGEMMA2_MODEL:
            processor = getattr(_first_module(encoder), "processor", None)
            video_processor = getattr(processor, "video_processor", None)
            if video_processor is not None:
                # Transformers defaults to torchcodec; PyAV is already in the local extra.
                loader = import_module("transformers.video_utils").load_video
                video_processor.fetch_videos = partial(fetch_videos, loader)
        return encoder
    except Exception:
        raise ModelError("failed to load the embedding model") from None


def _dimensions(
    encoder: _SentenceEncoder, requested: int | None, model_id: str
) -> tuple[int, int | None]:
    try:
        native = encoder.get_embedding_dimension()
    except (AttributeError, TypeError):
        raise ModelError("embedding model does not declare its native dimension") from None
    if isinstance(native, bool) or not isinstance(native, int) or native <= 0:
        raise ModelError("embedding model does not declare its native dimension")
    if requested is None:
        return native, None
    if requested == native:
        return requested, None
    advertised = _config_value(encoder, "matryoshka_dimensions")
    matryoshka = _config_value(encoder, "is_matryoshka")
    # EmbeddingGemma 2 supports Matryoshka truncation even when config omits these optional fields.
    if (
        model_id == EMBEDDINGGEMMA2_MODEL
        and _config_value(encoder, "model_type") == "embedding_gemma2"
        and native == 768
    ):
        advertised = _EMBEDDINGGEMMA2_DIMENSIONS
        matryoshka = True
    elif _is_jina_v5_omni_model(model_id) and native == 1024:
        advertised = _JINA_V5_OMNI_DIMENSIONS
        matryoshka = True
    if (
        requested > native
        or matryoshka is not True
        or not isinstance(advertised, (list, tuple))
        or any(isinstance(value, bool) or not isinstance(value, int) for value in advertised)
        or requested not in advertised
    ):
        raise ModelError(
            f"model native dimension is {native}; requested dimension {requested} is not an "
            "advertised Matryoshka dimension"
        )
    return requested, requested


def _config_value(encoder: object, name: str) -> object:
    first = _first_module(encoder)
    candidates = (
        getattr(encoder, "config", None),
        getattr(first, "config", None),
        getattr(getattr(first, "auto_model", None), "config", None),
        getattr(getattr(first, "model", None), "config", None),
    )
    for config in candidates:
        for source in (config, getattr(config, "text_config", None)):
            if source is not None:
                found = getattr(source, name, _MISSING)
                if found is not _MISSING:
                    return found
    return None


def _first_module(encoder: object) -> object | None:
    if not isinstance(encoder, _IndexedModules):
        return None
    try:
        return encoder[0]
    except (IndexError, KeyError, TypeError):
        return None


def _vectors(
    matrix: _EmbeddingMatrix,
    expected_count: int,
    dimension: int,
) -> tuple[tuple[float, ...], ...]:
    try:
        rows = matrix.tolist()
    except (AttributeError, TypeError):
        raise ModelError("embedding model returned an invalid response") from None
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ModelError("embedding model returned an invalid response")
    vectors = tuple(_vector(row, dimension) for row in rows)
    return vectors


def _vector(row: object, dimension: int) -> tuple[float, ...]:
    if not isinstance(row, (list, tuple)):
        raise ModelError("embedding model returned an invalid response")
    if len(row) != dimension or any(
        isinstance(value, bool) or not isinstance(value, (float, int)) for value in row
    ):
        raise ModelError("embedding model returned an invalid response")
    try:
        values = tuple(float(cast(float | int, value)) for value in row)
    except OverflowError:
        raise ModelError("embedding model returned an invalid response") from None
    if any(not math.isfinite(value) for value in values):
        raise ModelError("embedding model returned an invalid response")
    return values


def _recipe_space(
    recipe: str, model_id: str, revision: str, dimension: int, *, dtype: str | None = None
) -> str:
    payload = json.dumps(
        {
            "dimension": dimension,
            "document": "encode_document",
            "model": model_id,
            "normalize": True,
            "query": "encode_query",
            "recipe": recipe,
            "revision": revision,
            **({"dtype": dtype} if dtype is not None else {}),
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return f"sentence-transformers:{digest}"


class _ScoreArray(Protocol):
    def tolist(self) -> object: ...


class _CrossEncoder(Protocol):
    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        activation_fn: Callable[[object], object],
        apply_softmax: bool,
    ) -> _ScoreArray: ...


class _CrossEncoderFactory(Protocol):
    def __call__(self, model_name_or_path: str, **kwargs: object) -> _CrossEncoder: ...


class SentenceTransformersReranker:
    """Score text pairs in input order; raw logits are not answer probabilities.

    The model owns tokenization and max_length truncation. Documents retain their
    complete text at this boundary; source identity and result ordering stay in the kernel.
    """

    def __init__(
        self,
        encoder: _CrossEncoder | None = None,
        *,
        model_id: str,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 1024,
    ) -> None:
        self._model_id = nonempty_text(model_id, "model_id")
        self._device = optional_text(device, "device")
        self._batch_size = positive_int(batch_size, "batch_size")
        self._max_length = positive_int(max_length, "max_length")
        self._revision = resolve_hf_revision(self._model_id, revision, kind="reranking")
        if encoder is None:
            try:
                factory = cast(
                    _CrossEncoderFactory, import_module("sentence_transformers").CrossEncoder
                )
            except (AttributeError, ImportError):
                raise ModelError(
                    "Sentence Transformers is unavailable; install SenseMem with the local extra"
                ) from None
            try:
                encoder = factory(
                    self._model_id,
                    revision=self._revision,
                    device=self._device,
                    max_length=self._max_length,
                    trust_remote_code=False,
                )
            except Exception:
                raise ModelError("failed to load the reranking model") from None
        self._encoder = encoder
        self._lock = threading.RLock()
        self._closed = False

    @property
    def reranking_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT})

    @property
    def reranking_model(self) -> str:
        return f"{self._model_id}@{self._revision}"

    def rerank(self, query: ModelInput, documents: Sequence[ModelInput]) -> tuple[float, ...]:
        """Return one finite raw relevance score for each supplied document."""
        batch = reranking_inputs(query, documents, self.reranking_capabilities)
        with self._lock:
            if self._closed:
                raise ModelError("reranking backend is closed", stage="reranking")
            if not batch:
                mark_model_requests(0, token_usage_expected=0)
                return ()
            mark_model_requests(1, token_usage_expected=0)
            try:
                result = self._encoder.predict(
                    [(query.text, document.text) for document in batch],
                    batch_size=self._batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    activation_fn=lambda value: value,
                    apply_softmax=False,
                ).tolist()
            except Exception:
                raise ModelError(
                    "reranking model failed", reason="model_failed", stage="reranking"
                ) from None
        scores = reranking_scores(result, len(batch))
        record_unmetered_model_usage()
        return scores

    def close(self) -> None:
        """Stop inference and release an injected encoder resource when present."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self._encoder, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    raise ModelError("failed to close reranking model", stage="reranking") from None
