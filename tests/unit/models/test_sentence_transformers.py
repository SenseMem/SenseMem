"""Focused tests for the generic Sentence Transformers embedding boundary."""

from __future__ import annotations

import threading
import wave
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sensemem.models.sentence_transformers as sentence_transformers
from sensemem.content import AssetRef
from sensemem.exceptions import ModelError, ValidationError
from sensemem.models.base import EmbeddingBackend, EmbedTask, ModelInput
from sensemem.models.sentence_transformers import SentenceTransformersEmbedder
from sensemem.types import Modality

REVISION = "a" * 40


class Matrix:
    def __init__(self, values: list[list[float]]) -> None:
        self.values = values

    def tolist(self) -> object:
        return self.values


class RecordingEncoder:
    def __init__(
        self,
        values: list[list[float]],
        *,
        supported: tuple[str, ...] = ("text", "image", "video", "message"),
        native_dimension: int = 2,
        matryoshka_dimensions: tuple[int, ...] = (),
    ) -> None:
        self.values = values
        self.supported = supported
        self.native_dimension = native_dimension
        self.config = SimpleNamespace(
            is_matryoshka=bool(matryoshka_dimensions),
            matryoshka_dimensions=matryoshka_dimensions,
        )
        self.calls: list[tuple[str, list[object], int | None]] = []
        self.batch_sizes: list[int] = []
        self.closed = 0
        self.prompts = {
            "query": "task: search result | query: ",
            "document": "title: none | text: ",
        }
        self.passed_prompts: list[str | None] = []

    def supports(self, modality: str | tuple[str, ...]) -> bool:
        requested = (modality,) if isinstance(modality, str) else modality
        return all(value in self.supported for value in requested)

    def get_embedding_dimension(self) -> int:
        return self.native_dimension

    def encode_query(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
        prompt: str | None = None,
    ) -> Matrix:
        assert convert_to_numpy is True
        assert normalize_embeddings is False
        self.batch_sizes.append(batch_size)
        self.calls.append(("query", sentences, truncate_dim))
        self.passed_prompts.append(prompt)
        return Matrix(self.values)

    def encode_document(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
        prompt: str | None = None,
    ) -> Matrix:
        assert convert_to_numpy is True
        assert normalize_embeddings is False
        self.batch_sizes.append(batch_size)
        self.calls.append(("document", sentences, truncate_dim))
        self.passed_prompts.append(prompt)
        return Matrix(self.values)

    def close(self) -> None:
        self.closed += 1


def test_standard_dict_and_message_inputs_are_batched(tmp_path: Path) -> None:
    encoder = RecordingEncoder([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]])
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="org/omni",
        revision=REVISION,
        dimension=2,
        batch_size=7,
    )
    first = _asset(tmp_path, "first", Modality.IMAGE, "image/png")
    second = _asset(tmp_path, "second", Modality.IMAGE, "image/jpeg")
    video = _asset(tmp_path, "clip", Modality.VIDEO, "video/mp4")

    vectors = embedder.embed(
        (
            ModelInput(text="describe", assets=(first,)),
            ModelInput(assets=(first, second)),
            ModelInput(assets=(video,)),
        )
    )

    assert isinstance(embedder, EmbeddingBackend)
    assert embedder.embedding_capabilities == {
        Modality.TEXT,
        Modality.IMAGE,
        Modality.VIDEO,
    }
    assert vectors[0] == (3.0, 4.0)
    assert vectors[1] == (0.0, 2.0)
    assert vectors[2] == pytest.approx((1.0, 0.0))
    assert encoder.calls == [
        (
            "document",
            [
                {"text": "describe", "image": str(first.path)},
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(first.path)},
                            {"type": "image", "image": str(second.path)},
                        ],
                    }
                ],
                {"video": str(video.path)},
            ],
            None,
        )
    ]
    assert encoder.batch_sizes == [4]


def test_query_and_document_methods_remain_distinct() -> None:
    encoder = RecordingEncoder([[1.0, 0.0]])
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="org/text",
        revision=REVISION,
    )
    batch = (ModelInput(text="where"),)

    embedder.embed(batch, EmbedTask.QUERY)
    embedder.embed(batch, EmbedTask.DOCUMENT)

    assert [call[0] for call in encoder.calls] == ["query", "document"]
    with pytest.raises(ValidationError, match="task"):
        embedder.embed(batch, "classification")  # type: ignore[arg-type]


@pytest.mark.parametrize("task", (EmbedTask.QUERY, EmbedTask.DOCUMENT))
def test_ordered_multimodal_inputs_keep_repeated_assets(tmp_path: Path, task: EmbedTask) -> None:
    encoder = RecordingEncoder(
        [[1.0, 0.0]], supported=("text", "image", "audio", "video", "message")
    )
    embedder = SentenceTransformersEmbedder(encoder, model_id="org/omni", revision=REVISION)
    assets = (
        _asset(tmp_path, "first", Modality.IMAGE, "image/png"),
        _asset(tmp_path, "speech", Modality.AUDIO, "audio/wav"),
        _asset(tmp_path, "second", Modality.IMAGE, "image/png"),
        _asset(tmp_path, "clip", Modality.VIDEO, "video/mp4"),
    )

    embedder.embed((ModelInput(text="context", assets=assets),), task)

    assert encoder.calls == [
        (
            "query" if task is EmbedTask.QUERY else "document",
            [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "context"},
                            {"type": "image", "image": str(assets[0].path)},
                            {"type": "audio", "audio": str(assets[1].path)},
                            {"type": "image", "image": str(assets[2].path)},
                            {"type": "video", "video": str(assets[3].path)},
                        ],
                    }
                ]
            ],
            None,
        )
    ]


def test_instance_encode_isolated_from_class_level_remote_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DelegatingEncoder(RecordingEncoder):
        def encode(
            self,
            sentences: list[object],
            *,
            batch_size: int,
            convert_to_numpy: bool,
            normalize_embeddings: bool,
            truncate_dim: int | None,
        ) -> Matrix:
            self.batch_sizes.append(batch_size)
            self.calls.append(("native", sentences, truncate_dim))
            return Matrix(self.values)

        def encode_query(
            self,
            sentences: list[object],
            *,
            batch_size: int,
            convert_to_numpy: bool,
            normalize_embeddings: bool,
            truncate_dim: int | None,
            prompt: str | None = None,
        ) -> Matrix:
            return self.encode(
                sentences,
                batch_size=batch_size,
                convert_to_numpy=convert_to_numpy,
                normalize_embeddings=normalize_embeddings,
                truncate_dim=truncate_dim,
            )

        encode_document = encode_query

    encoder = DelegatingEncoder([[1.0, 0.0]])
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="org/text",
        revision=REVISION,
    )

    def contaminated(*_args: object, **_kwargs: object) -> Matrix:
        raise AssertionError("class-level provider patch leaked into a generic encoder")

    monkeypatch.setattr(DelegatingEncoder, "encode", contaminated)

    assert embedder.embed((ModelInput(text="memory"),)) == ((1.0, 0.0),)
    assert encoder.calls[0][0] == "native"


def test_capabilities_are_checked_before_model_execution(tmp_path: Path) -> None:
    encoder = RecordingEncoder([[1.0, 0.0]], supported=("text", "image"))
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="org/image",
        revision=REVISION,
    )
    audio = _asset(tmp_path, "speech", Modality.AUDIO, "audio/wav")

    with pytest.raises(ModelError, match="does not support audio"):
        embedder.embed((ModelInput(assets=(audio,)),))

    assert encoder.calls == []


def test_native_or_advertised_matryoshka_dimensions_define_the_space() -> None:
    native_encoder = RecordingEncoder([[1.0, 0.0, 0.0, 0.0]], native_dimension=4)
    short_encoder = RecordingEncoder(
        [[3.0, 4.0]],
        native_dimension=4,
        matryoshka_dimensions=(2, 4),
    )
    native = SentenceTransformersEmbedder(
        native_encoder,
        model_id="org/text",
        revision=REVISION,
    )
    short = SentenceTransformersEmbedder(
        short_encoder,
        model_id="org/text",
        revision=REVISION,
        dimension=2,
    )
    same = SentenceTransformersEmbedder(
        RecordingEncoder(
            [[3.0, 4.0]],
            native_dimension=4,
            matryoshka_dimensions=(2, 4),
        ),
        model_id="org/text",
        revision=REVISION,
        dimension=2,
    )
    other_revision = SentenceTransformersEmbedder(
        RecordingEncoder(
            [[3.0, 4.0]],
            native_dimension=4,
            matryoshka_dimensions=(2, 4),
        ),
        model_id="org/text",
        revision="b" * 40,
        dimension=2,
    )

    assert native.embedding_dimension == 4
    assert short.embedding_dimension == 2
    assert short.embedding_space == same.embedding_space
    assert native.embedding_space != short.embedding_space
    assert short.embedding_space != other_revision.embedding_space
    assert short.embed((ModelInput(text="document"),))[0] == pytest.approx((3.0, 4.0))
    assert short_encoder.calls[0][2] == 2
    with pytest.raises(ModelError, match="advertised Matryoshka"):
        SentenceTransformersEmbedder(
            RecordingEncoder([[1.0, 0.0]], native_dimension=4),
            model_id="org/text",
            revision=REVISION,
            dimension=2,
        )


def test_injected_encoder_infers_its_revision_without_changing_vector_identity() -> None:
    encoder = RecordingEncoder([[1.0, 0.0]])
    encoder.config._commit_hash = REVISION
    inferred = SentenceTransformersEmbedder(encoder, model_id="org/text")
    pinned = SentenceTransformersEmbedder(encoder, model_id="org/text", revision=REVISION)
    assert inferred.embedding_space == pinned.embedding_space
    encoder.config._commit_hash = "b" * 40
    updated = SentenceTransformersEmbedder(encoder, model_id="org/text")
    assert updated.embedding_space != inferred.embedding_space


def test_injected_encoder_requires_an_immutable_revision_and_positive_batch() -> None:
    with pytest.raises(ValidationError, match="revision"):
        SentenceTransformersEmbedder(RecordingEncoder([[1.0, 0.0]]), model_id="org/text")
    with pytest.raises(ValidationError, match="immutable"):
        SentenceTransformersEmbedder(
            RecordingEncoder([[1.0, 0.0]]),
            model_id="org/text",
            revision="main",
        )
    with pytest.raises(ValidationError, match="batch_size"):
        SentenceTransformersEmbedder(
            RecordingEncoder([[1.0, 0.0]]),
            model_id="org/text",
            revision=REVISION,
            batch_size=0,
        )


@pytest.mark.parametrize("dimension", (128, 256, 512, 768))
def test_embeddinggemma2_dimensions_without_optional_mrl_metadata(dimension: int) -> None:
    encoder = RecordingEncoder([[3.0, 4.0, *([0.0] * (dimension - 2))]], native_dimension=768)
    encoder.config = SimpleNamespace(model_type="embedding_gemma2")
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="google/embeddinggemma-2",
        revision=REVISION,
        dimension=dimension,
    )

    vector = embedder.embed((ModelInput(text="document"),))[0]
    assert embedder.embedding_space != sentence_transformers._recipe_space(
        "sentence-transformers-standard-input-v1", "google/embeddinggemma-2", REVISION, dimension
    )
    assert len(vector) == dimension
    assert vector[:2] == pytest.approx((3.0, 4.0))
    assert encoder.calls[0][2] == (None if dimension == 768 else dimension)
    with pytest.raises(ModelError, match="advertised Matryoshka"):
        SentenceTransformersEmbedder(
            encoder,
            model_id="google/embeddinggemma-2",
            revision=REVISION,
            dimension=64,
        )


@pytest.mark.parametrize(
    ("device", "detected", "native_bf16", "expected"),
    [
        ("cpu", "cuda:0", True, "float32"),
        ("mps", "mps", True, "float32"),
        ("cuda:1", "cuda:0", True, "bfloat16"),
        ("cuda:1", "cuda:0", False, "float32"),
        (None, "cuda:1", True, "bfloat16"),
        (None, "cpu", False, "float32"),
    ],
)
def test_embeddinggemma2_loader_uses_safe_precision(
    monkeypatch: pytest.MonkeyPatch,
    device: str | None,
    detected: str,
    native_bf16: bool,
    expected: str,
) -> None:
    calls: list[dict[str, object]] = []
    encoder = RecordingEncoder([[1.0, 0.0]])
    selected = device or detected
    active: list[str] = []

    @contextmanager
    def cuda_device(value: str) -> Iterator[None]:
        active.append(value)
        yield
        active.pop()

    def is_bf16_supported(*, including_emulation: bool) -> bool:
        assert including_emulation is False
        assert active == [selected]
        return native_bf16

    def factory(model_path: str, **kwargs: object) -> RecordingEncoder:
        assert model_path == "google/embeddinggemma-2"
        calls.append(kwargs)
        return encoder

    modules = {
        "sentence_transformers": SimpleNamespace(SentenceTransformer=factory),
        "sentence_transformers.util": SimpleNamespace(get_device_name=lambda: detected),
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(device=cuda_device, is_bf16_supported=is_bf16_supported)
        ),
    }
    monkeypatch.setattr(sentence_transformers, "import_module", modules.__getitem__)
    SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2", revision=REVISION, device=device
    )

    assert calls == [
        {
            "revision": REVISION,
            "trust_remote_code": False,
            "device": selected,
            "model_kwargs": {"dtype": expected},
        }
    ]


@pytest.mark.parametrize(
    ("modalities", "disabled"),
    [
        ((Modality.TEXT,), {"vision_config": None, "audio_config": None}),
        ((Modality.TEXT, Modality.IMAGE), {"audio_config": None}),
        ((Modality.TEXT, Modality.VIDEO), {"audio_config": None}),
        ((Modality.TEXT, Modality.AUDIO), {"vision_config": None}),
        ((Modality.TEXT, Modality.IMAGE, Modality.AUDIO, Modality.VIDEO), {}),
    ],
)
def test_embeddinggemma2_loads_only_selected_towers_and_limits_routes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    modalities: tuple[Modality, ...],
    disabled: dict[str, object],
) -> None:
    calls: list[dict[str, object]] = []
    encoder = RecordingEncoder(
        [[1.0, 0.0]], supported=("text", "image", "audio", "video", "message")
    )

    def factory(_model: str, **kwargs: object) -> RecordingEncoder:
        calls.append(kwargs)
        return encoder

    monkeypatch.setattr(
        sentence_transformers,
        "import_module",
        lambda _name: SimpleNamespace(SentenceTransformer=factory),
    )
    embedder = SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2",
        revision=REVISION,
        dtype="float32",
        modalities=modalities,
    )
    assert calls[0].get("config_kwargs", {}) == disabled
    assert calls[0]["model_kwargs"] == {"dtype": "float32"}
    assert embedder.embedding_capabilities == frozenset(modalities)
    assert all(route.modalities <= frozenset(modalities) for route in embedder.embedding_routes)
    if Modality.IMAGE not in modalities:
        image = _asset(tmp_path, "image", Modality.IMAGE, "image/png")
        with pytest.raises(ModelError, match="does not support image"):
            embedder.embed((ModelInput(assets=(image,)),))
        assert encoder.calls == []


def test_embeddinggemma2_precision_changes_space_but_tower_selection_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = RecordingEncoder([[1.0, 0.0]])
    monkeypatch.setattr(
        sentence_transformers,
        "import_module",
        lambda _name: SimpleNamespace(SentenceTransformer=lambda *_args, **_kwargs: encoder),
    )
    full = SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2", revision=REVISION, dtype="float32"
    )
    text = SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2",
        revision=REVISION,
        dtype="float32",
        modalities=(Modality.TEXT,),
    )
    bf16 = SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2", revision=REVISION, dtype="bfloat16"
    )
    previous = SentenceTransformersEmbedder(
        encoder, model_id="google/embeddinggemma-2", revision=REVISION
    )
    assert full.embedding_space == text.embedding_space == previous.embedding_space
    assert bf16.embedding_space != full.embedding_space
    assert full.embedding_space != sentence_transformers._recipe_space(
        "embeddinggemma2-text-prompts-pyav-v1", "google/embeddinggemma-2", REVISION, 2
    )


def test_embeddinggemma2_audio_is_resampled_to_16khz_mono(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    samples = np.tile(np.array([8192, -8192], dtype="<i2"), (16000, 1))
    with wave.open(str(path), "wb") as source:
        source.setnchannels(2)
        source.setsampwidth(2)
        source.setframerate(32000)
        source.writeframes(samples.tobytes())
    asset = AssetRef(
        id="stereo",
        path=path,
        modality=Modality.AUDIO,
        media_type="audio/wav",
        size_bytes=path.stat().st_size,
        sha256="0" * 64,
    )
    encoder = RecordingEncoder([[1.0, 0.0]], supported=("audio",))
    embedder = SentenceTransformersEmbedder(
        encoder, model_id="google/embeddinggemma-2", revision=REVISION
    )
    embedder.embed((ModelInput(assets=(asset,)),))
    prepared = encoder.calls[0][1][0]
    assert isinstance(prepared, dict)
    audio = prepared["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32 and audio.shape == (8000,)
    assert np.allclose(audio, 0)


def test_embeddinggemma2_audio_decode_errors_are_mapped_after_capability_validation(
    tmp_path: Path,
) -> None:
    asset = _asset(tmp_path, "missing.wav", Modality.AUDIO, "audio/wav")
    unsupported = SentenceTransformersEmbedder(
        RecordingEncoder([[1.0, 0.0]], supported=("text",)),
        model_id="google/embeddinggemma-2",
        revision=REVISION,
    )
    with pytest.raises(ModelError, match="does not support audio"):
        unsupported.embed((ModelInput(assets=(asset,)),))
    supported = SentenceTransformersEmbedder(
        RecordingEncoder([[1.0, 0.0]], supported=("audio",)),
        model_id="google/embeddinggemma-2",
        revision=REVISION,
    )
    with pytest.raises(ModelError, match="decode embedding audio"):
        supported.embed((ModelInput(assets=(asset,)),))


@pytest.mark.parametrize(
    "options",
    [
        {"dtype": "float16"},
        {"modalities": ()},
        {"modalities": (Modality.OMNI,)},
    ],
)
def test_embeddinggemma2_rejects_unsafe_or_empty_loading_options(
    options: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        SentenceTransformersEmbedder(
            model_id="google/embeddinggemma-2",
            revision=REVISION,
            **options,  # type: ignore[arg-type]
        )


def test_loading_options_cannot_silently_change_an_injected_encoder() -> None:
    encoder = RecordingEncoder([[1.0, 0.0]])
    with pytest.raises(ValidationError, match="injected"):
        SentenceTransformersEmbedder(
            encoder, model_id="google/embeddinggemma-2", revision=REVISION, dtype="bfloat16"
        )
    with pytest.raises(ValidationError, match="google/embeddinggemma-2"):
        SentenceTransformersEmbedder(
            model_id="org/text", revision=REVISION, modalities=(Modality.TEXT,)
        )


@pytest.mark.parametrize("dimension", (128, 256, 512))
def test_other_embeddinggemma2_checkpoints_require_mrl_metadata(dimension: int) -> None:
    encoder = RecordingEncoder([[1.0] * dimension], native_dimension=768)
    encoder.config = SimpleNamespace(model_type="embedding_gemma2")

    with pytest.raises(ModelError, match="advertised Matryoshka"):
        SentenceTransformersEmbedder(
            encoder,
            model_id="org/embeddinggemma-2-finetuned",
            revision=REVISION,
            dimension=dimension,
        )


def test_other_embeddinggemma2_checkpoint_keeps_advertised_mrl_dimensions() -> None:
    encoder = RecordingEncoder(
        [[1.0] * 128], native_dimension=768, matryoshka_dimensions=(128, 768)
    )
    encoder.config.model_type = "embedding_gemma2"
    model_id = "org/embeddinggemma-2-finetuned"

    embedder = SentenceTransformersEmbedder(
        encoder, model_id=model_id, revision=REVISION, dimension=128
    )
    assert embedder.embedding_dimension == 128
    with pytest.raises(ModelError, match="advertised Matryoshka"):
        SentenceTransformersEmbedder(encoder, model_id=model_id, revision=REVISION, dimension=256)


def test_injected_embeddinggemma2_keeps_its_video_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def decoder(path: object) -> object:
        return path

    video_processor = SimpleNamespace(fetch_videos=decoder)
    module = SimpleNamespace(processor=SimpleNamespace(video_processor=video_processor))

    class VideoEncoder(RecordingEncoder):
        def __getitem__(self, _index: int) -> object:
            return module

    def unexpected_import(name: str) -> object:
        raise AssertionError(f"injected encoder must not import {name}")

    monkeypatch.setattr(sentence_transformers, "import_module", unexpected_import)
    SentenceTransformersEmbedder(
        VideoEncoder([[1.0, 0.0]]), model_id="google/embeddinggemma-2", revision=REVISION
    )

    assert video_processor.fetch_videos is decoder
    assert video_processor.fetch_videos("clip.mp4") == "clip.mp4"


def test_embeddinggemma2_video_decoder_uses_pyav_and_keeps_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, dict[str, object]]] = []
    video_processor = SimpleNamespace()
    module = SimpleNamespace(processor=SimpleNamespace(video_processor=video_processor))

    class VideoEncoder(RecordingEncoder):
        def __getitem__(self, _index: int) -> object:
            return module

    def load_video(path: object, **kwargs: object) -> tuple[object, object]:
        calls.append((path, kwargs))
        return path, {"fps": 2}

    def importer(name: str) -> object:
        if name == "sentence_transformers":
            return SimpleNamespace(SentenceTransformer=lambda *_args, **_kwargs: encoder)
        assert name == "transformers.video_utils"
        return SimpleNamespace(load_video=load_video)

    encoder = VideoEncoder([[1.0, 0.0]])
    monkeypatch.setattr(sentence_transformers, "import_module", importer)
    SentenceTransformersEmbedder(
        model_id="google/embeddinggemma-2", revision=REVISION, device="cpu"
    )

    def sample(_metadata: object) -> list[int]:
        return [0]

    assert video_processor.fetch_videos(["first.mp4", "second.mp4"], sample) == [
        ("first.mp4", "second.mp4"),
        ({"fps": 2}, {"fps": 2}),
    ]
    assert calls == [
        (path, {"backend": "pyav", "sample_indices_fn": sample})
        for path in ("first.mp4", "second.mp4")
    ]


@pytest.mark.parametrize("task", (EmbedTask.QUERY, EmbedTask.DOCUMENT))
def test_embeddinggemma2_prefixes_only_text(tmp_path: Path, task: EmbedTask) -> None:
    encoder = RecordingEncoder([[1.0, 0.0]] * 3)
    embedder = SentenceTransformersEmbedder(
        encoder, model_id="google/embeddinggemma-2", revision=REVISION
    )
    image = _asset(tmp_path, "image", Modality.IMAGE, "image/png")
    embedder.embed(
        (
            ModelInput(text="red"),
            ModelInput(assets=(image,)),
            ModelInput(text="red", assets=(image,)),
        ),
        task=task,
    )

    name = "query" if task is EmbedTask.QUERY else "document"
    assert encoder.calls == [
        (
            name,
            [
                encoder.prompts[name] + "red",
                {"image": str(image.path)},
                {"text": encoder.prompts[name] + "red", "image": str(image.path)},
            ],
            None,
        )
    ]
    assert encoder.passed_prompts == [""]


def test_standard_loader_passes_the_immutable_revision_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []
    encoder = RecordingEncoder([[1.0, 0.0]])

    def factory(model_path: str, **kwargs: object) -> RecordingEncoder:
        calls.append((model_path, kwargs))
        return encoder

    def importer(name: str) -> object:
        if name == "sentence_transformers":
            return SimpleNamespace(SentenceTransformer=factory)
        raise ImportError(name)

    monkeypatch.setattr(sentence_transformers, "import_module", importer)
    loaded = SentenceTransformersEmbedder(
        model_id="org/custom",
        revision=REVISION,
        dimension=2,
        device="cpu",
        batch_size=9,
    )

    assert loaded.embedding_model == "org/custom"
    assert calls == [
        (
            "org/custom",
            {
                "revision": REVISION,
                "trust_remote_code": False,
                "device": "cpu",
            },
        ),
    ]
    loaded.embed((ModelInput(text="memory"),))
    assert encoder.batch_sizes == [9]


def test_loader_resolves_an_omitted_revision_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    encoder = RecordingEncoder([[1.0, 0.0]])

    def model_info(model_id: str) -> SimpleNamespace:
        calls.append(model_id)
        return SimpleNamespace(sha=REVISION)

    def factory(model_id: str, **kwargs: object) -> RecordingEncoder:
        calls.append((model_id, kwargs["revision"]))
        return encoder

    modules = {
        "huggingface_hub": SimpleNamespace(model_info=model_info),
        "sentence_transformers": SimpleNamespace(SentenceTransformer=factory),
    }
    monkeypatch.setattr(sentence_transformers, "import_module", modules.__getitem__)
    inferred = SentenceTransformersEmbedder(model_id="org/text")
    pinned = SentenceTransformersEmbedder(encoder, model_id="org/text", revision=REVISION)

    assert calls == ["org/text", ("org/text", REVISION)]
    assert inferred.embedding_space == pinned.embedding_space


@pytest.mark.parametrize("sha", (None, "main", ""))
def test_loader_rejects_unresolved_revisions_before_loading(
    monkeypatch: pytest.MonkeyPatch, sha: str | None
) -> None:
    def imported(name: str) -> SimpleNamespace:
        assert name == "huggingface_hub"
        return SimpleNamespace(model_info=lambda _model: SimpleNamespace(sha=sha))

    monkeypatch.setattr(sentence_transformers, "import_module", imported)
    with pytest.raises(ModelError, match=r"resolve.*revision"):
        SentenceTransformersEmbedder(model_id="org/text")


def test_revision_resolution_maps_hub_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def model_info(_model: str) -> None:
        raise OSError("Hub unavailable")

    monkeypatch.setattr(
        sentence_transformers,
        "import_module",
        lambda _name: SimpleNamespace(model_info=model_info),
    )
    with pytest.raises(ModelError, match=r"resolve.*revision"):
        SentenceTransformersEmbedder(model_id="org/text")


def test_optional_dependency_and_mutable_revision_fail_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    imported: list[str] = []

    def missing(name: str) -> object:
        imported.append(name)
        raise ImportError(name)

    monkeypatch.setattr(sentence_transformers, "import_module", missing)
    with pytest.raises(ValidationError, match="immutable"):
        SentenceTransformersEmbedder(model_id="org/custom", revision="main")
    assert imported == []

    with pytest.raises(ModelError, match="local extra"):
        SentenceTransformersEmbedder(model_id="org/text", revision=REVISION)
    assert imported == ["sentence_transformers"]

    with pytest.raises(ModelError, match="local extra"):
        SentenceTransformersEmbedder(model_id="org/text")
    assert imported == ["sentence_transformers", "huggingface_hub"]


class GatedEncoder(RecordingEncoder):
    def __init__(self) -> None:
        super().__init__([[1.0, 0.0]])
        self.entered = threading.Event()
        self.release = threading.Event()

    def _wait(self, kind: str, sentences: list[object], truncate_dim: int | None) -> Matrix:
        self.calls.append((kind, sentences, truncate_dim))
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("test timed out")
        return Matrix(self.values)

    def encode_query(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
        prompt: str | None = None,
    ) -> Matrix:
        return self._wait("query", sentences, truncate_dim)

    def encode_document(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
        prompt: str | None = None,
    ) -> Matrix:
        return self._wait("document", sentences, truncate_dim)


def test_one_lock_serializes_query_and_document_calls() -> None:
    encoder = GatedEncoder()
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="org/text",
        revision=REVISION,
    )
    batch = (ModelInput(text="memory"),)

    with ThreadPoolExecutor(max_workers=2) as pool:
        document = pool.submit(embedder.embed, batch, EmbedTask.DOCUMENT)
        assert encoder.entered.wait(timeout=5)
        query = pool.submit(embedder.embed, batch, EmbedTask.QUERY)
        assert len(encoder.calls) == 1
        encoder.release.set()
        assert document.result(timeout=5)[0] == (1.0, 0.0)
        assert query.result(timeout=5)[0] == (1.0, 0.0)

    assert sorted(call[0] for call in encoder.calls) == ["document", "query"]


@pytest.mark.parametrize(
    "values",
    (
        [[1.0]],
        [[float("nan"), 1.0]],
        [[1.0, 0.0], [0.0, 1.0]],
    ),
)
def test_invalid_model_outputs_are_rejected(values: list[list[float]]) -> None:
    embedder = SentenceTransformersEmbedder(
        RecordingEncoder(values),
        model_id="org/text",
        revision=REVISION,
        dimension=2,
    )
    with pytest.raises(ModelError, match="invalid response"):
        embedder.embed((ModelInput(text="memory"),))


def test_close_is_idempotent_and_stops_new_calls() -> None:
    encoder = RecordingEncoder([[1.0, 0.0]])
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="org/text",
        revision=REVISION,
    )

    embedder.close()
    embedder.close()

    assert encoder.closed == 1
    with pytest.raises(ModelError, match="closed"):
        embedder.embed((ModelInput(text="memory"),))


def _asset(
    directory: Path,
    asset_id: str,
    modality: Modality,
    media_type: str,
) -> AssetRef:
    return AssetRef(
        id=asset_id,
        modality=modality,
        media_type=media_type,
        size_bytes=1,
        sha256="0" * 64,
        path=directory / asset_id,
    )


class JinaRecordingEncoder:
    def __init__(
        self,
        values: list[list[float]],
        *,
        native_dimension: int = 1024,
    ) -> None:
        self.values = values
        self.native_dimension = native_dimension
        self.config = SimpleNamespace(is_matryoshka=False, matryoshka_dimensions=())
        self.calls: list[tuple[str, list[object], int | None, str | None]] = []

    def supports(self, modality: str | tuple[str, ...]) -> bool:
        del modality
        return False

    def get_embedding_dimension(self) -> int:
        return self.native_dimension

    def encode_query(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
        task: str | None = None,
    ) -> Matrix:
        assert batch_size >= 1
        assert convert_to_numpy is True
        assert normalize_embeddings is False
        self.calls.append(("query", sentences, truncate_dim, task))
        return Matrix(self.values)

    def encode_document(
        self,
        sentences: list[object],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        truncate_dim: int | None,
        task: str | None = None,
    ) -> Matrix:
        assert batch_size >= 1
        assert convert_to_numpy is True
        assert normalize_embeddings is False
        self.calls.append(("document", sentences, truncate_dim, task))
        return Matrix(self.values)


def test_is_jina_v5_omni_model_matches_name_and_local_dir(tmp_path: Path) -> None:
    assert sentence_transformers._is_jina_v5_omni_model("jinaai/Jina-Embeddings-v5-Omni") is True
    assert sentence_transformers._is_jina_v5_omni_model("google/embeddinggemma-2") is False

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "modules.json").write_text('[{"type": "custom_st.Transformer"}]', "utf-8")
    assert sentence_transformers._is_jina_v5_omni_model(str(incomplete)) is False

    complete = tmp_path / "complete"
    complete.mkdir()
    (complete / "modules.json").write_text('[{"type": "custom_st.Transformer"}]', "utf-8")
    (complete / "modeling_jina_embeddings_v5_omni.py").write_text("# stub\n", "utf-8")
    assert sentence_transformers._is_jina_v5_omni_model(str(complete)) is True


def test_local_dir_revision_is_deterministic_and_tracks_changes(tmp_path: Path) -> None:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"hidden_size": 1024}', "utf-8")
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"1234")

    first = sentence_transformers.resolve_hf_revision(str(model_dir), None, kind="embedding")
    second = sentence_transformers._local_dir_revision(model_dir)
    assert first == second
    assert len(first) == 40
    assert all(ch in "0123456789abcdef" for ch in first)

    (model_dir / "config.json").write_text('{"hidden_size": 512}', "utf-8")
    after_config = sentence_transformers.resolve_hf_revision(str(model_dir), None, kind="embedding")
    assert after_config != first

    weights.write_bytes(b"12345678")
    after_weights = sentence_transformers.resolve_hf_revision(
        str(model_dir), None, kind="embedding"
    )
    assert after_weights != after_config


def test_jina_v5_omni_matryoshka_dimensions() -> None:
    for dim in (32, 64, 128, 256, 512, 768, 1024):
        embedder = SentenceTransformersEmbedder(
            JinaRecordingEncoder([[1.0] * dim]),
            model_id="jinaai/jina-embeddings-v5-omni",
            revision=REVISION,
            dimension=dim,
        )
        assert embedder.embedding_dimension == dim

    with pytest.raises(ModelError, match="Matryoshka dimension"):
        SentenceTransformersEmbedder(
            JinaRecordingEncoder([[1.0] * 1024]),
            model_id="jinaai/jina-embeddings-v5-omni",
            revision=REVISION,
            dimension=100,
        )


def test_load_encoder_local_dir_and_jina_omni_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "jina-local"
    model_dir.mkdir()
    captured: list[tuple[str, dict[str, object]]] = []

    class DummyFirstModule:
        pass

    class DummyLoadedEncoder:
        def __init__(self) -> None:
            self._first = DummyFirstModule()

        def __getitem__(self, index: int) -> object:
            assert index == 0
            return self._first

    loaded = DummyLoadedEncoder()
    import sys

    owner_module = sys.modules[DummyFirstModule.__module__]
    old_frames = owner_module.__dict__.get("EVAL_VIDEO_NUM_FRAMES", _SENTINEL)
    old_pixels = owner_module.__dict__.get("EVAL_VIDEO_MAX_PIXELS", _SENTINEL)

    def fake_factory(model_id: str, **kwargs: object) -> object:
        captured.append((model_id, dict(kwargs)))
        return loaded

    monkeypatch.setattr(
        sentence_transformers,
        "import_module",
        lambda name: (
            SimpleNamespace(SentenceTransformer=fake_factory)
            if name == "sentence_transformers"
            else (_ for _ in ()).throw(AssertionError(name))
        ),
    )
    try:
        sentence_transformers._load_encoder(
            str(model_dir),
            revision=REVISION,
            device="cpu",
            dtype="bfloat16",
            modalities=None,
            trust_remote_code=True,
            is_jina_omni=True,
            video_max_frames=6,
        )
        assert len(captured) == 1
        called_id, kwargs = captured[0]
        assert called_id == str(model_dir)
        assert "revision" not in kwargs
        assert kwargs["trust_remote_code"] is True
        assert kwargs["model_kwargs"] == {"dtype": "bfloat16", "default_task": "retrieval"}
        assert owner_module.__dict__["EVAL_VIDEO_NUM_FRAMES"] == 6
        assert owner_module.__dict__["EVAL_VIDEO_MAX_PIXELS"] == 6 * 256 * 256 * 2
    finally:
        if old_frames is _SENTINEL:
            owner_module.__dict__.pop("EVAL_VIDEO_NUM_FRAMES", None)
        else:
            owner_module.__dict__["EVAL_VIDEO_NUM_FRAMES"] = old_frames
        if old_pixels is _SENTINEL:
            owner_module.__dict__.pop("EVAL_VIDEO_MAX_PIXELS", None)
        else:
            owner_module.__dict__["EVAL_VIDEO_MAX_PIXELS"] = old_pixels


_SENTINEL = object()


def test_jina_v5_omni_prepares_single_and_multimodal_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    img_path = tmp_path / "photo.png"
    pil_image.new("RGBA", (8, 8), (10, 20, 30, 255)).save(img_path)

    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)

    vid_path = tmp_path / "clip.mp4"
    vid_path.write_bytes(b"fake-video")
    fake_frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(
        sentence_transformers,
        "_load_video_frames_uint8",
        lambda path, *, max_frames=8, max_side=448: fake_frames,
    )

    encoder = JinaRecordingEncoder([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], native_dimension=2)
    embedder = SentenceTransformersEmbedder(
        encoder,
        model_id="jinaai/jina-embeddings-v5-omni",
        revision=REVISION,
        dimension=2,
        video_max_frames=4,
    )
    img_ref = AssetRef(
        id="img",
        modality=Modality.IMAGE,
        media_type="image/png",
        size_bytes=img_path.stat().st_size,
        sha256="1" * 64,
        path=img_path,
    )
    wav_ref = AssetRef(
        id="wav",
        modality=Modality.AUDIO,
        media_type="audio/wav",
        size_bytes=wav_path.stat().st_size,
        sha256="2" * 64,
        path=wav_path,
    )
    vid_ref = AssetRef(
        id="vid",
        modality=Modality.VIDEO,
        media_type="video/mp4",
        size_bytes=vid_path.stat().st_size,
        sha256="3" * 64,
        path=vid_path,
    )

    embedder.embed(
        (
            ModelInput(text="hello"),
            ModelInput(text="scene", assets=(img_ref, wav_ref)),
            ModelInput(assets=(vid_ref,)),
        ),
        EmbedTask.QUERY,
    )

    assert len(encoder.calls) == 1
    kind, prepared, truncate_dim, task = encoder.calls[0]
    assert kind == "query"
    assert truncate_dim is None
    assert task == "retrieval"
    assert prepared[0] == "hello"
    combo = prepared[1]
    assert isinstance(combo, tuple)
    assert len(combo) == 3
    assert combo[0] == "scene"
    assert combo[1].mode == "RGB"
    assert isinstance(combo[2], np.ndarray)
    assert prepared[2] is fake_frames


def test_load_video_frames_uint8_rejects_missing_video_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vid_path = tmp_path / "audio_only.mp4"
    vid_path.write_bytes(b"stub")

    class EmptyContainer:
        streams = SimpleNamespace(video=[])

        def __enter__(self) -> EmptyContainer:
            return self

        def __exit__(self, *args: object) -> None:
            del args

    from importlib import import_module as real_import

    fake_av = SimpleNamespace(open=lambda path: EmptyContainer())
    monkeypatch.setattr(
        sentence_transformers,
        "import_module",
        lambda name: fake_av if name == "av" else real_import(name),
    )

    with pytest.raises(ModelError, match="no video stream"):
        sentence_transformers._load_video_frames_uint8(vid_path)
