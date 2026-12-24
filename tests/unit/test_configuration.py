from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx2 as httpx
import openai
import pytest
from _feature_support import TinyEmbedder
from pydantic import SecretStr
from pydantic import ValidationError as PydanticValidationError

import sensemem.configuration as configuration
import sensemem.models.openai_completion as completion_adapter
from sensemem import (
    EvidenceGeneration,
    Memory,
    MemorySettings,
    MemorySpec,
    Modality,
    OpenAIEmbedder,
    RetrievalMode,
)
from sensemem.configuration import build_memory_composition
from sensemem.exceptions import ValidationError
from sensemem.models.base import (
    GenerationBackend,
    VisionDescriptionBackend,
)
from sensemem.types import IndexQuantization


def test_sentence_transformers_config_allows_omitting_revision() -> None:
    config = MemorySpec.model_validate(
        {"embedding": {"provider": "sentence-transformers", "model": "org/text"}}
    )
    assert isinstance(config.embedding, configuration.SentenceTransformersEmbeddingConfig)
    assert config.embedding.revision is None


def test_local_embedding_config_forwards_precision_and_encoder_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    marker = object()

    def build(**values: object) -> object:
        captured.update(values)
        return marker

    monkeypatch.setattr(configuration, "SentenceTransformersEmbedder", build)
    spec = configuration.SentenceTransformersEmbeddingConfig.model_validate(
        {
            "provider": "sentence-transformers",
            "model": "google/embeddinggemma-2",
            "device": "cuda:1",
            "dtype": "bfloat16",
            "modalities": ["text", "video"],
            "dimension": 256,
        }
    )
    assert configuration._build_embedding(spec) is marker
    assert captured == {
        "model_id": "google/embeddinggemma-2",
        "revision": None,
        "dimension": 256,
        "device": "cuda:1",
        "batch_size": 32,
        "dtype": "bfloat16",
        "modalities": frozenset({Modality.TEXT, Modality.VIDEO}),
    }


def test_top_level_retention_is_rejected_before_constructing_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_build(_config: configuration.EmbeddingProviderConfig) -> TinyEmbedder:
        pytest.fail("invalid configuration must not allocate a backend")

    monkeypatch.setattr(configuration, "_build_embedding", unexpected_build)
    with pytest.raises(ValidationError, match="retention"):
        build_memory_composition(
            {
                "embedding": {"provider": "openai"},
                "retention": {"media_days": 7},
            }
        )


def test_declarative_config_is_typed_strict_and_keeps_local_policy_separate(
    tmp_path: Path,
) -> None:
    config = MemorySpec.model_validate(
        {
            "data_dir": tmp_path,
            "embedding": {
                "provider": "openai",
                "model": "text-embedding-3-small",
                "dimension": 768,
            },
            "generation": {
                "provider": "openai",
                "model": "gpt-5-mini",
                "temperature": 0.1,
            },
            "speech": {"provider": "funasr", "device": "cuda:1"},
            "plugins": [
                {
                    "factory": "sensemem.plugin.face",
                    "options": {
                        "provider": "opencv",
                        "detector_model": tmp_path / "yunet.onnx",
                        "recognizer_model": tmp_path / "sface.onnx",
                    },
                },
                {
                    "factory": "sensemem.plugin.voiceprint",
                    "options": {"similarity_threshold": 0.72, "open_set_clustering": True},
                },
                {
                    "factory": "sensemem.plugin.doa",
                    "options": {"layout": "linear", "spacing_m": 0.05, "max_sources": 3},
                },
            ],
            "settings": {
                "writeback": False,
                "index_quantization": "fp16",
                "retrieval_mode": "lexical",
            },
        }
    )

    assert isinstance(config.embedding, configuration.OpenAIEmbeddingConfig)
    assert isinstance(config.generation, configuration.OpenAIGenerationConfig)
    assert isinstance(config.speech, configuration.FunASRSpeechConfig)
    assert len(config.plugins) == 3
    assert config.settings == MemorySettings(
        writeback=False,
        index_quantization=IndexQuantization.FP16,
        retrieval_mode=RetrievalMode.LEXICAL,
    )
    with pytest.raises(PydanticValidationError, match="extra_forbidden"):
        MemorySpec.model_validate(
            {
                "face": {
                    "provider": "opencv",
                    "detector_model": tmp_path / "yunet.onnx",
                    "recognizer_model": tmp_path / "sface.onnx",
                }
            }
        )
    with pytest.raises(PydanticValidationError, match="extra_forbidden"):
        MemorySpec.model_validate(
            {
                "embedding": {"provider": "openai", "unexpected": True},
            }
        )


def test_builtin_biometric_and_doa_plugin_factories(tmp_path: Path) -> None:
    from sensemem.builtin_plugins.doa import DoAPlugin
    from sensemem.builtin_plugins.face import FacePlugin
    from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin

    comp = configuration.build_memory_composition(
        {
            "data_dir": tmp_path,
            "plugins": [
                {
                    "factory": "sensemem.plugin.face",
                    "options": {
                        "gallery": {"alice": [1.0, 0.0]},
                        "similarity_threshold": 0.75,
                        "camera_fov_deg": 110.0,
                    },
                },
                {
                    "factory": "sensemem.plugin.voiceprint",
                    "options": {
                        "voice_gallery_f0": {"alice": 210.0},
                        "embedding_gallery": {"alice": [0.0, 1.0]},
                        "open_set_clustering": False,
                    },
                },
                {
                    "factory": "sensemem.plugin.doa",
                    "options": {"layout": "linear", "spacing_m": 0.05, "max_sources": 3},
                },
            ],
        }
    )
    try:
        face_p, voice_p, doa_p = comp.plugins.plugins
        assert isinstance(face_p, FacePlugin)
        assert isinstance(voice_p, VoiceprintPlugin)
        assert isinstance(doa_p, DoAPlugin)
        assert doa_p.geometry.layout == "linear"
        assert doa_p.manifest.plugin_id == "sensemem.builtin.doa"
    finally:
        comp.close()

    with pytest.raises(ValidationError, match="unsupported options"):
        configuration.build_memory_composition(
            {"plugins": [{"factory": "sensemem.plugin.face", "options": {"bogus": 1}}]}
        )
    with pytest.raises(ValidationError, match="provider='opencv'"):
        configuration.build_memory_composition(
            {
                "plugins": [
                    {
                        "factory": "sensemem.plugin.face",
                        "options": {"detector_model": tmp_path / "d.onnx"},
                    }
                ]
            }
        )
    with pytest.raises(ValidationError, match="unsupported voiceprint plugin provider"):
        configuration.build_memory_composition(
            {
                "plugins": [
                    {"factory": "sensemem.plugin.voiceprint", "options": {"provider": "unknown"}}
                ]
            }
        )
    with pytest.raises(ValidationError, match="layout must be"):
        configuration.build_memory_composition(
            {"plugins": [{"factory": "sensemem.plugin.doa", "options": {"layout": "hex"}}]}
        )


@pytest.mark.parametrize(
    "config",
    (
        {"embedding": {"provider": "openai", "dimension": True}},
        {
            "embedding": {"provider": "openai"},
            "generation": {"provider": "openai", "temperature": True},
        },
        {
            "embedding": {"provider": "openai"},
            "settings": {"writeback": "false"},
        },
        {
            "embedding": {"provider": "openai"},
            "settings": {"access_reinforcement": "false"},
        },
        {
            "embedding": {"provider": "openai"},
            "settings": {"evidence_budget_chars": True},
        },
    ),
)
def test_declarative_config_does_not_coerce_boolean_or_numeric_fields(
    config: dict[str, object],
) -> None:
    with pytest.raises(PydanticValidationError):
        MemorySpec.model_validate(config)


@pytest.mark.parametrize(
    "base_url",
    (
        "embed.example.test",
        "/v1",
        "ftp://models.example.test/v1",
        "http://example.com:bad/v1",
        "http://example.com:99999/v1",
        "http://exa mple.com/v1",
        "http://example.com\\private/v1",
    ),
)
def test_openai_base_url_requires_an_absolute_http_url(base_url: str) -> None:
    with pytest.raises(PydanticValidationError, match="absolute HTTP or HTTPS URL"):
        MemorySpec.model_validate({"embedding": {"provider": "openai", "base_url": base_url}})


def test_declarative_memory_settings_validate_every_range() -> None:
    invalid = {
        "minimum_relevance": 2,
        "ambiguity_margin": -1,
        "decay_half_life_days": 0,
        "evidence_budget_chars": 0,
    }

    with pytest.raises(PydanticValidationError) as failure:
        MemorySpec.model_validate(
            {
                "embedding": {"provider": "openai"},
                "settings": invalid,
            }
        )

    assert {tuple(issue["loc"]) for issue in failure.value.errors()} == {
        ("settings", field) for field in invalid
    }


def test_local_policy_defaults_stay_pinned_to_their_recorded_provenance() -> None:
    # Every default here is public contract, and two of them are calibration constants whose
    # provenance is recorded next to the field in plugins.py. Asserting the whole value means a
    # silent change to any single default fails here rather than only in a benchmark months later.
    defaults = MemorySettings()

    assert defaults == MemorySettings(
        index_quantization=IndexQuantization.NONE,
        retrieval_mode=RetrievalMode.HYBRID,
        minimum_relevance=0.10,
        ambiguity_margin=0.01,
        evidence_budget_chars=24_000,
        decay_half_life_days=None,
        writeback=True,
        access_reinforcement=True,
        progressive_zoom="reactive",
    )
    # The kernel and the declarative path must read the same defaults; a divergence would make
    # Memory(...) and Memory.from_config({}) two different products.
    assert (
        MemorySpec.model_validate({"embedding": {"provider": "openai"}}).settings
        == MemorySettings()
    )


def test_declarative_error_paths_match_the_input_shape() -> None:
    with pytest.raises(ValidationError) as failure:
        configuration._validated_config({"embedding": {"provider": "openai", "dimension": 0}})

    assert str(failure.value).startswith("config.embedding.dimension:")


def test_builtin_openai_generation_config_maps_friendly_names_to_the_sdk_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    marker = cast(
        GenerationBackend,
        SimpleNamespace(generation_capabilities=frozenset({Modality.TEXT}), close=lambda: None),
    )

    def build(_backend_type: object, **values: object) -> GenerationBackend:
        captured.update(values)
        return marker

    monkeypatch.setattr(configuration, "_owned_openai", build)
    spec = configuration.OpenAIGenerationConfig(
        provider="openai",
        model="gpt-5-mini",
        modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
        temperature=0.1,
        max_tokens=512,
        base_url="http://localhost:11434/v1",
        timeout=20,
        max_retries=1,
    )

    assert configuration._build_generation(spec) is marker
    assert captured == {
        "base_url": "http://localhost:11434/v1",
        "timeout": 20.0,
        "max_retries": 1,
        "generation_model": "gpt-5-mini",
        "generation_capabilities": frozenset({Modality.TEXT, Modality.IMAGE}),
        "generation_response_format": "json_schema",
        "generation_store": False,
        "generation_temperature": 0.1,
        "generation_max_tokens": 512,
    }


def test_builtin_openai_generation_maps_on_demand_media_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    marker = cast(
        GenerationBackend,
        SimpleNamespace(generation_capabilities=frozenset({Modality.TEXT}), close=lambda: None),
    )

    def build(_backend_type: object, **values: object) -> GenerationBackend:
        captured.update(values)
        return marker

    monkeypatch.setattr(configuration, "_owned_openai", build)
    spec = configuration.OpenAIGenerationConfig(
        provider="openai", media_policy="on_demand", media_max_items=3, media_max_tokens=4096
    )
    built = configuration._build_generation(spec)
    assert isinstance(built, EvidenceGeneration)
    assert built.resources()[0] is marker
    assert "generation_media_policy" not in captured
    assert "generation_media_max_items" not in captured
    assert captured["generation_media_max_tokens"] == 4096


def test_builtin_openai_generation_stream_is_explicitly_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    marker = cast(GenerationBackend, object())

    def build(_backend_type: object, **values: object) -> GenerationBackend:
        captured.update(values)
        return marker

    monkeypatch.setattr(configuration, "_owned_openai", build)
    spec = configuration.OpenAIGenerationConfig(provider="openai", stream=True)

    assert configuration._build_generation(spec) is marker
    assert captured["generation_stream"] is True


def test_builtin_openai_embedding_config_maps_friendly_names_to_the_sdk_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    marker = object()

    def build(_backend_type: object, **values: object) -> object:
        captured.update(values)
        return marker

    monkeypatch.setattr(configuration, "_owned_openai", build)
    spec = configuration.OpenAIEmbeddingConfig(
        provider="openai",
        model="fixture-embedding-model",
        dimension=2048,
        modalities=frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO}),
        request_format="messages",
        base_url="http://localhost:8000/v1",
        timeout=600,
    )

    assert configuration._build_embedding(spec) is marker
    assert captured == {
        "base_url": "http://localhost:8000/v1",
        "timeout": 600.0,
        "embedding_model": "fixture-embedding-model",
        "embedding_dimension": 2048,
        "embedding_capabilities": frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO}),
        "embedding_request_format": "messages",
    }


def test_declarative_openai_embedding_defaults_stay_text_and_input_shaped() -> None:
    spec = configuration.OpenAIEmbeddingConfig(provider="openai")

    assert spec.modalities == frozenset({Modality.TEXT})
    assert spec.request_format == "input"

    with pytest.raises(PydanticValidationError, match="request_format"):
        configuration.OpenAIEmbeddingConfig.model_validate(
            {"provider": "openai", "request_format": "chat"}
        )


def test_embeddinggemma2_vllm_config_embeds_documents_and_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://127.0.0.1:8000/v1/embeddings"
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["model"] == "google/embeddinggemma-2"
        assert payload["add_special_tokens"] is True
        assert "dimensions" not in payload
        return httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [1.0, *([0.0] * 767)]}]}
        )

    real_openai = openai.OpenAI
    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(
            openai,
            "OpenAI",
            lambda **values: real_openai(http_client=http_client, **values),
        )
        with Memory.from_config(
            {
                "data_dir": tmp_path,
                "embedding": {
                    "provider": "openai",
                    "model": "google/embeddinggemma-2",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "api_key": "EMPTY",
                    "dimension": 768,
                    "modalities": ["text", "image", "audio", "video"],
                    "request_format": "messages",
                },
            }
        ) as memory:
            record = memory.add("Ada prefers tea.")
            hits = memory.search("Ada's preferred drink").hits

    assert hits[0].id == record.id
    assert len(requests) == 2
    first_messages = requests[0]["messages"]
    second_messages = requests[1]["messages"]
    assert isinstance(first_messages, list) and isinstance(second_messages, list)
    assert first_messages[0]["content"] == [
        {"type": "text", "text": "title: none | text: Ada prefers tea."}
    ]
    assert second_messages[0]["content"] == [
        {"type": "text", "text": "task: search result | query: Ada's preferred drink"}
    ]


def test_declarative_openai_embedding_rejects_a_model_that_declares_no_modality() -> None:
    # An empty set builds a Memory whose every write fails with "does not support: text". The
    # value is out of range, so it is refused here rather than at the first add.
    with pytest.raises(PydanticValidationError, match="too_short"):
        MemorySpec.model_validate(
            {
                "embedding": {
                    "provider": "openai",
                    "model": "m",
                    "dimension": 8,
                    "modalities": [],
                }
            }
        )


def _caption_response(*captions: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"content": json.dumps({"descriptions": list(captions)})},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1_200, "completion_tokens": 24, "total_tokens": 1_224},
        },
    )


def test_declarative_generation_slot_carries_every_control_through_the_real_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise declarative controls through the real factory with only HTTP transport replaced."""

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            count = len(json.loads(request.content)["input"])
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": position, "embedding": [1.0, 0.0, 0.0, 0.0]}
                        for position in range(count)
                    ]
                },
            )
        assert (
            "Give only the answer to the question"
            in json.loads(request.content)["messages"][0]["content"]
        )
        if not json.loads(request.content).get("stream"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"index": 0, "message": {"content": "391"}, "finish_reason": "stop"}
                    ]
                },
            )
        # ask answers over the streaming path, so the same wiring has to hold for deltas.
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "answer-model",
            "choices": [{"index": 0, "delta": {"content": "391"}, "finish_reason": "stop"}],
        }
        return httpx.Response(
            200,
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    real_openai = openai.OpenAI
    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(
            openai,
            "OpenAI",
            lambda **_values: real_openai(
                api_key="test-key",
                base_url="https://models.example.test/v1",
                http_client=http_client,
                max_retries=0,
            ),
        )
        with Memory.from_config(
            {
                "data_dir": tmp_path,
                "embedding": {"provider": "openai", "model": "tiny-test", "dimension": 4},
                "generation": {
                    "provider": "openai",
                    "model": "answer-model",
                    # Every optional control at once: a keyword the factory forgets fails here.
                    "temperature": 0.0,
                    "seed": 7,
                    "max_tokens": 64,
                    "video_limit": 4,
                    "min_video_seconds": 2.0,
                    "answer_style": "concise",
                    "extra_body": {"top_k": 20},
                },
            }
        ) as memory:
            memory.add("Ada counted 391 birds.")
            answered = memory.ask("How many birds?")

    assert answered.answer == "391"


def _openai_slot_stub(
    monkeypatch: pytest.MonkeyPatch,
    http_client: httpx.Client,
) -> None:
    """Route the embedding slot to TinyEmbedder and every completion slot to the real adapter.

    The point of this test is the wiring, so the describer has to be the bundled OpenAICompletion
    that build_memory_composition really builds; only its HTTP transport is faked.
    """

    def build(_backend_type: object, **values: object) -> object:
        if "generation_model" not in values:
            return TinyEmbedder()
        return completion_adapter.OpenAICompletion(
            openai.OpenAI(
                api_key="test-key",
                base_url="https://vision.example.test/v1",
                http_client=http_client,
                max_retries=0,
            ),
            **values,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(configuration, "_owned_openai", build)


def test_the_vision_slot_stays_off_unless_it_is_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Omitting vision leaves vision_describer None and makes no vision model calls."""
    calls: list[object] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return _caption_response("never asked for")

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        _openai_slot_stub(monkeypatch, http_client)
        composition = build_memory_composition(
            {
                "data_dir": tmp_path,
                "embedding": {"provider": "openai", "model": "tiny-test", "dimension": 4},
                "generation": {"provider": "openai", "model": "answer-model"},
            }
        )
        try:
            assert composition.plugins.vision_describer is None
        finally:
            composition.close()

    assert calls == []


def test_the_vision_slot_accepts_only_visual_modalities(tmp_path: Path) -> None:
    base = {"data_dir": tmp_path, "embedding": {"provider": "openai"}}

    for modalities in (["text", "image"], ["audio"], []):
        with pytest.raises(PydanticValidationError):
            MemorySpec.model_validate(
                {**base, "vision": {"provider": "openai", "modalities": modalities}}
            )

    # video_limit shapes an answer, not a caption, so it is not part of this slot either.
    with pytest.raises(PydanticValidationError, match="extra_forbidden"):
        MemorySpec.model_validate({**base, "vision": {"provider": "openai", "video_limit": 4}})

    described = MemorySpec.model_validate(
        {**base, "vision": {"provider": "openai", "modalities": ["image", "video"]}}
    ).vision
    assert isinstance(described, configuration.OpenAIVisionConfig)
    assert described.modalities == frozenset({Modality.IMAGE, Modality.VIDEO})
    # Image alone by default: a video costs four sampled stills, so it is opted into.
    assert MemorySpec.model_validate(
        {**base, "vision": {"provider": "openai"}}
    ).vision.modalities == frozenset({Modality.IMAGE})  # type: ignore[union-attr]


def test_the_vision_slot_forwards_its_own_transport_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """max_retries and timeout have to reach the describer's client, not just validate.

    The describer's fail-open is what keeps a throttled endpoint from losing memories, and it is
    also what makes a throttled ingest lose every caption in the burst instead of failing loudly.
    Retries are the first line against that, so the slot's own budget must be reachable from
    configuration rather than inherited from the SDK default.
    """
    captured: dict[str, object] = {}
    marker = cast(VisionDescriptionBackend, object())

    def build(_backend_type: object, **values: object) -> VisionDescriptionBackend:
        captured.update(values)
        return marker

    monkeypatch.setattr(configuration, "_owned_openai", build)
    spec = configuration.OpenAIVisionConfig(
        provider="openai",
        model="fixture-vision-model",
        modalities=frozenset({Modality.IMAGE, Modality.VIDEO}),
        base_url="https://example.invalid/api/v1",
        api_key=SecretStr("caption-key"),
        timeout=300,
        max_retries=5,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    assert configuration._build_vision(spec) is marker
    assert captured == {
        "base_url": "https://example.invalid/api/v1",
        "api_key": "caption-key",
        "timeout": 300.0,
        "max_retries": 5,
        "generation_model": "fixture-vision-model",
        "generation_capabilities": frozenset({Modality.IMAGE, Modality.VIDEO}),
        "generation_response_format": "json_schema",
        "generation_store": False,
        "generation_extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def test_declarative_vision_slot_constructs_vision_describer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def respond(_request: httpx.Request) -> httpx.Response:
        return _caption_response("caption")

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        _openai_slot_stub(monkeypatch, http_client)
        composition = build_memory_composition(
            {
                "data_dir": tmp_path,
                "embedding": {"provider": "openai", "model": "tiny-test", "dimension": 4},
                "vision": {"provider": "openai", "model": "caption-model"},
            }
        )
        try:
            assert composition.plugins.vision_describer is not None
            assert composition.plugins.vision_describer.vision_model == "caption-model"
        finally:
            composition.close()


def test_builtin_openai_generation_maps_optional_request_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def build(_backend_type: object, **values: object) -> GenerationBackend:
        captured.update(values)
        return cast(GenerationBackend, object())

    monkeypatch.setattr(configuration, "_owned_openai", build)
    configuration._build_generation(configuration.OpenAIGenerationConfig(provider="openai"))
    assert "generation_request_max_bytes" not in captured
    configuration._build_generation(
        configuration.OpenAIGenerationConfig(provider="openai", request_max_bytes=1_000_000)
    )
    assert captured["generation_request_max_bytes"] == 1_000_000


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "1000"])
def test_generation_request_budget_requires_a_positive_integer(value: object) -> None:
    with pytest.raises(PydanticValidationError):
        configuration.OpenAIGenerationConfig.model_validate(
            {"provider": "openai", "request_max_bytes": value}
        )
    with pytest.raises(ValidationError):
        completion_adapter.OpenAICompletion(generation_request_max_bytes=cast(int, value))


def test_routed_generation_owns_children(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    built: list[object] = []

    def build(_backend_type: object, **values: object) -> object:
        if _backend_type is OpenAIEmbedder:
            embedding = TinyEmbedder()
            built.append(embedding)
            return embedding
        backend = completion_adapter.OpenAICompletion(
            generation_capabilities=cast(
                frozenset[Modality],
                values.get(
                    "generation_capabilities",
                    frozenset({Modality.TEXT}),
                ),
            ),
        )
        built.append(backend)
        return backend

    monkeypatch.setattr(configuration, "_owned_openai", build)
    generation = {
        "provider": "openai",
        "model": "fixture",
        "media_policy": "on_demand",
        "routes": [{"provider": "openai", "model": "visual", "modalities": ["text", "image"]}],
    }
    composition = build_memory_composition(
        {
            "data_dir": tmp_path,
            "embedding": {"provider": "openai"},
            "generation": generation,
        }
    )
    try:
        assert len(built) == 3
        assert composition.plugins.answerer is not None
        assert composition.plugins.answerer.generation_capabilities == {
            Modality.TEXT,
            Modality.IMAGE,
        }
    finally:
        composition.close()


def test_failed_evidence_composition_closes_its_generation_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    closed: list[bool] = []

    class Backend(completion_adapter.OpenAICompletion):
        def close(self) -> None:
            closed.append(True)

    backend = Backend()
    monkeypatch.setattr(configuration, "_owned_openai", lambda _backend_type, **_values: backend)
    spec = configuration.OpenAIGenerationConfig(
        provider="openai",
        offline_gazetteer=configuration.OfflineGazetteerConfig(
            index_path=tmp_path / "missing.sqlite3", index_sha256="a" * 64
        ),
    )
    with pytest.raises(ValidationError):
        configuration._build_generation(spec)
    assert closed == [True]
