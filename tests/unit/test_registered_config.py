"""Application factories compose external capabilities before any local store opens."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from _feature_support import TinyEmbedder

import sensemem.configuration as configuration
from sensemem import (
    AssetRef,
    Memory,
    MemorySpec,
    Modality,
    ModelInput,
    PluginConfig,
    PluginFactory,
    ValidationError,
    build_memory_composition,
)
from sensemem._resources import Closable


class ExternalEmbedder(TinyEmbedder):
    embedding_capabilities = frozenset({Modality.TEXT})

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class ExternalASR:
    transcription_capabilities = frozenset({Modality.AUDIO})
    transcription_model = "external-asr-test"
    transcription_space = "external-asr-test:v1"

    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.calls = 0
        self.closed = 0

    def transcribe(self, assets: Sequence[AssetRef]) -> tuple[str, ...]:
        self.calls += 1
        return (self.transcript,) * len(assets)

    def close(self) -> None:
        self.closed += 1


class ExternalReranker:
    reranking_capabilities = frozenset({Modality.TEXT})
    reranking_model = "external-reranker-test"

    def __init__(self, entries: Mapping[str, float]) -> None:
        self.entries = dict(entries)
        self.calls = 0
        self.closed = 0

    def rerank(
        self,
        query: ModelInput,
        documents: Sequence[ModelInput],
    ) -> tuple[float, ...]:
        del query
        self.calls += 1
        return tuple(self.entries.get(doc.text, 0.5) for doc in documents)

    def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize("typed", [False, True])
def test_registered_embedder_asr_and_reranker_factories_receive_options_and_reach_the_sdk(
    tmp_path: Path, typed: bool
) -> None:
    embedder = ExternalEmbedder()
    asr = ExternalASR("The spare key is in the workshop")
    reranker = ExternalReranker({"The spare key is in the workshop": 0.9})
    received: dict[str, Mapping[str, object]] = {}

    def build_embedder(options: Mapping[str, object]) -> ExternalEmbedder:
        received["embedder"] = dict(options)
        return embedder

    def build_asr(options: Mapping[str, object]) -> ExternalASR:
        received["asr"] = dict(options)
        return asr

    def build_reranker(options: Mapping[str, object]) -> ExternalReranker:
        received["reranker"] = dict(options)
        return reranker

    factories: dict[str, PluginFactory] = {
        "application_encoder": build_embedder,
        "application_asr": build_asr,
        "application_reranker": build_reranker,
    }
    config: dict[str, object] = {
        "data_dir": str(tmp_path / "memory"),
        "embedding": {"factory": "application_encoder", "options": {"checkpoint": "encoder-a"}},
        "speech": {"factory": "application_asr", "options": {"language": "en"}},
        "reranking": {
            "factory": "application_reranker",
            "options": {"entries": {"episodic": 1.0}},
        },
        "settings": {"minimum_relevance": 0, "ambiguity_margin": 0},
    }
    declared = MemorySpec.model_validate(config) if typed else config
    with Memory.from_config(declared, factories=factories) as memory:
        record = memory.add("The spare key is in the workshop")
        memory.add("Unrelated garage inventory note")
        assert memory.search("spare key").hits[0].id == record.id
        assert reranker.calls >= 1
        assert memory.capabilities.transcription_space == ExternalASR.transcription_space
    assert received == {
        "embedder": {"checkpoint": "encoder-a"},
        "asr": {"language": "en"},
        "reranker": {"entries": {"episodic": 1.0}},
    }
    assert embedder.closed == asr.closed == reranker.closed == 1


def test_unknown_registered_factory_fails_before_opening_storage(tmp_path: Path) -> None:
    data_dir = tmp_path / "unopened"
    with pytest.raises(ValidationError, match="unregistered plugin factory"):
        Memory.from_config(
            {
                "data_dir": str(data_dir),
                "embedding": {"factory": "package.module.factory"},
            },
            factories={},
        )
    assert not data_dir.exists()


@pytest.mark.parametrize("slot", ["speech", "reranking"])
def test_incompatible_factory_result_and_previously_created_plugins_are_closed(
    tmp_path: Path, slot: str
) -> None:
    class WrongCapability:
        closed = 0

        def close(self) -> None:
            self.closed += 1

    embedder = ExternalEmbedder()
    wrong = WrongCapability()
    config: dict[str, object] = {
        "data_dir": str(tmp_path / "unopened"),
        "embedding": {"factory": "encoder"},
        slot: {"factory": "wrong"},
    }
    with pytest.raises(ValidationError, match="incompatible capability"):
        Memory.from_config(
            config,
            factories={"encoder": lambda _options: embedder, "wrong": lambda _options: wrong},
        )
    assert embedder.closed == wrong.closed == 1
    assert not (tmp_path / "unopened").exists()


@pytest.mark.parametrize("failure", ["raises", "wrong_protocol"])
def test_a_later_reranker_factory_failure_closes_earlier_resources_only_once(
    tmp_path: Path, failure: str
) -> None:
    embedder = ExternalEmbedder()

    def fail(_options: Mapping[str, object]) -> Closable:
        if failure == "raises":
            raise RuntimeError("factory failed")
        return embedder

    expected_error = RuntimeError if failure == "raises" else ValidationError
    with pytest.raises(expected_error):
        build_memory_composition(
            {
                "data_dir": str(tmp_path / "unopened"),
                "embedding": {"factory": "encoder"},
                "reranking": {"factory": "fail"},
            },
            factories={
                "encoder": lambda _options: embedder,
                "fail": fail,
            },
        )
    assert embedder.closed == 1
    assert not (tmp_path / "unopened").exists()


@pytest.mark.parametrize("missing", [False, True])
def test_native_config_supports_registered_rerankers_and_cleans_up_unknown_factories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    embedder = ExternalEmbedder()

    def build_embedding(_config: configuration.EmbeddingProviderConfig) -> ExternalEmbedder:
        return embedder

    monkeypatch.setattr(configuration, "_build_embedding", build_embedding)
    received: list[Mapping[str, object]] = []

    def build_reranker(options: Mapping[str, object]) -> ExternalReranker:
        received.append(dict(options))
        return ExternalReranker({"workshop": 0.9})

    config = MemorySpec.model_validate(
        {
            "data_dir": str(tmp_path / "memory"),
            "embedding": {"provider": "openai"},
            "reranking": {"factory": "rerank", "options": {"tag": "workshop"}},
        }
    )
    if missing:
        with pytest.raises(ValidationError, match="unregistered plugin factory"):
            Memory.from_config(config)
        assert received == []
        assert not (tmp_path / "memory").exists()
    else:
        with Memory.from_config(config, factories={"rerank": build_reranker}) as memory:
            assert memory._backends.reranker is not None
        assert received == [{"tag": "workshop"}]
    assert embedder.closed == 1


def test_composition_builds_owned_plugins_without_opening_a_store(tmp_path: Path) -> None:
    embedder = ExternalEmbedder()
    config = MemorySpec(
        data_dir=tmp_path / "unopened",
        embedding=PluginConfig(factory="encoder", options={"revision": "fixed"}),
    )
    composition = build_memory_composition(
        spec=config, factories={"encoder": lambda _options: embedder}
    )
    assert composition.plugins.embedder is embedder
    assert not composition.data_dir.exists()
    composition.close()
    assert embedder.closed == 1


@pytest.mark.parametrize("invalid", ["declaration", "settings"])
def test_invalid_memory_assembly_closes_the_factory_resource_once(
    tmp_path: Path, invalid: str
) -> None:
    class InvalidEmbedder(ExternalEmbedder):
        embedding_dimension = 0 if invalid == "declaration" else 4

    embedder = InvalidEmbedder()
    config: dict[str, object] = {
        "data_dir": str(tmp_path / "unopened"),
        "embedding": {"factory": "encoder"},
    }
    if invalid == "settings":
        # RABITQ is valid in MemorySpec on its own, then fails assembly against dimension 4.
        config["settings"] = {"index_quantization": "rabitq"}
    with pytest.raises(ValidationError):
        Memory.from_config(
            config,
            factories={"encoder": lambda _options: embedder},
        )
    assert embedder.closed == 1
    assert not (tmp_path / "unopened").exists()


def test_invalid_settings_spec_fails_before_invoking_factories(tmp_path: Path) -> None:
    embedder = ExternalEmbedder()
    calls = 0

    def build_encoder(_options: Mapping[str, object]) -> ExternalEmbedder:
        nonlocal calls
        calls += 1
        return embedder

    with pytest.raises(ValidationError):
        Memory.from_config(
            {
                "data_dir": str(tmp_path / "unopened"),
                "embedding": {"factory": "encoder"},
                "settings": {"evidence_budget_chars": 0},
            },
            factories={"encoder": build_encoder},
        )
    assert calls == 0
    assert embedder.closed == 0
    assert not (tmp_path / "unopened").exists()
