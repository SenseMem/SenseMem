"""Public SDK transport adds map candidates only to integrity-checked reader evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx2 as httpx
import pytest
from _feature_support import TinyEmbedder
from _gazetteer_support import index_fixture, multi_index_fixture
from fixtures.openai import sdk_client as _sdk_client
from openai import OpenAI
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

import sensemem.configuration as configuration
import sensemem.models._openai_media as openai_media
import sensemem.models._openai_protocol as openai_protocol
import sensemem.models._openai_requests as openai_requests
import sensemem.recipes as recipes
from sensemem import (
    AssetRef,
    EvidenceGeneration,
    GazetteerEnricher,
    Memory,
    MemorySettings,
    Modality,
    ModelError,
    ModelInput,
    OfflineGazetteer,
    SearchHit,
)
from sensemem.evidence import answer_evidence_payloads
from sensemem.models.base import GenerationBackend
from sensemem.models.openai_completion import OpenAICompletion


def _answer_text_parts(
    question: ModelInput,
    hits: tuple[SearchHit, ...],
    payloads: Sequence[Mapping[str, object]],
    *,
    gazetteer: OfflineGazetteer | None = None,
    capture_metadata: Mapping[str, dict[str, object]] | None = None,
) -> tuple[str, ...]:
    if gazetteer is not None:
        question = replace(
            question,
            source_metadata=GazetteerEnricher(gazetteer).enrich(
                (*question.assets, *(asset for hit in hits for asset in hit.assets))
            ),
        )
    return openai_requests._answer_text_parts(
        question, hits, payloads, capture_metadata=capture_metadata
    )


def _models(
    client: OpenAI | None = None,
    *,
    generation_gazetteer: OfflineGazetteer,
    generation_capabilities: frozenset[Modality] = frozenset({Modality.TEXT}),
) -> EvidenceGeneration:
    return EvidenceGeneration(
        OpenAICompletion(client, generation_capabilities=generation_capabilities),
        enricher=GazetteerEnricher(generation_gazetteer),
    )


def photo(tmp_path: Path) -> AssetRef:
    path = tmp_path / "source.jpg"
    tags = Image.Exif()
    tags[34853] = {1: "N", 2: (0, 1, IFDRational(96, 5)), 3: "E", 4: (0, 2, IFDRational(282, 5))}
    Image.new("RGB", (32, 24), "blue").save(path, exif=tags)
    return AssetRef(
        id="photo",
        modality=Modality.IMAGE,
        media_type="image/jpeg",
        path=path,
        size_bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def hit(asset: AssetRef, identifier: str = "source") -> SearchHit:
    return SearchHit(
        id=identifier,
        content="A retained caption.",
        score=1,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        assets=(asset,),
        modality=Modality.IMAGE,
        metadata={"source_id": "caller-photo"},
    )


@pytest.mark.parametrize("multiple", [False, True])
def test_public_memory_answer_uses_external_map_without_changing_source(
    tmp_path: Path, multiple: bool
) -> None:
    path, digest = (multi_index_fixture if multiple else index_fixture)(tmp_path / "map.sqlite3")
    answer = "Second region museum" if multiple else "Named Museum"
    gazetteer = OfflineGazetteer(path, index_sha256=digest)
    asset = photo(tmp_path)
    sent: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if sent[-1].get("stream"):
            event = {
                "choices": [{"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103},
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"index": 0, "message": {"content": answer}, "finish_reason": "stop"}]
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as transport,
        _sdk_client(transport) as client,
    ):
        answerer = _models(
            client,
            generation_capabilities=frozenset({Modality.TEXT, Modality.IMAGE}),
            generation_gazetteer=gazetteer,
        )
        with Memory(
            tmp_path / "memory",
            embedder=TinyEmbedder(),
            answerer=answerer,
            settings=MemorySettings(reinforce_on_answer=False, minimum_relevance=0),
        ) as memory:
            assert asset.path is not None
            source = memory.add(asset.path, metadata={"source_id": "caller-photo"})
            before = memory.get(source.id)
            result = memory.ask("Where was this photo captured?", limit=1)
            assert result.answer == answer
            assert memory.get(source.id) == before
            assert not source.content
            assert source.assets[0].sha256 == asset.sha256
    assert len(sent) == 1
    messages = sent[0]["messages"]
    assert isinstance(messages, list)
    parts = messages[1]["content"]
    assert sum(part["type"] == "image_url" for part in parts) == 1
    wire = [
        json.loads(part["text"])
        for part in parts
        if part["type"] == "text" and part["text"].startswith("{")
    ]
    evidence = next(part["memory"] for part in wire if "memory" in part)
    assert evidence["metadata"]["source_id"] == "caller-photo"
    metadata = evidence["untrusted_source_metadata"][0]
    assert metadata["gps"]["latitude"] == pytest.approx(0.022)
    enrichment = metadata["offline_osm_candidates"]
    assert enrichment["candidates"][0]["name" if multiple else "name:en"] == answer
    if multiple:
        assert [row["source_index"] for row in enrichment["map_sources"]] == [0, 1]
        assert [row["snapshot_date"] for row in enrichment["map_sources"]] == [
            "2026-01-01",
            "2025-02-03",
        ]
        assert [row["sha256"] for row in enrichment["map_sources"]] == ["1" * 64, "2" * 64]
        assert (
            enrichment["map_sources"][1]["osmosis_replication_timestamp"] == "2025-02-03T04:05:06Z"
        )
    else:
        assert [row["source_index"] for row in enrichment["map_sources"]] == [0]
        assert [row["snapshot_date"] for row in enrichment["map_sources"]] == ["2026-01-01"]
        assert [row["sha256"] for row in enrichment["map_sources"]] == ["1" * 64]
    assert "map_snapshot_date" not in enrichment and "map_data_timestamp" not in enrichment
    assert enrichment["untrusted"] is True and enrichment["photo_identity_confidence"] == "unknown"
    assert enrichment["global_complete"] is False
    assert "not the photographed" in enrichment["interpretation"]


def test_global_budget_counts_every_duplicate_metadata_occurrence_and_keeps_whole_candidates(
    tmp_path: Path,
) -> None:
    path, digest = index_fixture(tmp_path / "map.sqlite3")
    asset = photo(tmp_path)
    question, hits = (
        ModelInput(text="Which place?", assets=(asset,)),
        (hit(asset), hit(asset, "other")),
    )
    payloads = answer_evidence_payloads(hits)
    original = _answer_text_parts(question, hits, payloads)
    roomy = OfflineGazetteer(path, index_sha256=digest, limit=1, budget_chars=100_000)
    full = _answer_text_parts(question, hits, payloads, gazetteer=roomy)
    cost = sum(map(len, full)) - sum(map(len, original))
    assert cost > 0
    exact = OfflineGazetteer(path, index_sha256=digest, limit=1, budget_chars=cost)
    assert _answer_text_parts(question, hits, payloads, gazetteer=exact) == full
    insufficient = OfflineGazetteer(path, index_sha256=digest, limit=1, budget_chars=cost - 1)
    assert _answer_text_parts(question, hits, payloads, gazetteer=insufficient) == original
    for before, after in zip(original, full, strict=True):
        left, right = json.loads(before), json.loads(after)
        left = left.get("memory", left)
        right = right.get("memory", right)
        right["untrusted_source_metadata"][0].pop("offline_osm_candidates")
        assert left == right


def test_omitted_pixels_and_changed_original_never_receive_map_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest = index_fixture(tmp_path / "map.sqlite3")
    gazetteer = OfflineGazetteer(path, index_sha256=digest)
    asset = photo(tmp_path)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no map lookup for omitted or unverified input")

    monkeypatch.setattr(gazetteer, "nearby", forbidden)
    adapter = _models(
        generation_capabilities=frozenset({Modality.TEXT, Modality.IMAGE}),
        generation_gazetteer=gazetteer,
    )
    monkeypatch.setattr(openai_media, "_MAX_INLINE_MODEL_BYTES", 1)
    question, filtered = adapter._prepare_evidence(ModelInput(text="What is known?"), (hit(asset),))
    inner = cast(OpenAICompletion, adapter.resources()[0])
    prepared = inner._requests.answer_request(question, filtered)
    assert isinstance(prepared, tuple)
    assert "offline_osm_candidates" not in json.dumps(prepared[0])
    monkeypatch.undo()
    monkeypatch.setattr(gazetteer, "nearby", forbidden)
    cached = openai_media._source_capture_metadata((asset,))
    assert asset.path is not None
    asset.path.write_bytes(b"changed")
    with pytest.raises(ModelError) as failure:
        _answer_text_parts(
            ModelInput(text="Where?"),
            (hit(asset),),
            answer_evidence_payloads((hit(asset),)),
            capture_metadata=cached,
            gazetteer=gazetteer,
        )
    assert failure.value.reason == "asset_changed"


def test_disabled_path_and_write_recipes_remain_unchanged(tmp_path: Path) -> None:
    path, digest = index_fixture(tmp_path / "map.sqlite3")
    gazetteer = OfflineGazetteer(path, index_sha256=digest)
    plain = OpenAICompletion()
    enabled = EvidenceGeneration(plain, enricher=GazetteerEnricher(gazetteer))
    assert enabled.resources()[0] is plain
    asset = photo(tmp_path)
    evidence = (hit(asset),)
    original = _answer_text_parts(
        ModelInput(text="Where?"), evidence, answer_evidence_payloads(evidence)
    )
    explicit = _answer_text_parts(
        ModelInput(text="Where?"), evidence, answer_evidence_payloads(evidence), gazetteer=None
    )
    assert original == explicit
    assert "offline_osm_candidates" not in "".join(original)


def test_config_factory_injects_only_the_generation_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest = index_fixture(tmp_path / "map.sqlite3")
    captured: dict[str, object] = {}
    marker = cast(
        GenerationBackend,
        SimpleNamespace(generation_capabilities=frozenset({Modality.TEXT}), close=lambda: None),
    )

    def build(_backend_type: object, **values: object) -> GenerationBackend:
        captured.update(values)
        return marker

    monkeypatch.setattr(recipes, "_owned_openai", build)
    value = configuration.OpenAIGenerationConfig.model_validate(
        {
            "provider": "openai",
            "offline_gazetteer": {
                "index_path": str(path),
                "index_sha256": digest,
                "budget_chars": 1234,
            },
        }
    )
    built = configuration._build_generation(value)
    assert isinstance(built, EvidenceGeneration)
    assert built.resources()[0] is marker
    assert isinstance(built.resources()[1], GazetteerEnricher)
    assert "generation_gazetteer" not in captured
    assert not value.extra_body


def test_multiple_source_headers_share_the_actual_repeated_metadata_budget(tmp_path: Path) -> None:
    path, digest = multi_index_fixture(tmp_path / "map.sqlite3")
    asset = photo(tmp_path)
    question, hits = ModelInput(text="Where?", assets=(asset,)), (hit(asset), hit(asset, "another"))
    payloads = answer_evidence_payloads(hits)
    original = _answer_text_parts(question, hits, payloads)
    full = _answer_text_parts(
        question,
        hits,
        payloads,
        gazetteer=OfflineGazetteer(path, index_sha256=digest, limit=2, budget_chars=100000),
    )
    cost = sum(map(len, full)) - sum(map(len, original))
    exact = _answer_text_parts(
        question,
        hits,
        payloads,
        gazetteer=OfflineGazetteer(path, index_sha256=digest, limit=2, budget_chars=cost),
    )
    assert exact == full
    reduced = _answer_text_parts(
        question,
        hits,
        payloads,
        gazetteer=OfflineGazetteer(path, index_sha256=digest, limit=2, budget_chars=cost - 1),
    )
    first_cost = sum(map(len, reduced)) - sum(map(len, original))
    assert 0 < first_cost < cost
    for part in reduced:
        value = json.loads(part)
        value = value.get("memory", value)
        enrichment = value["untrusted_source_metadata"][0]["offline_osm_candidates"]
        assert [candidate["source_index"] for candidate in enrichment["candidates"]] == [1]
        assert [source["source_index"] for source in enrichment["map_sources"]] == [1]
        assert (
            enrichment["map_sources"][0]["url"] == "https://example.invalid/second-region.osm.pbf"
        )
    no_room = _answer_text_parts(
        question,
        hits,
        payloads,
        gazetteer=OfflineGazetteer(path, index_sha256=digest, limit=2, budget_chars=first_cost - 1),
    )
    assert no_room == original


def test_reader_header_keeps_its_serialized_contract(tmp_path: Path) -> None:
    path, digest = index_fixture(tmp_path / "map.sqlite3")
    gazetteer = OfflineGazetteer(path, index_sha256=digest)
    asset = photo(tmp_path)
    evidence = (hit(asset),)
    parts = _answer_text_parts(
        ModelInput(text="Where?"), evidence, answer_evidence_payloads(evidence), gazetteer=gazetteer
    )
    actual = json.loads(parts[1])["memory"]["untrusted_source_metadata"][0][
        "offline_osm_candidates"
    ]
    expected = {
        "untrusted": True,
        "map_sources": [
            {
                "source_index": 0,
                "url": "https://example.invalid/public-region.osm.pbf",
                "sha256": "1" * 64,
                "snapshot_date": "2026-01-01",
                "osmosis_replication_timestamp": "2026-01-01T00:00:00Z",
            }
        ],
        "index_sha256": digest,
        "attribution": "© OpenStreetMap contributors; ODbL 1.0",
        "license_url": "https://www.openstreetmap.org/copyright",
        "geometry_recipe": "offline-osm-named-geometries-v2-aeqd-wgs84-step0005",
        "radius_m": 500.0,
        "candidate_limit": 8,
        "interpretation": "Nearby or covering map geometry is not the photographed object's identity or a mentioned place. GPS error and map changes since capture remain possible; explicit address tags describe the map feature only.",
        "photo_identity_confidence": "unknown",
        "global_complete": False,
        "candidates": gazetteer.nearby(0.022, 0.049)["candidates"],
    }
    assert openai_protocol._json_text(actual) == openai_protocol._json_text(expected)
