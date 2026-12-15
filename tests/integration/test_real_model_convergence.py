"""Gate 4: Real local model convergence test against google/embeddinggemma-2 (768d)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest

from sensemem.infrastructure.local import LocalStore
from sensemem.infrastructure.local.store.rows import IndexDocument, StoredEmbedding
from sensemem.infrastructure.local.zvec_index import ZvecIndex
from sensemem.kernel.claim_graph import ClaimGraph
from sensemem.kernel.evidence_axis import EvidenceAxis
from sensemem.plugin_abi import AssociativeQuery, ClaimDraft, StreamFrame
from sensemem.prompts.embedding import (
    EMBEDDINGGEMMA2_MODEL,
    EMBEDDINGGEMMA_DOCUMENT_PREFIX,
    EMBEDDINGGEMMA_QUERY_PREFIX,
)

EMBEDDING_ENDPOINT = "http://127.0.0.1:8000/v1/embeddings"
EMBEDDING_DIM = 768
EMBEDDING_SPACE_ID = "embeddinggemma2_768"

pytestmark = [pytest.mark.integration]


def _parse_embedding_item(item: object) -> tuple[int, tuple[float, ...]]:
    if not isinstance(item, dict):
        pytest.fail("embedding data entry must be an object")
    raw_index = item.get("index")
    raw_vec = item.get("embedding")
    if isinstance(raw_index, bool) or not isinstance(raw_index, int):
        pytest.fail(f"invalid embedding index: {raw_index!r}")
    if not isinstance(raw_vec, list) or len(raw_vec) != EMBEDDING_DIM:
        vec_len = len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__
        pytest.fail(f"expected {EMBEDDING_DIM}d vector, got {vec_len}")
    floats: list[float] = []
    for component in raw_vec:
        if (
            isinstance(component, bool)
            or not isinstance(component, int | float)
            or not math.isfinite(float(component))
        ):
            pytest.fail("embedding vector must contain finite floats")
        floats.append(float(component))
    return (raw_index, tuple(floats))


def _embed_via_local_server(
    texts: Sequence[str],
    *,
    is_query: bool,
) -> tuple[tuple[float, ...], ...]:
    prefix = EMBEDDINGGEMMA_QUERY_PREFIX if is_query else EMBEDDINGGEMMA_DOCUMENT_PREFIX
    prefixed = [f"{prefix}{text}" for text in texts]
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                EMBEDDING_ENDPOINT,
                json={"model": EMBEDDINGGEMMA2_MODEL, "input": prefixed},
            )
    except httpx.ConnectError as exc:
        pytest.skip(f"local embedding endpoint unreachable at {EMBEDDING_ENDPOINT}: {exc}")
    if response.status_code != 200:
        pytest.fail(
            f"local embedding endpoint returned HTTP {response.status_code}: {response.text[:300]}"
        )
    body: object = response.json()
    if not isinstance(body, dict):
        pytest.fail("embedding response JSON must be an object")
    raw_data = body.get("data")
    if not isinstance(raw_data, list) or len(raw_data) != len(texts):
        pytest.fail(f"expected {len(texts)} embedding items, got {type(raw_data)!r}")

    ordered_items = [_parse_embedding_item(item) for item in raw_data]
    ordered_items.sort(key=lambda pair: pair[0])
    return tuple(vec for _idx, vec in ordered_items)


def test_gate4_real_embeddinggemma2_bilingual_recall_and_revocation(tmp_path: Path) -> None:
    spans: tuple[tuple[str, str, str], ...] = (
        (
            "span_en_coffee",
            "Walking into Blue Bottle Cafe in San Francisco while ordering an iced oat latte and checking receipts.",
            "cafe",
        ),
        (
            "span_en_compiler",
            "Standing at the lab whiteboard sketching LLVM compiler loop vectorization passes with Alice.",
            "lab",
        ),
        (
            "span_en_bicycle",
            "Riding a commuter bicycle along the Embarcadero waterfront under foggy morning wind.",
            "waterfront",
        ),
        (
            "span_en_piano",
            "Practicing Chopin nocturne scales on an upright wooden piano inside the apartment living room.",
            "apartment",
        ),
        (
            "span_en_groceries",
            "Scanning organic spinach, fresh strawberries, and sourdough bread at the neighborhood supermarket checkout.",
            "supermarket",
        ),
        (
            "span_zh_tea",
            "下午在京都老茶室和朋友品尝手打宇治抹茶并记录茶具温度。",
            "teahouse",
        ),
        (
            "span_zh_subway",
            "早高峰乘坐北京地铁十号线去中关村软件园参加分布式存储架构评审。",
            "subway",
        ),
        (
            "span_zh_badminton",
            "晚上在体育馆室内球场打羽毛球双打并佩戴心率手表记录运动强度。",
            "gym",
        ),
        (
            "span_zh_astronomy",
            "周末在山顶天文台用双筒望远镜观测猎户座星云和木星卫星。",
            "observatory",
        ),
        (
            "span_zh_kitchen",
            "傍晚在厨房用砂锅慢炖番茄牛腩并把食谱贴在冰箱门上。",
            "kitchen",
        ),
    )

    bilingual_queries: tuple[tuple[str, str], ...] = (
        ("Where did I buy an iced oat latte at a cafe?", "span_en_coffee"),
        ("compiler loop optimization notes on the whiteboard", "span_en_compiler"),
        ("cycling near the foggy waterfront", "span_en_bicycle"),
        ("playing classical Chopin music on piano at home", "span_en_piano"),
        ("buying vegetables, fruit, and bread at the grocery store", "span_en_groceries"),
        ("在京都茶室喝抹茶是哪一段记忆?", "span_zh_tea"),
        ("坐地铁去中关村开架构评审会议", "span_zh_subway"),
        ("体育馆打羽毛球双打", "span_zh_badminton"),
        ("用望远镜在山顶看猎户座和木星", "span_zh_astronomy"),
        ("在厨房炖番茄牛腩", "span_zh_kitchen"),
        ("Where did I drink matcha tea in Kyoto?", "span_zh_tea"),
        ("在白板上画编译器循环向量化架构", "span_en_compiler"),
    )

    doc_texts = [desc for _sid, desc, _place in spans]
    query_texts = [q for q, _target in bilingual_queries]
    doc_vectors = _embed_via_local_server(doc_texts, is_query=False)
    query_vectors = _embed_via_local_server(query_texts, is_query=True)

    base_wall_ns = 1_700_000_000_000_000_000
    span_vec_map: dict[str, tuple[float, ...]] = {}
    now = datetime.now(UTC)

    with (
        LocalStore(tmp_path / "store") as store,
        ZvecIndex(
            tmp_path / "zvec",
            dimension=EMBEDDING_DIM,
            primary_space_id=EMBEDDING_SPACE_ID,
        ) as index,
    ):
        axis = EvidenceAxis(store=store.evidence_axis)
        graph = ClaimGraph(store=store.claim_graph)

        zvec_docs: list[IndexDocument] = []
        for idx, ((span_id, description, place), vec) in enumerate(
            zip(spans, doc_vectors, strict=True)
        ):
            mono_start = idx * 2_000_000_000
            mono_end = mono_start + 980_000_000
            axis.ingest(
                StreamFrame.from_samples(
                    stream_id="glasses-g4",
                    channel_id="imu",
                    mono_ns=mono_start,
                    wall_utc_ns=base_wall_ns + mono_start,
                    media_type="sensor/imu",
                    samples=np.tile(
                        np.array([[0.1, 0.0, 9.81, 0.01, 0.01, 0.01]], dtype=np.float32),
                        (20, 1),
                    ),
                    sample_rate_hz=100.0,
                )
            )
            axis.ingest(
                StreamFrame(
                    stream_id="glasses-g4",
                    channel_id="omni.caption",
                    mono_ns=mono_start + 100_000_000,
                    wall_utc_ns=base_wall_ns + mono_start + 100_000_000,
                    media_type="text/plain",
                    payload=description.encode("utf-8"),
                )
            )
            axis.seal_span("glasses-g4", mono_start, mono_end, span_id=span_id)

            graph.append_claims(
                "ext.omni_captioner",
                "1.0.0",
                [
                    ClaimDraft(
                        kind="derived_view",
                        subject_id=span_id,
                        predicate="omni_summary",
                        object_value={"text": description, "place": place},
                        confidence=0.95,
                        evidence_refs=(span_id, f"{span_id}:omni.caption"),
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                    ),
                    ClaimDraft(
                        kind="context_primitive",
                        subject_id=span_id,
                        predicate="Place",
                        object_value={"place": place},
                        confidence=0.9,
                        evidence_refs=(span_id,),
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                    ),
                ],
                known_at_ns=base_wall_ns + mono_end,
            )

            span_vec_map[span_id] = vec
            zvec_docs.append(
                IndexDocument(
                    embedding=StoredEmbedding(
                        embedding_id=span_id,
                        memory_id=span_id,
                        values=vec,
                        model_id=EMBEDDINGGEMMA2_MODEL,
                        space_id=EMBEDDING_SPACE_ID,
                        task="document",
                        created_at=now,
                    ),
                    content=description,
                    metadata_json="{}",
                )
            )

        # Add a revocable plugin's claims in both English and CJK so we can verify full FTS/ClaimGraph purge.
        graph.append_claims(
            "ext.poison_captioner",
            "0.1.0",
            [
                ClaimDraft(
                    kind="observation",
                    subject_id="span_en_coffee",
                    predicate="asr_note",
                    object_value={"text": "phantom quantum_flux_capacitor malfunction"},
                    confidence=0.9,
                    evidence_refs=("span_en_coffee",),
                    valid_from_ns=0,
                    valid_until_ns=980_000_000,
                ),
                ClaimDraft(
                    kind="observation",
                    subject_id="span_zh_tea",
                    predicate="asr_note",
                    object_value={"text": "实验室内发现量子超导咖啡机故障"},
                    confidence=0.9,
                    evidence_refs=("span_zh_tea",),
                    valid_from_ns=10_000_000_000,
                    valid_until_ns=10_980_000_000,
                ),
            ],
            known_at_ns=base_wall_ns + 12_000_000_000,
        )

        index.upsert(zvec_docs)
        index.flush()
        assert index.doc_count == len(spans)

        # Verify Recall@3 >= 0.90 across bilingual queries using real ZvecIndex + ClaimGraph.
        zvec_hits_at_3 = 0
        graph_hits_at_3 = 0
        for (query_text, expected_span), query_vec in zip(
            bilingual_queries, query_vectors, strict=True
        ):
            z_hits = index.search(query_vec, limit=3)
            if any(hit.id == expected_span for hit in z_hits):
                zvec_hits_at_3 += 1

            g_hits = graph.recall(
                AssociativeQuery(text=query_text, embedding=query_vec, limit=3),
                span_embeddings=span_vec_map,
            )
            if any(hit.span_id == expected_span for hit in g_hits):
                graph_hits_at_3 += 1

        zvec_recall_at_3 = zvec_hits_at_3 / len(bilingual_queries)
        graph_recall_at_3 = graph_hits_at_3 / len(bilingual_queries)
        assert zvec_recall_at_3 >= 0.90, f"Zvec Recall@3={zvec_recall_at_3:.3f} < 0.90"
        assert graph_recall_at_3 >= 0.90, f"ClaimGraph Recall@3={graph_recall_at_3:.3f} < 0.90"

        # Verify native claims_fts bilingual lexical search (without span_texts) works before revocation.
        en_fts = graph.recall(AssociativeQuery(text="quantum_flux_capacitor", limit=5))
        zh_fts = graph.recall(AssociativeQuery(text="量子超导咖啡机", limit=5))
        assert [hit.span_id for hit in en_fts] == ["span_en_coffee"]
        assert [hit.span_id for hit in zh_fts] == ["span_zh_tea"]

        # Revoke the plugin's claims and assert revoked evidence disappears completely.
        report = graph.revoke_plugin("ext.poison_captioner", reason="plugin_unloaded")
        assert len(report.revoked_claim_ids) == 2
        assert graph.query_claims(plugin_id="ext.poison_captioner", status="active") == ()
        assert store.claim_graph.search_fts("quantum_flux_capacitor") == []
        assert store.claim_graph.search_fts("量子超导咖啡机") == []
        assert graph.recall(AssociativeQuery(text="quantum_flux_capacitor", limit=5)) == ()
        assert graph.recall(AssociativeQuery(text="量子超导咖啡机", limit=5)) == ()

        # Non-revoked English + CJK claims and raw EvidenceAxis spans remain untouched.
        assert len(graph.query_claims(plugin_id="ext.omni_captioner", status="active")) == 20
        assert graph.recall(AssociativeQuery(text="宇治抹茶", limit=3))[0].span_id == "span_zh_tea"
        assert axis.get_span("span_en_coffee") is not None
        assert axis.get_span("span_zh_tea") is not None
        axis.close()
