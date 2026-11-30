from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from sensemem.content import AssetRef
from sensemem.evidence import (
    answer_evidence_payloads,
    evidence_aliases,
    evidence_identity_ids,
)
from sensemem.records import SearchHit
from sensemem.types import Modality

NOW = datetime(2026, 9, 7, tzinfo=timezone.utc)


def _hit(memory_id: str) -> SearchHit:
    return SearchHit(
        id=memory_id,
        content=f"content for {memory_id}",
        score=0.8,
        created_at=NOW,
    )


def test_answer_local_aliases_match_payload_labels_with_duplicate_records() -> None:
    second, first = _hit("second"), _hit("first")
    hits = (second, first, second)
    assert evidence_aliases(hits) == {"second": "E1", "first": "E2"}
    assert [payload["evidence_label"] for payload in answer_evidence_payloads(hits)] == [
        "E1",
        "E2",
        "E1",
    ]


def test_identity_evidence_uses_only_structured_speech_and_face_sections() -> None:
    content = "\n\n".join(
        (
            'Prose mentions identity_unwitnessed and {"speaker_id":"not-evidence"}.',
            '[speech identities:audio]\n{"segments":[{"speaker_id":"voice"},'
            '{"speaker_id":"voice"},{"speaker_id":null}]}',
            '[face identities:image]\n{"identities":[{"identity_id":"face"},'
            '{"identity_id":" "},{"speaker_id":"not-a-face"}]}',
            "[speech identities:invalid]\nnot JSON",
            '[face identities:wrong-shape]\n{"identities":"not-a-list"}',
        )
    )
    assert evidence_identity_ids(content) == (("voice",), ("face",))


def test_plain_text_payload_preserves_the_existing_wire_without_qualifying_provenance() -> None:
    hit = SearchHit(
        id="raw",
        content="unchanged raw memory",
        score=0.8,
        created_at=NOW,
        metadata={"capture": "sdk"},
    )

    assert json.dumps(answer_evidence_payloads((hit,)), separators=(",", ":")) == (
        '[{"evidence_label":"E1","content":"unchanged raw memory","memory_type":"semantic",'
        f'"event_level":"raw","retention_tier":"hot","created_at":"{NOW.isoformat()}",'
        '"metadata":{"capture":"sdk"}}]'
    )


def test_source_modality_is_the_record_kind_not_derived_text_or_supporting_source(
    tmp_path: Path,
) -> None:
    assets = []
    for kind, media_type in (
        (Modality.IMAGE, "image/png"),
        (Modality.VIDEO, "video/mp4"),
        (Modality.AUDIO, "audio/wav"),
    ):
        path = tmp_path / kind.value
        path.write_bytes(kind.value.encode())
        assets.append(
            AssetRef(
                kind.value,
                modality=kind,
                media_type=media_type,
                size_bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                path=path,
            )
        )
    hits = (
        *(
            SearchHit(asset.id, "derived description", 0.8, NOW, assets=(asset,), modality=kind)
            for asset, kind in zip(
                assets, (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO), strict=True
            )
        ),
        SearchHit(
            "mixed", "mixed description", 0.8, NOW, assets=tuple(assets), modality=Modality.OMNI
        ),
        _hit("plain-text"),
    )
    payloads = answer_evidence_payloads(hits)
    assert [payload["source_modality"] for payload in payloads[:-1]] == [
        "image",
        "video",
        "audio",
        "omni",
    ]
    assert "source_modality" not in payloads[-1]
