"""Unit tests for Cost-Adaptive GWCC-ALC + Calibrated Epistemic Verification Gate (CEVG)."""

from __future__ import annotations

import json
from pathlib import Path

from sensemem.content import Blob
from sensemem.gwcc import GWCCConfig, gwcc_ask
from sensemem.memory import Memory
from sensemem.settings import MemorySettings
from sensemem.types import RetrievalMode


def test_gwcc_regime_a_chronological_text(tmp_path: Path) -> None:
    calls: list[list[dict[str, object]]] = []

    def _fake_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del effort
        calls.append(messages)
        return "Tuesday", {
            "prompt_tokens": 120,
            "completion_tokens": 5,
            "uncached_prompt_tokens": 120,
        }

    with Memory(
        tmp_path / "gwcc_a",
        settings=MemorySettings(minimum_relevance=0.0, retrieval_mode=RetrievalMode.LEXICAL),
    ) as mem:
        mem.add("Monday: meeting tentatively set for Friday.")
        mem.add("Tuesday: meeting moved to next Tuesday.")
        res = gwcc_ask(
            mem,
            "When is the meeting now?",
            config=GWCCConfig(enable_cevg=False),
            transport=_fake_transport,
        )
    assert res.regime == "A_chrono_text"
    assert res.abstained is False
    assert res.answer == "Tuesday"
    assert len(calls) == 1


def test_gwcc_regime_b_turn0_guard_inspect_raw_and_cevg(tmp_path: Path) -> None:
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    step = {"n": 0}

    def _fake_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        step["n"] += 1
        usage = {"prompt_tokens": 200, "completion_tokens": 20, "uncached_prompt_tokens": 200}
        if step["n"] == 1:
            return json.dumps({"final": "Red mug"}), usage
        if step["n"] == 2:
            assert effort is None
            return json.dumps({"tool": "inspect_raw", "args": {"refs": [1]}}), usage
        if step["n"] == 3:
            return json.dumps({"final": "Blue box"}), usage
        assert "INSPECTED RAW EVIDENCE" in str(messages[1]["content"])
        return json.dumps({"verdict": "MISSING", "reason": "color not established"}), usage

    with Memory(
        tmp_path / "gwcc_b",
        settings=MemorySettings(minimum_relevance=0.0, retrieval_mode=RetrievalMode.LEXICAL),
    ) as mem:
        mem.add([Blob(data=png_bytes, media_type="image/png"), "photo of the spare key location"])
        res = gwcc_ask(
            mem,
            "What color is the box?",
            config=GWCCConfig(
                execution_mode="agent_loop",
                enable_cevg=True,
                enable_turn0_guard=True,
                enable_contact_sheet=True,
            ),
            transport=_fake_transport,
        )
    assert res.regime == "B_gwcc_omni"
    assert "guard:nudge_inspect_raw" in res.tool_trace
    assert res.raw_media_loaded == 1
    assert res.cevg_verdict == "MISSING"
    assert res.abstained is True


def test_gwcc_smckp_first_packs_native_media_and_records_pre_cevg(tmp_path: Path) -> None:
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    calls: list[list[dict[str, object]]] = []

    def _fake_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del effort
        calls.append(messages)
        usage = {"prompt_tokens": 300, "completion_tokens": 10, "uncached_prompt_tokens": 300}
        if len(calls) == 1:
            return "Blue ceramic box", usage
        return json.dumps({"verdict": "ENTAILED", "reason": "direct visual support"}), usage

    with Memory(
        tmp_path / "gwcc_smckp",
        settings=MemorySettings(minimum_relevance=0.0, retrieval_mode=RetrievalMode.LEXICAL),
    ) as mem:
        mem.add([Blob(data=png_bytes, media_type="image/png"), "spare keys in blue ceramic box"])
        res = gwcc_ask(
            mem,
            "Where are the spare keys?",
            config=GWCCConfig(execution_mode="smckp_first", enable_cevg=True, cevg_mode="always"),
            transport=_fake_transport,
        )
    assert res.regime == "B_gwcc_omni"
    assert res.turns_used == 1
    assert res.raw_media_loaded == 1
    assert res.abstained is False
    assert res.answer == "Blue ceramic box"
    assert res.cevg_verdict == "ENTAILED"
    assert res.diagnostics["cevg_triggered"] is True
    assert res.diagnostics["pre_cevg_answer"] == "Blue ceramic box"


def test_gwcc_focal_spotlight_pass2_denoises_and_loads_timeline_assets(tmp_path: Path) -> None:
    png_a = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    png_b = png_a.replace(b"\xc0", b"\xc1") if b"\xc0" in png_a else png_a + b"\x00"
    calls: list[list[dict[str, object]]] = []

    def _fake_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del effort
        calls.append(messages)
        usage = {"prompt_tokens": 250, "completion_tokens": 12, "uncached_prompt_tokens": 250}
        if len(calls) == 1:
            return "[insufficient_evidence]", usage
        return "Receipt shows 4.50 EUR", usage

    with Memory(
        tmp_path / "gwcc_spot",
        settings=MemorySettings(
            minimum_relevance=0.0,
            retrieval_mode=RetrievalMode.LEXICAL,
            enable_default_plugins=False,
        ),
    ) as mem:
        mem.add([Blob(data=png_a, media_type="image/png"), "cafe receipt amount 4.50 EUR"])
        mem.add([Blob(data=png_b, media_type="image/png"), "receipt photo companion shot"])
        for i in range(10):
            mem.add(f"unrelated background distractor note number {i}")
        res = gwcc_ask(
            mem,
            "What amount is on the cafe receipt?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                max_turns=2,
                max_media_items=10,
                enable_cevg=False,
                enable_timeline=True,
                enable_contact_sheet=False,
            ),
            transport=_fake_transport,
        )
    assert res.turns_used == 2
    assert res.abstained is False
    assert res.answer == "Receipt shows 4.50 EUR"
    assert any(t.startswith("focal_spotlight(") for t in res.tool_trace)
    pass2_content = calls[1][1]["content"]
    assert isinstance(pass2_content, list)
    p2_images = [p for p in pass2_content if isinstance(p, dict) and p.get("type") == "image_url"]
    p2_texts = " ".join(
        str(p.get("text", ""))
        for p in pass2_content
        if isinstance(p, dict) and p.get("type") == "text"
    )
    assert len(p2_images) >= 1
    assert "[FOCAL span=" in p2_texts
    assert "unrelated background distractor note number 9" not in p2_texts
