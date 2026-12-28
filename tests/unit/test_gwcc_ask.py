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


def test_dp_crc_epistemic_module_and_gwcc_verifier(tmp_path: Path) -> None:
    from sensemem.kernel.epistemic import (
        DualProcessScores,
        calibrate_conformal_risk_threshold,
        dual_process_sufficiency,
        select_hysteresis_action,
    )

    # Familiarity must NEVER raise sufficiency tau.
    s_low_fam = DualProcessScores(
        familiarity=0.05, recollection=0.4, disqualifying_conflict=0.2, scope_closure=0.8
    )
    s_high_fam = DualProcessScores(
        familiarity=0.99, recollection=0.4, disqualifying_conflict=0.2, scope_closure=0.8
    )
    assert dual_process_sufficiency(s_low_fam) == dual_process_sufficiency(s_high_fam)

    cal = calibrate_conformal_risk_threshold(
        [0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0.0],
        [False, False, False, True, True, True, False],
        alpha=0.20,
    )
    assert cal.lambda_hat >= 0.7
    assert cal.empirical_far <= 0.20

    assert (
        select_hysteresis_action(0.9, s_disq=0.8, scope_closed=True, lambda_low=0.2, lambda_hat=0.5)
        == "reject"
    )
    assert (
        select_hysteresis_action(
            0.35, s_disq=0.1, scope_closed=True, lambda_low=0.2, lambda_hat=0.5
        )
        == "foveal_saccade"
    )

    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    calls = {"n": 0}

    def _fake_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del messages, effort
        calls["n"] += 1
        u = {"prompt_tokens": 120, "completion_tokens": 10, "uncached_prompt_tokens": 120}
        if calls["n"] == 1:
            return "Blue backpack", u
        return (
            json.dumps(
                {
                    "recollection": 0.4,
                    "disqualifying_conflict": 0.9,
                    "scope_closure": 0.8,
                    "reason": "patch absent in photo",
                }
            ),
            u,
        )

    with Memory(
        tmp_path / "gwcc_dp",
        settings=MemorySettings(
            minimum_relevance=0.0,
            retrieval_mode=RetrievalMode.LEXICAL,
            enable_default_plugins=False,
        ),
    ) as mem:
        mem.add([Blob(data=png_bytes, media_type="image/png"), "plain backpack photo"])
        res = gwcc_ask(
            mem,
            "What text is printed on the backpack patch?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                enable_dp_verifier=True,
                dp_gate_mode="always",
                enable_contact_sheet=False,
            ),
            transport=_fake_transport,
        )
    assert res.abstained is True
    assert res.cevg_verdict == "MISSING"
    assert res.raw_media_loaded == 1
    assert isinstance(res.diagnostics.get("dp_scores"), dict)


def _write_test_mp4(path: Path, *, num_frames: int, fps: int = 10) -> None:
    import av
    import numpy as np

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        for _ in range(num_frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_short_video_degrades_to_jpeg_keyframe(tmp_path: Path) -> None:
    from sensemem.content import AssetRef
    from sensemem.gwcc import _asset_to_part
    from sensemem.kernel.context_ir import (
        TIER_NATIVE_RAW,
        CompiledContext,
        ConsumerCapabilities,
        ContextFrame,
        MediaAtom,
    )
    from sensemem.serving import compile_to_openai_messages
    from sensemem.types import Modality

    short_mp4 = tmp_path / "short.mp4"
    long_mp4 = tmp_path / "long.mp4"
    _write_test_mp4(short_mp4, num_frames=3, fps=10)  # 0.3s
    _write_test_mp4(long_mp4, num_frames=25, fps=10)  # 2.5s

    short_asset = AssetRef(
        id="short",
        modality=Modality.VIDEO,
        media_type="video/mp4",
        size_bytes=short_mp4.stat().st_size,
        sha256="a" * 64,
        path=short_mp4,
    )
    long_asset = AssetRef(
        id="long",
        modality=Modality.VIDEO,
        media_type="video/mp4",
        size_bytes=long_mp4.stat().st_size,
        sha256="b" * 64,
        path=long_mp4,
    )
    short_part = _asset_to_part(short_asset, audio_as_data_url=True)
    long_part = _asset_to_part(long_asset, audio_as_data_url=True)
    assert short_part is not None and short_part["type"] == "image_url"
    short_img_url = short_part["image_url"]
    assert isinstance(short_img_url, dict)
    assert str(short_img_url["url"]).startswith("data:image/jpeg;base64,")
    assert long_part is not None and long_part["type"] == "video_url"

    consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*", "video/*"}),
        max_tokens=16_000,
    )
    compiled = CompiledContext(
        query="test",
        consumer=consumer,
        frames=(
            ContextFrame(
                ref_index=1,
                span_id="s1",
                fidelity_tier=TIER_NATIVE_RAW,
                relevance_score=0.9,
                pointer_text="short",
                claim_text="short clip",
                media_atoms=(
                    MediaAtom(
                        blob_id="b1",
                        media_type="video/mp4",
                        modality="video",
                        path=str(short_mp4),
                        size_bytes=short_mp4.stat().st_size,
                    ),
                ),
            ),
            ContextFrame(
                ref_index=2,
                span_id="s2",
                fidelity_tier=TIER_NATIVE_RAW,
                relevance_score=0.8,
                pointer_text="long",
                claim_text="long clip",
                media_atoms=(
                    MediaAtom(
                        blob_id="b2",
                        media_type="video/mp4",
                        modality="video",
                        path=str(long_mp4),
                        size_bytes=long_mp4.stat().st_size,
                    ),
                ),
            ),
        ),
        total_estimated_tokens=500,
        total_media_items=2,
        native_media_ratio=1.0,
        average_loss_rank=0.0,
    )
    msgs = compile_to_openai_messages(compiled, question="q?", dialect="dashscope_qwen_omni")
    user_parts = msgs[-1]["content"]
    assert isinstance(user_parts, list)
    types = [p.get("type") for p in user_parts if isinstance(p, dict)]
    assert "image_url" in types
    assert "video_url" in types


def test_default_openai_transport_sse_and_enable_thinking() -> None:
    from collections.abc import Iterator
    from io import BytesIO
    from unittest.mock import patch
    from urllib.request import Request

    from sensemem import gwcc as gwcc_mod

    captured_payloads: list[dict[str, object]] = []

    class _FakeResp:
        def __init__(self, body: bytes, content_type: str) -> None:
            self._buf = BytesIO(body)
            self.headers = {"Content-Type": content_type}

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __iter__(self) -> Iterator[bytes]:
            return iter(self._buf)

        def read(self) -> bytes:
            return self._buf.read()

    sse_bytes = (
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":5,'
        b'"prompt_tokens_details":{"cached_tokens":40}}}\n\n'
        b"data: [DONE]\n"
    )
    json_bytes = json.dumps(
        {
            "choices": [{"message": {"content": "Fallback OK"}}],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
        }
    ).encode("utf-8")

    def _fake_urlopen(req: Request, timeout: float = 0.0) -> _FakeResp:
        del timeout
        assert isinstance(req.data, bytes)
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        if len(captured_payloads) == 1:
            return _FakeResp(sse_bytes, "text/event-stream; charset=utf-8")
        return _FakeResp(json_bytes, "application/json")

    cfg = GWCCConfig(
        base_url="https://example.invalid/v1",
        model="qwen3.8-omni-flash",
        api_key="test-key",
        use_streaming=True,
        enable_thinking=False,
    )
    with patch.object(gwcc_mod, "urlopen", _fake_urlopen):
        txt1, u1 = gwcc_mod._default_openai_transport(cfg, [{"role": "user", "content": "hi"}])
        txt2, u2 = gwcc_mod._default_openai_transport(cfg, [{"role": "user", "content": "hi"}])

    assert txt1 == "Hello"
    assert u1 == {"prompt_tokens": 100, "completion_tokens": 5, "uncached_prompt_tokens": 60}
    assert captured_payloads[0]["stream"] is True
    assert captured_payloads[0]["stream_options"] == {"include_usage": True}
    assert captured_payloads[0]["enable_thinking"] is False
    assert "max_tokens" not in captured_payloads[0]
    assert txt2 == "Fallback OK"
    assert u2 == {"prompt_tokens": 50, "completion_tokens": 3, "uncached_prompt_tokens": 40}


def test_dp_focal_cap_hard_veto_and_selective_diagnostics(tmp_path: Path) -> None:
    png_base = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    seen_verifier_media: list[int] = []
    calls = {"n": 0}

    def _fake_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del effort
        calls["n"] += 1
        if calls["n"] % 2 == 1:
            return "Blue backpack", {
                "prompt_tokens": 500,
                "completion_tokens": 8,
                "uncached_prompt_tokens": 500,
            }
        content = messages[1]["content"]
        assert isinstance(content, list)
        seen_verifier_media.append(
            sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
        )
        return (
            json.dumps(
                {
                    "recollection": 0.9,
                    "disqualifying_conflict": 0.85,
                    "scope_closure": 0.8,
                    "reason": "minor phrasing note",
                }
            ),
            {"prompt_tokens": 180, "completion_tokens": 12, "uncached_prompt_tokens": 180},
        )

    with Memory(
        tmp_path / "gwcc_dp_focal",
        settings=MemorySettings(
            minimum_relevance=0.0,
            retrieval_mode=RetrievalMode.LEXICAL,
            enable_default_plugins=False,
        ),
    ) as mem:
        for i in range(6):
            # Vary bytes so SHA-256 deduplication treats each image as distinct.
            payload = png_base + f"tag{i}".encode("ascii")
            mem.add([Blob(data=payload, media_type="image/png"), f"backpack photo item {i}"])
        # With dp_use_hard_veto=False, high recollection (0.9) yields tau=0.25 -> hysteresis, NOT reject.
        res_soft = gwcc_ask(
            mem,
            "What color is the backpack photo item?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                enable_dp_verifier=True,
                dp_focal_max_spans=3,
                dp_use_hard_veto=False,
                dp_gate_mode="selective",
                dp_lambda_low=0.10,
                dp_lambda_hat=0.45,
                enable_contact_sheet=False,
            ),
            transport=_fake_transport,
        )
        # With dp_use_hard_veto=True, s_disq=0.85 >= 0.65 forces reject.
        res_hard = gwcc_ask(
            mem,
            "What color is the backpack photo item?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                enable_dp_verifier=True,
                dp_focal_max_spans=3,
                dp_use_hard_veto=True,
                dp_gate_mode="always",
                enable_contact_sheet=False,
            ),
            transport=_fake_transport,
        )
    assert seen_verifier_media == [3, 3]
    assert res_soft.abstained is False
    assert res_soft.cevg_verdict == "HYSTERESIS"
    assert res_soft.diagnostics["pass1_prompt_tokens"] == 500
    assert res_soft.diagnostics["verifier_prompt_tokens"] == 180
    assert res_soft.diagnostics["verifier_media_count"] == 3
    assert res_soft.diagnostics["dp_triggered"] is True
    assert res_hard.abstained is True
    assert res_hard.cevg_verdict == "MISSING"


def test_dp_selective_gate_and_parse_fallback_abstain(tmp_path: Path) -> None:
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    calls = {"n": 0}

    def _malformed_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del messages, effort
        calls["n"] += 1
        u = {"prompt_tokens": 100, "completion_tokens": 5, "uncached_prompt_tokens": 100}
        if calls["n"] % 2 == 1:
            return "Blue backpack", u
        return "not valid json at all", u

    with Memory(
        tmp_path / "gwcc_dp_sel",
        settings=MemorySettings(
            minimum_relevance=0.0,
            retrieval_mode=RetrievalMode.LEXICAL,
            enable_default_plugins=False,
        ),
    ) as mem:
        mem.add([Blob(data=png_bytes, media_type="image/png"), "spare key blue backpack photo"])
        # High-confidence lexical match: force always=True -> malformed JSON MUST abstain (tau=-0.375).
        res_bad_json = gwcc_ask(
            mem,
            "Where are the spare keys in the blue backpack photo?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                enable_dp_verifier=True,
                dp_gate_mode="always",
                dp_lambda_low=0.10,
                dp_lambda_hat=0.45,
                enable_contact_sheet=False,
            ),
            transport=_malformed_transport,
        )
        assert res_bad_json.diagnostics["dp_triggered"] is True
        dp_s = res_bad_json.diagnostics["dp_scores"]
        assert isinstance(dp_s, dict)
        assert float(str(dp_s["tau"])) < 0.0
        assert res_bad_json.abstained is True
        assert res_bad_json.cevg_reason == "parse_fallback"

        # Verify selective mode genuinely skips the verifier when low_conf is False.
        calls["n"] = 0

        def _high_conf_transport(
            messages: list[dict[str, object]], effort: str | None
        ) -> tuple[str, dict[str, int]]:
            del messages, effort
            calls["n"] += 1
            return "Blue backpack", {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "uncached_prompt_tokens": 100,
            }

        orig_compile = mem.compile_context

        def _mock_high_conf_compile(*args: object, **kwargs: object) -> object:
            c = orig_compile(*args, **kwargs)  # type: ignore[arg-type]
            from dataclasses import replace as dc_replace

            return dc_replace(
                c,
                epistemic_margin=0.25,
                metacognitive_state={
                    **c.metacognitive_state,
                    "cue_familiarity": 0.90,
                    "contested_ratio": 0.0,
                },
            )

        mem.compile_context = _mock_high_conf_compile  # type: ignore[method-assign,assignment]
        res_sel = gwcc_ask(
            mem,
            "Where are the spare keys in the blue backpack photo?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                enable_dp_verifier=True,
                dp_gate_mode="selective",
                enable_contact_sheet=False,
            ),
            transport=_high_conf_transport,
        )
        assert res_sel.diagnostics["dp_triggered"] is False
        assert calls["n"] == 1
        assert res_sel.abstained is False


def test_abstention_detection_and_missing_key_fail_closed(tmp_path: Path) -> None:
    from sensemem.gwcc import _is_abstention_text

    assert _is_abstention_text("[insufficient_evidence]") is True
    assert _is_abstention_text("There is no mention of a passport in the memories.") is True
    assert _is_abstention_text("The receipt date is not visible in the photo.") is True
    assert _is_abstention_text("No, she went to Paris on Monday.") is False
    assert _is_abstention_text("The red jacket was bought on June 3.") is False

    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    calls = {"n": 0}

    def _missing_keys_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del messages, effort
        calls["n"] += 1
        u = {"prompt_tokens": 90, "completion_tokens": 8, "uncached_prompt_tokens": 90}
        if calls["n"] == 1:
            return "Blue backpack", u
        return json.dumps({"reason": "missing numeric fields"}), u

    with Memory(
        tmp_path / "gwcc_missing_keys",
        settings=MemorySettings(
            minimum_relevance=0.0,
            retrieval_mode=RetrievalMode.LEXICAL,
            enable_default_plugins=False,
        ),
    ) as mem:
        mem.add([Blob(data=png_bytes, media_type="image/png"), "spare key blue backpack photo"])
        res = gwcc_ask(
            mem,
            "Where are the spare keys in the blue backpack photo?",
            config=GWCCConfig(
                execution_mode="smckp_first",
                enable_dp_verifier=True,
                dp_gate_mode="always",
                dp_lambda_low=0.10,
                dp_lambda_hat=0.45,
                enable_contact_sheet=False,
            ),
            transport=_missing_keys_transport,
        )
    dp_s = res.diagnostics["dp_scores"]
    assert isinstance(dp_s, dict)
    assert float(str(dp_s["tau"])) < 0.0
    assert res.abstained is True


def test_overflow_contact_sheet_legend_and_answer_grounded_focal(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from sensemem.gwcc import _build_dp_focal_parts
    from sensemem.kernel.context_ir import (
        TIER_NATIVE_RAW,
        ContextFrame,
        MediaAtom,
    )

    # 1. Verify legend-linked peripheral contact sheet emits `ov1:` mapping.
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    seen_texts: list[str] = []

    def _cap_transport(
        messages: list[dict[str, object]], effort: str | None
    ) -> tuple[str, dict[str, int]]:
        del effort
        content = messages[-1]["content"]
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    seen_texts.append(str(part.get("text", "")))
        return "Done", {"prompt_tokens": 100, "completion_tokens": 4, "uncached_prompt_tokens": 100}

    with Memory(
        tmp_path / "gwcc_ov_legend",
        settings=MemorySettings(
            minimum_relevance=0.0,
            retrieval_mode=RetrievalMode.LEXICAL,
            enable_default_plugins=False,
        ),
    ) as mem:
        mem.add([Blob(data=png_bytes, media_type="image/png"), "alpha receipt photo harbor"])
        mem.add([Blob(data=png_bytes, media_type="image/png"), "beta conference badge slide"])
        res = gwcc_ask(
            mem,
            "harbor badge slide receipt",
            config=GWCCConfig(
                execution_mode="smckp_first",
                foveal_media_cap=1,
                max_media_items=1,
                enable_contact_sheet=True,
                enable_dp_verifier=False,
                enable_cevg=False,
            ),
            transport=_cap_transport,
        )
        assert res.abstained is False
        combined = "\n".join(seen_texts)
        assert "OVERFLOW VISUAL CONTACT SHEET" in combined
        assert "- ov1: [t=" in combined

        # 2. Verify answer-grounded, modality-diverse focal selection pulls in lower-rank
        #    answer-matched frame (rank 6) alongside distinct audio modality.
        def _mk_frame(
            sid: str, score: float, ns: int, text: str, mod: str | None = None
        ) -> ContextFrame:
            atoms = (
                (
                    MediaAtom(
                        blob_id=f"b_{sid}",
                        media_type=f"{mod}/png" if mod == "image" else f"{mod}/mp3",
                        modality=mod,
                        path="",
                        content_sha256=f"sha_{sid}",
                    ),
                )
                if mod is not None
                else ()
            )
            return ContextFrame(
                span_id=sid,
                occurred_at_ns=ns,
                occurred_at_iso=f"2026-01-0{ns}T00:00:00Z",
                relevance_score=score,
                fidelity_tier=TIER_NATIVE_RAW,
                pointer_text=text,
                claim_text=text,
                media_atoms=atoms,
            )

        frames = (
            _mk_frame("s1", 0.95, 1, "distractor coffee image", "image"),
            _mk_frame("s2", 0.92, 2, "distractor park image", "image"),
            _mk_frame("s3", 0.90, 3, "distractor train image", "image"),
            _mk_frame("s4", 0.88, 4, "distractor desk image", "image"),
            _mk_frame("s5", 0.82, 5, "voice memo about weekend plans", "audio"),
            _mk_frame("s6", 0.70, 6, "blue lighthouse lantern artifact", "image"),
        )
        fake_compiled = SimpleNamespace(frames=frames)
        focal_parts, _mc = _build_dp_focal_parts(
            fake_compiled,
            mem,
            GWCCConfig(dp_focal_max_spans=4),
            candidate_answer="blue lighthouse lantern",
        )
        focal_txt = "\n".join(
            str(p.get("text", "")) for p in focal_parts if p.get("type") == "text"
        )
        assert "span=s6" in focal_txt
        assert "span=s5" in focal_txt
