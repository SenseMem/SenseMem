"""Product-grade Cost-Adaptive GWCC-ALC + Calibrated Epistemic Verification Gate (CEVG).

Orchestrates public `sensemem.Memory` APIs (`search`, `compile_context`, `scan_timeline`,
`inspect_raw`), `ContactSheetPlugin` (`render_contact_sheet_jpeg`), pure kernel modules
(`sensemem.kernel.context_ir`, `sensemem.kernel.epistemic`), `sensemem.serving`,
`tokenize_unicode_text`, and an OpenAI-compatible multimodal HTTP client. Never writes to memory
on read-only inspection and keeps `sensemem.kernel` pure.
"""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sensemem.builtin_plugins.contact_sheet import ContactSheetTile, render_contact_sheet_jpeg
from sensemem.content import AssetRef
from sensemem.infrastructure.local.store.claim_graph import tokenize_unicode_text
from sensemem.kernel.context_ir import TIER_NATIVE_RAW, ConsumerCapabilities, ContextFrame
from sensemem.kernel.epistemic import (
    DualProcessScores,
    dual_process_sufficiency,
    select_hysteresis_action,
)
from sensemem.memory import Memory
from sensemem.prompts.gwcc import (
    CEVG_SYSTEM_PROMPT,
    DP_VERIFIER_SYSTEM_PROMPT,
    GWCC_FOCAL_SPOTLIGHT_PROMPT,
    GWCC_REGIME_A_BEST_EFFORT_PROMPT,
    GWCC_REGIME_A_SYSTEM_PROMPT,
    GWCC_SMCKP_OMNI_BEST_EFFORT_PROMPT,
    GWCC_SMCKP_OMNI_SYSTEM_PROMPT,
    GWCC_SYSTEM_PROMPT,
    GWCC_TURN0_INSPECT_NUDGE,
)
from sensemem.records import SearchHit
from sensemem.serving import (
    WireDialect,
    audio_format_from_mime,
    compile_to_openai_messages,
    encode_video_or_keyframe_part,
    format_frame_header,
)
from sensemem.types import Modality

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_ABSTENTION_MARKER = "[insufficient_evidence]"

TransportFn = Callable[
    [list[dict[str, object]], str | None],
    tuple[str, dict[str, int]],
]


@dataclass(frozen=True, slots=True, kw_only=True)
class GWCCConfig:
    """Configuration for Cost-Adaptive GWCC-ALC and CEVG."""

    base_url: str = ""
    model: str = ""
    api_key: str = ""
    verifier_model: str | None = None
    wire_dialect: WireDialect = "dashscope_qwen_omni"
    execution_mode: Literal["smckp_first", "agent_loop"] = "smckp_first"
    max_turns: int = 4
    turn0_candidates: int = 24
    regime_a_primary_limit: int = 32
    regime_a_cap: int = 48
    max_tokens: int = 24_000
    max_media_items: int = 12
    foveal_media_cap: int | None = None
    max_video_items: int = 4
    max_audio_items: int = 6
    max_text_items: int = 16
    contact_sheet_cols: int = 4
    contact_sheet_tile_px: int = 288
    audio_as_data_url: bool = True
    enable_cevg: bool = False
    cevg_mode: Literal["metacognitive", "always"] = "metacognitive"
    enable_dp_verifier: bool = False
    dp_lambda_hat: float = 0.45
    dp_lambda_low: float = 0.20
    dp_disq_veto: float = 0.65
    dp_kappa_disq: float = 1.0
    dp_kappa_scope: float = 0.25
    dp_focal_max_spans: int = 6
    dp_use_hard_veto: bool = False
    dp_gate_mode: Literal["always", "selective"] = "selective"
    use_streaming: bool = True
    enable_thinking: bool | None = None
    verifier_enable_thinking: bool = False
    enable_contact_sheet: bool = True
    enable_timeline: bool = True
    enable_turn0_guard: bool = True
    enable_metacognitive_fast_reject: bool = False
    reasoning_effort: str | None = None
    timeout_s: int = 90
    max_retries: int = 5
    retry_backoff_s: float = 1.5
    omit_max_tokens: bool = True
    answer_policy: Literal["strict", "best_effort"] = "strict"


@dataclass(frozen=True, slots=True, kw_only=True)
class GWCCResult:
    """Structured result and lifecycle telemetry for one `gwcc_ask()` invocation."""

    answer: str
    abstained: bool
    regime: Literal["A_chrono_text", "B_gwcc_omni"]
    cited_span_ids: tuple[str, ...] = ()
    inspected_span_ids: tuple[str, ...] = ()
    turns_used: int = 1
    raw_media_loaded: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    uncached_prompt_tokens: int = 0
    latency_ms: float = 0.0
    cevg_verdict: str | None = None
    cevg_reason: str | None = None
    tool_trace: tuple[str, ...] = ()
    error: str | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)


def _encode_data_url(path: Path, media_type: str) -> str:
    mt = media_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mt};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _audio_format(media_type: str, path: Path) -> str:
    return audio_format_from_mime(media_type, str(path))


def _asset_to_part(asset: AssetRef, *, audio_as_data_url: bool = False) -> dict[str, object] | None:
    if asset.path is None or not asset.path.is_file():
        return None
    mt = asset.media_type or mimetypes.guess_type(asset.path.name)[0] or ""
    mod = asset.modality
    if mod is Modality.IMAGE or mt.startswith("image/"):
        return {
            "type": "image_url",
            "image_url": {"url": _encode_data_url(asset.path, mt or "image/png")},
        }
    if mod is Modality.VIDEO or mt.startswith("video/"):
        raw = asset.path.read_bytes()
        return encode_video_or_keyframe_part(asset.path, mt or "video/mp4", raw)
    if mod is Modality.AUDIO or mt.startswith("audio/"):
        fmt = _audio_format(mt, asset.path)
        data = (
            _encode_data_url(asset.path, mt or "audio/mpeg")
            if audio_as_data_url
            else base64.b64encode(asset.path.read_bytes()).decode("ascii")
        )
        return {"type": "input_audio", "input_audio": {"data": data, "format": fmt}}
    return None


def _parse_json_obj(raw: str) -> dict[str, object] | None:
    stripped = raw.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        m = _JSON_BLOCK_RE.search(stripped)
        if m is None:
            return None
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _parse_chat_usage(usage_raw: dict[str, object]) -> dict[str, int]:
    prompt_tok = int(str(usage_raw.get("prompt_tokens", 0) or 0))
    comp_tok = int(str(usage_raw.get("completion_tokens", 0) or 0))
    details_raw = usage_raw.get("prompt_tokens_details")
    details = details_raw if isinstance(details_raw, dict) else {}
    cached = int(str(details.get("cached_tokens", 0) or 0))
    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "uncached_prompt_tokens": max(0, prompt_tok - cached),
    }


def _extract_choice_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return "" if content is None else str(content)


def _parse_json_chat_payload(raw_bytes: bytes | str) -> tuple[str, dict[str, int]]:
    raw = json.loads(raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else raw_bytes)
    content = raw["choices"][0]["message"]["content"]
    usage_raw = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    return _extract_choice_text(content), _parse_chat_usage(usage_raw)


def _apply_sse_chunk(chunk: dict[str, object], text_parts: list[str]) -> dict[str, object] | None:
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta")
        if isinstance(delta, dict) and "content" in delta:
            text_parts.append(_extract_choice_text(delta.get("content")))
        elif isinstance(choices[0].get("message"), dict):
            msg = choices[0]["message"]
            if "content" in msg:
                text_parts.append(_extract_choice_text(msg.get("content")))
    usage_chunk = chunk.get("usage")
    return usage_chunk if isinstance(usage_chunk, dict) and usage_chunk else None


def _read_openai_response(resp: object, *, expect_sse: bool) -> tuple[str, dict[str, int]]:
    headers = getattr(resp, "headers", None)
    content_type = str(headers.get("Content-Type", "")).casefold() if headers is not None else ""
    if not expect_sse or (content_type and "text/event-stream" not in content_type):
        body_bytes: bytes = resp.read()  # type: ignore[attr-defined]
        return _parse_json_chat_payload(body_bytes)

    text_parts: list[str] = []
    raw_lines: list[str] = []
    saw_sse = False
    usage_raw_sse: dict[str, object] = {}
    for raw_line in resp:  # type: ignore[attr-defined]
        line_str = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, bytes | bytearray)
            else str(raw_line)
        ).strip()
        if not line_str or line_str.startswith(":"):
            continue
        raw_lines.append(line_str)
        if not line_str.startswith("data:"):
            continue
        saw_sse = True
        data_str = line_str[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk, dict):
            usage_chunk = _apply_sse_chunk(chunk, text_parts)
            if usage_chunk is not None:
                usage_raw_sse = usage_chunk

    if not saw_sse and raw_lines:
        return _parse_json_chat_payload("".join(raw_lines))

    return "".join(text_parts), _parse_chat_usage(usage_raw_sse)


def _build_openai_payload(
    config: GWCCConfig,
    messages: list[dict[str, object]],
    reasoning_effort: str | None,
    enable_thinking: bool | None,
) -> bytes:
    body: dict[str, object] = {"model": config.model, "messages": messages}
    if not config.omit_max_tokens:
        body["max_tokens"] = 1024
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    eff_thinking = config.enable_thinking if enable_thinking is None else enable_thinking
    if eff_thinking is not None:
        body["enable_thinking"] = eff_thinking
    if config.use_streaming:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return json.dumps(body).encode("utf-8")


def _default_openai_transport(
    config: GWCCConfig,
    messages: list[dict[str, object]],
    reasoning_effort: str | None = None,
    *,
    enable_thinking: bool | None = None,
) -> tuple[str, dict[str, int]]:
    if not config.base_url.strip() or not config.model.strip():
        raise ValueError(
            "GWCCConfig.base_url and GWCCConfig.model must be set when no transport is supplied"
        )
    url = config.base_url.rstrip("/") + "/chat/completions"
    payload = _build_openai_payload(config, messages, reasoning_effort, enable_thinking)
    last_err: Exception | None = None
    for attempt in range(config.max_retries):
        req = Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=config.timeout_s) as resp:
                return _read_openai_response(resp, expect_sse=config.use_streaming)
        except HTTPError as err:
            last_err = err
            if err.code in {429, 500, 502, 503, 504} and attempt + 1 < config.max_retries:
                time.sleep(config.retry_backoff_s * (2**attempt))
                continue
            detail = err.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {err.code}: {detail}") from err
        except Exception as exc:
            last_err = exc
            if attempt + 1 < config.max_retries:
                time.sleep(config.retry_backoff_s * (2**attempt))
                continue
            raise
    assert last_err is not None
    raise last_err


def _format_skeleton_line(ref_idx: int, hit: SearchHit, frame: ContextFrame | None = None) -> str:
    ts = (
        (hit.occurred_at or hit.created_at).isoformat()
        if (hit.occurred_at or hit.created_at)
        else "?"
    )
    media_tags = ",".join(
        sorted({(a.modality.value if a.modality is not None else "omni") for a in hit.assets})
    )
    tag_str = f" media=[{media_tags}({len(hit.assets)})]" if media_tags else ""
    meta_str = ""
    if frame is not None and (
        frame.spatial_doa is not None or frame.identities or frame.affective_arcs
    ):
        meta_str = " " + format_frame_header(frame, include_ref=False)
    snippet = " ".join(hit.content.split())[:180]
    return f"[ref={ref_idx} | t={ts} | score={hit.score:.3f}{tag_str}]{meta_str} {snippet}"


def _build_contact_sheet_part(
    registry: dict[int, SearchHit],
    refs: Sequence[int],
    *,
    cols: int = 4,
    tile_px: int = 224,
) -> dict[str, object] | None:
    tiles: list[ContactSheetTile] = []
    for ref in refs:
        hit = registry.get(ref)
        if hit is None:
            continue
        for asset in hit.assets:
            if asset.path is None or not asset.path.is_file():
                continue
            mt = asset.media_type or ""
            if asset.modality in {Modality.IMAGE, Modality.VIDEO} or mt.startswith(
                ("image/", "video/")
            ):
                tiles.append(
                    ContactSheetTile(
                        ref_index=ref,
                        path=asset.path,
                        media_type=mt
                        or ("video/mp4" if asset.modality is Modality.VIDEO else "image/png"),
                    )
                )
                break
        if len(tiles) >= 16:
            break
    if not tiles:
        return None
    jpeg = render_contact_sheet_jpeg(tiles, cols=cols, tile_size=tile_px)
    if jpeg is None:
        return None
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"},
    }


def _collect_usage(acc: dict[str, int], delta: dict[str, int]) -> None:
    for k in ("prompt_tokens", "completion_tokens", "uncached_prompt_tokens"):
        acc[k] = acc.get(k, 0) + int(delta.get(k, 0))


_ABSTENTION_PHRASES: tuple[str, ...] = (
    "there is no mention",
    "do not mention",
    "does not mention",
    "do not contain",
    "does not contain",
    "no information",
    "not mentioned in",
    "not shown in",
    "not visible in",
    "not provided in",
    "cannot be determined",
    "unable to determine",
    "no record of",
    "missing from the",
    "not present in the",
    "insufficient information",
)


def _is_abstention_text(text: str) -> bool:
    low = text.strip().casefold()
    if not low or _ABSTENTION_MARKER in low:
        return True
    if low.startswith(
        ("i don't know", "i do not know", "insufficient evidence", "cannot determine")
    ):
        return True
    return len(low) <= 320 and any(phrase in low for phrase in _ABSTENTION_PHRASES)


def _run_cevg(
    config: GWCCConfig,
    call_llm: TransportFn,
    *,
    question: str,
    candidate_answer: str,
    inspected_parts: list[dict[str, object]],
    usage_acc: dict[str, int],
    use_default_transport: bool = False,
) -> tuple[str, str]:
    """Run non-reasoning Calibrated Epistemic Verification Gate over inspected raw evidence."""
    user_parts: list[dict[str, object]] = [
        {"type": "text", "text": f"QUESTION: {question}\n\nINSPECTED RAW EVIDENCE:"},
        *inspected_parts,
        {"type": "text", "text": f"\nCANDIDATE ANSWER: {candidate_answer}\n\nAudit now."},
    ]
    msgs: list[dict[str, object]] = [
        {"role": "system", "content": CEVG_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]
    ver_cfg = replace(
        config,
        model=config.verifier_model or config.model,
        reasoning_effort=None,
    )
    if use_default_transport or (config.verifier_model and config.verifier_model != config.model):
        raw, delta = _default_openai_transport(
            ver_cfg, msgs, None, enable_thinking=config.verifier_enable_thinking
        )
    else:
        raw, delta = call_llm(msgs, None)
    _collect_usage(usage_acc, delta)
    parsed = _parse_json_obj(raw)
    if parsed is None:
        return "MISSING", "parse_fallback"
    verdict = str(parsed.get("verdict", "MISSING")).strip().upper()
    reason = str(parsed.get("reason", "")).strip()[:120]
    if verdict not in {"ENTAILED", "MISSING", "CONTRADICTED"}:
        verdict = "MISSING"
    return verdict, reason


def _frame_modalities(frame: ContextFrame) -> tuple[str, ...]:
    if not frame.media_atoms:
        return ("text",)
    mods = {m.modality.lower() for m in frame.media_atoms if m.modality}
    ordered = [m for m in ("image", "audio", "video", "text") if m in mods]
    return tuple(ordered) if ordered else ("text",)


def _select_dp_focal_frames(
    frames: Sequence[ContextFrame],
    top_k: int,
    candidate_answer: str,
) -> list[ContextFrame]:
    ans_tokens = {tok for tok in tokenize_unicode_text(candidate_answer) if len(tok) >= 3}
    scored: list[tuple[float, int, str, ContextFrame]] = []
    for frame in frames:
        bonus = 0.0
        if ans_tokens:
            haystack = " ".join(
                [
                    frame.claim_text,
                    frame.pointer_text,
                    *(a.path or "" for a in frame.media_atoms),
                    *(a.transduced_text or "" for a in frame.media_atoms),
                ]
            )
            f_tokens = {tok for tok in tokenize_unicode_text(haystack) if len(tok) >= 3}
            if f_tokens:
                bonus = 0.60 * (len(ans_tokens & f_tokens) / len(ans_tokens))
        scored.append((frame.relevance_score + bonus, frame.occurred_at_ns, frame.span_id, frame))

    ranked = sorted(scored, key=lambda item: (-item[0], item[1], item[2]))
    chosen_ids: set[str] = set()
    picked: list[ContextFrame] = []
    # Guarantee top-1 highest-scoring frame per distinct modality present first.
    for mod_key in ("image", "audio", "video", "text"):
        if len(picked) >= top_k:
            break
        match = next(
            (
                (sid, frame)
                for _sc, _ns, sid, frame in ranked
                if sid not in chosen_ids and mod_key in _frame_modalities(frame)
            ),
            None,
        )
        if match is not None:
            chosen_ids.add(match[0])
            picked.append(match[1])
    for _sc, _ns, sid, frame in ranked:
        if len(picked) >= top_k:
            break
        if sid not in chosen_ids:
            chosen_ids.add(sid)
            picked.append(frame)
    return sorted(picked, key=lambda f: (f.occurred_at_ns, f.span_id))


def _build_dp_focal_parts(
    compiled: object,
    memory: Memory,
    config: GWCCConfig,
    *,
    candidate_answer: str = "",
) -> tuple[list[dict[str, object]], int]:
    """Build answer-grounded, modality-diverse focal raw-evidence slice for DP-CRC."""
    frames: Sequence[ContextFrame] = getattr(compiled, "frames", ())
    top_k = max(1, config.dp_focal_max_spans)
    selected = _select_dp_focal_frames(frames, top_k, candidate_answer)

    parts: list[dict[str, object]] = []
    seen_sha: set[str] = set()
    media_count = 0
    video_count = 0
    max_media = min(top_k, config.max_media_items)
    max_video = min(2, config.max_video_items)
    audio_as_url = config.audio_as_data_url or config.wire_dialect == "dashscope_qwen_omni"
    for frame in selected:
        ts_iso = frame.occurred_at_iso or "?"
        text_body = frame.claim_text or frame.pointer_text
        parts.append(
            {"type": "text", "text": f"[FOCAL span={frame.span_id} | t={ts_iso}]\n{text_body}"}
        )
        for asset in memory.inspect_raw(frame.span_id):
            if media_count >= max_media:
                break
            key = asset.sha256 or asset.id
            if key in seen_sha:
                continue
            if asset.modality is Modality.VIDEO and video_count >= max_video:
                continue
            part = _asset_to_part(asset, audio_as_data_url=audio_as_url)
            if part is None:
                continue
            seen_sha.add(key)
            parts.append(part)
            media_count += 1
            if asset.modality is Modality.VIDEO:
                video_count += 1
    return parts, media_count


def _run_dp_verifier(
    config: GWCCConfig,
    call_llm: TransportFn,
    *,
    question: str,
    candidate_answer: str,
    inspected_parts: list[dict[str, object]],
    familiarity: float,
    usage_acc: dict[str, int],
    use_default_transport: bool = False,
) -> tuple[DualProcessScores, float, str, dict[str, int]]:
    """Run non-reasoning Dual-Process Recollection & Disqualifying Monitor (`DP-CRC`)."""
    user_parts: list[dict[str, object]] = [
        {"type": "text", "text": f"QUESTION: {question}\n\nINSPECTED RAW EVIDENCE:"},
        *inspected_parts,
        {"type": "text", "text": f"\nCANDIDATE ANSWER: {candidate_answer}\n\nAudit now."},
    ]
    msgs: list[dict[str, object]] = [
        {"role": "system", "content": DP_VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]
    ver_cfg = replace(
        config,
        model=config.verifier_model or config.model,
        reasoning_effort=None,
    )
    if use_default_transport or (config.verifier_model and config.verifier_model != config.model):
        raw, delta = _default_openai_transport(
            ver_cfg,
            msgs,
            None,
            enable_thinking=config.verifier_enable_thinking,
        )
    else:
        raw, delta = call_llm(msgs, None)
    _collect_usage(usage_acc, delta)
    parsed = _parse_json_obj(raw)
    if parsed is None or not {"recollection", "disqualifying_conflict", "scope_closure"}.issubset(
        parsed.keys()
    ):
        scores = DualProcessScores(
            familiarity=familiarity,
            recollection=0.0,
            disqualifying_conflict=0.5,
            scope_closure=0.5,
        )
        return (
            scores,
            dual_process_sufficiency(
                scores, kappa_disq=config.dp_kappa_disq, kappa_scope=config.dp_kappa_scope
            ),
            "parse_fallback",
            delta,
        )

    def _f(key: str, default: float) -> float:
        raw_v = parsed.get(key, default)
        try:
            val = float(str(raw_v))
        except ValueError:
            return default
        return max(0.0, min(1.0, val)) if math.isfinite(val) else default

    scores = DualProcessScores(
        familiarity=familiarity,
        recollection=_f("recollection", 0.0),
        disqualifying_conflict=_f("disqualifying_conflict", 0.5),
        scope_closure=_f("scope_closure", 0.5),
    )
    tau = dual_process_sufficiency(
        scores, kappa_disq=config.dp_kappa_disq, kappa_scope=config.dp_kappa_scope
    )
    reason = str(parsed.get("reason", "")).strip()[:120]
    return scores, tau, reason, delta


def _execute_regime_a(
    memory: Memory,
    question: str,
    initial_hits: Sequence[SearchHit],
    config: GWCCConfig,
    call_llm: TransportFn,
    t0: float,
) -> GWCCResult:
    """Regime A: chronological primary-32 hits + selective +/-1 Action->Observation neighbors."""
    target_primary = max(1, min(config.regime_a_primary_limit, config.regime_a_cap))
    expanded_hits = (
        memory.search(question, limit=target_primary).hits
        if len(initial_hits) < target_primary
        else initial_hits
    )
    primary_slice = expanded_hits[:target_primary]
    by_id: dict[str, SearchHit] = {h.id: h for h in primary_slice}
    primary_ids = {h.id for h in primary_slice}
    # Expand immediate window=1 causal neighbors for top 6 anchors to preserve
    # Action->Observation continuity without drowning high-relevance steps.
    for hit in primary_slice[:6]:
        if not config.enable_timeline:
            break
        for rec in memory.scan_timeline(anchor_span_id=hit.id, window=1):
            if rec.id not in by_id:
                by_id[rec.id] = SearchHit(
                    id=rec.id,
                    content=rec.content,
                    score=0.25,
                    metadata=rec.metadata,
                    occurred_at=rec.occurred_at,
                    occurred_end=rec.occurred_end,
                    created_at=rec.created_at,
                    modality=rec.modality,
                    assets=rec.assets,
                    parts=rec.parts,
                    memory_type=rec.memory_type,
                )
    extra_cap = max(0, min(config.regime_a_cap - len(primary_ids), 8))
    extras = [h for hid, h in by_id.items() if hid not in primary_ids][:extra_cap]
    selected = [by_id[h.id] for h in primary_slice] + extras
    ordered = sorted(
        selected,
        key=lambda h: (
            (h.occurred_at or h.created_at).timestamp()
            if (h.occurred_at or h.created_at) is not None
            else 0.0,
            h.id,
        ),
    )
    lines: list[str] = []
    for idx, hit in enumerate(ordered, start=1):
        ts = (
            (hit.occurred_at or hit.created_at).isoformat()
            if (hit.occurred_at or hit.created_at)
            else "?"
        )
        star = "*" if hit.id in primary_ids else ""
        lines.append(f"[{idx}{star} | t={ts}] {hit.content}")
    ctx = "\n\n".join(lines)
    sys_prompt = (
        GWCC_REGIME_A_BEST_EFFORT_PROMPT
        if config.answer_policy == "best_effort"
        else GWCC_REGIME_A_SYSTEM_PROMPT
    )
    msgs: list[dict[str, object]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"EVIDENCE:\n{ctx}\n\nQUESTION: {question}"},
    ]
    raw, usage = call_llm(msgs, config.reasoning_effort)
    ans = raw.strip()
    abstained = _is_abstention_text(ans)
    return GWCCResult(
        answer="I don't know based on the available memories." if abstained else ans,
        abstained=abstained,
        regime="A_chrono_text",
        cited_span_ids=tuple(h.id for h in ordered),
        inspected_span_ids=tuple(h.id for h in ordered),
        turns_used=1,
        raw_media_loaded=0,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        uncached_prompt_tokens=usage.get("uncached_prompt_tokens", 0),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


def _register_hit(registry: dict[int, SearchHit], next_ref_box: list[int], hit: SearchHit) -> int:
    for k, existing in registry.items():
        if existing.id == hit.id:
            return k
    ref = next_ref_box[0]
    next_ref_box[0] += 1
    registry[ref] = hit
    return ref


def _tool_inspect_raw(
    args: dict[str, object],
    *,
    memory: Memory,
    registry: dict[int, SearchHit],
    inspected_ids: set[str],
    inspected_parts: list[dict[str, object]],
    counters: dict[str, int],
    config: GWCCConfig,
) -> list[dict[str, object]]:
    raw_refs = args.get("refs")
    refs = (
        [int(r) for r in raw_refs if isinstance(r, int | float | str)]
        if isinstance(raw_refs, list | tuple)
        else []
    )
    parts: list[dict[str, object]] = []
    for ref in refs:
        hit = registry.get(ref)
        if hit is None or hit.id in inspected_ids:
            continue
        inspected_ids.add(hit.id)
        ts_obj = hit.occurred_at or hit.created_at
        ts = ts_obj.isoformat() if ts_obj is not None else "?"
        if counters["text"] < config.max_text_items:
            counters["text"] += 1
            txt_part: dict[str, object] = {
                "type": "text",
                "text": f"[RAW ref={ref} | t={ts}]\n{hit.content}",
            }
            parts.append(txt_part)
            inspected_parts.append(txt_part)
        for asset in hit.assets or memory.inspect_raw(hit.id):
            if not isinstance(asset, AssetRef) or counters["media"] >= config.max_media_items:
                continue
            if asset.modality is Modality.VIDEO and counters["video"] >= config.max_video_items:
                continue
            part = _asset_to_part(asset, audio_as_data_url=config.audio_as_data_url)
            if part is None:
                continue
            counters["media"] += 1
            if asset.modality is Modality.VIDEO:
                counters["video"] += 1
            mod_name = asset.modality.value if asset.modality else "omni"
            lbl: dict[str, object] = {
                "type": "text",
                "text": f"  [ASSET ref={ref} modality={mod_name} mime={asset.media_type}]",
            }
            parts.extend([lbl, part])
            inspected_parts.extend([lbl, part])
    if not parts:
        return [
            {
                "type": "text",
                "text": "INSPECT_RAW: no new assets loaded (already inspected or budget reached).",
            }
        ]
    return parts


def _handle_tool_call(
    tool_name: str,
    args: dict[str, object],
    *,
    memory: Memory,
    registry: dict[int, SearchHit],
    next_ref_box: list[int],
    inspected_ids: set[str],
    inspected_parts: list[dict[str, object]],
    counters: dict[str, int],
    config: GWCCConfig,
) -> list[dict[str, object]]:
    """Execute one read-only GWCC-ALC tool primitive and return multimodal observation parts."""
    if tool_name == "search_memory":
        q = str(args.get("query", "")).strip()
        raw_lim = args.get("limit", 12)
        lim = max(1, min(20, int(raw_lim) if isinstance(raw_lim, int | float | str) else 12))
        res = memory.search(q, limit=lim).hits if q else ()
        lines = [_format_skeleton_line(_register_hit(registry, next_ref_box, h), h) for h in res]
        return [{"type": "text", "text": "SEARCH RESULTS:\n" + ("\n".join(lines) or "(none)")}]
    if tool_name == "scan_timeline":
        ref_id = args.get("ref")
        raw_win = args.get("window", 4)
        win = max(1, min(10, int(raw_win) if isinstance(raw_win, int | float | str) else 4))
        anchor = registry.get(int(ref_id)) if isinstance(ref_id, int | float | str) else None
        if anchor is None:
            return [{"type": "text", "text": "TIMELINE: unknown ref."}]
        lines = [
            _format_skeleton_line(
                _register_hit(
                    registry,
                    next_ref_box,
                    SearchHit(
                        id=rec.id,
                        content=rec.content,
                        score=0.5,
                        metadata=rec.metadata,
                        occurred_at=rec.occurred_at,
                        occurred_end=rec.occurred_end,
                        created_at=rec.created_at,
                        modality=rec.modality,
                        assets=rec.assets,
                        parts=rec.parts,
                        memory_type=rec.memory_type,
                    ),
                ),
                SearchHit(
                    id=rec.id,
                    content=rec.content,
                    score=0.5,
                    metadata=rec.metadata,
                    occurred_at=rec.occurred_at,
                    occurred_end=rec.occurred_end,
                    created_at=rec.created_at,
                    modality=rec.modality,
                    assets=rec.assets,
                    parts=rec.parts,
                    memory_type=rec.memory_type,
                ),
            )
            for rec in memory.scan_timeline(anchor_span_id=anchor.id, window=win)
        ]
        return [{"type": "text", "text": "TIMELINE:\n" + ("\n".join(lines) or "(empty)")}]
    if tool_name == "peek_contact_sheet":
        raw_refs = args.get("refs")
        refs = (
            [int(r) for r in raw_refs if isinstance(r, int | float | str)][:16]
            if isinstance(raw_refs, list | tuple)
            else []
        )
        grid = _build_contact_sheet_part(
            registry, refs, cols=config.contact_sheet_cols, tile_px=config.contact_sheet_tile_px
        )
        if grid is None:
            return [
                {"type": "text", "text": "CONTACT_SHEET: no image/video assets in requested refs."}
            ]
        return [{"type": "text", "text": f"CONTACT_SHEET for refs={refs}:"}, grid]
    if tool_name == "inspect_raw":
        return _tool_inspect_raw(
            args,
            memory=memory,
            registry=registry,
            inspected_ids=inspected_ids,
            inspected_parts=inspected_parts,
            counters=counters,
            config=config,
        )
    return [{"type": "text", "text": f"Unknown tool: {tool_name}"}]


def _extract_user_parts(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    parts: list[dict[str, object]] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    parts.append(item)
        elif isinstance(content, str) and content.strip():
            parts.append({"type": "text", "text": content})
    return parts


def _execute_smckp_omni(  # noqa: C901 - unified SMCKP Pass-1 + uncertainty zoom + omni CEVG
    memory: Memory,
    question: str,
    q_with_ref: str,
    config: GWCCConfig,
    call_llm: TransportFn,
    t0: float,
    *,
    use_default_transport: bool = False,
) -> GWCCResult:
    """SMCKP-first AH-GW: pack full text + native media in Pass 1, zoom only on uncertainty."""
    consumer = ConsumerCapabilities(
        accepted_media_types=frozenset({"text/*", "image/*", "audio/*", "video/*"}),
        max_tokens=config.max_tokens,
        max_media_items=config.max_media_items,
        foveal_media_cap=config.foveal_media_cap,
        max_video_items=config.max_video_items,
        max_audio_items=config.max_audio_items,
        ordering_profile="two_zone_radix",
    )
    compiled = memory.compile_context(
        question, limit=config.turn0_candidates, consumer=consumer, max_tier="L2"
    )
    if (
        config.enable_metacognitive_fast_reject
        and config.answer_policy == "strict"
        and compiled.metacognitive_state.get("efe_action") == "abstain_fast"
        and not compiled.frames
    ):
        return GWCCResult(
            answer="I don't know based on the available memories.",
            abstained=True,
            regime="B_gwcc_omni",
            turns_used=0,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            cevg_verdict="MISSING",
            cevg_reason="low_familiarity_fast_reject",
            diagnostics={
                **compiled.metacognitive_state,
                "pre_cevg_answer": "I don't know based on the available memories.",
                "pre_cevg_abstained": True,
            },
        )
    has_media = any(bool(f.media_atoms) for f in compiled.frames)
    if not has_media:
        init_hits = memory.search(question, limit=config.turn0_candidates).hits
        return _execute_regime_a(memory, q_with_ref, init_hits, config, call_llm, t0)

    usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "uncached_prompt_tokens": 0}
    sys_prompt = (
        GWCC_SMCKP_OMNI_BEST_EFFORT_PROMPT
        if config.answer_policy == "best_effort"
        else GWCC_SMCKP_OMNI_SYSTEM_PROMPT
    )
    pass1_msgs = compile_to_openai_messages(
        compiled,
        question=q_with_ref,
        system_prompt=sys_prompt,
        dialect=config.wire_dialect,
        two_zone_prefix=True,
    )
    overflow_frames = sorted(
        (f for f in compiled.frames if f.fidelity_tier < TIER_NATIVE_RAW),
        key=lambda f: (-f.relevance_score, f.occurred_at_ns, f.span_id),
    )
    if config.enable_contact_sheet and overflow_frames:
        overflow_tiles: list[ContactSheetTile] = []
        overflow_legend: list[str] = []
        for idx_ov, ov_f in enumerate(overflow_frames[:16], start=1):
            for asset in memory.inspect_raw(ov_f.span_id):
                if asset.path is None or not asset.path.is_file():
                    continue
                mt = asset.media_type or ""
                if asset.modality in {Modality.IMAGE, Modality.VIDEO} or mt.startswith(
                    ("image/", "video/")
                ):
                    ts_iso = ov_f.occurred_at_iso or "?"
                    snippet = " ".join((ov_f.claim_text or ov_f.pointer_text).split())[:160]
                    overflow_tiles.append(
                        ContactSheetTile(
                            ref_index=idx_ov,
                            path=asset.path,
                            media_type=mt
                            or ("video/mp4" if asset.modality is Modality.VIDEO else "image/png"),
                            label=f"ov{idx_ov}",
                        )
                    )
                    overflow_legend.append(f"- ov{idx_ov}: [t={ts_iso}] {snippet}")
                    break
        if overflow_tiles:
            sheet_jpeg = render_contact_sheet_jpeg(
                overflow_tiles,
                cols=config.contact_sheet_cols,
                tile_size=config.contact_sheet_tile_px,
            )
            if sheet_jpeg is not None:
                tail_content = pass1_msgs[-1]["content"]
                if isinstance(tail_content, list):
                    legend_text = "\n".join(overflow_legend)
                    tail_content.append(
                        {
                            "type": "text",
                            "text": (
                                "OVERFLOW VISUAL CONTACT SHEET (lower-tier candidate media not "
                                "loaded at full resolution; inspect carefully if relevant):\n"
                                f"{legend_text}"
                            ),
                        }
                    )
                    tail_content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64.b64encode(sheet_jpeg).decode('ascii')}"
                            },
                        }
                    )
    raw1, u1 = call_llm(pass1_msgs, config.reasoning_effort)
    _collect_usage(usage_acc, u1)
    pass1_prompt_tokens = int(u1.get("prompt_tokens", 0))
    verifier_prompt_tokens = 0
    verifier_media_count = 0
    verifier_latency_ms = 0.0
    ans = raw1.strip()
    turns_used = 1
    audit_parts = _extract_user_parts(pass1_msgs)
    inspected_ids = [f.span_id for f in compiled.frames if f.media_atoms]
    seen_media_keys: set[str] = {
        (a.content_sha256 or a.blob_id) for f in compiled.frames for a in f.media_atoms
    }
    media_loaded = len(seen_media_keys) if seen_media_keys else compiled.total_media_items
    tool_trace = [f"smckp_pass1(frames={len(compiled.frames)},media={media_loaded})"]

    # Pass 2: De-noised Hippocampal Focal Spotlight Zoom on abstention.
    # Re-inspect ONLY the highest-relevance top-6 spans (+ +/-1 timeline neighbors with raw
    # assets for top-2 anchors) WITHOUT the noisy Pass-1 dump, deduplicated by SHA-256.
    if _is_abstention_text(ans) and config.max_turns > 1:
        ranked_frames = sorted(
            compiled.frames,
            key=lambda f: (-f.relevance_score, f.occurred_at_ns, f.span_id),
        )
        spot_by_id: dict[str, tuple[int, str, str, tuple[AssetRef, ...]]] = {}
        for f in ranked_frames[:6]:
            if f.span_id in spot_by_id:
                continue
            spot_assets = memory.inspect_raw(f.span_id)
            spot_by_id[f.span_id] = (
                f.occurred_at_ns,
                f.occurred_at_iso or "?",
                f.claim_text or f.pointer_text,
                spot_assets,
            )
        if config.enable_timeline:
            for anchor in ranked_frames[:2]:
                for rec in memory.scan_timeline(anchor_span_id=anchor.span_id, window=1):
                    if rec.id in spot_by_id:
                        continue
                    occ_dt = rec.occurred_at or rec.created_at
                    occ_ns = int(occ_dt.timestamp() * 1e9) if occ_dt is not None else 0
                    occ_iso = occ_dt.isoformat() if occ_dt is not None else "?"
                    spot_by_id[rec.id] = (occ_ns, occ_iso, rec.content, rec.assets)
        spotlight = sorted(
            ((sid, *vals) for sid, vals in spot_by_id.items()),
            key=lambda item: (item[1], item[0]),
        )
        spot_parts: list[dict[str, object]] = []
        seen_sha: set[str] = set()
        spot_media = 0
        spot_video = 0
        spot_max_media = min(8, config.max_media_items)
        spot_max_video = min(3, config.max_video_items)
        for sid, _ns, ts_iso, text_body, assets in spotlight:
            spot_parts.append(
                {"type": "text", "text": f"[FOCAL span={sid} | t={ts_iso}]\n{text_body}"}
            )
            for asset in assets:
                if spot_media >= spot_max_media:
                    break
                key = asset.sha256 or asset.id
                if key in seen_sha:
                    continue
                if asset.modality is Modality.VIDEO and spot_video >= spot_max_video:
                    continue
                part = _asset_to_part(
                    asset,
                    audio_as_data_url=(
                        config.audio_as_data_url or config.wire_dialect == "dashscope_qwen_omni"
                    ),
                )
                if part is None:
                    continue
                seen_sha.add(key)
                seen_media_keys.add(key)
                spot_parts.append(part)
                spot_media += 1
                if asset.modality is Modality.VIDEO:
                    spot_video += 1
                if sid not in inspected_ids:
                    inspected_ids.append(sid)
        if spot_parts:
            spot_sys = (
                GWCC_SMCKP_OMNI_BEST_EFFORT_PROMPT
                if config.answer_policy == "best_effort"
                else GWCC_FOCAL_SPOTLIGHT_PROMPT
            )
            tool_trace.append(f"focal_spotlight(spans={len(spotlight)},media={spot_media})")
            pass2_msgs: list[dict[str, object]] = [
                {"role": "system", "content": spot_sys},
                {
                    "role": "user",
                    "content": [
                        *spot_parts,
                        {"type": "text", "text": f"\nQuestion: {q_with_ref}"},
                    ],
                },
            ]
            raw2, u2 = call_llm(pass2_msgs, config.reasoning_effort)
            _collect_usage(usage_acc, u2)
            ans = raw2.strip()
            turns_used = 2
            media_loaded = len(seen_media_keys)
            audit_parts = spot_parts

    abstained = _is_abstention_text(ans)
    pre_cevg_answer = "I don't know based on the available memories." if abstained else ans
    pre_cevg_abstained = abstained
    cevg_verdict: str | None = None
    cevg_reason: str | None = None
    cevg_triggered = False
    dp_scores_dict: dict[str, object] | None = None
    dp_action: str | None = None
    meta = compiled.metacognitive_state
    fam_score = float(str(meta.get("cue_familiarity", 0.5)))
    low_conf = (
        float(str(meta.get("cue_familiarity", 1.0))) < 0.55
        or float(compiled.epistemic_margin) < 0.04
        or float(str(meta.get("contested_ratio", 0.0))) > 0.0
        or turns_used > 1
    )
    should_dp = (
        config.enable_dp_verifier
        and config.answer_policy == "strict"
        and not abstained
        and (config.dp_gate_mode == "always" or low_conf)
    )
    if should_dp:
        focal_parts, verifier_media_count = _build_dp_focal_parts(
            compiled, memory, config, candidate_answer=ans
        )
        dp_audit_parts = focal_parts if focal_parts else audit_parts
        t_ver0 = time.perf_counter()
        dp_scores, dp_tau, dp_reason, ver_usage = _run_dp_verifier(
            config,
            call_llm,
            question=q_with_ref,
            candidate_answer=ans,
            inspected_parts=dp_audit_parts,
            familiarity=fam_score,
            usage_acc=usage_acc,
            use_default_transport=use_default_transport,
        )
        verifier_latency_ms = round((time.perf_counter() - t_ver0) * 1000.0, 1)
        verifier_prompt_tokens = int(ver_usage.get("prompt_tokens", 0))
        effective_disq_veto = config.dp_disq_veto if config.dp_use_hard_veto else 1.01
        dp_action = (
            "reject"
            if dp_reason == "parse_fallback"
            else select_hysteresis_action(
                dp_tau,
                s_disq=dp_scores.disqualifying_conflict,
                scope_closed=dp_scores.scope_closure >= 0.5,
                lambda_low=config.dp_lambda_low,
                lambda_hat=config.dp_lambda_hat,
                disq_veto=effective_disq_veto,
            )
        )
        dp_scores_dict = {
            "familiarity": round(dp_scores.familiarity, 4),
            "recollection": round(dp_scores.recollection, 4),
            "disqualifying_conflict": round(dp_scores.disqualifying_conflict, 4),
            "scope_closure": round(dp_scores.scope_closure, 4),
            "tau": round(dp_tau, 4),
            "action": dp_action,
            "reason": dp_reason,
            "verifier_media_count": verifier_media_count,
            "verifier_latency_ms": verifier_latency_ms,
        }
        cevg_reason = dp_reason
        if dp_action == "reject":
            cevg_verdict = "MISSING"
            abstained = True
            ans = "I don't know based on the available memories."
        elif dp_action == "accept":
            cevg_verdict = "ENTAILED"
        else:
            cevg_verdict = "HYSTERESIS"
    should_cevg = (
        not config.enable_dp_verifier
        and config.enable_cevg
        and config.answer_policy == "strict"
        and not abstained
        and (config.cevg_mode == "always" or low_conf)
    )
    if should_cevg:
        cevg_triggered = True
        cevg_verdict, cevg_reason = _run_cevg(
            config,
            call_llm,
            question=q_with_ref,
            candidate_answer=ans,
            inspected_parts=audit_parts,
            usage_acc=usage_acc,
            use_default_transport=use_default_transport,
        )
        if cevg_verdict in {"MISSING", "CONTRADICTED"}:
            abstained = True
            ans = "I don't know based on the available memories."

    uniq_ids = tuple(sorted(set(inspected_ids)))
    diag_payload: dict[str, object] = {
        **compiled.metacognitive_state,
        "pre_cevg_answer": pre_cevg_answer,
        "pre_cevg_abstained": pre_cevg_abstained,
        "cevg_triggered": cevg_triggered,
        "dp_triggered": should_dp,
        "pass1_prompt_tokens": pass1_prompt_tokens,
        "verifier_prompt_tokens": verifier_prompt_tokens,
        "verifier_media_count": verifier_media_count,
        "verifier_latency_ms": verifier_latency_ms,
        "smckp_budget": dict(compiled.budget_diagnostics),
    }
    if dp_scores_dict is not None:
        diag_payload["dp_scores"] = dp_scores_dict
    return GWCCResult(
        answer="I don't know based on the available memories." if abstained else ans,
        abstained=abstained,
        regime="B_gwcc_omni",
        cited_span_ids=uniq_ids,
        inspected_span_ids=uniq_ids,
        turns_used=turns_used,
        raw_media_loaded=media_loaded,
        prompt_tokens=usage_acc["prompt_tokens"],
        completion_tokens=usage_acc["completion_tokens"],
        uncached_prompt_tokens=usage_acc["uncached_prompt_tokens"],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        cevg_verdict=cevg_verdict,
        cevg_reason=cevg_reason,
        tool_trace=tuple(tool_trace),
        diagnostics=diag_payload,
    )


def gwcc_ask(  # noqa: C901 - unified GWCC loop with SMCKP-first, fast-reject, and CEVG
    memory: Memory,
    question: str,
    *,
    config: GWCCConfig,
    reference_at: str | None = None,
    transport: TransportFn | None = None,
) -> GWCCResult:
    """Run Cost-Adaptive GWCC-ALC + optional CEVG over public `Memory` APIs."""
    t0 = time.perf_counter()
    use_default_transport = transport is None
    call_llm: TransportFn = (
        transport
        if transport is not None
        else (lambda msgs, eff: _default_openai_transport(config, msgs, eff))
    )
    q_with_ref = f"{question}\nReference time: {reference_at}" if reference_at else question
    if config.execution_mode == "smckp_first":
        return _execute_smckp_omni(
            memory,
            question,
            q_with_ref,
            config,
            call_llm,
            t0,
            use_default_transport=use_default_transport,
        )
    compiled = memory.compile_context(question, limit=config.turn0_candidates, max_tier="L2")
    frame_by_span = {f.span_id: f for f in compiled.frames}
    initial_hits = memory.search(question, limit=config.turn0_candidates).hits
    if (
        config.enable_metacognitive_fast_reject
        and config.answer_policy == "strict"
        and compiled.metacognitive_state.get("efe_action") == "abstain_fast"
        and not initial_hits
    ):
        return GWCCResult(
            answer="I don't know based on the available memories.",
            abstained=True,
            regime="B_gwcc_omni",
            turns_used=0,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            cevg_verdict="MISSING",
            cevg_reason="low_familiarity_fast_reject",
            diagnostics=dict(compiled.metacognitive_state),
        )
    has_media = any(bool(h.assets) for h in initial_hits)
    if not has_media:
        return _execute_regime_a(memory, q_with_ref, initial_hits, config, call_llm, t0)

    registry: dict[int, SearchHit] = dict(enumerate(initial_hits, start=1))
    next_ref_box = [len(registry) + 1]
    skeleton_lines = [
        _format_skeleton_line(idx, h, frame_by_span.get(h.id)) for idx, h in registry.items()
    ]
    turn0_parts: list[dict[str, object]] = [
        {
            "type": "text",
            "text": (
                f"QUESTION: {q_with_ref}\n\n"
                f"TOP-{len(skeleton_lines)} CANDIDATE SKELETONS:\n" + "\n".join(skeleton_lines)
            ),
        }
    ]
    if config.enable_contact_sheet:
        sheet = _build_contact_sheet_part(
            registry,
            list(registry.keys())[:16],
            cols=config.contact_sheet_cols,
            tile_px=config.contact_sheet_tile_px,
        )
        if sheet is not None:
            turn0_parts.append(
                {
                    "type": "text",
                    "text": "TURN-0 CONTACT SHEET (labeled by ref=N; call inspect_raw for full resolution):",
                }
            )
            turn0_parts.append(sheet)

    messages: list[dict[str, object]] = [
        {"role": "system", "content": GWCC_SYSTEM_PROMPT},
        {"role": "user", "content": turn0_parts},
    ]
    usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "uncached_prompt_tokens": 0}
    inspected_ids: set[str] = set()
    inspected_parts: list[dict[str, object]] = []
    counters = {"media": 0, "video": 0, "text": 0}
    tool_trace: list[str] = []
    nudged = False
    final_answer = ""
    turns_used = 0

    for turn in range(max(1, config.max_turns)):
        turns_used = turn + 1
        raw, delta = call_llm(messages, config.reasoning_effort)
        _collect_usage(usage_acc, delta)
        parsed = _parse_json_obj(raw)
        if parsed is not None and isinstance(parsed.get("tool"), str):
            tname = str(parsed["tool"]).strip()
            raw_args = parsed.get("args")
            targs: dict[str, object] = raw_args if isinstance(raw_args, dict) else {}
            tool_trace.append(f"{tname}({json.dumps(targs, ensure_ascii=False)[:80]})")
            obs = _handle_tool_call(
                tname,
                targs,
                memory=memory,
                registry=registry,
                next_ref_box=next_ref_box,
                inspected_ids=inspected_ids,
                inspected_parts=inspected_parts,
                counters=counters,
                config=config,
            )
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": obs})
            continue
        candidate = (
            str(parsed["final"]).strip()
            if (parsed is not None and "final" in parsed)
            else raw.strip()
        )
        # Mandatory Raw-Inspection Guard on Turn 0 when top candidates have uninspected media.
        if (
            config.enable_turn0_guard
            and not nudged
            and not inspected_ids
            and has_media
            and turn + 1 < config.max_turns
        ):
            nudged = True
            tool_trace.append("guard:nudge_inspect_raw")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": GWCC_TURN0_INSPECT_NUDGE})
            continue
        final_answer = candidate
        break

    if not final_answer:
        final_answer = _ABSTENTION_MARKER

    abstained = _is_abstention_text(final_answer)
    pre_cevg_answer = "I don't know based on the available memories." if abstained else final_answer
    pre_cevg_abstained = abstained
    cevg_verdict: str | None = None
    cevg_reason: str | None = None
    if config.enable_cevg and config.answer_policy == "strict" and not abstained:
        audit_parts: list[dict[str, object]] = (
            inspected_parts
            if inspected_parts
            else [
                {
                    "type": "text",
                    "text": "TURN-0 SKELETONS ONLY (no raw media inspected):\n"
                    + "\n".join(skeleton_lines),
                }
            ]
        )
        cevg_verdict, cevg_reason = _run_cevg(
            config,
            call_llm,
            question=q_with_ref,
            candidate_answer=final_answer,
            inspected_parts=audit_parts,
            usage_acc=usage_acc,
        )
        if cevg_verdict in {"MISSING", "CONTRADICTED"}:
            abstained = True
            final_answer = "I don't know based on the available memories."

    diag_out: dict[str, object] = {
        **compiled.metacognitive_state,
        "pre_cevg_answer": pre_cevg_answer,
        "pre_cevg_abstained": pre_cevg_abstained,
    }
    return GWCCResult(
        answer="I don't know based on the available memories." if abstained else final_answer,
        abstained=abstained,
        regime="B_gwcc_omni",
        cited_span_ids=tuple(sorted(inspected_ids)),
        inspected_span_ids=tuple(sorted(inspected_ids)),
        turns_used=turns_used,
        raw_media_loaded=counters["media"],
        prompt_tokens=usage_acc["prompt_tokens"],
        completion_tokens=usage_acc["completion_tokens"],
        uncached_prompt_tokens=usage_acc["uncached_prompt_tokens"],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        cevg_verdict=cevg_verdict,
        cevg_reason=cevg_reason,
        tool_trace=tuple(tool_trace),
        diagnostics=diag_out,
    )
