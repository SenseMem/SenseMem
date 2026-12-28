"""Drop-in serving adapters translating `CompiledContext` IR to Omni, Cascade & MCP surfaces.

Supports:
- OpenAI-compatible multimodal Chat Completions (`openai_strict`, `vllm_omni`, `sglang_omni`,
  `dashscope_qwen_omni`) with Two-Zone RadixAttention / vLLM-APC prefix-stable layout.
- Text-only ASR-LLM-TTS cascades preserving spatial, DoA, identity, affective, and transduced cues.
- Realtime full-duplex payload builders (`minicpm_o5`, `gemini_live`, `openai_realtime`).
- MCP 2025 multimodal tool result encoding (`text`, `image`, `audio`, `resource_link`,
  `structuredContent`).
"""

from __future__ import annotations

import base64
import hashlib
import mimetypes
from pathlib import Path
from typing import Literal, TypeAlias

from sensemem.kernel.context_ir import CompiledContext, ContextFrame, MediaAtom

WireDialect: TypeAlias = Literal[
    "openai_strict",
    "vllm_omni",
    "sglang_omni",
    "dashscope_qwen_omni",
]
RealtimeProtocol: TypeAlias = Literal["minicpm_o5", "gemini_live", "openai_realtime"]

_MAX_INLINE_ITEM_BYTES = 20 * 1024 * 1024
_MAX_INLINE_TOTAL_BYTES = 64 * 1024 * 1024
_MIN_NATIVE_VIDEO_DURATION_S = 1.5


def video_duration_seconds(path: Path) -> float | None:
    """Return video container or stream duration in seconds using PyAV, or None if unavailable."""
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / float(av.time_base)
            for stream in container.streams.video:
                if stream.duration is not None and stream.time_base is not None:
                    return float(stream.duration * stream.time_base)
    except Exception:
        return None
    return None


def encode_video_or_keyframe_part(
    path: Path,
    media_type: str,
    raw: bytes,
) -> dict[str, object]:
    """Encode a video as `video_url`, or degrade sub-second clips to a JPEG keyframe.

    Sub-1.5s clips (e.g., Apple Live Photo motion snippets) are rejected with HTTP 400 by
    omni APIs such as DashScope; degrading them to a high-res JPEG keyframe preserves visual
    evidence without aborting the turn.
    """
    duration = video_duration_seconds(path)
    if duration is not None and duration < _MIN_NATIVE_VIDEO_DURATION_S:
        from sensemem.builtin_plugins.contact_sheet import render_preview_jpeg

        jpeg = render_preview_jpeg(path, media_type or "video/mp4", max_dim=1024, quality=85)
        if jpeg is not None:
            return {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"
                },
            }
    return {
        "type": "video_url",
        "video_url": {"url": _data_url_from_bytes(raw, media_type, path)},
    }


def format_frame_header(
    frame: ContextFrame,
    *,
    include_ref: bool = True,
    include_spatial_affective: bool = True,
) -> str:
    """Format a compact canonical frame header preserving non-lossy metadata axes."""
    tags: list[str] = []
    if include_ref:
        tags.append(f"ref={frame.ref_index}")
    tags.append(f"span={frame.span_id}")
    tags.append(f"tier={frame.fidelity_tier}")
    if frame.occurred_at_iso:
        tags.append(f"time={frame.occurred_at_iso}")
    if include_spatial_affective:
        if frame.spatial_doa is not None:
            sp = frame.spatial_doa
            if sp.place_id:
                tags.append(f"place={sp.place_id}")
            if sp.azimuth_deg is not None:
                tags.append(f"doa_az={sp.azimuth_deg:.1f}deg")
            if sp.in_fov is not None:
                tags.append(f"in_fov={sp.in_fov}")
        if frame.identities:
            who = ",".join(i.display_name or i.entity_id for i in frame.identities)
            tags.append(f"who={who}")
        if frame.affective_arcs:
            aff = ",".join(
                f"{a.label}(v={a.valence:+.2f},a={a.arousal:.2f})" for a in frame.affective_arcs
            )
            tags.append(f"affect={aff}")
    return "[" + " | ".join(tags) + "]"


def _read_bounded_bytes(path: Path, remaining_budget: int) -> bytes | None:
    if not path.is_file():
        return None
    size = path.stat().st_size
    if size <= 0 or size > _MAX_INLINE_ITEM_BYTES or size > remaining_budget:
        return None
    return path.read_bytes()


def _data_url_from_bytes(data: bytes, media_type: str, path: Path) -> str:
    mt = media_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mt};base64,{base64.b64encode(data).decode('ascii')}"


def audio_format_from_mime(media_type: str, path_str: str) -> str:
    sub = media_type.split("/", 1)[1].split(";", 1)[0].strip().lower() if "/" in media_type else ""
    if sub in {"mpeg", "mp3"}:
        return "mp3"
    if sub in {"wav", "x-wav", "wave"}:
        return "wav"
    ext = Path(path_str).suffix.lstrip(".").lower()
    return "mp3" if ext == "mp3" else "wav"


def _media_uuid(atom: MediaAtom, data: bytes) -> str:
    if atom.content_sha256:
        return atom.content_sha256[:24]
    return hashlib.sha256(data).hexdigest()[:24]


def _encode_atom_part(  # noqa: C901 - handles preview and 4 OpenAI-compatible wire dialects
    atom: MediaAtom,
    compiled: CompiledContext,
    *,
    dialect: WireDialect,
    remaining_bytes: list[int],
    uuids: list[str] | None = None,
) -> dict[str, object] | None:
    # Honor TIER_PREVIEW strictly: never leak full raw media when preview isn't materialized.
    if atom.is_preview:
        if atom.preview_bytes_path:
            preview_path = Path(atom.preview_bytes_path)
            preview_bytes = _read_bounded_bytes(preview_path, remaining_bytes[0])
            if preview_bytes is not None and compiled.consumer.accepts("image/jpeg"):
                remaining_bytes[0] -= len(preview_bytes)
                if uuids is not None:
                    uuids.append(_media_uuid(atom, preview_bytes))
                return {
                    "type": "image_url",
                    "image_url": {
                        "url": _data_url_from_bytes(preview_bytes, "image/jpeg", preview_path)
                    },
                }
        return None
    if not atom.path:
        return None
    if not compiled.consumer.accepts(atom.media_type):
        # Non-native media should have been materialized into transduced_text / preview.
        return None
    p = Path(atom.path)
    raw = _read_bounded_bytes(p, remaining_bytes[0])
    if raw is None:
        return None
    mod = atom.modality.lower()
    if mod == "image":
        remaining_bytes[0] -= len(raw)
        if uuids is not None:
            uuids.append(_media_uuid(atom, raw))
        return {
            "type": "image_url",
            "image_url": {"url": _data_url_from_bytes(raw, atom.media_type, p)},
        }
    if mod == "video":
        remaining_bytes[0] -= len(raw)
        if uuids is not None:
            uuids.append(_media_uuid(atom, raw))
        return encode_video_or_keyframe_part(p, atom.media_type, raw)
    if mod == "audio":
        remaining_bytes[0] -= len(raw)
        if uuids is not None:
            uuids.append(_media_uuid(atom, raw))
        fmt = audio_format_from_mime(atom.media_type, atom.path)
        if dialect == "sglang_omni":
            return {
                "type": "audio_url",
                "audio_url": {"url": _data_url_from_bytes(raw, atom.media_type, p)},
            }
        if dialect == "dashscope_qwen_omni":
            return {
                "type": "input_audio",
                "input_audio": {
                    "data": _data_url_from_bytes(raw, atom.media_type, p),
                    "format": fmt,
                },
            }
        # openai_strict and vllm_omni expect raw base64 without data-URI header.
        return {
            "type": "input_audio",
            "input_audio": {
                "data": base64.b64encode(raw).decode("ascii"),
                "format": fmt,
            },
        }
    return None


def _render_frame_parts(
    frame: ContextFrame,
    compiled: CompiledContext,
    *,
    dialect: WireDialect,
    include_ref: bool,
    include_spatial_affective_header: bool,
    remaining_bytes: list[int],
    uuids: list[str] | None = None,
) -> list[dict[str, object]]:
    parts: list[dict[str, object]] = []
    header = format_frame_header(
        frame,
        include_ref=include_ref,
        include_spatial_affective=include_spatial_affective_header,
    )
    body = frame.claim_text or frame.pointer_text
    if any(a.transduced_text for a in frame.media_atoms) and "[transduced]" not in body:
        tr = " | ".join(
            dict.fromkeys(a.transduced_text for a in frame.media_atoms if a.transduced_text)
        )
        body = f"{body}\n[transduced]: {tr}".strip()
    parts.append({"type": "text", "text": f"{header}\n{body}".strip()})
    for atom in frame.media_atoms:
        part = _encode_atom_part(
            atom, compiled, dialect=dialect, remaining_bytes=remaining_bytes, uuids=uuids
        )
        if part is not None:
            parts.append(part)
    return parts


def compile_to_openai_messages(
    compiled: CompiledContext,
    *,
    question: str,
    system_prompt: str = (
        "You are an accurate omnimodal memory assistant. Ground every answer strictly in the "
        "provided evidence frames. If the evidence does not clearly support an answer, say "
        '"I don\'t know based on the available memories."'
    ),
    dialect: WireDialect = "openai_strict",
    include_spatial_affective_header: bool = True,
    two_zone_prefix: bool = True,
    audio_as_data_url: bool | None = None,
) -> list[dict[str, object]]:
    """Render `CompiledContext` into RadixAttention/APC-friendly OpenAI/SGLang-Omni/vLLM-Omni messages."""
    eff_dialect: WireDialect = (
        "dashscope_qwen_omni"
        if (audio_as_data_url is True and dialect == "openai_strict")
        else dialect
    )
    remaining_bytes = [_MAX_INLINE_TOTAL_BYTES]
    if not two_zone_prefix:
        parts: list[dict[str, object]] = []
        for frame in compiled.frames:
            parts.extend(
                _render_frame_parts(
                    frame,
                    compiled,
                    dialect=eff_dialect,
                    include_ref=True,
                    include_spatial_affective_header=include_spatial_affective_header,
                    remaining_bytes=remaining_bytes,
                )
            )
        parts.append({"type": "text", "text": f"\nQuestion: {question}"})
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": parts},
        ]

    # Two-Zone RadixAttention / vLLM-APC Layout:
    # Zone 1 omits volatile query-specific `ref=N` so identical chronological media prefixes hit KV cache.
    z1_parts: list[dict[str, object]] = []
    z2_parts: list[dict[str, object]] = []
    for frame in compiled.frames:
        is_z1 = frame.zone == "prefix_stable"
        target_list = z1_parts if is_z1 else z2_parts
        target_list.extend(
            _render_frame_parts(
                frame,
                compiled,
                dialect=eff_dialect,
                include_ref=not is_z1,
                include_spatial_affective_header=include_spatial_affective_header,
                remaining_bytes=remaining_bytes,
            )
        )
    # Keep Zone 1 chronologically first (without volatile `ref=N`) followed by Zone 2 and
    # the question inside a single user message so RadixAttention/APC prefixes stay stable
    # without emitting consecutive user turns that break strict chat templates.
    content_parts: list[dict[str, object]] = [
        *z1_parts,
        *z2_parts,
        {"type": "text", "text": f"\nQuestion: {question}"},
    ]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content_parts},
    ]


def extract_multimodal_uuids(compiled: CompiledContext) -> tuple[str, ...]:
    """Return deterministic SHA-256-derived media UUIDs for vLLM-Omni APC caching."""
    uuids: list[str] = []
    for frame in compiled.frames:
        for atom in frame.media_atoms:
            if atom.content_sha256:
                uuids.append(atom.content_sha256[:24])
            elif atom.blob_id:
                uuids.append(hashlib.sha256(atom.blob_id.encode("utf-8")).hexdigest()[:24])
    return tuple(dict.fromkeys(uuids))


def compile_to_cascade_prompt(compiled: CompiledContext) -> str:
    """Render `CompiledContext` for text-only ASR-LLM-TTS cascades preserving metadata axes."""
    lines: list[str] = []
    for frame in compiled.frames:
        header = format_frame_header(frame)
        body = frame.claim_text or frame.pointer_text
        if frame.media_atoms:
            tr_texts = [a.transduced_text for a in frame.media_atoms if a.transduced_text]
            media_note = ", ".join(
                f"{a.modality}:{a.media_type}(loss={a.route_loss_rank})" for a in frame.media_atoms
            )
            if tr_texts and "[transduced]" not in body:
                body = f"{body}\n[transduced]: {' | '.join(dict.fromkeys(tr_texts))}".strip()
            lines.append(f"{header} [{media_note}]\n{body}")
        else:
            lines.append(f"{header}\n{body}")
    return "\n\n".join(lines)


def compile_to_realtime_payload(
    compiled: CompiledContext,
    *,
    protocol: RealtimeProtocol = "minicpm_o5",
) -> dict[str, object]:
    """Render `CompiledContext` into a realtime full-duplex context-injection payload."""
    cascade_text = compile_to_cascade_prompt(compiled)
    if protocol == "gemini_live":
        parts: list[dict[str, object]] = []
        remaining = [_MAX_INLINE_TOTAL_BYTES]
        for frame in compiled.frames:
            parts.append(
                {
                    "text": f"{format_frame_header(frame)}\n{frame.claim_text or frame.pointer_text}".strip()
                }
            )
            for atom in frame.media_atoms:
                if not atom.path or not compiled.consumer.accepts(atom.media_type):
                    continue
                raw = _read_bounded_bytes(Path(atom.path), remaining[0])
                if raw is None:
                    continue
                remaining[0] -= len(raw)
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": atom.media_type,
                            "data": base64.b64encode(raw).decode("ascii"),
                        }
                    }
                )
        return {
            "client_content": {
                "turns": [{"role": "user", "parts": parts}],
                "turn_complete": False,
            }
        }
    if protocol == "openai_realtime":
        return {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": cascade_text}],
            },
        }
    # Default: MiniCPM-o-5.5 standalone memory event payload.
    return {
        "type": "input.standalone_event",
        "event": {
            "kind": "memory_context",
            "text": cascade_text,
            "stopped_at_tier": compiled.stopped_at_tier,
            "epistemic_margin": compiled.epistemic_margin,
        },
    }


def compile_to_mcp_result(
    compiled: CompiledContext,
    *,
    inline_media_max_bytes: int = 2_000_000,
) -> dict[str, object]:
    """Render `CompiledContext` into MCP 2025 multimodal `CallToolResult` shape."""
    content: list[dict[str, object]] = []
    remaining = [_MAX_INLINE_TOTAL_BYTES]
    for frame in compiled.frames:
        header = format_frame_header(frame)
        body = frame.claim_text or frame.pointer_text
        content.append({"type": "text", "text": f"{header}\n{body}".strip()})
        for atom in frame.media_atoms:
            mod = atom.modality.lower()
            can_inline = (
                atom.path is not None
                and compiled.consumer.accepts(atom.media_type)
                and atom.size_bytes <= inline_media_max_bytes
            )
            if can_inline and atom.path is not None and mod in {"image", "audio"}:
                raw = _read_bounded_bytes(
                    Path(atom.path), min(remaining[0], inline_media_max_bytes)
                )
                if raw is not None:
                    remaining[0] -= len(raw)
                    content.append(
                        {
                            "type": mod,
                            "data": base64.b64encode(raw).decode("ascii"),
                            "mimeType": atom.media_type,
                        }
                    )
                    continue
            content.append(
                {
                    "type": "resource_link",
                    "uri": f"sensemem://spans/{frame.span_id}/blobs/{atom.blob_id}",
                    "name": f"{frame.span_id}:{atom.blob_id}",
                    "mimeType": atom.media_type,
                }
            )
    return {
        "content": content,
        "structuredContent": {
            "query": compiled.query,
            "stopped_at_tier": compiled.stopped_at_tier,
            "epistemic_margin": compiled.epistemic_margin,
            "total_estimated_tokens": compiled.total_estimated_tokens,
            "total_media_items": compiled.total_media_items,
            "native_media_ratio": compiled.native_media_ratio,
            "average_loss_rank": compiled.average_loss_rank,
            "budget_diagnostics": compiled.budget_diagnostics,
            "metacognitive_state": compiled.metacognitive_state,
            "frame_count": len(compiled.frames),
        },
    }
