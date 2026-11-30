"""Model adapters for SenseMem Live: OpenAI-compatible video/omni VLM client and local test embedder."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import unicodedata
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from openai import AsyncOpenAI

if TYPE_CHECKING:
    from openai import AsyncStream
    from openai.types.chat import ChatCompletionChunk

from sensemem import EmbedTask, Modality, ModelInput

_WORD_RE = re.compile(r"\w+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+")


@dataclass(frozen=True, slots=True)
class ClipInsight:
    """Structured multimodal understanding of one continuous audio/video clip."""

    scene_summary: str
    action: str | None = None
    keywords: tuple[str, ...] = ()
    changed: bool = True


@dataclass(frozen=True, slots=True)
class MemoryExtraction:
    """Async post-turn memory distillation (empty when the turn is only chitchat or a question)."""

    memories: tuple[str, ...] = ()


class LiveModelProtocol(Protocol):
    """Minimal async multimodal model contract used by LiveMemoryEngine."""

    async def analyze_video_clip(
        self,
        video_bytes: bytes,
        media_type: str,
        previous_summary: str,
    ) -> ClipInsight: ...

    async def extract_memories(
        self,
        *,
        user_text: str,
        visual_summary: str,
        assistant_text: str,
    ) -> MemoryExtraction: ...

    def stream_reply(
        self,
        *,
        user_text: str,
        recent_video: tuple[bytes, str] | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        recalled_media: Sequence[tuple[str, bytes, str]],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]: ...

    async def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str: ...

    async def close(self) -> None: ...


class FastLocalEmbedder:
    """Zero-network deterministic embedder for offline testing without vLLM."""

    def __init__(self, dimension: int = 256) -> None:
        self._dimension = dimension

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO, Modality.VIDEO})

    @property
    def embedding_model(self) -> str:
        return "sensemem-live-local-hash"

    @property
    def embedding_space(self) -> str:
        return f"sensemem-live-local-hash:{self._dimension}:l2-v1"

    @property
    def embedding_dimension(self) -> int:
        return self._dimension

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        del task
        return tuple(self._embed_one(item.text) for item in inputs)

    def close(self) -> None:
        return None

    def _embed_one(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dimension
        tokens = _tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return tuple(vec)
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0:
            vec[0] = 1.0
            return tuple(vec)
        return tuple(v / norm for v in vec)


def _tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = _WORD_RE.findall(_CJK_RE.sub(" ", normalized))
    for run in _CJK_RE.findall(normalized):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
            tokens.extend(run[i] for i in range(len(run)))
    return tokens


class OpenAIOmniClient:
    """OpenAI-compatible multimodal video/chat + optional STT client."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        chat_model: str,
        stt_model: str = "",
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._chat_model = chat_model
        self._stt_model = stt_model

    async def analyze_video_clip(
        self,
        video_bytes: bytes,
        media_type: str,
        previous_summary: str,
    ) -> ClipInsight:
        prompt = (
            "You are the real-time continuous video observer of SenseMem. "
            "Watch this 3-second video clip carefully.\n"
            f"Previous recorded observation: {previous_summary or 'None'}\n"
            "Focus on CONCRETE ACTIONS, hand gestures, facial/head movements, held objects, "
            "or object placements rather than repeating static background details.\n"
            "Return strict JSON with keys:\n"
            '- "action": concise Chinese description of any concrete action/gesture/object interaction in this clip (e.g. "用户举起水杯喝了一口水", "用户对着镜头比了个耶", "用户把钥匙放进蓝盒"), or null if the person is just sitting still.\n'
            '- "scene_summary": concise Chinese event sentence (<= 50 chars). If an action happened, lead with the action; otherwise briefly state the visible scene.\n'
            '- "keywords": array of up to 4 short Chinese keywords (objects/actions only).\n'
            '- "changed": boolean. Set true ONLY if a new action, gesture, object, or meaningful scene change occurred compared to the previous observation; set false if the scene is essentially unchanged.'
        )
        encoded = base64.b64encode(video_bytes).decode("ascii")
        content: list[dict[str, object]] = [
            {"type": "text", "text": prompt},
            {
                "type": "video_url",
                "video_url": {"url": f"data:{media_type};base64,{encoded}"},
            },
        ]
        vision_messages: list[dict[str, object]] = [{"role": "user", "content": content}]
        try:
            response = await self._client.chat.completions.create(
                model=self._chat_model,
                temperature=0.1,
                max_tokens=220,
                messages=vision_messages,  # type: ignore[arg-type]
            )
        except Exception:
            # Fallback for OpenAI gateways that only accept image_url frames instead of video_url
            frames = _extract_fallback_jpegs(video_bytes, max_frames=4)
            if not frames:
                raise
            fallback_content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
            for frame in frames:
                fallback_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64.b64encode(frame).decode('ascii')}"
                        },
                    }
                )
            fallback_msgs: list[dict[str, object]] = [{"role": "user", "content": fallback_content}]
            response = await self._client.chat.completions.create(
                model=self._chat_model,
                temperature=0.1,
                max_tokens=220,
                messages=fallback_msgs,  # type: ignore[arg-type]
            )

        raw = response.choices[0].message.content or ""
        parsed = _extract_json_object(raw)
        raw_action = parsed.get("action")
        action = (
            str(raw_action).strip() if isinstance(raw_action, str) and raw_action.strip() else None
        )
        summary = (
            str(parsed.get("scene_summary") or "").strip()
            or action
            or raw.strip()[:60]
            or "实时视频片段"
        )
        raw_kw = parsed.get("keywords")
        keywords = (
            tuple(str(item).strip() for item in raw_kw if str(item).strip())[:4]
            if isinstance(raw_kw, list)
            else ()
        )
        changed = bool(parsed.get("changed", bool(action)))
        if action:
            changed = True
        return ClipInsight(
            scene_summary=summary,
            action=action,
            keywords=keywords,
            changed=changed,
        )

    async def extract_memories(
        self,
        *,
        user_text: str,
        visual_summary: str,
        assistant_text: str,
    ) -> MemoryExtraction:
        prompt = (
            "Decide whether this conversation turn contains DURABLE FACTS worth storing in long-term memory.\n"
            "STRICT RULES:\n"
            "- NEVER store greetings ('你好', '在吗'), questions ('我刚做了什么动作', '钥匙在哪'), "
            "or meta-statements ('用户声称自己做了小动作但未说明').\n"
            "- ONLY store concrete user facts, preferences, commitments, object locations, or verified events.\n"
            '- If the user is merely asking a question or greeting, return {"memories": []}.\n'
            f"Visual scene: {visual_summary or 'None'}\n"
            f"User said: {user_text}\n"
            f"Assistant replied: {assistant_text}\n"
            'Return strict JSON: {"memories": [...]}.'
        )
        response = await self._client.chat.completions.create(
            model=self._chat_model,
            temperature=0.0,
            max_tokens=180,
            messages=[{"role": "user", "content": prompt}],
        )
        parsed = _extract_json_object(response.choices[0].message.content or "")
        return MemoryExtraction(memories=_string_list(parsed.get("memories"), limit=2))

    async def stream_reply(
        self,
        *,
        user_text: str,
        recent_video: tuple[bytes, str] | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        recalled_media: Sequence[tuple[str, bytes, str]],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]:
        mem_block = "\n".join(f"- {item}" for item in recalled_memories) or "- (暂无相关历史记忆)"
        system_prompt = (
            "你是 SenseMem 实时音视频记忆助手。"
            "请用自然, 简洁, 口语化的中文回复(1-3 句话即可)。"
            "你会收到最近几秒的实时视频片段, 以及 SenseMem 从历史记忆库中召回的相关事件与原视频证据。"
            "请直接基于视频中观察到的真实动作/物体和召回的记忆准确回答, 不要编造未观察到的细节。\n"
            f"[最新视频事件摘要]\n{visual_summary or '未开启摄像头或暂无视频流'}\n"
            f"[SenseMem 召回记忆]\n{mem_block}"
        )
        messages: list[dict[str, object]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-6:]:
            messages.append({"role": turn["role"], "content": turn["content"]})

        user_parts: list[dict[str, object]] = [{"type": "text", "text": f"用户说: {user_text}"}]
        if recent_video is not None:
            v_bytes, v_mime = recent_video
            user_parts.append({"type": "text", "text": "[当前实时视频流(最近 3 秒)]"})
            user_parts.append(
                {
                    "type": "video_url",
                    "video_url": {
                        "url": f"data:{v_mime};base64,{base64.b64encode(v_bytes).decode('ascii')}"
                    },
                }
            )
        for label, media_bytes, media_type in recalled_media[:1]:
            user_parts.append({"type": "text", "text": f"[召回的历史原片证据: {label}]"})
            part_type = "video_url" if media_type.startswith("video/") else "image_url"
            user_parts.append(
                {
                    "type": part_type,
                    part_type: {
                        "url": f"data:{media_type};base64,{base64.b64encode(media_bytes).decode('ascii')}"
                    },
                }
            )

        if len(user_parts) > 1:
            messages.append({"role": "user", "content": user_parts})
        else:
            messages.append({"role": "user", "content": user_text})

        stream = cast(
            "AsyncStream[ChatCompletionChunk]",
            await self._client.chat.completions.create(
                model=self._chat_model,
                temperature=0.4,
                max_tokens=260,
                stream=True,
                messages=messages,  # type: ignore[arg-type]
            ),
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str:
        if not self._stt_model:
            return ""
        ext = "webm" if "webm" in mime_type else "wav"
        buf = io.BytesIO(audio_bytes)
        buf.name = f"speech.{ext}"
        result = await self._client.audio.transcriptions.create(
            model=self._stt_model,
            file=buf,
        )
        return (result.text or "").strip()

    async def close(self) -> None:
        await self._client.close()


class OfflineFallbackClient:
    """Zero-key local fallback so the UI and SenseMem recall loop work without an API key."""

    async def analyze_video_clip(
        self,
        video_bytes: bytes,
        media_type: str,
        previous_summary: str,
    ) -> ClipInsight:
        del media_type, previous_summary
        return ClipInsight(
            scene_summary=f"收到实时视频流切片({max(1, len(video_bytes) // 1024)} KB MP4)",
            keywords=("视频流", "实时画面"),
            changed=True,
        )

    async def extract_memories(
        self,
        *,
        user_text: str,
        visual_summary: str,
        assistant_text: str,
    ) -> MemoryExtraction:
        del visual_summary, assistant_text
        text = user_text.strip()
        if not text or _looks_like_question_or_greeting(text):
            return MemoryExtraction()
        return MemoryExtraction(memories=(text[:80],))

    async def stream_reply(
        self,
        *,
        user_text: str,
        recent_video: tuple[bytes, str] | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        recalled_media: Sequence[tuple[str, bytes, str]],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]:
        del recent_video, recalled_media, history
        parts = [f"我听到了「{user_text}」。"]
        if recalled_memories:
            parts.append(
                f"刚在开口瞬间为你召回了 {len(recalled_memories)} 条相关记忆, 最相关的是: {recalled_memories[0]}。"
            )
        else:
            parts.append("目前还没有命中相关历史记忆。")
        if visual_summary:
            parts.append(f"(当前视频流: {visual_summary})")
        parts.append(
            "提示: 当前为离线演示模式, 配置 SENSEMEM_GENERATION_API_KEY / OPENAI_API_KEY 后将接入多模态大模型。"
        )
        for segment in parts:
            yield segment

    async def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str:
        del audio_bytes, mime_type
        return ""

    async def close(self) -> None:
        return None


def _extract_fallback_jpegs(video_bytes: bytes, *, max_frames: int = 4) -> tuple[bytes, ...]:
    """Decode up to max_frames JPEG stills from an MP4/WebM clip when a provider rejects video_url."""
    try:
        import av
        from PIL import Image
    except ImportError:
        return ()
    frames: list[bytes] = []
    try:
        with av.open(io.BytesIO(video_bytes), "r") as container:
            if not container.streams.video:
                return ()
            decoded = [
                Image.fromarray(frame.to_ndarray(format="rgb24"))
                for frame in container.decode(video=0)
            ]
            if not decoded:
                return ()
            if len(decoded) <= max_frames:
                selected = decoded
            else:
                step = (len(decoded) - 1) / (max_frames - 1)
                selected = [decoded[round(i * step)] for i in range(max_frames)]
            for img in selected:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=78)
                frames.append(buf.getvalue())
    except Exception:
        return ()
    return tuple(frames)


def _looks_like_question_or_greeting(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) <= 4 and stripped in {
        "你好",
        "您好",
        "嗨",
        "哈喽",
        "在吗",
        "喂",
        "hello",
        "hi",
    }:
        return True
    if stripped.endswith(("?", "\uff1f")):
        return True
    return any(
        token in stripped
        for token in ("什么", "哪儿", "哪里", "怎么", "为什么", "多少", "几个", "记得吗", "是谁")
    )


def _extract_json_object(raw: str) -> dict[str, object]:
    text = raw.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        loaded: object = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _string_list(value: object, *, limit: int) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())[:limit]
