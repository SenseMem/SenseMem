"""Model adapters for SenseMem Live: fast local hash embedder and OpenAI-compatible VLM client."""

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
class FrameInsight:
    """Structured multimodal understanding of one camera frame."""

    scene_summary: str
    keywords: tuple[str, ...] = ()
    changed: bool = True


@dataclass(frozen=True, slots=True)
class MemoryExtraction:
    """Async post-turn semantic memory distillation."""

    memories: tuple[str, ...] = ()


class LiveModelProtocol(Protocol):
    """Minimal async multimodal model contract used by LiveMemoryEngine."""

    async def analyze_frame(self, jpeg: bytes, previous_summary: str) -> FrameInsight: ...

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
        latest_jpeg: bytes | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]: ...

    async def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str: ...

    async def close(self) -> None: ...


class FastLocalEmbedder:
    """Zero-network deterministic text embedder for sub-10ms local hot-path retrieval."""

    def __init__(self, dimension: int = 256) -> None:
        self._dimension = dimension

    @property
    def embedding_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.TEXT, Modality.IMAGE, Modality.AUDIO})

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
    """OpenAI-compatible multimodal chat + optional STT client."""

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

    async def analyze_frame(self, jpeg: bytes, previous_summary: str) -> FrameInsight:
        encoded = base64.b64encode(jpeg).decode("ascii")
        prompt = (
            "You are the visual perception front-end of a real-time audio/video memory agent. "
            "Inspect the camera frame and compare it with the previous observation.\n"
            f"Previous observation: {previous_summary or 'None'}\n"
            "Return strict JSON with keys:\n"
            '- "scene_summary": concise Chinese description (<= 60 chars) of key objects, actions, text, or location.\n'
            '- "keywords": array of up to 5 short search keywords.\n'
            '- "changed": boolean, true if a new object, action, or scene appeared compared to the previous observation.'
        )
        response = await self._client.chat.completions.create(
            model=self._chat_model,
            temperature=0.1,
            max_tokens=200,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                }
            ],
        )
        raw = response.choices[0].message.content or ""
        parsed = _extract_json_object(raw)
        summary = str(parsed.get("scene_summary") or "").strip() or raw.strip()[:80] or "摄像头画面"
        raw_kw = parsed.get("keywords")
        keywords = (
            tuple(str(item).strip() for item in raw_kw if str(item).strip())[:5]
            if isinstance(raw_kw, list)
            else ()
        )
        changed = bool(parsed.get("changed", True))
        return FrameInsight(
            scene_summary=summary,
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
            "Distill durable memories from this single audio/video interaction turn. "
            "Only extract concrete, grounded items; return an empty array if nothing worth remembering.\n"
            f"Visual scene: {visual_summary or 'None'}\n"
            f"User said: {user_text}\n"
            f"Assistant replied: {assistant_text}\n"
            "Return strict JSON:\n"
            '- "memories": array of 0-3 concise Chinese memories (objects, placements, facts, preferences, plans).'
        )
        response = await self._client.chat.completions.create(
            model=self._chat_model,
            temperature=0.1,
            max_tokens=220,
            messages=[{"role": "user", "content": prompt}],
        )
        parsed = _extract_json_object(response.choices[0].message.content or "")
        return MemoryExtraction(memories=_string_list(parsed.get("memories"), limit=3))

    async def stream_reply(
        self,
        *,
        user_text: str,
        latest_jpeg: bytes | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]:
        mem_block = "\n".join(f"- {item}" for item in recalled_memories) or "- (暂无相关记忆)"
        system_prompt = (
            "你是 SenseMem 实时音视频记忆助手。"
            "请用自然, 简洁, 口语化的中文回复(2-4 句话即可), 直接利用已召回的记忆, 不要凭空编造未观察到的细节。\n"
            f"[当前实时画面]\n{visual_summary or '未开启摄像头或暂无画面'}\n"
            f"[已召回的相关记忆]\n{mem_block}"
        )
        messages: list[dict[str, object]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-6:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        if latest_jpeg is not None:
            encoded = base64.b64encode(latest_jpeg).decode("ascii")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})
        stream = cast(
            "AsyncStream[ChatCompletionChunk]",
            await self._client.chat.completions.create(
                model=self._chat_model,
                temperature=0.5,
                max_tokens=280,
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

    async def analyze_frame(self, jpeg: bytes, previous_summary: str) -> FrameInsight:
        del previous_summary
        return FrameInsight(
            scene_summary=f"实时摄像头画面更新({len(jpeg) // 1024} KB JPEG)",
            keywords=("画面", "摄像头"),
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
        memories = (user_text.strip()[:80],) if user_text.strip() else ()
        return MemoryExtraction(memories=memories)

    async def stream_reply(
        self,
        *,
        user_text: str,
        latest_jpeg: bytes | None,
        visual_summary: str,
        recalled_memories: Sequence[str],
        history: Sequence[dict[str, str]],
    ) -> AsyncIterator[str]:
        del latest_jpeg, history
        parts = [f"我听到了「{user_text}」。"]
        if recalled_memories:
            parts.append(
                f"刚在开口瞬间为你召回了 {len(recalled_memories)} 条相关记忆, 最相关的是: {recalled_memories[0]}。"
            )
        else:
            parts.append("目前还没有命中历史记忆, 我已经把这条内容异步记下来了。")
        if visual_summary:
            parts.append(f"(当前画面: {visual_summary})")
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
