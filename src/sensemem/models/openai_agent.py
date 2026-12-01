"""A single multimodal agent step over the caller-owned synchronous OpenAI SDK."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal, cast

from sensemem._telemetry import mark_model_requests, nested_model_span
from sensemem._validation import nonempty_text, positive_int, strict_bool
from sensemem.agents import AgentStep, AgentTurn
from sensemem.content import AssetRef, Blob
from sensemem.exceptions import ModelError, ValidationError
from sensemem.models import _openai_media as media
from sensemem.models import _openai_output as output
from sensemem.models import _openai_telemetry as telemetry
from sensemem.models._openai_protocol import OpenAIClient, _provider_reason, require_capabilities
from sensemem.models.base import ModelInput, _modalities
from sensemem.prompts.agent import DEFAULT_AGENT_INSTRUCTIONS
from sensemem.tools import ToolCall, ToolDefinition, ToolResult
from sensemem.types import Modality

if TYPE_CHECKING:
    from openai import OpenAI
    from openai.types.chat import ChatCompletion


class OpenAIAgent(OpenAIClient):
    """Translate neutral agent steps to Chat Completions without executing any tool.

    The SDK client owns authentication, endpoints, timeouts and retries, and remains caller-owned.
    Declare the endpoint's modalities and output-limit parameter explicitly. Strict tool schemas
    are opt-in because arbitrary Pydantic schemas can include defaults unsupported by strict mode.
    """

    def __init__(
        self,
        client: OpenAI,
        *,
        model: str,
        system_prompt: str = DEFAULT_AGENT_INSTRUCTIONS,
        capabilities: frozenset[Modality] = frozenset({Modality.TEXT}),
        max_tokens: int | None = None,
        max_tokens_parameter: Literal[
            "max_tokens", "max_completion_tokens"
        ] = "max_completion_tokens",
        strict_tools: bool = False,
        audio_data_url: bool = False,
    ) -> None:
        super().__init__(client, owns_client=False)
        self.agent_model = nonempty_text(model, "agent model")
        self._system_prompt = nonempty_text(system_prompt, "agent system prompt")
        self._capabilities = _modalities(capabilities, "agent")
        if not self._capabilities:
            raise ValidationError("agent capabilities must not be empty")
        self._max_tokens = None if max_tokens is None else positive_int(max_tokens, "max_tokens")
        if max_tokens_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValidationError("invalid agent output-limit parameter")
        self._max_tokens_parameter = max_tokens_parameter
        self._strict_tools = strict_bool(strict_tools, "strict_tools")
        self._audio_data_url = strict_bool(audio_data_url, "audio_data_url")

    def step(
        self,
        input: ModelInput,
        *,
        tools: Sequence[ToolDefinition],
        history: Sequence[AgentTurn],
    ) -> AgentStep:
        require_capabilities("agent", input.modalities, self._capabilities)
        media._require_inline_size(input.assets)
        cache: dict[str, str] = {}
        content = [
            {"type": "text", "text": item}
            if isinstance(item, str)
            else media._generation_asset_part(item, cache, audio_data_url=self._audio_data_url)
            for item in input.ordered_content
        ]
        messages: list[dict[str, object]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": content},
        ]
        observed_modalities = set(input.modalities)
        for turn in history:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.document()["arguments"],
                                    ensure_ascii=False,
                                    allow_nan=False,
                                ),
                            },
                        }
                        for call in turn.step.calls
                    ],
                }
            )
            turn_parts, turn_modalities, stripped_calls = _tool_media_parts(
                turn.results,
                capabilities=self._capabilities,
                cache=cache,
                audio_data_url=self._audio_data_url,
            )
            messages.extend(
                {
                    "role": "tool",
                    "tool_call_id": result.call_id,
                    "content": json.dumps(
                        _tool_result_document_for_model(
                            result, strip_base64=result.call_id in stripped_calls
                        ),
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                }
                for result in turn.results
            )
            if turn_parts:
                messages.append({"role": "user", "content": turn_parts})
                observed_modalities.update(turn_modalities)
        request: dict[str, object] = {
            "model": self.agent_model,
            "messages": messages,
            "store": False,
        }
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": definition.name,
                        "description": definition.description,
                        "parameters": definition.document()["input_schema"],
                        "strict": self._strict_tools,
                    },
                }
                for definition in tools
            ]
            request["tool_choice"] = "auto"
        if self._max_tokens is not None:
            request[self._max_tokens_parameter] = self._max_tokens
        create = self._client("agent").chat.completions.create
        with nested_model_span(
            "sensemem.model.agent",
            attributes={
                "sensemem.span.kind": "model",
                "sensemem.stage": "agent",
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": self.agent_model,
            },
        ):
            mark_model_requests(1)
            try:
                response = cast("Callable[..., ChatCompletion]", create)(**request)
            except Exception as error:
                raise ModelError(
                    "agent request failed", reason=_provider_reason(error), stage="agent"
                ) from None
            telemetry._record_openai_usage(
                response,
                input_modalities=frozenset(observed_modalities),
                output_modalities=frozenset({Modality.TEXT}),
            )
            return self._response(response)

    @staticmethod
    def _response(response: ChatCompletion) -> AgentStep:
        finish_reason, content, tool_calls = output.single_choice(
            response,
            subject="agent",
            stage="agent",
            retryable=False,
            truncated_message="agent response was truncated",
        )
        if finish_reason == "tool_calls" and isinstance(tool_calls, list) and tool_calls:
            calls = []
            for call in tool_calls:
                if call.type != "function":
                    raise ModelError(
                        "agent response was invalid", reason="response_invalid", stage="agent"
                    )
                try:
                    arguments: object = json.loads(call.function.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be an object")
                    calls.append(ToolCall(call.id, call.function.name, arguments))
                except (ValueError, RecursionError):
                    raise ModelError(
                        "agent response was invalid", reason="response_invalid", stage="agent"
                    ) from None
            return AgentStep(calls=tuple(calls))
        if finish_reason == "stop" and not tool_calls and isinstance(content, str):
            try:
                return AgentStep(content=content)
            except ValueError:
                raise ModelError(
                    "agent response was invalid", reason="response_invalid", stage="agent"
                ) from None
        raise ModelError("agent response was invalid", reason="response_invalid", stage="agent")


def _blob_modality(media_type: str) -> Modality | None:
    if media_type.startswith("image/"):
        return Modality.IMAGE
    if media_type.startswith("audio/"):
        return Modality.AUDIO
    if media_type.startswith("video/"):
        return Modality.VIDEO
    return None


def _blob_generation_part(blob: Blob, *, audio_data_url: bool) -> dict[str, object] | None:
    modality = _blob_modality(blob.media_type)
    if modality is None:
        return None
    encoded = base64.b64encode(blob.data).decode("ascii")
    if modality is Modality.IMAGE:
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{blob.media_type};base64,{encoded}"},
        }
    if modality is Modality.VIDEO:
        return {
            "type": "video_url",
            "video_url": {"url": f"data:{blob.media_type};base64,{encoded}"},
        }
    return {
        "type": "input_audio",
        "input_audio": {
            "data": f"data:;base64,{encoded}" if audio_data_url else encoded,
            "format": media._audio_format(blob.name or "audio.wav", blob.media_type),
        },
    }


def _tool_result_document_for_model(result: ToolResult, *, strip_base64: bool) -> dict[str, object]:
    doc = result.document()
    if not strip_base64:
        return doc
    output_obj = doc.get("output")
    if not isinstance(output_obj, dict):
        return doc
    assets = output_obj.get("assets")
    if not isinstance(assets, list):
        return doc
    for entry in assets:
        if isinstance(entry, dict) and isinstance(entry.get("data_base64"), str):
            entry["data_base64"] = None
            entry["attached_natively"] = True
    return doc


def _encode_tool_media_item(
    item: AssetRef | Blob,
    *,
    capabilities: frozenset[Modality],
    cache: dict[str, str],
    audio_data_url: bool,
    remaining_visual: int,
    remaining_bytes: int,
) -> tuple[dict[str, object], Modality, int] | None:
    modality = item.modality if isinstance(item, AssetRef) else _blob_modality(item.media_type)
    if modality is None or modality not in capabilities:
        return None
    if modality in {Modality.IMAGE, Modality.VIDEO} and remaining_visual <= 0:
        return None
    raw_size = item.size_bytes if isinstance(item, AssetRef) else len(item.data)
    if raw_size is None:
        return None
    encoded_size = media._encoded_size(raw_size)
    if encoded_size > media._MAX_INLINE_MODEL_ITEM_BYTES or encoded_size > remaining_bytes:
        return None
    if isinstance(item, AssetRef):
        try:
            part = media._generation_asset_part(item, cache, audio_data_url=audio_data_url)
        except ModelError:
            return None
        return part, modality, encoded_size
    blob_part = _blob_generation_part(item, audio_data_url=audio_data_url)
    if blob_part is None:
        return None
    return blob_part, modality, encoded_size


def _tool_media_parts(
    results: Sequence[ToolResult],
    *,
    capabilities: frozenset[Modality],
    cache: dict[str, str],
    audio_data_url: bool,
    max_visual_frames: int = 16,
) -> tuple[list[dict[str, object]], frozenset[Modality], frozenset[str]]:
    parts: list[dict[str, object]] = []
    observed: set[Modality] = set()
    stripped_calls: set[str] = set()
    visual_count = 0
    total_bytes = 0
    for result in results:
        if not result.media:
            continue
        item_parts: list[dict[str, object]] = []
        item_labels: list[str] = []
        for item in result.media:
            encoded = _encode_tool_media_item(
                item,
                capabilities=capabilities,
                cache=cache,
                audio_data_url=audio_data_url,
                remaining_visual=max_visual_frames - visual_count,
                remaining_bytes=media._MAX_INLINE_MODEL_BYTES - total_bytes,
            )
            if encoded is None:
                continue
            part, modality, encoded_size = encoded
            item_parts.append(part)
            observed.add(modality)
            total_bytes += encoded_size
            if modality in {Modality.IMAGE, Modality.VIDEO}:
                visual_count += 1
            if item.name:
                item_labels.append(item.name)
            stripped_calls.add(result.call_id)
        if item_parts:
            suffix = f" ({', '.join(item_labels)})" if item_labels else ""
            parts.append(
                {
                    "type": "text",
                    "text": f"Tool {result.name} ({result.call_id}) media observation{suffix}:",
                }
            )
            parts.extend(item_parts)
    return parts, frozenset(observed), frozenset(stripped_calls)
