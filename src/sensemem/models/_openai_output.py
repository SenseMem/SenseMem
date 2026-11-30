"""Validate provider outputs and translate them into SenseMem values.

These parsers read no storage and call no model. Provider bodies never become public
error details; malformed structures, refusals and truncation retain distinct failures.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal, cast

from opentelemetry import trace

from sensemem._telemetry import GEN_AI_FINISH_REASONS
from sensemem.events import EventSegment
from sensemem.evidence import evidence_aliases
from sensemem.evidence_ops import EVIDENCE_OPERATION_TOOL_NAME
from sensemem.exceptions import ModelError, ModelOutputTruncatedError, ValidationError
from sensemem.models._answer_output import parse_answer_draft, render_answer_draft
from sensemem.models._openai_telemetry import EvidenceOperationRejection, _member
from sensemem.perception import SpeakerName, VisualDescription
from sensemem.prompts import generation as prompts
from sensemem.records import AnswerResult, SearchHit
from sensemem.types import AbstentionReason, AnswerPolicy

TRUNCATED_ANSWER_ERROR = (
    "generation stopped at the output token limit; raise generation_max_tokens or lower the "
    "answer limit"
)


class _InvalidStructuredResponse(ModelError):
    """A successful provider response whose structured payload can be retried once."""

    _cleanup_failed = False


def invalid_json_response(subject: str, stage: str, detail: str = "") -> _InvalidStructuredResponse:
    return _InvalidStructuredResponse(
        f"{subject} response was invalid{detail}",
        reason="response_invalid",
        stage=stage,
    )


def model_refused(subject: str, stage: str) -> ModelError:
    return ModelError(f"{subject} was refused by the model", reason="model_refused", stage=stage)


def record_finish_reason(finish_reason: object) -> None:
    """Record the provider stop reason so truncation is countable instead of inferred."""
    if isinstance(finish_reason, str) and finish_reason:
        trace.get_current_span().set_attribute(GEN_AI_FINISH_REASONS, (finish_reason,))


def invalid_response(subject: str, stage: str, *, retryable: bool) -> ModelError:
    if retryable:
        return invalid_json_response(subject, stage)
    return ModelError(f"{subject} response was invalid", reason="response_invalid", stage=stage)


def _single_choice(
    response: object, *, invalid_error: ModelError
) -> tuple[object, object, object, object]:
    """Extract the single index-0 choice fields once at the untrusted provider boundary."""
    choices = _member(response, "choices")
    if not isinstance(choices, list) or len(choices) != 1 or _member(choices[0], "index") != 0:
        raise invalid_error
    choice = choices[0]
    finish_reason = _member(choice, "finish_reason")
    message = _member(choice, "message")
    return (
        finish_reason,
        _member(message, "refusal"),
        _member(message, "content"),
        _member(message, "tool_calls"),
    )


def single_choice(
    response: object,
    *,
    subject: str,
    stage: str,
    retryable: bool = False,
    truncated_message: str | None = None,
) -> tuple[object, object, object]:
    """Validate single-choice envelope, record finish reason, and map refusal/truncation."""
    finish_reason, refusal, content, tool_calls = _single_choice(
        response, invalid_error=invalid_response(subject, stage, retryable=retryable)
    )
    record_finish_reason(finish_reason)
    if refusal or finish_reason == "content_filter":
        raise model_refused(subject, stage)
    if finish_reason == "length":
        raise ModelOutputTruncatedError(
            truncated_message
            or f"{subject} stopped at the output token limit; raise generation_max_tokens",
            stage=stage,
        )
    return finish_reason, content, tool_calls


def _json_completion_text(response: object, *, subject: str, stage: str) -> str:
    """Return the single JSON-object completion's text, or fail the way its caller reports."""
    finish_reason, content, _tool_calls = single_choice(
        response, subject=subject, stage=stage, retryable=True
    )
    if finish_reason != "stop" or not isinstance(content, str) or not content.strip():
        raise invalid_json_response(subject, stage)
    return content.strip()


def answer_text(response: object) -> str:
    finish_reason, answer, _tool_calls = single_choice(
        response,
        subject="generation",
        stage="generate",
        retryable=False,
        truncated_message=TRUNCATED_ANSWER_ERROR,
    )
    if finish_reason != "stop" or not isinstance(answer, str) or not answer.strip():
        raise invalid_response("generation", "generate", retryable=False)
    return answer.strip()


def _evidence_operation_response(  # noqa: C901 - preserve ordered native protocol admission
    response: object,
    *,
    tools_allowed: bool,
    hits: Sequence[SearchHit],
) -> tuple[str | None, str | None, EvidenceOperationRejection | None]:
    """Admit ordinary text or return native arguments with the first protocol rejection."""
    reason, content, calls = single_choice(
        response,
        subject="generation",
        stage="generate",
        retryable=False,
        truncated_message=TRUNCATED_ANSWER_ERROR,
    )
    if not calls:
        if reason != "stop" or not isinstance(content, str) or not content.strip():
            raise invalid_response("generation", "generate", retryable=False)
        answer = content.strip()
        if tools_allowed:
            labels = "|".join(re.escape(label) for label in evidence_aliases(hits).values())
            item = rf"(?:{labels}|\"(?:{labels})\"|'(?:{labels})')"
            alias_list = re.fullmatch(
                rf"\s*(?:\[\s*)?{item}(?:[\s,;\uff0c\uff1b\u3001]+{item})*\s*(?:\])?\s*",
                answer,
            )
            _require_no_evidence_operation_text(answer)
            if alias_list:
                raise ModelError(
                    "generation response contained unaccepted protocol text",
                    reason="response_invalid",
                    stage="generate",
                )
        return answer, None, None
    function = (
        _member(calls[0], "function")
        if isinstance(calls, list | tuple) and len(calls) == 1
        else None
    )
    arguments = _member(function, "arguments")
    rejection: EvidenceOperationRejection | None = None
    if reason != "tool_calls":
        rejection = "protocol_finish"
    elif not tools_allowed or not isinstance(calls, list | tuple):
        rejection = "protocol_type"
    elif len(calls) != 1:
        rejection = "protocol_count"
    elif _member(calls[0], "type") != "function":
        rejection = "protocol_type"
    elif _member(function, "name") != EVIDENCE_OPERATION_TOOL_NAME:
        rejection = "protocol_name"
    elif not isinstance(arguments, str):
        rejection = "protocol_arguments"
    return None, arguments if isinstance(arguments, str) else None, rejection


def _require_no_evidence_operation_text(answer: str) -> None:
    if re.search(
        r"<(tool_calls|function_calls)>\s*<invoke\s+name=([\"'])"
        r"(?:functions\.)?submit_evidence_operation\2\s*>"
        r".*?</invoke>\s*</\1>",
        answer,
        re.DOTALL,
    ):
        raise ModelError(
            "generation response contained unaccepted protocol text",
            reason="response_invalid",
            stage="generate",
        )


def evidence_operation_recovery_answer(response: object) -> str:
    """Accept recovery text only, rejecting protocol imitations before native calls."""
    finish_reason, content, tool_calls = single_choice(
        response,
        subject="generation",
        stage="generate",
        retryable=False,
        truncated_message=TRUNCATED_ANSWER_ERROR,
    )
    invalid = invalid_response("generation", "generate", retryable=False)
    if finish_reason != "stop" or not isinstance(content, str) or not content.strip():
        raise invalid
    answer = content.strip()
    _require_no_evidence_operation_text(answer)
    if tool_calls:
        raise invalid
    return answer


def event_segments(content: str, count: int) -> tuple[EventSegment, ...]:
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, RecursionError):
        raise invalid_json_response("event segmentation", "segment_events") from None
    if not isinstance(payload, dict) or set(payload) != {"events"}:
        raise invalid_json_response("event segmentation", "segment_events")
    events = payload["events"]
    if not isinstance(events, list) or len(events) > count:
        raise invalid_json_response("event segmentation", "segment_events")
    result = []
    previous = 0
    for event in events:
        if not isinstance(event, dict) or set(event) != {"end_chunk", "summary", "complete"}:
            raise invalid_json_response("event segmentation", "segment_events")
        try:
            segment = EventSegment(
                end_chunk=event["end_chunk"],
                summary=event["summary"],
                complete=event["complete"],
            )
        except ValidationError:
            raise invalid_json_response("event segmentation", "segment_events") from None
        if not previous < segment.end_chunk <= count or (
            not segment.complete and (event is not events[-1] or segment.end_chunk != count)
        ):
            raise invalid_json_response("event segmentation", "segment_events")
        result.append(segment)
        previous = segment.end_chunk
    return tuple(result)


def vision_captions(content: str, count: int) -> tuple[str, ...]:
    """Accept only one non-empty caption per visual, in order, and nothing else."""
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, RecursionError):
        raise invalid_json_response("vision description", "describe") from None
    if not isinstance(payload, dict):
        raise invalid_json_response("vision description", "describe")
    values = payload.get("descriptions")
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(not isinstance(value, str) or not value.strip() for value in values)
    ):
        raise invalid_json_response("vision description", "describe")
    return tuple(_caption_lines(cast(str, value)) for value in values)


def _caption_lines(caption: str) -> str:
    """Keep the caption's labelled lines and nothing that could split it into two sections.

    A caption crosses a memory's text document, whose sections are separated by a blank line and
    introduced by a marker line. A single newline inside the caption is therefore free -- and is
    what carries the labelled structure -- while a blank line inside it would end the section and
    leave the rest of the caption unlabelled, so blank lines are dropped rather than preserved.
    Whitespace inside a line is collapsed for the same reason it always was: it is index terms.
    """
    lines = (" ".join(line.split()) for line in caption.splitlines())
    return "\n".join(line for line in lines if line)


def _visual_description(value: str) -> VisualDescription:
    """Decode this provider recipe's labelled wire output into explicit proposals."""
    visible, facts, names = [], [], []
    for line in value.splitlines():
        if not line.startswith("Fact:"):
            visible.append(line)
            continue
        fact = line.removeprefix("Fact:").strip()
        if not fact:
            continue
        facts.append(fact)
        match = re.fullmatch(
            r"speakers?[ _-]?(?P<index>\d{1,3})\s+is\s+called\s+"
            r"(?P<name>[^\s.;,]+(?: [^\s.;,]+){0,3})\s*[.;]?",
            fact,
            re.IGNORECASE,
        )
        if match is not None and int(match["index"]) > 0:
            names.append(SpeakerName(f"speaker_{int(match['index'])}", match["name"]))
    return VisualDescription("\n".join(visible), tuple(facts), tuple(names))


def _parse_media_requests(content: str, available: int, limit: int) -> tuple[int, ...]:
    payload = json.loads(content)
    if not isinstance(payload, dict) or set(payload) != {"requests"}:
        raise ValueError("invalid media diagnosis envelope")
    requests = payload["requests"]
    if not isinstance(requests, list) or len(requests) > limit:
        raise ValueError("media diagnosis exceeds its request bound")
    indices: list[int] = []
    for item in requests:
        if not isinstance(item, dict) or set(item) != {"media_index", "reason"}:
            raise ValueError("invalid media request")
        index = item["media_index"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < available
            or index in indices
        ):
            raise ValueError("media request index must be unique and in range")
        if item["reason"] not in {"detail_missing", "conflicting_evidence"}:
            raise ValueError("media request needs an allowed gap reason")
        indices.append(index)
    return tuple(indices)


def _embedding_vectors(
    response: object,
    count: int,
    dimension: int,
) -> tuple[tuple[float, ...], ...]:
    data = getattr(response, "data", None)
    if not isinstance(data, list) or len(data) != count:
        raise ModelError("embedding response was invalid", reason="response_invalid", stage="embed")
    ordered: dict[int, tuple[float, ...]] = {}
    for item in data:
        index = getattr(item, "index", None)
        values = getattr(item, "embedding", None)
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index >= count
            or index in ordered
            or not isinstance(values, list)
            or any(
                isinstance(value, bool) or not isinstance(value, int | float) for value in values
            )
        ):
            raise ModelError(
                "embedding response was invalid", reason="response_invalid", stage="embed"
            )
        ordered[index] = _embedding_vector(values, dimension)
    return tuple(ordered[index] for index in range(count))


def _embedding_vector(values: Sequence[float], dimension: int) -> tuple[float, ...]:
    if len(values) != dimension:
        # Name both widths: a declared dimension copied from another model's configuration fails
        # every write, and "invalid" alone sent an operator hunting through the server instead.
        raise ModelError(
            "embedding response was invalid: the model returned "
            f"{len(values)} values but the configured dimension is {dimension}",
            reason="response_invalid",
            stage="embed",
        )
    vector = tuple(values)
    if any(not math.isfinite(value) for value in vector):
        raise ModelError("embedding response was invalid", reason="response_invalid", stage="embed")
    return vector


def _finish_answer(
    answer: str,
    retrieved: Sequence[SearchHit],
    grounded: tuple[SearchHit, ...],
    *,
    answer_policy: AnswerPolicy,
    answer_format: Literal["text", "structured"],
    source_metadata_key: str,
) -> AnswerResult:
    """Render admitted output with the same grounding and abstention policy for every caller."""
    forced = _forced_abstention(answer_policy, retrieved, grounded)
    if answer_format == "text":
        return _answer_result(answer, grounded, answer_policy=answer_policy, forced=forced)
    draft = parse_answer_draft(answer)
    result = render_answer_draft(draft, grounded, source_metadata_key=source_metadata_key)
    if draft.kind == "text":
        result = _answer_result(
            result.answer,
            result.hits,
            answer_policy=answer_policy,
            forced=result.abstention_reason or forced,
        )
    reason = result.abstention_reason or forced
    return replace(
        result,
        answer=prompts.UNKNOWN_ANSWER
        if reason is not None and answer_policy == "strict"
        else result.answer,
        abstained=reason is not None,
        abstention_reason=reason,
    )


def _answer_result(
    answer: str,
    hits: tuple[SearchHit, ...],
    *,
    answer_policy: AnswerPolicy = "strict",
    forced: AbstentionReason | None = None,
) -> AnswerResult:
    reason = _abstention_reason(answer) or forced
    if answer_policy == "best_effort":
        # Here the marker is a confidence flag above a real answer, so it is cut out of the prose
        # rather than replacing it. A model that emitted the marker alone declined anyway, and the
        # refusal sentence is all that is left to report.
        committed = _without_marker(answer)
        return AnswerResult(
            answer=committed or prompts.UNKNOWN_ANSWER,
            hits=hits,
            abstained=reason is not None,
            abstention_reason=reason,
        )
    return AnswerResult(
        # The marker is an instrument, not a sentence. Callers read answer to show or speak it,
        # so a refusal reports the prose it reported before the marker existed; abstained and
        # abstention_reason carry the machine-readable signal. Streaming yields raw deltas and
        # so still surfaces the token -- a consumer that streams should render on abstained.
        answer=prompts.UNKNOWN_ANSWER if reason is not None and _marker_in(answer) else answer,
        hits=hits,
        abstained=reason is not None,
        abstention_reason=reason,
    )


def _forced_abstention(
    answer_policy: AnswerPolicy,
    retrieved: Sequence[SearchHit],
    grounded: Sequence[SearchHit],
) -> AbstentionReason | None:
    """Report the insufficiency a best_effort guess was made under.

    Under strict an ungrounded question never reaches the model, so the reason is returned
    before the call. Under best_effort the model answers anyway, and the reason is known here
    from the same two sequences rather than from whether the model remembered its marker.
    """
    if answer_policy == "strict" or grounded:
        return None
    return AbstentionReason.NO_EVIDENCE if not retrieved else AbstentionReason.INSUFFICIENT_EVIDENCE


def _without_marker(answer: str) -> str:
    """Drop the low-confidence marker from a committed answer, wherever the model put it."""
    committed = answer.replace(prompts.ABSTENTION_MARKER, "").strip()
    return (
        "" if _normalized_answer(committed) == prompts.ABSTENTION_MARKER.strip("[]") else committed
    )


def _marker_in(answer: str) -> bool:
    normalized = _normalized_answer(answer)
    return prompts.ABSTENTION_MARKER in normalized or normalized == prompts.ABSTENTION_MARKER.strip(
        "[]"
    )


def _abstention_reason(answer: str) -> AbstentionReason | None:
    """Report a refusal from the marker the grounded prompt requires, not from prose.

    The bracketed marker counts anywhere, because the brackets are what make it a machine token
    rather than a word. The bare token counts only as the entire answer: evidence itself can
    contain insufficient_evidence -- a runbook sentence, a logged status -- and quoting it in a
    real answer must not read as a refusal. The English sentinel is still honored for a model that
    ignores the marker, but only anchored at the start: a hedge inside a real answer is not a
    refusal, and over-reporting would corrupt the meter as badly as the exact-equality check it
    replaces.
    """
    normalized = _normalized_answer(answer)
    bare = prompts.ABSTENTION_MARKER.strip("[]")
    if prompts.ABSTENTION_MARKER in normalized or normalized == bare:
        return AbstentionReason.INSUFFICIENT_EVIDENCE
    unknown = _normalized_answer(prompts.UNKNOWN_ANSWER).rstrip(".")
    return AbstentionReason.INSUFFICIENT_EVIDENCE if normalized.startswith(unknown) else None


def _normalized_answer(answer: str) -> str:
    """Drop the formatting a model varies without changing what it said."""
    return " ".join(answer.replace("\u2019", "'").split()).casefold().strip("\"'*_ ")
