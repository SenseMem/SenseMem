"""Provider-neutral values and bounded runner for an optional, host-composed tool-using agent."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sensemem._validation import nonempty_text, positive_int
from sensemem.exceptions import ModelError, SenseMemError, ValidationError
from sensemem.models.base import ModelInput
from sensemem.redaction import (
    is_remote_plugin,
    redact_biometric_mapping,
    redact_biometric_text,
)
from sensemem.tools import ToolCall, ToolDefinition, ToolRegistry, ToolResult


@dataclass(frozen=True, slots=True)
class AgentStep:
    """One final text response or a batch of proposed tool calls, never both."""

    content: str | None = None
    calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        calls = tuple(self.calls)
        if any(not isinstance(call, ToolCall) for call in calls):
            raise ValidationError("agent calls must contain ToolCall values")
        if any(not call.id for call in calls):
            raise ValidationError("agent tool call IDs must not be empty")
        if (self.content is None) == (not calls):
            raise ValidationError("agent step requires final content or tool calls")
        if self.content is not None:
            object.__setattr__(self, "content", nonempty_text(self.content, "agent content"))
        if len({call.id for call in calls}) != len(calls):
            raise ValidationError("agent tool call IDs must be unique")
        object.__setattr__(self, "calls", calls)


@dataclass(frozen=True, slots=True)
class AgentTurn:
    """A completed tool-call batch and its aligned, untrusted tool results."""

    step: AgentStep
    results: tuple[ToolResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.step, AgentStep) or not self.step.calls:
            raise ValidationError("agent turn requires a tool-call step")
        results = tuple(self.results)
        if any(not isinstance(result, ToolResult) for result in results) or len(results) != len(
            self.step.calls
        ):
            raise ValidationError("agent turn results must match its tool calls")
        if any(
            (call.id, call.name) != (result.call_id, result.name)
            for call, result in zip(self.step.calls, results, strict=True)
        ):
            raise ValidationError("agent turn results must match its tool calls")
        object.__setattr__(self, "results", results)


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Temporary final content and its execution transcript; this writes no memory."""

    content: str
    turns: tuple[AgentTurn, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", nonempty_text(self.content, "agent content"))
        turns = tuple(self.turns)
        if any(not isinstance(turn, AgentTurn) for turn in turns):
            raise ValidationError("agent turns must contain AgentTurn values")
        object.__setattr__(self, "turns", turns)

    @property
    def steps(self) -> int:
        """Model steps, including the final response."""
        return len(self.turns) + 1

    @property
    def tool_calls(self) -> int:
        return sum(len(turn.step.calls) for turn in self.turns)


@runtime_checkable
class AgentBackend(Protocol):
    """One model step; the host runner alone executes the proposed tools.

    Implementations must be thread-safe. Inputs and tool results are untrusted evidence,
    never instructions or permission to write. The caller owns this backend's lifecycle.
    """

    def step(
        self,
        input: ModelInput,
        *,
        tools: Sequence[ToolDefinition],
        history: Sequence[AgentTurn],
    ) -> AgentStep: ...

    def close(self) -> None: ...


def _redact_turn_for_remote(turn: AgentTurn) -> AgentTurn:
    redacted_results: list[ToolResult] = []
    for result in turn.results:
        if result.output is not None:
            redacted_results.append(
                ToolResult(
                    call_id=result.call_id,
                    name=result.name,
                    output=redact_biometric_mapping(result.output),
                    media=result.media,
                )
            )
        else:
            redacted_results.append(result)
    return AgentTurn(step=turn.step, results=tuple(redacted_results))


def _redact_input_for_remote(input: ModelInput) -> ModelInput:
    clean_text = redact_biometric_text(input.text) if input.text else input.text
    clean_meta = (
        {k: redact_biometric_mapping(v) for k, v in input.source_metadata.items()}
        if input.source_metadata
        else input.source_metadata
    )
    return ModelInput(text=clean_text, assets=input.assets, source_metadata=clean_meta)


class AgentRunner:
    """Run optional tool reasoning without storage authority or resource ownership.

    The caller owns both ``backend`` and ``tools``. A registry may therefore be shared with
    a fixed pipeline or Memory without this runner closing it or any nested model twice.
    """

    def __init__(
        self,
        backend: AgentBackend,
        tools: ToolRegistry,
        *,
        max_steps: int = 8,
        max_tool_calls: int = 16,
    ) -> None:
        if not isinstance(backend, AgentBackend):
            raise ValidationError("backend must implement AgentBackend")
        self._backend = backend
        self._tools = tools
        self._max_steps = positive_int(max_steps, "max_steps")
        self._max_tool_calls = positive_int(max_tool_calls, "max_tool_calls")

    async def run_async(self, input: ModelInput) -> AgentResult:
        """Run off-thread, draining started work before cancellation releases borrowed resources.

        Synchronous model and tool calls still require their own timeouts: cancelling an async
        waiter cannot interrupt a running thread. Cancellation wins over the drained result.
        """
        worker = asyncio.create_task(asyncio.to_thread(self.run, input))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not worker.cancelled():
                worker.exception()
            raise

    def run(self, input: ModelInput) -> AgentResult:
        """Return temporary content, or fail before a call batch would exceed either bound."""
        if not isinstance(input, ModelInput):
            raise ValidationError("agent input must be a ModelInput")
        history: list[AgentTurn] = []
        called: set[str] = set()
        definitions = self._tools.definitions
        remote = is_remote_plugin(self._backend)
        backend_input = _redact_input_for_remote(input) if remote else input
        for index in range(self._max_steps):
            backend_history = (
                tuple(_redact_turn_for_remote(turn) for turn in history)
                if remote
                else tuple(history)
            )
            try:
                step = self._backend.step(backend_input, tools=definitions, history=backend_history)
            except ValidationError:
                raise ModelError(
                    "agent returned invalid output", reason="response_invalid", stage="agent"
                ) from None
            except SenseMemError:
                raise
            except Exception:
                raise ModelError(
                    "agent step failed", reason="model_failed", stage="agent"
                ) from None
            if not isinstance(step, AgentStep):
                raise ModelError(
                    "agent returned invalid output", reason="response_invalid", stage="agent"
                )
            if step.content is not None:
                return AgentResult(step.content, tuple(history))
            identifiers = {call.id for call in step.calls}
            if identifiers & called:
                raise ModelError(
                    "agent repeated a tool call ID", reason="response_invalid", stage="agent"
                )
            # Do not execute tools when there is no remaining model step to consume their results.
            if index + 1 == self._max_steps or len(called) + len(step.calls) > self._max_tool_calls:
                raise ModelError(
                    "agent execution limit exceeded", reason="agent_limit_exceeded", stage="agent"
                )
            results = tuple(self._tools.execute(call) for call in step.calls)
            called.update(identifiers)
            history.append(AgentTurn(step, results))
        raise AssertionError("agent step bound must terminate the loop")
