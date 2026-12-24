"""Span helpers shared by every kernel plane."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager

from opentelemetry.trace import Span, Tracer
from opentelemetry.util.types import AttributeValue

from sensemem._telemetry import (
    MODEL_MODULE,
    SPAN_KIND,
    model_span,
    operation_span,
    traced_span,
)
from sensemem.exceptions import SenseMemError
from sensemem.types import Modality

# Model span modules mapped onto the failure stage a caller sees.
_MODEL_STAGES = {
    "event_segmentation": "segment",
    "embedding": "embed",
    "face": "recognize",
    "generation": "generate",
    "reranking": "reranking",
    "transcription": "transcribe",
    "vision": "describe",
}


@contextmanager
def _staged(span: AbstractContextManager[Span], stage: str) -> Iterator[Span]:
    """Name the failing stage on public errors so an agent never parses prose to find it.

    The innermost span wins: an adapter that already classified its own failure keeps its stage.
    """
    with span as opened:
        try:
            yield opened
        except SenseMemError as error:
            if error.stage is None:
                error.stage = stage
            raise


class Traced:
    """Base for every plane: one tracer, the same span helpers."""

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def _trace(
        self,
        name: str,
        *,
        kind: str,
        attributes: Mapping[str, AttributeValue] | None = None,
        failure_stage: str | None = None,
    ) -> AbstractContextManager[Span]:
        values = dict(attributes or {})
        values[SPAN_KIND] = kind
        if kind == "operation":
            return operation_span(self._tracer, name, attributes=values)
        return _staged(
            traced_span(self._tracer, name, attributes=values),
            failure_stage or name.removeprefix("sensemem."),
        )

    def _model_trace(
        self,
        module: str,
        operation: str,
        *,
        model: str | None,
        batch_size: int,
        modalities: Iterable[Modality],
    ) -> AbstractContextManager[Span]:
        attributes: dict[str, AttributeValue] = {
            MODEL_MODULE: module,
            "gen_ai.operation.name": operation,
            "sensemem.model.batch_size": batch_size,
            "sensemem.input.modalities": tuple(sorted({modality.value for modality in modalities})),
        }
        if model is not None:
            attributes["gen_ai.request.model"] = model
        attributes[SPAN_KIND] = "model"
        return _staged(
            model_span(self._tracer, f"sensemem.model.{module}", attributes=attributes),
            _MODEL_STAGES[module],
        )
