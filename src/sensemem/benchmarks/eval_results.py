"""Per-sample result records, evidence, diagnostics, runtime limits, and failure classification."""

from __future__ import annotations

import asyncio
import logging
import math
import statistics
import time
from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypedDict, TypeVar, cast

import httpx

from sensemem import (
    AnswerPolicy,
    AsyncMemory,
    SearchHit,
    SenseMemError,
)
from sensemem.benchmarks.official_scorers import GOLD_SOURCE_KEYS, gold_source_groups

_HTTPX2: ModuleType | None
try:
    import httpx2 as _httpx2_module
except ImportError:
    _HTTPX2 = None
else:
    _HTTPX2 = _httpx2_module

_OPENAI: ModuleType | None
try:
    import openai as _openai_module
except ImportError:
    _OPENAI = None
else:
    _OPENAI = _openai_module

LOGGER = logging.getLogger(__name__)
EVAL_SCHEMA_VERSION = 25
EVAL_RUNNER_VERSION = "sensemem_eval_official_v28"
DEFAULT_ARM = "sensemem"
SDK_STREAM_LIMIT = 8
SDK_OPERATION_LIMIT = 28
LAYERS = ("input", "retrieval", "organization", "reader_input", "answer")


class MemoryContext(Protocol):
    async def __aenter__(self) -> AsyncMemory: ...

    async def __aexit__(self, *_error: object) -> None: ...


MemoryFactory = Callable[[Path], MemoryContext]
SearchReplay = Callable[[], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class EvidenceInterval:
    """One retrieved benchmark memory and its original source interval."""

    memory_id: str
    source_id: str | None
    start_seconds: float | None
    end_seconds: float | None

    def __post_init__(self) -> None:
        if not self.memory_id:
            raise ValueError("evidence memory_id must not be empty")
        if self.source_id is not None and not self.source_id:
            raise ValueError("evidence source_id must not be empty")
        for value in (self.start_seconds, self.end_seconds):
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(value) or value < 0
            ):
                raise ValueError("evidence interval values must be finite and non-negative")
        if self.end_seconds is not None and (
            self.start_seconds is None or self.end_seconds <= self.start_seconds
        ):
            raise ValueError("evidence end_seconds must be later than start_seconds")

    def json(self) -> dict[str, object]:
        return {
            "memory_id": self.memory_id,
            "source_id": self.source_id,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
        }


def evidence_from_hit(hit: SearchHit) -> EvidenceInterval:
    source_id = hit.metadata.get("source_id")
    start = hit.metadata.get("start_seconds")
    end = hit.metadata.get("end_seconds")
    return EvidenceInterval(
        hit.id,
        source_id if isinstance(source_id, str) else None,
        _optional_seconds(start),
        _optional_seconds(end),
    )


def _optional_seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


@dataclass(frozen=True, slots=True)
class FailureDetail:
    """Safe, stable benchmark failure diagnostics.

    message is the provider's own words when it gave any, else the failure's text: the stable
    fields say a request was rejected, only the words say whether the prompt was malformed or the
    gateway aborted its own generation, and a one-in-two-hundred failure cannot be reproduced on
    demand afterwards. Whitespace-normalized and bounded like scorer_error.
    """

    source_id: str | None
    code: str
    reason: str | None
    stage: str | None
    cause_type: str | None
    message: str | None = None

    def json(self) -> dict[str, str | None]:
        return {
            "source_id": self.source_id,
            "code": self.code,
            "reason": self.reason,
            "stage": self.stage,
            "cause_type": self.cause_type,
            "message": self.message,
        }


class SystemicEmbeddingFailure(RuntimeError):
    """Stop a benchmark unit when the shared embedding service cannot serve requests."""


_SYSTEMIC_EMBEDDING_HTTP_STATUSES = frozenset({401, 403, 404, 405, 408, 429, *range(500, 600)})


def _exception_chain(error: BaseException) -> tuple[BaseException, ...]:
    chain: list[BaseException] = []
    pending: BaseException | None = error
    seen: set[int] = set()
    while pending is not None and id(pending) not in seen:
        seen.add(id(pending))
        chain.append(pending)
        pending = pending.__cause__ or pending.__context__
    return tuple(chain)


def _http_status_code(error: BaseException) -> int | None:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    if _HTTPX2 is not None and isinstance(error, _HTTPX2.HTTPStatusError):
        return int(error.response.status_code)
    if _OPENAI is not None and isinstance(error, _OPENAI.APIStatusError):
        return int(error.status_code)
    return None


def _is_transport_outage(error: BaseException) -> bool:
    if isinstance(
        error, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.ConnectError)
    ):
        return True
    if _HTTPX2 is not None and isinstance(error, (_HTTPX2.TimeoutException, _HTTPX2.ConnectError)):
        return True
    return _OPENAI is not None and isinstance(
        error, (_OPENAI.APIConnectionError, _OPENAI.APITimeoutError)
    )


def _systemic_embedding_failure(error: BaseException) -> bool:
    """Recognize failures for which recursive item isolation only amplifies an outage."""
    for current in _exception_chain(error):
        status = _http_status_code(current)
        if status in _SYSTEMIC_EMBEDDING_HTTP_STATUSES or _is_transport_outage(current):
            return True
    return False


def raise_if_systemic_embedding(error: Exception, message: str) -> None:
    if systemic_embedding_stage_failure(error):
        raise SystemicEmbeddingFailure(message) from error


def systemic_embedding_stage_failure(error: Exception) -> bool:
    return _systemic_embedding_failure(error) and any(
        isinstance(current, SenseMemError) and current.stage == "embed"
        for current in _exception_chain(error)
    )


_TRANSIENT_RETRY_SECONDS = 600.0


_TRANSIENT_RETRY_CAP_SECONDS = 30.0


_TRANSIENT_REASONS = frozenset(
    {"connection_failed", "timeout", "rate_limited", "provider_unavailable"}
)


Retried = TypeVar("Retried")


def _transient_provider_failure(error: BaseException) -> bool:
    """Recognize a provider failure that time, not a different request, resolves."""
    for current in _exception_chain(error):
        if isinstance(current, SenseMemError) and current.reason in _TRANSIENT_REASONS:
            return True
        if _OPENAI is not None and isinstance(current, _OPENAI.RateLimitError):
            # Exhausted billing is a 429 too, and waiting never refills it.
            return bool(current.code != "insufficient_quota")
        if _OPENAI is not None and isinstance(
            current, (_OPENAI.APIConnectionError, _OPENAI.InternalServerError)
        ):
            return True
    return False


async def retry_transient(operation: Callable[[], Awaitable[Retried]]) -> Retried:
    """Wait out a provider outage with exponential backoff instead of recording an error.

    A connection reset is a fact about the network at that second, not about the answer, the
    memory write, or the judge verdict it interrupted. An outage longer than the budget still
    surfaces as the structured error the caller already records, so nothing here hides a dead
    endpoint.
    """
    deadline = time.monotonic() + _TRANSIENT_RETRY_SECONDS
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as error:
            delay = min(2.0**attempt, _TRANSIENT_RETRY_CAP_SECONDS)
            if not _transient_provider_failure(error) or time.monotonic() + delay > deadline:
                raise
            attempt += 1
            LOGGER.warning(f"provider failure ({type(error).__name__}); retrying in {delay:.0f}s")
            await asyncio.sleep(delay)


@dataclass(frozen=True, slots=True)
class SampleResult:
    """One answered question plus diagnostics needed for replay and comparison."""

    task: str
    benchmark: str
    dataset_sha256: str
    evaluation_sha256: str
    unit_id: str
    question_id: str
    prediction: str
    parsed_choice: str | None
    score: float | None
    exact_match: float | None
    latency_ms: float
    confidence: float
    memory_ids: tuple[str, ...]
    ingest_failure_count: int
    error_code: str | None
    metadata: Mapping[str, object]
    arm: str = DEFAULT_ARM
    # Two different denominators, both needed. candidate_count is the pool a ranker could have
    # drawn from, which is what makes the random-ranker expectation meaningful;
    # retrieval_candidates is how deep the retriever's own ranked list actually went.
    candidate_count: int = 0
    retrieval_candidates: int = 0
    # The retriever's own ranked source IDs, deepest first-party list the run produced. Task-level
    # retrieval recall scores this list; evidence is what the generator cited, a different
    # quantity that an earlier version of this harness scored under the same name.
    ranked_source_ids: tuple[str, ...] = ()
    ranked_source_ids_complete: bool = False
    dropped_hits: int | None = None
    grounding_request: Mapping[str, object] | None = None
    answer_policy: AnswerPolicy | None = None
    # The shape of the recall plan this answer was grounded on; None unless the run planned.
    recall_shape: str | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    ingest_failures: tuple[FailureDetail, ...] = ()
    error_reason: str | None = None
    error_stage: str | None = None
    error_cause_type: str | None = None
    error_message: str | None = None
    retrieval_diagnostic_error: FailureDetail | None = None
    cached: bool = False
    prompt: tuple[str, ...] | None = None
    source_question: str | None = None
    references: tuple[str, ...] | None = None
    evidence: tuple[EvidenceInterval, ...] = ()
    # Partial sources stay separate so a scorer cannot silently credit an omitted span as if the
    # full parent had been delivered.
    excerpt_source_ids: tuple[str, ...] = ()
    excerpt_evidence: tuple[EvidenceInterval, ...] = ()
    # Text-only deliveries never certify inspection of native media or complete support.
    projection_source_ids: tuple[str, ...] = ()
    projection_evidence: tuple[EvidenceInterval, ...] = ()
    ref_at_300: float | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    scorer_protocol: str | None = None
    scorer_details: Mapping[str, str] = field(default_factory=dict)
    scorer_error: str | None = None
    judge_model: str | None = None
    judge_response: str | None = None
    judge_cached: bool = False
    # Observed independently of the answer's returned hits. None is unobserved; () is empty.
    generation_evidence: tuple[EvidenceInterval, ...] | None = None
    # Only labelled sources present in the eligible corpus, not an assertion about the index.
    input_source_ids: tuple[str, ...] | None = None
    trace_id: str | None = None
    answer_span_id: str | None = None

    @property
    def sample_id(self) -> str:
        identity = f"{self.task}/{self.unit_id}/{self.question_id}"
        return identity if self.arm == DEFAULT_ARM else f"{self.arm}:{identity}"

    def json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": EVAL_SCHEMA_VERSION,
            "sample_id": self.sample_id,
            "trace_id": self.trace_id,
            "answer_span_id": self.answer_span_id,
            "generation_evidence": (
                None
                if self.generation_evidence is None
                else tuple(item.json() for item in self.generation_evidence)
            ),
            "quality_diagnostics": quality_diagnostics(self),
            "arm": self.arm,
            "retrieval_candidates": self.retrieval_candidates,
            "ranked_source_ids": self.ranked_source_ids,
            "ranked_source_ids_complete": self.ranked_source_ids_complete,
            "dropped_hits": self.dropped_hits,
            "grounding_request": self.grounding_request,
            "recall_shape": self.recall_shape,
            "task": self.task,
            # The policy this sample's request carried; only the product arm reaches ask.
            "answer_policy": self.answer_policy,
            "benchmark": self.benchmark,
            "dataset_sha256": self.dataset_sha256,
            "evaluation_sha256": self.evaluation_sha256,
            "unit_id": self.unit_id,
            "question_id": self.question_id,
            "prediction": self.prediction,
            "parsed_choice": self.parsed_choice,
            "score": self.score,
            "exact_match": self.exact_match,
            "latency_ms": self.latency_ms,
            "confidence": self.confidence,
            "memory_ids": self.memory_ids,
            "candidate_count": self.candidate_count,
            "evidence": tuple(item.json() for item in self.evidence),
            "excerpt_source_ids": self.excerpt_source_ids,
            "excerpt_evidence": tuple(item.json() for item in self.excerpt_evidence),
            "projection_source_ids": self.projection_source_ids,
            "projection_evidence": tuple(item.json() for item in self.projection_evidence),
            "ref_at_300": self.ref_at_300,
            "metrics": dict(self.metrics),
            "scorer_protocol": self.scorer_protocol,
            "scorer_details": dict(self.scorer_details),
            "scorer_error": self.scorer_error,
            "judge_model": self.judge_model,
            "judge_cached": self.judge_cached,
            "ingest_failure_count": self.ingest_failure_count,
            "ingest_failures": tuple(item.json() for item in self.ingest_failures),
            "error_code": self.error_code,
            "error_reason": self.error_reason,
            "error_stage": self.error_stage,
            "error_cause_type": self.error_cause_type,
            "error_message": self.error_message,
            "retrieval_diagnostic_error": (
                None
                if self.retrieval_diagnostic_error is None
                else self.retrieval_diagnostic_error.json()
            ),
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "cached": self.cached,
            "metadata": dict(self.metadata),
        }
        if self.prompt is not None:
            payload["prompt"] = self.prompt
        if self.source_question is not None:
            payload["source_question"] = self.source_question
        if self.references is not None:
            payload["references"] = self.references
        if self.judge_response is not None:
            payload["judge_response"] = self.judge_response
        return payload


@dataclass(frozen=True, slots=True)
class AnswerOutcome:
    prediction: str
    latency_ms: float
    confidence: float
    memory_ids: tuple[str, ...]
    evidence: tuple[EvidenceInterval, ...]
    abstained: bool = False
    abstention_reason: str | None = None
    cached: bool = False
    error: BaseException | None = None
    # The answer's ranked list before grounding, in score order. Retrieval metrics score this;
    # evidence stays the answer's grounded hits.
    ranked_source_ids: tuple[str, ...] = ()
    ranked_source_ids_complete: bool = False
    retrieval_diagnostic_error: BaseException | None = None
    excerpt_source_ids: tuple[str, ...] = ()
    excerpt_evidence: tuple[EvidenceInterval, ...] = ()
    projection_source_ids: tuple[str, ...] = ()
    projection_evidence: tuple[EvidenceInterval, ...] = ()
    generation_evidence: tuple[EvidenceInterval, ...] | None = None
    trace_id: str | None = None
    answer_span_id: str | None = None


def restored_failure(payload: Mapping[str, object]) -> FailureDetail:
    return FailureDetail(
        source_id=_optional_text(payload["source_id"]),
        code=str(payload["code"]),
        reason=_optional_text(payload["reason"]),
        stage=_optional_text(payload["stage"]),
        cause_type=_optional_text(payload["cause_type"]),
        message=_optional_text(payload["message"]),
    )


def _optional_text(value: object) -> str | None:
    return None if value is None else str(value)


def _error_code(error: BaseException) -> str:
    return error.code if isinstance(error, SenseMemError) else type(error).__name__


def failure_detail(error: BaseException, *, source_id: str | None = None) -> FailureDetail:
    chain = _exception_chain(error)
    cause = chain[-1] if len(chain) > 1 else None
    return FailureDetail(
        source_id=source_id,
        code=_error_code(error),
        reason=error.reason if isinstance(error, SenseMemError) else None,
        stage=error.stage if isinstance(error, SenseMemError) else None,
        cause_type=None if cause is None else type(cause).__name__,
        message=_failure_message(error),
    )


_FAILURE_MESSAGE_CHARS = 500


def _failure_message(error: BaseException) -> str | None:
    """The provider's parsed error body when the chain carries one, else the failure's own text.

    Only the SDK exception's parsed body is read, never a transport exception's text: that text
    names the request URL, and a URL may carry credentials.
    """
    for current in _exception_chain(error):
        if _OPENAI is not None and isinstance(current, _OPENAI.APIStatusError):
            body = current.body
            message = body.get("message") if isinstance(body, Mapping) else None
            if isinstance(message, str) and message.strip():
                return " ".join(message.split())[:_FAILURE_MESSAGE_CHARS]
    text = " ".join(str(error).split())
    return text[:_FAILURE_MESSAGE_CHARS] or None


async def model_operation(
    semaphore: asyncio.Semaphore | None, operation: Callable[[], Awaitable[Retried]]
) -> Retried:
    if semaphore is None:
        return await operation()
    async with semaphore:
        pending = asyncio.ensure_future(operation())
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Cancelling the waiter cannot stop synchronous SDK work or release its slot early.
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not pending.cancelled():
                pending.exception()
            raise


class _CoverageSummary(TypedDict):
    matched_groups: list[int]
    group_count: int
    recall: float
    all_present: bool


class _LayerDiagnostics(TypedDict, total=False):
    observed: bool
    measurement: str
    source_ids: list[str] | None
    source_coverage: _CoverageSummary | None
    eligible_source_count: int | None
    ingest_failure_count: int
    representation_quality: None
    index_quality: None
    partial_source_ids: list[str]
    text_only_source_ids: list[str]
    record_ids: list[str] | None
    unmapped_record_ids: list[str]
    asset_ids: object
    text_bytes: object
    media_fallback: object
    successful: object
    perception_quality: None
    score: float | None
    abstained: bool
    error_code: str | None
    scorer_error: str | None
    reader_quality: None


def _diagnostic_layers(sample: SampleResult) -> tuple[dict[str, _LayerDiagnostics], str | None]:
    key = next((key for key in GOLD_SOURCE_KEYS if gold_source_groups(sample.metadata, key)), None)
    groups = () if key is None else gold_source_groups(sample.metadata, key)
    unresolved = sample.metadata.get("unresolved_evidence_ids", ())

    def coverage(sources: Sequence[str] | None) -> _CoverageSummary | None:
        if sources is None or not groups or unresolved or any(not item.strip() for item in sources):
            return None
        present = set(sources)
        matched = [index for index, group in enumerate(groups) if present.intersection(group)]
        return {
            "matched_groups": matched,
            "group_count": len(groups),
            "recall": len(matched) / len(groups),
            "all_present": len(matched) == len(groups),
        }

    def layer(sources: Sequence[str] | None, measurement: str) -> _LayerDiagnostics:
        return {
            "observed": sources is not None,
            "measurement": measurement,
            "source_ids": None if sources is None else list(dict.fromkeys(sources)),
            "source_coverage": coverage(sources),
        }

    organized = _diagnostic_sources(sample.generation_evidence)
    input_layer = layer(sample.input_source_ids, "eligible_labelled_input_sources")
    input_layer["eligible_source_count"] = sample.candidate_count
    input_layer["ingest_failure_count"] = sample.ingest_failure_count
    input_layer["representation_quality"] = None
    input_layer["index_quality"] = None
    organization_layer = layer(organized, "last_observed_answerer_input")
    organization_layer["observed"] = sample.generation_evidence is not None
    organization_layer["partial_source_ids"] = list(
        dict.fromkeys(item.source_id for item in sample.excerpt_evidence if item.source_id)
    )
    organization_layer["text_only_source_ids"] = list(
        dict.fromkeys(item.source_id for item in sample.projection_evidence if item.source_id)
    )
    request = sample.grounding_request
    raw_ids = None if request is None else request.get("record_ids")
    record_ids = list(cast("Sequence[str]", raw_ids)) if isinstance(raw_ids, list | tuple) else None
    # Returned hits cannot map records removed by backend packing. The independently observed
    # answerer input includes those records, and can also include recall-plan additions.
    by_id = {
        item.memory_id: item.source_id
        for item in sample.generation_evidence or ()
        if item.source_id is not None
    }
    unmapped = [] if record_ids is None else [item for item in record_ids if item not in by_id]
    delivered = (
        None if record_ids is None or unmapped else tuple(by_id[item] for item in record_ids)
    )
    reader_layer = layer(delivered, "last_prepared_generation_request")
    reader_layer["observed"] = record_ids is not None
    reader_layer["record_ids"] = record_ids
    reader_layer["unmapped_record_ids"] = unmapped
    reader_layer["asset_ids"] = None if request is None else request.get("asset_ids")
    reader_layer["text_bytes"] = None if request is None else request.get("text_bytes")
    reader_layer["media_fallback"] = None if request is None else request.get("media_fallback")
    reader_layer["successful"] = None if request is None else request.get("successful")
    reader_layer["perception_quality"] = None
    layers: dict[str, _LayerDiagnostics] = {
        "input": input_layer,
        "retrieval": layer(
            sample.ranked_source_ids if sample.ranked_source_ids_complete else None,
            "ranked_candidates_before_recall_and_generation",
        ),
        "organization": organization_layer,
        "reader_input": reader_layer,
        "answer": {
            "observed": bool(sample.prediction) or sample.error_code is not None,
            "score": sample.score,
            "abstained": sample.abstained,
            "error_code": sample.error_code,
            "scorer_error": sample.scorer_error,
            "reader_quality": None,
        },
    }
    return layers, key


def quality_diagnostics(sample: SampleResult) -> dict[str, object]:
    """Join observed boundaries without inferring missing spans or assigning causal blame."""
    layers, key = _diagnostic_layers(sample)
    return {
        "trace_id": sample.trace_id,
        "answer_span_id": sample.answer_span_id,
        "observation_origin": "response_cache" if sample.cached else "execution",
        "gold_source_key": key,
        "label_granularity": None if key is None else "source_group",
        "fact_span_coverage": None,
        "causal_attribution": None,
        "layers": {name: dict(row) for name, row in layers.items()},
    }


def _diagnostic_sources(evidence: Sequence[EvidenceInterval] | None) -> tuple[str, ...] | None:
    if evidence is None:
        return None
    sources = tuple(item.source_id for item in evidence if item.source_id is not None)
    return sources if len(sources) == len(evidence) else None


def summarize_diagnostics(samples: Sequence[SampleResult]) -> dict[str, object]:
    """Report separate observation, label and score denominators for every boundary."""
    sample_diagnostics = [_diagnostic_layers(sample) for sample in samples]
    layers: dict[str, object] = {}
    for name in LAYERS[:-1]:
        rows = [layers_row[name] for layers_row, _key in sample_diagnostics]
        measured = [row for row in rows if row.get("source_coverage") is not None]
        complete = [
            (sample, row)
            for sample, row in zip(samples, rows, strict=True)
            if (coverage := row.get("source_coverage")) is not None and coverage["all_present"]
        ]
        scores = [sample.score for sample, _ in complete if sample.score is not None]
        layers[name] = {
            "observed_count": sum(bool(row.get("observed")) for row in rows),
            "coverage_measured_count": len(measured),
            "all_labelled_sources_present_count": len(complete),
            "scored_with_all_labelled_sources_count": len(scores),
            "mean_score_with_all_labelled_sources": statistics.fmean(scores) if scores else None,
            "abstained_with_all_labelled_sources_count": sum(
                sample.abstained for sample, _ in complete
            ),
            "errors_with_all_labelled_sources_count": sum(
                sample.error_code is not None or sample.scorer_error is not None
                for sample, _ in complete
            ),
        }
    scores = [sample.score for sample in samples if sample.score is not None]
    layers["answer"] = {
        "observed_count": sum(
            bool(sample.prediction) or sample.error_code is not None for sample in samples
        ),
        "scored_count": len(scores),
        "mean_score": statistics.fmean(scores) if scores else None,
        "error_count": sum(sample.error_code is not None for sample in samples),
        "scorer_error_count": sum(sample.scorer_error is not None for sample in samples),
        "abstained_count": sum(sample.abstained for sample in samples),
    }
    return {
        "question_count": len(samples),
        "source_labelled_question_count": sum(
            key is not None for _layers, key in sample_diagnostics
        ),
        "fact_span_labelled_question_count": 0,
        "causal_attribution": None,
        "layers": layers,
    }
