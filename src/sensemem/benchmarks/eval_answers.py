"""Question admission, product and baseline execution, and answer timing."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from bisect import bisect_right
from collections.abc import (
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from opentelemetry.trace import Span, StatusCode, Tracer

from sensemem import (
    AbstentionReason,
    AnswerPolicy,
    AnswerResult,
    AsyncMemory,
    Modality,
    RetentionTier,
    SearchHit,
    TimelineEntry,
    ZoomResolution,
)
from sensemem._telemetry import (
    OPERATION_TTFT,
    _observe_generation_inputs,
    _observe_retrieval_results,
)
from sensemem.benchmarks._official import personamem_v3_prompts as pm3_prompts
from sensemem.benchmarks._official import personamem_v3_tasks as pm3_tasks
from sensemem.benchmarks.baseline_prompts import (
    ASSISTANT_SURFACE_SYSTEM_PROMPT,
)
from sensemem.benchmarks.eval_adapters import (
    EvalQuestion,
    EvalUnit,
    LoadedTask,
)
from sensemem.benchmarks.eval_arms import (
    PRODUCT_ARM,
    Arm,
    BaselineGenerator,
    answers_through_ask,
    requests_answer_policy,
)
from sensemem.benchmarks.eval_cache import CachedAnswer, ResponseCache
from sensemem.benchmarks.eval_config import (
    RETRIEVAL_CANDIDATE_LIMIT,
    EvaluationOptions,
)
from sensemem.benchmarks.eval_inputs import cache_task, memory_end, normalize_content
from sensemem.benchmarks.eval_results import (
    DEFAULT_ARM,
    SDK_OPERATION_LIMIT,
    SDK_STREAM_LIMIT,
    AnswerOutcome,
    EvidenceInterval,
    FailureDetail,
    Retried,
    SampleResult,
    SystemicEmbeddingFailure,
    evidence_from_hit,
    failure_detail,
    model_operation,
    retry_transient,
    systemic_embedding_stage_failure,
)
from sensemem.benchmarks.eval_statistics import parse_choice
from sensemem.benchmarks.eval_telemetry import (
    BENCHMARK_ANSWER_SPAN,
    BENCHMARK_ARM,
    BENCHMARK_ARM_SPAN,
    BENCHMARK_PURPOSE,
    BENCHMARK_SAMPLE,
    BENCHMARK_TASK,
    PRODUCT_PURPOSE,
    SPAN_KIND,
    benchmark_span,
)
from sensemem.benchmarks.official_scorers import (
    finalize_scores,
    local_scores,
    retrieval_gold_ids,
    sample_primary_metric,
    scorer_protocol,
)
from sensemem.benchmarks.prompts import task_answer_policy
from sensemem.models._openai_output import _answer_result


def _declined(answer: str, question: EvalQuestion) -> bool:
    """Report a refusal a task worded itself, which the product cannot recognise."""
    return question.refusal is not None and answer.strip().rstrip(".") == (
        question.refusal.strip().rstrip(".")
    )


def _require_active_embedding_service(systemic_stop: asyncio.Event) -> None:
    if systemic_stop.is_set():
        raise SystemicEmbeddingFailure("systemic query embedding failure; queued question aborted")


async def _guarded_answer(
    memory: AsyncMemory,
    question: EvalQuestion,
    *,
    semaphore: asyncio.Semaphore,
    instance_semaphore: asyncio.Semaphore,
    model_semaphore: asyncio.Semaphore,
    systemic_stop: asyncio.Event,
    arm: Arm,
    task_name: str,
    unit_id: str,
    options: EvaluationOptions,
    context: str,
    tracer: Tracer | None,
    on_answer: Callable[[EvalQuestion, AnswerOutcome], None] | None,
    on_complete: Callable[[], None] | None,
) -> AnswerOutcome:
    identity = f"{task_name}/{unit_id}/{question.question_id}"
    sample_id = identity if arm.name == DEFAULT_ARM else f"{arm.name}:{identity}"

    async def answer() -> AnswerOutcome:
        _require_active_embedding_service(systemic_stop)

        async def request(current: EvalQuestion) -> AnswerOutcome:
            return await _arm_answer(
                memory,
                current,
                arm=arm,
                task_name=task_name,
                options=options,
                context=context,
                tracer=tracer,
                sample_id=sample_id,
                started=started if arm.generates else time.perf_counter(),
                answer_span=answer_span,
                model_semaphore=model_semaphore,
                systemic_stop=systemic_stop,
            )

        if task_name == "personamem-v3" and question.metadata.get("cluster_id"):
            return await _answer_personamem_cluster(question, request)
        return await request(question)

    try:
        _require_active_embedding_service(systemic_stop)
        # Start the caller span before admission so latency and TTFT retain queueing time.
        span = (
            _answer_span(tracer, task_name, sample_id, arm.name)
            if arm.generates
            else nullcontext((None, 0.0))
        )
        with span as (answer_span, started):
            async with instance_semaphore, semaphore:
                outcome = await answer()
                if outcome.error is not None and answer_span is not None:
                    answer_span.set_status(StatusCode.ERROR)
                span_context = None if answer_span is None else answer_span.get_span_context()
                if span_context is not None and span_context.is_valid:
                    outcome = replace(
                        outcome,
                        trace_id=f"{span_context.trace_id:032x}",
                        answer_span_id=f"{span_context.span_id:016x}",
                    )
        if arm.generates and on_answer is not None:
            on_answer(question, outcome)
        return outcome
    except SystemicEmbeddingFailure:
        systemic_stop.set()
        raise
    finally:
        if on_complete is not None:
            on_complete()


async def answer_many(  # noqa: C901 - shared sequences and admission use one request lifetime
    memory: AsyncMemory,
    questions: Sequence[EvalQuestion],
    *,
    options: EvaluationOptions,
    request_semaphore: asyncio.Semaphore | None = None,
    on_answer: Callable[[EvalQuestion, AnswerOutcome], None] | None = None,
    on_complete: Callable[[], None] | None = None,
    arm: Arm = PRODUCT_ARM,
    task_name: str = "",
    unit_id: str = "",
    context: str = "",
    tracer: Tracer | None = None,
    model_semaphore: asyncio.Semaphore | None = None,
    cluster_answers: dict[tuple[str, str], AnswerOutcome] | None = None,
) -> tuple[AnswerOutcome | BaseException, ...]:
    semaphore = request_semaphore or asyncio.Semaphore(options.request_concurrency)
    model_semaphore = model_semaphore or asyncio.Semaphore(SDK_OPERATION_LIMIT)
    # The SDK's documented limits are per physical instance, while the request semaphore is
    # shared across units. Queue excess callers here before they can occupy global slots or
    # become immediate admission errors. Each unit owns its store and runs its arms in order.
    instance_limit = SDK_OPERATION_LIMIT if arm.reads_memory else options.request_concurrency
    if options.stream_answers and answers_through_ask(arm, task_name):
        instance_limit = SDK_STREAM_LIMIT
    instance_semaphore = asyncio.Semaphore(min(options.request_concurrency, instance_limit))
    systemic_stop = asyncio.Event()
    cluster_answers = {} if cluster_answers is None else cluster_answers
    pending_clusters: dict[tuple[str, str], asyncio.Task[AnswerOutcome]] = {}

    async def answer(question: EvalQuestion) -> AnswerOutcome:
        cluster_id = question.metadata.get("cluster_id") if task_name == "personamem-v3" else None
        key = (arm.name, str(cluster_id))
        clustered = bool(cluster_id)

        async def guarded() -> AnswerOutcome:
            return await _guarded_answer(
                memory,
                question,
                semaphore=semaphore,
                instance_semaphore=instance_semaphore,
                model_semaphore=model_semaphore,
                systemic_stop=systemic_stop,
                arm=arm,
                task_name=task_name,
                unit_id=unit_id,
                options=options,
                context=context,
                tracer=tracer,
                on_answer=None if clustered else on_answer,
                on_complete=None if clustered else on_complete,
            )

        if not clustered:
            return await guarded()
        try:
            previous = cluster_answers.get(key)
            if previous is not None:
                outcome = replace(previous, latency_ms=0.0, cached=True)
            else:
                if key not in pending_clusters:
                    pending_clusters[key] = asyncio.create_task(guarded())
                outcome = await pending_clusters[key]
                if outcome.error is None:
                    cluster_answers[key] = outcome
            if arm.generates and on_answer is not None:
                on_answer(question, outcome)
            return outcome
        finally:
            if on_complete is not None:
                on_complete()

    with _arm_run_span(tracer, task_name, arm.name):
        answered = tuple(
            await asyncio.gather(
                *(answer(question) for question in questions),
                return_exceptions=True,
            )
        )

    diagnosed = tuple(
        replace(
            outcome,
            retrieval_diagnostic_error=RuntimeError(
                "the ranked retrieval list from the product answer was not observed"
            ),
        )
        if isinstance(outcome, AnswerOutcome)
        # Assistant-surface tasks retrieve via Memory.search rather than Memory.ask; random,
        # progressive, and ask paths all expose ranked lists when gold retrieval labels exist.
        and (arm.name in {"random", "progressive"} or answers_through_ask(arm, task_name))
        and retrieval_gold_ids(question.metadata)
        and not outcome.ranked_source_ids_complete
        else outcome
        for question, outcome in zip(questions, answered, strict=True)
    )
    if not arm.generates and on_answer is not None:
        for question, outcome in zip(questions, diagnosed, strict=True):
            if isinstance(outcome, AnswerOutcome):
                on_answer(question, outcome)
    return diagnosed


async def _answer_personamem_cluster(
    question: EvalQuestion,
    request: Callable[[EvalQuestion], Awaitable[AnswerOutcome]],
) -> AnswerOutcome:
    """Thread all released turns once; labels and fatigue thresholds stay outside prompts."""
    turns = cast(tuple[pm3_prompts.ClusterTurn, ...], question.metadata["cluster_queries"])
    responses: list[pm3_prompts.ClusterResponse] = []
    elapsed = 0.0
    for turn in turns:
        if question.metadata["task_type"] == "over_personalization_repetition_recsys":
            prompt = pm3_prompts.over_personalization_repetition_recsys_prompt(
                "", "", turn["user_query"], [], [], [], responses, 0
            )
        else:
            prompt = pm3_prompts.over_personalization_repetition_chatbot_prompt(
                turn["user_query"], "", "", responses, 0
            )
        outcome = await request(
            replace(
                question,
                content=(prompt,),
                source_question=turn["user_query"],
                reference_at=datetime.fromtimestamp(turn["ts"], timezone.utc),
            )
        )
        if outcome.error is not None:
            return outcome
        elapsed += outcome.latency_ms
        responses.append(
            pm3_tasks.cluster_response(
                outcome.prediction,
                user_query=turn["user_query"],
                timestamp=turn["ts"],
                is_target=turn["is_target"],
            )
        )
    return replace(outcome, prediction=json.dumps({"responses": responses}), latency_ms=elapsed)


@contextmanager
def _arm_run_span(tracer: Tracer | None, task_name: str, arm: str) -> Iterator[None]:
    if tracer is None:
        yield
        return
    with benchmark_span(
        tracer,
        BENCHMARK_ARM_SPAN,
        attributes={
            BENCHMARK_TASK: task_name,
            BENCHMARK_ARM: arm,
            BENCHMARK_PURPOSE: PRODUCT_PURPOSE,
            SPAN_KIND: "benchmark",
        },
    ):
        yield


@contextmanager
def _answer_span(
    tracer: Tracer | None,
    task_name: str,
    sample_id: str,
    arm: str | None = None,
) -> Iterator[tuple[Span | None, float]]:
    """Scope one answer's model spans so grounding loss can be attributed to its sample."""
    if tracer is None:
        yield None, time.perf_counter()
        return
    selected_arm = (
        sample_id.split(":", 1)[0]
        if arm is None and ":" in sample_id
        else DEFAULT_ARM
        if arm is None
        else arm
    )
    with benchmark_span(
        tracer,
        BENCHMARK_ANSWER_SPAN,
        attributes={
            BENCHMARK_TASK: task_name,
            BENCHMARK_SAMPLE: sample_id,
            BENCHMARK_ARM: selected_arm,
            BENCHMARK_PURPOSE: PRODUCT_PURPOSE,
            SPAN_KIND: "benchmark",
        },
    ) as span:
        yield span, time.perf_counter()


def _render_search_hits(hits: Sequence[SearchHit]) -> str:
    """Format retrieved SenseMem 2.0 SearchHits for assistant-surface generation."""
    lines: list[str] = []
    for hit in hits:
        timestamp = (hit.occurred_at or hit.created_at).isoformat()
        qualifier = hit.event_level.value
        if hit.stream_id is not None:
            qualifier = f"{qualifier}, stream={hit.stream_id}"
        if hit.is_live:
            qualifier = f"{qualifier}, live"
        lines.append(f"[{timestamp}] ({qualifier}) {hit.content}")
    return "\n".join(lines)


def _render_progressive_context(
    timeline: Sequence[TimelineEntry],
    hits: Sequence[SearchHit],
    zoom_notes: Sequence[tuple[str, str]],
) -> str:
    sections: list[str] = []
    if timeline:
        anchors = "\n".join(
            f"- [{entry.occurred_at.isoformat()}] ({entry.level.value}) {entry.summary}"
            for entry in timeline
            if entry.summary
        )
        if anchors:
            sections.append(f"## Timeline\n{anchors}")
    if hits:
        sections.append(f"## Events\n{_render_search_hits(hits)}")
    if zoom_notes:
        details = "\n".join(f"- [{event_id}] {transcript}" for event_id, transcript in zoom_notes)
        sections.append(f"## Zoom Details\n{details}")
    return "\n\n".join(sections)


def _require_arm_generator(arm: Arm, task_name: str, surface: str) -> BaselineGenerator:
    if arm.generator is None:
        raise RuntimeError(
            f"answering through {surface} requires a generator ({arm.name} arm, task {task_name})"
        )
    return arm.generator


def _generated_outcome(
    prediction: str,
    hits: Sequence[SearchHit],
    question: EvalQuestion,
    *,
    latency_ms: float,
    requested_policy: AnswerPolicy,
    strict_policy_check: bool,
) -> AnswerOutcome:
    generated = (
        AnswerResult(prediction, ())
        if not strict_policy_check
        else _answer_result(prediction, (), answer_policy=requested_policy)
    )
    final_prediction = generated.answer
    declined_here = generated.abstained or _declined(final_prediction, question)
    reason = (
        generated.abstention_reason.value
        if generated.abstention_reason is not None
        else AbstentionReason.INSUFFICIENT_EVIDENCE.value
        if declined_here
        else None
    )
    evidence = tuple(evidence_from_hit(hit) for hit in hits)
    return AnswerOutcome(
        final_prediction,
        latency_ms,
        max((hit.score for hit in hits), default=0.0),
        tuple(hit.id for hit in hits),
        evidence,
        abstained=declined_here,
        abstention_reason=reason,
        ranked_source_ids=_source_ids(hits),
        ranked_source_ids_complete=True,
        generation_evidence=evidence,
    )


async def _zoom_media_hits(
    memory: AsyncMemory,
    hits: Sequence[SearchHit],
    *,
    max_zooms: int = 3,
) -> list[tuple[str, str]]:
    notes: list[tuple[str, str]] = []
    for hit in hits:
        if len(notes) >= max_zooms or hit.retention_tier is RetentionTier.COLD:
            break
        has_video = any(asset.modality is Modality.VIDEO for asset in hit.assets)
        has_audio = any(asset.modality is Modality.AUDIO for asset in hit.assets)
        if not (has_video or has_audio):
            continue
        resolution = ZoomResolution.HIGH_FPS_FRAMES if has_video else ZoomResolution.AUDIO
        zoomed = await memory.zoom_in(hit.id, resolution=resolution, max_frames=4)
        if zoomed.transcript.strip():
            notes.append((hit.id, zoomed.transcript.strip()))
    return notes


async def _arm_answer(  # noqa: C901 - baseline and streamed product paths share one clock
    memory: AsyncMemory,
    question: EvalQuestion,
    *,
    arm: Arm,
    task_name: str,
    options: EvaluationOptions,
    context: str,
    sample_id: str,
    started: float,
    answer_span: Span | None,
    tracer: Tracer | None = None,
    model_semaphore: asyncio.Semaphore | None = None,
    systemic_stop: asyncio.Event | None = None,
) -> AnswerOutcome:
    latency_started = time.perf_counter()
    content = normalize_content(question.content)
    ranked: tuple[SearchHit, ...] = ()
    ranked_complete = False
    generation_evidence: tuple[EvidenceInterval, ...] | None = None
    requested_policy = task_answer_policy(task_name, options.answer_policy)
    question_assets = tuple(atom for atom in question.content if isinstance(atom, Path))

    async def attempt(operation: Callable[[], Awaitable[Retried]]) -> Retried:
        # Only the attempt that answered is timed: a retry's backoff is outage time, not latency.
        async def timed() -> Retried:
            async def admitted() -> Retried:
                nonlocal latency_started, ranked, ranked_complete, generation_evidence
                if systemic_stop is not None:
                    _require_active_embedding_service(systemic_stop)
                latency_started = time.perf_counter()
                ranked, ranked_complete, generation_evidence = (), False, None
                return await operation()

            return await model_operation(model_semaphore, admitted)

        return await retry_transient(timed)

    def observe_retrieval(value: object) -> None:
        nonlocal ranked, ranked_complete
        if isinstance(value, tuple) and all(isinstance(hit, SearchHit) for hit in value):
            ranked = value
            ranked_complete = True

    def observe_generation(value: object) -> None:
        nonlocal generation_evidence
        if isinstance(value, tuple) and all(isinstance(hit, SearchHit) for hit in value):
            generation_evidence = tuple(evidence_from_hit(hit) for hit in value)

    try:
        if arm.name == "random":
            ranked = (
                await attempt(
                    lambda: memory.search(
                        content,
                        limit=(
                            RETRIEVAL_CANDIDATE_LIMIT
                            if retrieval_gold_ids(question.metadata)
                            else options.recall_limit
                        ),
                        reference_at=question.reference_at,
                    )
                )
            ).hits
            order = list(ranked)
            random.Random(f"{arm.seed}:{sample_id}").shuffle(order)
            return AnswerOutcome(
                "",
                (time.perf_counter() - latency_started) * 1_000,
                0.0,
                tuple(hit.id for hit in order),
                tuple(evidence_from_hit(hit) for hit in order),
                ranked_source_ids=_source_ids(order),
                ranked_source_ids_complete=True,
            )
        if arm.name == "progressive":
            prog_generator = _require_arm_generator(arm, task_name, "progressive recall")
            timeline = await attempt(
                lambda: memory.browse_timeline(
                    end=question.reference_at,
                    limit=min(options.recall_limit, 20),
                )
            )
            ranked = (
                await attempt(
                    lambda: memory.search_events(
                        content,
                        limit=options.recall_limit,
                        occurred_until=question.reference_at,
                    )
                )
            ).hits
            ranked_complete = True
            zoom_notes = await attempt(lambda: _zoom_media_hits(memory, ranked))
            rendered = _render_progressive_context(timeline, ranked, zoom_notes)
            generation_evidence = tuple(evidence_from_hit(hit) for hit in ranked)
            prediction = await attempt(
                lambda: prog_generator.answer(
                    _question_text(question),
                    rendered,
                    question_assets=question_assets,
                    evidence_hits=ranked,
                    system_prompt=ASSISTANT_SURFACE_SYSTEM_PROMPT,
                    answer_policy=requested_policy,
                )
            )
            return _generated_outcome(
                prediction,
                ranked,
                question,
                latency_ms=(time.perf_counter() - latency_started) * 1_000,
                requested_policy=requested_policy,
                strict_policy_check=True,
            )
        # The product arm answers through Memory.ask for factual QA, or Memory.search plus the
        # host-assistant generator for assistant-surface tasks (e.g. personamem-v3).
        assistant_surface = arm.name == DEFAULT_ARM and not answers_through_ask(arm, task_name)
        if assistant_surface:
            assistant_generator = _require_arm_generator(arm, task_name, "Memory.search")
            ranked = (
                await attempt(
                    lambda: memory.search(
                        content,
                        limit=options.recall_limit,
                        reference_at=question.reference_at,
                    )
                )
            ).hits
            ranked_complete = True
            rendered = _render_search_hits(ranked)
            generation_evidence = tuple(evidence_from_hit(hit) for hit in ranked)
            prediction = await attempt(
                lambda: assistant_generator.answer(
                    _question_text(question),
                    rendered,
                    question_assets=question_assets,
                    evidence_hits=ranked,
                    system_prompt=ASSISTANT_SURFACE_SYSTEM_PROMPT,
                    answer_policy=requested_policy,
                )
            )
            return _generated_outcome(
                prediction,
                ranked,
                question,
                latency_ms=(time.perf_counter() - latency_started) * 1_000,
                requested_policy=requested_policy,
                strict_policy_check=False,
            )
        generator = arm.generator
        if generator is not None and arm.name != DEFAULT_ARM:
            prediction = await attempt(
                lambda: generator.answer(
                    _question_text(question),
                    context if arm.name == "full-context" else None,
                    question_assets=question_assets,
                    answer_policy=requested_policy,
                )
            )
            generated = _answer_result(prediction, (), answer_policy=requested_policy)
            declined_here = generated.abstained or _declined(generated.answer, question)
            return AnswerOutcome(
                generated.answer,
                (time.perf_counter() - latency_started) * 1_000,
                0.0,
                (),
                (),
                abstained=declined_here,
                abstention_reason=(
                    generated.abstention_reason.value
                    if generated.abstention_reason is not None
                    else AbstentionReason.INSUFFICIENT_EVIDENCE.value
                    if declined_here
                    else None
                ),
            )

        # Protocol alignment, not a scorer change: one task's official evaluation gives no credit
        # for "unknown", so the request asks for a committed answer there. task_answer_policy
        # owns the mapping -- {m3-bench-robot} -- and its rationale.
        async def answered() -> AnswerResult:
            if not options.stream_answers:
                return await memory.ask(
                    content,
                    limit=options.recall_limit,
                    reference_at=question.reference_at,
                    answer_policy=requested_policy,
                )
            first_token_seen = False
            streamed: AnswerResult | None = None
            async for chunk in memory.ask_stream(
                content,
                limit=options.recall_limit,
                reference_at=question.reference_at,
                answer_policy=requested_policy,
            ):
                if chunk.text.strip() and not first_token_seen:
                    first_token_seen = True
                    if answer_span is not None:
                        answer_span.set_attribute(
                            OPERATION_TTFT,
                            (time.perf_counter() - started) * 1_000,
                        )
                if chunk.result is not None:
                    streamed = chunk.result
            if streamed is None:
                raise RuntimeError("answer stream ended without a terminal result")
            return streamed

        with (
            _observe_retrieval_results(observe_retrieval),
            _observe_generation_inputs(observe_generation),
        ):
            result = await attempt(answered)
    except Exception as error:
        if systemic_embedding_stage_failure(error):
            raise SystemicEmbeddingFailure(
                "systemic query embedding provider failure; answer matrix aborted"
            ) from error
        return AnswerOutcome(
            "",
            (time.perf_counter() - latency_started) * 1_000,
            max((hit.score for hit in ranked), default=0.0),
            tuple(hit.id for hit in ranked),
            tuple(evidence_from_hit(hit) for hit in ranked),
            error=error,
            ranked_source_ids=_source_ids(ranked),
            ranked_source_ids_complete=ranked_complete,
            generation_evidence=generation_evidence,
        )
    # Count task-worded refusals on every generating arm, alongside the reader's own signal.
    declined = _declined(result.answer, question)
    return AnswerOutcome(
        result.answer,
        (time.perf_counter() - latency_started) * 1_000,
        max((hit.score for hit in result.hits), default=0.0),
        tuple(hit.id for hit in result.hits),
        tuple(evidence_from_hit(hit) for hit in result.hits),
        abstained=result.abstained or declined,
        abstention_reason=(
            result.abstention_reason.value
            if result.abstention_reason is not None
            else (AbstentionReason.INSUFFICIENT_EVIDENCE.value if declined else None)
        ),
        ranked_source_ids=_source_ids(ranked),
        ranked_source_ids_complete=ranked_complete,
        generation_evidence=generation_evidence,
    )


def _source_ids(hits: Sequence[SearchHit]) -> tuple[str, ...]:
    return tuple(evidence_from_hit(hit).source_id or "" for hit in hits)


def _question_text(question: EvalQuestion) -> str:
    return "\n".join(str(part) for part in question.content if not isinstance(part, Path))


def cached_results(
    cache: ResponseCache | None,
    task: LoadedTask,
    unit: EvalUnit,
    *,
    arm: Arm = PRODUCT_ARM,
    predict_only: bool,
    log_samples: bool,
    answer_policy: AnswerPolicy | None = None,
) -> dict[tuple[str, str], SampleResult]:
    if cache is None:
        return {}
    results = {}
    for question in unit.questions:
        answer = cache.get(cache_task(task, arm), unit.unit_id, question.question_id)
        if answer is not None:
            outcome = AnswerOutcome(
                answer.prediction,
                0.0,
                answer.confidence,
                answer.memory_ids,
                answer.evidence,
                abstained=answer.abstained,
                abstention_reason=answer.abstention_reason,
                cached=True,
                ranked_source_ids=answer.ranked_source_ids or (),
                ranked_source_ids_complete=answer.ranked_source_ids is not None,
                generation_evidence=answer.generation_evidence,
                trace_id=answer.trace_id,
                answer_span_id=answer.answer_span_id,
                excerpt_evidence=answer.excerpt_evidence,
                excerpt_source_ids=tuple(item.memory_id for item in answer.excerpt_evidence),
                projection_evidence=answer.projection_evidence,
                projection_source_ids=tuple(item.memory_id for item in answer.projection_evidence),
            )
            results[(arm.name, question.question_id)] = build_sample_result(
                task,
                unit,
                question,
                outcome,
                ingest_failures=0,
                predict_only=predict_only,
                log_samples=log_samples,
                arm=arm,
                answer_policy=answer_policy,
            )
    return results


def cache_outcome(
    cache: ResponseCache | None,
    task: LoadedTask,
    unit: EvalUnit,
    question: EvalQuestion,
    outcome: AnswerOutcome | BaseException,
    ingest_failures: int,
    *,
    arm: Arm = PRODUCT_ARM,
) -> None:
    if (
        cache is None
        or ingest_failures
        or not isinstance(outcome, AnswerOutcome)
        or not outcome.prediction.strip()
        or outcome.retrieval_diagnostic_error is not None
        or (
            answers_through_ask(arm, task.spec.name)
            and retrieval_gold_ids(question.metadata)
            and not outcome.ranked_source_ids_complete
        )
    ):
        return
    cache.put(
        cache_task(task, arm),
        unit.unit_id,
        question.question_id,
        CachedAnswer(
            outcome.prediction,
            outcome.confidence,
            outcome.memory_ids,
            outcome.evidence,
            outcome.abstained,
            outcome.abstention_reason,
            outcome.ranked_source_ids if outcome.ranked_source_ids_complete else None,
            outcome.generation_evidence,
            outcome.trace_id,
            outcome.answer_span_id,
            outcome.excerpt_evidence,
            outcome.projection_evidence,
        ),
    )


def _candidate_count(unit: EvalUnit, question: EvalQuestion) -> int:
    """Count distinct sources a ranker could return for one question at its cutoff."""
    boundary = math.inf if question.cutoff_seconds is None else question.cutoff_seconds
    return bisect_right(unit._source_ends, boundary)


def build_sample_result(
    task: LoadedTask,
    unit: EvalUnit,
    question: EvalQuestion,
    outcome: AnswerOutcome | BaseException,
    *,
    ingest_failures: int,
    ingest_failure_details: tuple[FailureDetail, ...] = (),
    predict_only: bool,
    log_samples: bool,
    arm: Arm = PRODUCT_ARM,
    answer_policy: AnswerPolicy | None = None,
) -> SampleResult:
    memory_ids: tuple[str, ...]
    evidence: tuple[EvidenceInterval, ...]
    excerpt_source_ids: tuple[str, ...]
    excerpt_evidence: tuple[EvidenceInterval, ...]
    projection_source_ids: tuple[str, ...]
    projection_evidence: tuple[EvidenceInterval, ...]
    error_code: str | None
    error_detail: FailureDetail | None
    retrieval_diagnostic_error: FailureDetail | None = None
    ranked_source_ids: tuple[str, ...] = ()
    ranked_source_ids_complete = False
    if isinstance(outcome, BaseException):
        prediction, latency_ms, confidence, memory_ids, evidence, cached = (
            "",
            0.0,
            0.0,
            (),
            (),
            False,
        )
        excerpt_source_ids, excerpt_evidence = (), ()
        projection_source_ids, projection_evidence = (), ()
        error_detail = failure_detail(outcome)
        error_code = error_detail.code
        abstained = False
        abstention_reason = None
    else:
        prediction = outcome.prediction
        latency_ms = outcome.latency_ms
        confidence = outcome.confidence
        memory_ids = outcome.memory_ids
        evidence = outcome.evidence
        excerpt_source_ids = outcome.excerpt_source_ids
        excerpt_evidence = outcome.excerpt_evidence
        projection_source_ids = outcome.projection_source_ids
        projection_evidence = outcome.projection_evidence
        cached = outcome.cached
        ranked_source_ids = outcome.ranked_source_ids
        ranked_source_ids_complete = outcome.ranked_source_ids_complete
        error_detail = None if outcome.error is None else failure_detail(outcome.error)
        retrieval_diagnostic_error = (
            None
            if outcome.retrieval_diagnostic_error is None
            else failure_detail(outcome.retrieval_diagnostic_error)
        )
        error_code = None if error_detail is None else error_detail.code
        abstained = outcome.abstained
        abstention_reason = outcome.abstention_reason
    choices = tuple(
        str(value) for value in cast(Sequence[object], question.metadata.get("choices", ()))
    )
    parsed = parse_choice(prediction, choices)
    metrics, score, matched = _score(
        task.spec.name,
        question,
        prediction,
        parsed,
        ranked_source_ids,
        predict_only=predict_only,
        arm=arm,
        retrieval_available=(
            arm.retrieves and ranked_source_ids_complete and retrieval_diagnostic_error is None
        ),
        answer_failed=error_code is not None,
    )
    labelled_sources = set(retrieval_gold_ids(question.metadata))
    return SampleResult(
        task=task.spec.name,
        benchmark=task.spec.benchmark,
        dataset_sha256=task.dataset_sha256,
        evaluation_sha256=task.evaluation_sha256,
        unit_id=unit.unit_id,
        question_id=question.question_id,
        prediction=prediction,
        parsed_choice=parsed,
        score=score,
        exact_match=matched,
        latency_ms=latency_ms,
        confidence=confidence,
        memory_ids=memory_ids,
        candidate_count=_candidate_count(unit, question),
        ingest_failure_count=ingest_failures,
        ingest_failures=ingest_failure_details,
        error_code=error_code,
        error_reason=None if error_detail is None else error_detail.reason,
        error_stage=None if error_detail is None else error_detail.stage,
        error_cause_type=None if error_detail is None else error_detail.cause_type,
        error_message=None if error_detail is None else error_detail.message,
        retrieval_diagnostic_error=retrieval_diagnostic_error,
        abstained=abstained,
        abstention_reason=abstention_reason,
        cached=cached,
        metadata=question.metadata,
        prompt=tuple(str(part) for part in question.content) if log_samples else None,
        source_question=question.source_question if log_samples else None,
        references=question.references if log_samples else None,
        evidence=evidence,
        excerpt_source_ids=excerpt_source_ids,
        excerpt_evidence=excerpt_evidence,
        projection_source_ids=projection_source_ids,
        projection_evidence=projection_evidence,
        ref_at_300=(
            _reference_grounding(task, unit, question, evidence) if arm.generates else None
        ),
        metrics=metrics,
        scorer_protocol=scorer_protocol(task.spec.name),
        arm=arm.name,
        answer_policy=(
            task_answer_policy(task.spec.name, answer_policy)
            if requests_answer_policy(arm, task.spec.name)
            else None
        ),
        retrieval_candidates=len(ranked_source_ids),
        ranked_source_ids=tuple(ranked_source_ids),
        ranked_source_ids_complete=ranked_source_ids_complete,
        generation_evidence=(
            None if isinstance(outcome, BaseException) else outcome.generation_evidence
        ),
        input_source_ids=tuple(
            dict.fromkeys(
                item.source_id
                for item in unit.memories
                if item.source_id in labelled_sources
                and (question.cutoff_seconds is None or memory_end(item) <= question.cutoff_seconds)
            )
        ),
        trace_id=None if isinstance(outcome, BaseException) else outcome.trace_id,
        answer_span_id=None if isinstance(outcome, BaseException) else outcome.answer_span_id,
    )


def _score(
    task_name: str,
    question: EvalQuestion,
    prediction: str,
    parsed_choice: str | None,
    ranked_source_ids: Sequence[str],
    *,
    predict_only: bool,
    arm: Arm = PRODUCT_ARM,
    retrieval_available: bool = True,
    answer_failed: bool = False,
) -> tuple[Mapping[str, float], float | None, float | None]:
    if predict_only:
        return {}, None, None
    metrics = local_scores(
        task_name,
        score_kind=question.score_kind,
        prediction=prediction,
        parsed_choice=parsed_choice,
        expected_choice=question.expected_choice,
        references=question.references,
        question=question.source_question,
        metadata=question.metadata,
        evidence_source_ids=tuple(ranked_source_ids),
    )
    metrics = _arm_metrics(metrics, arm, retrieval_available=retrieval_available)
    if answer_failed:
        failed = finalize_scores(
            task_name,
            {
                **metrics,
                sample_primary_metric(task_name): 0.0,
                **({"exact_match": 0.0} if "exact_match" in metrics else {}),
            },
        )
        return failed, 0.0, failed.get("exact_match")
    score = metrics.get(sample_primary_metric(task_name), metrics.get("token_f1"))
    return metrics, score, metrics.get("exact_match")


def _arm_metrics(
    metrics: Mapping[str, float], arm: Arm, *, retrieval_available: bool
) -> dict[str, float]:
    diagnostic = ("retrieval_", "joint_")
    return {
        name: value
        for name, value in metrics.items()
        if (retrieval_available or not name.startswith(diagnostic))
        and (arm.generates or name.startswith(diagnostic))
    }


def _reference_grounding(
    task: LoadedTask,
    unit: EvalUnit,
    question: EvalQuestion,
    evidence: Sequence[EvidenceInterval],
) -> float | None:
    if task.spec.benchmark != "MM-Lifelong":
        return None
    reference = question.metadata.get("reference_intervals")
    ends = tuple(item.end_seconds for item in unit.memories if item.end_seconds is not None)
    if not isinstance(reference, Sequence) or isinstance(reference, str | bytes) or not ends:
        return None
    try:
        expected = tuple((float(interval[0]), float(interval[1])) for interval in reference)
    except (IndexError, TypeError, ValueError):
        return None
    predicted = tuple(
        (item.start_seconds, item.end_seconds)
        for item in evidence
        if item.start_seconds is not None and item.end_seconds is not None
    )
    return _ref_at_n(predicted, expected, total_seconds=max(ends), bucket_size=300.0)


def _ref_at_n(
    predicted: Sequence[tuple[float, float]],
    expected: Sequence[tuple[float, float]],
    *,
    total_seconds: float,
    bucket_size: float,
) -> float:
    """Official MM-Lifelong quantized temporal IoU."""
    if not math.isfinite(total_seconds) or total_seconds <= 0:
        raise ValueError("total_seconds must be positive and finite")
    if not math.isfinite(bucket_size) or bucket_size <= 0:
        raise ValueError("bucket_size must be positive and finite")

    def buckets(intervals: Sequence[tuple[float, float]]) -> set[int]:
        values: set[int] = set()
        for start, end in intervals:
            start = max(0.0, start)
            end = min(total_seconds, end)
            if start >= end:
                continue
            first = int(start // bucket_size)
            last = int((end - 1e-9) // bucket_size)
            values.update(range(first, last + 1))
        return values

    predicted_buckets = buckets(predicted)
    expected_buckets = buckets(expected)
    if not predicted_buckets and not expected_buckets:
        return 0.0
    return len(predicted_buckets & expected_buckets) / len(predicted_buckets | expected_buckets)
