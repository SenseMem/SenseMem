"""Pure input and output validation shared by reranking backends and the kernel."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from sensemem.exceptions import ModelError, ValidationError
from sensemem.models.base import ModelInput
from sensemem.prompts import reranking as prompts
from sensemem.types import Modality


def reranking_inputs(
    query: ModelInput, documents: Sequence[ModelInput], capabilities: frozenset[Modality]
) -> tuple[ModelInput, ...]:
    if not isinstance(query, ModelInput):
        raise ValidationError("reranking query must be a ModelInput")
    if isinstance(documents, (str, bytes)):
        raise ValidationError("documents must be a sequence of ModelInput values")
    try:
        batch = tuple(documents)
    except TypeError:
        raise ValidationError("documents must be a sequence of ModelInput values") from None
    if any(not isinstance(document, ModelInput) for document in batch):
        raise ValidationError("documents must be a sequence of ModelInput values")
    if any(value.modalities - capabilities for value in (query, *batch)):
        raise ValidationError("reranking input contains an unsupported modality")
    return batch


def reranking_scores(values: object, expected_count: int) -> tuple[float, ...]:
    """Validate the model boundary before scores can change a source's position."""
    if not isinstance(values, (list, tuple)) or len(values) != expected_count:
        raise ModelError(
            "reranking model returned the wrong number of scores",
            reason="response_invalid",
            stage="reranking",
        )
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ModelError(
            "reranking model returned invalid scores", reason="response_invalid", stage="reranking"
        )
    try:
        scores = tuple(float(value) for value in values)
    except OverflowError:
        raise ModelError(
            "reranking model returned invalid scores", reason="response_invalid", stage="reranking"
        ) from None
    if any(not math.isfinite(value) for value in scores):
        raise ModelError(
            "reranking model returned non-finite scores",
            reason="response_invalid",
            stage="reranking",
        )
    return scores


def rerank_with_media_fusion(
    query: ModelInput,
    batch: Sequence[ModelInput],
    *,
    score_fn: Callable[[ModelInput, Sequence[ModelInput]], tuple[float, ...]],
    media_candidates: int,
    media_weight: float,
) -> tuple[float, ...]:
    """Score text first, then refine a top shortlist of media-bearing items in logit space."""
    text_query = ModelInput(text=query.text or prompts.MEDIA_QUERY_FALLBACK)
    scores = list(
        score_fn(
            text_query,
            tuple(ModelInput(text=row.text or prompts.MEDIA_DOCUMENT_FALLBACK) for row in batch),
        )
    )
    media_indices = [index for index, row in enumerate(batch) if row.assets or query.assets]
    textful = sorted(
        (index for index in media_indices if batch[index].text.strip()),
        key=lambda index: (-scores[index], index),
    )
    textless = [index for index in media_indices if not batch[index].text.strip()]
    if not textful:
        eligible = textless[:media_candidates]
    elif textless and media_candidates >= 2:
        textless_quota = min(len(textless), media_candidates // 2)
        textful_quota = min(len(textful), media_candidates - textless_quota)
        eligible = [*textful[:textful_quota], *textless[:textless_quota]]
        if len(eligible) < media_candidates:
            used = set(eligible)
            eligible.extend(index for index in (*textful, *textless) if index not in used)
            eligible = eligible[:media_candidates]
    else:
        eligible = textful[:media_candidates]
    if eligible:
        from opentelemetry.trace import get_current_span

        get_current_span().set_attribute("sensemem.reranking.media_candidates", len(eligible))
        refined = score_fn(query, tuple(batch[index] for index in eligible))
        for index, value in zip(eligible, refined, strict=True):
            if not 0 <= scores[index] <= 1 or not 0 <= value <= 1:
                raise ModelError(
                    "fusion requires probability scores",
                    reason="response_invalid",
                    stage="reranking",
                )
            if not batch[index].text.strip():
                scores[index] = value
                continue
            base = min(max(scores[index], 1e-7), 1 - 1e-7)
            media = min(max(value, 1e-7), 1 - 1e-7)
            logit = (1 - media_weight) * math.log(base / (1 - base)) + media_weight * math.log(
                media / (1 - media)
            )
            scores[index] = 1 / (1 + math.exp(-logit))
    return tuple(scores)
