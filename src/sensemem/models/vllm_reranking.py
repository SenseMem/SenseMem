"""HTTP adapter for vLLM's text and multimodal score endpoint."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from pydantic import ValidationError as PydanticValidationError

from sensemem._telemetry import (
    mark_model_requests,
    record_model_provenance,
    record_model_request_id,
    record_model_usage,
)
from sensemem._validation import nonempty_text, optional_text, positive_int, server_base_url
from sensemem.exceptions import ModelError, ValidationError
from sensemem.models._concurrency import LifecycleGate, ordered_calls
from sensemem.models._media import asset_url_part
from sensemem.models._openai_protocol import http_status_reason
from sensemem.models.base import ModelInput, _modalities
from sensemem.models.reranking import rerank_with_media_fusion, reranking_inputs
from sensemem.types import Modality

if TYPE_CHECKING:
    import httpx2

_CAPABILITIES = frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO})


class _ScoreResult(BaseModel):
    model_config = ConfigDict(strict=True)

    index: int = Field(ge=0)
    score: FiniteFloat


class _ScoreUsage(BaseModel):
    model_config = ConfigDict(strict=True)

    prompt_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class _ScoreResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    data: list[_ScoreResult]
    id: str | None = None
    model: str | None = None
    usage: _ScoreUsage | None = None


@dataclass
class _RequestUsage:
    requests: int = 0
    reported: int = 0
    input_tokens: int = 0
    total_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class VLLMReranker:
    """Score via ``<base_url>/score`` and restore input-order scores.

    Model loading, revision pinning, templates, context limits, and media preprocessing
    belong to the server. The owning Memory closes the HTTP client, including an injected one.
    Calls may run concurrently; closing waits for active calls and rejects new ones.
    HTTP batches share a bounded worker pool across calls.
    Optional text/media fusion refines a bounded shortlist using probability logits.
    """

    def __init__(
        self,
        client: httpx2.Client | None = None,
        *,
        model_id: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        batch_size: int = 32,
        request_concurrency: int = 32,
        modalities: Iterable[Modality] = _CAPABILITIES,
        media_candidates: int | None = None,
        media_weight: float = 0.5,
    ) -> None:
        self._model_id = nonempty_text(model_id, "model_id")
        self._url = server_base_url(base_url) + "/score"
        self._api_key = optional_text(api_key, "api_key")
        self._batch_size = positive_int(batch_size, "batch_size")
        self._request_concurrency = positive_int(request_concurrency, "request_concurrency")
        self._capabilities = _modalities(modalities, "reranking")
        self._media_candidates = (
            None if media_candidates is None else positive_int(media_candidates, "media_candidates")
        )
        if (
            isinstance(media_weight, bool)
            or not isinstance(media_weight, (int, float))
            or not math.isfinite(media_weight)
            or not 0 < media_weight <= 1
        ):
            raise ValidationError("media_weight must be in (0, 1]")
        self._media_weight = float(media_weight)
        if not self._capabilities or self._capabilities - _CAPABILITIES:
            raise ValidationError("reranking modalities must contain only text, image, or video")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValidationError("timeout must be a positive finite number")
        self._timeout = float(timeout)
        if client is None:
            try:
                import httpx2
            except ImportError:
                raise ModelError(
                    "HTTP transport is unavailable; install SenseMem with the openai extra",
                    stage="reranking",
                ) from None
            client = httpx2.Client()
        self._client = client
        self._workers = ThreadPoolExecutor(
            max_workers=self._request_concurrency, thread_name_prefix="sensemem-reranking"
        )
        self._gate = LifecycleGate()

    @property
    def reranking_capabilities(self) -> frozenset[Modality]:
        return self._capabilities

    @property
    def reranking_model(self) -> str:
        return self._model_id

    def rerank(self, query: ModelInput, documents: Sequence[ModelInput]) -> tuple[float, ...]:
        batch = reranking_inputs(query, documents, self._capabilities)
        if not batch:
            self._gate.require_open("reranking backend is closed", stage="reranking")
            mark_model_requests(0, token_usage_expected=0)
            return ()
        usage = _RequestUsage()
        with self._gate.enter("reranking backend is closed", stage="reranking"):
            try:
                if self._media_candidates is None:
                    return self._score(query, batch, usage)
                return rerank_with_media_fusion(
                    query,
                    batch,
                    score_fn=lambda q, docs: self._score(q, docs, usage),
                    media_candidates=self._media_candidates,
                    media_weight=self._media_weight,
                )
            finally:
                if usage.requests > 0:
                    record_model_usage(
                        input_tokens=usage.input_tokens if usage.reported else None,
                        output_tokens=0,
                        total_tokens=usage.total_tokens if usage.reported else None,
                        request_count=usage.requests,
                        expected_requests=usage.requests,
                        reported_requests=usage.reported,
                    )

    def _score(
        self, query: ModelInput, batch: Sequence[ModelInput], usage: _RequestUsage
    ) -> tuple[float, ...]:
        import httpx2

        query_payload = _score_input(query, {})
        headers = {} if self._api_key is None else {"Authorization": f"Bearer {self._api_key}"}

        def score_chunk(start: int) -> tuple[float, ...]:
            chunk = batch[start : start + self._batch_size]
            cache: dict[str, str] = {}
            payload = {
                "model": self._model_id,
                "queries": query_payload,
                "documents": [_score_input(document, cache) for document in chunk],
            }
            with usage.lock:
                usage.requests += 1
                mark_model_requests(usage.requests)
            try:
                response = self._client.post(
                    self._url, json=payload, headers=headers, timeout=self._timeout
                )
            except httpx2.TimeoutException:
                raise ModelError(
                    "reranking request timed out", reason="timeout", stage="reranking"
                ) from None
            except httpx2.RequestError:
                raise ModelError(
                    "reranking connection failed", reason="connection_failed", stage="reranking"
                ) from None
            return _response_scores(response, len(chunk), usage)

        chunks = ordered_calls(
            tuple(partial(score_chunk, start) for start in range(0, len(batch), self._batch_size)),
            concurrency=self._request_concurrency,
            executor=self._workers,
        )
        return tuple(score for chunk in chunks for score in chunk)

    def close(self) -> None:
        def shutdown() -> None:
            self._workers.shutdown(wait=True)
            if not self._client.is_closed:
                self._client.close()

        self._gate.close(shutdown)


def _score_input(value: ModelInput, cache: dict[str, str]) -> str | dict[str, object]:
    if not value.assets:
        return value.text
    parts: list[dict[str, object]] = (
        [] if not value.text else [{"type": "text", "text": value.text}]
    )
    try:
        parts.extend(asset_url_part(asset, cache) for asset in value.assets)
    except ModelError as error:
        error.stage = "reranking"
        raise
    return {"content": parts}


def _response_scores(
    response: httpx2.Response, count: int, usage: _RequestUsage
) -> tuple[float, ...]:
    request_id = response.headers.get("x-request-id")
    if request_id:
        record_model_request_id(request_id)
    if not response.is_success:
        raise ModelError(
            "reranking request failed",
            reason=http_status_reason(response.status_code),
            stage="reranking",
        )
    try:
        result = _ScoreResponse.model_validate_json(response.content)
    except PydanticValidationError:
        raise ModelError(
            "reranking response was invalid", reason="response_invalid", stage="reranking"
        ) from None
    if len(result.data) != count or {row.index for row in result.data} != set(range(count)):
        raise ModelError(
            "reranking response indices were invalid", reason="response_invalid", stage="reranking"
        )
    if result.id:
        record_model_request_id(result.id)
    record_model_provenance(response_model=result.model, system_fingerprint=None)
    if result.usage is not None:
        with usage.lock:
            usage.reported += 1
            usage.input_tokens += result.usage.prompt_tokens
            usage.total_tokens += result.usage.total_tokens
    return tuple(row.score for row in sorted(result.data, key=lambda row: row.index))
