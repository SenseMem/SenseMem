"""Stable transport error envelopes shared by REST, MCP, and the CLI.

Envelope types and message/status lookup stay FastAPI-free so MCP and the CLI can import this
module without the optional `server` extra. FastAPI/Starlette objects are imported lazily inside
the HTTP helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel

from sensemem.exceptions import SenseMemError, ValidationError

if TYPE_CHECKING:
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from starlette.exceptions import HTTPException

_LOGGER = logging.getLogger(__name__)
_RETRY_AFTER_SECONDS = "1"
# Subjects for these codes describe server state, not caller input, so an unauthenticated client
# gets the code, reason, and stage without the local path or row the failure names.
_PRIVATE_SUBJECT_CODES = frozenset({"index_unavailable", "internal_error", "storage_error"})

# One message per code, shared by REST and MCP so the two surfaces cannot drift apart. A raise
# site's own message always wins; this is only what a bare raise says.
MESSAGE_BY_CODE: Mapping[str, str] = {
    "validation_error": "input is invalid",
    "memory_not_found": "memory does not exist",
    "identity_not_found": "identity does not exist",
    "model_error": "model operation failed",
    "model_output_truncated": "model operation failed",
    "storage_error": "memory storage is unavailable",
    "index_unavailable": "memory index is unavailable",
}

# Classify known reasons consistently across endpoints; unclassified errors use STATUS_BY_CODE.
REASON_STATUS: Mapping[str, int] = {
    "memory_not_found": int(HTTPStatus.NOT_FOUND),
    "identity_not_found": int(HTTPStatus.NOT_FOUND),
    # The request body and one inline media value are the same condition seen from two sides, and
    # both are fixed by sending less, so both say 413 rather than blaming the provider with 502.
    "payload_too_large": int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
    "context_length_exceeded": int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
    "input_invalid": int(HTTPStatus.UNPROCESSABLE_ENTITY),
    "unknown_field": int(HTTPStatus.UNPROCESSABLE_ENTITY),
    "unsupported_modality": int(HTTPStatus.UNPROCESSABLE_ENTITY),
    "unexpected": int(HTTPStatus.INTERNAL_SERVER_ERROR),
    "schema_unsupported": int(HTTPStatus.INTERNAL_SERVER_ERROR),
    # Repeating a database/IO failure or a call on a closed/forked instance does not fix it.
    "io_failed": int(HTTPStatus.INTERNAL_SERVER_ERROR),
    "instance_unusable": int(HTTPStatus.INTERNAL_SERVER_ERROR),
    "backend_not_configured": int(HTTPStatus.NOT_IMPLEMENTED),
    "auth_failed": int(HTTPStatus.BAD_GATEWAY),
    "quota_exhausted": int(HTTPStatus.BAD_GATEWAY),
    "request_rejected": int(HTTPStatus.BAD_GATEWAY),
    "response_invalid": int(HTTPStatus.BAD_GATEWAY),
    "output_truncated": int(HTTPStatus.BAD_GATEWAY),
    "asset_unavailable": int(HTTPStatus.BAD_GATEWAY),
    "asset_changed": int(HTTPStatus.BAD_GATEWAY),
    "model_failed": int(HTTPStatus.BAD_GATEWAY),
    "model_refused": int(HTTPStatus.BAD_GATEWAY),
    # Retryable reasons use 503 and Retry-After.
    "connection_failed": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "capacity_exceeded": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "timeout": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "rate_limited": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "provider_unavailable": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "data_dir_in_use": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "flush_failed": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "index_missing": int(HTTPStatus.SERVICE_UNAVAILABLE),
}
# Defaults for errors without a classified reason.
STATUS_BY_CODE: Mapping[str, int] = {
    "sensemem_error": int(HTTPStatus.INTERNAL_SERVER_ERROR),
    "internal_error": int(HTTPStatus.INTERNAL_SERVER_ERROR),
    "validation_error": int(HTTPStatus.UNPROCESSABLE_ENTITY),
    "memory_not_found": int(HTTPStatus.NOT_FOUND),
    "identity_not_found": int(HTTPStatus.NOT_FOUND),
    "model_error": int(HTTPStatus.BAD_GATEWAY),
    "model_output_truncated": int(HTTPStatus.BAD_GATEWAY),
    "storage_error": int(HTTPStatus.SERVICE_UNAVAILABLE),
    "index_unavailable": int(HTTPStatus.SERVICE_UNAVAILABLE),
}


class ErrorIssue(BaseModel):
    """One invalid request field."""

    location: tuple[str | int, ...]
    message: str
    type: str


class ErrorEnvelope(BaseModel):
    """The one error shape emitted by REST and MCP."""

    code: str
    reason: str | None = None
    retryable: bool = False
    stage: str | None = None
    subject: str | None = None
    message: str
    trace_id: str
    issues: tuple[ErrorIssue, ...] = ()


ERROR_ENVELOPE_FIELDS: frozenset[str] = frozenset(ErrorEnvelope.model_fields)


def error_message(error: SenseMemError) -> str:
    """Return the author-written message, or the code's default when the raise site gave none."""
    default = MESSAGE_BY_CODE.get(error.code)
    # An unmapped public code is a SenseMem bug, not caller-actionable detail. REST pairs this
    # message with HTTP 500 and MCP emits the same string.
    return "memory operation failed" if default is None else (str(error) or default)


def error_envelope(
    code: str,
    message: str,
    *,
    reason: str | None = None,
    retryable: bool = False,
    stage: str | None = None,
    subject: str | None = None,
    issues: Sequence[ErrorIssue] = (),
    trace_id: str | None = None,
) -> ErrorEnvelope:
    """Build the canonical error envelope shared across transports."""
    return ErrorEnvelope(
        code=code,
        reason=reason,
        retryable=retryable,
        stage=stage,
        subject=subject,
        message=message,
        trace_id=trace_id or _trace_id(),
        issues=tuple(issues),
    )


def exception_envelope(
    error: Exception,
    *,
    redact_private_subject: bool = True,
    unexpected_message: str = "the request failed unexpectedly",
    log_label: str = "API",
    logger: logging.Logger = _LOGGER,
) -> ErrorEnvelope:
    """Map an operation failure to the canonical error envelope."""
    if isinstance(error, SenseMemError):
        return error_envelope(
            error.code,
            error_message(error),
            reason=error.reason,
            retryable=error.retryable,
            stage=error.stage,
            subject=(
                None
                if redact_private_subject and error.code in _PRIVATE_SUBJECT_CODES
                else error.subject
            ),
        )
    trace_id = _trace_id()
    logger.error(
        "unhandled %s error (%s)",
        log_label,
        type(error).__name__,
        extra={"trace_id": trace_id},
    )
    return error_envelope(
        "internal_error",
        unexpected_message,
        reason="unexpected",
        trace_id=trace_id,
    )


def error_responses(*status_codes: int) -> dict[int | str, dict[str, object]]:
    """Expose the shared error envelope in OpenAPI."""
    return {code: {"model": ErrorEnvelope} for code in status_codes}


def register_error_handlers(app: FastAPI) -> None:
    """Make framework, public, and unexpected failures share one envelope."""
    from fastapi.exceptions import RequestValidationError
    from starlette.exceptions import HTTPException

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(
        _request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        issues = tuple(
            ErrorIssue(
                location=tuple(issue["loc"]),
                message=issue["msg"],
                type=issue["type"],
            )
            for issue in error.errors()
        )
        return error_response(
            int(HTTPStatus.UNPROCESSABLE_ENTITY),
            ValidationError.code,
            "request validation failed",
            reason="input_invalid",
            issues=issues,
        )

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, error: HTTPException) -> JSONResponse:
        code, message = _http_error(error.status_code)
        return error_response(error.status_code, code, message, headers=error.headers)

    @app.exception_handler(SenseMemError)
    async def public_error(_request: Request, error: SenseMemError) -> JSONResponse:
        return exception_response(error)

    @app.exception_handler(Exception)
    async def unexpected_error(_request: Request, error: Exception) -> JSONResponse:
        return exception_response(error)


def exception_response(error: Exception) -> JSONResponse:
    """Map an operation failure to the stable REST envelope, including during SSE."""
    from fastapi.responses import JSONResponse

    envelope = exception_envelope(error)
    if isinstance(error, SenseMemError):
        status_code = _public_status(error)
        headers = (
            {"Retry-After": _RETRY_AFTER_SECONDS}
            if status_code == int(HTTPStatus.SERVICE_UNAVAILABLE) and error.retryable
            else None
        )
    else:
        status_code = int(HTTPStatus.INTERNAL_SERVER_ERROR)
        headers = None
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=headers,
    )


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    reason: str | None = None,
    retryable: bool = False,
    stage: str | None = None,
    subject: str | None = None,
    issues: Sequence[ErrorIssue] = (),
    headers: Mapping[str, str] | None = None,
    trace_id: str | None = None,
) -> JSONResponse:
    from fastapi.responses import JSONResponse

    body = error_envelope(
        code,
        message,
        reason=reason,
        retryable=retryable,
        stage=stage,
        subject=subject,
        issues=issues,
        trace_id=trace_id,
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


def _public_status(error: SenseMemError) -> int:
    if error.reason is not None:
        status_code = REASON_STATUS.get(error.reason)
        if status_code is not None:
            return status_code
    return STATUS_BY_CODE.get(error.code, int(HTTPStatus.INTERNAL_SERVER_ERROR))


def _http_error(status_code: int) -> tuple[str, str]:
    if status_code == int(HTTPStatus.NOT_FOUND):
        return "not_found", "route does not exist"
    if status_code == int(HTTPStatus.METHOD_NOT_ALLOWED):
        return "method_not_allowed", "method is not allowed for this route"
    return "http_error", "the HTTP request could not be completed"


def _trace_id() -> str:
    return f"trace_{uuid4().hex}"
