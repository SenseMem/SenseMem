"""The SenseMem product command line: one process, one operation, one JSON document.

Every command dispatches to the converged Memory operation of the same name, or to the /v1 route
a running owner already serves. Composition is never implicit: exactly one of --app, --config,
or --url must be given.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import Field, asdict, replace
from datetime import datetime
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import ClassVar, Protocol, TextIO, TypeAlias, cast
from urllib.parse import quote, urlencode, urlparse

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from sensemem.api.client import JsonDocument as _Document
from sensemem.api.client import RemoteFailure, request_json
from sensemem.api.content import StrictModel, decode_input_part
from sensemem.api.errors import error_envelope
from sensemem.api.responses import (
    BackfillReportResponse,
    BreakerSnapshotResponse,
    ChannelSliceResponse,
    ClockReportResponse,
    ContextAskResponse,
    EventSpanResponse,
    EvidenceRetentionResponse,
    MemoryResponse,
    RecallHitResponse,
    RevocationReportResponse,
    SalienceSnapshotResponse,
    SearchHitResponse,
    StatsResponse,
    channel_slice_response,
    claim_view_response,
    evidence_flush_response,
    plugin_execution_response,
    plugin_manifest_response,
)
from sensemem.api.schemas import ClaimDraftInput, StreamFrameRequest
from sensemem.configuration import MemorySpec, build_memory_composition
from sensemem.content import ContentAtom, ContentInput
from sensemem.exceptions import (
    RETRYABLE_REASONS,
    IndexUnavailableError,
    MemoryNotFoundError,
    ModelError,
    ModelOutputTruncatedError,
    SenseMemError,
    StorageError,
    ValidationError,
)
from sensemem.infrastructure.local._lock import DataDirectoryInUseError, DataDirectoryLock
from sensemem.kernel.contracts import declared_capabilities
from sensemem.memory import Memory
from sensemem.plugin_abi import AssociativeQuery, ClaimStatus, TriggerTier, json_ready_value
from sensemem.records import MemoryRecord, SearchHit
from sensemem.settings import MemorySettings
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.types import MemoryCategory


class _DataclassInstance(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[object]]]


class _LocalCommand(Protocol):
    def __call__(self, memory: Memory, arguments: argparse.Namespace, /) -> _Document: ...


class _RemoteCommand(Protocol):
    def __call__(self, arguments: argparse.Namespace, /) -> tuple[str, str, _Document | None]: ...


PROGRAM = "sensemem"
CONFIGURATION_ERROR = "configuration_error"
INTERRUPT_EXIT_CODE = 130
EXIT_CODES: Mapping[str, int] = {
    ValidationError.code: 3,
    MemoryNotFoundError.code: 4,
    ModelError.code: 6,
    StorageError.code: 7,
    IndexUnavailableError.code: 8,
    CONFIGURATION_ERROR: 10,
    ModelOutputTruncatedError.code: 11,
}
DATA_DIR_IN_USE_EXIT_CODE = 9
DOCTOR = "doctor"
_QUERY_METAVAR: Mapping[str, str] = {
    "add": "TEXT",
    "search": "QUERY",
    "ask": "QUESTION",
}
_DEFAULT_REMOTE_TIMEOUT_SECONDS = 30.0
_TUNING: tuple[str, ...] = (
    "minimum_relevance",
    "ambiguity_margin",
    "decay_half_life_days",
)
_STDIN = "-"
_TRIGGER_TIERS: tuple[TriggerTier, ...] = (
    "hot_path",
    "seal_time",
    "idle_backfill",
    "lazy_read_time",
)
_CLAIM_STATUSES: tuple[ClaimStatus, ...] = (
    "active",
    "contested",
    "pending_confirmation",
    "retracted",
    "plugin_revoked",
)
_SECRET_KEY_PARTS: tuple[str, ...] = (
    "api_key",
    "token",
    "secret",
    "password",
    "authorization",
)

_Atom: TypeAlias = tuple[str, str]


class _Stdin:
    """Per-invocation stdin claim state so stdin can be consumed at most once."""

    def __init__(self) -> None:
        self._consumed = False

    def claim(self) -> TextIO:
        if self._consumed:
            raise ValidationError("standard input can only be read once per invocation")
        if sys.stdin.isatty():
            raise ValidationError("no content was supplied and standard input is a terminal")
        self._consumed = True
        return sys.stdin

    def read(self) -> str:
        return self.claim().read()


def _stdin(arguments: argparse.Namespace) -> _Stdin:
    state = vars(arguments).get("_stdin")
    if state is None:
        state = _Stdin()
        arguments._stdin = state
    return cast("_Stdin", state)


class _ContextInput(StrictModel):
    context: ObservationContext


class _ScopeInput(StrictModel):
    scope: RetrievalScope


class _CompositionError(Exception):
    """A composition or transport condition the CLI itself owns, reported as exit 10."""

    def __init__(self, message: str, *, reason: str, subject: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.subject = subject


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit status."""
    arguments = _parser().parse_args(None if argv is None else list(argv))
    arguments._stdin = _Stdin()
    try:
        document = _dispatch(arguments)
    except KeyboardInterrupt:
        print(f"{PROGRAM}: interrupted", file=sys.stderr)
        return INTERRUPT_EXIT_CODE
    except RemoteFailure as error:
        return _forward(error.envelope)
    except _CompositionError as error:
        return _fail(CONFIGURATION_ERROR, str(error), reason=error.reason, subject=error.subject)
    except SenseMemError as error:
        return _fail(
            error.code,
            str(error) or error.code,
            reason=error.reason,
            retryable=error.retryable,
            stage=error.stage,
            subject=error.subject,
        )
    except Exception as error:
        message = f"unexpected {type(error).__name__}"
        return _fail("internal_error", message, reason="unexpected")
    json.dump(document, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


def _dispatch(arguments: argparse.Namespace) -> _Document:
    _reject_duplicate_content(arguments)
    composition = _describe_composition(arguments)
    if arguments.explain_composition:
        return composition
    if not arguments.quiet:
        print(json.dumps(_redact_secrets(composition), ensure_ascii=False), file=sys.stderr)
    if arguments.url is not None:
        return _run_remote(arguments)
    if arguments.command == DOCTOR:
        return _doctor(arguments, composition)
    with _open_memory(arguments) as memory:
        return _LOCAL[arguments.command](memory, arguments)


# Composition


def _describe_composition(arguments: argparse.Namespace) -> _Document:
    """Validate composition options and describe the selected runtime before opening it."""
    if arguments.url is None and arguments.timeout is not None:
        raise _CompositionError(
            "--timeout applies only to --url compositions",
            reason="option_not_applicable",
            subject="--timeout",
        )
    if arguments.config is None:
        _reject_config_only_options(arguments)
    if arguments.app is None and arguments.config is None and arguments.url is None:
        raise _CompositionError(
            "no composition was given; pass exactly one of --app MODULE:ATTR, "
            "--config JSON_OR_PATH, or --url URL. There is no default and no environment fallback.",
            reason="composition_missing",
        )
    if arguments.url is not None:
        parsed = urlparse(arguments.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise _CompositionError(
                "--url must use http:// or https:// with a host",
                reason="url_invalid",
                subject="--url",
            )
        return {
            "source": f"--url {arguments.url}",
            "url": arguments.url,
            "timeout_seconds": _remote_timeout(arguments),
        }
    if arguments.app is not None:
        module_name, attribute = _application_target(arguments.app)
        return {
            "source": f"--app {arguments.app}",
            "data_dir": None,
            "app": {"module": module_name, "attribute": attribute},
        }
    spec = _resolved_memory_spec(arguments)
    return {
        "source": "--config",
        "data_dir": str(spec.data_dir.expanduser().resolve()),
        "config": spec.model_dump(mode="json"),
    }


def _reject_config_only_options(arguments: argparse.Namespace) -> None:
    given = [
        f"--{name.replace('_', '-')}"
        for name in ("data_dir", *_TUNING)
        if getattr(arguments, name) != _MEMORY_DEFAULTS[name]
    ]
    if given:
        owner = "the application" if arguments.app is not None else "the running owner"
        raise _CompositionError(
            f"{', '.join(given)} apply to --config compositions; {owner} owns them here",
            reason="option_not_applicable",
            subject=given[0],
        )


def _resolved_memory_spec(arguments: argparse.Namespace) -> MemorySpec:
    with _composing("--config"):
        raw = _json_source(arguments.config, _stdin(arguments))
        if not isinstance(raw, dict):
            raise ValidationError("--config must decode to a JSON object")
        spec_dict: dict[str, object] = dict(raw)
        if arguments.data_dir != _MEMORY_DEFAULTS["data_dir"]:
            spec_dict["data_dir"] = arguments.data_dir
        raw_settings = spec_dict.get("settings")
        settings_dict: dict[str, object] = (
            dict(raw_settings) if isinstance(raw_settings, Mapping) else {}
        )
        for name in _TUNING:
            val = getattr(arguments, name)
            if val != _MEMORY_DEFAULTS[name]:
                settings_dict[name] = val
        if settings_dict:
            spec_dict["settings"] = settings_dict
        try:
            return MemorySpec.model_validate(spec_dict)
        except PydanticValidationError as error:
            raise ValidationError(error.errors()[0]["msg"]) from None


def _open_memory(arguments: argparse.Namespace) -> Memory:
    if arguments.app is not None:
        return _application_memory(arguments.app)
    spec = _resolved_memory_spec(arguments)
    return Memory.from_config(spec)


@contextmanager
def _cwd_import_path() -> Iterator[None]:
    """Allow --app MODULE:ATTR to resolve from cwd without leaving sys.path mutated."""
    added = "" not in sys.path
    if added:
        sys.path.insert(0, "")
    try:
        yield
    finally:
        if added and "" in sys.path:
            sys.path.remove("")


def _application_memory(spec: str) -> Memory:
    module_name, attribute = _application_target(spec)
    with _composing(spec), _cwd_import_path():
        value = getattr(import_module(module_name), attribute)
    if isinstance(value, Memory):
        return value
    if not callable(value):
        raise _CompositionError(
            f"{spec} is neither a Memory nor a zero-argument callable returning one",
            reason="app_invalid",
            subject=spec,
        )
    with _composing(spec):
        built = value()
    if not isinstance(built, Memory):
        raise _CompositionError(
            f"{spec} returned {type(built).__name__}, not a Memory",
            reason="app_invalid",
            subject=spec,
        )
    return built


def _application_target(spec: str) -> tuple[str, str]:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise _CompositionError(
            f"--app must be MODULE:ATTR, not {spec}", reason="app_invalid", subject=spec
        )
    return module_name.strip(), attribute.strip()


@contextmanager
def _composing(subject: str | None = None) -> Iterator[None]:
    """Report every composition failure as exit 10, whatever raised it underneath."""
    try:
        yield
    except _CompositionError:
        raise
    except StorageError:
        raise
    except ImportError as error:
        raise _CompositionError(
            f"composition needs a package that is not installed: {error.name}",
            reason="missing_dependency",
            subject=error.name,
        ) from error
    except Exception as error:
        message = " ".join(str(error).split()) or type(error).__name__
        raise _CompositionError(message, reason="composition_failed", subject=subject) from error


def _data_dir(spec: MemorySpec) -> Path:
    return spec.data_dir.expanduser().resolve()


# doctor


def _doctor(arguments: argparse.Namespace, composition: _Document) -> _Document:
    report: _Document = {"source": composition["source"]}
    data_dir: Path | None = None
    state = "owned by the application"
    capabilities: _Document | None = None
    if arguments.app is not None:
        report["app"] = composition["app"]
        report["probe"] = "resolved, not called"
        _application_target_exists(arguments.app)
    else:
        spec = _resolved_memory_spec(arguments)
        data_dir = _data_dir(spec)
        state = _data_dir_state(data_dir)
        report["config"] = spec.model_dump(mode="json")
        built = build_memory_composition(spec)
        try:
            capabilities = _doctor_capabilities(built.plugins)
        finally:
            built.close()
    return {
        "version": _installed_version(),
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "data_dir": None if data_dir is None else str(data_dir),
        "data_dir_state": state,
        "capabilities": capabilities,
        "composition": report,
    }


def _doctor_capabilities(plugins: object) -> _Document | None:
    """Declare what the built backends can do, without opening the store Memory would."""
    from sensemem.plugins import MemoryPlugins

    if not isinstance(plugins, MemoryPlugins):
        return None
    existing = {
        id(item) for item in (*plugins.plugins, *plugins.stream_plugins, *plugins.read_policies)
    }
    adapted = plugins.unified_runtime_plugins()
    try:
        capabilities = declared_capabilities(
            embedder=plugins.effective_embedder(),
            answerer=plugins.effective_answerer(),
            transcriber=plugins.transcriber,
            vision_describer=plugins.vision_describer,
            reranker=plugins.reranker,
        )
        dynamic = frozenset(cap for item in adapted for cap in item.manifest.capabilities)
    except SenseMemError:
        return None
    finally:
        for item in adapted:
            if id(item) not in existing:
                item.close()
    return replace(capabilities, dynamic_capabilities=dynamic).document()


def _application_target_exists(spec: str) -> None:
    module_name, attribute = _application_target(spec)
    with _composing(spec), _cwd_import_path():
        getattr(import_module(module_name), attribute)


def _data_dir_state(data_dir: Path) -> str:
    """Report ownership without creating anything: with no lock file there is no live owner."""
    if not (data_dir / ".sensemem.lock").exists():
        return "absent" if not data_dir.exists() else "free"
    try:
        lock = DataDirectoryLock(data_dir)
    except DataDirectoryInUseError:
        return "in use by another process"
    except OSError as error:
        return f"unreadable: {error.strerror}"
    lock.close()
    return "free"


def _installed_version() -> str:
    return version("sensemem")


# Local execution


def _add(memory: Memory, arguments: argparse.Namespace) -> _Document:
    stdin = _stdin(arguments)
    return _memory_document(
        memory.add(
            _content_input(arguments),
            occurred_at=_optional_time(arguments.occurred_at, "occurred_at"),
            occurred_end=_optional_time(arguments.occurred_end, "occurred_end"),
            metadata=_metadata_value(_json_source(arguments.metadata, stdin)),
            memory_type=MemoryCategory(arguments.memory_type),
            context=_observation_context(_json_source(arguments.context, stdin)),
            defer=arguments.defer,
        )
    )


def _add_many(memory: Memory, arguments: argparse.Namespace) -> _Document:
    items = _jsonl(arguments.source, _stdin(arguments))
    return {
        "memories": [
            _memory_document(record)
            for record in memory.add_many(
                tuple(_parts_input(item["content"]) for item in items),
                occurred_at=[
                    _optional_time(item.get("occurred_at"), "occurred_at") for item in items
                ],
                occurred_end=[
                    _optional_time(item.get("occurred_end"), "occurred_end") for item in items
                ],
                metadata=[_metadata_value(item.get("metadata")) for item in items],
                memory_type=MemoryCategory(arguments.memory_type),
                context=[_observation_context(item.get("context")) for item in items],
                defer=arguments.defer,
            )
        ]
    }


def _search(memory: Memory, arguments: argparse.Namespace) -> _Document:
    result = memory.search(
        _content_input(arguments),
        limit=arguments.limit,
        memory_type=_optional_memory_type(arguments),
        reference_at=_optional_time(arguments.reference_at, "reference_at"),
        occurred_from=_optional_time(arguments.occurred_from, "occurred_from"),
        occurred_until=_optional_time(arguments.occurred_until, "occurred_until"),
        scope=_retrieval_scope(_json_source(arguments.scope, _stdin(arguments))),
        explain=arguments.explain,
        max_tier=arguments.max_tier,
        deadline_ms=arguments.deadline_ms,
    )
    return {
        "hits": [_memory_document(hit) for hit in result.hits],
        "trace": None if result.trace is None else asdict(result.trace),
    }


def _ask(memory: Memory, arguments: argparse.Namespace) -> _Document:
    result = memory.ask(
        _content_input(arguments),
        limit=arguments.limit,
        memory_type=_optional_memory_type(arguments),
        reference_at=_optional_time(arguments.reference_at, "reference_at"),
        scope=_retrieval_scope(_json_source(arguments.scope, _stdin(arguments))),
        answer_policy=arguments.answer_policy,
        writeback=getattr(arguments, "writeback", None),
        progressive_zoom=getattr(arguments, "progressive_zoom", None),
        max_tier=getattr(arguments, "max_tier", "L2"),
        deadline_ms=getattr(arguments, "deadline_ms", None),
    )
    return {
        "answer": result.answer,
        "hits": [_memory_document(hit) for hit in result.hits],
        "abstained": result.abstained,
        "abstention_reason": (
            None if result.abstention_reason is None else result.abstention_reason.value
        ),
    }


def _get(memory: Memory, arguments: argparse.Namespace) -> _Document:
    return _memory_document(memory.get(arguments.memory_id))


def _list(memory: Memory, arguments: argparse.Namespace) -> _Document:
    page = memory.list(limit=arguments.limit, cursor=arguments.cursor)
    return {
        "items": [_memory_document(record) for record in page.items],
        "next_cursor": page.next_cursor,
    }


def _delete(memory: Memory, arguments: argparse.Namespace) -> _Document:
    return {"deleted": memory.delete(arguments.memory_id)}


def _stats(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    return _dump_model(StatsResponse.model_validate(memory.stats()))


def _reindex(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    return {"memories": memory.reindex()}


def _optimize(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    memory.optimize()
    return {"ok": True}


def _ingest_frame(memory: Memory, arguments: argparse.Namespace) -> _Document:
    payload = _stream_frame_payload(arguments)
    try:
        request = StreamFrameRequest.model_validate(payload)
    except PydanticValidationError as error:
        raise ValidationError(error.errors()[0]["msg"]) from None
    memory.ingest_frame(request.to_frame(), auto_seal=request.auto_seal)
    return {"ok": True}


def _flush_evidence(memory: Memory, arguments: argparse.Namespace) -> _Document:
    report = memory.flush_evidence(
        arguments.stream_id,
        before_mono_ns=arguments.before_mono_ns,
    )
    return _dump_model(evidence_flush_response(report))


def _clocks(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    reports = memory.evidence_clock_report()
    return {
        "clocks": {
            stream_id: _dump_model(ClockReportResponse.model_validate(report))
            for stream_id, report in reports.items()
        }
    }


def _seal_span(memory: Memory, arguments: argparse.Namespace) -> _Document:
    span = memory.seal_evidence_span(
        arguments.stream_id,
        arguments.mono_start_ns,
        arguments.mono_end_ns,
        span_id=arguments.span_id,
        initial_surprise=arguments.initial_surprise,
        run_plugins=arguments.run_plugins,
    )
    return _dump_model(EventSpanResponse.model_validate(span))


def _load_window(memory: Memory, arguments: argparse.Namespace) -> _Document:
    slices = memory.load_evidence_window(
        arguments.stream_id,
        arguments.mono_start_ns,
        arguments.mono_end_ns,
        channels=tuple(arguments.channels) if arguments.channels else None,
    )
    return {
        "slices": {
            cid: _dump_model(ChannelSliceResponse.model_validate(channel_slice_response(sl)))
            for cid, sl in slices.items()
        }
    }


def _zoom_span(memory: Memory, arguments: argparse.Namespace) -> _Document:
    results = memory.zoom_evidence_span(
        arguments.span_id,
        plugin_ids=tuple(arguments.plugin_ids) if arguments.plugin_ids else None,
    )
    return {"results": [_dump_model(plugin_execution_response(res)) for res in results]}


def _boost_salience(memory: Memory, arguments: argparse.Namespace) -> _Document:
    snapshot = memory.boost_span_salience(
        arguments.span_id,
        arguments.delta,
        related_span_ids=tuple(arguments.related_span_ids),
        decay=arguments.decay,
    )
    return _dump_model(SalienceSnapshotResponse.model_validate(snapshot))


def _apply_retention(memory: Memory, arguments: argparse.Namespace) -> _Document:
    raw_sizes = _json_source(arguments.span_sizes, _stdin(arguments))
    span_sizes: dict[str, int] | None = None
    if raw_sizes is not None:
        if not isinstance(raw_sizes, dict) or any(
            not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int)
            for k, v in raw_sizes.items()
        ):
            raise ValidationError("--span-sizes must be a JSON object mapping span_id to int bytes")
        span_sizes = dict(raw_sizes)
    outcome = memory.apply_evidence_retention(arguments.budget_bytes, span_sizes=span_sizes)
    return _dump_model(EvidenceRetentionResponse.model_validate(outcome))


def _step_backfill(memory: Memory, arguments: argparse.Namespace) -> _Document:
    report = memory.step_backfill(
        max_steps=arguments.max_steps,
        respect_budget=arguments.respect_budget,
    )
    return _dump_model(BackfillReportResponse.model_validate(report))


def _claims(memory: Memory, arguments: argparse.Namespace) -> _Document:
    claims = memory.query_claims(
        kind=arguments.kind,
        subject_id=arguments.subject_id,
        plugin_id=arguments.plugin_id,
        status=arguments.status,
        span_id=arguments.span_id,
        since_epoch=arguments.since_epoch,
    )
    return {"claims": [_dump_model(claim_view_response(c)) for c in claims]}


def _claim_view(memory: Memory, arguments: argparse.Namespace) -> _Document:
    value = memory.claim_view(arguments.subject_id, arguments.predicate)
    return {
        "subject_id": arguments.subject_id,
        "predicate": arguments.predicate,
        "value": json_ready_value(value),
    }


def _counter_evidence(memory: Memory, arguments: argparse.Namespace) -> _Document:
    raw_drafts = _json_source(arguments.replacement_drafts, _stdin(arguments))
    drafts = []
    if raw_drafts is not None:
        if not isinstance(raw_drafts, list):
            raise ValidationError("--replacement-drafts must be a JSON array")
        for item in raw_drafts:
            try:
                drafts.append(ClaimDraftInput.model_validate(item).to_draft())
            except PydanticValidationError as error:
                raise ValidationError(error.errors()[0]["msg"]) from None
    report = memory.inject_counter_evidence(
        arguments.source_id,
        tuple(arguments.target_claim_ids),
        tuple(drafts),
        reason=arguments.reason,
    )
    return _dump_model(RevocationReportResponse.model_validate(report))


def _clusters(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    clusters = memory.entity_clusters()
    return {"clusters": [json_ready_value(cluster) for cluster in clusters]}


def _associative_recall(memory: Memory, arguments: argparse.Namespace) -> _Document:
    hits = memory.associative_recall(_associative_query_from_args(arguments))
    return {"hits": [_dump_model(RecallHitResponse.model_validate(hit)) for hit in hits]}


def _search_context(memory: Memory, arguments: argparse.Namespace) -> _Document:
    hits = memory.search_context(
        _associative_query_from_args(arguments),
        read_policy_id=arguments.read_policy_id,
    )
    return {"hits": [_dump_model(RecallHitResponse.model_validate(hit)) for hit in hits]}


def _has_ask_context_query(arguments: argparse.Namespace) -> bool:
    has_cues = any(
        value is not None and value != () and value != [] and value != ""
        for value in (
            arguments.text,
            arguments.mono_from_ns,
            arguments.mono_until_ns,
            arguments.place,
            arguments.trajectory_from,
            arguments.trajectory_to,
            arguments.activity,
            arguments.co_present_entities,
            arguments.entity_ids,
            arguments.valid_at_ns,
        )
    )
    return (
        has_cues
        or arguments.include_history
        or arguments.max_tier != "L2"
        or arguments.deadline_ms is not None
        or arguments.limit != 5
    )


def _ask_context(memory: Memory, arguments: argparse.Namespace) -> _Document:
    text_override = arguments.text if arguments.text else arguments.question
    query = (
        _associative_query_from_args(arguments, text_override=text_override)
        if _has_ask_context_query(arguments)
        else None
    )
    result = memory.ask_context(
        arguments.question,
        query=query,
        read_policy_id=arguments.read_policy_id,
    )
    return _dump_model(ContextAskResponse.model_validate(result))


def _plugins(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    return {
        "plugins": [_dump_model(plugin_manifest_response(m)) for m in memory.list_plugins()],
    }


def _plugin_breaker(memory: Memory, arguments: argparse.Namespace) -> _Document:
    snap = memory.plugin_breaker(arguments.plugin_id)
    return {
        "breaker": None
        if snap is None
        else _dump_model(BreakerSnapshotResponse.model_validate(snap))
    }


def _run_plugin_span(memory: Memory, arguments: argparse.Namespace) -> _Document:
    result = memory.run_plugin_on_span(
        arguments.plugin_id,
        arguments.span_id,
        tier=arguments.tier,
        env_bucket=arguments.env_bucket,
    )
    return _dump_model(plugin_execution_response(result))


def _compile_context(memory: Memory, arguments: argparse.Namespace) -> _Document:
    from dataclasses import asdict

    from sensemem.kernel.context_ir import ConsumerCapabilities
    from sensemem.serving import compile_to_cascade_prompt

    accepted = frozenset(
        item.strip() for item in arguments.accept.split(",") if item.strip()
    ) or frozenset({"text/*"})
    consumer = ConsumerCapabilities(
        accepted_media_types=accepted,
        max_tokens=arguments.max_tokens,
        max_media_items=arguments.max_media_items,
        ordering_profile=arguments.ordering,
    )
    compiled = memory.compile_context(
        arguments.query,
        limit=arguments.limit,
        consumer=consumer,
        max_tier=arguments.max_tier,
    )
    if arguments.format == "cascade":
        return {
            "query": compiled.query,
            "prompt": compile_to_cascade_prompt(compiled),
            "total_estimated_tokens": compiled.total_estimated_tokens,
            "native_media_ratio": compiled.native_media_ratio,
            "average_loss_rank": compiled.average_loss_rank,
            "stopped_at_tier": compiled.stopped_at_tier,
            "metacognitive_state": compiled.metacognitive_state,
        }
    return asdict(compiled)


def _revoke_plugin(memory: Memory, arguments: argparse.Namespace) -> _Document:
    report = memory.revoke_plugin_claims(
        arguments.plugin_id,
        plugin_version=arguments.plugin_version,
        reason=arguments.reason,
    )
    return _dump_model(RevocationReportResponse.model_validate(report))


_LOCAL: Mapping[str, _LocalCommand] = {
    "add": _add,
    "add-many": _add_many,
    "search": _search,
    "ask": _ask,
    "get": _get,
    "list": _list,
    "delete": _delete,
    "stats": _stats,
    "reindex": _reindex,
    "optimize": _optimize,
    "ingest-frame": _ingest_frame,
    "flush-evidence": _flush_evidence,
    "clocks": _clocks,
    "seal-span": _seal_span,
    "load-window": _load_window,
    "zoom-span": _zoom_span,
    "boost-salience": _boost_salience,
    "apply-retention": _apply_retention,
    "step-backfill": _step_backfill,
    "claims": _claims,
    "claim-view": _claim_view,
    "counter-evidence": _counter_evidence,
    "clusters": _clusters,
    "associative-recall": _associative_recall,
    "search-context": _search_context,
    "ask-context": _ask_context,
    "compile-context": _compile_context,
    "plugins": _plugins,
    "plugin-breaker": _plugin_breaker,
    "run-plugin-span": _run_plugin_span,
    "revoke-plugin": _revoke_plugin,
}


def _optional_memory_type(arguments: argparse.Namespace) -> MemoryCategory | None:
    value = arguments.memory_type
    return None if value is None else MemoryCategory(value)


def _associative_query_from_args(
    arguments: argparse.Namespace, *, text_override: str | None = None
) -> AssociativeQuery:
    trajectory = _trajectory_pair(arguments.trajectory_from, arguments.trajectory_to)
    return AssociativeQuery(
        text=arguments.text if text_override is None else text_override,
        mono_from_ns=arguments.mono_from_ns,
        mono_until_ns=arguments.mono_until_ns,
        place=arguments.place,
        trajectory=trajectory,
        activity=arguments.activity,
        co_present_entities=frozenset(arguments.co_present_entities),
        entity_ids=frozenset(arguments.entity_ids),
        limit=arguments.limit,
        max_tier=arguments.max_tier,
        deadline_ms=arguments.deadline_ms,
        include_history=arguments.include_history,
        valid_at_ns=arguments.valid_at_ns,
    )


def _trajectory_pair(from_place: str | None, to_place: str | None) -> tuple[str, str] | None:
    if from_place is None and to_place is None:
        return None
    if from_place is None or to_place is None:
        raise ValidationError("--trajectory-from and --trajectory-to must be passed together")
    return (from_place, to_place)


def _stream_frame_payload(arguments: argparse.Namespace) -> _Document:
    stdin = _stdin(arguments)
    body: _Document = {
        "stream_id": arguments.stream_id,
        "channel_id": arguments.channel_id,
        "mono_ns": arguments.mono_ns,
        "wall_utc_ns": arguments.wall_utc_ns,
        "media_type": arguments.media_type,
        "sample_count": arguments.sample_count,
        "axis_count": arguments.axis_count,
        "metadata": _metadata_value(_json_source(arguments.metadata, stdin)) or {},
    }
    _put(body, "payload_base64", arguments.payload_base64)
    _put(body, "samples", _json_source(arguments.samples_json, stdin))
    _put(body, "mono_end_ns", arguments.mono_end_ns)
    _put(body, "sample_rate_hz", arguments.sample_rate_hz)
    if arguments.auto_seal is not None:
        body["auto_seal"] = arguments.auto_seal
    return body


# Remote execution against a running owner


def _run_remote(arguments: argparse.Namespace) -> _Document:
    command = arguments.command
    if command == DOCTOR:
        return _remote_doctor(arguments)
    if command not in _REMOTE:
        raise _CompositionError(
            f"{command} has no /v1 route, so it cannot run against --url",
            reason="unsupported_in_remote_mode",
            subject=command,
        )
    method, path, body = _REMOTE[command](arguments)
    return request_json(arguments.url, method, path, body, _remote_timeout(arguments))


def _remote_add(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    stdin = _stdin(arguments)
    body: _Document = {
        "content": _content_value(arguments),
        "memory_type": arguments.memory_type,
    }
    _put(body, "occurred_at", _remote_time(arguments.occurred_at, "occurred_at"))
    _put(body, "occurred_end", _remote_time(arguments.occurred_end, "occurred_end"))
    _put(body, "metadata", _metadata_value(_json_source(arguments.metadata, stdin)))
    _put(
        body,
        "context",
        _optional_document(_observation_context(_json_source(arguments.context, stdin))),
    )
    return "POST", "/v1/memories/capture" if arguments.defer else "/v1/memories", body


def _remote_add_many(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    items = _jsonl(arguments.source, _stdin(arguments))
    payload_items: list[_Document] = []
    for item in items:
        entry: _Document = {"content": _remote_content(item["content"])}
        _put(entry, "occurred_at", _remote_time(item.get("occurred_at"), "occurred_at"))
        _put(entry, "occurred_end", _remote_time(item.get("occurred_end"), "occurred_end"))
        _put(entry, "metadata", _metadata_value(item.get("metadata")))
        _put(entry, "context", _optional_document(_observation_context(item.get("context"))))
        payload_items.append(entry)
    return (
        "POST",
        "/v1/memories/batch",
        {
            "items": payload_items,
            "memory_type": arguments.memory_type,
            "defer": arguments.defer,
        },
    )


def _segment(value: str) -> str:
    """Quote one ID as a whole path segment; / in an ID must not become a route boundary."""
    return quote(value, safe="")


def _remote_query(field: str, arguments: argparse.Namespace) -> _Document:
    body: _Document = {field: _content_value(arguments), "limit": arguments.limit}
    _put(body, "memory_type", arguments.memory_type)
    _put(body, "reference_at", _remote_time(arguments.reference_at, "reference_at"))
    if field == "query":
        _put(body, "occurred_from", _remote_time(arguments.occurred_from, "occurred_from"))
        _put(body, "occurred_until", _remote_time(arguments.occurred_until, "occurred_until"))
    if arguments.max_tier != "L2":
        body["max_tier"] = arguments.max_tier
    _put(body, "deadline_ms", arguments.deadline_ms)
    _put(
        body,
        "scope",
        _optional_document(_retrieval_scope(_json_source(arguments.scope, _stdin(arguments)))),
    )
    return body


def _remote_ask(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body = _remote_query("question", arguments)
    _put(body, "answer_policy", arguments.answer_policy)
    _put(body, "writeback", arguments.writeback)
    _put(body, "progressive_zoom", arguments.progressive_zoom)
    return "POST", "/v1/ask", body


def _remote_list(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    query: dict[str, object] = {"limit": arguments.limit}
    if arguments.cursor is not None:
        query["cursor"] = arguments.cursor
    return "GET", f"/v1/memories?{urlencode(query)}", None


def _remote_associative_body(
    arguments: argparse.Namespace, *, text_override: str | None = None
) -> _Document:
    body: _Document = {
        "text": arguments.text if text_override is None else text_override,
        "limit": arguments.limit,
        "max_tier": arguments.max_tier,
    }
    _put(body, "deadline_ms", arguments.deadline_ms)
    _put(body, "mono_from_ns", arguments.mono_from_ns)
    _put(body, "mono_until_ns", arguments.mono_until_ns)
    _put(body, "place", arguments.place)
    trajectory = _trajectory_pair(arguments.trajectory_from, arguments.trajectory_to)
    if trajectory is not None:
        body["trajectory"] = list(trajectory)
    _put(body, "activity", arguments.activity)
    if arguments.co_present_entities:
        body["co_present_entities"] = list(arguments.co_present_entities)
    if arguments.entity_ids:
        body["entity_ids"] = list(arguments.entity_ids)
    if arguments.include_history:
        body["include_history"] = True
    _put(body, "valid_at_ns", arguments.valid_at_ns)
    return body


def _remote_claims(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    params: list[tuple[str, object]] = []
    for key in ("kind", "subject_id", "plugin_id", "status", "span_id", "since_epoch"):
        val = getattr(arguments, key)
        if val is not None:
            params.append((key, val))
    suffix = f"?{urlencode(params)}" if params else ""
    return "GET", f"/v1/claims{suffix}", None


def _remote_claim_view(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    query = urlencode({"subject_id": arguments.subject_id, "predicate": arguments.predicate})
    return "GET", f"/v1/claims/view?{query}", None


def _remote_counter_evidence(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    drafts = _json_source(arguments.replacement_drafts, _stdin(arguments)) or []
    return (
        "POST",
        "/v1/claims/counter-evidence",
        {
            "source_id": arguments.source_id,
            "target_claim_ids": list(arguments.target_claim_ids),
            "replacement_drafts": drafts,
            "reason": arguments.reason,
        },
    )


def _remote_ask_context(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {"question": arguments.question}
    _put(body, "read_policy_id", arguments.read_policy_id)
    if _has_ask_context_query(arguments):
        text_override = arguments.text if arguments.text else arguments.question
        body["query"] = _remote_associative_body(arguments, text_override=text_override)
    return "POST", "/v1/context/ask", body


def _remote_retention(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {"budget_bytes": arguments.budget_bytes}
    _put(body, "span_sizes", _json_source(arguments.span_sizes, _stdin(arguments)))
    return "POST", "/v1/retention/apply", body


def _remote_zoom_span(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {}
    if arguments.plugin_ids:
        body["plugin_ids"] = list(arguments.plugin_ids)
    return "POST", f"/v1/spans/{_segment(arguments.span_id)}/zoom", body


_REMOTE: Mapping[str, _RemoteCommand] = {
    "add": _remote_add,
    "add-many": _remote_add_many,
    "search": lambda a: ("POST", "/v1/search", {**_remote_query("query", a), "explain": a.explain}),
    "ask": _remote_ask,
    "get": lambda a: ("GET", f"/v1/memories/{_segment(a.memory_id)}", None),
    "list": _remote_list,
    "delete": lambda a: ("DELETE", f"/v1/memories/{_segment(a.memory_id)}", None),
    "stats": lambda _a: ("GET", "/v1/stats", None),
    "reindex": lambda _a: ("POST", "/v1/reindex", None),
    "optimize": lambda _a: ("POST", "/v1/optimize", None),
    "ingest-frame": lambda a: ("POST", "/v1/streams/frames", _stream_frame_payload(a)),
    "flush-evidence": lambda a: (
        "POST",
        "/v1/streams/flush",
        {
            k: v
            for k, v in (("stream_id", a.stream_id), ("before_mono_ns", a.before_mono_ns))
            if v is not None
        },
    ),
    "clocks": lambda _a: ("GET", "/v1/streams/clocks", None),
    "seal-span": lambda a: (
        "POST",
        "/v1/spans/seal",
        {
            k: v
            for k, v in (
                ("stream_id", a.stream_id),
                ("mono_start_ns", a.mono_start_ns),
                ("mono_end_ns", a.mono_end_ns),
                ("span_id", a.span_id),
                ("initial_surprise", a.initial_surprise),
                ("run_plugins", a.run_plugins),
            )
            if v is not None
        },
    ),
    "load-window": lambda a: (
        "POST",
        f"/v1/streams/{_segment(a.stream_id)}/window",
        {
            "mono_start_ns": a.mono_start_ns,
            "mono_end_ns": a.mono_end_ns,
            **({"channels": list(a.channels)} if a.channels else {}),
        },
    ),
    "zoom-span": _remote_zoom_span,
    "boost-salience": lambda a: (
        "POST",
        f"/v1/spans/{_segment(a.span_id)}/salience",
        {
            "delta": a.delta,
            "related_span_ids": list(a.related_span_ids),
            "decay": a.decay,
        },
    ),
    "apply-retention": _remote_retention,
    "step-backfill": lambda a: (
        "POST",
        "/v1/backfill/step",
        {"max_steps": a.max_steps, "respect_budget": a.respect_budget},
    ),
    "claims": _remote_claims,
    "claim-view": _remote_claim_view,
    "counter-evidence": _remote_counter_evidence,
    "clusters": lambda _a: ("GET", "/v1/entities/clusters", None),
    "associative-recall": lambda a: (
        "POST",
        "/v1/recall/associative",
        _remote_associative_body(a),
    ),
    "search-context": lambda a: (
        "POST",
        "/v1/context/search",
        {
            "query": _remote_associative_body(a),
            **({"read_policy_id": a.read_policy_id} if a.read_policy_id else {}),
        },
    ),
    "ask-context": _remote_ask_context,
    "compile-context": lambda a: (
        "POST",
        "/v1/context/compile",
        {
            "query": a.query,
            "limit": a.limit,
            "accepted_media_types": [item.strip() for item in a.accept.split(",") if item.strip()]
            or ["text/*"],
            "max_tokens": a.max_tokens,
            "max_media_items": a.max_media_items,
            "ordering_profile": a.ordering,
            "max_tier": a.max_tier,
            "render_format": "cascade_text" if a.format == "cascade" else "ir",
        },
    ),
    "plugins": lambda _a: ("GET", "/v1/plugins", None),
    "plugin-breaker": lambda a: ("GET", f"/v1/plugins/{_segment(a.plugin_id)}/breaker", None),
    "run-plugin-span": lambda a: (
        "POST",
        f"/v1/plugins/{_segment(a.plugin_id)}/spans/{_segment(a.span_id)}/run",
        {"tier": a.tier, "env_bucket": a.env_bucket},
    ),
    "revoke-plugin": lambda a: (
        "POST",
        f"/v1/plugins/{_segment(a.plugin_id)}/revoke",
        {
            "plugin_version": a.plugin_version,
            "reason": a.reason,
        },
    ),
}


def _remote_doctor(arguments: argparse.Namespace) -> _Document:
    return {
        "version": _installed_version(),
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "url": arguments.url,
        "health": request_json(arguments.url, "GET", "/healthz", None, _remote_timeout(arguments)),
        "composition": {"source": f"--url {arguments.url}", "owner": "remote"},
    }


def _remote_timeout(arguments: argparse.Namespace) -> float:
    return (
        _DEFAULT_REMOTE_TIMEOUT_SECONDS
        if arguments.timeout is None
        else cast("float", arguments.timeout)
    )


# Input


def _reject_duplicate_content(arguments: argparse.Namespace) -> None:
    if (
        arguments.command in _QUERY_METAVAR
        and arguments.content_json is not None
        and arguments.content
    ):
        raise ValidationError(
            "--content-json and positional content both supply this operand; pass one or the other",
            subject="--content-json",
        )


def _atoms(arguments: argparse.Namespace) -> tuple[_Atom, ...]:
    """Decode ordered content atoms without shell quoting tricks."""
    stdin = _stdin(arguments)
    values: list[str] = list(arguments.content) or [_STDIN]
    atoms: list[_Atom] = []
    for value in values:
        if value == _STDIN:
            atoms.append(("text", stdin.read()))
        elif value.startswith("@@"):
            atoms.append(("text", value[1:]))
        elif value.startswith("@"):
            atoms.append(("path", value[1:]))
        else:
            atoms.append(("text", value))
    return tuple(atoms)


def _content_input(arguments: argparse.Namespace) -> ContentInput:
    if arguments.content_json is not None:
        return _parts_input(_json_source(arguments.content_json, _stdin(arguments)))
    atoms: list[ContentAtom] = [
        value if kind == "text" else Path(value) for kind, value in _atoms(arguments)
    ]
    return atoms[0] if len(atoms) == 1 else tuple(atoms)


def _content_value(arguments: argparse.Namespace) -> object:
    """The content a /v1 request carries. Local paths deliberately never cross the wire."""
    if arguments.content_json is not None:
        return _remote_content(_json_source(arguments.content_json, _stdin(arguments)))
    atoms = _atoms(arguments)
    if any(kind == "path" for kind, _value in atoms):
        raise _CompositionError(
            "a local file path cannot be sent to a remote owner; pass base64 media in a data URL "
            "through --content-json, which REST accepts",
            reason="unsupported_in_remote_mode",
            subject="@PATH",
        )
    if len(atoms) == 1:
        return atoms[0][1]
    return [{"type": "input_text", "text": value} for _kind, value in atoms]


def _remote_content(value: object) -> object:
    items = value if isinstance(value, list) else []
    if any(isinstance(item, dict) and "path" in item for item in items):
        raise _CompositionError(
            "input_file.path is a local-mode part type and cannot be sent to a remote owner",
            reason="unsupported_in_remote_mode",
            subject="input_file.path",
        )
    return value


def _parts_input(value: object) -> ContentInput:
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not value:
        raise ValidationError("content must be a string or a non-empty array of parts")
    return tuple(_part(item) for item in value)


def _part(item: object) -> ContentAtom:
    if isinstance(item, dict) and item.get("type") == "input_file" and item.get("path") is not None:
        _fields(item, {"type", "path", "media_type", "filename"})
        path = item["path"]
        if not isinstance(path, str) or not path.strip():
            raise ValidationError("input_file.path must be a non-empty string")
        return Path(path)
    return decode_input_part(item)


def _fields(mapping: Mapping[str, object], accepted: set[str]) -> None:
    unexpected = sorted(set(mapping) - accepted)
    if unexpected:
        raise ValidationError(f"unexpected fields: {', '.join(unexpected)}")


def _jsonl(source: str, stdin: _Stdin) -> tuple[Mapping[str, object], ...]:
    return tuple(_jsonl_stream(source, stdin))


def _jsonl_stream(source: str, stdin: _Stdin) -> Iterator[Mapping[str, object]]:
    found = False
    for number, line in enumerate(_source_lines(source, stdin), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError as error:
            raise ValidationError(f"line {number} is not valid JSON") from error
        if not isinstance(item, dict) or "content" not in item:
            raise ValidationError(f"line {number} must be an object with a content field")
        _fields(item, {"content", "occurred_at", "occurred_end", "metadata", "context"})
        found = True
        yield item
    if not found:
        raise ValidationError("no memories were supplied")


def _source_lines(source: str, stdin: _Stdin) -> Iterable[str]:
    if source == _STDIN:
        yield from stdin.claim()
        return
    if source.startswith("@"):
        try:
            with Path(source[1:]).open(encoding="utf-8") as stream:
                yield from stream
        except OSError as error:
            raise ValidationError(f"cannot read {source[1:]}: {error.strerror}") from None
        return
    yield from source.splitlines()


def _metadata_value(value: object) -> Mapping[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValidationError("metadata must be a JSON object with string keys")
    return value


def _observation_context(value: object) -> ObservationContext | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValidationError("context must be a JSON object")
    try:
        return _ContextInput.model_validate({"context": value}).context
    except PydanticValidationError as error:
        raise ValidationError(error.errors()[0]["msg"]) from None


def _retrieval_scope(value: object) -> RetrievalScope | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValidationError("scope must be a JSON object")
    try:
        return _ScopeInput.model_validate({"scope": value}).scope
    except PydanticValidationError as error:
        raise ValidationError(error.errors()[0]["msg"]) from None


def _optional_document(value: _DataclassInstance | None) -> _Document | None:
    return None if value is None else _document(value)


def _json_source(value: str | None, stdin: _Stdin) -> object:
    if value is None:
        return None
    try:
        return json.loads(_read_source(value, stdin))
    except ValueError as error:
        raise ValidationError("value must be valid JSON") from error


def _read_source(value: str, stdin: _Stdin) -> str:
    if value == _STDIN:
        return stdin.read()
    if value.startswith("@"):
        try:
            return Path(value[1:]).read_text(encoding="utf-8")
        except OSError as error:
            raise ValidationError(f"cannot read {value[1:]}: {error.strerror}") from None
    return value


def _required_time(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be an ISO 8601 timestamp")
    text = value.strip()
    if text.endswith(("z", "Z")):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValidationError(f"{name} must be an ISO 8601 timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValidationError(f"{name} must include a timezone")
    return parsed


def _optional_time(value: object, name: str) -> datetime | None:
    return None if value is None else _required_time(value, name)


def _remote_time(value: object, name: str) -> str | None:
    parsed = _optional_time(value, name)
    return None if parsed is None else _encode_time(parsed)


def _put(body: _Document, name: str, value: object) -> None:
    if value is not None:
        body[name] = value


# Output


def _dump_model(model: BaseModel) -> _Document:
    return cast("_Document", model.model_dump(mode="json"))


def _memory_document(record: MemoryRecord | SearchHit) -> _Document:
    schema = SearchHitResponse if isinstance(record, SearchHit) else MemoryResponse
    return _dump_model(schema.model_validate(record))


def _encode_time(value: datetime) -> str:
    text = value.isoformat()
    return f"{text[:-6]}Z" if text.endswith("+00:00") else text


def _document(value: _DataclassInstance) -> _Document:
    return {key: _json_native(item) for key, item in asdict(value).items()}


def _redact_secrets(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): (
                "***"
                if any(part in str(key).lower() for part in _SECRET_KEY_PARTS)
                else _redact_secrets(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_secrets(item) for item in value]
    return value


def _json_native(value: object) -> object:
    if isinstance(value, datetime):
        return _encode_time(value)
    if isinstance(value, Mapping):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    return value


# Failure


def _fail(
    code: str,
    message: str,
    *,
    reason: str | None = None,
    retryable: bool | None = None,
    stage: str | None = None,
    subject: str | None = None,
) -> int:
    envelope = error_envelope(
        code,
        message,
        reason=reason,
        retryable=(reason in RETRYABLE_REASONS) if retryable is None else retryable,
        stage=stage,
        subject=subject,
    )
    return _forward(cast("_Document", envelope.model_dump(mode="json")))


def _forward(envelope: _Document) -> int:
    print(json.dumps(envelope, ensure_ascii=False), file=sys.stderr)
    code = envelope.get("code")
    reason = envelope.get("reason")
    return _exit_code(
        code if isinstance(code, str) else "internal_error",
        reason if isinstance(reason, str) else None,
    )


def _exit_code(code: str, reason: str | None) -> int:
    if code == StorageError.code and reason == "data_dir_in_use":
        return DATA_DIR_IN_USE_EXIT_CODE
    return EXIT_CODES.get(code, 1)


# Parser


def _default(operation: str, parameter: str) -> object:
    return inspect.signature(getattr(Memory, operation)).parameters[parameter].default


_MEMORY_DEFAULTS: Mapping[str, object] = {
    name: (getattr(MemorySettings(), name) if name in _TUNING else _default("__init__", name))
    for name in ("data_dir", *_TUNING)
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Local multimodal memory operations over one composed Memory instance.",
        epilog="Data is JSON on stdout; diagnostics and failures are JSON on stderr.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"sensemem {_version()}")
    parser.add_argument(
        "--data-dir",
        default=_MEMORY_DEFAULTS["data_dir"],
        metavar="PATH",
        help="local memory directory override for --config (default: %(default)s)",
    )
    composition = parser.add_mutually_exclusive_group()
    composition.add_argument("--app", metavar="MODULE:ATTR", help="an application-composed Memory")
    composition.add_argument(
        "--config",
        metavar="JSON",
        help="MemorySpec JSON object, @PATH, or -",
    )
    composition.add_argument("--url", metavar="URL", help="address a running owner over /v1")
    parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        metavar="SECONDS",
        help=f"remote request timeout (default: {_DEFAULT_REMOTE_TIMEOUT_SECONDS:g})",
    )
    parser.add_argument(
        "--minimum-relevance",
        type=float,
        metavar="FLOAT",
        default=_MEMORY_DEFAULTS["minimum_relevance"],
        help="weak-evidence floor (default: %(default)s)",
    )
    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        metavar="FLOAT",
        default=_MEMORY_DEFAULTS["ambiguity_margin"],
        help="top-two gate when limit=1 (default: %(default)s)",
    )
    parser.add_argument(
        "--decay-half-life-days",
        type=float,
        metavar="FLOAT",
        default=_MEMORY_DEFAULTS["decay_half_life_days"],
        help="opt-in recency decay (default: %(default)s)",
    )
    parser.add_argument(
        "--explain",
        dest="explain_composition",
        action="store_true",
        help="print the composition and exit",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress the stderr banner")
    _commands(parser.add_subparsers(dest="command", required=True, metavar="COMMAND"))
    return parser


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive finite number") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return seconds


def _commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _core_commands(commands)
    _evidence_commands(commands)
    _claim_and_recall_commands(commands)
    _plugin_commands(commands)


def _core_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    observation = _content_command(commands, "add", "store one memory")
    observation.add_argument("--occurred-at", metavar="TIME", help="ISO 8601 event start")
    observation.add_argument("--occurred-end", metavar="TIME", help="ISO 8601 event end")
    observation.add_argument(
        "--metadata", metavar="JSON", help="application metadata object, @PATH, or -"
    )
    observation.add_argument(
        "--context", metavar="JSON", help="typed observation context, @PATH, or -"
    )
    observation.add_argument(
        "--defer",
        action="store_true",
        default=False,
        help="store raw evidence and claims without model inference",
    )
    _memory_type_option(observation, "add")

    batch = commands.add_parser("add-many", help="store a JSONL batch in one transaction")
    batch.add_argument("source", nargs="?", default=_STDIN, metavar="JSONL", help="@PATH or -")
    batch.add_argument("--defer", action="store_true", default=False)
    _memory_type_option(batch, "add_many")

    search = _content_command(commands, "search", "search memories")
    search.add_argument("--limit", type=int, default=_default("search", "limit"))
    _memory_type_option(search, "search")
    search.add_argument("--reference-at", metavar="TIME")
    search.add_argument("--scope", metavar="JSON")
    search.add_argument("--explain", action="store_true")
    search.add_argument("--occurred-from", metavar="TIME")
    search.add_argument("--occurred-until", metavar="TIME")
    search.add_argument("--max-tier", choices=("L0", "L1", "L2", "L3"), default="L2")
    search.add_argument("--deadline-ms", type=float)

    ask = _content_command(commands, "ask", "ask memories")
    ask.add_argument("--limit", type=int, default=_default("ask", "limit"))
    _memory_type_option(ask, "ask")
    ask.add_argument("--reference-at", metavar="TIME")
    ask.add_argument("--scope", metavar="JSON")
    ask.add_argument(
        "--answer-policy",
        choices=("strict", "best_effort"),
        default=_default("ask", "answer_policy"),
    )
    ask.add_argument("--writeback", action=argparse.BooleanOptionalAction, default=None)
    ask.add_argument("--progressive-zoom", choices=("reactive", "plan"), default=None)
    ask.add_argument("--max-tier", choices=("L0", "L1", "L2", "L3"), default="L2")
    ask.add_argument("--deadline-ms", type=float)

    for name, help_text in (
        ("get", "read one memory"),
        ("delete", "delete one memory"),
    ):
        commands.add_parser(name, help=help_text).add_argument("memory_id", metavar="MEMORY_ID")

    listing = commands.add_parser("list", help="list newest memories")
    listing.add_argument("--limit", type=int, default=_default("list", "limit"))
    listing.add_argument("--cursor")

    for name, help_text in (
        ("stats", "inspect microkernel counts across EvidenceAxis, ClaimGraph, and Zvec"),
        ("reindex", "rebuild the search index from SQLite"),
        ("optimize", "optimize Zvec and SQLite WAL"),
        (DOCTOR, "resolve the composition and exercise capability probes"),
    ):
        commands.add_parser(name, help=help_text)


def _evidence_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ingest = commands.add_parser("ingest-frame", help="ingest one dual-clock StreamFrame")
    ingest.add_argument("--stream-id", required=True)
    ingest.add_argument("--channel-id", required=True)
    ingest.add_argument("--mono-ns", type=int, required=True)
    ingest.add_argument("--wall-utc-ns", type=int, required=True)
    ingest.add_argument("--media-type", required=True)
    ingest.add_argument("--payload-base64")
    ingest.add_argument("--samples-json", metavar="JSON")
    ingest.add_argument("--mono-end-ns", type=int)
    ingest.add_argument("--sample-count", type=int, default=0)
    ingest.add_argument("--axis-count", type=int, default=0)
    ingest.add_argument("--sample-rate-hz", type=float)
    ingest.add_argument("--metadata", metavar="JSON")
    ingest.add_argument("--auto-seal", action=argparse.BooleanOptionalAction, default=True)

    flush = commands.add_parser("flush-evidence", help="flush EvidenceAxis frames to SQLite WAL")
    flush.add_argument("--stream-id")
    flush.add_argument("--before-mono-ns", type=int)

    commands.add_parser("clocks", help="inspect per-stream dual-clock telemetry")

    seal = commands.add_parser("seal-span", help="seal an EventSpan over a monotonic window")
    seal.add_argument("--stream-id", required=True)
    seal.add_argument("--mono-start-ns", type=int, required=True)
    seal.add_argument("--mono-end-ns", type=int, required=True)
    seal.add_argument("--span-id")
    seal.add_argument("--initial-surprise", type=float, default=0.0)
    seal.add_argument("--run-plugins", action="store_true", default=False)

    window = commands.add_parser("load-window", help="load aligned channel slices for a window")
    window.add_argument("stream_id", metavar="STREAM_ID")
    window.add_argument("--mono-start-ns", type=int, required=True)
    window.add_argument("--mono-end-ns", type=int, required=True)
    window.add_argument("--channel", dest="channels", action="append", default=[])

    zoom = commands.add_parser("zoom-span", help="run lazy_read_time plugins on an EventSpan")
    zoom.add_argument("span_id", metavar="SPAN_ID")
    zoom.add_argument("--plugin-id", dest="plugin_ids", action="append", default=[])

    boost = commands.add_parser("boost-salience", help="boost salience on a span")
    boost.add_argument("span_id", metavar="SPAN_ID")
    boost.add_argument("--delta", type=float, required=True)
    boost.add_argument("--related-span-id", dest="related_span_ids", action="append", default=[])
    boost.add_argument("--decay", type=float, default=0.5)

    retention = commands.add_parser("apply-retention", help="apply salience-aware HOT retention")
    retention.add_argument("--budget-bytes", type=int, required=True)
    retention.add_argument("--span-sizes", metavar="JSON")

    backfill = commands.add_parser("step-backfill", help="run bounded idle backfill steps")
    backfill.add_argument("--max-steps", type=int, default=_default("step_backfill", "max_steps"))
    backfill.add_argument("--respect-budget", action=argparse.BooleanOptionalAction, default=True)


def _add_associative_args(parser: argparse.ArgumentParser, *, default_limit: int) -> None:
    parser.add_argument("--text", default="")
    parser.add_argument("--mono-from-ns", type=int)
    parser.add_argument("--mono-until-ns", type=int)
    parser.add_argument("--place")
    parser.add_argument("--trajectory-from")
    parser.add_argument("--trajectory-to")
    parser.add_argument("--activity")
    parser.add_argument(
        "--co-present-entity", dest="co_present_entities", action="append", default=[]
    )
    parser.add_argument("--entity-id", dest="entity_ids", action="append", default=[])
    parser.add_argument("--limit", type=int, default=default_limit)
    parser.add_argument("--max-tier", choices=("L0", "L1", "L2", "L3"), default="L2")
    parser.add_argument("--deadline-ms", type=float)
    parser.add_argument("--include-history", action="store_true", default=False)
    parser.add_argument("--valid-at-ns", type=int)


def _claim_and_recall_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    claims = commands.add_parser("claims", help="query provenanced ClaimGraph claims")
    claims.add_argument("--kind")
    claims.add_argument("--subject-id")
    claims.add_argument("--plugin-id")
    claims.add_argument("--status", choices=_CLAIM_STATUSES)
    claims.add_argument("--span-id")
    claims.add_argument("--since-epoch", type=int)

    view = commands.add_parser("claim-view", help="read active ClaimView for subject and predicate")
    view.add_argument("subject_id", metavar="SUBJECT_ID")
    view.add_argument("predicate", metavar="PREDICATE")

    counter = commands.add_parser("counter-evidence", help="contest claims with counter-evidence")
    counter.add_argument("--source-id", required=True)
    counter.add_argument(
        "--target-claim-id", dest="target_claim_ids", action="append", required=True
    )
    counter.add_argument("--replacement-drafts", metavar="JSON")
    counter.add_argument("--reason", default="counter_evidence")

    commands.add_parser("clusters", help="list resolved identity clusters from ClaimGraph")

    assoc = commands.add_parser("associative-recall", help="execute 4-axis ClaimGraph recall")
    _add_associative_args(assoc, default_limit=10)

    sctx = commands.add_parser("search-context", help="run UnifiedRecall search")
    _add_associative_args(sctx, default_limit=10)
    sctx.add_argument("--read-policy-id")

    actx = commands.add_parser("ask-context", help="answer strictly from active UnifiedRecall")
    actx.add_argument("question", metavar="QUESTION")
    _add_associative_args(actx, default_limit=5)
    actx.add_argument("--read-policy-id")

    cctx = commands.add_parser(
        "compile-context", help="compile Pareto-optimal multi-axis CompiledContext IR"
    )
    cctx.add_argument("query", metavar="QUERY")
    cctx.add_argument("--accept", default="text/*", help="comma-separated consumer MIME patterns")
    cctx.add_argument("--max-tokens", type=int, default=24_000)
    cctx.add_argument("--max-media-items", type=int, default=12)
    cctx.add_argument("--limit", type=int, default=24)
    cctx.add_argument(
        "--ordering",
        choices=("chronological", "u_shape", "recency", "cause_threaded", "two_zone_radix"),
        default="two_zone_radix",
    )
    cctx.add_argument("--max-tier", choices=("L0", "L1", "L2", "L3"), default="L2")
    cctx.add_argument("--format", choices=("ir", "cascade"), default="ir")


def _plugin_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    commands.add_parser("plugins", help="list registered OmniPlugins and ReadPolicyPlugins")

    breaker = commands.add_parser("plugin-breaker", help="inspect CircuitBreaker for a plugin")
    breaker.add_argument("plugin_id", metavar="PLUGIN_ID")

    run_span = commands.add_parser("run-plugin-span", help="run one plugin on a sealed EventSpan")
    run_span.add_argument("plugin_id", metavar="PLUGIN_ID")
    run_span.add_argument("span_id", metavar="SPAN_ID")
    run_span.add_argument("--tier", choices=_TRIGGER_TIERS, default="seal_time")
    run_span.add_argument("--env-bucket", default="default")

    revoke = commands.add_parser("revoke-plugin", help="revoke claims emitted by a plugin")
    revoke.add_argument("plugin_id", metavar="PLUGIN_ID")
    revoke.add_argument("--plugin-version")
    revoke.add_argument("--reason", default="plugin_unloaded")


def _content_command(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    help_text: str,
) -> argparse.ArgumentParser:
    command = commands.add_parser(name, help=help_text)
    command.add_argument(
        "content",
        nargs="*",
        metavar=_QUERY_METAVAR[name],
        help="text, @PATH for a local file, @@TEXT for a literal @, - for stdin",
    )
    command.add_argument("--content-json", metavar="VALUE", help="REST parts array, @PATH, or -")
    return command


def _memory_type_option(command: argparse.ArgumentParser, operation: str) -> None:
    default = _default(operation, "memory_type")
    command.add_argument(
        "--memory-type",
        choices=[item.value for item in MemoryCategory],
        default=None if default is None else MemoryCategory(default).value,
    )


def _version() -> str:
    try:
        return _installed_version()
    except PackageNotFoundError:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
