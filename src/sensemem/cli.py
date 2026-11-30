"""The SenseMem product command line: one process, one operation, one JSON document.

Every command dispatches to the Memory operation of the same name, or to the /v1 route a
running owner already serves. This module owns argument decoding, output encoding, and process
lifecycle. It owns no routing, retrieval, persistence, provider selection, or defaults of its own,
and no error policy beyond mapping the shared error codes onto stable exit statuses.

Composition is never implicit: exactly one of --app, --embedder, or --url must be
given. There is no default and no environment fallback, which is this surface's analogue of
Memory requiring embedder as a keyword with no default.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import Field, asdict
from datetime import datetime
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import ClassVar, Protocol, TextIO, TypeAlias, TypeVar, cast
from urllib.parse import quote, urlencode

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

import sensemem.recipes as recipes
from sensemem._resources import Closable, close_quietly
from sensemem.api.client import JsonDocument as _Document
from sensemem.api.client import RemoteFailure, request_json
from sensemem.api.content import StrictModel, decode_input_part
from sensemem.api.errors import error_envelope
from sensemem.api.responses import (
    CompactionResponse,
    EntityResponse,
    LiveWindowSnapshotResponse,
    MemoryResponse,
    OperateResponse,
    RetentionResponse,
    SearchHitResponse,
    StatsResponse,
    TimelineEntryResponse,
    zoom_response,
)
from sensemem.content import Blob, ContentAtom, ContentInput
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
from sensemem.models.base import (
    EmbeddingBackend,
    GenerationBackend,
    RerankingBackend,
    SpeechBackend,
    TranscriptionBackend,
    VisionDescriptionBackend,
)
from sensemem.records import EntityState, MemoryRecord, RetentionPolicy, SearchHit
from sensemem.settings import MemorySettings
from sensemem.spatial import ObservationContext, RetrievalScope
from sensemem.stream_values import StreamChunk, StreamInput
from sensemem.types import EventLevel, MemoryCategory, ZoomResolution


class _DataclassInstance(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[object]]]


class _LocalCommand(Protocol):
    def __call__(self, memory: Memory, arguments: argparse.Namespace, /) -> _Document: ...


class _RemoteCommand(Protocol):
    def __call__(self, arguments: argparse.Namespace, /) -> tuple[str, str, _Document | None]: ...


class _RemoteResultTransform(Protocol):
    def __call__(self, document: _Document, /) -> _Document: ...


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
    "capture": "TEXT",
    "search": "QUERY",
    "search-events": "QUERY",
    "ask": "QUESTION",
}
_DEFAULT_REMOTE_TIMEOUT_SECONDS = 30.0
_SLOTS: tuple[str, ...] = (
    "embedder",
    "answerer",
    "transcriber",
    "vision",
)
_OPTIONAL_SLOTS: tuple[str, ...] = _SLOTS[1:]
_MEMORY_KEYWORDS: Mapping[str, str] = {"vision": "vision_describer"}
_TUNING: tuple[str, ...] = (
    "index_speech",
    "minimum_relevance",
    "ambiguity_margin",
    "decay_half_life_days",
)
_STDIN = "-"

_Atom: TypeAlias = tuple[str, str]
_BackendT = TypeVar("_BackendT", bound=Closable)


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
    state = getattr(arguments, "_stdin", None)
    if not isinstance(state, _Stdin):
        state = _Stdin()
        arguments._stdin = state
    return state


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
        message = " ".join(str(error).split()) or type(error).__name__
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
        print(json.dumps(composition, ensure_ascii=False), file=sys.stderr)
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
    if arguments.embedder is None:
        _reject_embedder_only_options(arguments)
    if arguments.app is None and arguments.embedder is None and arguments.url is None:
        raise _CompositionError(
            "no composition was given; pass exactly one of --app MODULE:ATTR, --embedder NAME "
            f"({_recipes()}), or --url URL. There is no default and no environment fallback.",
            reason="composition_missing",
        )
    if arguments.url is not None:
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
    document: _Document = {
        "source": f"--embedder {arguments.embedder}",
        "data_dir": str(_data_dir(arguments)),
    }
    with _composing():
        for slot in _SLOTS:
            name = getattr(arguments, slot)
            if name is None:
                document[slot] = None
                continue
            recipes.require_slot(name, slot)
            document[slot] = recipes.describe(name)
    return document


def _reject_embedder_only_options(arguments: argparse.Namespace) -> None:
    """--app and --url compose elsewhere, so a knob meant for a recipe must not be ignored."""
    given = [
        f"--{name.replace('_', '-')}"
        for name in ("data_dir", *_OPTIONAL_SLOTS, *_TUNING)
        if getattr(arguments, name) != _MEMORY_DEFAULTS[name]
    ]
    if given:
        owner = "the application" if arguments.app is not None else "the running owner"
        raise _CompositionError(
            f"{', '.join(given)} apply to --embedder compositions; {owner} owns them here",
            reason="option_not_applicable",
            subject=given[0],
        )


def _open_memory(arguments: argparse.Namespace) -> Memory:
    if arguments.app is not None:
        return _application_memory(arguments.app)
    created: list[Closable] = []

    def build(factory: Callable[[str], _BackendT], name: str | None) -> _BackendT | None:
        if name is None:
            return None
        backend = factory(name)
        created.append(backend)
        return backend

    try:
        with _composing():
            embedder = recipes.embedder(arguments.embedder)
            created.append(embedder)
            answerer = build(recipes.answerer, arguments.answerer)
            transcriber = build(recipes.transcriber, arguments.transcriber)
            vision_describer = build(recipes.vision, arguments.vision)
        return Memory(
            _data_dir(arguments),
            embedder=embedder,
            answerer=answerer,
            transcriber=transcriber,
            vision_describer=vision_describer,
            settings=MemorySettings(
                index_speech=arguments.index_speech,
                minimum_relevance=arguments.minimum_relevance,
                ambiguity_margin=arguments.ambiguity_margin,
                decay_half_life_days=arguments.decay_half_life_days,
            ),
        )
    except BaseException:
        close_quietly(*created)
        raise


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


def _data_dir(arguments: argparse.Namespace) -> Path:
    return Path(arguments.data_dir).expanduser().resolve()


# doctor


def _doctor(arguments: argparse.Namespace, composition: _Document) -> _Document:
    report: _Document = {"source": composition["source"]}
    data_dir: Path | None = None
    state = "owned by the application"
    loaded: dict[str, Closable] = {}
    capabilities: _Document | None = None
    if arguments.app is not None:
        report["app"] = composition["app"]
        report["probe"] = "resolved, not called"
        _application_target_exists(arguments.app)
    else:
        data_dir = _data_dir(arguments)
        state = _data_dir_state(data_dir)
        try:
            for slot in _SLOTS:
                name = getattr(arguments, slot)
                report[slot] = None if name is None else _probe(name, slot, loaded)
            capabilities = _doctor_capabilities(loaded)
        finally:
            close_quietly(*loaded.values())
    return {
        "version": _installed_version(),
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "data_dir": None if data_dir is None else str(data_dir),
        "data_dir_state": state,
        "capabilities": capabilities,
        "composition": report,
    }


def _doctor_capabilities(loaded: Mapping[str, object]) -> _Document | None:
    """Declare what the probed backends can do, without opening the store Memory would."""
    embedder = loaded.get("embedder")
    if not isinstance(embedder, EmbeddingBackend):
        return None
    answerer = loaded.get("answerer")
    transcriber = loaded.get("transcriber")
    vision = loaded.get("vision")
    reranker = loaded.get("reranker")
    try:
        capabilities = declared_capabilities(
            embedder=embedder,
            answerer=answerer if isinstance(answerer, GenerationBackend) else None,
            transcriber=(
                transcriber
                if isinstance(transcriber, (SpeechBackend, TranscriptionBackend))
                else None
            ),
            vision_describer=vision if isinstance(vision, VisionDescriptionBackend) else None,
            reranker=reranker if isinstance(reranker, RerankingBackend) else None,
        )
    except SenseMemError:
        return None
    return capabilities.document()


def _application_target_exists(spec: str) -> None:
    module_name, attribute = _application_target(spec)
    with _composing(spec), _cwd_import_path():
        getattr(import_module(module_name), attribute)


def _load_recipe(slot: str, name: str) -> Closable:
    if slot == "embedder":
        return recipes.embedder(name, load=True)
    if slot == "answerer":
        return recipes.answerer(name, load=True)
    if slot == "transcriber":
        return recipes.transcriber(name, load=True)
    if slot == "vision":
        return recipes.vision(name, load=True)
    raise ValidationError(f"unknown slot: {slot}")


def _probe(name: str, slot: str, loaded: dict[str, Closable]) -> _Document:
    """Construct one recipe with its loader exercised, keeping it for the capability summary."""
    document: _Document = dict(recipes.describe(name))
    document["probe"] = recipes.probe(name)
    try:
        backend = _load_recipe(slot, name)
    except ImportError as error:
        document.update(loader="failed", reason="missing_dependency", detail=error.name)
        return document
    except Exception as error:
        reason = error.reason if isinstance(error, SenseMemError) else "load_failed"
        document.update(
            loader="failed",
            reason=reason,
            detail=" ".join(str(error).split()) or type(error).__name__,
        )
        return document
    loaded[slot] = backend
    document["loader"] = "ok"
    _append_backend_probe_fields(document, backend)
    return document


def _append_backend_probe_fields(document: _Document, backend: Closable) -> None:
    if isinstance(backend, EmbeddingBackend):
        document["embedding_model"] = backend.embedding_model
        document["embedding_space"] = backend.embedding_space
        document["embedding_dimension"] = backend.embedding_dimension
        document["embedding_modalities"] = sorted(
            modality.value for modality in backend.embedding_capabilities
        )
    if isinstance(backend, GenerationBackend):
        document["generation_modalities"] = sorted(
            modality.value for modality in backend.generation_capabilities
        )
    if isinstance(backend, (SpeechBackend, TranscriptionBackend)):
        document["transcription_model"] = backend.transcription_model
        document["transcription_space"] = backend.transcription_space
        document["transcription_modalities"] = sorted(
            modality.value for modality in backend.transcription_capabilities
        )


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
        )
    )


def _capture(memory: Memory, arguments: argparse.Namespace) -> _Document:
    stdin = _stdin(arguments)
    return _memory_document(
        memory.capture(
            _content_input(arguments),
            occurred_at=_optional_time(arguments.occurred_at, "occurred_at"),
            occurred_end=_optional_time(arguments.occurred_end, "occurred_end"),
            metadata=_metadata_value(_json_source(arguments.metadata, stdin)),
            memory_type=MemoryCategory(arguments.memory_type),
            context=_observation_context(_json_source(arguments.context, stdin)),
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
            )
        ]
    }


def _add_stream(memory: Memory, arguments: argparse.Namespace) -> _Document:
    memory_type = MemoryCategory(arguments.memory_type)
    inputs = (
        StreamInput(
            _parts_input(item["content"]),
            occurred_at=_optional_time(item.get("occurred_at"), "occurred_at"),
            occurred_end=_optional_time(item.get("occurred_end"), "occurred_end"),
            metadata=_metadata_value(item.get("metadata")),
            memory_type=memory_type,
            context=_observation_context(item.get("context")),
        )
        for item in _jsonl_stream(arguments.source, _stdin(arguments))
    )
    return {
        "memories": [
            _memory_document(record)
            for record in memory.add_stream(inputs, capture=arguments.capture)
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


def _settle(memory: Memory, arguments: argparse.Namespace) -> _Document:
    return {
        "settled": memory.settle(
            limit=arguments.limit,
            max_attempts=arguments.max_attempts,
            memory_ids=tuple(arguments.memory_ids) or None,
        )
    }


def _pending_captures(memory: Memory, arguments: argparse.Namespace) -> _Document:
    return {
        "pending": [
            {
                "memory_id": pending.memory_id,
                "enqueued_at": _encode_time(pending.enqueued_at),
                "attempts": pending.attempts,
                "last_error": pending.last_error,
                "awaiting": pending.awaiting,
            }
            for pending in memory.pending_captures(
                limit=arguments.limit,
                memory_ids=tuple(arguments.memory_ids) or None,
            )
        ]
    }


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


def _rebuild_index(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    return {"memories": memory.rebuild_index()}


def _optimize(memory: Memory, _arguments: argparse.Namespace) -> _Document:
    memory.optimize()
    return {}


def _timeline(memory: Memory, arguments: argparse.Namespace) -> _Document:
    entries = memory.browse_timeline(
        start=_optional_time(arguments.start, "start"),
        end=_optional_time(arguments.end, "end"),
        level=None if arguments.level is None else EventLevel(arguments.level),
        stream_id=arguments.stream_id,
        include_live=arguments.include_live,
        limit=arguments.limit,
    )
    return {
        "entries": [_dump_model(TimelineEntryResponse.model_validate(entry)) for entry in entries]
    }


def _search_events(memory: Memory, arguments: argparse.Namespace) -> _Document:
    result = memory.search_events(
        _content_input(arguments),
        limit=arguments.limit,
        level=None if arguments.level is None else EventLevel(arguments.level),
        occurred_from=_optional_time(arguments.occurred_from, "occurred_from"),
        occurred_until=_optional_time(arguments.occurred_until, "occurred_until"),
        stream_id=arguments.stream_id,
        include_live=arguments.include_live,
    )
    return {
        "hits": [_memory_document(hit) for hit in result.hits],
        "trace": None if result.trace is None else asdict(result.trace),
    }


def _live_window(memory: Memory, arguments: argparse.Namespace) -> _Document:
    snapshots = memory.live_window(stream_id=arguments.stream_id)
    return {
        "snapshots": [
            _dump_model(LiveWindowSnapshotResponse.model_validate(snap)) for snap in snapshots
        ]
    }


def _zoom(memory: Memory, arguments: argparse.Namespace) -> _Document:
    result = memory.zoom_in(
        arguments.event_id,
        start_ms=arguments.start_ms,
        end_ms=arguments.end_ms,
        resolution=ZoomResolution(arguments.resolution),
        fps=arguments.fps,
        max_frames=arguments.max_frames,
    )
    return _dump_model(zoom_response(result))


def _operate(memory: Memory, arguments: argparse.Namespace) -> _Document:
    payload = _read_source(arguments.operation, _stdin(arguments))
    outcome = memory.operate(
        payload,
        evidence_ids=tuple(arguments.evidence_ids) if arguments.evidence_ids else None,
        query=arguments.query,
    )
    return _dump_model(OperateResponse.model_validate(outcome))


def _compact(memory: Memory, arguments: argparse.Namespace) -> _Document:
    report = memory.compact_events(
        stream_id=arguments.stream_id,
        episode_gap_seconds=arguments.episode_gap_seconds,
        min_atomic_per_episode=arguments.min_atomic_per_episode,
    )
    return _dump_model(CompactionResponse.model_validate(report))


def _retention(memory: Memory, arguments: argparse.Namespace) -> _Document:
    policy = _retention_policy(arguments)
    now = _optional_time(arguments.now, "now")
    return _dump_model(RetentionResponse.model_validate(memory.apply_retention(policy, now=now)))


def _retention_policy(arguments: argparse.Namespace) -> RetentionPolicy | None:
    fields = (
        arguments.max_hot_bytes,
        arguments.max_warm_bytes,
        arguments.hot_ttl_seconds,
        arguments.warm_ttl_seconds,
    )
    if all(value is None for value in fields):
        return None
    return RetentionPolicy(
        max_hot_bytes=arguments.max_hot_bytes,
        max_warm_bytes=arguments.max_warm_bytes,
        hot_ttl_seconds=arguments.hot_ttl_seconds,
        warm_ttl_seconds=arguments.warm_ttl_seconds,
    )


def _entities(memory: Memory, arguments: argparse.Namespace) -> _Document:
    action = arguments.entity_action
    if action == "list":
        return {
            "entities": [
                _entity_document(item) for item in memory.list_entities(limit=arguments.limit)
            ]
        }
    if action == "get":
        entity = memory.get_entity(arguments.entity_id)
        return {"entity": None if entity is None else _entity_document(entity)}
    if action == "upsert":
        state = _metadata_value(_json_source(arguments.state, _stdin(arguments)))
        entity = memory.upsert_entity(
            arguments.entity_id,
            label=arguments.label,
            state=state,
        )
        return _entity_document(entity)
    if action == "delete":
        return {"deleted": memory.delete_entity(arguments.entity_id)}
    raise ValidationError(f"unknown entities action: {action}")


def _ingest_chunk(memory: Memory, arguments: argparse.Namespace) -> _Document:
    stdin = _stdin(arguments)
    occurred_at = _optional_time(arguments.occurred_at, "occurred_at")
    occurred_end = _optional_time(arguments.occurred_end, "occurred_end")
    if occurred_at is None or occurred_end is None:
        raise ValidationError("ingest-chunk requires both --occurred-at and --occurred-end")
    media = tuple(Path(path) for path in arguments.media)
    metadata = _metadata_value(_json_source(arguments.metadata, stdin)) or {}
    chunk = StreamChunk(
        stream_id=arguments.stream_id,
        occurred_at=occurred_at,
        occurred_end=occurred_end,
        text=arguments.text,
        media=media,
        metadata=metadata,
    )
    snapshot, sealed = memory.ingest_chunk(chunk)
    return {
        "snapshot": _dump_model(LiveWindowSnapshotResponse.model_validate(snapshot)),
        "sealed": None if sealed is None else _memory_document(sealed),
    }


def _flush_stream(memory: Memory, arguments: argparse.Namespace) -> _Document:
    sealed = memory.flush_stream(arguments.stream_id)
    return {"sealed": None if sealed is None else _memory_document(sealed)}


_LOCAL: Mapping[str, _LocalCommand] = {
    "add": _add,
    "add-many": _add_many,
    "add-stream": _add_stream,
    "capture": _capture,
    "settle": _settle,
    "pending-captures": _pending_captures,
    "search": _search,
    "ask": _ask,
    "get": _get,
    "list": _list,
    "delete": _delete,
    "stats": _stats,
    "rebuild-index": _rebuild_index,
    "reindex": _rebuild_index,
    "optimize": _optimize,
    "timeline": _timeline,
    "search-events": _search_events,
    "live-window": _live_window,
    "zoom": _zoom,
    "operate": _operate,
    "compact": _compact,
    "retention": _retention,
    "entities": _entities,
    "ingest-chunk": _ingest_chunk,
    "flush-stream": _flush_stream,
}


def _optional_memory_type(arguments: argparse.Namespace) -> MemoryCategory | None:
    value = arguments.memory_type
    return None if value is None else MemoryCategory(value)


# Remote execution against a running owner


def _run_remote(arguments: argparse.Namespace) -> _Document:
    command = arguments.command
    if command == DOCTOR:
        return _remote_doctor(arguments)
    if command not in _REMOTE:
        raise _CompositionError(
            f"{command} has no /v1 route, so it cannot run against --url; the Python SDK and a "
            "local --app or --embedder composition support it",
            reason="unsupported_in_remote_mode",
            subject=command,
        )
    method, path, body = _REMOTE[command](arguments)
    document = request_json(arguments.url, method, path, body, _remote_timeout(arguments))
    return _REMOTE_RESULT[command](document) if command in _REMOTE_RESULT else document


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
    return "POST", "/v1/memories", body


def _remote_settle(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {"limit": arguments.limit, "max_attempts": arguments.max_attempts}
    _put(body, "memory_ids", list(arguments.memory_ids) or None)
    return "POST", "/v1/memories/settle", body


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
    _put(
        body,
        "scope",
        _optional_document(_retrieval_scope(_json_source(arguments.scope, _stdin(arguments)))),
    )
    return body


def _remote_list(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    query = {"limit": arguments.limit}
    if arguments.cursor is not None:
        query["cursor"] = arguments.cursor
    return "GET", f"/v1/memories?{urlencode(query)}", None


def _remote_timeline(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    params: list[tuple[str, object]] = [
        ("include_live", str(bool(arguments.include_live)).lower()),
        ("limit", arguments.limit),
    ]
    if arguments.start is not None:
        params.append(("start", _remote_time(arguments.start, "start")))
    if arguments.end is not None:
        params.append(("end", _remote_time(arguments.end, "end")))
    if arguments.level is not None:
        params.append(("level", arguments.level))
    if arguments.stream_id is not None:
        params.append(("stream_id", arguments.stream_id))
    return "GET", f"/v1/timeline?{urlencode(params)}", None


def _remote_search_events(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {
        "query": _content_value(arguments),
        "limit": arguments.limit,
        "include_live": arguments.include_live,
    }
    _put(body, "level", arguments.level)
    _put(body, "occurred_from", _remote_time(arguments.occurred_from, "occurred_from"))
    _put(body, "occurred_until", _remote_time(arguments.occurred_until, "occurred_until"))
    _put(body, "stream_id", arguments.stream_id)
    return "POST", "/v1/events/search", body


def _remote_live_window(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    if arguments.stream_id is None:
        return "GET", "/v1/live-window", None
    return "GET", f"/v1/live-window?{urlencode({'stream_id': arguments.stream_id})}", None


def _remote_zoom(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {
        "resolution": arguments.resolution,
        "fps": arguments.fps,
        "max_frames": arguments.max_frames,
    }
    _put(body, "start_ms", arguments.start_ms)
    _put(body, "end_ms", arguments.end_ms)
    return "POST", f"/v1/events/{_segment(arguments.event_id)}/zoom", body


def _remote_operate(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {
        "operation": _read_source(arguments.operation, _stdin(arguments)),
        "query": arguments.query,
    }
    if arguments.evidence_ids:
        body["evidence_ids"] = list(arguments.evidence_ids)
    return "POST", "/v1/operate", body


def _remote_compact(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {
        "episode_gap_seconds": arguments.episode_gap_seconds,
        "min_atomic_per_episode": arguments.min_atomic_per_episode,
    }
    _put(body, "stream_id", arguments.stream_id)
    return "POST", "/v1/events/compact", body


def _remote_retention(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    body: _Document = {}
    _put(body, "max_hot_bytes", arguments.max_hot_bytes)
    _put(body, "max_warm_bytes", arguments.max_warm_bytes)
    _put(body, "hot_ttl_seconds", arguments.hot_ttl_seconds)
    _put(body, "warm_ttl_seconds", arguments.warm_ttl_seconds)
    _put(body, "now", _remote_time(arguments.now, "now"))
    return "POST", "/v1/retention/apply", body


def _remote_entities(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    action = arguments.entity_action
    if action == "list":
        return "GET", f"/v1/entities?{urlencode({'limit': arguments.limit})}", None
    if action == "get":
        return "GET", f"/v1/entities/{_segment(arguments.entity_id)}", None
    if action == "upsert":
        body: _Document = {}
        _put(body, "label", arguments.label)
        _put(body, "state", _metadata_value(_json_source(arguments.state, _stdin(arguments))))
        return "PUT", f"/v1/entities/{_segment(arguments.entity_id)}", body
    if action == "delete":
        return "DELETE", f"/v1/entities/{_segment(arguments.entity_id)}", None
    raise ValidationError(f"unknown entities action: {action}")


def _remote_ingest_chunk(arguments: argparse.Namespace) -> tuple[str, str, _Document | None]:
    if arguments.media:
        raise _CompositionError(
            "local file media paths cannot be sent to a remote owner via ingest-chunk",
            reason="unsupported_in_remote_mode",
            subject="--media",
        )
    occurred_at = _remote_time(arguments.occurred_at, "occurred_at")
    occurred_end = _remote_time(arguments.occurred_end, "occurred_end")
    if occurred_at is None or occurred_end is None:
        raise ValidationError("ingest-chunk requires both --occurred-at and --occurred-end")
    body: _Document = {
        "stream_id": arguments.stream_id,
        "occurred_at": occurred_at,
        "occurred_end": occurred_end,
        "text": arguments.text,
        "metadata": _metadata_value(_json_source(arguments.metadata, _stdin(arguments))) or {},
    }
    return "POST", "/v1/streams/chunk", body


_REMOTE: Mapping[str, _RemoteCommand] = {
    "add": _remote_add,
    "capture": lambda a: ("POST", "/v1/memories/capture", _remote_add(a)[2]),
    "settle": _remote_settle,
    "search": lambda a: (
        "POST",
        "/v1/search",
        {**_remote_query("query", a), "explain": a.explain},
    ),
    "ask": lambda a: ("POST", "/v1/ask", _remote_query("question", a)),
    "get": lambda a: ("GET", f"/v1/memories/{_segment(a.memory_id)}", None),
    "list": _remote_list,
    "delete": lambda a: ("DELETE", f"/v1/memories/{_segment(a.memory_id)}", None),
    "stats": lambda _a: ("GET", "/v1/stats", None),
    "timeline": _remote_timeline,
    "search-events": _remote_search_events,
    "live-window": _remote_live_window,
    "zoom": _remote_zoom,
    "operate": _remote_operate,
    "compact": _remote_compact,
    "retention": _remote_retention,
    "entities": _remote_entities,
    "ingest-chunk": _remote_ingest_chunk,
    "flush-stream": lambda a: ("POST", f"/v1/streams/{_segment(a.stream_id)}/flush", None),
}
_REMOTE_RESULT: Mapping[str, _RemoteResultTransform] = {}


def _remote_doctor(arguments: argparse.Namespace) -> _Document:
    return {
        "version": _installed_version(),
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "url": arguments.url,
        "health": request_json(
            arguments.url, "GET", "/v1/health", None, _remote_timeout(arguments)
        ),
        "composition": {"source": f"--url {arguments.url}", "owner": "remote"},
    }


def _remote_timeout(arguments: argparse.Namespace) -> float:
    return (
        _DEFAULT_REMOTE_TIMEOUT_SECONDS if arguments.timeout is None else float(arguments.timeout)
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


def _optional_time(value: object, name: str) -> datetime | None:
    if value is None:
        return None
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


def _remote_time(value: object, name: str) -> str | None:
    parsed = _optional_time(value, name)
    return None if parsed is None else _encode_time(parsed)


def _put(body: _Document, name: str, value: object) -> None:
    if value is not None:
        body[name] = value


# Output


def _dump_model(model: BaseModel) -> _Document:
    dumped: object = model.model_dump(mode="json")
    assert isinstance(dumped, dict)
    return dumped


def _entity_document(entity: EntityState) -> _Document:
    return _dump_model(EntityResponse.model_validate(entity))


def _memory_document(record: MemoryRecord | SearchHit) -> _Document:
    schema = SearchHitResponse if isinstance(record, SearchHit) else MemoryResponse
    return _dump_model(schema.model_validate(record))


def _encode_time(value: datetime) -> str:
    text = value.isoformat()
    return f"{text[:-6]}Z" if text.endswith("+00:00") else text


def _document(value: _DataclassInstance) -> _Document:
    encoded = _json_native(asdict(value))
    assert isinstance(encoded, dict)
    return encoded


def _json_native(value: object) -> object:
    if isinstance(value, datetime):
        return _encode_time(value)
    if isinstance(value, Blob):
        return {"media_type": value.media_type, "size_bytes": len(value.data), "name": value.name}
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
    name: (
        getattr(MemorySettings(), _MEMORY_KEYWORDS.get(name, name))
        if name in _TUNING
        else _default("__init__", _MEMORY_KEYWORDS.get(name, name))
    )
    for name in ("data_dir", *_OPTIONAL_SLOTS, *_TUNING)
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
        help="local memory directory (default: %(default)s)",
    )
    composition = parser.add_mutually_exclusive_group()
    composition.add_argument("--app", metavar="MODULE:ATTR", help="an application-composed Memory")
    composition.add_argument("--embedder", metavar="NAME", help=f"one of: {_recipes()}")
    composition.add_argument("--url", metavar="URL", help="address a running owner over /v1")
    parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        metavar="SECONDS",
        help=f"remote request timeout (default: {_DEFAULT_REMOTE_TIMEOUT_SECONDS:g})",
    )
    parser.add_argument("--answerer", metavar="NAME", help="generation recipe, with --embedder")
    parser.add_argument("--transcriber", metavar="NAME", help="speech recipe, with --embedder")
    parser.add_argument(
        "--vision", metavar="NAME", help="visual description recipe, with --embedder"
    )
    parser.add_argument(
        "--index-speech",
        action=argparse.BooleanOptionalAction,
        default=_MEMORY_DEFAULTS["index_speech"],
        help="index transcripts on add (default: %(default)s)",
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
    _progressive_commands(commands)
    _lifecycle_and_entity_commands(commands)


def _core_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    for name, help_text in (
        ("add", "store one memory"),
        ("capture", "store one memory without model work; settle makes it searchable"),
    ):
        observation = _content_command(commands, name, help_text)
        observation.add_argument("--occurred-at", metavar="TIME", help="ISO 8601 event start")
        observation.add_argument("--occurred-end", metavar="TIME", help="ISO 8601 event end")
        observation.add_argument(
            "--metadata", metavar="JSON", help="application metadata object, @PATH, or -"
        )
        observation.add_argument(
            "--context", metavar="JSON", help="typed observation context, @PATH, or -"
        )
        _memory_type_option(observation, name)
    batch = commands.add_parser("add-many", help="store a JSONL batch in one transaction")
    batch.add_argument("source", nargs="?", default=_STDIN, metavar="JSONL", help="@PATH or -")
    _memory_type_option(batch, "add_many")
    stream = commands.add_parser("add-stream", help="store completed JSONL items incrementally")
    stream.add_argument("source", nargs="?", default=_STDIN, metavar="JSONL", help="@PATH or -")
    stream.add_argument("--capture", action="store_true")
    _memory_type_option(stream, "add")
    for operation in ("search", "ask"):
        name = operation.replace("_", "-")
        command = _content_command(commands, name, f"{name} memories")
        command.add_argument("--limit", type=int, default=_default(operation, "limit"))
        _memory_type_option(command, operation)
        command.add_argument("--reference-at", metavar="TIME")
        command.add_argument("--scope", metavar="JSON")
        if operation != "ask":
            command.add_argument("--explain", action="store_true")
            command.add_argument("--occurred-from", metavar="TIME")
            command.add_argument("--occurred-until", metavar="TIME")
    for name, help_text in (("get", "read one memory"), ("delete", "delete one memory")):
        commands.add_parser(name, help=help_text).add_argument("memory_id", metavar="MEMORY_ID")
    listing = commands.add_parser("list", help="list newest memories")
    listing.add_argument("--limit", type=int, default=_default("list", "limit"))
    listing.add_argument("--cursor")
    settle = commands.add_parser("settle", help="enrich and index captured memories")
    settle.add_argument("--limit", type=int, default=_default("settle", "limit"))
    settle.add_argument("--max-attempts", type=int, default=_default("settle", "max_attempts"))
    settle.add_argument("memory_ids", nargs="*", metavar="MEMORY_ID")
    pending = commands.add_parser("pending-captures", help="list unsettled captured memories")
    pending.add_argument("--limit", type=int, default=_default("pending_captures", "limit"))
    pending.add_argument("memory_ids", nargs="*", metavar="MEMORY_ID")
    for name, help_text in (
        ("stats", "inspect store counts, tier totals, and live streams"),
        ("rebuild-index", "rebuild the search index from SQLite"),
        ("reindex", "rebuild the search index from SQLite"),
        ("optimize", "merge staged index vectors"),
        (DOCTOR, "resolve the composition and exercise each loader"),
    ):
        commands.add_parser(name, help=help_text)


def _progressive_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    timeline = commands.add_parser("timeline", help="browse coarse timeline event summaries")
    timeline.add_argument("--start", metavar="TIME")
    timeline.add_argument("--end", metavar="TIME")
    timeline.add_argument("--level", choices=[item.value for item in EventLevel])
    timeline.add_argument("--stream-id")
    timeline.add_argument("--include-live", action=argparse.BooleanOptionalAction, default=True)
    timeline.add_argument("--limit", type=int, default=_default("browse_timeline", "limit"))

    events = _content_command(commands, "search-events", "search persisted and live events")
    events.add_argument("--limit", type=int, default=_default("search_events", "limit"))
    events.add_argument("--level", choices=[item.value for item in EventLevel])
    events.add_argument("--occurred-from", metavar="TIME")
    events.add_argument("--occurred-until", metavar="TIME")
    events.add_argument("--stream-id")
    events.add_argument("--include-live", action=argparse.BooleanOptionalAction, default=True)

    live = commands.add_parser("live-window", help="inspect open events in the live ring buffer")
    live.add_argument("--stream-id")

    zoom = commands.add_parser("zoom", help="extract high-resolution media slices for an event")
    zoom.add_argument("event_id", metavar="EVENT_ID")
    zoom.add_argument("--start-ms", type=int)
    zoom.add_argument("--end-ms", type=int)
    zoom.add_argument(
        "--resolution",
        choices=[item.value for item in ZoomResolution],
        default=ZoomResolution.CLIP.value,
    )
    zoom.add_argument("--fps", type=float, default=_default("zoom_in", "fps"))
    zoom.add_argument("--max-frames", type=int, default=_default("zoom_in", "max_frames"))

    operate = commands.add_parser("operate", help="execute a deterministic evidence operation")
    operate.add_argument("--operation", required=True, metavar="JSON")
    operate.add_argument("--evidence-id", dest="evidence_ids", action="append", metavar="ID")
    operate.add_argument("--query", default="")


def _lifecycle_and_entity_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    compact = commands.add_parser("compact", help="compact atomic events into episodes and days")
    compact.add_argument("--stream-id")
    compact.add_argument(
        "--episode-gap-seconds",
        type=float,
        default=_default("compact_events", "episode_gap_seconds"),
    )
    compact.add_argument(
        "--min-atomic-per-episode",
        type=int,
        default=_default("compact_events", "min_atomic_per_episode"),
    )

    retention = commands.add_parser("retention", help="apply hot/warm/cold tiered retention")
    retention.add_argument("--max-hot-bytes", type=int)
    retention.add_argument("--max-warm-bytes", type=int)
    retention.add_argument("--hot-ttl-seconds", type=float)
    retention.add_argument("--warm-ttl-seconds", type=float)
    retention.add_argument("--now", metavar="TIME")

    entities = commands.add_parser("entities", help="manage lightweight entity clusters")
    sub = entities.add_subparsers(dest="entity_action", required=True, metavar="ACTION")
    e_list = sub.add_parser("list", help="list entities")
    e_list.add_argument("--limit", type=int, default=_default("list_entities", "limit"))
    sub.add_parser("get", help="read one entity").add_argument("entity_id", metavar="ENTITY_ID")
    e_upsert = sub.add_parser("upsert", help="create or update an entity")
    e_upsert.add_argument("entity_id", metavar="ENTITY_ID")
    e_upsert.add_argument("--label")
    e_upsert.add_argument("--state", metavar="JSON")
    sub.add_parser("delete", help="delete an entity").add_argument("entity_id", metavar="ENTITY_ID")

    chunk = commands.add_parser("ingest-chunk", help="append a streaming chunk to live window")
    chunk.add_argument("--stream-id", default="default")
    chunk.add_argument("--occurred-at", required=True, metavar="TIME")
    chunk.add_argument("--occurred-end", required=True, metavar="TIME")
    chunk.add_argument("--text", default="")
    chunk.add_argument("--media", action="append", default=[], metavar="PATH")
    chunk.add_argument("--metadata", metavar="JSON")

    flush = commands.add_parser("flush-stream", help="force-seal an open stream in live window")
    flush.add_argument("stream_id", metavar="STREAM_ID")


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


def _recipes() -> str:
    return ", ".join(recipes.names())


def _version() -> str:
    try:
        return _installed_version()
    except PackageNotFoundError:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
