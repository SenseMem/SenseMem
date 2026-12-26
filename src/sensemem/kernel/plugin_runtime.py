"""PluginRuntime kernel plane: unified registration, fault isolation, and circuit breakers."""

from __future__ import annotations

import math
import multiprocessing
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from typing import TypeVar, cast

from sensemem._validation import nonempty_text, positive_finite, positive_int
from sensemem.exceptions import SenseMemError, ValidationError
from sensemem.infrastructure.local.store.evidence_axis import EvidenceAxisStore
from sensemem.plugin_abi import (
    DEFAULT_DEVICE_PROFILE,
    AgentToolContext,
    AgentToolMemoryView,
    AgentToolPlugin,
    BreakerSnapshot,
    BreakerStatus,
    DeviceProfileConfig,
    EmbeddingPlugin,
    GenerationPlugin,
    IsolationMode,
    OmniPlugin,
    PluginExecutionResult,
    PluginInput,
    PluginManifest,
    PluginOutput,
    PluginRole,
    PolicyKind,
    PolicyPlugin,
    ReadContext,
    ReadPolicyPlugin,
    ReadProposal,
    RuntimePlugin,
    ToolPhase,
    ToolSpec,
    TriggerTier,
    _mime_matches,
    validate_plugin_output,
)

_MP_CTX = multiprocessing.get_context("spawn")
_PLUGIN_ROLES = frozenset(
    {"stream", "agent_tool", "policy", "read_policy", "embedding", "generation"}
)
_ItemT = TypeVar("_ItemT")
_T = TypeVar("_T")


def _sanitize_plugin_error(error: BaseException) -> str:
    if isinstance(error, SenseMemError):
        return f"{type(error).__name__}: {error}"
    if isinstance(error, RuntimeError):
        msg = str(error)
        if msg.startswith(("embed_failed:", "generation_failed:")):
            return msg
    return f"{type(error).__name__}: plugin execution failed"


def run_wave_tasks(
    items: Sequence[_ItemT],
    task: Callable[[_ItemT], _T],
    *,
    max_workers: int | None = None,
) -> tuple[_T, ...]:
    """Execute independent wave tasks concurrently while preserving deterministic item order."""
    if max_workers is not None:
        positive_int(max_workers, "max_workers")
    if not items:
        return ()
    workers = len(items) if max_workers is None else min(len(items), max_workers)
    if workers <= 1:
        return tuple(task(item) for item in items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sensemem-wave") as pool:
        futures = [pool.submit(copy_context().run, task, item) for item in items]
        return tuple(future.result() for future in futures)


def _dispatch_worker_op(plugin: RuntimePlugin, message: tuple[object, ...]) -> object:
    op = message[0]
    if op == "stream":
        _, tier, plugin_input = message
        return cast(OmniPlugin, plugin).process(
            cast(TriggerTier, tier), cast(PluginInput, plugin_input)
        )
    if op == "read_policy":
        _, context = message
        return cast(ReadPolicyPlugin, plugin).rank(cast(ReadContext, context))
    if op == "embedding":
        _, items, task = message
        return cast(EmbeddingPlugin, plugin).embed(cast(Sequence[object], items), task=str(task))
    if op == "generation":
        _, prompt, hits, answer_policy = message
        return cast(GenerationPlugin, plugin).generate(
            prompt, cast(Sequence[object], hits), answer_policy=str(answer_policy)
        )
    if op == "agent_tool":
        _, tool_name, arguments, ctx_data = message
        ctx_map = cast(Mapping[str, object], ctx_data)
        phase_val: ToolPhase = "speaking" if ctx_map.get("phase") == "speaking" else "listening"
        raw_meta = ctx_map.get("metadata")
        slim_ctx = AgentToolContext(
            memory=None,
            stream_id=str(ctx_map.get("stream_id", "")),
            active_unit_index=cast(int | None, ctx_map.get("active_unit_index")),
            phase=phase_val,
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )
        return cast(AgentToolPlugin, plugin).invoke_tool(
            str(tool_name), cast(Mapping[str, object], arguments), slim_ctx
        )
    if op == "policy":
        _, method_name, args, kwargs = message
        target = getattr(plugin, str(method_name))
        return target(*cast(tuple[object, ...], args), **cast(dict[str, object], kwargs))
    raise ValidationError(f"unsupported worker op: {op!r}")


def _plugin_worker_loop(conn: Connection, plugin: RuntimePlugin) -> None:
    """Top-level spawn worker loop for optional process-level fault recovery."""
    try:
        conn.send("ready")
        while True:
            try:
                message = conn.recv()
            except EOFError:
                break
            if message is None:
                break
            try:
                output = _dispatch_worker_op(plugin, message)
                conn.send(("ok", output))
            except Exception as error:
                conn.send(("error", _sanitize_plugin_error(error)))
    finally:
        with suppress(Exception):
            plugin.close()
        with suppress(Exception):
            conn.close()


class _CircuitBreaker:
    def __init__(
        self,
        *,
        plugin_id: str,
        store: EvidenceAxisStore,
        failure_threshold: int,
        cooldown_ns: int,
    ) -> None:
        self._plugin_id = plugin_id
        self._store = store
        self._failure_threshold = failure_threshold
        self._cooldown_ns = cooldown_ns
        self._lock = threading.Lock()
        self._probe_in_flight = False
        persisted = store.load_breaker(plugin_id)
        if persisted is None:
            self._state = BreakerSnapshot(
                plugin_id=plugin_id,
                state="closed",
                consecutive_failures=0,
                opened_at_ns=None,
                total_calls=0,
                total_timeouts=0,
                latency_ewma_ms=0.0,
            )
            store.save_breaker(self._state)
        elif persisted.state == "open":
            now_ns = time.time_ns()
            if persisted.opened_at_ns is None or persisted.opened_at_ns > now_ns:
                self._state = BreakerSnapshot(
                    plugin_id=persisted.plugin_id,
                    state="open",
                    consecutive_failures=persisted.consecutive_failures,
                    opened_at_ns=now_ns,
                    total_calls=persisted.total_calls,
                    total_timeouts=persisted.total_timeouts,
                    latency_ewma_ms=persisted.latency_ewma_ms,
                )
                store.save_breaker(self._state)
            else:
                self._state = persisted
        else:
            self._state = persisted

    def allow(self, now_ns: int) -> tuple[bool, BreakerStatus]:
        with self._lock:
            if self._state.state == "open":
                opened = self._state.opened_at_ns
                if opened is None:
                    self._state = BreakerSnapshot(
                        plugin_id=self._plugin_id,
                        state="half_open",
                        consecutive_failures=self._state.consecutive_failures,
                        opened_at_ns=None,
                        total_calls=self._state.total_calls,
                        total_timeouts=self._state.total_timeouts,
                        latency_ewma_ms=self._state.latency_ewma_ms,
                    )
                    self._probe_in_flight = True
                    self._store.save_breaker(self._state)
                    return True, "half_open"
                if opened > now_ns:
                    self._state = BreakerSnapshot(
                        plugin_id=self._plugin_id,
                        state="open",
                        consecutive_failures=self._state.consecutive_failures,
                        opened_at_ns=now_ns,
                        total_calls=self._state.total_calls,
                        total_timeouts=self._state.total_timeouts,
                        latency_ewma_ms=self._state.latency_ewma_ms,
                    )
                    self._store.save_breaker(self._state)
                    return False, "open"
                if now_ns - opened >= self._cooldown_ns:
                    self._state = BreakerSnapshot(
                        plugin_id=self._plugin_id,
                        state="half_open",
                        consecutive_failures=self._state.consecutive_failures,
                        opened_at_ns=self._state.opened_at_ns,
                        total_calls=self._state.total_calls,
                        total_timeouts=self._state.total_timeouts,
                        latency_ewma_ms=self._state.latency_ewma_ms,
                    )
                    self._probe_in_flight = True
                    self._store.save_breaker(self._state)
                    return True, "half_open"
                return False, "open"
            if self._state.state == "half_open":
                if self._probe_in_flight:
                    return False, "half_open"
                self._probe_in_flight = True
                return True, "half_open"
            return True, self._state.state

    def release_probe(self) -> None:
        with self._lock:
            self._probe_in_flight = False

    def reopen_probe(self) -> None:
        """Return an aborted half-open probe to `open` without incrementing failures."""
        with self._lock:
            self._probe_in_flight = False
            if self._state.state == "half_open":
                next_state = BreakerSnapshot(
                    plugin_id=self._plugin_id,
                    state="open",
                    consecutive_failures=self._state.consecutive_failures,
                    opened_at_ns=self._state.opened_at_ns or time.time_ns(),
                    total_calls=self._state.total_calls,
                    total_timeouts=self._state.total_timeouts,
                    latency_ewma_ms=self._state.latency_ewma_ms,
                )
                self._state = next_state
                self._store.save_breaker(next_state)

    def is_currently_open(self, now_ns: int | None = None) -> bool:
        """Return True only when the breaker is open and its cooldown has not yet expired."""
        ts = time.time_ns() if now_ns is None else now_ns
        with self._lock:
            if self._state.state != "open":
                return False
            opened = self._state.opened_at_ns
            if opened is None or opened > ts:
                return False
            return (ts - opened) < self._cooldown_ns

    def record(
        self, *, ok: bool, timed_out: bool, elapsed_ms: float, now_ns: int
    ) -> BreakerSnapshot:
        with self._lock:
            self._probe_in_flight = False
            prev_status = self._state.state
            calls = self._state.total_calls + 1
            timeouts = self._state.total_timeouts + (1 if timed_out else 0)
            prev_ewma = self._state.latency_ewma_ms
            ewma = elapsed_ms if prev_ewma == 0.0 else (0.3 * elapsed_ms + 0.7 * prev_ewma)
            if ok:
                next_state = BreakerSnapshot(
                    plugin_id=self._plugin_id,
                    state="closed",
                    consecutive_failures=0,
                    opened_at_ns=None,
                    total_calls=calls,
                    total_timeouts=timeouts,
                    latency_ewma_ms=ewma,
                )
            else:
                failures = self._state.consecutive_failures + 1
                is_open = self._state.state == "half_open" or failures >= self._failure_threshold
                status: BreakerStatus = "open" if is_open else "closed"
                opened_at = now_ns if is_open else self._state.opened_at_ns
                next_state = BreakerSnapshot(
                    plugin_id=self._plugin_id,
                    state=status,
                    consecutive_failures=failures,
                    opened_at_ns=opened_at,
                    total_calls=calls,
                    total_timeouts=timeouts,
                    latency_ewma_ms=ewma,
                )
            self._state = next_state
            state_changed = next_state.state != prev_status
            if state_changed or not ok:
                self._store.save_breaker(next_state)
            return next_state

    def flush(self) -> None:
        """Persist latest breaker telemetry counters to SQLite on shutdown."""
        with self._lock:
            snap = self._state
        with suppress(Exception):
            self._store.save_breaker(snap)

    def snapshot(self) -> BreakerSnapshot:
        with self._lock:
            return self._state


class _WorkerHandle:
    def __init__(self, plugin: RuntimePlugin) -> None:
        parent_conn, child_conn = _MP_CTX.Pipe()
        proc = _MP_CTX.Process(
            target=_plugin_worker_loop,
            args=(child_conn, plugin),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self.conn: Connection = parent_conn
        self.proc: SpawnProcess = proc
        if not self.conn.poll(10.0) or self.conn.recv() != "ready":
            self.kill()
            raise RuntimeError("plugin worker process failed startup handshake")

    def call(self, message: object, timeout_s: float) -> tuple[str, object, bool]:
        self.conn.send(message)
        if not self.conn.poll(timeout_s):
            self.kill()
            return "timeout", "plugin process timed out", True
        kind, payload = self.conn.recv()
        return str(kind), payload, False

    def kill(self) -> None:
        pid = self.proc.pid
        if pid is not None and self.proc.is_alive():
            with suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        self.proc.join(timeout=1.0)
        with suppress(Exception):
            self.conn.close()

    def close(self) -> None:
        if self.proc.is_alive():
            with suppress(Exception):
                self.conn.send(None)
            self.proc.join(timeout=0.5)
        if self.proc.is_alive():
            self.kill()
        else:
            with suppress(Exception):
                self.conn.close()


class _ProcessExecutor:
    def __init__(
        self,
        plugin: RuntimePlugin,
        *,
        max_standby: int,
        max_concurrency: int = 1,
    ) -> None:
        self._plugin = plugin
        self._max_standby = max_standby
        self._max_workers = max(1, max_concurrency)
        self._lock = threading.Lock()
        self._closed = False
        self._replenish_scheduled = False
        self._slots = threading.BoundedSemaphore(self._max_workers)
        self._idle: deque[_WorkerHandle] = deque()
        self._active: set[_WorkerHandle] = set()
        self._standby: deque[_WorkerHandle] = deque()
        try:
            self._idle.append(_WorkerHandle(plugin))
            for _ in range(max_standby):
                self._standby.append(_WorkerHandle(plugin))
        except Exception:
            while self._idle:
                self._idle.popleft().close()
            while self._standby:
                self._standby.popleft().close()
            raise
        self._replenish_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="sensemem-standby")
            if max_standby > 0
            else None
        )

    def _next_replenish_target_locked(self) -> str | None:
        if self._closed or self._max_standby <= 0:
            self._replenish_scheduled = False
            return None
        if not self._idle and not self._active:
            return "idle"
        if len(self._standby) < self._max_standby:
            return "standby"
        self._replenish_scheduled = False
        return None

    def _install_handle_locked(self, target: str, handle: _WorkerHandle) -> _WorkerHandle | None:
        if self._closed:
            self._replenish_scheduled = False
            return handle
        if target == "idle" and not self._idle and not self._active:
            self._idle.append(handle)
            return None
        if len(self._standby) < self._max_standby:
            self._standby.append(handle)
            return None
        self._replenish_scheduled = False
        return handle

    def _replenish(self) -> None:
        try:
            while True:
                with self._lock:
                    target = self._next_replenish_target_locked()
                if target is None:
                    return
                try:
                    handle = _WorkerHandle(self._plugin)
                except Exception:
                    with self._lock:
                        self._replenish_scheduled = False
                    return
                with self._lock:
                    discard = self._install_handle_locked(target, handle)
                if discard is not None:
                    discard.close()
                    return
        except BaseException:
            with self._lock:
                self._replenish_scheduled = False
            raise

    def _claim_replenish_pool_locked(self) -> ThreadPoolExecutor | None:
        if (
            self._closed
            or self._max_standby <= 0
            or self._replenish_pool is None
            or self._replenish_scheduled
            or ((self._idle or self._active) and len(self._standby) >= self._max_standby)
        ):
            return None
        self._replenish_scheduled = True
        return self._replenish_pool

    def _pop_existing_handle_locked(self) -> _WorkerHandle | None:
        if self._idle:
            handle = self._idle.popleft()
            self._active.add(handle)
            return handle
        if self._standby:
            handle = self._standby.popleft()
            self._active.add(handle)
            return handle
        return None

    def _release_handle(self, handle: _WorkerHandle, *, healthy: bool) -> None:
        close_after = False
        pool_to_submit: ThreadPoolExecutor | None = None
        with self._lock:
            self._active.discard(handle)
            if healthy and not self._closed:
                self._idle.append(handle)
            elif healthy:
                close_after = True
            pool_to_submit = self._claim_replenish_pool_locked()
        if close_after:
            handle.close()
        self._slots.release()
        if pool_to_submit is not None:
            try:
                pool_to_submit.submit(self._replenish)
            except RuntimeError:
                with self._lock:
                    self._replenish_scheduled = False

    def call(self, message: object, timeout_s: float) -> tuple[str, object, bool]:
        deadline_ns = time.perf_counter_ns() + int(max(0.0, timeout_s) * 1_000_000_000)
        if not self._slots.acquire(timeout=timeout_s):
            return "timeout", "plugin process pool saturated", False
        slot_remaining_s = (deadline_ns - time.perf_counter_ns()) / 1_000_000_000.0
        handle: _WorkerHandle | None = None
        healthy = False
        try:
            if slot_remaining_s <= 0.0:
                healthy = True
                return "timeout", "plugin process pool saturated", False
            with self._lock:
                if self._closed:
                    return "unregistered", "plugin was unregistered", False
                handle = self._pop_existing_handle_locked()
            if handle is None:
                # Spawn outside self._lock so cold starts never serialize other workers.
                spawned = _WorkerHandle(self._plugin)
                with self._lock:
                    if self._closed:
                        discard = True
                    else:
                        discard = False
                        self._active.add(spawned)
                        handle = spawned
                if discard:
                    spawned.close()
                    return "unregistered", "plugin was unregistered", False
            assert handle is not None
            try:
                kind, payload, killed = handle.call(message, slot_remaining_s)
            except (EOFError, BrokenPipeError, OSError, ValueError) as error:
                handle.kill()
                if self._closed:
                    return "unregistered", "plugin was unregistered", False
                return "error", _sanitize_plugin_error(error), False
            healthy = not killed
            return kind, payload, killed
        finally:
            if handle is not None:
                self._release_handle(handle, healthy=healthy)
            else:
                self._slots.release()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pool = self._replenish_pool
            self._replenish_pool = None
            handles = (*self._idle, *self._active, *self._standby)
            self._idle.clear()
            self._active.clear()
            self._standby.clear()
        for handle in handles:
            handle.close()
        if pool is not None:
            pool.shutdown(wait=True)


def _validate_tool_output(payload: object) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise ValidationError("agent tool plugin must return a mapping")
    return dict(payload)


def _validate_read_proposal(payload: object, context: ReadContext) -> ReadProposal:
    if not isinstance(payload, ReadProposal):
        raise ValidationError("read policy plugin must return a ReadProposal instance")
    candidate_ids = {candidate.span_id for candidate in context.candidates}
    unknown = [span_id for span_id, _ in payload.ranked_scores if span_id not in candidate_ids]
    if unknown:
        raise ValidationError(f"read proposal references unknown candidate span_ids: {unknown}")
    return payload


def _validate_embedding_output(
    payload: object, expected_count: int
) -> tuple[tuple[float, ...], ...]:
    if isinstance(payload, str | bytes) or not isinstance(payload, Sequence):
        raise ValidationError("embedding plugin must return a sequence of float vectors")
    if len(payload) != expected_count:
        raise ValidationError(
            f"embedding plugin returned {len(payload)} vectors for {expected_count} items"
        )
    vectors: list[tuple[float, ...]] = []
    expected_dim: int | None = None
    for raw_vec in payload:
        if isinstance(raw_vec, str | bytes) or not isinstance(raw_vec, Sequence) or not raw_vec:
            raise ValidationError("each embedding vector must be a non-empty float sequence")
        coords: list[float] = []
        for value in raw_vec:
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise ValidationError("embedding vectors must contain only finite numbers")
            coords.append(float(value))
        if expected_dim is None:
            expected_dim = len(coords)
        elif len(coords) != expected_dim:
            raise ValidationError("embedding vectors in a batch must have uniform dimension")
        vectors.append(tuple(coords))
    return tuple(vectors)


def _validate_generation_output(payload: object) -> object:
    if payload is None:
        raise ValidationError("generation plugin must return a non-None output")
    return payload


def _build_dependency_graph(
    manifests: Iterable[PluginManifest],
) -> tuple[dict[str, PluginManifest], dict[str, tuple[str, ...]]]:
    by_id = {manifest.plugin_id: manifest for manifest in manifests}
    providers: dict[str, list[str]] = {}
    for manifest in by_id.values():
        for cap in manifest.capabilities:
            providers.setdefault(cap, []).append(manifest.plugin_id)
    deps_by_id: dict[str, tuple[str, ...]] = {}
    for pid, manifest in by_id.items():
        deps = {
            provider_id
            for cap in manifest.depends_on_capabilities
            for provider_id in providers.get(cap, ())
        }
        deps_by_id[pid] = tuple(sorted(deps))
    return by_id, deps_by_id


def _validate_no_dependency_cycles(manifests: Iterable[PluginManifest]) -> None:
    by_id, deps_by_id = _build_dependency_graph(manifests)
    # 0 = unvisited, 1 = visiting, 2 = visited
    state: dict[str, int] = {}

    def dfs(pid: str) -> None:
        state[pid] = 1
        for dep_id in deps_by_id[pid]:
            dep_state = state.get(dep_id, 0)
            if dep_state == 1:
                raise ValidationError(
                    f"plugin capability dependency cycle involving {pid} -> {dep_id}"
                )
            if dep_state == 0:
                dfs(dep_id)
        state[pid] = 2

    for pid in sorted(by_id):
        if state.get(pid, 0) == 0:
            dfs(pid)


class _RegisteredPlugin:
    def __init__(
        self,
        *,
        plugin: RuntimePlugin,
        breaker: _CircuitBreaker,
        isolation: IsolationMode,
        max_standby: int,
        max_concurrency: int | None = None,
    ) -> None:
        self.plugin = plugin
        self.manifest = plugin.manifest
        self.breaker = breaker
        self._isolation: IsolationMode = isolation
        self._effective_concurrency = max(
            1,
            min(self.manifest.max_concurrency, max_concurrency)
            if max_concurrency is not None
            else self.manifest.max_concurrency,
        )
        self._inline_semaphore: threading.BoundedSemaphore | None = (
            threading.BoundedSemaphore(self._effective_concurrency)
            if self._isolation == "inline"
            else None
        )
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=self._effective_concurrency,
                thread_name_prefix=f"sensemem-{self.manifest.plugin_id}",
            )
            if self._isolation == "thread"
            else None
        )
        self._proc_exec: _ProcessExecutor | None = (
            _ProcessExecutor(
                plugin,
                max_standby=max_standby,
                max_concurrency=self._effective_concurrency,
            )
            if self._isolation == "process"
            else None
        )
        self._lifecycle_lock = threading.Lock()
        self._closed = False

    def _is_closed(self) -> bool:
        with self._lifecycle_lock:
            return self._closed

    def invoke(
        self,
        tier: TriggerTier,
        plugin_input: PluginInput,
        *,
        timeout_ms_override: float | None = None,
    ) -> PluginExecutionResult:
        stream_plugin = cast(OmniPlugin, self.plugin)
        _, _, result = self._run_isolated(
            tier=tier,
            inline_fn=lambda: stream_plugin.process(tier, plugin_input),
            worker_msg=("stream", tier, plugin_input),
            validator=lambda payload: validate_plugin_output(
                payload,
                plugin_input,
                plugin_id=self.manifest.plugin_id,
                allowed_predicates=self.manifest.produces_predicates,
            ),
            timeout_ms_override=timeout_ms_override,
        )
        return result

    def invoke_agent_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
        *,
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[bool, Mapping[str, object] | None, PluginExecutionResult]:
        tool_plugin = cast(AgentToolPlugin, self.plugin)
        raw_mem = (
            object.__getattribute__(context.memory, "_memory")
            if isinstance(context.memory, AgentToolMemoryView)
            else context.memory
        )
        bound_ctx = (
            AgentToolContext(
                memory=AgentToolMemoryView(
                    raw_mem,
                    caller_plugin_id=self.manifest.plugin_id,
                    caller_plugin_version=self.manifest.version,
                ),
                stream_id=context.stream_id,
                active_unit_index=context.active_unit_index,
                span_lookup=context.span_lookup,
                phase=context.phase,
                metadata=context.metadata,
                cancel_event=context.cancel_event,
            )
            if raw_mem is not None
            else context
        )
        picklable_meta = {
            k: v
            for k, v in context.metadata.items()
            if not callable(v)
            and isinstance(v, str | int | float | bool | type(None) | list | dict)
        }
        ctx_data = {
            "stream_id": context.stream_id,
            "active_unit_index": context.active_unit_index,
            "phase": context.phase,
            "metadata": picklable_meta,
        }
        return self._run_isolated(
            tier=tier,
            inline_fn=lambda: tool_plugin.invoke_tool(tool_name, arguments, bound_ctx),
            worker_msg=("agent_tool", tool_name, dict(arguments), ctx_data),
            validator=_validate_tool_output,
            cancel_event=context.cancel_event,
        )

    def invoke_read_policy(
        self,
        context: ReadContext,
        *,
        tier: TriggerTier = "lazy_read_time",
        timeout_ms_override: float | None = None,
    ) -> tuple[bool, ReadProposal | None, PluginExecutionResult]:
        policy_plugin = cast(ReadPolicyPlugin, self.plugin)
        return self._run_isolated(
            tier=tier,
            inline_fn=lambda: policy_plugin.rank(context),
            worker_msg=("read_policy", context),
            validator=lambda payload: _validate_read_proposal(payload, context),
            timeout_ms_override=timeout_ms_override,
        )

    def invoke_embedding(
        self,
        items: tuple[object, ...],
        *,
        task: str = "document",
        tier: TriggerTier = "hot_path",
        timeout_ms_override: float | None = None,
    ) -> tuple[bool, tuple[tuple[float, ...], ...] | None, PluginExecutionResult]:
        embed_plugin = cast(EmbeddingPlugin, self.plugin)
        return self._run_isolated(
            tier=tier,
            inline_fn=lambda: embed_plugin.embed(items, task=task),
            worker_msg=("embedding", items, task),
            validator=lambda payload: _validate_embedding_output(payload, len(items)),
            timeout_ms_override=timeout_ms_override,
        )

    def invoke_generation(
        self,
        prompt: object,
        hits: tuple[object, ...],
        *,
        answer_policy: str = "strict",
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[bool, object | None, PluginExecutionResult]:
        gen_plugin = cast(GenerationPlugin, self.plugin)
        return self._run_isolated(
            tier=tier,
            inline_fn=lambda: gen_plugin.generate(prompt, hits, answer_policy=answer_policy),
            worker_msg=("generation", prompt, hits, answer_policy),
            validator=_validate_generation_output,
        )

    def _run_isolated(
        self,
        *,
        tier: TriggerTier,
        inline_fn: Callable[[], object],
        worker_msg: object,
        validator: Callable[[object], _T],
        timeout_ms_override: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, _T | None, PluginExecutionResult]:
        if self._is_closed():
            return False, None, self._unregistered_result(tier)
        now_ns = time.time_ns()
        allowed, current_status = self.breaker.allow(now_ns)
        if not allowed:
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=self.manifest.plugin_id,
                    version=self.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="circuit_open",
                    error_detail="plugin circuit breaker is open",
                    elapsed_ms=0.0,
                    breaker_state=current_status,
                ),
            )
        start_ns = time.perf_counter_ns()
        try:
            kind, payload, killed = self._dispatch_call(
                inline_fn=inline_fn,
                worker_msg=worker_msg,
                timeout_ms_override=timeout_ms_override,
                cancel_event=cancel_event,
            )
        except BaseException:
            self.breaker.release_probe()
            raise
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if kind == "unregistered":
            self.breaker.release_probe()
            return False, None, self._unregistered_result(tier, elapsed_ms=elapsed_ms)
        tight_caller_budget = (
            timeout_ms_override is not None and timeout_ms_override < self.manifest.timeout_ms
        )
        return self._finalize_value(
            tier=tier,
            kind=kind,
            payload=payload,
            killed=killed,
            elapsed_ms=elapsed_ms,
            validator=validator,
            skip_breaker_on_timeout=tight_caller_budget,
        )

    def _unregistered_result(
        self, tier: TriggerTier, *, elapsed_ms: float = 0.0
    ) -> PluginExecutionResult:
        return PluginExecutionResult(
            plugin_id=self.manifest.plugin_id,
            version=self.manifest.version,
            tier=tier,
            ok=False,
            output=None,
            error_code="plugin_unregistered",
            error_detail="plugin was unregistered",
            elapsed_ms=elapsed_ms,
            breaker_state=self.breaker.snapshot().state,
        )

    def _dispatch_inline(
        self, inline_fn: Callable[[], object], timeout_s: float
    ) -> tuple[str, object, bool]:
        if self._is_closed():
            return "unregistered", "plugin was unregistered", False
        deadline_ns = time.perf_counter_ns() + int(max(0.0, timeout_s) * 1_000_000_000)
        sem = self._inline_semaphore
        if sem is not None and not sem.acquire(timeout=timeout_s):
            return "timeout", "inline plugin concurrency limit reached", False
        try:
            result = inline_fn()
            if time.perf_counter_ns() > deadline_ns:
                return "timeout", "inline plugin exceeded timeout budget", False
            return "ok", result, False
        except Exception as error:
            return "error", _sanitize_plugin_error(error), False
        finally:
            if sem is not None:
                sem.release()

    def _dispatch_call(
        self,
        *,
        inline_fn: Callable[[], object],
        worker_msg: object,
        timeout_ms_override: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, object, bool]:
        effective_ms = (
            float(self.manifest.timeout_ms)
            if timeout_ms_override is None
            else max(1.0, min(float(self.manifest.timeout_ms), float(timeout_ms_override)))
        )
        timeout_s = effective_ms / 1_000.0
        if self._isolation == "inline":
            return self._dispatch_inline(inline_fn, timeout_s)
        if self._isolation == "thread":
            with self._lifecycle_lock:
                if self._closed or self._pool is None:
                    return "unregistered", "plugin was unregistered", False
                try:
                    future = self._pool.submit(inline_fn)
                except RuntimeError:
                    return "unregistered", "plugin was unregistered", False
            try:
                return "ok", future.result(timeout=timeout_s), False
            except CancelledError:
                return "unregistered", "plugin was unregistered", False
            except TimeoutError:
                if cancel_event is not None:
                    cancel_event.set()
                future.cancel()
                return "timeout", "plugin thread timed out", False
            except Exception as error:
                return "error", f"{type(error).__name__}: {error}", False
        assert self._proc_exec is not None
        return self._proc_exec.call(worker_msg, timeout_s)

    def _finalize_value(
        self,
        *,
        tier: TriggerTier,
        kind: str,
        payload: object,
        killed: bool,
        elapsed_ms: float,
        validator: Callable[[object], _T],
        skip_breaker_on_timeout: bool = False,
    ) -> tuple[bool, _T | None, PluginExecutionResult]:
        now_ns = time.time_ns()
        if kind != "ok":
            timed_out = kind == "timeout"
            if timed_out and skip_breaker_on_timeout:
                self.breaker.reopen_probe()
                breaker_state = self.breaker.snapshot().state
            else:
                snap = self.breaker.record(
                    ok=False, timed_out=timed_out, elapsed_ms=elapsed_ms, now_ns=now_ns
                )
                breaker_state = snap.state
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=self.manifest.plugin_id,
                    version=self.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="timeout" if timed_out else "execution_failed",
                    error_detail=str(payload),
                    elapsed_ms=elapsed_ms,
                    breaker_state=breaker_state,
                    killed_on_timeout=killed,
                ),
            )
        try:
            validated = validator(payload)
        except ValidationError as error:
            snap = self.breaker.record(
                ok=False, timed_out=False, elapsed_ms=elapsed_ms, now_ns=now_ns
            )
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=self.manifest.plugin_id,
                    version=self.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="invalid_output",
                    error_detail=str(error),
                    elapsed_ms=elapsed_ms,
                    breaker_state=snap.state,
                ),
            )
        snap = self.breaker.record(ok=True, timed_out=False, elapsed_ms=elapsed_ms, now_ns=now_ns)
        return (
            True,
            validated,
            PluginExecutionResult(
                plugin_id=self.manifest.plugin_id,
                version=self.manifest.version,
                tier=tier,
                ok=True,
                output=validated if isinstance(validated, PluginOutput) else None,
                elapsed_ms=elapsed_ms,
                breaker_state=snap.state,
            ),
        )

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
            proc_exec = self._proc_exec
        self.breaker.flush()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        if proc_exec is not None:
            proc_exec.close()
        with suppress(Exception):
            self.plugin.close()


@dataclass(frozen=True, slots=True, kw_only=True)
class ModalityRoute:
    """Result of Blackwell-monotone minimum-loss modality routing over active plugins."""

    source_media_type: str
    target_media_type: str
    steps: tuple[str, ...] = ()
    max_loss_rank: int = 0
    total_loss_rank: int = 0
    estimated_latency_ms: float = 0.0
    estimated_cost_units: float = 0.0
    native_passthrough: bool = True
    degraded: bool = False

    @property
    def plugin_ids(self) -> tuple[str, ...]:
        return self.steps


class PluginRuntime:
    """Trusted-default plugin registry and fault-isolated dispatcher for OmniPluginABI."""

    def __init__(
        self,
        *,
        store: EvidenceAxisStore,
        profile: DeviceProfileConfig | None = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
    ) -> None:
        positive_int(failure_threshold, "failure_threshold")
        positive_finite(cooldown_seconds, "cooldown_seconds")
        self._store = store
        self._profile = (
            DeviceProfileConfig.for_profile(DEFAULT_DEVICE_PROFILE) if profile is None else profile
        )
        self._failure_threshold = failure_threshold
        self._cooldown_ns = round(cooldown_seconds * 1_000_000_000)
        self._lock = threading.RLock()
        self._plugins: dict[str, _RegisteredPlugin] = {}
        self._change_listeners: list[Callable[[str, PluginManifest | None], None]] = []

    def add_change_listener(self, listener: Callable[[str, PluginManifest | None], None]) -> None:
        """Subscribe to plugin registration (`manifest`) and removal (`None`) notifications."""
        with self._lock:
            if listener not in self._change_listeners:
                self._change_listeners.append(listener)

    def remove_change_listener(
        self, listener: Callable[[str, PluginManifest | None], None]
    ) -> None:
        """Unsubscribe a previously registered plugin change listener."""
        with self._lock:
            if listener in self._change_listeners:
                self._change_listeners.remove(listener)

    def _notify_listeners(self, plugin_id: str, manifest: PluginManifest | None) -> None:
        with self._lock:
            listeners = tuple(self._change_listeners)
        for listener in listeners:
            with suppress(Exception):
                listener(plugin_id, manifest)

    @property
    def profile(self) -> DeviceProfileConfig:
        return self._profile

    def register_plugin(self, plugin: RuntimePlugin, *, replace: bool = False) -> PluginManifest:
        """Validate and register a RuntimePlugin matching manifest.role."""
        if not isinstance(
            plugin,
            OmniPlugin
            | AgentToolPlugin
            | PolicyPlugin
            | ReadPolicyPlugin
            | EmbeddingPlugin
            | GenerationPlugin,
        ):
            raise ValidationError(
                "plugin must implement OmniPlugin, AgentToolPlugin, PolicyPlugin, "
                "ReadPolicyPlugin, EmbeddingPlugin, or GenerationPlugin"
            )
        manifest = plugin.manifest
        if not isinstance(manifest, PluginManifest):
            raise ValidationError("plugin.manifest must be a PluginManifest")
        if manifest.role == "stream" and not isinstance(plugin, OmniPlugin):
            raise ValidationError("stream plugin must implement OmniPlugin")
        if manifest.role == "agent_tool" and not isinstance(plugin, AgentToolPlugin):
            raise ValidationError("agent_tool plugin must implement AgentToolPlugin")
        if manifest.role == "policy" and not isinstance(plugin, PolicyPlugin):
            raise ValidationError("policy plugin must implement PolicyPlugin")
        if manifest.role == "read_policy" and not isinstance(plugin, ReadPolicyPlugin):
            raise ValidationError("read_policy plugin must implement ReadPolicyPlugin")
        if manifest.role == "embedding" and not isinstance(plugin, EmbeddingPlugin):
            raise ValidationError("embedding plugin must implement EmbeddingPlugin")
        if manifest.role == "generation" and not isinstance(plugin, GenerationPlugin):
            raise ValidationError("generation plugin must implement GenerationPlugin")
        return self._register_entry(plugin, manifest, replace=replace)

    def register_read_policy(
        self, plugin: ReadPolicyPlugin, *, replace: bool = False
    ) -> PluginManifest:
        """Validate and register a ReadPolicyPlugin (role='read_policy')."""
        if not isinstance(plugin, ReadPolicyPlugin):
            raise ValidationError("plugin must implement ReadPolicyPlugin")
        manifest = plugin.manifest
        if not isinstance(manifest, PluginManifest):
            raise ValidationError("plugin.manifest must be a PluginManifest")
        if manifest.role != "read_policy":
            raise ValidationError("read_policy plugin manifest must declare role='read_policy'")
        return self._register_entry(plugin, manifest, replace=replace)

    def _register_entry(
        self,
        plugin: RuntimePlugin,
        manifest: PluginManifest,
        *,
        replace: bool = False,
        internal: bool = False,
    ) -> PluginManifest:
        if not internal and manifest.plugin_id.startswith(("sensemem.sdk.", "sensemem.system.")):
            raise ValidationError(
                f"plugin_id {manifest.plugin_id!r} uses a reserved kernel namespace"
            )
        previous: _RegisteredPlugin | None = None
        with self._lock:
            existing = self._plugins.get(manifest.plugin_id)
            if existing is not None and not replace:
                raise ValidationError(f"plugin already registered: {manifest.plugin_id}")
            candidate_manifests = [
                entry.manifest for pid, entry in self._plugins.items() if pid != manifest.plugin_id
            ]
            candidate_manifests.append(manifest)
            _validate_no_dependency_cycles(candidate_manifests)
            breaker = _CircuitBreaker(
                plugin_id=manifest.plugin_id,
                store=self._store,
                failure_threshold=self._failure_threshold,
                cooldown_ns=self._cooldown_ns,
            )
            standby = min(manifest.max_standby, self._profile.max_standby)
            effective_isolation: IsolationMode = manifest.isolation
            if self._profile.profile == "glasses" and manifest.isolation == "process":
                effective_isolation = self._profile.default_isolation
            new_entry = _RegisteredPlugin(
                plugin=plugin,
                breaker=breaker,
                isolation=effective_isolation,
                max_standby=standby,
                max_concurrency=self._profile.max_concurrency,
            )
            previous = self._plugins.pop(manifest.plugin_id, None)
            self._plugins[manifest.plugin_id] = new_entry
        if previous is not None:
            previous.close()
        self._notify_listeners(manifest.plugin_id, manifest)
        return manifest

    def unregister_plugin(self, plugin_id: str) -> bool:
        """Unregister and close one plugin without touching EvidenceAxis raw evidence."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.pop(pid, None)
        if entry is None:
            return False
        entry.close()
        self._notify_listeners(pid, None)
        return True

    def list_plugins(self) -> tuple[PluginManifest, ...]:
        """Return manifests for all currently registered plugins."""
        with self._lock:
            return tuple(entry.manifest for entry in self._plugins.values())

    def plugins_by_role(self, role: PluginRole) -> tuple[PluginManifest, ...]:
        """Return manifests for all currently registered plugins with the given role."""
        if role not in _PLUGIN_ROLES:
            raise ValidationError(
                "plugin role must be stream, agent_tool, policy, read_policy, embedding, or generation"
            )
        with self._lock:
            return tuple(
                entry.manifest for entry in self._plugins.values() if entry.manifest.role == role
            )

    def plugins_by_policy_kind(self, policy_kind: PolicyKind) -> tuple[PluginManifest, ...]:
        """Return manifests for registered policy plugins matching policy_kind."""
        with self._lock:
            return tuple(
                entry.manifest
                for entry in self._plugins.values()
                if entry.manifest.role == "policy" and entry.manifest.policy_kind == policy_kind
            )

    def active_policy(self, policy_kind: PolicyKind) -> PolicyPlugin | None:
        """Return the most recently registered PolicyPlugin matching policy_kind."""
        with self._lock:
            matched = [
                entry.plugin
                for entry in self._plugins.values()
                if entry.manifest.role == "policy"
                and entry.manifest.policy_kind == policy_kind
                and isinstance(entry.plugin, PolicyPlugin)
            ]
        return matched[-1] if matched else None

    def plugins_by_capability(self, capability: str) -> tuple[PluginManifest, ...]:
        """Return manifests for all currently registered plugins declaring ``capability``."""
        cap = nonempty_text(capability, "capability")
        with self._lock:
            return tuple(
                entry.manifest
                for entry in self._plugins.values()
                if cap in entry.manifest.capabilities
            )

    def has_capability(self, plugin_id: str, capability: str) -> bool:
        """Return whether the registered plugin ``plugin_id`` declares ``capability``."""
        with self._lock:
            entry = self._plugins.get(plugin_id)
            return entry is not None and capability in entry.manifest.capabilities

    def invoke_policy(
        self,
        policy_kind: PolicyKind,
        call: Callable[[PolicyPlugin], object],
        *,
        tier: TriggerTier = "hot_path",
        method_name: str | None = None,
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
        validator: Callable[[object], object] | None = None,
        timeout_ms_override: float | None = None,
    ) -> tuple[bool, object | None, PluginExecutionResult | None]:
        """Execute the active PolicyPlugin for ``policy_kind`` through breaker & telemetry."""
        with self._lock:
            matched = [
                entry
                for entry in self._plugins.values()
                if entry.manifest.role == "policy"
                and entry.manifest.policy_kind == policy_kind
                and isinstance(entry.plugin, PolicyPlugin)
            ]
        if not matched:
            return False, None, None
        entry = matched[-1]
        policy = cast(PolicyPlugin, entry.plugin)
        if entry._isolation == "process" and method_name is None:
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=entry.manifest.plugin_id,
                    version=entry.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="invalid_input",
                    error_detail="method_name is required for process-isolated policy plugins",
                    breaker_state=entry.breaker.snapshot().state,
                ),
            )
        worker_msg = (
            ("policy", method_name, args, dict(kwargs or {}))
            if method_name is not None
            else ("policy", policy_kind, args, dict(kwargs or {}))
        )
        ok, value, res = entry._run_isolated(
            tier=tier,
            inline_fn=lambda: call(policy),
            worker_msg=worker_msg,
            validator=(lambda v: v) if validator is None else validator,
            timeout_ms_override=timeout_ms_override,
        )
        return ok, value, res

    def list_tool_specs(
        self,
        *,
        active_media_types: frozenset[str] | None = None,
        phase: ToolPhase | None = None,
        skip_open_breakers: bool = True,
    ) -> tuple[tuple[PluginManifest, ToolSpec], ...]:
        """Return `(manifest, ToolSpec)` pairs across all registered agent-callable plugins."""
        with self._lock:
            entries = tuple(self._plugins.values())
        projected: list[tuple[PluginManifest, ToolSpec]] = []
        now_ns = time.time_ns()
        for entry in entries:
            if skip_open_breakers and entry.breaker.is_currently_open(now_ns):
                continue
            manifest = entry.manifest
            if not manifest.tool_specs or not isinstance(entry.plugin, AgentToolPlugin):
                continue
            if active_media_types and not any(
                manifest.accepts_media_type(mt) for mt in active_media_types
            ):
                continue
            for spec in manifest.tool_specs:
                if phase is not None and phase not in spec.allowed_phases:
                    continue
                projected.append((manifest, spec))
        return tuple(projected)

    def invoke_tool(
        self,
        plugin_id: str,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
        *,
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[bool, Mapping[str, object] | None, PluginExecutionResult]:
        """Invoke a declared ToolSpec on any registered AgentToolPlugin under fault isolation."""
        pid = nonempty_text(plugin_id, "plugin_id")
        clean_tool = nonempty_text(tool_name, "tool_name")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is None:
            raise ValidationError(f"unknown plugin: {pid}")
        if not isinstance(entry.plugin, AgentToolPlugin):
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=pid,
                    version=entry.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="role_mismatch",
                    error_detail="plugin does not implement AgentToolPlugin",
                    breaker_state=entry.breaker.snapshot().state,
                ),
            )
        if not any(spec.name == clean_tool for spec in entry.manifest.tool_specs):
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=pid,
                    version=entry.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="unknown_tool",
                    error_detail=f"plugin does not declare tool {clean_tool!r}",
                    breaker_state=entry.breaker.snapshot().state,
                ),
            )
        if tier not in entry.manifest.trigger_tiers:
            return (
                False,
                None,
                PluginExecutionResult(
                    plugin_id=pid,
                    version=entry.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="unsupported_tier",
                    error_detail=f"plugin does not declare trigger tier {tier}",
                    breaker_state=entry.breaker.snapshot().state,
                ),
            )
        return entry.invoke_agent_tool(clean_tool, arguments, context, tier=tier)

    def get_plugin(self, plugin_id: str) -> RuntimePlugin | None:
        """Return the registered plugin instance for plugin_id, or None if absent."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.get(pid)
        return None if entry is None else entry.plugin

    def plugins_for(
        self,
        tier: TriggerTier,
        media_types: frozenset[str] = frozenset(),
        *,
        role: PluginRole | None = None,
    ) -> tuple[PluginManifest, ...]:
        """Return registered plugin manifests matching TriggerTier, media types, and optional role."""
        with self._lock:
            entries = tuple(self._plugins.values())
        matched: list[PluginManifest] = []
        for entry in entries:
            if role is not None and entry.manifest.role != role:
                continue
            if tier not in entry.manifest.trigger_tiers:
                continue
            if media_types and not any(
                entry.manifest.accepts_media_type(mtype) for mtype in media_types
            ):
                continue
            matched.append(entry.manifest)
        return tuple(matched)

    def execution_waves(
        self,
        tier: TriggerTier,
        media_types: frozenset[str] = frozenset(),
        *,
        role: PluginRole = "stream",
    ) -> tuple[tuple[PluginManifest, ...], ...]:
        """Topologically sort matched plugins into parallel execution waves."""
        matched = self.plugins_for(tier, media_types, role=role)
        if not matched:
            return ()
        by_id, deps_by_id = _build_dependency_graph(matched)
        in_degree: dict[str, int] = {}
        dependents: dict[str, list[str]] = {pid: [] for pid in by_id}
        for pid, deps in deps_by_id.items():
            filtered = [dep_id for dep_id in deps if dep_id != pid]
            in_degree[pid] = len(filtered)
            for provider_id in filtered:
                dependents[provider_id].append(pid)

        waves: list[tuple[PluginManifest, ...]] = []
        ready = sorted(pid for pid, deg in in_degree.items() if deg == 0)
        while ready:
            waves.append(tuple(by_id[pid] for pid in ready))
            next_ready: list[str] = []
            for pid in ready:
                for child_id in dependents[pid]:
                    in_degree[child_id] -= 1
                    if in_degree[child_id] == 0:
                        next_ready.append(child_id)
            ready = sorted(next_ready)
        return tuple(waves)

    def breaker_snapshot(self, plugin_id: str) -> BreakerSnapshot | None:
        """Return current CircuitBreaker telemetry for a registered or persisted plugin."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is not None:
            return entry.breaker.snapshot()
        return self._store.load_breaker(pid)

    def check_breaker(
        self, plugin_id: str, *, tier: TriggerTier = "lazy_read_time"
    ) -> PluginExecutionResult | None:
        """Return a circuit_open failure result when blocked, or None when allowed."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is None:
            return None
        allowed, status = entry.breaker.allow(time.time_ns())
        if allowed:
            return None
        return PluginExecutionResult(
            plugin_id=entry.manifest.plugin_id,
            version=entry.manifest.version,
            tier=tier,
            ok=False,
            output=None,
            error_code="circuit_open",
            error_detail="plugin circuit breaker is open",
            elapsed_ms=0.0,
            breaker_state=status,
        )

    def record_breaker_outcome(
        self,
        plugin_id: str,
        *,
        ok: bool,
        timed_out: bool = False,
        elapsed_ms: float = 0.0,
    ) -> BreakerSnapshot | None:
        """Record an external/streaming execution outcome in the persisted CircuitBreaker."""
        pid = nonempty_text(plugin_id, "plugin_id")
        if (
            isinstance(elapsed_ms, bool)
            or not isinstance(elapsed_ms, int | float)
            or not math.isfinite(elapsed_ms)
            or elapsed_ms < 0.0
        ):
            raise ValidationError("elapsed_ms must be a non-negative finite number")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is None:
            return None
        return entry.breaker.record(
            ok=bool(ok),
            timed_out=bool(timed_out),
            elapsed_ms=float(elapsed_ms),
            now_ns=time.time_ns(),
        )

    def _lookup_for_invoke(
        self,
        plugin_id: str,
        *,
        expected_role: PluginRole,
        tier: TriggerTier,
    ) -> tuple[_RegisteredPlugin | None, PluginExecutionResult | None]:
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is None:
            raise ValidationError(f"unknown plugin: {pid}")
        if entry.manifest.role != expected_role:
            return (
                None,
                PluginExecutionResult(
                    plugin_id=pid,
                    version=entry.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="role_mismatch",
                    error_detail=f"plugin role is {entry.manifest.role}, expected {expected_role}",
                    breaker_state=entry.breaker.snapshot().state,
                ),
            )
        if tier not in entry.manifest.trigger_tiers:
            return (
                None,
                PluginExecutionResult(
                    plugin_id=pid,
                    version=entry.manifest.version,
                    tier=tier,
                    ok=False,
                    output=None,
                    error_code="unsupported_tier",
                    error_detail=f"plugin does not declare trigger tier {tier}",
                    breaker_state=entry.breaker.snapshot().state,
                ),
            )
        return entry, None

    def invoke(
        self,
        plugin_id: str,
        tier: TriggerTier,
        plugin_input: PluginInput,
        *,
        timeout_ms_override: float | None = None,
    ) -> PluginExecutionResult:
        """Invoke one registered stream plugin with boundary validation and circuit breaking."""
        if not isinstance(plugin_input, PluginInput):
            raise ValidationError("plugin_input must be a PluginInput instance")
        entry, error_result = self._lookup_for_invoke(plugin_id, expected_role="stream", tier=tier)
        if error_result is not None:
            return error_result
        assert entry is not None
        return entry.invoke(tier, plugin_input, timeout_ms_override=timeout_ms_override)

    def invoke_wave(
        self,
        manifests: Sequence[PluginManifest],
        tier: TriggerTier,
        input_factory: Callable[[PluginManifest], PluginInput],
        *,
        max_workers: int | None = None,
    ) -> tuple[PluginExecutionResult, ...]:
        """Invoke a dependency-independent wave concurrently while preserving manifest order."""
        if isinstance(manifests, str | bytes) or not isinstance(manifests, Sequence):
            raise ValidationError("manifests must be a sequence of PluginManifest")
        return run_wave_tasks(
            manifests,
            lambda manifest: self.invoke(manifest.plugin_id, tier, input_factory(manifest)),
            max_workers=max_workers,
        )

    def invoke_read_policy(
        self,
        plugin_id: str,
        context: ReadContext,
        *,
        tier: TriggerTier = "lazy_read_time",
        timeout_ms_override: float | None = None,
    ) -> tuple[bool, ReadProposal | None, PluginExecutionResult]:
        """Invoke one registered ReadPolicyPlugin under timeout and breaker isolation."""
        if not isinstance(context, ReadContext):
            raise ValidationError("context must be a ReadContext instance")
        entry, error_result = self._lookup_for_invoke(
            plugin_id, expected_role="read_policy", tier=tier
        )
        if error_result is not None:
            return False, None, error_result
        assert entry is not None
        return entry.invoke_read_policy(context, tier=tier, timeout_ms_override=timeout_ms_override)

    def invoke_embedding(
        self,
        plugin_id: str,
        items: Sequence[object],
        *,
        task: str = "document",
        tier: TriggerTier = "hot_path",
        timeout_ms_override: float | None = None,
    ) -> tuple[bool, tuple[tuple[float, ...], ...] | None, PluginExecutionResult]:
        """Invoke one registered EmbeddingPlugin under timeout and breaker isolation."""
        if isinstance(items, str | bytes) or not isinstance(items, Sequence):
            raise ValidationError("items must be a sequence")
        normalized_task = nonempty_text(task, "task")
        entry, error_result = self._lookup_for_invoke(
            plugin_id, expected_role="embedding", tier=tier
        )
        if error_result is not None:
            return False, None, error_result
        assert entry is not None
        return entry.invoke_embedding(
            tuple(items),
            task=normalized_task,
            tier=tier,
            timeout_ms_override=timeout_ms_override,
        )

    def invoke_generation(
        self,
        plugin_id: str,
        prompt: object,
        hits: Sequence[object],
        *,
        answer_policy: str = "strict",
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[bool, object | None, PluginExecutionResult]:
        """Invoke one registered GenerationPlugin under timeout and breaker isolation."""
        if isinstance(hits, str | bytes) or not isinstance(hits, Sequence):
            raise ValidationError("hits must be a sequence")
        normalized_policy = nonempty_text(answer_policy, "answer_policy")
        entry, error_result = self._lookup_for_invoke(
            plugin_id, expected_role="generation", tier=tier
        )
        if error_result is not None:
            return False, None, error_result
        assert entry is not None
        return entry.invoke_generation(
            prompt, tuple(hits), answer_policy=normalized_policy, tier=tier
        )

    def check_generation_stream(self, plugin_id: str) -> tuple[bool, BreakerStatus, float]:
        """Acquire breaker admission for a streaming generation call."""
        with self._lock:
            entry = self._plugins.get(plugin_id)
        if entry is None:
            return True, "closed", float(time.perf_counter_ns())
        allowed, status = entry.breaker.allow(time.time_ns())
        return allowed, status, float(time.perf_counter_ns())

    def finish_generation_stream(
        self,
        plugin_id: str,
        *,
        start_ns: float,
        ok: bool,
        timed_out: bool,
        aborted: bool = False,
    ) -> None:
        """Finalize breaker state after a streaming generation call."""
        with self._lock:
            entry = self._plugins.get(plugin_id)
        if entry is None:
            return
        if aborted:
            entry.breaker.reopen_probe()
            return
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        entry.breaker.record(
            ok=ok, timed_out=timed_out, elapsed_ms=elapsed_ms, now_ns=time.time_ns()
        )

    def _expand_modality_neighbors(
        self,
        *,
        active_manifests: Sequence[PluginManifest],
        cost_key: tuple[int, int, float, float, int],
        cur_mt: str,
        path: tuple[str, ...],
        max_loss_rank: int,
        latency_budget_ms: float | None,
        best_cost: dict[str, tuple[int, int, float, float, int]],
        heap: list[tuple[int, int, float, float, int, str, str, tuple[str, ...]]],
    ) -> None:
        import heapq

        cur_max, cur_sum, cur_lat, cur_cost, cur_hops = cost_key
        for manifest in active_manifests:
            if manifest.plugin_id in path or not manifest.accepts_media_type(cur_mt):
                continue
            nxt_max = max(cur_max, manifest.fidelity_loss_rank)
            nxt_sum = cur_sum + manifest.fidelity_loss_rank
            if nxt_max > max_loss_rank:
                continue
            nxt_lat = cur_lat + float(manifest.timeout_ms) * 0.25
            if latency_budget_ms is not None and nxt_lat > latency_budget_ms:
                continue
            nxt_units = cur_cost + float(manifest.cost_units)
            nxt_hops = cur_hops + 1
            cand_cost = (nxt_max, nxt_sum, nxt_lat, nxt_units, nxt_hops)
            for prod in sorted(manifest.produced_media_types):
                if prod == "*/*":
                    continue
                nxt_mt = "text/plain" if prod == "text/*" else prod
                prev_best = best_cost.get(nxt_mt)
                if prev_best is None or cand_cost < prev_best:
                    best_cost[nxt_mt] = cand_cost
                    heapq.heappush(
                        heap,
                        (
                            nxt_max,
                            nxt_sum,
                            nxt_lat,
                            nxt_units,
                            nxt_hops,
                            manifest.plugin_id,
                            nxt_mt,
                            (*path, manifest.plugin_id),
                        ),
                    )

    @staticmethod
    def _matches_any_accept(media_type: str, accept: frozenset[str]) -> bool:
        if any(_mime_matches(pat, media_type) for pat in accept):
            return True
        if media_type.endswith("/*"):
            prefix = media_type.split("/", 1)[0]
            return any(
                pat == "*/*" or pat == media_type or pat.split("/", 1)[0] == prefix
                for pat in accept
            )
        return False

    def negotiate_modality_route(
        self,
        source_media_type: str,
        consumer_accept_media_types: frozenset[str],
        *,
        max_loss_rank: int = 3,
        device_profile: str | None = None,
        latency_budget_ms: float | None = None,
    ) -> ModalityRoute:
        """Compute Blackwell-monotone minimum-loss modality path over active plugins.

        Orders routes lexicographically by `(max_loss_rank, sum_loss_rank, latency_ms,
        cost_units, hops)` so bottleneck distortion dominates hop count. Zero-loss direct
        passthrough is always chosen whenever `source_media_type` is natively accepted.
        """
        import heapq

        norm_src = source_media_type.strip().lower()
        accept = frozenset(p.strip().lower() for p in consumer_accept_media_types if p.strip())
        if any(_mime_matches(pat, norm_src) for pat in accept):
            return ModalityRoute(
                source_media_type=norm_src,
                target_media_type=norm_src,
                steps=(),
                max_loss_rank=0,
                total_loss_rank=0,
                estimated_latency_ms=0.0,
                estimated_cost_units=0.0,
                native_passthrough=True,
                degraded=False,
            )
        eff_profile = self._profile.profile if device_profile is None else device_profile
        with self._lock:
            active_manifests = [
                entry.manifest
                for entry in self._plugins.values()
                if entry.manifest.produced_media_types
                and entry.breaker.snapshot().state != "open"
                and eff_profile in entry.manifest.supported_profiles
            ]
        # (max_loss_rank, sum_loss_rank, est_latency_ms, est_cost_units, hops, last_pid, mime, path)
        heap: list[tuple[int, int, float, float, int, str, str, tuple[str, ...]]] = [
            (0, 0, 0.0, 0.0, 0, "", norm_src, ())
        ]
        best_cost: dict[str, tuple[int, int, float, float, int]] = {norm_src: (0, 0, 0.0, 0.0, 0)}
        while heap:
            max_l, sum_l, est_lat, est_cost, hops, _last_pid, cur_mt, path = heapq.heappop(heap)
            if max_l > max_loss_rank or hops > 4:
                continue
            if hops > 0 and self._matches_any_accept(cur_mt, accept):
                return ModalityRoute(
                    source_media_type=norm_src,
                    target_media_type=cur_mt,
                    steps=path,
                    max_loss_rank=max_l,
                    total_loss_rank=sum_l,
                    estimated_latency_ms=round(est_lat, 2),
                    estimated_cost_units=round(est_cost, 3),
                    native_passthrough=False,
                    degraded=False,
                )
            self._expand_modality_neighbors(
                active_manifests=active_manifests,
                cost_key=(max_l, sum_l, est_lat, est_cost, hops),
                cur_mt=cur_mt,
                path=path,
                max_loss_rank=max_loss_rank,
                latency_budget_ms=latency_budget_ms,
                best_cost=best_cost,
                heap=heap,
            )
        return ModalityRoute(
            source_media_type=norm_src,
            target_media_type=norm_src,
            steps=(),
            max_loss_rank=max_loss_rank,
            total_loss_rank=max_loss_rank,
            estimated_latency_ms=0.0,
            estimated_cost_units=0.0,
            native_passthrough=False,
            degraded=True,
        )

    def close(self) -> None:
        """Shut down all registered plugins and their worker pools or subprocesses."""
        with self._lock:
            entries = tuple(self._plugins.values())
            self._plugins.clear()
        for entry in entries:
            entry.close()
