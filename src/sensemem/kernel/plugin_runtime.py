"""PluginRuntime kernel plane: unified registration, fault isolation, and circuit breakers."""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import suppress
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from typing import cast

from sensemem._validation import nonempty_text, positive_finite, positive_int
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.store.evidence_axis import EvidenceAxisStore
from sensemem.plugin_abi import (
    BreakerSnapshot,
    BreakerStatus,
    DeviceProfileConfig,
    OmniPlugin,
    PluginExecutionResult,
    PluginInput,
    PluginManifest,
    PluginOutput,
    PluginRole,
    ReadContext,
    ReadPolicyPlugin,
    ReadProposal,
    TriggerTier,
    validate_plugin_output,
)

_MP_CTX = multiprocessing.get_context("spawn")


def _plugin_worker_loop(conn: Connection, plugin: OmniPlugin | ReadPolicyPlugin) -> None:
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
            op = message[0]
            try:
                if op == "stream":
                    _, tier, plugin_input = message
                    output: object = cast(OmniPlugin, plugin).process(tier, plugin_input)
                elif op == "read_policy":
                    _, context = message
                    output = cast(ReadPolicyPlugin, plugin).rank(context)
                else:
                    raise ValidationError(f"unsupported worker op: {op!r}")
                conn.send(("ok", output))
            except Exception as error:
                conn.send(("error", f"{type(error).__name__}: {error}"))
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

    def record(
        self, *, ok: bool, timed_out: bool, elapsed_ms: float, now_ns: int
    ) -> BreakerSnapshot:
        with self._lock:
            self._probe_in_flight = False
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
            self._store.save_breaker(next_state)
            return next_state

    def snapshot(self) -> BreakerSnapshot:
        with self._lock:
            return self._state


class _WorkerHandle:
    def __init__(self, plugin: OmniPlugin | ReadPolicyPlugin) -> None:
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
    def __init__(self, plugin: OmniPlugin | ReadPolicyPlugin, *, max_standby: int) -> None:
        self._plugin = plugin
        self._max_standby = max_standby
        self._lock = threading.Lock()
        self._closed = False
        self._primary: _WorkerHandle | None = _WorkerHandle(plugin)
        self._standby: _WorkerHandle | None = _WorkerHandle(plugin) if max_standby > 0 else None

    def call(self, message: object, timeout_s: float) -> tuple[str, object, bool]:
        with self._lock:
            if self._closed:
                return "unregistered", "plugin was unregistered", False
            if self._primary is None:
                if self._standby is not None:
                    self._primary = self._standby
                    self._standby = None
                else:
                    self._primary = _WorkerHandle(self._plugin)
            handle = self._primary
            try:
                kind, payload, killed = handle.call(message, timeout_s)
            except (EOFError, BrokenPipeError, OSError, ValueError) as error:
                handle.kill()
                self._primary = self._standby
                self._standby = None
                if self._closed:
                    return "unregistered", "plugin was unregistered", False
                return "error", str(error), False
            if killed:
                self._primary = self._standby
                self._standby = (
                    _WorkerHandle(self._plugin)
                    if not self._closed and self._max_standby > 0
                    else None
                )
            elif not self._closed and self._max_standby > 0 and self._standby is None:
                self._standby = _WorkerHandle(self._plugin)
            return kind, payload, killed

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for handle in (self._primary, self._standby):
                if handle is not None:
                    handle.close()
            self._primary = None
            self._standby = None


def _validate_read_proposal(payload: object, context: ReadContext) -> ReadProposal:
    if not isinstance(payload, ReadProposal):
        raise ValidationError("read policy plugin must return a ReadProposal instance")
    candidate_ids = {candidate.span_id for candidate in context.candidates}
    unknown = [span_id for span_id, _ in payload.ranked_scores if span_id not in candidate_ids]
    if unknown:
        raise ValidationError(f"read proposal references unknown candidate span_ids: {unknown}")
    return payload


class _RegisteredPlugin:
    def __init__(
        self,
        *,
        plugin: OmniPlugin | ReadPolicyPlugin,
        breaker: _CircuitBreaker,
        max_standby: int,
    ) -> None:
        self.plugin = plugin
        self.manifest = plugin.manifest
        self.breaker = breaker
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=self.manifest.max_concurrency,
                thread_name_prefix=f"sensemem-{self.manifest.plugin_id}",
            )
            if self.manifest.isolation == "thread"
            else None
        )
        self._proc_exec: _ProcessExecutor | None = (
            _ProcessExecutor(plugin, max_standby=max_standby)
            if self.manifest.isolation == "process"
            else None
        )
        self._lifecycle_lock = threading.Lock()
        self._closed = False

    def _is_closed(self) -> bool:
        with self._lifecycle_lock:
            return self._closed

    def invoke(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginExecutionResult:
        if self._is_closed():
            return self._unregistered_result(tier)
        now_ns = time.time_ns()
        allowed, current_status = self.breaker.allow(now_ns)
        if not allowed:
            return PluginExecutionResult(
                plugin_id=self.manifest.plugin_id,
                version=self.manifest.version,
                tier=tier,
                ok=False,
                output=None,
                error_code="circuit_open",
                error_detail="plugin circuit breaker is open",
                elapsed_ms=0.0,
                breaker_state=current_status,
            )
        start_ns = time.perf_counter_ns()
        try:
            kind, payload, killed = self._dispatch_stream(tier, plugin_input)
        except BaseException:
            self.breaker.release_probe()
            raise
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if kind == "unregistered":
            self.breaker.release_probe()
            return self._unregistered_result(tier, elapsed_ms=elapsed_ms)
        return self._finalize(
            tier=tier,
            plugin_input=plugin_input,
            kind=kind,
            payload=payload,
            killed=killed,
            elapsed_ms=elapsed_ms,
        )

    def invoke_read_policy(
        self, context: ReadContext, *, tier: TriggerTier = "lazy_read_time"
    ) -> tuple[bool, ReadProposal | None, PluginExecutionResult]:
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
            kind, payload, killed = self._dispatch_read_policy(context)
        except BaseException:
            self.breaker.release_probe()
            raise
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if kind == "unregistered":
            self.breaker.release_probe()
            return False, None, self._unregistered_result(tier, elapsed_ms=elapsed_ms)
        return self._finalize_read_policy(
            tier=tier,
            context=context,
            kind=kind,
            payload=payload,
            killed=killed,
            elapsed_ms=elapsed_ms,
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

    def _dispatch_stream(
        self, tier: TriggerTier, plugin_input: PluginInput
    ) -> tuple[str, object, bool]:
        stream_plugin = cast(OmniPlugin, self.plugin)
        return self._dispatch_call(
            inline_fn=lambda: stream_plugin.process(tier, plugin_input),
            worker_msg=("stream", tier, plugin_input),
        )

    def _dispatch_read_policy(self, context: ReadContext) -> tuple[str, object, bool]:
        policy_plugin = cast(ReadPolicyPlugin, self.plugin)
        return self._dispatch_call(
            inline_fn=lambda: policy_plugin.rank(context),
            worker_msg=("read_policy", context),
        )

    def _dispatch_call(
        self, *, inline_fn: Callable[[], object], worker_msg: object
    ) -> tuple[str, object, bool]:
        timeout_s = self.manifest.timeout_ms / 1_000.0
        if self.manifest.isolation == "inline":
            if self._is_closed():
                return "unregistered", "plugin was unregistered", False
            try:
                return "ok", inline_fn(), False
            except Exception as error:
                return "error", f"{type(error).__name__}: {error}", False
        if self.manifest.isolation == "thread":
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
                return "timeout", "plugin thread timed out", False
            except Exception as error:
                return "error", f"{type(error).__name__}: {error}", False
        assert self._proc_exec is not None
        return self._proc_exec.call(worker_msg, timeout_s)

    def _finalize(
        self,
        *,
        tier: TriggerTier,
        plugin_input: PluginInput,
        kind: str,
        payload: object,
        killed: bool,
        elapsed_ms: float,
    ) -> PluginExecutionResult:
        now_ns = time.time_ns()
        if kind != "ok":
            timed_out = kind == "timeout"
            snap = self.breaker.record(
                ok=False, timed_out=timed_out, elapsed_ms=elapsed_ms, now_ns=now_ns
            )
            return PluginExecutionResult(
                plugin_id=self.manifest.plugin_id,
                version=self.manifest.version,
                tier=tier,
                ok=False,
                output=None,
                error_code="timeout" if timed_out else "execution_failed",
                error_detail=str(payload),
                elapsed_ms=elapsed_ms,
                breaker_state=snap.state,
                killed_on_timeout=killed,
            )
        try:
            validated: PluginOutput = validate_plugin_output(payload, plugin_input)
        except ValidationError as error:
            snap = self.breaker.record(
                ok=False, timed_out=False, elapsed_ms=elapsed_ms, now_ns=now_ns
            )
            return PluginExecutionResult(
                plugin_id=self.manifest.plugin_id,
                version=self.manifest.version,
                tier=tier,
                ok=False,
                output=None,
                error_code="invalid_output",
                error_detail=str(error),
                elapsed_ms=elapsed_ms,
                breaker_state=snap.state,
            )
        snap = self.breaker.record(ok=True, timed_out=False, elapsed_ms=elapsed_ms, now_ns=now_ns)
        return PluginExecutionResult(
            plugin_id=self.manifest.plugin_id,
            version=self.manifest.version,
            tier=tier,
            ok=True,
            output=validated,
            elapsed_ms=elapsed_ms,
            breaker_state=snap.state,
        )

    def _finalize_read_policy(
        self,
        *,
        tier: TriggerTier,
        context: ReadContext,
        kind: str,
        payload: object,
        killed: bool,
        elapsed_ms: float,
    ) -> tuple[bool, ReadProposal | None, PluginExecutionResult]:
        now_ns = time.time_ns()
        if kind != "ok":
            timed_out = kind == "timeout"
            snap = self.breaker.record(
                ok=False, timed_out=timed_out, elapsed_ms=elapsed_ms, now_ns=now_ns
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
                    error_code="timeout" if timed_out else "execution_failed",
                    error_detail=str(payload),
                    elapsed_ms=elapsed_ms,
                    breaker_state=snap.state,
                    killed_on_timeout=killed,
                ),
            )
        try:
            proposal = _validate_read_proposal(payload, context)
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
            proposal,
            PluginExecutionResult(
                plugin_id=self.manifest.plugin_id,
                version=self.manifest.version,
                tier=tier,
                ok=True,
                output=None,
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
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        if proc_exec is not None:
            proc_exec.close()
        with suppress(Exception):
            self.plugin.close()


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
        self._profile = DeviceProfileConfig.for_profile("mobile") if profile is None else profile
        self._failure_threshold = failure_threshold
        self._cooldown_ns = round(cooldown_seconds * 1_000_000_000)
        self._lock = threading.RLock()
        self._plugins: dict[str, _RegisteredPlugin] = {}

    @property
    def profile(self) -> DeviceProfileConfig:
        return self._profile

    def register_plugin(self, plugin: OmniPlugin | ReadPolicyPlugin) -> PluginManifest:
        """Validate and register an OmniPlugin or ReadPolicyPlugin matching manifest.role."""
        if not isinstance(plugin, OmniPlugin | ReadPolicyPlugin):
            raise ValidationError("plugin must implement OmniPlugin or ReadPolicyPlugin")
        manifest = plugin.manifest
        if not isinstance(manifest, PluginManifest):
            raise ValidationError("plugin.manifest must be a PluginManifest")
        if manifest.role == "stream" and not isinstance(plugin, OmniPlugin):
            raise ValidationError("stream plugin must implement OmniPlugin")
        if manifest.role == "read_policy" and not isinstance(plugin, ReadPolicyPlugin):
            raise ValidationError("read_policy plugin must implement ReadPolicyPlugin")
        return self._register_entry(plugin, manifest)

    def register_read_policy(self, plugin: ReadPolicyPlugin) -> PluginManifest:
        """Validate and register a ReadPolicyPlugin (role='read_policy')."""
        if not isinstance(plugin, ReadPolicyPlugin):
            raise ValidationError("plugin must implement ReadPolicyPlugin")
        manifest = plugin.manifest
        if not isinstance(manifest, PluginManifest):
            raise ValidationError("plugin.manifest must be a PluginManifest")
        if manifest.role != "read_policy":
            raise ValidationError("read_policy plugin manifest must declare role='read_policy'")
        return self._register_entry(plugin, manifest)

    def _register_entry(
        self, plugin: OmniPlugin | ReadPolicyPlugin, manifest: PluginManifest
    ) -> PluginManifest:
        with self._lock:
            if manifest.plugin_id in self._plugins:
                raise ValidationError(f"plugin already registered: {manifest.plugin_id}")
            breaker = _CircuitBreaker(
                plugin_id=manifest.plugin_id,
                store=self._store,
                failure_threshold=self._failure_threshold,
                cooldown_ns=self._cooldown_ns,
            )
            standby = (
                manifest.max_standby if manifest.max_standby > 0 else self._profile.max_standby
            )
            self._plugins[manifest.plugin_id] = _RegisteredPlugin(
                plugin=plugin,
                breaker=breaker,
                max_standby=standby,
            )
        return manifest

    def unregister_plugin(self, plugin_id: str) -> bool:
        """Unregister and close one plugin without touching EvidenceAxis raw evidence."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.pop(pid, None)
        if entry is None:
            return False
        entry.close()
        return True

    def list_plugins(self) -> tuple[PluginManifest, ...]:
        """Return manifests for all currently registered plugins."""
        with self._lock:
            return tuple(entry.manifest for entry in self._plugins.values())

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

    def breaker_snapshot(self, plugin_id: str) -> BreakerSnapshot | None:
        """Return current CircuitBreaker telemetry for a registered or persisted plugin."""
        pid = nonempty_text(plugin_id, "plugin_id")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is not None:
            return entry.breaker.snapshot()
        return self._store.load_breaker(pid)

    def invoke(
        self,
        plugin_id: str,
        tier: TriggerTier,
        plugin_input: PluginInput,
    ) -> PluginExecutionResult:
        """Invoke one registered stream plugin with boundary validation and circuit breaking."""
        pid = nonempty_text(plugin_id, "plugin_id")
        if not isinstance(plugin_input, PluginInput):
            raise ValidationError("plugin_input must be a PluginInput instance")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is None:
            raise ValidationError(f"unknown plugin: {pid}")
        if entry.manifest.role != "stream":
            return PluginExecutionResult(
                plugin_id=pid,
                version=entry.manifest.version,
                tier=tier,
                ok=False,
                output=None,
                error_code="role_mismatch",
                error_detail=f"plugin role is {entry.manifest.role}, use invoke_read_policy",
                breaker_state=entry.breaker.snapshot().state,
            )
        if tier not in entry.manifest.trigger_tiers:
            return PluginExecutionResult(
                plugin_id=pid,
                version=entry.manifest.version,
                tier=tier,
                ok=False,
                output=None,
                error_code="unsupported_tier",
                error_detail=f"plugin does not declare trigger tier {tier}",
                breaker_state=entry.breaker.snapshot().state,
            )
        return entry.invoke(tier, plugin_input)

    def invoke_read_policy(
        self,
        plugin_id: str,
        context: ReadContext,
        *,
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[bool, ReadProposal | None, PluginExecutionResult]:
        """Invoke one registered ReadPolicyPlugin under timeout and breaker isolation."""
        pid = nonempty_text(plugin_id, "plugin_id")
        if not isinstance(context, ReadContext):
            raise ValidationError("context must be a ReadContext instance")
        with self._lock:
            entry = self._plugins.get(pid)
        if entry is None:
            raise ValidationError(f"unknown plugin: {pid}")
        if entry.manifest.role != "read_policy":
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
                    error_detail=f"plugin role is {entry.manifest.role}, use invoke",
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
        return entry.invoke_read_policy(context, tier=tier)

    def close(self) -> None:
        """Shut down all registered plugins and their worker pools or subprocesses."""
        with self._lock:
            entries = tuple(self._plugins.values())
            self._plugins.clear()
        for entry in entries:
            entry.close()
