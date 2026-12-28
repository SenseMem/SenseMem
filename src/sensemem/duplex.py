"""Full-duplex omni-modal SenseMem session runtime for MiniCPM-o-5.5 (`fc_duplex`)."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

import numpy as np
from pydantic import BaseModel, Field

from sensemem._validation import (
    non_negative_finite,
    non_negative_int,
    nonempty_text,
    positive_finite,
    positive_int,
    unit_interval,
)
from sensemem.exceptions import SenseMemError, ValidationError
from sensemem.kernel.tool_projector import INVOKE_PLUGIN_NAME, PluginToolProjector
from sensemem.memory import Memory
from sensemem.models.minicpm_o5_realtime import (
    DuplexModelTransport,
    DuplexServerEvent,
    DuplexUnitInput,
    NonSpokenEndEvent,
    SessionClosedEvent,
    SessionCreatedEvent,
    SpokenDeltaEvent,
    SpokenEndEvent,
    ThinkBeginEvent,
    ThinkDeltaEvent,
    ThinkEndEvent,
    ToolCallBeginEvent,
    ToolCallDoneEvent,
    UnitMetricsEvent,
)
from sensemem.plugin_abi import (
    AgentToolContext,
    AgentToolMemoryView,
    AssociativeQuery,
    ClaimDraft,
    ClaimView,
    EventSpan,
    KVPagingPolicy,
    PluginManifest,
    ProactiveGatePolicy,
    RecallTier,
    StreamFrame,
    ToolPhase,
    ToolSpec,
)
from sensemem.prompts.duplex import (
    DEFAULT_DUPLEX_MEMORY_INSTRUCTIONS,
    build_duplex_instructions,
    format_contradiction_event,
    format_kv_eviction_digest,
    format_proactive_memory_event,
)
from sensemem.redaction import (
    is_remote_plugin,
    redact_biometric_mapping,
    redact_biometric_text,
)
from sensemem.tools import RegisteredTool, Tool, ToolCall, ToolDefinition, ToolRegistry, ToolResult
from sensemem.types import CapabilityKind, MemoryCategory, Modality

DuplexPhase: TypeAlias = Literal["idle", "connecting", "listening", "speaking", "closing", "closed"]
_AUDIO_CHANNEL_ID = "mic_pcm16k_f32"
_MIC_ARRAY_CHANNEL_ID = "mic_array_pcm16k_f32"
_VIDEO_CHANNEL_ID = "cam_jpeg"
_ASSISTANT_SPOKEN_CHANNEL_ID = "assistant_spoken"
_ASSISTANT_THINK_CHANNEL_ID = "assistant_think"
_UNIT_DURATION_NS = 1_000_000_000
_SUMMARY_CHAR_LIMIT = 180
_MAX_LATENCY_SAMPLES = 256
_MAX_SEEN_KEYS = 2_048
_SURPRISE_ALERT_THRESHOLD = 0.75
_INGEST_QUEUE_MAXSIZE = 128
_DEFAULT_LISTENING_THRESHOLD = 0.45
_DEFAULT_SPEAKING_THRESHOLD = 0.80
_DEFAULT_COOLDOWN_UNITS = 2
_DEFAULT_MAX_SEEN_KEYS = _MAX_SEEN_KEYS
_LOCAL_BIO_ID_RE = re.compile(r"\b(?:face_cluster|voice_cluster|speaker|doa)_[A-Za-z0-9_.-]+\b")
_OPAQUE_HANDLE_RE = re.compile(r"\bcand_\d+\b")
_REMOTE_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "descriptor",
        "embedding",
        "face_embedding",
        "face_vector",
        "speaker_embedding",
        "voice_embedding",
        "voice_vector",
    }
)


def _format_safe_error(exc: Exception) -> str:
    """Format an exception without raw provider bodies or secrets."""
    if isinstance(exc, SenseMemError):
        parts = [type(exc).__name__, f"code={exc.code}"]
        if exc.reason:
            parts.append(f"reason={exc.reason}")
        if exc.stage:
            parts.append(f"stage={exc.stage}")
        if exc.subject:
            parts.append(f"subject={exc.subject}")
        return " ".join(parts)
    return type(exc).__name__


def _azimuth_to_zone(azimuth_deg: float, in_fov: bool | None) -> str:
    """Map raw azimuth angle into a coarse non-biometric directional zone."""
    if in_fov is False:
        return "offscreen"
    norm = ((azimuth_deg + 180.0) % 360.0) - 180.0
    if abs(norm) > 90.0:
        return "offscreen"
    if norm < -15.0:
        return "left"
    if norm > 15.0:
        return "right"
    return "center"


class _EphemeralHandleMap:
    """Session-local bidirectional map between local biometric cluster IDs and `cand_N`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local_to_handle: dict[str, str] = {}
        self._handle_to_local: dict[str, str] = {}
        self._next_id = 1

    def to_handle(self, local_id: str) -> str:
        with self._lock:
            existing = self._local_to_handle.get(local_id)
            if existing is not None:
                return existing
            handle = f"cand_{self._next_id}"
            self._next_id += 1
            self._local_to_handle[local_id] = handle
            self._handle_to_local[handle] = local_id
            return handle

    def from_handle(self, handle: str) -> str:
        with self._lock:
            return self._handle_to_local.get(handle, handle)

    def translate_outbound_text(self, text: str) -> str:
        return _LOCAL_BIO_ID_RE.sub(lambda m: self.to_handle(m.group(0)), text)

    def translate_inbound_value(self, value: object) -> object:
        if isinstance(value, str):
            return _OPAQUE_HANDLE_RE.sub(lambda m: self.from_handle(m.group(0)), value)
        if isinstance(value, list):
            return [self.translate_inbound_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.translate_inbound_value(item) for item in value)
        if isinstance(value, Mapping):
            return {str(k): self.translate_inbound_value(v) for k, v in value.items()}
        return value

    def translate_inbound_args(self, args: Mapping[str, object]) -> dict[str, object]:
        return {str(k): self.translate_inbound_value(v) for k, v in args.items()}

    def translate_outbound_value(self, value: object) -> object:
        if isinstance(value, Mapping):
            return self.translate_outbound_mapping({str(k): v for k, v in value.items()})
        if isinstance(value, list):
            return [self.translate_outbound_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.translate_outbound_value(item) for item in value)
        if isinstance(value, str):
            return self.translate_outbound_text(value)
        return value

    def translate_outbound_mapping(self, mapping: Mapping[str, object]) -> dict[str, object]:
        out: dict[str, object] = {}
        raw_az = mapping.get("azimuth_deg", mapping.get("visual_azimuth_deg"))
        if isinstance(raw_az, int | float) and not isinstance(raw_az, bool):
            raw_fov = mapping.get("in_fov")
            in_fov = raw_fov if isinstance(raw_fov, bool) else None
            zone = _azimuth_to_zone(float(raw_az), in_fov)
            out["direction_zone"] = zone
            out["in_fov"] = in_fov if in_fov is not None else zone != "offscreen"
        for key, item in mapping.items():
            key_str = str(key)
            if key_str.casefold() in _REMOTE_STRIP_KEYS:
                continue
            if key_str in {"display_name", "replacement_name"}:
                out[key_str] = item
                continue
            out[key_str] = self.translate_outbound_value(item)
        return out


def _group_contiguous_runs(records: Sequence[UnitRecord]) -> list[tuple[UnitRecord, ...]]:
    """Group sorted UnitRecords into maximal contiguous unit_index runs."""
    if not records:
        return []
    runs: list[tuple[UnitRecord, ...]] = []
    current: list[UnitRecord] = [records[0]]
    for rec in records[1:]:
        if rec.unit_index == current[-1].unit_index + 1:
            current.append(rec)
        else:
            runs.append(tuple(current))
            current = [rec]
    runs.append(tuple(current))
    return runs


def _connect_accepts_system_prompt(connect_fn: object) -> bool:
    try:
        sig = inspect.signature(connect_fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return "system_prompt" in sig.parameters


def estimate_token_count(text: str) -> int:
    """Estimate token count for mixed CJK and ASCII text without a model tokenizer."""
    stripped = text.strip()
    if not stripped:
        return 0
    cjk_chars = 0
    other_chars = 0
    for ch in stripped:
        code = ord(ch)
        if code > 0x7F:
            cjk_chars += 1
        else:
            other_chars += 1
    return max(1, math.ceil(cjk_chars * 1.5 + other_chars / 4.0))


def _compute_audio_rms(pcm_bytes: bytes) -> float | None:
    if not pcm_bytes or len(pcm_bytes) % 4 != 0:
        return None
    samples = np.frombuffer(pcm_bytes, dtype="<f4")
    if samples.size == 0 or not bool(np.all(np.isfinite(samples))):
        return None
    arr = samples.astype(np.float64, copy=False)
    return float(np.sqrt(np.mean(arr * arr)))


def _percentile_95(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[index], 2)


def _truncate(text: str, limit: int = _SUMMARY_CHAR_LIMIT) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else f"{collapsed[: limit - 3]}..."


def _claim_matches_span(claim: ClaimView, span_id: str) -> bool:
    return span_id in claim.evidence_refs


@dataclass(frozen=True, slots=True)
class UnitRecord:
    """Immutable metadata for one full-duplex input cadence unit."""

    unit_index: int
    mono_start_ns: int
    mono_end_ns: int
    wall_utc_ns: int
    approx_kv_tokens: int
    has_audio: bool
    video_frame_count: int
    span_id: str | None = None
    evicted: bool = False


@dataclass(frozen=True, slots=True)
class SpanMeta:
    """Persistent ledger entry for one sealed EventSpan surviving unit ring eviction."""

    span_id: str
    mono_start_ns: int
    mono_end_ns: int
    unit_start: int
    unit_end: int
    summary: str
    evicted: bool = False


@dataclass(frozen=True, slots=True)
class KVEvictionEvent:
    """Outcome of one `kv_surgery` sliding-window page-out."""

    evicted_unit_start: int
    evicted_unit_end: int
    evicted_units: tuple[int, ...]
    tokens_before: int
    tokens_after: int


InjectionSchedule: TypeAlias = Literal["SILENT", "WHEN_IDLE", "INTERRUPT"]


@dataclass(frozen=True, slots=True)
class ProactiveEventDecision:
    """Result of evaluating one asynchronous notification against `ProactiveEventGate`."""

    allowed: bool
    reason: str
    deferred: bool = False
    scheduling: InjectionSchedule = "SILENT"


@dataclass(frozen=True, slots=True)
class _PendingProactiveEvent:
    event_id: str
    content: str
    kind: str
    salience: float
    dedup_key: str | None
    bypass_cooldown: bool = False


@dataclass(frozen=True, slots=True)
class DuplexSessionConfig:
    """Configuration for a `DuplexMemorySession`."""

    stream_id: str = "duplex-live"
    sample_rate: int = 16_000
    span_window_units: int = 5
    max_concurrent_tools: int = 4
    tool_timeout_s: float = 15.0
    run_seal_plugins: bool = False
    enable_idle_backfill: bool = True
    auto_proactive_contradictions: bool = True
    enable_kv_paging_digest: bool = True
    kv_defer_while_speaking: bool = True
    kv_context_max_tokens: int = 131_072
    kv_context_low_tokens: int = 114_688
    kv_audio_tokens_per_unit: int = 25
    kv_tokens_per_video_unit: int = 128
    kv_system_prompt_tokens: int = 0
    proactive_listening_threshold: float = 0.45
    proactive_speaking_threshold: float = 0.80
    proactive_cooldown_units: int = 2
    proactive_max_seen_keys: int = _MAX_SEEN_KEYS
    ledger_max_units: int = 4_096
    retention_budget_bytes: int | None = None
    record_assistant_channels: bool = True
    progressive_disclosure_threshold: int = 12
    defer_mutating_while_speaking: bool = True
    speaking_tool_latency_budget_ms: int = 500
    enable_dynamic_tool_discovery: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "stream_id", nonempty_text(self.stream_id, "stream_id"))
        positive_int(self.sample_rate, "sample_rate")
        positive_int(self.span_window_units, "span_window_units")
        positive_int(self.max_concurrent_tools, "max_concurrent_tools")
        positive_finite(self.tool_timeout_s, "tool_timeout_s")
        positive_int(self.kv_context_max_tokens, "kv_context_max_tokens")
        if not 0 < self.kv_context_low_tokens < self.kv_context_max_tokens:
            raise ValidationError("kv_context_low_tokens must satisfy 0 < low < max")
        non_negative_int(self.kv_audio_tokens_per_unit, "kv_audio_tokens_per_unit")
        non_negative_int(self.kv_tokens_per_video_unit, "kv_tokens_per_video_unit")
        non_negative_int(self.kv_system_prompt_tokens, "kv_system_prompt_tokens")
        unit_interval(self.proactive_listening_threshold, "proactive_listening_threshold")
        unit_interval(self.proactive_speaking_threshold, "proactive_speaking_threshold")
        non_negative_int(self.proactive_cooldown_units, "proactive_cooldown_units")
        positive_int(self.proactive_max_seen_keys, "proactive_max_seen_keys")
        positive_int(self.ledger_max_units, "ledger_max_units")
        positive_int(self.speaking_tool_latency_budget_ms, "speaking_tool_latency_budget_ms")
        if self.retention_budget_bytes is not None:
            positive_int(self.retention_budget_bytes, "retention_budget_bytes")


@dataclass(frozen=True, slots=True)
class DuplexSessionMetrics:
    """Immutable telemetry snapshot for a `DuplexMemorySession`."""

    phase: DuplexPhase
    units_sent: int
    units_ingested: int
    spans_sealed: int
    spoken_turns: int
    think_turns: int
    tool_calls_started: int
    tool_calls_completed: int
    tool_calls_failed: int
    p95_tool_latency_ms: float
    proactive_events_sent: int
    proactive_events_suppressed: int
    proactive_events_deferred: int
    proactive_events_flushed: int
    kv_evictions_triggered: int
    evicted_spans_paged: int
    estimated_kv_tokens: int
    non_spoken_budget_hits: int
    backfill_steps_executed: int
    last_unit_index: int | None
    last_error: str | None = None


class UnitSpanLedger:
    """Bounded unit ring buffer and persistent `SpanMeta` index for timeline and zoom tools."""

    def __init__(self, stream_id: str, *, max_units: int = 4_096) -> None:
        self._stream_id = stream_id
        self._max_units = positive_int(max_units, "max_units")
        self._lock = threading.Lock()
        self._records: dict[int, UnitRecord] = {}
        self._order: deque[int] = deque()
        self._unsealed_units: set[int] = set()
        self._span_units: dict[str, frozenset[int]] = {}
        self._unit_notes: dict[int, list[str]] = {}
        self._spoken_notes: dict[int, list[str]] = {}
        self._spans: dict[str, SpanMeta] = {}

    @property
    def stream_id(self) -> str:
        return self._stream_id

    def record_unit(self, record: UnitRecord) -> None:
        with self._lock:
            if record.unit_index not in self._records:
                if not self._order or record.unit_index > self._order[-1]:
                    self._order.append(record.unit_index)
                else:
                    ordered = sorted((*self._order, record.unit_index))
                    self._order = deque(ordered)
            self._records[record.unit_index] = record
            if record.span_id is None:
                self._unsealed_units.add(record.unit_index)
            else:
                self._unsealed_units.discard(record.unit_index)
            self._prune_units_locked()

    def record_unit_note(self, unit_index: int, note: str) -> None:
        clean = _truncate(note, 100)
        if not clean:
            return
        with self._lock:
            notes = self._unit_notes.setdefault(unit_index, [])
            if clean not in notes:
                notes.append(clean)
            rec = self._records.get(unit_index)
            if rec is not None and rec.span_id is not None and rec.span_id in self._spans:
                meta = self._spans[rec.span_id]
                if clean not in meta.summary:
                    updated = (
                        clean
                        if meta.summary == f"units {meta.unit_start}..{meta.unit_end}"
                        else f"{meta.summary}; {clean}"
                    )
                    self._spans[rec.span_id] = replace(meta, summary=_truncate(updated))

    def record_spoken_note(self, unit_index: int, text: str) -> None:
        clean = _truncate(text, 80)
        if not clean:
            return
        with self._lock:
            notes = self._spoken_notes.setdefault(unit_index, [])
            notes.append(clean)

    def active_unit(self) -> UnitRecord | None:
        with self._lock:
            return self._records[self._order[-1]] if self._order else None

    def get_unit(self, unit_index: int) -> UnitRecord | None:
        with self._lock:
            return self._records.get(unit_index)

    def get_span_meta(self, span_id: str) -> SpanMeta | None:
        with self._lock:
            return self._spans.get(span_id)

    def list_spans(self) -> tuple[SpanMeta, ...]:
        with self._lock:
            return tuple(self._spans.values())

    def notes_for_units(self, unit_indices: Sequence[int]) -> tuple[str, ...]:
        with self._lock:
            out: list[str] = []
            for idx in unit_indices:
                out.extend(self._unit_notes.get(idx, ()))
            if not out:
                for idx in unit_indices:
                    out.extend(self._spoken_notes.get(idx, ()))
            return tuple(dict.fromkeys(out))

    def unsealed_units(
        self,
        *,
        up_to_unit: int | None = None,
        unit_indices: Collection[int] | None = None,
    ) -> tuple[UnitRecord, ...]:
        with self._lock:
            if not self._unsealed_units:
                return ()
            filter_set = None if unit_indices is None else set(unit_indices)
            return tuple(
                self._records[idx]
                for idx in sorted(self._unsealed_units)
                if idx in self._records
                and (up_to_unit is None or idx <= up_to_unit)
                and (filter_set is None or idx in filter_set)
            )

    def window(
        self,
        *,
        start_unit: int | None = None,
        end_unit: int | None = None,
        limit: int = 10,
    ) -> tuple[UnitRecord, ...]:
        with self._lock:
            matched = [
                self._records[idx]
                for idx in self._order
                if (start_unit is None or idx >= start_unit)
                and (end_unit is None or idx <= end_unit)
            ]
            return tuple(matched[-limit:])

    def mark_span(
        self,
        unit_indices: Sequence[int],
        span_id: str,
        *,
        mono_start_ns: int,
        mono_end_ns: int,
        summary: str = "",
    ) -> None:
        with self._lock:
            members: list[int] = []
            for idx in unit_indices:
                rec = self._records.get(idx)
                if rec is not None:
                    self._records[idx] = replace(rec, span_id=span_id)
                    members.append(idx)
                self._unsealed_units.discard(idx)
            unit_start = min(members) if members else 0
            unit_end = max(members) if members else 0
            resolved_summary = _truncate(summary) if summary else f"units {unit_start}..{unit_end}"
            self._span_units[span_id] = frozenset(members)
            self._spans[span_id] = SpanMeta(
                span_id=span_id,
                mono_start_ns=mono_start_ns,
                mono_end_ns=mono_end_ns,
                unit_start=unit_start,
                unit_end=unit_end,
                summary=resolved_summary,
            )

    def mark_evicted(self, unit_indices: Sequence[int]) -> tuple[str, ...]:
        with self._lock:
            evicted_set = set(unit_indices)
            if not evicted_set:
                return ()
            span_ids: list[str] = []
            seen: set[str] = set()
            for idx in unit_indices:
                rec = self._records.get(idx)
                if rec is None:
                    continue
                self._records[idx] = replace(rec, evicted=True)
                if rec.span_id is not None and rec.span_id not in seen:
                    seen.add(rec.span_id)
                    span_ids.append(rec.span_id)
            for sid, meta in list(self._spans.items()):
                if meta.evicted and sid not in seen:
                    continue
                if sid in seen:
                    self._spans[sid] = replace(meta, evicted=True)
                    continue
                members = self._span_units.get(sid)
                if members is not None:
                    fully_evicted = bool(members & evicted_set) and all(
                        uid in evicted_set or (uid in self._records and self._records[uid].evicted)
                        for uid in members
                    )
                else:
                    span_range = set(range(meta.unit_start, meta.unit_end + 1))
                    fully_evicted = bool(span_range) and span_range <= evicted_set
                if fully_evicted:
                    self._spans[sid] = replace(meta, evicted=True)
                    seen.add(sid)
                    span_ids.append(sid)
            return tuple(span_ids)

    def summarize_span(self, span_id: str) -> str:
        with self._lock:
            meta = self._spans.get(span_id)
            return meta.summary if meta is not None else ""

    def _prune_units_locked(self) -> None:
        while len(self._order) > self._max_units:
            oldest = self._order.popleft()
            self._records.pop(oldest, None)
            self._unsealed_units.discard(oldest)
            self._unit_notes.pop(oldest, None)
            self._spoken_notes.pop(oldest, None)


class KVWindowTracker:
    """Tracks estimated active KV token residency with real causal salience & drift sync."""

    def __init__(
        self,
        *,
        max_tokens: int,
        low_tokens: int,
        system_prompt_tokens: int = 0,
        paging_policy: KVPagingPolicy | None = None,
        policy_invoker: Callable[
            [Sequence[tuple[int, int, float]], int, int], tuple[bool, tuple[int, ...] | None]
        ]
        | None = None,
    ) -> None:
        self._max_tokens = positive_int(max_tokens, "max_tokens")
        if not 0 < low_tokens < max_tokens:
            raise ValidationError("low_tokens must satisfy 0 < low_tokens < max_tokens")
        self._low_tokens = low_tokens
        self._paging_policy = paging_policy
        self._policy_invoker = policy_invoker
        self._lock = threading.Lock()
        self._active_units: deque[tuple[int, int]] = deque()
        self._unit_salience: dict[int, float] = {}
        self._system_tokens = non_negative_int(system_prompt_tokens, "system_prompt_tokens")
        self._total_tokens = self._system_tokens
        self._last_server_kv_length: int | None = None

    @property
    def estimated_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    def update_unit_salience(self, unit_index: int, salience: float) -> None:
        """Record or raise the causal salience pin for an active unit."""
        clean = max(0.0, min(1.0, float(salience)))
        with self._lock:
            self._unit_salience[unit_index] = max(self._unit_salience.get(unit_index, 0.0), clean)

    def ack_playback(self, played_up_to_unit: int, *, unplayed_tokens_trimmed: int = 0) -> int:
        """Roll back unplayed trailing assistant units on barge-in playback acknowledgment.

        Returns the number of trailing units removed from active KV tracking.
        """
        cutoff = non_negative_int(played_up_to_unit, "played_up_to_unit")
        trim_tok = non_negative_int(unplayed_tokens_trimmed, "unplayed_tokens_trimmed")
        removed = 0
        with self._lock:
            while self._active_units and self._active_units[-1][0] > cutoff:
                idx, tok = self._active_units.pop()
                self._unit_salience.pop(idx, None)
                self._total_tokens = max(self._system_tokens, self._total_tokens - tok)
                removed += 1
            if trim_tok > 0:
                self._total_tokens = max(self._system_tokens, self._total_tokens - trim_tok)
        return removed

    def sync_server_tokens(
        self, server_kv_length: int, *, unit_index: int | None = None
    ) -> KVEvictionEvent | None:
        """Align active KV tracking with authoritative server `kv_cache_length`."""
        measured = non_negative_int(server_kv_length, "server_kv_length")
        with self._lock:
            prev = self._last_server_kv_length
            self._last_server_kv_length = measured
            if prev is not None and measured < prev:
                self._total_tokens = measured
                return self._handle_server_kv_drop_locked(prev, measured)
            if prev is not None:
                delta = measured - prev
                self._apply_unit_token_delta_locked(unit_index, delta)
            self._total_tokens = measured
            return self._evict_if_needed_locked()

    def _apply_unit_token_delta_locked(self, unit_index: int | None, delta: int) -> None:
        if not self._active_units or delta <= 0:
            return
        if unit_index is None:
            idx, _tok = self._active_units[-1]
            self._active_units[-1] = (idx, delta)
            return
        updated: deque[tuple[int, int]] = deque()
        found = False
        for idx, tok in self._active_units:
            if idx == unit_index:
                updated.append((idx, delta))
                found = True
            else:
                updated.append((idx, tok))
        if not found:
            updated.append((unit_index, delta))
        self._active_units = updated

    def _handle_server_kv_drop_locked(self, before: int, after: int) -> KVEvictionEvent | None:
        drop = before - after
        if not self._active_units or drop <= 0:
            return None
        scored = [(uid, tok, self._unit_salience.get(uid, 0.0)) for uid, tok in self._active_units]
        chosen = self._select_policy_evictions_locked(scored)
        evicted: list[int] = []
        if chosen is not None:
            kept: deque[tuple[int, int]] = deque()
            evicted_sum = 0
            for unit_idx, unit_tok in self._active_units:
                if unit_idx in chosen and (evicted_sum + unit_tok) <= drop:
                    evicted.append(unit_idx)
                    evicted_sum += unit_tok
                    self._unit_salience.pop(unit_idx, None)
                else:
                    kept.append((unit_idx, unit_tok))
            self._active_units = kept
        else:
            # Prefer evicting lowest-salience units (FIFO tie-break) rather than blind oldest-first.
            order = sorted(
                range(len(self._active_units)),
                key=lambda i: (self._unit_salience.get(self._active_units[i][0], 0.0), i),
            )
            drop_indices: set[int] = set()
            evicted_sum = 0
            for i in order:
                uid, utok = self._active_units[i]
                if evicted_sum + utok <= drop:
                    drop_indices.add(i)
                    evicted.append(uid)
                    evicted_sum += utok
                    self._unit_salience.pop(uid, None)
            if drop_indices:
                self._active_units = deque(
                    item for i, item in enumerate(self._active_units) if i not in drop_indices
                )
        if not evicted:
            return None
        return KVEvictionEvent(
            evicted_unit_start=min(evicted),
            evicted_unit_end=max(evicted),
            evicted_units=tuple(sorted(evicted)),
            tokens_before=before,
            tokens_after=after,
        )

    def add_unit(
        self, unit_index: int, approx_tokens: int, *, salience: float = 0.0
    ) -> KVEvictionEvent | None:
        tokens = non_negative_int(approx_tokens, "approx_tokens")
        sal = max(0.0, float(salience)) if math.isfinite(salience) else 0.0
        with self._lock:
            self._active_units.append((unit_index, tokens))
            self._unit_salience[unit_index] = sal
            self._total_tokens += tokens
            return self._evict_if_needed_locked()

    def boost_unit_salience(self, unit_index: int, delta: float) -> None:
        """Increase salience for an active unit (e.g., when remembered or entity-bound)."""
        if not math.isfinite(delta) or delta <= 0.0:
            return
        with self._lock:
            if unit_index in self._unit_salience:
                self._unit_salience[unit_index] = min(
                    10.0, self._unit_salience[unit_index] + float(delta)
                )

    def add_text_tokens(self, text: str) -> KVEvictionEvent | None:
        estimate = estimate_token_count(text)
        if estimate == 0:
            return None
        with self._lock:
            self._total_tokens += estimate
            if self._active_units:
                idx, tok = self._active_units[-1]
                self._active_units[-1] = (idx, tok + estimate)
            return self._evict_if_needed_locked()

    def _select_policy_evictions_locked(
        self, scored: Sequence[tuple[int, int, float]]
    ) -> set[int] | None:
        if self._policy_invoker is not None:
            ok, chosen = self._policy_invoker(scored, self._total_tokens, self._low_tokens)
            return set(chosen) if ok and chosen is not None else None
        if self._paging_policy is not None:
            return set(
                self._paging_policy.select_evictions(
                    scored, total_tokens=self._total_tokens, low_tokens=self._low_tokens
                )
            )
        return None

    def _evict_if_needed_locked(self) -> KVEvictionEvent | None:
        if self._total_tokens <= self._max_tokens or not self._active_units:
            return None
        before = self._total_tokens
        evicted: list[int] = []
        scored = [(uid, tok, self._unit_salience.get(uid, 0.0)) for uid, tok in self._active_units]
        chosen = self._select_policy_evictions_locked(scored)
        if chosen is not None:
            kept: deque[tuple[int, int]] = deque()
            for unit_idx, unit_tok in self._active_units:
                if unit_idx in chosen:
                    evicted.append(unit_idx)
                    self._unit_salience.pop(unit_idx, None)
                    self._total_tokens = max(self._system_tokens, self._total_tokens - unit_tok)
                else:
                    kept.append((unit_idx, unit_tok))
            self._active_units = kept
        else:
            while self._active_units and self._total_tokens > self._low_tokens:
                unit_idx, unit_tok = self._active_units.popleft()
                self._unit_salience.pop(unit_idx, None)
                self._total_tokens = max(self._system_tokens, self._total_tokens - unit_tok)
                evicted.append(unit_idx)
        if not evicted:
            return None
        return KVEvictionEvent(
            evicted_unit_start=min(evicted),
            evicted_unit_end=max(evicted),
            evicted_units=tuple(evicted),
            tokens_before=before,
            tokens_after=self._total_tokens,
        )


@dataclass(frozen=True, slots=True)
class SpeculativeProbeResult:
    """Outcome of one off-KV mid-utterance speculative L0/L1 prefix probe."""

    status: Literal["staging", "ready_to_inject", "pivoted_cancelled", "empty"]
    speech_epoch: int
    stability: float
    staged_span_ids: tuple[str, ...]
    summaries: tuple[tuple[str, str], ...] = ()
    supersedes_injected: bool = False


class SpeculativePrefixStager:
    """Off-KV mid-utterance recall stager with prefix-stability gating & pivot rollback.

    Runs fast L0/L1 Anytime recall strictly outside the model KV window while the user is
    still speaking. Promotes candidates only after consecutive stable agreement, and discards
    staged hits (or emits a supersession notice if already injected) on sharp topic pivots.
    """

    def __init__(
        self,
        memory: Memory,
        *,
        stability_threshold: float = 0.5,
        pivot_threshold: float = 0.25,
        min_score: float = 0.25,
        probe_deadline_ms: float = 15.0,
        limit: int = 4,
    ) -> None:
        self._memory = memory
        self._stability_threshold = unit_interval(stability_threshold, "stability_threshold")
        self._pivot_threshold = unit_interval(pivot_threshold, "pivot_threshold")
        self._min_score = unit_interval(min_score, "min_score")
        self._probe_deadline_ms = positive_finite(probe_deadline_ms, "probe_deadline_ms")
        self._limit = positive_int(limit, "limit")
        self._lock = threading.Lock()
        self._last_epoch: int = -1
        self._last_span_ids: frozenset[str] = frozenset()
        self._last_ranked_ids: tuple[str, ...] = ()
        self._stable_streak: int = 0
        self._injected_in_epoch: bool = False

    def observe_prefix(
        self,
        partial_text: str,
        *,
        speech_epoch: int,
    ) -> SpeculativeProbeResult:
        """Probe L0/L1 off-KV for `partial_text` and determine staging/inject/cancel state."""
        clean = partial_text.strip()
        if not clean:
            return SpeculativeProbeResult("empty", speech_epoch, 0.0, ())
        hits = self._memory.search_context(
            AssociativeQuery(
                text=clean,
                max_tier="L1",
                deadline_ms=self._probe_deadline_ms,
                limit=self._limit,
            )
        )
        qualified = [h for h in hits if h.score >= self._min_score]
        cur_ranked = tuple(h.span_id for h in qualified)
        cur_ids = frozenset(cur_ranked)
        summaries = tuple((h.span_id, _truncate(h.summary, 120)) for h in qualified)

        with self._lock:
            if speech_epoch != self._last_epoch:
                self._last_epoch = speech_epoch
                self._last_span_ids = frozenset()
                self._last_ranked_ids = ()
                self._stable_streak = 0
                self._injected_in_epoch = False

            prev_ids = self._last_span_ids
            prev_ranked = self._last_ranked_ids
            if not cur_ids:
                had_injected = self._injected_in_epoch
                had_prev = bool(prev_ids)
                self._last_span_ids = frozenset()
                self._last_ranked_ids = ()
                self._stable_streak = 0
                self._injected_in_epoch = False
                if had_prev or had_injected:
                    return SpeculativeProbeResult(
                        "pivoted_cancelled",
                        speech_epoch,
                        0.0,
                        (),
                        supersedes_injected=had_injected,
                    )
                return SpeculativeProbeResult("empty", speech_epoch, 0.0, ())

            if not prev_ids:
                self._last_span_ids = cur_ids
                self._last_ranked_ids = cur_ranked
                self._stable_streak = 1
                return SpeculativeProbeResult(
                    "staging", speech_epoch, 0.0, tuple(sorted(cur_ids)), summaries
                )

            prev_w = {sid: 1.0 / (rank + 1) for rank, sid in enumerate(prev_ranked)}
            cur_w = {sid: 1.0 / (rank + 1) for rank, sid in enumerate(cur_ranked)}
            all_keys = prev_ids | cur_ids
            common_w = sum(min(prev_w.get(k, 0.0), cur_w.get(k, 0.0)) for k in all_keys)
            union_w = sum(max(prev_w.get(k, 0.0), cur_w.get(k, 0.0)) for k in all_keys)
            overlap = (common_w / union_w) if union_w > 0.0 else 0.0
            prev_top1 = prev_ranked[0]
            cur_top1 = cur_ranked[0]
            top1_displaced = prev_top1 != cur_top1 and (
                prev_top1 not in cur_ranked[:2] or cur_top1 not in prev_ranked[:2]
            )
            if overlap < self._pivot_threshold or top1_displaced:
                had_injected = self._injected_in_epoch
                self._last_span_ids = cur_ids
                self._last_ranked_ids = cur_ranked
                self._stable_streak = 1
                self._injected_in_epoch = False
                return SpeculativeProbeResult(
                    "pivoted_cancelled",
                    speech_epoch,
                    round(overlap, 3),
                    tuple(sorted(cur_ids)),
                    summaries,
                    supersedes_injected=had_injected,
                )

            self._last_span_ids = cur_ids
            self._last_ranked_ids = cur_ranked
            self._stable_streak = (
                self._stable_streak + 1 if overlap >= self._stability_threshold else 1
            )
            if self._stable_streak >= 2 and not self._injected_in_epoch:
                self._injected_in_epoch = True
                return SpeculativeProbeResult(
                    "ready_to_inject",
                    speech_epoch,
                    round(overlap, 3),
                    tuple(sorted(cur_ids)),
                    summaries,
                )
            return SpeculativeProbeResult(
                "staging", speech_epoch, round(overlap, 3), tuple(sorted(cur_ids)), summaries
            )

    def reset_epoch(self) -> None:
        with self._lock:
            self._last_span_ids = frozenset()
            self._last_ranked_ids = ()
            self._stable_streak = 0
            self._injected_in_epoch = False


class ProactiveEventGate:
    """State-aware Value-of-Information gate with bounded dedup and speaking deferral."""

    def __init__(
        self,
        *,
        listening_threshold: float = _DEFAULT_LISTENING_THRESHOLD,
        speaking_threshold: float = _DEFAULT_SPEAKING_THRESHOLD,
        cooldown_units: int = _DEFAULT_COOLDOWN_UNITS,
        max_seen_keys: int = _DEFAULT_MAX_SEEN_KEYS,
        gate_policy: ProactiveGatePolicy | None = None,
        gate_invoker: Callable[
            [dict[str, object], dict[str, object]], tuple[bool, tuple[bool, str, bool] | None]
        ]
        | None = None,
        session_id: str = "default",
    ) -> None:
        self._listening_threshold = unit_interval(listening_threshold, "listening_threshold")
        self._speaking_threshold = unit_interval(speaking_threshold, "speaking_threshold")
        self._cooldown_units = non_negative_int(cooldown_units, "cooldown_units")
        self._max_seen_keys = positive_int(max_seen_keys, "max_seen_keys")
        self._override_listening = (
            self._listening_threshold
            if listening_threshold != _DEFAULT_LISTENING_THRESHOLD
            else None
        )
        self._override_speaking = (
            self._speaking_threshold if speaking_threshold != _DEFAULT_SPEAKING_THRESHOLD else None
        )
        self._override_cooldown = (
            self._cooldown_units if cooldown_units != _DEFAULT_COOLDOWN_UNITS else None
        )
        self._override_max_seen = (
            self._max_seen_keys if max_seen_keys != _DEFAULT_MAX_SEEN_KEYS else None
        )
        self._gate_policy = gate_policy
        self._gate_invoker = gate_invoker
        self._session_id = session_id
        self._seen_keys: OrderedDict[str, None] = OrderedDict()
        self._last_sent_unit: int | None = None

    def can_flush_now(self, unit_index: int | None, *, bypass_cooldown: bool = False) -> bool:
        if bypass_cooldown or unit_index is None or self._last_sent_unit is None:
            return True
        return (unit_index - self._last_sent_unit) >= self._cooldown_units

    def mark_sent(self, unit_index: int | None) -> None:
        if unit_index is not None:
            self._last_sent_unit = unit_index

    def _policy_kwargs(
        self,
        *,
        phase: DuplexPhase,
        salience: float,
        unit_index: int | None,
        dedup_key: str | None,
        bypass_cooldown: bool,
        defer_when_speaking: bool,
    ) -> tuple[dict[str, object], dict[str, object]]:
        base: dict[str, object] = {
            "phase": phase,
            "salience": salience,
            "unit_index": unit_index,
            "dedup_key": dedup_key,
            "bypass_cooldown": bypass_cooldown,
            "defer_when_speaking": defer_when_speaking,
        }
        extended: dict[str, object] = {
            **base,
            "session_id": self._session_id,
            "listening_threshold": self._override_listening,
            "speaking_threshold": self._override_speaking,
            "cooldown_units": self._override_cooldown,
            "max_seen_keys": self._override_max_seen,
        }
        return base, extended

    def _evaluate_policy(
        self,
        base_kw: dict[str, object],
        ext_kw: dict[str, object],
        unit_index: int | None,
    ) -> ProactiveEventDecision | None:
        outcome: tuple[bool, str, bool] | None = None
        if self._gate_invoker is not None:
            ok, invoked = self._gate_invoker(base_kw, ext_kw)
            outcome = invoked if ok else None
        elif self._gate_policy is not None:
            try:
                outcome = self._gate_policy.evaluate(**ext_kw)  # type: ignore[arg-type]
            except TypeError:
                outcome = self._gate_policy.evaluate(**base_kw)  # type: ignore[arg-type]
        if outcome is None:
            return None
        allowed, reason, deferred = outcome
        if allowed and unit_index is not None:
            self._last_sent_unit = unit_index
        return ProactiveEventDecision(allowed, reason, deferred=deferred)

    def evaluate(
        self,
        *,
        phase: DuplexPhase,
        salience: float,
        unit_index: int | None,
        dedup_key: str | None = None,
        bypass_cooldown: bool = False,
        defer_when_speaking: bool = True,
    ) -> ProactiveEventDecision:
        base_kw, ext_kw = self._policy_kwargs(
            phase=phase,
            salience=salience,
            unit_index=unit_index,
            dedup_key=dedup_key,
            bypass_cooldown=bypass_cooldown,
            defer_when_speaking=defer_when_speaking,
        )
        policy_decision = self._evaluate_policy(base_kw, ext_kw, unit_index)
        if policy_decision is not None:
            return policy_decision
        score = non_negative_finite(salience, "salience")
        if phase in {"idle", "connecting", "closing", "closed"}:
            return ProactiveEventDecision(False, "session_not_active")
        if dedup_key is not None and dedup_key in self._seen_keys:
            return ProactiveEventDecision(False, "duplicate_event")
        if phase == "speaking":
            if score >= self._speaking_threshold:
                return self._accept_or_cooldown(
                    unit_index, dedup_key, bypass_cooldown, scheduling="INTERRUPT"
                )
            if defer_when_speaking and score >= self._listening_threshold:
                self._remember_key(dedup_key)
                return ProactiveEventDecision(
                    False, "deferred_while_speaking", deferred=True, scheduling="WHEN_IDLE"
                )
            return ProactiveEventDecision(False, "below_speaking_threshold", scheduling="SILENT")
        if score < self._listening_threshold:
            return ProactiveEventDecision(False, "below_listening_threshold", scheduling="SILENT")
        return self._accept_or_cooldown(
            unit_index,
            dedup_key,
            bypass_cooldown,
            scheduling="INTERRUPT" if score >= self._speaking_threshold else "WHEN_IDLE",
        )

    def _accept_or_cooldown(
        self,
        unit_index: int | None,
        dedup_key: str | None,
        bypass_cooldown: bool,
        *,
        scheduling: InjectionSchedule = "WHEN_IDLE",
    ) -> ProactiveEventDecision:
        if (
            not bypass_cooldown
            and unit_index is not None
            and self._last_sent_unit is not None
            and (unit_index - self._last_sent_unit) < self._cooldown_units
        ):
            return ProactiveEventDecision(False, "cooldown_active", scheduling="SILENT")
        self._remember_key(dedup_key)
        if unit_index is not None:
            self._last_sent_unit = unit_index
        return ProactiveEventDecision(True, "allowed", scheduling=scheduling)

    def _remember_key(self, dedup_key: str | None) -> None:
        if dedup_key is None:
            return
        self._seen_keys[dedup_key] = None
        self._seen_keys.move_to_end(dedup_key)
        while len(self._seen_keys) > self._max_seen_keys:
            self._seen_keys.popitem(last=False)


class _RecallInput(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=6, ge=1, le=20)
    place: str | None = None
    activity: str | None = None
    trajectory: list[str] | None = Field(default=None, min_length=2, max_length=2)
    entity_ids: list[str] = Field(default_factory=list)
    co_present_entities: list[str] = Field(default_factory=list)
    mono_from_ns: int | None = Field(default=None, ge=0)
    mono_until_ns: int | None = Field(default=None, ge=0)
    read_policy_id: str | None = None
    deadline_ms: float | None = Field(default=None, gt=0.0)
    max_tier: RecallTier = "L2"


class _RecallItem(BaseModel):
    id: str
    source: Literal["context_span", "memory"]
    score: float
    summary: str
    matched_axes: list[str] = Field(default_factory=list)


class _RecallOutput(BaseModel):
    items: list[_RecallItem]


class _TimelineInput(BaseModel):
    start_unit: int | None = Field(default=None, ge=0)
    end_unit: int | None = Field(default=None, ge=0)
    limit: int = Field(default=10, ge=1, le=50)


class _TimelineEntry(BaseModel):
    unit_index: int
    span_id: str | None
    mono_start_ns: int
    mono_end_ns: int
    has_audio: bool
    video_frame_count: int
    evicted: bool


class _TimelineOutput(BaseModel):
    entries: list[_TimelineEntry]
    associated_spans: list[str]


class _ZoomSpanInput(BaseModel):
    span_id: str = Field(min_length=1)
    include_claims: bool = True
    run_lazy_plugins: bool = False


class _ClaimSummary(BaseModel):
    claim_id: str
    kind: str
    subject_id: str
    predicate: str
    object_value: str
    confidence: float
    status: str


class _DerivedViewSummary(BaseModel):
    plugin_id: str
    kind: str
    text: str


class _ZoomSpanOutput(BaseModel):
    span_id: str
    summary: str
    mono_window_ns: list[int]
    channels: dict[str, int]
    claims: list[_ClaimSummary]
    derived_views: list[_DerivedViewSummary]
    lazy_plugin_count: int


class _RememberInput(BaseModel):
    content: str = Field(min_length=1)
    category: Literal["episodic", "semantic", "procedural"] = "episodic"
    unit_index: int | None = Field(default=None, ge=0)
    salience_boost: float = Field(default=0.3, ge=0.0, le=1.0)


class _RememberOutput(BaseModel):
    memory_id: str
    grounded_unit_index: int | None
    grounded_span_id: str | None
    salience_boosted: bool


class _CorrectClaimInput(BaseModel):
    target_claim_ids: list[str] = Field(min_length=1)
    reason: str = Field(default="duplex_observation_contradiction", min_length=1)
    replacement_note: str | None = None


class _CorrectClaimOutput(BaseModel):
    retracted_claim_ids: list[str]
    contested_claim_ids: list[str]
    replacement_memory_id: str | None


class _EntityGraphInput(BaseModel):
    subject_id: str | None = None
    predicate: str | None = None
    limit: int = Field(default=20, ge=1, le=50)


class _EntityGraphOutput(BaseModel):
    clusters: list[dict[str, object]]
    claim_ids: list[str] = Field(default_factory=list)
    claim_view_value: str | None = None


def _build_recall_tool(
    memory: Memory,
    *,
    phase_getter: Callable[[], DuplexPhase] | None = None,
) -> RegisteredTool:
    def handle(payload: _RecallInput) -> _RecallOutput:
        items: list[_RecallItem] = []
        current_phase = phase_getter() if phase_getter is not None else "listening"
        effective_deadline = payload.deadline_ms
        effective_max_tier = payload.max_tier
        if current_phase == "speaking":
            if effective_deadline is None:
                effective_deadline = 50.0
            if effective_max_tier in {"L2", "L3"}:
                effective_max_tier = "L1"
        query = AssociativeQuery(
            text=payload.query,
            place=payload.place,
            activity=payload.activity,
            trajectory=(payload.trajectory[0], payload.trajectory[1])
            if payload.trajectory is not None
            else None,
            entity_ids=frozenset(payload.entity_ids),
            co_present_entities=frozenset(payload.co_present_entities),
            mono_from_ns=payload.mono_from_ns,
            mono_until_ns=payload.mono_until_ns,
            limit=payload.limit,
            deadline_ms=effective_deadline,
            max_tier=effective_max_tier,
        )
        for hit in memory.search_context(query, read_policy_id=payload.read_policy_id):
            with suppress(SenseMemError):
                memory.boost_span_salience(hit.span_id, 0.05)
            items.append(
                _RecallItem(
                    id=hit.span_id,
                    source="context_span",
                    score=round(hit.score, 4),
                    summary=_truncate(hit.summary or ", ".join(hit.evidence_refs[:2])),
                    matched_axes=list(hit.matched_axes),
                )
            )
        items.sort(key=lambda item: item.score, reverse=True)
        return _RecallOutput(items=items[: payload.limit])

    return Tool(
        name="sensemem_recall",
        description=(
            "Search provenanced SenseMem context spans and durable memories across "
            "semantic, temporal, spatial, trajectory, and entity axes."
        ),
        input_model=_RecallInput,
        output_model=_RecallOutput,
        handler=handle,
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        cost_tier="low",
    )


def _build_timeline_tool(memory: Memory, ledger: UnitSpanLedger) -> RegisteredTool:
    def handle(payload: _TimelineInput) -> _TimelineOutput:
        records = ledger.window(
            start_unit=payload.start_unit,
            end_unit=payload.end_unit,
            limit=payload.limit,
        )
        entries = [
            _TimelineEntry(
                unit_index=rec.unit_index,
                span_id=rec.span_id,
                mono_start_ns=rec.mono_start_ns,
                mono_end_ns=rec.mono_end_ns,
                has_audio=rec.has_audio,
                video_frame_count=rec.video_frame_count,
                evicted=rec.evicted,
            )
            for rec in records
        ]
        associated: list[str] = []
        if records:
            hits = memory.associative_recall(
                AssociativeQuery(
                    mono_from_ns=records[0].mono_start_ns,
                    mono_until_ns=records[-1].mono_end_ns,
                    limit=payload.limit,
                )
            )
            associated = [hit.span_id for hit in hits]
        return _TimelineOutput(entries=entries, associated_spans=associated)

    return Tool(
        name="sensemem_timeline_window",
        description="Inspect recent or evicted unit timeline intervals and associated spans.",
        input_model=_TimelineInput,
        output_model=_TimelineOutput,
        handler=handle,
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        cost_tier="low",
    )


def _collect_lazy_views(memory: Memory, span_id: str) -> tuple[int, list[_DerivedViewSummary]]:
    results = memory.zoom_evidence_span(span_id)
    derived_views: list[_DerivedViewSummary] = []
    for res in results:
        if not res.ok or res.output is None:
            continue
        for view in res.output.derived_views:
            derived_views.append(
                _DerivedViewSummary(
                    plugin_id=res.plugin_id,
                    kind=view.kind,
                    text=_truncate(view.text, 160),
                )
            )
    return len(results), derived_views


def _collect_span_claims(memory: Memory, span_id: str) -> list[_ClaimSummary]:
    return [
        _ClaimSummary(
            claim_id=claim.claim_id,
            kind=claim.kind,
            subject_id=claim.subject_id,
            predicate=claim.predicate,
            object_value=_truncate(str(claim.object_value), 120),
            confidence=round(claim.confidence, 3),
            status=claim.status,
        )
        for claim in memory.query_claims(span_id=span_id)
    ]


def _build_zoom_span_tool(memory: Memory, ledger: UnitSpanLedger) -> RegisteredTool:
    def handle(payload: _ZoomSpanInput) -> _ZoomSpanOutput:
        meta = ledger.get_span_meta(payload.span_id)
        summary = meta.summary if meta is not None else ""
        mono_window: list[int] = [meta.mono_start_ns, meta.mono_end_ns] if meta is not None else []
        channels: dict[str, int] = {}
        if meta is not None:
            slices = memory.load_evidence_window(
                ledger.stream_id,
                meta.mono_start_ns,
                meta.mono_end_ns,
            )
            channels = {
                channel_id: len(ch_slice.blob_ids) + ch_slice.sample_count
                for channel_id, ch_slice in slices.items()
            }
        elif not summary:
            hits = memory.associative_recall(AssociativeQuery(text=payload.span_id, limit=1))
            if hits:
                summary = _truncate(hits[0].summary)

        lazy_count, derived_views = (
            _collect_lazy_views(memory, payload.span_id) if payload.run_lazy_plugins else (0, [])
        )
        claims = _collect_span_claims(memory, payload.span_id) if payload.include_claims else []
        return _ZoomSpanOutput(
            span_id=payload.span_id,
            summary=summary,
            mono_window_ns=mono_window,
            channels=channels,
            claims=claims,
            derived_views=derived_views,
            lazy_plugin_count=lazy_count,
        )

    return Tool(
        name="sensemem_zoom_span",
        description=(
            "Zoom into a sealed EventSpan to inspect channels, derived lazy-plugin views, "
            "and grounded claims."
        ),
        input_model=_ZoomSpanInput,
        output_model=_ZoomSpanOutput,
        handler=handle,
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        cost_tier="medium",
    )


def _build_remember_tool(memory: Memory, ledger: UnitSpanLedger) -> RegisteredTool:
    category_map: Mapping[str, MemoryCategory] = {
        "episodic": MemoryCategory.EPISODIC,
        "semantic": MemoryCategory.SEMANTIC,
        "procedural": MemoryCategory.PROCEDURAL,
    }

    def handle(payload: _RememberInput) -> _RememberOutput:
        rec = (
            ledger.get_unit(payload.unit_index)
            if payload.unit_index is not None
            else ledger.active_unit()
        )
        metadata: dict[str, object] = {
            "source": "duplex_agent",
            "stream_id": ledger.stream_id,
        }
        if rec is not None:
            metadata["unit_index"] = rec.unit_index
            ledger.record_unit_note(rec.unit_index, payload.content)
            if rec.span_id is not None:
                metadata["span_id"] = rec.span_id
        record = memory.add(
            payload.content,
            memory_type=category_map[payload.category],
            metadata=metadata,
        )
        boosted = False
        if rec is not None and rec.span_id is not None and payload.salience_boost > 0.0:
            memory.boost_span_salience(rec.span_id, payload.salience_boost)
            boosted = True
        return _RememberOutput(
            memory_id=record.id,
            grounded_unit_index=None if rec is None else rec.unit_index,
            grounded_span_id=None if rec is None else rec.span_id,
            salience_boosted=boosted,
        )

    return Tool(
        name="sensemem_remember",
        description="Persist a salient fact or observation grounded to the active stream unit.",
        input_model=_RememberInput,
        output_model=_RememberOutput,
        handler=handle,
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        cost_tier="low",
    )


def _build_correct_claim_tool(memory: Memory, ledger: UnitSpanLedger) -> RegisteredTool:
    def handle(payload: _CorrectClaimInput) -> _CorrectClaimOutput:
        matching = memory.get_claims_by_ids(payload.target_claim_ids)
        if not matching:
            return _CorrectClaimOutput(
                retracted_claim_ids=[],
                contested_claim_ids=[],
                replacement_memory_id=None,
            )
        replacement_id: str | None = None
        replacement_drafts: tuple[ClaimDraft, ...] = ()
        active = ledger.active_unit()
        if payload.replacement_note is not None:
            meta: dict[str, object] = {
                "source": "duplex_correction",
                "stream_id": ledger.stream_id,
            }
            if active is not None:
                meta["unit_index"] = active.unit_index
                ledger.record_unit_note(active.unit_index, payload.replacement_note)
                if active.span_id is not None:
                    meta["span_id"] = active.span_id
            replacement_id = memory.add(
                payload.replacement_note,
                memory_type=MemoryCategory.SEMANTIC,
                metadata=meta,
            ).id
            primary = matching[0]
            evidence_ref = (
                active.span_id
                if active is not None and active.span_id is not None
                else replacement_id
            )
            is_reserved = primary.kind == "memory_record" or primary.predicate == "memory.record"
            replacement_drafts = (
                ClaimDraft(
                    kind="memory_statement" if is_reserved else primary.kind,
                    subject_id=primary.subject_id,
                    predicate="statement" if is_reserved else primary.predicate,
                    object_value=payload.replacement_note,
                    confidence=0.95,
                    evidence_refs=(evidence_ref,),
                    valid_from_ns=time.time_ns(),
                ),
            )
        source_id = replacement_id if replacement_id is not None else ledger.stream_id
        only_sdk_records = all(
            c.kind == "memory_record" and c.plugin_id == "sensemem.sdk.memory" for c in matching
        )
        report = memory.inject_counter_evidence(
            source_id,
            payload.target_claim_ids,
            replacement_drafts=replacement_drafts,
            reason=payload.reason,
            trusted_authority=only_sdk_records,
        )
        return _CorrectClaimOutput(
            retracted_claim_ids=list(report.retracted_claim_ids),
            contested_claim_ids=list(report.contested_claim_ids),
            replacement_memory_id=replacement_id,
        )

    return Tool(
        name="sensemem_correct_claim",
        description=(
            "Reversibly retract (with replacement_note) or contest stale claims when "
            "contradicted by live observation."
        ),
        input_model=_CorrectClaimInput,
        output_model=_CorrectClaimOutput,
        handler=handle,
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        cost_tier="low",
    )


def _collect_entity_claim_ids(
    clusters: Sequence[Mapping[str, object]],
    memory: Memory,
    subject_id: str | None,
    predicate: str | None,
) -> list[str]:
    claim_ids: list[str] = []
    seen_ids: set[str] = set()
    for cluster in clusters:
        raw_ids = cluster.get("claim_ids")
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, str | bytes):
            continue
        for cid in raw_ids:
            if isinstance(cid, str) and cid and cid not in seen_ids:
                seen_ids.add(cid)
                claim_ids.append(cid)
    if subject_id is not None:
        for claim in memory.query_claims(subject_id=subject_id, status="active"):
            if (predicate is None or claim.predicate == predicate) and (
                claim.claim_id not in seen_ids
            ):
                seen_ids.add(claim.claim_id)
                claim_ids.append(claim.claim_id)
    return claim_ids


def _build_entity_graph_tool(memory: Memory) -> RegisteredTool:
    def handle(payload: _EntityGraphInput) -> _EntityGraphOutput:
        clusters = [dict(cluster) for cluster in memory.entity_clusters()[: payload.limit]]
        claim_ids = _collect_entity_claim_ids(
            clusters, memory, payload.subject_id, payload.predicate
        )
        view_value: str | None = None
        if payload.subject_id is not None and payload.predicate is not None:
            resolved = memory.claim_view(payload.subject_id, payload.predicate)
            view_value = None if resolved is None else _truncate(str(resolved), 160)
        return _EntityGraphOutput(
            clusters=clusters, claim_ids=claim_ids, claim_view_value=view_value
        )

    return Tool(
        name="sensemem_entity_graph",
        description="Inspect resolved identity clusters, claim_ids, and optional ClaimGraph values.",
        input_model=_EntityGraphInput,
        output_model=_EntityGraphOutput,
        handler=handle,
        capability_kind=CapabilityKind.CUSTOM,
        input_modalities=frozenset({Modality.TEXT}),
        cost_tier="low",
    )


def build_duplex_memory_tools(
    memory: Memory,
    ledger: UnitSpanLedger,
    *,
    extra_tools: Sequence[RegisteredTool] = (),
    phase_getter: Callable[[], DuplexPhase] | None = None,
) -> ToolRegistry:
    """Create the default 6-tool grounded SenseMem registry for full-duplex sessions."""
    base_tools: list[RegisteredTool] = [
        _build_recall_tool(memory, phase_getter=phase_getter),
        _build_timeline_tool(memory, ledger),
        _build_zoom_span_tool(memory, ledger),
        _build_remember_tool(memory, ledger),
        _build_correct_claim_tool(memory, ledger),
        _build_entity_graph_tool(memory),
    ]
    base_tools.extend(extra_tools)
    return ToolRegistry(base_tools)


def _format_tool_result(result: ToolResult) -> str:
    if result.error is not None:
        return json.dumps(
            {
                "status": "error",
                "code": result.error.code,
                "message": result.error.message,
            },
            ensure_ascii=False,
        )
    return json.dumps(
        result.document()["output"] or {},
        ensure_ascii=False,
        allow_nan=False,
    )


class CoreMemoryToolPlugin:
    """Wraps the core duplex ToolRegistry as a unified AgentToolPlugin."""

    PLUGIN_ID = "sensemem.core.duplex_memory"

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry
        specs: list[ToolSpec] = []
        mutating_names = frozenset({"sensemem_remember", "sensemem_correct_claim"})
        for definition in registry.definitions:
            specs.append(
                ToolSpec(
                    name=definition.name,
                    description=definition.description,
                    input_schema=definition.input_schema,
                    mutates_state=definition.name in mutating_names,
                    cost_units=1.0,
                    always_visible=True,
                    ephemeral_handles=(
                        "outbound" if definition.name == "sensemem_entity_graph" else "none"
                    ),
                )
            )
        self._manifest = PluginManifest(
            plugin_id=self.PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"memory.core_tools"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            timeout_ms=30_000,
            max_concurrency=8,
            role="agent_tool",
            tool_specs=tuple(specs),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]:
        del context
        result = self._registry.execute(
            ToolCall(
                id=f"core_{time.monotonic_ns()}",
                name=tool_name,
                arguments=dict(arguments),
            )
        )
        if result.error is not None:
            raise ValidationError(f"{result.error.code}: {result.error.message}")
        raw_out = result.document()["output"]
        return dict(raw_out) if isinstance(raw_out, Mapping) else {}

    def close(self) -> None:
        pass


class DuplexMemorySession:
    """Coordinates live AV streaming, SenseMem persistence, and async non-spoken tool calls."""

    def __init__(
        self,
        memory: Memory,
        transport: DuplexModelTransport,
        *,
        config: DuplexSessionConfig | None = None,
        extra_tools: Sequence[RegisteredTool] = (),
        on_event: Callable[[DuplexServerEvent], Awaitable[None] | None] | None = None,
        on_error: Callable[[Exception], Awaitable[None] | None] | None = None,
        on_gate_decision: Callable[[str, str, ProactiveEventDecision, float], None] | None = None,
    ) -> None:
        self._memory = memory
        self._transport = transport
        profile = memory.device_profile
        if config is None:
            self._config = DuplexSessionConfig(
                enable_idle_backfill=profile.backfill_rate_ms_per_s > 0.0,
                max_concurrent_tools=min(4, profile.max_concurrency),
            )
        else:
            effective_backfill = (
                False if profile.backfill_rate_ms_per_s == 0.0 else config.enable_idle_backfill
            )
            effective_concurrency = min(config.max_concurrent_tools, profile.max_concurrency)
            self._config = (
                replace(
                    config,
                    enable_idle_backfill=effective_backfill,
                    max_concurrent_tools=effective_concurrency,
                )
                if (
                    effective_backfill != config.enable_idle_backfill
                    or effective_concurrency != config.max_concurrent_tools
                )
                else config
            )
        self._ledger = UnitSpanLedger(
            self._config.stream_id, max_units=self._config.ledger_max_units
        )
        self._tools = build_duplex_memory_tools(
            memory, self._ledger, extra_tools=extra_tools, phase_getter=lambda: self._phase
        )
        self._core_tool_plugin = CoreMemoryToolPlugin(self._tools)
        self._projector = PluginToolProjector(
            memory._plugin_runtime,
            local_plugins=(self._core_tool_plugin,),
            progressive_disclosure_threshold=self._config.progressive_disclosure_threshold,
            always_expose_discovery=self._config.enable_dynamic_tool_discovery,
        )

        projected_names = [str(item["name"]) for item in self._projector.project_definitions()]
        system_tokens = (
            self._config.kv_system_prompt_tokens
            if self._config.kv_system_prompt_tokens > 0
            else estimate_token_count(build_duplex_instructions(projected_names))
        )
        self._kv_tracker = KVWindowTracker(
            max_tokens=self._config.kv_context_max_tokens,
            low_tokens=self._config.kv_context_low_tokens,
            system_prompt_tokens=system_tokens,
            policy_invoker=self._invoke_kv_paging_policy,
        )
        self._event_gate = ProactiveEventGate(
            listening_threshold=self._config.proactive_listening_threshold,
            speaking_threshold=self._config.proactive_speaking_threshold,
            cooldown_units=self._config.proactive_cooldown_units,
            max_seen_keys=self._config.proactive_max_seen_keys,
            gate_invoker=self._invoke_proactive_gate_policy,
            session_id=self._config.stream_id,
        )
        self._on_event = on_event
        self._on_error = on_error
        self._on_gate_decision = on_gate_decision

        self._phase: DuplexPhase = "idle"
        self._loop: asyncio.AbstractEventLoop | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._ingest_queue: asyncio.Queue[tuple[DuplexUnitInput, int, int, int]] | None = None
        self._ingest_worker_task: asyncio.Task[None] | None = None
        self._tool_tasks: set[asyncio.Task[None]] = set()
        self._active_cancel_events: set[threading.Event] = set()
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._active_carried_tool_calls: set[str] = set()
        self._tool_semaphore = asyncio.Semaphore(self._config.max_concurrent_tools)
        self._clock_lock = threading.Lock()
        self._seal_lock = asyncio.Lock()
        self._seal_sync_lock = threading.Lock()
        self._plugin_listener_attached = False
        self._handle_map = _EphemeralHandleMap()
        self._cached_person_aliases: tuple[str, ...] = ()
        self._aliases_dirty = True

        self._spoken_buffer: list[str] = []
        self._think_buffer: list[str] = []
        self._deferred_events: list[_PendingProactiveEvent] = []
        self._deferred_tool_calls: list[ToolCallDoneEvent] = []
        self._tool_latencies_ms: deque[float] = deque(maxlen=_MAX_LATENCY_SAMPLES)
        self._seen_contested_claims: set[str] = set()
        self._contested_epoch_watermark: int = 0
        self._seal_bg_scheduled: bool = False
        self._speech_epoch: int = 0
        self._prefix_stager = SpeculativePrefixStager(memory)
        self._page_table_entries: OrderedDict[str, str] = OrderedDict()

        self._units_sent = 0
        self._units_ingested = 0
        self._spans_sealed = 0
        self._tool_anchor_spans: dict[tuple[int, int], str] = {}
        self._spoken_turns = 0
        self._think_turns = 0
        self._tool_calls_started = 0
        self._tool_calls_completed = 0
        self._tool_calls_failed = 0
        self._proactive_events_sent = 0
        self._proactive_events_suppressed = 0
        self._proactive_events_deferred = 0
        self._proactive_events_flushed = 0
        self._kv_evictions_triggered = 0
        self._evicted_spans_paged = 0
        self._non_spoken_budget_hits = 0
        self._backfill_steps_executed = 0
        self._last_unit_index: int | None = None
        self._last_mono_ns = 0
        self._last_error: str | None = None
        self._eviction_seq = 0
        self._alert_seq = 0

    @property
    def phase(self) -> DuplexPhase:
        return self._phase

    @property
    def ledger(self) -> UnitSpanLedger:
        return self._ledger

    @property
    def tools(self) -> ToolRegistry:
        return self._tools

    async def __aenter__(self) -> DuplexMemorySession:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        await self.close()

    def _invoke_kv_paging_policy(
        self,
        scored: Sequence[tuple[int, int, float]],
        total_tokens: int,
        low_tokens: int,
    ) -> tuple[bool, tuple[int, ...] | None]:
        ok, raw, _res = self._memory._plugin_runtime.invoke_policy(
            "kv_paging",
            lambda p: p.select_evictions(  # type: ignore[attr-defined]
                scored, total_tokens=total_tokens, low_tokens=low_tokens
            ),
            tier="hot_path",
            method_name="select_evictions",
            args=(scored,),
            kwargs={"total_tokens": total_tokens, "low_tokens": low_tokens},
        )
        if not ok or not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
            return False, None
        chosen = tuple(x for x in raw if isinstance(x, int) and not isinstance(x, bool))
        return True, chosen

    def _invoke_proactive_gate_policy(
        self,
        base_kw: dict[str, object],
        ext_kw: dict[str, object],
    ) -> tuple[bool, tuple[bool, str, bool] | None]:
        def _call(policy: object) -> object:
            eval_fn = policy.evaluate  # type: ignore[attr-defined]
            try:
                return eval_fn(**ext_kw)
            except TypeError:
                return eval_fn(**base_kw)

        ok, raw, _res = self._memory._plugin_runtime.invoke_policy(
            "proactive_gate",
            _call,
            tier="hot_path",
            method_name="evaluate",
            kwargs=base_kw,
        )
        if (
            not ok
            or not isinstance(raw, tuple)
            or len(raw) != 3
            or not isinstance(raw[0], bool)
            or not isinstance(raw[1], str)
            or not isinstance(raw[2], bool)
        ):
            return False, None
        return True, (raw[0], raw[1], raw[2])

    async def start(self) -> SessionCreatedEvent:
        if self._phase != "idle":
            raise ValidationError(f"cannot start session in phase {self._phase!r}")
        self._phase = "connecting"
        try:
            raw_defs = self._projector.project_definitions()
            projected_defs = tuple(
                ToolDefinition(
                    name=str(item["name"]),
                    description=str(item.get("description") or item["name"]),
                    input_schema=(
                        {str(k): v for k, v in raw_params.items()}
                        if isinstance((raw_params := item.get("parameters")), Mapping)
                        else {"type": "object"}
                    ),
                    output_schema={"type": "object"},
                    capability_kind=CapabilityKind.CUSTOM,
                )
                for item in raw_defs
            )
            projected_names = [d.name for d in projected_defs]
            created = await self._connect_transport(projected_defs, projected_names)
        except BaseException:
            self._phase = "closed"
            raise
        self._phase = "listening"
        self._loop = asyncio.get_running_loop()
        self._memory._plugin_runtime.add_change_listener(self._on_plugin_catalog_change)
        self._plugin_listener_attached = True
        server_kv = created.metrics.get("kv_cache_length")
        if isinstance(server_kv, int) and not isinstance(server_kv, bool) and server_kv >= 0:
            self._kv_tracker.sync_server_tokens(server_kv)
        self._ingest_queue = asyncio.Queue(maxsize=_INGEST_QUEUE_MAXSIZE)
        self._ingest_worker_task = asyncio.create_task(self._ingest_worker_loop())
        self._consumer_task = asyncio.create_task(self._consume_loop())
        self._spawn_bg(self._refresh_person_aliases())
        return created

    async def _connect_transport(
        self,
        projected_defs: tuple[ToolDefinition, ...],
        projected_names: Sequence[str],
    ) -> SessionCreatedEvent:
        cfg = getattr(self._transport, "config", None)
        transport_prompt = getattr(cfg, "system_prompt", None)
        uses_default_prompt = (
            transport_prompt is None
            or transport_prompt.strip() == DEFAULT_DUPLEX_MEMORY_INSTRUCTIONS.strip()
        )
        if uses_default_prompt and _connect_accepts_system_prompt(self._transport.connect):
            dynamic_prompt = build_duplex_instructions(projected_names)
            return await self._transport.connect(  # type: ignore[call-arg]
                tools=projected_defs,
                system_prompt=dynamic_prompt,
            )
        return await self._transport.connect(tools=projected_defs)

    def _on_plugin_catalog_change(self, plugin_id: str, manifest: PluginManifest | None) -> None:
        loop = self._loop
        if loop is None or loop.is_closed() or self._phase not in {"listening", "speaking"}:
            return
        if manifest is not None and not manifest.tool_specs:
            return
        action = "removed" if manifest is None else "added"
        tool_names = (
            ", ".join(spec.name for spec in manifest.tool_specs)
            if manifest is not None
            else plugin_id
        )
        summary = f"Plugin {plugin_id} {action} ({tool_names})."
        event_id = f"tool_catalog_{plugin_id}_{action}"

        def _schedule() -> None:
            if self._phase in {"listening", "speaking"}:
                self._spawn_bg(
                    self.notify_event(
                        event_id,
                        "ToolCatalogUpdated",
                        summary,
                        salience=0.6,
                        dedup_key=None,
                        bypass_cooldown=True,
                    )
                )

        with suppress(RuntimeError):
            loop.call_soon_threadsafe(_schedule)

    def _estimate_unit_salience(self, unit: DuplexUnitInput) -> float:
        sal = 0.0
        pcm = unit.multichannel_audio_pcm_f32 or unit.audio_pcm_f32
        if pcm is not None:
            rms = _compute_audio_rms(pcm)
            if rms is not None:
                sal = max(sal, min(1.0, rms * 4.0))
        if unit.video_frames_jpeg:
            sal = max(sal, min(1.0, 0.25 + 0.1 * len(unit.video_frames_jpeg)))
        if unit.sensor_frames:
            sal = max(sal, 0.4)
        return sal

    async def _ingest_worker_loop(self) -> None:
        queue = self._ingest_queue
        if queue is None:
            return
        while True:
            unit, mono_ns, wall_ns, duration_ns = await queue.get()
            try:
                rep_frame = await asyncio.to_thread(
                    self._ingest_unit_frames, unit, mono_ns, wall_ns, duration_ns
                )
                self._units_ingested += 1
                self._maybe_schedule_seal_after_ingest(unit, rep_frame)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = _format_safe_error(exc)
            finally:
                queue.task_done()

    def _maybe_schedule_seal_after_ingest(
        self, unit: DuplexUnitInput, rep_frame: StreamFrame | None
    ) -> None:
        if self._seal_bg_scheduled:
            return
        should_seal = len(self._ledger.unsealed_units()) >= self._config.span_window_units
        cut_end: int | None = None
        if not should_seal and rep_frame is not None:
            sal = self._estimate_unit_salience(unit)
            ok_c, cut_res, _ = self._memory._plugin_runtime.invoke_policy(
                "span_cutter",
                lambda p: p.observe(rep_frame, surprise_signal=sal),  # type: ignore[attr-defined]
                tier="hot_path",
                method_name="observe",
                args=(rep_frame,),
                kwargs={"surprise_signal": sal},
            )
            if (
                ok_c
                and isinstance(cut_res, tuple)
                and len(cut_res) == 2
                and isinstance(cut_res[1], int)
            ):
                should_seal = True
                cut_end = unit.unit_index
        if should_seal:
            self._seal_bg_scheduled = True
            self._spawn_bg(self._run_bg_seal(up_to_unit=cut_end))

    async def _drain_pending_ingest(self) -> None:
        queue = self._ingest_queue
        if queue is not None:
            await queue.join()

    async def push_unit(self, unit: DuplexUnitInput) -> None:
        """Stream one unit immediately and ingest it into SenseMem off the hot send path."""
        if self._phase not in {"listening", "speaking"}:
            raise ValidationError(f"cannot push unit while session is {self._phase!r}")
        duration_ns = self._unit_duration_ns(unit)
        mono_ns, wall_ns = self._next_timestamps(unit, duration_ns)
        mc_tokens = (
            self._config.kv_audio_tokens_per_unit
            if unit.multichannel_audio_pcm_f32 is not None and unit.audio_pcm_f32 is None
            else 0
        )
        sensor_tokens = len(unit.sensor_frames) * 16
        approx_tokens = (
            (self._config.kv_audio_tokens_per_unit if unit.audio_pcm_f32 is not None else 0)
            + mc_tokens
            + sensor_tokens
            + len(unit.video_frames_jpeg) * self._config.kv_tokens_per_video_unit
        )
        record = UnitRecord(
            unit_index=unit.unit_index,
            mono_start_ns=mono_ns,
            mono_end_ns=mono_ns + duration_ns,
            wall_utc_ns=wall_ns,
            approx_kv_tokens=approx_tokens,
            has_audio=unit.audio_pcm_f32 is not None or unit.multichannel_audio_pcm_f32 is not None,
            video_frame_count=len(unit.video_frames_jpeg),
        )
        self._ledger.record_unit(record)
        self._last_unit_index = unit.unit_index

        if self._ingest_queue is not None:
            try:
                self._ingest_queue.put_nowait((unit, mono_ns, wall_ns, duration_ns))
            except asyncio.QueueFull:
                self._last_error = "ingest_queue_full"
        else:
            self._spawn_bg(
                asyncio.to_thread(self._ingest_unit_frames, unit, mono_ns, wall_ns, duration_ns)
            )
            self._units_ingested += 1

        await self._transport.send_unit(unit)
        self._units_sent += 1

        eviction = self._kv_tracker.add_unit(
            unit.unit_index, approx_tokens, salience=self._estimate_unit_salience(unit)
        )
        if eviction is not None:
            self._spawn_bg(self._handle_kv_eviction(eviction))

    async def observe_user_prefix(self, partial_text: str) -> SpeculativeProbeResult:
        """Run off-KV mid-utterance speculative L0/L1 recall before the user finishes speaking."""
        result = await asyncio.to_thread(
            self._prefix_stager.observe_prefix,
            partial_text,
            speech_epoch=self._speech_epoch,
        )
        if result.status == "ready_to_inject" and result.summaries:
            joined = "; ".join(f"{sid}: {txt}" for sid, txt in result.summaries[:3])
            await self.notify_event(
                f"spec_prefetch_{result.speech_epoch}_{len(result.staged_span_ids)}",
                "speculative_recall",
                f"Pre-fetched context: {joined}",
                salience=0.65,
                dedup_key=f"spec:{result.speech_epoch}:{','.join(result.staged_span_ids)}",
            )
        elif result.status == "pivoted_cancelled" and result.supersedes_injected:
            await self.notify_event(
                f"spec_pivot_{result.speech_epoch}",
                "speculative_supersede",
                "User changed topic mid-utterance; disregard earlier pre-fetched context.",
                salience=0.82,
                bypass_cooldown=True,
            )
        return result

    async def _run_bg_seal(self, *, up_to_unit: int | None = None) -> None:
        try:
            await self.seal_pending_span(up_to_unit=up_to_unit)
        finally:
            self._seal_bg_scheduled = False

    async def notify_event(
        self,
        event_id: str,
        kind: str,
        summary: str,
        *,
        salience: float,
        dedup_key: str | None = None,
        span_id: str | None = None,
        confidence: float | None = None,
        bypass_cooldown: bool = False,
        defer_when_speaking: bool = True,
    ) -> ProactiveEventDecision:
        """Gate and send (or defer while speaking/carrying tools) `input.standalone_event`."""
        text = format_proactive_memory_event(kind, summary, span_id=span_id, confidence=confidence)
        if self._should_redact_remote():
            if self._aliases_dirty:
                await self._refresh_person_aliases()
            text = redact_biometric_text(text, self._known_person_aliases())
        if self._active_carried_tool_calls:
            decision = ProactiveEventDecision(False, "deferred_carried_tool_call", deferred=True)
            if self._on_gate_decision is not None:
                self._on_gate_decision(event_id, kind, decision, salience)
            self._deferred_events.append(
                _PendingProactiveEvent(
                    event_id=event_id,
                    content=text,
                    kind=kind,
                    salience=salience,
                    dedup_key=dedup_key,
                    bypass_cooldown=bypass_cooldown,
                )
            )
            self._proactive_events_deferred += 1
            return decision
        decision = self._event_gate.evaluate(
            phase=self._phase,
            salience=salience,
            unit_index=self._last_unit_index,
            dedup_key=dedup_key,
            bypass_cooldown=bypass_cooldown,
            defer_when_speaking=defer_when_speaking,
        )
        if self._on_gate_decision is not None:
            self._on_gate_decision(event_id, kind, decision, salience)
        if decision.deferred:
            self._deferred_events.append(
                _PendingProactiveEvent(
                    event_id=event_id,
                    content=text,
                    kind=kind,
                    salience=salience,
                    dedup_key=dedup_key,
                    bypass_cooldown=bypass_cooldown,
                )
            )
            self._proactive_events_deferred += 1
            return decision
        if not decision.allowed:
            self._proactive_events_suppressed += 1
            return decision
        await self._send_standalone_tracked(event_id, text)
        return decision

    async def seal_pending_span(
        self,
        *,
        up_to_unit: int | None = None,
        unit_indices: Collection[int] | None = None,
        initial_surprise: float = 0.0,
    ) -> EventSpan | None:
        """Flush buffered evidence and seal unsealed units into immutable `EventSpan`(s)."""
        async with self._seal_lock:
            await self._drain_pending_ingest()
            units = self._ledger.unsealed_units(up_to_unit=up_to_unit, unit_indices=unit_indices)
            if not units:
                return None
            runs = _group_contiguous_runs(units) if unit_indices is not None else [tuple(units)]
            last_span: EventSpan | None = None
            for run in runs:
                mono_start = run[0].mono_start_ns
                mono_end = run[-1].mono_end_ns
                span = await asyncio.to_thread(
                    self._seal_span_sync, mono_start, mono_end, initial_surprise
                )
                run_indices = [unit.unit_index for unit in run]
                summary = await asyncio.to_thread(
                    self._build_span_summary, span.span_id, run_indices
                )
                self._ledger.mark_span(
                    run_indices,
                    span.span_id,
                    mono_start_ns=mono_start,
                    mono_end_ns=mono_end,
                    summary=summary,
                )
                self._spans_sealed += 1
                last_span = span
                if self._config.auto_proactive_contradictions:
                    await self._check_post_seal_alerts(span.span_id, initial_surprise)
            return last_span

    def metrics(self) -> DuplexSessionMetrics:
        return DuplexSessionMetrics(
            phase=self._phase,
            units_sent=self._units_sent,
            units_ingested=self._units_ingested,
            spans_sealed=self._spans_sealed,
            spoken_turns=self._spoken_turns,
            think_turns=self._think_turns,
            tool_calls_started=self._tool_calls_started,
            tool_calls_completed=self._tool_calls_completed,
            tool_calls_failed=self._tool_calls_failed,
            p95_tool_latency_ms=_percentile_95(self._tool_latencies_ms),
            proactive_events_sent=self._proactive_events_sent,
            proactive_events_suppressed=self._proactive_events_suppressed,
            proactive_events_deferred=self._proactive_events_deferred,
            proactive_events_flushed=self._proactive_events_flushed,
            kv_evictions_triggered=self._kv_evictions_triggered,
            evicted_spans_paged=self._evicted_spans_paged,
            estimated_kv_tokens=self._kv_tracker.estimated_tokens,
            non_spoken_budget_hits=self._non_spoken_budget_hits,
            backfill_steps_executed=self._backfill_steps_executed,
            last_unit_index=self._last_unit_index,
            last_error=self._last_error,
        )

    async def close(self) -> None:
        if self._phase == "closed":
            return
        self._phase = "closing"
        if self._plugin_listener_attached:
            self._memory._plugin_runtime.remove_change_listener(self._on_plugin_catalog_change)
            self._plugin_listener_attached = False
        for ev in tuple(self._active_cancel_events):
            ev.set()
        consumer = self._consumer_task
        self._consumer_task = None
        if consumer is not None:
            consumer.cancel()
            with suppress(asyncio.CancelledError):
                await consumer
        ingest_worker = self._ingest_worker_task
        self._ingest_worker_task = None
        if ingest_worker is not None:
            if self._ingest_queue is not None:
                with suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(self._ingest_queue.join(), timeout=2.0)
            ingest_worker.cancel()
            with suppress(asyncio.CancelledError):
                await ingest_worker
        self._ingest_queue = None
        for task in (*self._tool_tasks, *self._bg_tasks):
            task.cancel()
        pending = (*self._tool_tasks, *self._bg_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            self._tool_tasks.clear()
            self._bg_tasks.clear()
        self._active_carried_tool_calls.clear()
        with suppress(Exception):
            await self.seal_pending_span()
        with suppress(Exception):
            await self._transport.close()
        self._phase = "closed"

    def _spawn_bg(self, coro: Awaitable[object]) -> None:
        async def _runner() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = _format_safe_error(exc)
                if self._on_error is not None:
                    err_result = self._on_error(exc)
                    if err_result is not None:
                        await err_result

        task = asyncio.create_task(_runner())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _send_standalone_tracked(
        self,
        event_id: str,
        content: str,
        *,
        kind: str = "event",
        salience: float = 0.0,
        dedup_key: str | None = None,
        bypass_cooldown: bool = False,
    ) -> bool:
        if self._active_carried_tool_calls:
            self._deferred_events.append(
                _PendingProactiveEvent(
                    event_id=event_id,
                    content=content,
                    kind=kind,
                    salience=salience,
                    dedup_key=dedup_key,
                    bypass_cooldown=bypass_cooldown,
                )
            )
            self._proactive_events_deferred += 1
            return False
        self._kv_tracker.add_text_tokens(content)
        try:
            await self._transport.send_standalone_event(event_id, content)
        except SenseMemError:
            return False
        self._proactive_events_sent += 1
        return True

    async def _flush_deferred_events(self) -> None:
        if (
            self._phase != "listening"
            or self._active_carried_tool_calls
            or not self._deferred_events
        ):
            return
        queued = list(self._deferred_events)
        self._deferred_events.clear()
        still_deferred: list[_PendingProactiveEvent] = []
        for idx, item in enumerate(queued):
            if self._phase != "listening" or self._active_carried_tool_calls:
                still_deferred.extend(queued[idx:])
                break
            if not self._event_gate.can_flush_now(
                self._last_unit_index, bypass_cooldown=item.bypass_cooldown
            ):
                still_deferred.append(item)
                continue
            sent = await self._send_standalone_tracked(
                item.event_id,
                item.content,
                kind=item.kind,
                salience=item.salience,
                dedup_key=item.dedup_key,
                bypass_cooldown=item.bypass_cooldown,
            )
            if sent:
                self._event_gate.mark_sent(self._last_unit_index)
                self._proactive_events_flushed += 1
        if still_deferred:
            self._deferred_events = still_deferred + self._deferred_events

    def _unit_duration_ns(self, unit: DuplexUnitInput) -> int:
        if unit.audio_pcm_f32 is not None and len(unit.audio_pcm_f32) >= 4:
            sample_count = len(unit.audio_pcm_f32) // 4
            return max(1, (sample_count * _UNIT_DURATION_NS) // self._config.sample_rate)
        return _UNIT_DURATION_NS

    def _next_timestamps(self, unit: DuplexUnitInput, duration_ns: int) -> tuple[int, int]:
        with self._clock_lock:
            if unit.mono_ns is not None:
                mono_ns = max(unit.mono_ns, self._last_mono_ns + 1)
            else:
                mono_ns = max(time.monotonic_ns(), self._last_mono_ns + duration_ns)
            self._last_mono_ns = mono_ns + duration_ns
        wall_ns = unit.wall_utc_ns if unit.wall_utc_ns is not None else time.time_ns()
        return mono_ns, wall_ns

    def _ingest_unit_frames(
        self, unit: DuplexUnitInput, mono_ns: int, wall_ns: int, duration_ns: int
    ) -> StreamFrame | None:
        rep_frame: StreamFrame | None = None
        if unit.audio_pcm_f32 is not None:
            meta: dict[str, object] = {
                "encoding": "f32le",
                "unit_index": unit.unit_index,
                "sample_rate_hz": self._config.sample_rate,
            }
            rms = _compute_audio_rms(unit.audio_pcm_f32)
            if rms is not None:
                meta["audio_rms"] = rms
            audio_frame = StreamFrame(
                stream_id=self._config.stream_id,
                channel_id=_AUDIO_CHANNEL_ID,
                mono_ns=mono_ns,
                mono_end_ns=mono_ns + duration_ns,
                wall_utc_ns=wall_ns,
                media_type="audio/pcm",
                payload=unit.audio_pcm_f32,
                sample_count=len(unit.audio_pcm_f32) // 4,
                axis_count=1,
                sample_rate_hz=float(self._config.sample_rate),
                metadata=meta,
            )
            self._memory.ingest_frame(audio_frame, auto_seal=False)
            rep_frame = audio_frame
        if unit.multichannel_audio_pcm_f32 is not None and unit.audio_channels >= 2:
            arr_meta: dict[str, object] = {
                "encoding": "f32le",
                "unit_index": unit.unit_index,
                "audio_channels": unit.audio_channels,
                "head_yaw_deg": float(unit.head_yaw_deg),
                "sample_rate_hz": self._config.sample_rate,
            }
            if unit.mic_geometry is not None:
                arr_meta["mic_geometry"] = (
                    dict(unit.mic_geometry)
                    if isinstance(unit.mic_geometry, Mapping)
                    else dict(unit.mic_geometry.to_metadata())
                )
            n_frames = len(unit.multichannel_audio_pcm_f32) // (4 * unit.audio_channels)
            mc_frame = StreamFrame(
                stream_id=self._config.stream_id,
                channel_id=_MIC_ARRAY_CHANNEL_ID,
                mono_ns=mono_ns,
                mono_end_ns=mono_ns + duration_ns,
                wall_utc_ns=wall_ns,
                media_type="audio/pcm",
                payload=unit.multichannel_audio_pcm_f32,
                sample_count=n_frames,
                axis_count=unit.audio_channels,
                sample_rate_hz=float(self._config.sample_rate),
                metadata=arr_meta,
            )
            self._memory.ingest_frame(mc_frame, auto_seal=False)
            if rep_frame is None:
                rep_frame = mc_frame
        frame_count = len(unit.video_frames_jpeg)
        if frame_count:
            step_ns = max(1, duration_ns // frame_count)
            for frame_idx, jpeg_bytes in enumerate(unit.video_frames_jpeg):
                offset_ns = frame_idx * step_ns
                vid_frame = StreamFrame(
                    stream_id=self._config.stream_id,
                    channel_id=_VIDEO_CHANNEL_ID,
                    mono_ns=mono_ns + offset_ns,
                    mono_end_ns=mono_ns + offset_ns + step_ns,
                    wall_utc_ns=wall_ns + offset_ns,
                    media_type="image/jpeg",
                    payload=jpeg_bytes,
                    metadata={"unit_index": unit.unit_index, "frame_idx": frame_idx},
                )
                self._memory.ingest_frame(vid_frame, auto_seal=False)
                rep_frame = vid_frame
        for sensor_frame in unit.sensor_frames:
            self._memory.ingest_frame(sensor_frame, auto_seal=False)
        return rep_frame

    def _seal_span_sync(
        self, mono_start_ns: int, mono_end_ns: int, initial_surprise: float
    ) -> EventSpan:
        with self._seal_sync_lock:
            self._memory.flush_evidence(self._config.stream_id)
            return self._memory.seal_evidence_span(
                self._config.stream_id,
                mono_start_ns,
                mono_end_ns,
                initial_surprise=initial_surprise,
                run_plugins=self._config.run_seal_plugins,
            )

    def _build_span_summary(self, span_id: str, unit_indices: Sequence[int]) -> str:
        parts: list[str] = []
        unit_notes = self._ledger.notes_for_units(unit_indices)
        parts.extend(unit_notes[:2])
        with suppress(SenseMemError):
            for claim in self._memory.query_claims(span_id=span_id, status="active"):
                snippet = f"{claim.predicate}={claim.object_value}"
                if snippet not in parts:
                    parts.append(snippet)
                if len(parts) >= 3:
                    break
        if parts:
            return _truncate("; ".join(parts))
        if unit_indices:
            return f"units {min(unit_indices)}..{max(unit_indices)}"
        return span_id

    async def _check_post_seal_alerts(self, span_id: str, surprise: float) -> None:
        contested = await asyncio.to_thread(self._new_contested_claims)
        if contested:
            self._alert_seq += 1
            text = format_contradiction_event(
                tuple(c.claim_id for c in contested),
                f"Detected {len(contested)} contested claim(s); review and call sensemem_correct_claim.",
                span_id=span_id,
                confidence=max(c.confidence for c in contested),
            )
            await self._deliver_or_defer_alert(
                f"contradiction_{self._alert_seq}",
                "contradiction",
                text,
                salience=0.88,
                dedup_key=f"contested:{span_id}",
            )
            return
        if surprise >= _SURPRISE_ALERT_THRESHOLD:
            self._alert_seq += 1
            text = format_proactive_memory_event(
                "surprise",
                f"High visual/audio change score {surprise:.2f} recorded.",
                span_id=span_id,
                confidence=min(1.0, surprise),
            )
            await self._deliver_or_defer_alert(
                f"surprise_{self._alert_seq}",
                "surprise",
                text,
                salience=min(1.0, surprise),
                dedup_key=f"surprise:{span_id}",
            )

    def _new_contested_claims(self) -> tuple[ClaimView, ...]:
        fresh: list[ClaimView] = []
        max_epoch = self._contested_epoch_watermark
        with suppress(SenseMemError):
            for claim in self._memory.query_claims(
                status="contested", since_epoch=self._contested_epoch_watermark
            ):
                if claim.epoch > max_epoch:
                    max_epoch = claim.epoch
                if claim.claim_id not in self._seen_contested_claims:
                    self._seen_contested_claims.add(claim.claim_id)
                    fresh.append(claim)
        self._contested_epoch_watermark = max_epoch
        return tuple(fresh)

    async def _deliver_or_defer_alert(
        self,
        event_id: str,
        kind: str,
        formatted_text: str,
        *,
        salience: float,
        dedup_key: str,
    ) -> None:
        if self._should_redact_remote():
            if self._aliases_dirty:
                await self._refresh_person_aliases()
            formatted_text = redact_biometric_text(formatted_text, self._known_person_aliases())
        if self._active_carried_tool_calls:
            decision = ProactiveEventDecision(False, "deferred_carried_tool_call", deferred=True)
            if self._on_gate_decision is not None:
                self._on_gate_decision(event_id, kind, decision, salience)
            self._deferred_events.append(
                _PendingProactiveEvent(event_id, formatted_text, kind, salience, dedup_key)
            )
            self._proactive_events_deferred += 1
            return
        decision = self._event_gate.evaluate(
            phase=self._phase,
            salience=salience,
            unit_index=self._last_unit_index,
            dedup_key=dedup_key,
            defer_when_speaking=True,
        )
        if self._on_gate_decision is not None:
            self._on_gate_decision(event_id, kind, decision, salience)
        if decision.deferred:
            self._deferred_events.append(
                _PendingProactiveEvent(event_id, formatted_text, kind, salience, dedup_key)
            )
            self._proactive_events_deferred += 1
            return
        if decision.allowed:
            await self._send_standalone_tracked(
                event_id,
                formatted_text,
                kind=kind,
                salience=salience,
                dedup_key=dedup_key,
            )
        else:
            self._proactive_events_suppressed += 1

    def _record_assistant_text(self, channel_id: str, text: str) -> None:
        if not self._config.record_assistant_channels or not text.strip():
            return
        with self._clock_lock:
            mono_ns = max(time.monotonic_ns(), self._last_mono_ns + 1)
            self._last_mono_ns = mono_ns
        self._memory.ingest_frame(
            StreamFrame(
                stream_id=self._config.stream_id,
                channel_id=channel_id,
                mono_ns=mono_ns,
                wall_utc_ns=time.time_ns(),
                media_type="text/plain",
                payload=text.encode("utf-8"),
                metadata={
                    "unit_index": self._last_unit_index if self._last_unit_index is not None else -1
                },
            ),
            auto_seal=False,
        )

    def _step_idle_backfill_sync(self) -> int:
        steps = 0
        with suppress(SenseMemError):
            report = self._memory.step_backfill(max_steps=1, respect_budget=True)
            steps = report.executed
        if self._config.retention_budget_bytes is not None:
            with suppress(SenseMemError):
                self._memory.apply_evidence_retention(self._config.retention_budget_bytes)
        return steps

    async def _run_idle_backfill(self) -> None:
        if not self._config.enable_idle_backfill or self._tool_tasks:
            return
        steps = await asyncio.to_thread(self._step_idle_backfill_sync)
        self._backfill_steps_executed += steps
        if steps > 0 and self._config.auto_proactive_contradictions:
            spans = self._ledger.list_spans()
            span_id = spans[-1].span_id if spans else self._config.stream_id
            await self._check_post_seal_alerts(span_id, 0.0)

    def _fetch_person_aliases_sync(self) -> tuple[str, ...]:
        aliases: list[str] = []
        with suppress(SenseMemError):
            for claim in self._memory.query_claims(kind="entity_label", status="active"):
                val = claim.object_value
                if isinstance(val, Mapping) and isinstance(val.get("name"), str):
                    aliases.append(val["name"])
                elif isinstance(val, str) and val.strip():
                    aliases.append(val.strip())
        return tuple(dict.fromkeys(aliases))

    async def _refresh_person_aliases(self) -> None:
        self._aliases_dirty = False
        self._cached_person_aliases = await asyncio.to_thread(self._fetch_person_aliases_sync)

    def _known_person_aliases(self) -> tuple[str, ...]:
        return self._cached_person_aliases

    def _update_page_table(self, span_ids: Sequence[str]) -> None:
        for sid in span_ids:
            brief = self._ledger.summarize_span(sid)
            self._page_table_entries[sid] = brief
            self._page_table_entries.move_to_end(sid)
            if brief.strip():
                self._memory._unified_recall.record_l0_entry(sid, brief, score_hint=0.9)
        while len(self._page_table_entries) > 8:
            self._page_table_entries.popitem(last=False)

    async def _handle_kv_eviction(self, eviction: KVEvictionEvent) -> None:
        self._kv_evictions_triggered += 1
        await self.seal_pending_span(unit_indices=eviction.evicted_units)
        span_ids = self._ledger.mark_evicted(eviction.evicted_units)
        self._evicted_spans_paged += len(span_ids)
        if not self._config.enable_kv_paging_digest:
            return
        self._update_page_table(span_ids)
        digest = format_kv_eviction_digest(
            eviction.evicted_unit_start,
            eviction.evicted_unit_end,
            tuple(self._page_table_entries.items()),
        )
        if self._should_redact_remote():
            if self._aliases_dirty:
                await self._refresh_person_aliases()
            digest = redact_biometric_text(digest, self._known_person_aliases())
        self._eviction_seq += 1
        event_id = f"kv_pageout_{self._eviction_seq}"
        if self._active_carried_tool_calls:
            decision = ProactiveEventDecision(False, "deferred_carried_tool_call", deferred=True)
            self._deferred_events.append(
                _PendingProactiveEvent(
                    event_id, digest, "kv_pageout", 0.75, event_id, bypass_cooldown=True
                )
            )
            self._proactive_events_deferred += 1
            if self._on_gate_decision is not None:
                self._on_gate_decision(event_id, "kv_pageout", decision, 0.75)
            return
        decision = self._event_gate.evaluate(
            phase=self._phase,
            salience=0.75,
            unit_index=self._last_unit_index,
            dedup_key=event_id,
            bypass_cooldown=True,
            defer_when_speaking=self._config.kv_defer_while_speaking,
        )
        if decision.deferred:
            self._deferred_events.append(
                _PendingProactiveEvent(
                    event_id, digest, "kv_pageout", 0.75, event_id, bypass_cooldown=True
                )
            )
            self._proactive_events_deferred += 1
        elif decision.allowed:
            await self._send_standalone_tracked(
                event_id,
                digest,
                kind="kv_pageout",
                salience=0.75,
                dedup_key=event_id,
                bypass_cooldown=True,
            )
        else:
            self._proactive_events_suppressed += 1
        if self._on_gate_decision is not None:
            self._on_gate_decision(event_id, "kv_pageout", decision, 0.75)

    def _record_session_closed(self, event: SessionClosedEvent) -> None:
        self._active_carried_tool_calls.clear()
        if event.reason not in {None, "", "client_closed"}:
            detail = event.diagnostic or event.message or event.error or ""
            self._last_error = f"session.closed ({event.reason}): {detail}".rstrip(": ")
        if self._phase not in {"closing", "closed"}:
            self._phase = "closed"

    async def _consume_loop(self) -> None:
        try:
            async for event in self._transport.events():
                await self._dispatch_event(event)
                if self._on_event is not None:
                    callback_result = self._on_event(event)
                    if callback_result is not None:
                        await callback_result
                if isinstance(event, SessionClosedEvent):
                    self._record_session_closed(event)
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._last_error = _format_safe_error(exc)
            if self._phase not in {"closing", "closed"}:
                self._phase = "closed"
            if self._on_error is not None:
                err_result = self._on_error(exc)
                if err_result is not None:
                    await err_result

    async def _dispatch_event(self, event: DuplexServerEvent) -> None:
        if isinstance(event, SpokenDeltaEvent):
            self._handle_spoken_delta(event)
            return
        if isinstance(event, SpokenEndEvent):
            self._handle_spoken_end(event)
            return
        if isinstance(event, ThinkBeginEvent | ThinkDeltaEvent | ThinkEndEvent):
            self._handle_think_event(event)
            return
        if isinstance(event, UnitMetricsEvent):
            self._handle_unit_metrics(event)
            return
        if isinstance(event, NonSpokenEndEvent):
            if event.reason == "budget_reached":
                self._non_spoken_budget_hits += 1
            return
        if isinstance(event, ToolCallBeginEvent | ToolCallDoneEvent):
            self._handle_tool_event(event)

    def _handle_unit_metrics(self, event: UnitMetricsEvent) -> None:
        if event.kv_cache_length is None or event.kv_cache_length < 0:
            return
        eviction = self._kv_tracker.sync_server_tokens(
            event.kv_cache_length, unit_index=event.unit_index
        )
        if eviction is not None:
            self._spawn_bg(self._handle_kv_eviction(eviction))

    def _handle_tool_event(self, event: ToolCallBeginEvent | ToolCallDoneEvent) -> None:
        if isinstance(event, ToolCallBeginEvent):
            self._tool_calls_started += 1
            if event.tool_call_id:
                self._active_carried_tool_calls.add(event.tool_call_id)
            return
        self._active_carried_tool_calls.discard(event.tool_call_id)
        self._spawn_tool_task(event)
        if (
            not self._active_carried_tool_calls
            and self._phase == "listening"
            and self._deferred_events
        ):
            self._spawn_bg(self._flush_deferred_events())

    def _handle_spoken_delta(self, event: SpokenDeltaEvent) -> None:
        if self._phase == "listening":
            self._phase = "speaking"
        if not event.text:
            return
        self._spoken_buffer.append(event.text)
        eviction = self._kv_tracker.add_text_tokens(event.text)
        if eviction is not None:
            self._spawn_bg(self._handle_kv_eviction(eviction))

    def _handle_spoken_end(self, event: SpokenEndEvent) -> None:
        reason = event.reason.strip().lower()
        if reason == "listen":
            if self._phase == "speaking":
                self._phase = "listening"
            return
        if reason in {"slot_eos", "slot_end"}:
            self._phase = "speaking"
            return
        self._spoken_turns += 1
        self._speech_epoch += 1
        self._prefix_stager.reset_epoch()
        text = event.full_text or "".join(self._spoken_buffer)
        self._spoken_buffer.clear()
        if self._phase == "speaking":
            self._phase = "listening"
        if text:
            if self._last_unit_index is not None:
                self._ledger.record_spoken_note(self._last_unit_index, text)
            self._spawn_bg(
                asyncio.to_thread(self._record_assistant_text, _ASSISTANT_SPOKEN_CHANNEL_ID, text)
            )
        self._spawn_bg(self._on_turn_end_listening())

    async def _on_turn_end_listening(self) -> None:
        await self._flush_deferred_events()
        await self._flush_deferred_tools()
        await self._run_idle_backfill()

    def _handle_think_event(self, event: ThinkBeginEvent | ThinkDeltaEvent | ThinkEndEvent) -> None:
        if isinstance(event, ThinkBeginEvent):
            self._think_buffer.clear()
            return
        if isinstance(event, ThinkDeltaEvent):
            if event.text:
                self._think_buffer.append(event.text)
                eviction = self._kv_tracker.add_text_tokens(event.text)
                if eviction is not None:
                    self._spawn_bg(self._handle_kv_eviction(eviction))
            return
        self._think_turns += 1
        text = event.full_text or "".join(self._think_buffer)
        self._think_buffer.clear()
        if text:
            self._spawn_bg(
                asyncio.to_thread(self._record_assistant_text, _ASSISTANT_THINK_CHANNEL_ID, text)
            )

    def _spawn_tool_task(
        self, event: ToolCallDoneEvent, *, bypass_phase_gate: bool = False
    ) -> None:
        task = asyncio.create_task(
            self._execute_tool_async(event, bypass_phase_gate=bypass_phase_gate)
        )
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _flush_deferred_tools(self) -> None:
        if self._phase != "listening" or not self._deferred_tool_calls:
            return
        queued = list(self._deferred_tool_calls)
        self._deferred_tool_calls.clear()
        for event in queued:
            self._spawn_tool_task(event, bypass_phase_gate=True)

    def _should_defer_tool(self, tool_name: str, arguments: Mapping[str, object]) -> bool:
        if self._phase != "speaking":
            return False
        effective_name = tool_name
        if tool_name == INVOKE_PLUGIN_NAME:
            raw_target = arguments.get("tool_name")
            if isinstance(raw_target, str) and raw_target.strip():
                effective_name = raw_target.strip()
        binding = self._projector.resolve_binding(effective_name)
        if binding is None:
            return False
        if "speaking" not in binding.spec.allowed_phases:
            return True
        if self._config.defer_mutating_while_speaking and binding.spec.mutates_state:
            return True
        return binding.spec.latency_sla_ms > self._config.speaking_tool_latency_budget_ms

    def _resolve_unit_window(self, unit_start: object, unit_end: object) -> tuple[int, int] | None:
        active = self._ledger.active_unit()
        if active is None:
            return None
        start_idx = (
            int(unit_start)
            if isinstance(unit_start, int) and not isinstance(unit_start, bool)
            else max(0, active.unit_index - 1)
        )
        end_idx = (
            int(unit_end)
            if isinstance(unit_end, int) and not isinstance(unit_end, bool)
            else active.unit_index
        )
        if end_idx < start_idx:
            start_idx, end_idx = end_idx, start_idx
        records = self._ledger.window(start_unit=start_idx, end_unit=end_idx, limit=64)
        if not records:
            return None
        return records[0].mono_start_ns, records[-1].mono_end_ns

    def _load_slices_for_units(self, unit_start: object, unit_end: object) -> Mapping[str, object]:
        window = self._resolve_unit_window(unit_start, unit_end)
        if window is None:
            return {}
        return self._memory.load_evidence_window(self._config.stream_id, window[0], window[1])

    def _ensure_evidence_span_for_units(
        self, unit_start: object = None, unit_end: object = None
    ) -> str | None:
        active = self._ledger.active_unit()
        if active is None:
            return None
        start_idx = (
            int(unit_start)
            if isinstance(unit_start, int) and not isinstance(unit_start, bool)
            else max(0, active.unit_index - 1)
        )
        end_idx = (
            int(unit_end)
            if isinstance(unit_end, int) and not isinstance(unit_end, bool)
            else active.unit_index
        )
        if end_idx < start_idx:
            start_idx, end_idx = end_idx, start_idx
        records = self._ledger.window(start_unit=start_idx, end_unit=end_idx, limit=64)
        if not records:
            return None
        window = (records[0].mono_start_ns, records[-1].mono_end_ns)
        with self._seal_sync_lock:
            existing = self._tool_anchor_spans.get(window)
            if existing is not None:
                return existing
            self._memory.flush_evidence(self._config.stream_id)
            span = self._memory.seal_evidence_span(
                self._config.stream_id,
                window[0],
                window[1],
                run_plugins=False,
            )
            self._tool_anchor_spans[window] = span.span_id
            unit_indices = [rec.unit_index for rec in records]
            self._ledger.mark_span(
                unit_indices,
                span.span_id,
                mono_start_ns=window[0],
                mono_end_ns=window[1],
            )
            self._spans_sealed += 1
            return span.span_id

    def _effective_tool_name(self, tool_name: str, args: Mapping[str, object]) -> str:
        if tool_name == INVOKE_PLUGIN_NAME:
            raw_target = args.get("tool_name")
            if isinstance(raw_target, str) and raw_target.strip():
                return raw_target.strip()
        return tool_name

    def _translate_inbound_tool_args(
        self, tool_name: str, spec: ToolSpec | None, args: dict[str, object]
    ) -> dict[str, object]:
        if spec is None or spec.ephemeral_handles != "bidirectional":
            return args
        if tool_name == INVOKE_PLUGIN_NAME:
            nested = args.get("arguments")
            if isinstance(nested, Mapping):
                return {**args, "arguments": self._handle_map.translate_inbound_args(nested)}
            return args
        return self._handle_map.translate_inbound_args(args)

    async def _format_outbound_tool_payload(
        self, spec: ToolSpec | None, payload: dict[str, object]
    ) -> dict[str, object]:
        if not self._should_redact_remote():
            return payload
        if spec is not None and spec.ephemeral_handles in {"outbound", "bidirectional"}:
            return self._handle_map.translate_outbound_mapping(payload)
        if self._aliases_dirty:
            await self._refresh_person_aliases()
        return redact_biometric_mapping(payload, self._known_person_aliases())

    async def _execute_tool_async(
        self, event: ToolCallDoneEvent, *, bypass_phase_gate: bool = False
    ) -> None:
        t0 = time.monotonic()
        if event.error_code is not None or event.error_message is not None:
            self._tool_calls_failed += 1
            await self._send_tool_error(
                event.tool_call_id,
                event.error_code or "parse_error",
                event.error_message or "tool call parse failed",
            )
            return
        try:
            parsed: object = json.loads(event.arguments_raw or "{}")
        except json.JSONDecodeError:
            self._tool_calls_failed += 1
            await self._send_tool_error(event.tool_call_id, "invalid_arguments", "invalid JSON")
            return
        if not isinstance(parsed, Mapping):
            self._tool_calls_failed += 1
            await self._send_tool_error(
                event.tool_call_id, "invalid_arguments", "tool arguments must be an object"
            )
            return
        args = {str(key): value for key, value in parsed.items()}
        if not bypass_phase_gate and self._should_defer_tool(event.name, args):
            # Queue without sending a premature fake result so each tool_call_id gets one answer.
            self._deferred_tool_calls.append(event)
            return
        effective_name = self._effective_tool_name(event.name, args)
        binding = self._projector.resolve_binding(effective_name)
        spec = binding.spec if binding is not None else None
        if self._should_redact_remote():
            args = self._translate_inbound_tool_args(event.name, spec, args)
        caller_id = binding.plugin_id if binding is not None else CoreMemoryToolPlugin.PLUGIN_ID
        async with self._tool_semaphore:
            self._kv_tracker.add_text_tokens(event.arguments_raw)
            tool_phase: ToolPhase = "speaking" if self._phase == "speaking" else "listening"
            cancel_event = threading.Event()
            self._active_cancel_events.add(cancel_event)
            context = AgentToolContext(
                memory=AgentToolMemoryView(self._memory, caller_plugin_id=caller_id),
                stream_id=self._config.stream_id,
                active_unit_index=self._last_unit_index,
                span_lookup=self._ledger.get_span_meta,
                phase=tool_phase,
                metadata={
                    "load_slices": self._load_slices_for_units,
                    "unit_window_ns": self._resolve_unit_window,
                    "ensure_evidence_span": self._ensure_evidence_span_for_units,
                },
                cancel_event=cancel_event,
            )
            try:
                ok, payload = await asyncio.wait_for(
                    asyncio.to_thread(self._projector.execute_tool, event.name, args, context),
                    timeout=self._config.tool_timeout_s,
                )
            except TimeoutError:
                cancel_event.set()
                self._tool_calls_failed += 1
                await self._send_tool_error(
                    event.tool_call_id, "execution_failed", "tool timed out"
                )
                return
            except Exception as exc:
                self._tool_calls_failed += 1
                self._last_error = _format_safe_error(exc)
                await self._send_tool_error(
                    event.tool_call_id, "execution_failed", "tool execution failed"
                )
                return
            finally:
                self._active_cancel_events.discard(cancel_event)
            self._tool_latencies_ms.append((time.monotonic() - t0) * 1000.0)
            if ok:
                self._handle_tool_success(spec)
            else:
                self._tool_calls_failed += 1
            wire_payload = await self._format_outbound_tool_payload(spec, payload)
            content = json.dumps(wire_payload, ensure_ascii=False, allow_nan=False)
            eviction = self._kv_tracker.add_text_tokens(content)
            if eviction is not None:
                self._spawn_bg(self._handle_kv_eviction(eviction))
            with suppress(SenseMemError):
                await self._transport.send_tool_result(event.tool_call_id, content)

    def _handle_tool_success(self, spec: ToolSpec | None) -> None:
        self._tool_calls_completed += 1
        if spec is not None and spec.mutates_state:
            if self._last_unit_index is not None:
                self._kv_tracker.boost_unit_salience(self._last_unit_index, 0.8)
            self._aliases_dirty = True
            self._spawn_bg(self._refresh_person_aliases())

    def _should_redact_remote(self) -> bool:
        settings = getattr(self._memory, "_settings", None)
        redact_enabled = getattr(settings, "redact_biometrics_for_remote", False) is True
        return redact_enabled and is_remote_plugin(self._transport)

    async def _send_tool_error(self, tool_call_id: str, code: str, message: str) -> None:
        payload = json.dumps({"status": "error", "code": code, "message": message})
        with suppress(SenseMemError):
            await self._transport.send_tool_result(tool_call_id, payload)
