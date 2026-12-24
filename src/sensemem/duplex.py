"""Full-duplex omni-modal SenseMem session runtime for MiniCPM-o-5.5 (`fc_duplex`)."""

from __future__ import annotations

import asyncio
import bisect
import json
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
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
    AssociativeQuery,
    ClaimDraft,
    ClaimView,
    EventSpan,
    KVPagingPolicy,
    PluginManifest,
    ProactiveGatePolicy,
    StreamFrame,
    ToolPhase,
    ToolSpec,
)
from sensemem.prompts.duplex import (
    DEFAULT_DUPLEX_MEMORY_INSTRUCTIONS,
    format_contradiction_event,
    format_kv_eviction_digest,
    format_proactive_memory_event,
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


@dataclass(frozen=True, slots=True)
class ProactiveEventDecision:
    """Result of evaluating one asynchronous notification against `ProactiveEventGate`."""

    allowed: bool
    reason: str
    deferred: bool = False


@dataclass(frozen=True, slots=True)
class _PendingProactiveEvent:
    event_id: str
    content: str
    kind: str
    salience: float
    dedup_key: str | None


@dataclass(frozen=True, slots=True)
class DuplexSessionConfig:
    """Configuration for a `DuplexMemorySession`."""

    stream_id: str = "duplex-live"
    sample_rate: int = 16_000
    span_window_units: int = 5
    max_concurrent_tools: int = 4
    tool_timeout_s: float = 15.0
    run_seal_plugins: bool = True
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
    defer_mutating_while_speaking: bool = False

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
        self._order: list[int] = []
        self._unit_notes: dict[int, list[str]] = {}
        self._spoken_notes: dict[int, list[str]] = {}
        self._spans: dict[str, SpanMeta] = {}

    @property
    def stream_id(self) -> str:
        return self._stream_id

    def record_unit(self, record: UnitRecord) -> None:
        with self._lock:
            if record.unit_index not in self._records:
                bisect.insort(self._order, record.unit_index)
            self._records[record.unit_index] = record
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

    def unsealed_units(self, *, up_to_unit: int | None = None) -> tuple[UnitRecord, ...]:
        with self._lock:
            return tuple(
                self._records[idx]
                for idx in self._order
                if self._records[idx].span_id is None and (up_to_unit is None or idx <= up_to_unit)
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
            unit_start = min(members) if members else 0
            unit_end = max(members) if members else 0
            resolved_summary = _truncate(summary) if summary else f"units {unit_start}..{unit_end}"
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
                if sid in seen:
                    self._spans[sid] = replace(meta, evicted=True)
                    continue
                # Only evict a span when its recorded member units are actually evicted
                # (avoids corrupting spans under non-contiguous salience-aware eviction).
                member_recs = [
                    self._records[idx] for idx in self._order if self._records[idx].span_id == sid
                ]
                if member_recs:
                    if all(rec.evicted or rec.unit_index in evicted_set for rec in member_recs):
                        self._spans[sid] = replace(meta, evicted=True)
                        seen.add(sid)
                        span_ids.append(sid)
                elif evicted_set and set(range(meta.unit_start, meta.unit_end + 1)) <= evicted_set:
                    self._spans[sid] = replace(meta, evicted=True)
                    seen.add(sid)
                    span_ids.append(sid)
            return tuple(span_ids)

    def summarize_span(self, span_id: str) -> str:
        with self._lock:
            meta = self._spans.get(span_id)
            return meta.summary if meta is not None else ""

    def _prune_units_locked(self) -> None:
        excess = len(self._order) - self._max_units
        if excess <= 0:
            return
        dropped = self._order[:excess]
        del self._order[:excess]
        for oldest in dropped:
            self._records.pop(oldest, None)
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
    ) -> None:
        self._max_tokens = positive_int(max_tokens, "max_tokens")
        if not 0 < low_tokens < max_tokens:
            raise ValidationError("low_tokens must satisfy 0 < low_tokens < max_tokens")
        self._low_tokens = low_tokens
        self._paging_policy = paging_policy
        self._lock = threading.Lock()
        self._active_units: deque[tuple[int, int]] = deque()
        self._unit_salience: dict[int, float] = {}
        self._system_tokens = non_negative_int(system_prompt_tokens, "system_prompt_tokens")
        self._total_tokens = self._system_tokens

    @property
    def estimated_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    def update_unit_salience(self, unit_index: int, salience: float) -> None:
        """Record or raise the causal salience pin for an active unit."""
        clean = max(0.0, min(1.0, float(salience)))
        with self._lock:
            self._unit_salience[unit_index] = max(self._unit_salience.get(unit_index, 0.0), clean)

    def sync_server_tokens(self, server_kv_length: int) -> KVEvictionEvent | None:
        """Align the estimated KV counter with authoritative server `kv_cache_length`."""
        target = non_negative_int(server_kv_length, "server_kv_length")
        with self._lock:
            self._total_tokens = target
            if target <= self._max_tokens or not self._active_units:
                return None
            return self._evict_if_needed_locked()

    def add_unit(
        self, unit_index: int, approx_tokens: int, *, salience: float = 0.0
    ) -> KVEvictionEvent | None:
        tokens = non_negative_int(approx_tokens, "approx_tokens")
        with self._lock:
            self._active_units.append((unit_index, tokens))
            self._unit_salience[unit_index] = max(0.0, min(1.0, float(salience)))
            self._total_tokens += tokens
            return self._evict_if_needed_locked()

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

    def _evict_if_needed_locked(self) -> KVEvictionEvent | None:
        if self._total_tokens <= self._max_tokens or not self._active_units:
            return None
        before = self._total_tokens
        evicted: list[int] = []
        if self._paging_policy is not None:
            scored = [
                (uid, tok, self._unit_salience.get(uid, 0.0)) for uid, tok in self._active_units
            ]
            chosen = set(
                self._paging_policy.select_evictions(
                    scored, total_tokens=self._total_tokens, low_tokens=self._low_tokens
                )
            )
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
        listening_threshold: float = 0.45,
        speaking_threshold: float = 0.80,
        cooldown_units: int = 2,
        max_seen_keys: int = _MAX_SEEN_KEYS,
        gate_policy: ProactiveGatePolicy | None = None,
    ) -> None:
        self._listening_threshold = unit_interval(listening_threshold, "listening_threshold")
        self._speaking_threshold = unit_interval(speaking_threshold, "speaking_threshold")
        self._cooldown_units = non_negative_int(cooldown_units, "cooldown_units")
        self._max_seen_keys = positive_int(max_seen_keys, "max_seen_keys")
        self._gate_policy = gate_policy
        self._seen_keys: OrderedDict[str, None] = OrderedDict()
        self._last_sent_unit: int | None = None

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
        if self._gate_policy is not None:
            allowed, reason, deferred = self._gate_policy.evaluate(
                phase=phase,
                salience=salience,
                unit_index=unit_index,
                dedup_key=dedup_key,
                bypass_cooldown=bypass_cooldown,
                defer_when_speaking=defer_when_speaking,
            )
            return ProactiveEventDecision(allowed, reason, deferred=deferred)
        score = non_negative_finite(salience, "salience")
        if phase in {"idle", "connecting", "closing", "closed"}:
            return ProactiveEventDecision(False, "session_not_active")
        if dedup_key is not None and dedup_key in self._seen_keys:
            return ProactiveEventDecision(False, "duplicate_event")
        if phase == "speaking":
            if score >= self._speaking_threshold:
                return self._accept_or_cooldown(unit_index, dedup_key, bypass_cooldown)
            if defer_when_speaking and score >= self._listening_threshold:
                self._remember_key(dedup_key)
                return ProactiveEventDecision(False, "deferred_while_speaking", deferred=True)
            return ProactiveEventDecision(False, "below_speaking_threshold")
        if score < self._listening_threshold:
            return ProactiveEventDecision(False, "below_listening_threshold")
        return self._accept_or_cooldown(unit_index, dedup_key, bypass_cooldown)

    def _accept_or_cooldown(
        self,
        unit_index: int | None,
        dedup_key: str | None,
        bypass_cooldown: bool,
    ) -> ProactiveEventDecision:
        if (
            not bypass_cooldown
            and unit_index is not None
            and self._last_sent_unit is not None
            and (unit_index - self._last_sent_unit) < self._cooldown_units
        ):
            return ProactiveEventDecision(False, "cooldown_active")
        self._remember_key(dedup_key)
        if unit_index is not None:
            self._last_sent_unit = unit_index
        return ProactiveEventDecision(True, "allowed")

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
    claim_view_value: str | None = None


def _build_recall_tool(memory: Memory) -> RegisteredTool:
    def handle(payload: _RecallInput) -> _RecallOutput:
        items: list[_RecallItem] = []
        seen: set[str] = set()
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
            deadline_ms=150.0,
            max_tier="L2",
        )
        for hit in memory.search_context(query, read_policy_id=payload.read_policy_id):
            seen.add(hit.span_id)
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
            target_set = set(payload.target_claim_ids)
            matching = [c for c in memory.query_claims() if c.claim_id in target_set]
            primary = matching[0] if matching else None
            evidence_ref = (
                active.span_id
                if active is not None and active.span_id is not None
                else replacement_id
            )
            replacement_drafts = (
                ClaimDraft(
                    kind=primary.kind if primary is not None else "memory_statement",
                    subject_id=primary.subject_id if primary is not None else replacement_id,
                    predicate=primary.predicate if primary is not None else "statement",
                    object_value=payload.replacement_note,
                    confidence=0.95,
                    evidence_refs=(evidence_ref,),
                    valid_from_ns=time.time_ns(),
                ),
            )
        source_id = replacement_id if replacement_id is not None else ledger.stream_id
        report = memory.inject_counter_evidence(
            source_id,
            payload.target_claim_ids,
            replacement_drafts=replacement_drafts,
            reason=payload.reason,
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


def _build_entity_graph_tool(memory: Memory) -> RegisteredTool:
    def handle(payload: _EntityGraphInput) -> _EntityGraphOutput:
        clusters = [dict(cluster) for cluster in memory.entity_clusters()[: payload.limit]]
        view_value: str | None = None
        if payload.subject_id is not None and payload.predicate is not None:
            resolved = memory.claim_view(payload.subject_id, payload.predicate)
            view_value = None if resolved is None else _truncate(str(resolved), 160)
        return _EntityGraphOutput(clusters=clusters, claim_view_value=view_value)

    return Tool(
        name="sensemem_entity_graph",
        description="Inspect resolved identity clusters and optional active ClaimGraph values.",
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
) -> ToolRegistry:
    """Create the default 6-tool grounded SenseMem registry for full-duplex sessions."""
    base_tools: list[RegisteredTool] = [
        _build_recall_tool(memory),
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
        self._config = DuplexSessionConfig() if config is None else config
        self._ledger = UnitSpanLedger(
            self._config.stream_id, max_units=self._config.ledger_max_units
        )
        self._tools = build_duplex_memory_tools(memory, self._ledger, extra_tools=extra_tools)
        self._core_tool_plugin = CoreMemoryToolPlugin(self._tools)
        memory.register_plugin(self._core_tool_plugin, replace=True)
        self._projector = memory.tool_projector(
            progressive_disclosure_threshold=self._config.progressive_disclosure_threshold
        )
        kv_policy_raw = memory.active_policy("kv_paging")
        kv_policy = kv_policy_raw if isinstance(kv_policy_raw, KVPagingPolicy) else None
        gate_policy_raw = memory.active_policy("proactive_gate")
        gate_policy = gate_policy_raw if isinstance(gate_policy_raw, ProactiveGatePolicy) else None
        system_tokens = (
            self._config.kv_system_prompt_tokens
            if self._config.kv_system_prompt_tokens > 0
            else estimate_token_count(DEFAULT_DUPLEX_MEMORY_INSTRUCTIONS)
        )
        self._kv_tracker = KVWindowTracker(
            max_tokens=self._config.kv_context_max_tokens,
            low_tokens=self._config.kv_context_low_tokens,
            system_prompt_tokens=system_tokens,
            paging_policy=kv_policy,
        )
        self._event_gate = ProactiveEventGate(
            listening_threshold=self._config.proactive_listening_threshold,
            speaking_threshold=self._config.proactive_speaking_threshold,
            cooldown_units=self._config.proactive_cooldown_units,
            max_seen_keys=self._config.proactive_max_seen_keys,
            gate_policy=gate_policy,
        )
        self._on_event = on_event
        self._on_error = on_error
        self._on_gate_decision = on_gate_decision

        self._phase: DuplexPhase = "idle"
        self._consumer_task: asyncio.Task[None] | None = None
        self._tool_tasks: set[asyncio.Task[None]] = set()
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._tool_semaphore = asyncio.Semaphore(self._config.max_concurrent_tools)
        self._clock_lock = threading.Lock()
        self._seal_lock = asyncio.Lock()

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

    async def start(self) -> SessionCreatedEvent:
        if self._phase != "idle":
            raise ValidationError(f"cannot start session in phase {self._phase!r}")
        self._phase = "connecting"
        try:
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
                for item in self._projector.project_definitions()
            )
            created = await self._transport.connect(tools=projected_defs)
        except BaseException:
            self._phase = "closed"
            raise
        self._phase = "listening"
        server_kv = created.metrics.get("kv_cache_length")
        if isinstance(server_kv, int) and not isinstance(server_kv, bool) and server_kv >= 0:
            self._kv_tracker.sync_server_tokens(server_kv)
        self._consumer_task = asyncio.create_task(self._consume_loop())
        return created

    async def push_unit(self, unit: DuplexUnitInput) -> None:
        """Ingest one unit into SenseMem and stream it to the model concurrently."""
        if self._phase not in {"listening", "speaking"}:
            raise ValidationError(f"cannot push unit while session is {self._phase!r}")
        duration_ns = self._unit_duration_ns(unit)
        mono_ns, wall_ns = self._next_timestamps(unit, duration_ns)
        approx_tokens = (
            self._config.kv_audio_tokens_per_unit if unit.audio_pcm_f32 is not None else 0
        ) + len(unit.video_frames_jpeg) * self._config.kv_tokens_per_video_unit
        record = UnitRecord(
            unit_index=unit.unit_index,
            mono_start_ns=mono_ns,
            mono_end_ns=mono_ns + duration_ns,
            wall_utc_ns=wall_ns,
            approx_kv_tokens=approx_tokens,
            has_audio=unit.audio_pcm_f32 is not None,
            video_frame_count=len(unit.video_frames_jpeg),
        )
        self._ledger.record_unit(record)
        self._last_unit_index = unit.unit_index

        await asyncio.gather(
            asyncio.to_thread(self._ingest_unit_frames, unit, mono_ns, wall_ns, duration_ns),
            self._transport.send_unit(unit),
        )
        self._units_ingested += 1
        self._units_sent += 1

        unit_salience = 0.0
        if unit.audio_pcm_f32 is not None:
            rms = _compute_audio_rms(unit.audio_pcm_f32)
            if rms is not None:
                unit_salience = max(unit_salience, min(0.8, rms * 4.0))
        if unit.video_frames_jpeg:
            unit_salience = max(unit_salience, 0.25)
        if unit.sensor_frames:
            unit_salience = max(unit_salience, 0.35)
        eviction = self._kv_tracker.add_unit(unit.unit_index, approx_tokens, salience=unit_salience)
        if eviction is not None:
            await self._handle_kv_eviction(eviction)
        elif (
            len(self._ledger.unsealed_units()) >= self._config.span_window_units
            and not self._seal_bg_scheduled
        ):
            self._seal_bg_scheduled = True
            self._spawn_bg(self._run_bg_seal())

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

    async def _run_bg_seal(self) -> None:
        try:
            await self.seal_pending_span()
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
        """Gate and send (or defer while speaking) an asynchronous `input.standalone_event`."""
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
        text = format_proactive_memory_event(kind, summary, span_id=span_id, confidence=confidence)
        if decision.deferred:
            self._deferred_events.append(
                _PendingProactiveEvent(
                    event_id=event_id,
                    content=text,
                    kind=kind,
                    salience=salience,
                    dedup_key=dedup_key,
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
        initial_surprise: float = 0.0,
    ) -> EventSpan | None:
        """Flush buffered evidence and seal unsealed units into an immutable `EventSpan`."""
        async with self._seal_lock:
            units = self._ledger.unsealed_units(up_to_unit=up_to_unit)
            if not units:
                return None
            mono_start = units[0].mono_start_ns
            mono_end = units[-1].mono_end_ns
            span = await asyncio.to_thread(
                self._seal_span_sync, mono_start, mono_end, initial_surprise
            )
            unit_indices = [unit.unit_index for unit in units]
            summary = await asyncio.to_thread(self._build_span_summary, span.span_id, unit_indices)
            self._ledger.mark_span(
                unit_indices,
                span.span_id,
                mono_start_ns=mono_start,
                mono_end_ns=mono_end,
                summary=summary,
            )
            self._spans_sealed += 1
            if self._config.auto_proactive_contradictions:
                await self._check_post_seal_alerts(span.span_id, initial_surprise)
            return span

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
        consumer = self._consumer_task
        self._consumer_task = None
        if consumer is not None:
            consumer.cancel()
            with suppress(asyncio.CancelledError):
                await consumer
        pending = (*self._tool_tasks, *self._bg_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            self._tool_tasks.clear()
            self._bg_tasks.clear()
        with suppress(Exception):
            await self.seal_pending_span()
        with suppress(Exception):
            await self._transport.close()
        self._phase = "closed"

    def _spawn_bg(self, coro: Awaitable[object]) -> None:
        async def _runner() -> None:
            await coro

        task = asyncio.create_task(_runner())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _send_standalone_tracked(self, event_id: str, content: str) -> None:
        self._kv_tracker.add_text_tokens(content)
        with suppress(SenseMemError):
            await self._transport.send_standalone_event(event_id, content)
        self._proactive_events_sent += 1

    async def _flush_deferred_events(self) -> None:
        if self._phase != "listening" or not self._deferred_events:
            return
        queued = list(self._deferred_events)
        self._deferred_events.clear()
        for item in queued:
            await self._send_standalone_tracked(item.event_id, item.content)
            self._proactive_events_flushed += 1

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
    ) -> None:
        if unit.audio_pcm_f32 is not None:
            meta: dict[str, object] = {"encoding": "f32le", "unit_index": unit.unit_index}
            rms = _compute_audio_rms(unit.audio_pcm_f32)
            if rms is not None:
                meta["audio_rms"] = rms
            self._memory.ingest_frame(
                StreamFrame(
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
            )
        if unit.multichannel_audio_pcm_f32 is not None and unit.audio_channels >= 2:
            arr_meta: dict[str, object] = {
                "encoding": "f32le",
                "unit_index": unit.unit_index,
                "audio_channels": unit.audio_channels,
                "head_yaw_deg": float(unit.head_yaw_deg),
            }
            if unit.mic_geometry is not None:
                arr_meta["mic_geometry"] = unit.mic_geometry.to_metadata()
            n_frames = len(unit.multichannel_audio_pcm_f32) // (4 * unit.audio_channels)
            self._memory.ingest_frame(
                StreamFrame(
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
            )
        frame_count = len(unit.video_frames_jpeg)
        if frame_count:
            step_ns = max(1, duration_ns // frame_count)
            for frame_idx, jpeg_bytes in enumerate(unit.video_frames_jpeg):
                offset_ns = frame_idx * step_ns
                self._memory.ingest_frame(
                    StreamFrame(
                        stream_id=self._config.stream_id,
                        channel_id=_VIDEO_CHANNEL_ID,
                        mono_ns=mono_ns + offset_ns,
                        mono_end_ns=mono_ns + offset_ns + step_ns,
                        wall_utc_ns=wall_ns + offset_ns,
                        media_type="image/jpeg",
                        payload=jpeg_bytes,
                        metadata={"unit_index": unit.unit_index, "frame_idx": frame_idx},
                    )
                )
        for sensor_frame in unit.sensor_frames:
            self._memory.ingest_frame(sensor_frame)

    def _seal_span_sync(
        self, mono_start_ns: int, mono_end_ns: int, initial_surprise: float
    ) -> EventSpan:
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
            await self._send_standalone_tracked(event_id, formatted_text)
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
            )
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

    async def _handle_kv_eviction(self, eviction: KVEvictionEvent) -> None:
        self._kv_evictions_triggered += 1
        await self.seal_pending_span(up_to_unit=eviction.evicted_unit_end)
        span_ids = self._ledger.mark_evicted(eviction.evicted_units)
        self._evicted_spans_paged += len(span_ids)
        if not self._config.enable_kv_paging_digest:
            return
        summaries = tuple((sid, self._ledger.summarize_span(sid)) for sid in span_ids)
        for sid, brief in summaries:
            self._page_table_entries[sid] = brief
            self._page_table_entries.move_to_end(sid)
            if brief.strip():
                self._memory._unified_recall.record_l0_entry(sid, brief, score_hint=0.9)
        while len(self._page_table_entries) > 8:
            self._page_table_entries.popitem(last=False)
        digest = format_kv_eviction_digest(
            eviction.evicted_unit_start,
            eviction.evicted_unit_end,
            tuple(self._page_table_entries.items()),
        )
        self._eviction_seq += 1
        event_id = f"kv_pageout_{self._eviction_seq}"
        if self._phase == "speaking" and self._config.kv_defer_while_speaking:
            self._deferred_events.append(
                _PendingProactiveEvent(event_id, digest, "kv_pageout", 0.75, event_id)
            )
            self._proactive_events_deferred += 1
            if self._on_gate_decision is not None:
                self._on_gate_decision(
                    event_id,
                    "kv_pageout",
                    ProactiveEventDecision(False, "deferred_while_speaking", deferred=True),
                    0.75,
                )
            return
        await self._send_standalone_tracked(event_id, digest)
        if self._on_gate_decision is not None:
            self._on_gate_decision(
                event_id,
                "kv_pageout",
                ProactiveEventDecision(True, "allowed"),
                0.75,
            )

    def _record_session_closed(self, event: SessionClosedEvent) -> None:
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
            self._last_error = f"{type(exc).__name__}: {exc}"
            if self._phase not in {"closing", "closed"}:
                self._phase = "closed"
            if self._on_error is not None:
                err_result = self._on_error(exc)
                if err_result is not None:
                    await err_result

    async def _dispatch_event(self, event: DuplexServerEvent) -> None:
        if isinstance(event, SpokenDeltaEvent | SpokenEndEvent):
            await self._handle_spoken_event(event)
            return
        if isinstance(event, ThinkBeginEvent | ThinkDeltaEvent | ThinkEndEvent):
            self._handle_think_event(event)
            return
        if isinstance(event, UnitMetricsEvent):
            if event.kv_cache_length is not None and event.kv_cache_length >= 0:
                eviction = self._kv_tracker.sync_server_tokens(event.kv_cache_length)
                if eviction is not None:
                    self._spawn_bg(self._handle_kv_eviction(eviction))
            return
        if isinstance(event, NonSpokenEndEvent):
            if event.reason == "budget_reached":
                self._non_spoken_budget_hits += 1
            return
        if isinstance(event, ToolCallBeginEvent):
            self._tool_calls_started += 1
            return
        if isinstance(event, ToolCallDoneEvent):
            task = asyncio.create_task(self._execute_tool_async(event))
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)

    async def _handle_spoken_event(self, event: SpokenDeltaEvent | SpokenEndEvent) -> None:
        if isinstance(event, SpokenDeltaEvent):
            if self._phase == "listening":
                self._phase = "speaking"
            if event.text:
                self._spoken_buffer.append(event.text)
                eviction = self._kv_tracker.add_text_tokens(event.text)
                if eviction is not None:
                    self._spawn_bg(self._handle_kv_eviction(eviction))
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
        self._spawn_bg(self._flush_deferred_events())
        self._spawn_bg(self._flush_deferred_tools())
        self._spawn_bg(self._run_idle_backfill())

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

    async def _flush_deferred_tools(self) -> None:
        if self._phase != "listening" or not self._deferred_tool_calls:
            return
        queued = list(self._deferred_tool_calls)
        self._deferred_tool_calls.clear()
        for event in queued:
            await self._execute_tool_async(event, bypass_phase_gate=True)

    def _should_defer_tool(self, tool_name: str, arguments_raw: str = "") -> bool:
        if self._phase != "speaking":
            return False
        target_name = tool_name
        if tool_name == "sensemem_invoke_plugin" and arguments_raw:
            with suppress(json.JSONDecodeError, AttributeError):
                parsed = json.loads(arguments_raw)
                if isinstance(parsed, Mapping) and isinstance(parsed.get("tool_name"), str):
                    target_name = str(parsed["tool_name"]).strip()
        binding = self._projector.resolve_binding(target_name)
        if binding is None:
            return False
        if "speaking" not in binding.spec.allowed_phases:
            return True
        return self._config.defer_mutating_while_speaking and binding.spec.mutates_state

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
        if not bypass_phase_gate and self._should_defer_tool(event.name, event.arguments_raw):
            # Queue silently until listening phase so each tool_call_id receives exactly one
            # authoritative tool_result (no duplicate/conflicting responses).
            self._deferred_tool_calls.append(event)
            return
        async with self._tool_semaphore:
            self._kv_tracker.add_text_tokens(event.arguments_raw)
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
            tool_phase: ToolPhase = "speaking" if self._phase == "speaking" else "listening"
            context = AgentToolContext(
                memory=self._memory,
                stream_id=self._config.stream_id,
                active_unit_index=self._last_unit_index,
                span_lookup=self._ledger.get_span_meta,
                phase=tool_phase,
            )
            try:
                ok, payload = await asyncio.wait_for(
                    asyncio.to_thread(self._projector.execute_tool, event.name, args, context),
                    timeout=self._config.tool_timeout_s,
                )
            except TimeoutError:
                self._tool_calls_failed += 1
                await self._send_tool_error(
                    event.tool_call_id, "execution_failed", "tool timed out"
                )
                return
            except SenseMemError as exc:
                self._tool_calls_failed += 1
                await self._send_tool_error(event.tool_call_id, "execution_failed", str(exc))
                return
            self._tool_latencies_ms.append((time.monotonic() - t0) * 1000.0)
            if ok:
                self._tool_calls_completed += 1
            else:
                self._tool_calls_failed += 1
            content = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            eviction = self._kv_tracker.add_text_tokens(content)
            if eviction is not None:
                self._spawn_bg(self._handle_kv_eviction(eviction))
            with suppress(SenseMemError):
                await self._transport.send_tool_result(event.tool_call_id, content)

    async def _send_tool_error(self, tool_call_id: str, code: str, message: str) -> None:
        payload = json.dumps({"status": "error", "code": code, "message": message})
        with suppress(SenseMemError):
            await self._transport.send_tool_result(tool_call_id, payload)
