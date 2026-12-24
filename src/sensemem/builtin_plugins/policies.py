"""Default PolicyPlugin implementations for SenseMem's 5 replaceable kernel/duplex policies."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sensemem._validation import (
    non_negative_finite,
    non_negative_int,
    nonempty_text,
    positive_finite,
    positive_int,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.kernel.claim_graph import classify_conflict_policy
from sensemem.kernel.latent_cause import LatentCauseIndex
from sensemem.plugin_abi import (
    ConflictPolicyTier,
    PluginManifest,
    PolicyKind,
    StreamFrame,
)
from sensemem.types import ConsolidationMode

DEFAULT_SPAN_CUTTER_POLICY_ID = "sensemem.policy.span_cutter"
DEFAULT_CONSOLIDATION_POLICY_ID = "sensemem.policy.consolidation"
DEFAULT_CONFLICT_POLICY_ID = "sensemem.policy.conflict_resolution"
DEFAULT_PROACTIVE_GATE_POLICY_ID = "sensemem.policy.proactive_gate"
DEFAULT_KV_PAGING_POLICY_ID = "sensemem.policy.kv_paging"

_VISUAL_EXACT_TYPES: frozenset[str] = frozenset(
    {"sensor/visual_patch", "sensor/patch", "application/x-patch"}
)
_MAD_NORMAL_SCALE = 1.4826
_NOISE_FLOOR_FRACTION = 0.05
_GAIN_MIN = 0.25
_GAIN_MAX = 4.0
_AUDIO_SILENCE_CUT_NS = 800_000_000
_AUDIO_RMS_THRESHOLD = 0.01
_GYRO_GATE_RAD_S = 2.5
_HARD_SURPRISE_THRESHOLD = 5.0
_PCM16_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "audio/pcm",
        "audio/pcm16",
        "audio/l16",
        "audio/raw",
        "audio/x-raw",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
    }
)


def _is_visual_media(media_type: str) -> bool:
    normalized = media_type.strip().lower()
    return normalized.startswith(("image/", "video/")) or normalized in _VISUAL_EXACT_TYPES


def _compute_visual_z_score(
    prev_patch: NDArray[np.float32], curr_patch: NDArray[np.float32]
) -> float:
    prev_centered = prev_patch - float(np.mean(prev_patch))
    curr_centered = curr_patch - float(np.mean(curr_patch))
    prev_energy = float(np.sum(prev_centered * prev_centered))
    if prev_energy > 1e-12:
        raw_gain = float(np.sum(prev_centered * curr_centered)) / prev_energy
        gain = float(np.clip(raw_gain, _GAIN_MIN, _GAIN_MAX))
    else:
        gain = 1.0
    residual = np.abs(curr_centered - gain * prev_centered)
    spatial = np.mean(residual, axis=-1) if residual.ndim == 3 else residual
    med = float(np.median(spatial))
    mad = float(np.median(np.abs(spatial - med)))
    peak = float(np.max(spatial))
    value_scale = max(float(np.max(np.abs(prev_patch))), float(np.max(np.abs(curr_patch))), 1.0)
    scale = max(_MAD_NORMAL_SCALE * mad, _NOISE_FLOOR_FRACTION * value_scale)
    return max(0.0, (peak - med) / scale)


def _extract_visual_patch(frame: StreamFrame) -> NDArray[np.float32] | None:
    if not _is_visual_media(frame.media_type):
        return None
    if frame.sample_count > 0 and frame.axis_count > 0:
        arr = np.frombuffer(frame.payload, dtype="<f4").reshape(
            frame.sample_count, frame.axis_count
        )
        return arr[0].copy() if frame.sample_count == 1 else arr.copy()
    if (
        frame.media_type in _VISUAL_EXACT_TYPES
        and len(frame.payload) >= 16
        and len(frame.payload) % 4 == 0
    ):
        arr = np.frombuffer(frame.payload, dtype="<f4")
        if bool(np.all(np.isfinite(arr))):
            return arr.copy()
    return None


def _byte_histogram(payload: bytes) -> NDArray[np.float32]:
    raw = np.frombuffer(payload, dtype=np.uint8)
    counts = np.bincount(raw, minlength=256).astype(np.float32)
    total = float(raw.size)
    if total > 0.0:
        counts /= total
    return counts


def _extract_imu_gyro_norm(frame: StreamFrame) -> float | None:
    for key in ("gyro_norm_rad_s", "gyro_norm"):
        raw = frame.metadata.get(key)
        if (
            not isinstance(raw, bool)
            and isinstance(raw, int | float)
            and math.isfinite(raw)
            and raw >= 0.0
        ):
            return float(raw)
    if frame.media_type != "sensor/imu" or frame.sample_count <= 0 or frame.axis_count <= 0:
        return None
    arr = np.frombuffer(frame.payload, dtype="<f4").reshape(frame.sample_count, frame.axis_count)
    cid = frame.channel_id.lower()
    if frame.axis_count >= 6:
        norms = np.linalg.norm(arr[:, 3:6].astype(np.float64, copy=False), axis=1)
    elif frame.axis_count == 3 and "gyro" in cid:
        norms = np.linalg.norm(arr[:, :3].astype(np.float64, copy=False), axis=1)
    elif frame.axis_count == 1 and "gyro" in cid:
        norms = np.abs(arr[:, 0].astype(np.float64, copy=False))
    else:
        return None
    finite = norms[np.isfinite(norms)]
    return float(np.max(finite)) if finite.size > 0 else None


def _pcm16_payload_slice(media_type: str, payload: bytes) -> bytes | None:
    if media_type not in _PCM16_MEDIA_TYPES:
        return None
    if len(payload) >= 44 and payload[:4] == b"RIFF" and payload[8:12] == b"WAVE":
        offset = 12
        limit = len(payload)
        while offset + 8 <= limit:
            chunk_id = payload[offset : offset + 4]
            chunk_size = int.from_bytes(payload[offset + 4 : offset + 8], "little")
            data_start = offset + 8
            if chunk_id == b"data":
                pcm = payload[data_start : min(limit, data_start + chunk_size)]
                usable = len(pcm) - (len(pcm) % 2)
                return pcm[:usable] if usable >= 2 else None
            offset = data_start + chunk_size + (chunk_size % 2)
        pcm = payload[44:]
        usable = len(pcm) - (len(pcm) % 2)
        return pcm[:usable] if usable >= 2 else None
    if len(payload) >= 2 and len(payload) % 2 == 0:
        return payload
    return None


def _extract_audio_vad_active(frame: StreamFrame) -> bool | None:
    if not frame.media_type.startswith("audio/"):
        return None
    if "vad_active" in frame.metadata:
        raw_vad = frame.metadata["vad_active"]
        if isinstance(raw_vad, bool):
            return raw_vad
        if isinstance(raw_vad, int) and raw_vad in (0, 1):
            return bool(raw_vad)
    if "audio_rms" in frame.metadata:
        raw_rms = frame.metadata["audio_rms"]
        if (
            not isinstance(raw_rms, bool)
            and isinstance(raw_rms, int | float)
            and math.isfinite(raw_rms)
            and raw_rms >= 0.0
        ):
            return float(raw_rms) >= _AUDIO_RMS_THRESHOLD
    if frame.sample_count > 0:
        arr = np.frombuffer(frame.payload, dtype="<f4").astype(np.float64, copy=False)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return None
        rms = float(np.sqrt(np.mean(arr * arr)))
        return rms >= _AUDIO_RMS_THRESHOLD
    pcm = _pcm16_payload_slice(frame.media_type, frame.payload)
    if pcm is not None:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        return rms >= _AUDIO_RMS_THRESHOLD
    return None


def _classify_imu_mode(arr: NDArray[np.float32]) -> str | None:
    if arr.shape[0] < 2 or arr.shape[1] < 3:
        return None
    acc = arr[:, :3].astype(np.float64, copy=False)
    gyro = arr[:, 3:6].astype(np.float64, copy=False) if arr.shape[1] >= 6 else np.zeros_like(acc)
    acc_mag = np.linalg.norm(acc, axis=1)
    acc_std = float(np.std(acc_mag - float(np.mean(acc_mag))))
    acc_z_bias = float(np.mean(acc[:, 2]) - 9.81)
    gyro_peak = float(np.max(np.linalg.norm(gyro, axis=1)))
    if gyro_peak >= _GYRO_GATE_RAD_S:
        return None
    if acc_std < 0.35:
        return "still"
    if acc_z_bias > 0.3 or acc_std > 1.6:
        return "stairs"
    return "walking"


@dataclass(slots=True)
class _AdaptiveCutState:
    open_mono_ns: int | None = None
    last_end_ns: int = 0
    current_mode: str | None = None
    pending_mode_change: bool = False
    latest_gyro_norm: float = 0.0
    prev_visual_patches: dict[str, NDArray[np.float32]] = field(default_factory=dict)
    prev_visual_hists: dict[str, NDArray[np.float32]] = field(default_factory=dict)
    audio_was_active: bool = False
    audio_silence_start_ns: int | None = None
    pending_audio_silence_cut: bool = False


class AdaptiveSpanCutter:
    """Adaptive window cutter driven by visual surprise, IMU mode shifts, audio VAD, and max duration."""

    def __init__(
        self,
        min_window_ns: int = 2_000_000_000,
        max_window_ns: int = 15_000_000_000,
        soft_cut_min_ns: int = 5_000_000_000,
        visual_z_threshold: float = 8.0,
    ) -> None:
        non_negative_int(min_window_ns, "min_window_ns")
        positive_int(max_window_ns, "max_window_ns")
        non_negative_int(soft_cut_min_ns, "soft_cut_min_ns")
        if max_window_ns < min_window_ns:
            raise ValidationError("max_window_ns must be >= min_window_ns")
        self._min_window_ns = min_window_ns
        self._max_window_ns = max_window_ns
        self._soft_cut_min_ns = soft_cut_min_ns
        self._visual_z_threshold = positive_finite(visual_z_threshold, "visual_z_threshold")
        self._lock = threading.Lock()
        self._streams: dict[str, _AdaptiveCutState] = {}

    def is_gyro_shaking(self, stream_id: str) -> bool:
        """Return whether the stream's latest IMU gyro norm meets or exceeds the shake gate."""
        sid = nonempty_text(stream_id, "stream_id")
        with self._lock:
            state = self._streams.get(sid)
            return state is not None and state.latest_gyro_norm >= _GYRO_GATE_RAD_S

    def _detect_hard_spike(
        self,
        state: _AdaptiveCutState,
        frame: StreamFrame,
        surprise_signal: float | None,
    ) -> bool:
        patch = _extract_visual_patch(frame)
        prev_patch: NDArray[np.float32] | None = None
        prev_hist: NDArray[np.float32] | None = None
        hist: NDArray[np.float32] | None = None
        if patch is not None:
            prev_patch = state.prev_visual_patches.get(frame.channel_id)
            state.prev_visual_patches[frame.channel_id] = patch
        elif frame.media_type.startswith("image/") and frame.sample_count == 0:
            hist = _byte_histogram(frame.payload)
            prev_hist = state.prev_visual_hists.get(frame.channel_id)
            state.prev_visual_hists[frame.channel_id] = hist

        if state.latest_gyro_norm >= _GYRO_GATE_RAD_S:
            return False
        if surprise_signal is not None and surprise_signal > _HARD_SURPRISE_THRESHOLD:
            return True
        if patch is not None:
            if prev_patch is not None and prev_patch.shape == patch.shape:
                return _compute_visual_z_score(prev_patch, patch) > self._visual_z_threshold
            return False
        if hist is not None and prev_hist is not None:
            l1_diff = float(np.sum(np.abs(hist - prev_hist)))
            return (l1_diff * 16.0) > self._visual_z_threshold
        return False

    def _update_imu_mode(self, state: _AdaptiveCutState, frame: StreamFrame) -> None:
        if frame.media_type != "sensor/imu" or frame.sample_count < 2 or frame.axis_count < 3:
            return
        arr = np.frombuffer(frame.payload, dtype="<f4").reshape(
            frame.sample_count, frame.axis_count
        )
        mode = _classify_imu_mode(arr)
        if mode is None:
            return
        if state.current_mode is None:
            state.current_mode = mode
        elif mode != state.current_mode:
            state.pending_mode_change = True
            state.current_mode = mode

    def _update_audio_vad(self, state: _AdaptiveCutState, frame: StreamFrame, end_ns: int) -> None:
        active = _extract_audio_vad_active(frame)
        if active is None:
            return
        if active:
            state.audio_was_active = True
            state.audio_silence_start_ns = None
            state.pending_audio_silence_cut = False
            return
        if not state.audio_was_active:
            return
        if state.audio_silence_start_ns is None:
            state.audio_silence_start_ns = frame.mono_ns
        if end_ns - state.audio_silence_start_ns >= _AUDIO_SILENCE_CUT_NS:
            state.pending_audio_silence_cut = True

    def observe(
        self, frame: StreamFrame, *, surprise_signal: float | None = None
    ) -> tuple[int, int] | None:
        """Observe one StreamFrame and return `(mono_start_ns, mono_end_ns)` when ready to cut."""
        if not isinstance(frame, StreamFrame):
            raise ValidationError("frame must be a StreamFrame instance")
        validated_surprise: float | None = None
        if surprise_signal is not None:
            if (
                isinstance(surprise_signal, bool)
                or not isinstance(surprise_signal, int | float)
                or not math.isfinite(surprise_signal)
            ):
                raise ValidationError("surprise_signal must be a finite number")
            validated_surprise = float(surprise_signal)

        end_ns = frame.mono_ns if frame.mono_end_ns is None else frame.mono_end_ns
        gyro_norm = _extract_imu_gyro_norm(frame)
        with self._lock:
            state = self._streams.setdefault(frame.stream_id, _AdaptiveCutState())
            if state.open_mono_ns is None:
                state.open_mono_ns = frame.mono_ns
                state.last_end_ns = end_ns
            else:
                state.last_end_ns = max(state.last_end_ns, end_ns)
            if gyro_norm is not None:
                state.latest_gyro_norm = gyro_norm
            dt = state.last_end_ns - state.open_mono_ns

            hard_spike = self._detect_hard_spike(state, frame, validated_surprise)
            self._update_imu_mode(state, frame)
            self._update_audio_vad(state, frame, end_ns)

            soft_min = min(self._soft_cut_min_ns, self._max_window_ns)
            should_cut = (
                dt >= self._max_window_ns
                or (hard_spike and dt >= self._min_window_ns)
                or (
                    (state.pending_mode_change or state.pending_audio_silence_cut)
                    and dt >= soft_min
                )
            )
            if not should_cut:
                return None
            window = (state.open_mono_ns, state.last_end_ns)
            state.open_mono_ns = None
            state.pending_mode_change = False
            state.pending_audio_silence_cut = False
            state.audio_was_active = False
            state.audio_silence_start_ns = None
            return window


def _policy_manifest(plugin_id: str, policy_kind: PolicyKind, capability: str) -> PluginManifest:
    return PluginManifest(
        plugin_id=plugin_id,
        version="1.0.0",
        capabilities=frozenset({capability}),
        accepted_media_types=frozenset({"*/*"}),
        trigger_tiers=frozenset({"hot_path", "seal_time", "lazy_read_time"}),
        isolation="inline",
        role="policy",
        policy_kind=policy_kind,
    )


class AdaptiveSpanCutterPolicyPlugin:
    """Default SpanCutterPolicy wrapping `AdaptiveSpanCutter`."""

    def __init__(self, cutter: AdaptiveSpanCutter | None = None) -> None:
        self._cutter = AdaptiveSpanCutter() if cutter is None else cutter
        self._manifest = _policy_manifest(
            DEFAULT_SPAN_CUTTER_POLICY_ID, "span_cutter", "policy.span_cutter"
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "span_cutter"

    def observe(
        self, frame: StreamFrame, *, surprise_signal: float | None = None
    ) -> tuple[int, int] | None:
        return self._cutter.observe(frame, surprise_signal=surprise_signal)

    def is_gyro_shaking(self, stream_id: str) -> bool:
        return self._cutter.is_gyro_shaking(stream_id)

    def close(self) -> None:
        pass


class BLCICMRConsolidationPlugin:
    """Default ConsolidationPolicy exposing all BLCI-CMR hyperparameters."""

    def __init__(
        self,
        *,
        max_causes: int = 64,
        mode: ConsolidationMode = "fan_ward",
        context_rho: float = 0.65,
        context_weight: float = 0.20,
        transition_weight: float = 0.12,
        contiguity_radius: int = 1,
        contiguity_anchors: int = 6,
        lag_window: int = 5,
        lag_decay: float = 0.7,
        backward_ratio: float = 0.6,
    ) -> None:
        self._max_causes = positive_int(max_causes, "max_causes")
        self._mode: ConsolidationMode = mode
        self._context_rho = unit_interval(context_rho, "context_rho")
        self._context_weight = unit_interval(context_weight, "context_weight")
        self._transition_weight = non_negative_finite(transition_weight, "transition_weight")
        self._contiguity_radius = non_negative_int(contiguity_radius, "contiguity_radius")
        self._contiguity_anchors = positive_int(contiguity_anchors, "contiguity_anchors")
        self._lag_window = non_negative_int(lag_window, "lag_window")
        self._lag_decay = unit_interval(lag_decay, "lag_decay")
        self._backward_ratio = unit_interval(backward_ratio, "backward_ratio")
        self._manifest = _policy_manifest(
            DEFAULT_CONSOLIDATION_POLICY_ID, "consolidation", "policy.consolidation"
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "consolidation"

    def create_index(self, *, dimension: int) -> LatentCauseIndex:
        return LatentCauseIndex(
            max_causes=self._max_causes,
            dimension=dimension,
            mode=self._mode,
            context_rho=self._context_rho,
            context_weight=self._context_weight,
            transition_weight=self._transition_weight,
            contiguity_radius=self._contiguity_radius,
            contiguity_anchors=self._contiguity_anchors,
            lag_window=self._lag_window,
            lag_decay=self._lag_decay,
            backward_ratio=self._backward_ratio,
        )

    def close(self) -> None:
        pass


class PredicateTieredConflictPolicyPlugin:
    """Default ConflictPolicy wrapping predicate-tiered Option C convergence."""

    def __init__(self) -> None:
        self._manifest = _policy_manifest(
            DEFAULT_CONFLICT_POLICY_ID, "conflict_resolution", "policy.conflict_resolution"
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "conflict_resolution"

    def classify(self, kind: str, predicate: str) -> ConflictPolicyTier:
        return classify_conflict_policy(kind, predicate)

    def close(self) -> None:
        pass


class PhaseVoIGatePolicyPlugin:
    """Default ProactiveGatePolicy enforcing phase-aware VoI threshold, cooldown, and dedup."""

    def __init__(
        self,
        *,
        listening_threshold: float = 0.45,
        speaking_threshold: float = 0.80,
        cooldown_units: int = 2,
        max_seen_keys: int = 2_048,
    ) -> None:
        self._listening_threshold = unit_interval(listening_threshold, "listening_threshold")
        self._speaking_threshold = unit_interval(speaking_threshold, "speaking_threshold")
        self._cooldown_units = non_negative_int(cooldown_units, "cooldown_units")
        self._max_seen_keys = positive_int(max_seen_keys, "max_seen_keys")
        self._seen_by_session: dict[str, OrderedDict[str, None]] = {}
        self._last_sent_by_session: dict[str, int] = {}
        self._manifest = _policy_manifest(
            DEFAULT_PROACTIVE_GATE_POLICY_ID, "proactive_gate", "policy.proactive_gate"
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "proactive_gate"

    def evaluate(
        self,
        *,
        phase: str,
        salience: float,
        unit_index: int | None,
        dedup_key: str | None = None,
        bypass_cooldown: bool = False,
        defer_when_speaking: bool = True,
        session_id: str = "default",
        listening_threshold: float | None = None,
        speaking_threshold: float | None = None,
        cooldown_units: int | None = None,
        max_seen_keys: int | None = None,
    ) -> tuple[bool, str, bool]:
        score = non_negative_finite(salience, "salience")
        if phase in {"idle", "connecting", "closing", "closed"}:
            return False, "session_not_active", False
        l_thresh = (
            self._listening_threshold
            if listening_threshold is None
            else unit_interval(listening_threshold, "listening_threshold")
        )
        s_thresh = (
            self._speaking_threshold
            if speaking_threshold is None
            else unit_interval(speaking_threshold, "speaking_threshold")
        )
        cd_units = (
            self._cooldown_units
            if cooldown_units is None
            else non_negative_int(cooldown_units, "cooldown_units")
        )
        max_keys = (
            self._max_seen_keys
            if max_seen_keys is None
            else positive_int(max_seen_keys, "max_seen_keys")
        )
        seen = self._seen_by_session.setdefault(session_id, OrderedDict())
        if dedup_key is not None and dedup_key in seen:
            return False, "duplicate_event", False
        if phase == "speaking":
            if score >= s_thresh:
                return self._accept_or_cooldown(
                    unit_index,
                    dedup_key,
                    bypass_cooldown,
                    session_id=session_id,
                    cooldown_units=cd_units,
                    max_seen_keys=max_keys,
                )
            if defer_when_speaking and score >= l_thresh:
                self._remember_key(dedup_key, session_id=session_id, max_seen_keys=max_keys)
                return False, "deferred_while_speaking", True
            return False, "below_speaking_threshold", False
        if score < l_thresh:
            return False, "below_listening_threshold", False
        return self._accept_or_cooldown(
            unit_index,
            dedup_key,
            bypass_cooldown,
            session_id=session_id,
            cooldown_units=cd_units,
            max_seen_keys=max_keys,
        )

    def _accept_or_cooldown(
        self,
        unit_index: int | None,
        dedup_key: str | None,
        bypass_cooldown: bool,
        *,
        session_id: str = "default",
        cooldown_units: int | None = None,
        max_seen_keys: int | None = None,
    ) -> tuple[bool, str, bool]:
        cd_units = self._cooldown_units if cooldown_units is None else cooldown_units
        last_sent = self._last_sent_by_session.get(session_id)
        if (
            not bypass_cooldown
            and unit_index is not None
            and last_sent is not None
            and (unit_index - last_sent) < cd_units
        ):
            return False, "cooldown_active", False
        self._remember_key(dedup_key, session_id=session_id, max_seen_keys=max_seen_keys)
        if unit_index is not None:
            self._last_sent_by_session[session_id] = unit_index
        return True, "allowed", False

    def _remember_key(
        self,
        dedup_key: str | None,
        *,
        session_id: str = "default",
        max_seen_keys: int | None = None,
    ) -> None:
        if dedup_key is None:
            return
        max_keys = self._max_seen_keys if max_seen_keys is None else max_seen_keys
        seen = self._seen_by_session.setdefault(session_id, OrderedDict())
        seen[dedup_key] = None
        seen.move_to_end(dedup_key)
        while len(seen) > max_keys:
            seen.popitem(last=False)

    def close(self) -> None:
        pass


class SalienceKVPagerPolicyPlugin:
    """Default KVPagingPolicy supporting FIFO or salience-aware KV eviction."""

    def __init__(self, *, strategy: Literal["fifo", "salience_aware"] = "fifo") -> None:
        self._strategy: Literal["fifo", "salience_aware"] = strategy
        self._manifest = _policy_manifest(
            DEFAULT_KV_PAGING_POLICY_ID, "kv_paging", "policy.kv_paging"
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def policy_kind(self) -> PolicyKind:
        return "kv_paging"

    @property
    def strategy(self) -> Literal["fifo", "salience_aware"]:
        return self._strategy

    def select_evictions(
        self,
        active_units: Sequence[tuple[int, int, float]],
        *,
        total_tokens: int,
        low_tokens: int,
    ) -> tuple[int, ...]:
        if not active_units or total_tokens <= low_tokens:
            return ()
        candidates = (
            sorted(active_units, key=lambda item: (item[2], item[0]))
            if self._strategy == "salience_aware"
            else list(active_units)
        )
        evicted: list[int] = []
        remaining = total_tokens
        for unit_idx, unit_tok, _salience in candidates:
            if remaining <= low_tokens:
                break
            evicted.append(unit_idx)
            remaining -= unit_tok
        return tuple(evicted)

    def close(self) -> None:
        pass


__all__ = [
    "DEFAULT_CONFLICT_POLICY_ID",
    "DEFAULT_CONSOLIDATION_POLICY_ID",
    "DEFAULT_KV_PAGING_POLICY_ID",
    "DEFAULT_PROACTIVE_GATE_POLICY_ID",
    "DEFAULT_SPAN_CUTTER_POLICY_ID",
    "AdaptiveSpanCutter",
    "AdaptiveSpanCutterPolicyPlugin",
    "BLCICMRConsolidationPlugin",
    "PhaseVoIGatePolicyPlugin",
    "PredicateTieredConflictPolicyPlugin",
    "SalienceKVPagerPolicyPlugin",
]
