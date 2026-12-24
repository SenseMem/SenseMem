"""Default PolicyPlugin implementations wrapping SenseMem's 5 kernel and duplex policies."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Literal

from sensemem._validation import (
    non_negative_finite,
    non_negative_int,
    positive_int,
    unit_interval,
)
from sensemem.kernel.claim_graph import classify_conflict_policy
from sensemem.kernel.evidence_axis import AdaptiveSpanCutter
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
        self._seen_keys: OrderedDict[str, None] = OrderedDict()
        self._last_sent_unit: int | None = None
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
    ) -> tuple[bool, str, bool]:
        score = non_negative_finite(salience, "salience")
        if phase in {"idle", "connecting", "closing", "closed"}:
            return False, "session_not_active", False
        if dedup_key is not None and dedup_key in self._seen_keys:
            return False, "duplicate_event", False
        if phase == "speaking":
            if score >= self._speaking_threshold:
                return self._accept_or_cooldown(unit_index, dedup_key, bypass_cooldown)
            if defer_when_speaking and score >= self._listening_threshold:
                self._remember_key(dedup_key)
                return False, "deferred_while_speaking", True
            return False, "below_speaking_threshold", False
        if score < self._listening_threshold:
            return False, "below_listening_threshold", False
        return self._accept_or_cooldown(unit_index, dedup_key, bypass_cooldown)

    def _accept_or_cooldown(
        self,
        unit_index: int | None,
        dedup_key: str | None,
        bypass_cooldown: bool,
    ) -> tuple[bool, str, bool]:
        if (
            not bypass_cooldown
            and unit_index is not None
            and self._last_sent_unit is not None
            and (unit_index - self._last_sent_unit) < self._cooldown_units
        ):
            return False, "cooldown_active", False
        self._remember_key(dedup_key)
        if unit_index is not None:
            self._last_sent_unit = unit_index
        return True, "allowed", False

    def _remember_key(self, dedup_key: str | None) -> None:
        if dedup_key is None:
            return
        self._seen_keys[dedup_key] = None
        self._seen_keys.move_to_end(dedup_key)
        while len(self._seen_keys) > self._max_seen_keys:
            self._seen_keys.popitem(last=False)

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
