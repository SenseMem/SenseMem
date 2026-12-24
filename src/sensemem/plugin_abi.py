"""Minimal, unified plugin and streaming-evidence ABI for the SenseMem microkernel."""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Generic, Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from sensemem._validation import (
    non_negative_finite,
    non_negative_int,
    nonempty_text,
    open_media_type,
    optional_text,
    positive_finite,
    positive_int,
    strict_bool,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.types import RetentionTier

RecallTier: TypeAlias = Literal["L0", "L1", "L2", "L3"]
TriggerTier: TypeAlias = Literal[
    "hot_path",
    "seal_time",
    "idle_backfill",
    "lazy_read_time",
]
IsolationMode: TypeAlias = Literal["inline", "thread", "process"]
PluginRole: TypeAlias = Literal[
    "stream",
    "agent_tool",
    "policy",
    "read_policy",
    "embedding",
    "generation",
]
PolicyKind: TypeAlias = Literal[
    "span_cutter",
    "consolidation",
    "conflict_resolution",
    "proactive_gate",
    "kv_paging",
]
ToolPhase: TypeAlias = Literal["listening", "speaking"]
DeviceProfile: TypeAlias = Literal["glasses", "mobile", "edge_host"]
BackpressurePolicy: TypeAlias = Literal["drop_oldest", "drop_non_keyframe", "spill_wal", "reject"]
ConflictPolicyTier: TypeAlias = Literal[
    "evolvable_single",
    "multi_valued",
    "conservative_identity",
    "bounded_episode",
]
TemporalQueryMode: TypeAlias = Literal[
    "current",
    "as_of_valid",
    "as_of_known",
    "trajectory",
    "contested",
]
BreakerStatus: TypeAlias = Literal["closed", "open", "half_open"]
ClaimStatus: TypeAlias = Literal[
    "active", "contested", "pending_confirmation", "retracted", "plugin_revoked"
]

DEFAULT_DEVICE_PROFILE: DeviceProfile = "edge_host"

_TRIGGER_TIERS = frozenset({"hot_path", "seal_time", "idle_backfill", "lazy_read_time"})
_SUPERSEDABLE_SHARED_KINDS = frozenset({"identity_binding", "candidate_link", "entity_label"})
_ISOLATION_MODES = frozenset({"inline", "thread", "process"})
_PLUGIN_ROLES = frozenset(
    {"stream", "agent_tool", "policy", "read_policy", "embedding", "generation"}
)
_POLICY_KINDS = frozenset(
    {"span_cutter", "consolidation", "conflict_resolution", "proactive_gate", "kv_paging"}
)
_TOOL_PHASES = frozenset({"listening", "speaking"})
_DEVICE_PROFILES = frozenset({"glasses", "mobile", "edge_host"})
_BACKPRESSURE_POLICIES = frozenset({"drop_oldest", "drop_non_keyframe", "spill_wal", "reject"})
_MIME_PATTERN_RE = re.compile(r"(?:\*/\*|[!#$&^_.+0-9A-Za-z-]+/(?:\*|[!#$&^_.+0-9A-Za-z-]+))\Z")


def _validate_mime_pattern(value: object) -> str:
    if not isinstance(value, str):
        raise ValidationError("accepted_media_types entries must be MIME patterns")
    normalized = value.strip().lower()
    if _MIME_PATTERN_RE.fullmatch(normalized) is None:
        raise ValidationError(f"invalid media type pattern: {value!r}")
    return normalized


def _mime_matches(pattern: str, media_type: str) -> bool:
    if pattern == "*/*":
        return True
    if pattern.endswith("/*"):
        return media_type.split("/", 1)[0] == pattern.split("/", 1)[0]
    return pattern == media_type


_V = TypeVar("_V")


class _FrozenMapping(Mapping[str, _V], Generic[_V]):
    """Immutable, picklable string-keyed mapping for ABI boundaries and process IPC."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, _V]) -> None:
        self._data: dict[str, _V] = dict(data)

    def __getitem__(self, key: str) -> _V:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"_FrozenMapping({self._data!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented

    def __reduce__(self) -> tuple[type[_FrozenMapping[_V]], tuple[dict[str, _V]]]:
        return (_FrozenMapping, (dict(self._data),))


def _freeze_json_value(value: object, *, label: str) -> object:
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{label} must contain finite JSON values")
        return value
    if isinstance(value, Mapping):
        return _FrozenMapping(
            {
                nonempty_text(key, f"{label} key"): _freeze_json_value(item, label=label)
                for key, item in value.items()
            }
        )
    if isinstance(value, list | tuple):
        return tuple(_freeze_json_value(item, label=label) for item in value)
    raise ValidationError(f"{label} must contain JSON-compatible values")


def _freeze_json_mapping(value: Mapping[str, object], *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{label} must be a mapping")
    return _FrozenMapping(
        {
            nonempty_text(key, f"{label} key"): _freeze_json_value(item, label=label)
            for key, item in value.items()
        }
    )


def json_ready_value(value: object) -> object:
    """Convert frozen mapping/tuple structures into plain JSON-serializable Python values."""
    if isinstance(value, Mapping):
        return {str(key): json_ready_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [json_ready_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class MicArrayGeometry:
    """Physical microphone-array and camera FoV geometry for spatial DoA localization."""

    layout: Literal["circular", "linear", "custom"]
    mic_positions_m: tuple[tuple[float, float, float], ...]
    sample_rate_hz: int = 16_000
    speed_of_sound_mps: float = 343.0
    camera_fov_deg: float = 90.0
    camera_boresight_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.layout not in {"circular", "linear", "custom"}:
            raise ValidationError("layout must be 'circular', 'linear', or 'custom'")
        positions = tuple(
            (float(pos[0]), float(pos[1]), float(pos[2])) for pos in self.mic_positions_m
        )
        if len(positions) < 2:
            raise ValidationError("MicArrayGeometry requires at least 2 microphones")
        if any(not math.isfinite(coord) for pos in positions for coord in pos):
            raise ValidationError("mic_positions_m must contain finite coordinates")
        object.__setattr__(self, "mic_positions_m", positions)
        positive_int(self.sample_rate_hz, "sample_rate_hz")
        object.__setattr__(
            self,
            "speed_of_sound_mps",
            positive_finite(self.speed_of_sound_mps, "speed_of_sound_mps"),
        )
        if not (0.0 < self.camera_fov_deg <= 360.0):
            raise ValidationError("camera_fov_deg must be in (0, 360]")
        if not math.isfinite(self.camera_boresight_deg):
            raise ValidationError("camera_boresight_deg must be finite")

    @classmethod
    def desktop_circular_4mic(
        cls,
        *,
        radius_m: float = 0.045,
        sample_rate_hz: int = 16_000,
        camera_fov_deg: float = 90.0,
        camera_boresight_deg: float = 0.0,
    ) -> MicArrayGeometry:
        """Create a desktop-robot 4-mic circular array geometry (x=forward, y=left, z=up)."""
        r = positive_finite(radius_m, "radius_m")
        positions = tuple(
            (
                r * math.cos(angle),
                r * math.sin(angle),
                0.0,
            )
            for angle in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
        )
        return cls(
            layout="circular",
            mic_positions_m=positions,
            sample_rate_hz=sample_rate_hz,
            camera_fov_deg=camera_fov_deg,
            camera_boresight_deg=camera_boresight_deg,
        )

    @classmethod
    def desktop_linear_4mic(
        cls,
        *,
        spacing_m: float = 0.04,
        sample_rate_hz: int = 16_000,
        camera_fov_deg: float = 90.0,
        camera_boresight_deg: float = 0.0,
    ) -> MicArrayGeometry:
        """Create a desktop-robot 4-mic linear array along the left-right (y) axis."""
        d = positive_finite(spacing_m, "spacing_m")
        offsets = (-1.5 * d, -0.5 * d, 0.5 * d, 1.5 * d)
        positions = tuple((0.0, y, 0.0) for y in offsets)
        return cls(
            layout="linear",
            mic_positions_m=positions,
            sample_rate_hz=sample_rate_hz,
            camera_fov_deg=camera_fov_deg,
            camera_boresight_deg=camera_boresight_deg,
        )

    def is_in_fov(self, azimuth_deg: float, *, head_yaw_deg: float = 0.0) -> bool:
        """Whether a world-frame azimuth lies inside the camera horizontal field of view."""
        rel = ((azimuth_deg - head_yaw_deg - self.camera_boresight_deg + 180.0) % 360.0) - 180.0
        return abs(rel) <= self.camera_fov_deg * 0.5

    def visual_azimuth_deg(self, center_x_norm: float, *, head_yaw_deg: float = 0.0) -> float:
        """Map normalized image center x in [0, 1] (0=left, 1=right) to world azimuth deg."""
        # Convention: +azimuth is counter-clockwise (left of boresight) matching (x=fwd, y=left).
        rel_deg = (0.5 - float(center_x_norm)) * self.camera_fov_deg
        return ((self.camera_boresight_deg + head_yaw_deg + rel_deg + 180.0) % 360.0) - 180.0

    def to_metadata(self) -> dict[str, object]:
        return {
            "layout": self.layout,
            "mic_positions_m": [list(p) for p in self.mic_positions_m],
            "sample_rate_hz": self.sample_rate_hz,
            "speed_of_sound_mps": self.speed_of_sound_mps,
            "camera_fov_deg": self.camera_fov_deg,
            "camera_boresight_deg": self.camera_boresight_deg,
        }

    @classmethod
    def from_metadata(cls, data: Mapping[str, object]) -> MicArrayGeometry | None:
        raw_pos = data.get("mic_positions_m")
        if not isinstance(raw_pos, Sequence) or isinstance(raw_pos, str | bytes):
            return None
        positions: list[tuple[float, float, float]] = []
        for entry in raw_pos:
            if not isinstance(entry, Sequence) or isinstance(entry, str | bytes) or len(entry) < 3:
                return None
            x, y, z = entry[0], entry[1], entry[2]
            if (
                isinstance(x, bool)
                or not isinstance(x, int | float)
                or isinstance(y, bool)
                or not isinstance(y, int | float)
                or isinstance(z, bool)
                or not isinstance(z, int | float)
            ):
                return None
            positions.append((float(x), float(y), float(z)))
        layout_raw = data.get("layout", "custom")
        layout: Literal["circular", "linear", "custom"] = (
            "circular"
            if layout_raw == "circular"
            else "linear"
            if layout_raw == "linear"
            else "custom"
        )
        sr_raw = data.get("sample_rate_hz", 16_000)
        sr = (
            int(sr_raw)
            if isinstance(sr_raw, int | float) and not isinstance(sr_raw, bool)
            else 16_000
        )
        sos_raw = data.get("speed_of_sound_mps", 343.0)
        sos = (
            float(sos_raw)
            if isinstance(sos_raw, int | float) and not isinstance(sos_raw, bool)
            else 343.0
        )
        fov_raw = data.get("camera_fov_deg", 90.0)
        fov = (
            float(fov_raw)
            if isinstance(fov_raw, int | float) and not isinstance(fov_raw, bool)
            else 90.0
        )
        bore_raw = data.get("camera_boresight_deg", 0.0)
        bore = (
            float(bore_raw)
            if isinstance(bore_raw, int | float) and not isinstance(bore_raw, bool)
            else 0.0
        )
        return cls(
            layout=layout,
            mic_positions_m=tuple(positions),
            sample_rate_hz=sr,
            speed_of_sound_mps=sos,
            camera_fov_deg=fov,
            camera_boresight_deg=bore,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DeviceProfileConfig:
    """Runtime placement, batching, and standby policy for one target hardware envelope."""

    profile: DeviceProfile
    default_isolation: IsolationMode
    max_standby: int
    batch_window_ns: int
    backfill_rate_ms_per_s: float
    backfill_capacity_ms: float
    max_concurrency: int = 4

    def __post_init__(self) -> None:
        if self.profile not in _DEVICE_PROFILES:
            raise ValidationError("device profile must be glasses, mobile, or edge_host")
        if self.default_isolation not in _ISOLATION_MODES:
            raise ValidationError("default_isolation must be inline, thread, or process")
        non_negative_int(self.max_standby, "max_standby")
        positive_int(self.batch_window_ns, "batch_window_ns")
        non_negative_finite(self.backfill_rate_ms_per_s, "backfill_rate_ms_per_s")
        non_negative_finite(self.backfill_capacity_ms, "backfill_capacity_ms")
        positive_int(self.max_concurrency, "max_concurrency")

    @classmethod
    def for_profile(cls, profile: DeviceProfile) -> DeviceProfileConfig:
        """Return the locked V1 configuration preset for glasses, mobile, or edge_host."""
        if profile == "glasses":
            return cls(
                profile="glasses",
                default_isolation="thread",
                max_standby=0,
                batch_window_ns=1_000_000_000,
                backfill_rate_ms_per_s=0.0,
                backfill_capacity_ms=0.0,
                max_concurrency=2,
            )
        if profile == "mobile":
            return cls(
                profile="mobile",
                default_isolation="thread",
                max_standby=0,
                batch_window_ns=1_000_000_000,
                backfill_rate_ms_per_s=150.0,
                backfill_capacity_ms=1_000.0,
                max_concurrency=4,
            )
        if profile == "edge_host":
            return cls(
                profile="edge_host",
                default_isolation="thread",
                max_standby=1,
                batch_window_ns=1_000_000_000,
                backfill_rate_ms_per_s=200.0,
                backfill_capacity_ms=2_000.0,
                max_concurrency=8,
            )
        raise ValidationError("device profile must be glasses, mobile, or edge_host")


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolSpec:
    """Declarative contract for an async agent-callable tool exposed by any plugin."""

    name: str
    description: str
    input_schema: Mapping[str, object]
    latency_sla_ms: int = 500
    allowed_phases: frozenset[ToolPhase] = frozenset({"listening", "speaking"})
    mutates_state: bool = False
    cost_units: float = 1.0
    always_visible: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", nonempty_text(self.name, "tool name"))
        object.__setattr__(self, "description", nonempty_text(self.description, "tool description"))
        if not isinstance(self.input_schema, Mapping):
            raise ValidationError("ToolSpec.input_schema must be a mapping")
        object.__setattr__(
            self,
            "input_schema",
            _freeze_json_mapping(self.input_schema, label="ToolSpec.input_schema"),
        )
        positive_int(self.latency_sla_ms, "latency_sla_ms")
        phases = frozenset(self.allowed_phases)
        if not phases or any(phase not in _TOOL_PHASES for phase in phases):
            raise ValidationError(
                "ToolSpec.allowed_phases must be non-empty valid ToolPhase values"
            )
        object.__setattr__(self, "allowed_phases", phases)
        strict_bool(self.mutates_state, "mutates_state")
        object.__setattr__(self, "cost_units", positive_finite(self.cost_units, "tool cost_units"))
        strict_bool(self.always_visible, "always_visible")


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentToolContext:
    """Runtime context handed to AgentToolPlugin.invoke_tool() calls."""

    memory: object
    stream_id: str
    active_unit_index: int | None = None
    span_lookup: Callable[[str], object] | None = None
    phase: ToolPhase = "listening"
    metadata: Mapping[str, object] = field(default_factory=dict)
    cancel_event: threading.Event | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stream_id", nonempty_text(self.stream_id, "stream_id"))
        if self.active_unit_index is not None:
            non_negative_int(self.active_unit_index, "active_unit_index")
        if self.phase not in _TOOL_PHASES:
            raise ValidationError("phase must be 'listening' or 'speaking'")


_VIEW_INTERNALS = frozenset({"_caller_plugin_id", "_caller_plugin_version", "_memory"})


def _unwrap_tool_memory_view(view: AgentToolMemoryView) -> object:
    """Internal kernel helper to unwrap the backing Memory of an AgentToolMemoryView."""
    return object.__getattribute__(view, "_memory")


class AgentToolMemoryView:
    """Restricted read and validated-write capability handle exposed to AgentToolPlugins.

    Prevents untrusted tool plugins from registering/unregistering plugins, mutating
    runtime policies, spoofing plugin provenance, or touching private kernel attributes.
    """

    __slots__ = ("_caller_plugin_id", "_caller_plugin_version", "_memory")

    def __init__(
        self,
        memory: object,
        *,
        caller_plugin_id: str | None = None,
        caller_plugin_version: str = "1.0.0",
    ) -> None:
        object.__setattr__(self, "_memory", memory)
        object.__setattr__(
            self,
            "_caller_plugin_id",
            None if caller_plugin_id is None else nonempty_text(caller_plugin_id, "plugin_id"),
        )
        object.__setattr__(
            self,
            "_caller_plugin_version",
            nonempty_text(caller_plugin_version, "plugin_version"),
        )

    def __getattribute__(self, name: str) -> object:
        if name in _VIEW_INTERNALS or (name.startswith("_") and not name.startswith("__")):
            raise AttributeError(f"AgentToolMemoryView blocks access to attribute {name!r}")
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> object:
        if name.startswith("_") or name in {
            "register_plugin",
            "unregister_plugin",
            "register_read_policy",
            "close",
            "inject_counter_evidence",
        }:
            raise AttributeError(f"AgentToolMemoryView denies access to {name!r}")
        allowed = {
            "add",
            "search",
            "search_context",
            "ask",
            "ask_context",
            "associative_recall",
            "zoom_evidence_span",
            "query_claims",
            "get_claims_by_ids",
            "claim_view",
            "entity_clusters",
            "boost_span_salience",
            "list_plugins",
            "load_evidence_window",
            "run_plugin_on_span",
            "capabilities",
            "stats",
        }
        if name not in allowed:
            raise AttributeError(f"AgentToolMemoryView denies access to {name!r}")
        return getattr(object.__getattribute__(self, "_memory"), name)

    def inject_counter_evidence(
        self,
        plugin_id: str,
        target_claim_ids: Sequence[str],
        *,
        replacement_drafts: Sequence[ClaimDraft] = (),
        reason: str = "contradiction",
        known_at_ns: int | None = None,
    ) -> object:
        """Forward counter-evidence pinned to the authenticated caller plugin identity."""
        mem = object.__getattribute__(self, "_memory")
        caller_id = object.__getattribute__(self, "_caller_plugin_id")
        pinned_id = caller_id or plugin_id
        claim_graph = getattr(mem, "_claim_graph", None)
        if claim_graph is not None and callable(
            getattr(claim_graph, "inject_counter_evidence", None)
        ):
            return claim_graph.inject_counter_evidence(
                pinned_id,
                target_claim_ids,
                replacement_drafts,
                reason=reason,
                known_at_ns=known_at_ns,
                trusted_authority=False,
            )
        inject_fn = getattr(mem, "inject_counter_evidence", None)
        if not callable(inject_fn):
            raise ValidationError("memory handle does not expose inject_counter_evidence")
        return inject_fn(
            pinned_id,
            target_claim_ids,
            replacement_drafts=replacement_drafts,
            reason=reason,
            known_at_ns=known_at_ns,
        )

    def append_validated_claims(
        self,
        plugin_id: str,
        plugin_version: str,
        drafts: Sequence[ClaimDraft],
        *,
        known_at_ns: int | None = None,
    ) -> tuple[ClaimView, ...]:
        """Append claims through ClaimGraph pinned to the authenticated caller identity."""
        mem = object.__getattribute__(self, "_memory")
        caller_id = object.__getattribute__(self, "_caller_plugin_id")
        caller_ver = object.__getattribute__(self, "_caller_plugin_version")
        cg = getattr(mem, "_claim_graph", None)
        if cg is None:
            raise ValidationError("memory handle does not expose ClaimGraph")
        effective_id = caller_id or plugin_id
        effective_ver = caller_ver if caller_id is not None else plugin_version
        return cg.append_claims(  # type: ignore[no-any-return]
            effective_id, effective_ver, drafts, known_at_ns=known_at_ns
        )

    def invoke_stream_probe(
        self,
        plugin_id: str,
        plugin_input: PluginInput,
        *,
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[bool, PluginOutput | None, PluginExecutionResult]:
        """Invoke a stream plugin through PluginRuntime (never directly)."""
        runtime = getattr(object.__getattribute__(self, "_memory"), "_plugin_runtime", None)
        if runtime is None:
            raise ValidationError("memory handle does not expose PluginRuntime")
        res: PluginExecutionResult = runtime.invoke(plugin_id, tier, plugin_input)
        return res.ok, res.output, res

    def active_capability_plugins(self, capability: str) -> tuple[PluginManifest, ...]:
        """Return manifests for active stream plugins declaring ``capability``."""
        runtime = getattr(object.__getattribute__(self, "_memory"), "_plugin_runtime", None)
        if runtime is None:
            return ()
        return runtime.plugins_by_capability(capability)  # type: ignore[no-any-return]

    def invoke_capability_probes(
        self,
        capability: str,
        plugin_input: PluginInput,
        *,
        tier: TriggerTier = "lazy_read_time",
    ) -> tuple[PluginExecutionResult, ...]:
        """Invoke every active stream plugin declaring ``capability`` via PluginRuntime."""
        runtime = getattr(object.__getattribute__(self, "_memory"), "_plugin_runtime", None)
        if runtime is None:
            return ()
        results: list[PluginExecutionResult] = []
        for manifest in runtime.plugins_by_capability(capability):
            if manifest.role != "stream" or tier not in manifest.trigger_tiers:
                continue
            res: PluginExecutionResult = runtime.invoke(manifest.plugin_id, tier, plugin_input)
            results.append(res)
        return tuple(results)

    def get_span(self, span_id: str) -> object | None:
        """Fetch an immutable EventSpan header without exposing mutable internals."""
        axis = getattr(object.__getattribute__(self, "_memory"), "_evidence_axis", None)
        return None if axis is None else axis.get_span(span_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginManifest:
    """Declarative capability, trigger, media, and fault-isolation contract for one plugin."""

    plugin_id: str
    version: str
    capabilities: frozenset[str]
    accepted_media_types: frozenset[str]
    trigger_tiers: frozenset[TriggerTier]
    isolation: IsolationMode = "thread"
    timeout_ms: int = 500
    max_concurrency: int = 2
    cost_units: float = 1.0
    embedding_space_id: str | None = None
    max_standby: int = 0
    role: PluginRole = "stream"
    depends_on_capabilities: frozenset[str] = frozenset()
    produces_predicates: frozenset[str] = frozenset()
    tool_specs: tuple[ToolSpec, ...] = ()
    policy_kind: PolicyKind | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "plugin_id", nonempty_text(self.plugin_id, "plugin_id"))
        object.__setattr__(self, "version", nonempty_text(self.version, "plugin version"))
        caps = frozenset(nonempty_text(cap, "capability") for cap in self.capabilities)
        if not caps:
            raise ValidationError("plugin manifest requires at least one capability")
        object.__setattr__(self, "capabilities", caps)
        patterns = frozenset(_validate_mime_pattern(item) for item in self.accepted_media_types)
        if not patterns:
            raise ValidationError("plugin manifest requires at least one accepted media type")
        object.__setattr__(self, "accepted_media_types", patterns)
        tiers = frozenset(self.trigger_tiers)
        if not tiers or any(tier not in _TRIGGER_TIERS for tier in tiers):
            raise ValidationError("plugin trigger_tiers must be non-empty valid TriggerTier values")
        object.__setattr__(self, "trigger_tiers", tiers)
        if self.isolation not in _ISOLATION_MODES:
            raise ValidationError("plugin isolation must be inline, thread, or process")
        positive_int(self.timeout_ms, "plugin timeout_ms")
        positive_int(self.max_concurrency, "plugin max_concurrency")
        object.__setattr__(
            self, "cost_units", positive_finite(self.cost_units, "plugin cost_units")
        )
        object.__setattr__(
            self,
            "embedding_space_id",
            optional_text(self.embedding_space_id, "embedding_space_id"),
        )
        non_negative_int(self.max_standby, "plugin max_standby")
        if self.role not in _PLUGIN_ROLES:
            raise ValidationError(
                "plugin role must be stream, agent_tool, policy, read_policy, embedding, or generation"
            )
        if self.policy_kind is not None and self.policy_kind not in _POLICY_KINDS:
            raise ValidationError(f"invalid policy_kind: {self.policy_kind!r}")
        if self.role == "policy" and self.policy_kind is None:
            raise ValidationError("policy plugins must declare policy_kind")
        specs = tuple(self.tool_specs)
        for spec in specs:
            if not isinstance(spec, ToolSpec):
                raise ValidationError("tool_specs entries must be ToolSpec instances")
        object.__setattr__(self, "tool_specs", specs)
        dep_caps = frozenset(
            nonempty_text(cap, "depends_on_capability") for cap in self.depends_on_capabilities
        )
        object.__setattr__(self, "depends_on_capabilities", dep_caps)
        preds = frozenset(
            nonempty_text(pred, "produces_predicate") for pred in self.produces_predicates
        )
        object.__setattr__(self, "produces_predicates", preds)

    def with_tool_specs(self, tool_specs: Sequence[ToolSpec]) -> PluginManifest:
        """Return a copy of this manifest declaring additional or replacement ToolSpecs."""
        return replace(self, tool_specs=tuple(tool_specs))

    def accepts_media_type(self, media_type: str) -> bool:
        """Whether this plugin accepts the normalized concrete MIME type."""
        normalized = open_media_type(media_type)
        return any(_mime_matches(pattern, normalized) for pattern in self.accepted_media_types)


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamFrame:
    """One dual-clock raw frame for EvidenceAxis (supports point events and packed sensors)."""

    stream_id: str
    channel_id: str
    mono_ns: int
    wall_utc_ns: int
    media_type: str
    payload: bytes
    mono_end_ns: int | None = None
    sample_count: int = 0
    axis_count: int = 0
    sample_rate_hz: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "stream_id", nonempty_text(self.stream_id, "stream_id"))
        object.__setattr__(self, "channel_id", nonempty_text(self.channel_id, "channel_id"))
        non_negative_int(self.mono_ns, "mono_ns")
        non_negative_int(self.wall_utc_ns, "wall_utc_ns")
        end_ns = self.mono_ns if self.mono_end_ns is None else self.mono_end_ns
        non_negative_int(end_ns, "mono_end_ns")
        if end_ns < self.mono_ns:
            raise ValidationError("mono_end_ns must be >= mono_ns")
        object.__setattr__(self, "mono_end_ns", end_ns)
        object.__setattr__(self, "media_type", open_media_type(self.media_type))
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValidationError("StreamFrame payload must be non-empty bytes")
        non_negative_int(self.sample_count, "sample_count")
        non_negative_int(self.axis_count, "axis_count")
        if self.sample_rate_hz is not None:
            object.__setattr__(
                self,
                "sample_rate_hz",
                positive_finite(self.sample_rate_hz, "sample_rate_hz"),
            )
        if self.sample_count > 0:
            positive_int(self.axis_count, "axis_count")
            if len(self.payload) != self.sample_count * self.axis_count * 4:
                raise ValidationError("packed float32 sensor payload byte size mismatch")
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, label="StreamFrame metadata"),
        )

    @classmethod
    def from_samples(
        cls,
        *,
        stream_id: str,
        channel_id: str,
        mono_ns: int,
        wall_utc_ns: int,
        media_type: str,
        samples: NDArray[np.float32] | NDArray[np.float64] | Sequence[Sequence[float]],
        sample_rate_hz: float,
        metadata: Mapping[str, object] | None = None,
    ) -> StreamFrame:
        """Pack a 1D/2D numeric sample matrix into a little-endian float32 StreamFrame."""
        rate = positive_finite(sample_rate_hz, "sample_rate_hz")
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValidationError("samples must be a non-empty 1D or 2D numeric array")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("samples must contain only finite numbers")
        n_samples, n_axes = int(arr.shape[0]), int(arr.shape[1])
        packed = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        step_ns = round((n_samples - 1) * 1_000_000_000 / rate)
        return cls(
            stream_id=stream_id,
            channel_id=channel_id,
            mono_ns=mono_ns,
            wall_utc_ns=wall_utc_ns,
            media_type=media_type,
            payload=packed,
            mono_end_ns=mono_ns + step_ns,
            sample_count=n_samples,
            axis_count=n_axes,
            sample_rate_hz=rate,
            metadata={} if metadata is None else metadata,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelSlice:
    """Read-only aligned channel slice returned by EvidenceAxis and passed to plugins."""

    channel_id: str
    media_type: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    wall_end_ns: int
    blob_ids: tuple[str, ...] = ()
    sample_count: int = 0
    axis_count: int = 0
    samples_bytes: bytes = b""
    wall_ns_bytes: bytes = b""
    rollup: Mapping[str, object] | None = None

    def samples_array(self) -> NDArray[np.float32]:
        """Return a read-only `(sample_count, axis_count)` float32 view of packed samples."""
        if self.sample_count == 0 or self.axis_count == 0 or not self.samples_bytes:
            return np.empty((0, self.axis_count), dtype=np.float32)
        return np.frombuffer(self.samples_bytes, dtype="<f4").reshape(
            self.sample_count, self.axis_count
        )

    def wall_ns_array(self) -> NDArray[np.int64]:
        """Return a read-only 1D int64 view of monotonically corrected wall timestamps."""
        if self.sample_count == 0 or not self.wall_ns_bytes:
            return np.empty((0,), dtype=np.int64)
        return np.frombuffer(self.wall_ns_bytes, dtype="<i8")


@dataclass(frozen=True, slots=True, kw_only=True)
class EventSpan:
    """Immutable sealed raw window metadata on the EvidenceAxis."""

    span_id: str
    stream_id: str
    mono_start_ns: int
    mono_end_ns: int
    wall_start_ns: int
    wall_end_ns: int
    retention_tier: RetentionTier = RetentionTier.HOT
    consolidated: bool = False
    created_at_ns: int = 0
    blob_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaimView:
    """Immutable read-only claim snapshot exposed in PluginInput.existing_claims."""

    claim_id: str
    kind: str
    subject_id: str
    predicate: str
    object_value: object
    plugin_id: str
    plugin_version: str
    confidence: float
    evidence_refs: tuple[str, ...]
    valid_from_ns: int
    valid_until_ns: int | None
    known_at_ns: int
    status: ClaimStatus
    epoch: int
    event_time_ns: int | None = None


Claim: TypeAlias = ClaimView


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaimDraft:
    """Untrusted claim proposal returned by a plugin before boundary validation."""

    kind: str
    subject_id: str
    predicate: str
    object_value: object
    confidence: float
    evidence_refs: tuple[str, ...]
    valid_from_ns: int
    valid_until_ns: int | None = None
    event_time_ns: int | None = None
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", nonempty_text(self.kind, "claim kind"))
        object.__setattr__(self, "subject_id", nonempty_text(self.subject_id, "claim subject_id"))
        object.__setattr__(self, "predicate", nonempty_text(self.predicate, "claim predicate"))
        object.__setattr__(
            self,
            "object_value",
            _freeze_json_value(self.object_value, label="claim object_value"),
        )
        object.__setattr__(self, "confidence", unit_interval(self.confidence, "claim confidence"))
        refs = tuple(nonempty_text(ref, "evidence_ref") for ref in self.evidence_refs)
        if not refs:
            raise ValidationError("claim draft requires at least one evidence_ref")
        object.__setattr__(self, "evidence_refs", refs)
        non_negative_int(self.valid_from_ns, "claim valid_from_ns")
        if self.event_time_ns is not None:
            non_negative_int(self.event_time_ns, "claim event_time_ns")
        if self.valid_until_ns is not None:
            non_negative_int(self.valid_until_ns, "claim valid_until_ns")
            if self.valid_until_ns < self.valid_from_ns:
                raise ValidationError("claim valid_until_ns must be >= valid_from_ns")
        deps = tuple(nonempty_text(dep, "depends_on") for dep in self.depends_on)
        object.__setattr__(self, "depends_on", deps)


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginDerivedView:
    """Rebuildable plugin-emitted retrieval view tied to one span and evidence refs."""

    kind: str
    text: str
    evidence_refs: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", nonempty_text(self.kind, "derived view kind"))
        object.__setattr__(self, "text", nonempty_text(self.text, "derived view text"))
        refs = tuple(nonempty_text(ref, "derived view evidence_ref") for ref in self.evidence_refs)
        object.__setattr__(self, "evidence_refs", refs)
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, label="PluginDerivedView metadata"),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginInput:
    """Read-only context slice supplied by the microkernel to an OmniPlugin."""

    span_id: str
    mono_window_ns: tuple[int, int]
    wall_window_ns: tuple[int, int]
    channel_slices: Mapping[str, ChannelSlice]
    env_bucket: str = "default"
    existing_claims: tuple[ClaimView, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "span_id", nonempty_text(self.span_id, "span_id"))
        object.__setattr__(self, "env_bucket", nonempty_text(self.env_bucket, "env_bucket"))
        if len(self.mono_window_ns) != 2 or self.mono_window_ns[1] < self.mono_window_ns[0]:
            raise ValidationError("mono_window_ns must be an ordered (start, end) pair")
        if len(self.wall_window_ns) != 2:
            raise ValidationError("wall_window_ns must be a (start, end) pair")
        object.__setattr__(self, "channel_slices", _FrozenMapping(dict(self.channel_slices)))
        object.__setattr__(self, "existing_claims", tuple(self.existing_claims))

    def allowed_evidence_refs(self) -> frozenset[str]:
        """Return every span, channel, blob, and claim ID eligible as evidence_refs."""
        refs: set[str] = {self.span_id}
        for channel_id, sl in self.channel_slices.items():
            refs.add(channel_id)
            refs.add(f"{self.span_id}:{channel_id}")
            refs.update(sl.blob_ids)
        for claim in self.existing_claims:
            refs.add(claim.claim_id)
        return frozenset(refs)


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginOutput:
    """Typed output produced by one plugin invocation before kernel boundary validation."""

    claims: tuple[ClaimDraft, ...] = ()
    surprise_signal: float | None = None
    derived_views: tuple[PluginDerivedView, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "claims", tuple(self.claims))
        object.__setattr__(self, "derived_views", tuple(self.derived_views))
        if self.surprise_signal is not None:
            if (
                isinstance(self.surprise_signal, bool)
                or not isinstance(self.surprise_signal, int | float)
                or not math.isfinite(self.surprise_signal)
            ):
                raise ValidationError("surprise_signal must be a finite number")
            clamped = max(0.0, min(100.0, float(self.surprise_signal)))
            object.__setattr__(self, "surprise_signal", clamped)

    @property
    def is_empty(self) -> bool:
        """Whether the plugin emitted no claims, no surprise signal, and no derived views."""
        return not self.claims and self.surprise_signal is None and not self.derived_views


def _validate_supersedes_claim_ids(
    draft: ClaimDraft,
    active_claims: Mapping[str, ClaimView],
    expected_plugin_id: str | None,
) -> None:
    if (
        not isinstance(draft.object_value, Mapping)
        or "supersedes_claim_ids" not in draft.object_value
    ):
        return
    raw_supersedes = draft.object_value["supersedes_claim_ids"]
    if (
        isinstance(raw_supersedes, str | bytes | bytearray)
        or not isinstance(raw_supersedes, Sequence)
        or not raw_supersedes
    ):
        raise ValidationError(
            "claim supersedes_claim_ids must be a non-empty sequence of claim IDs"
        )
    for target_id in raw_supersedes:
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValidationError("claim supersedes_claim_ids entries must be non-empty strings")
        target = active_claims.get(target_id)
        if target is None:
            raise ValidationError(
                f"claim supersedes_claim_ids references non-active or unknown claim: {target_id!r}"
            )
        same_author = expected_plugin_id is not None and target.plugin_id == expected_plugin_id
        if not same_author and target.kind not in _SUPERSEDABLE_SHARED_KINDS:
            raise ValidationError(
                f"plugin {expected_plugin_id or '<unknown>'} cannot supersede claim "
                f"{target_id!r} of kind {target.kind!r} authored by {target.plugin_id!r}"
            )


def validate_plugin_output(
    output: object,
    plugin_input: PluginInput,
    *,
    plugin_id: str | None = None,
    allowed_predicates: frozenset[str] = frozenset(),
) -> PluginOutput:
    """Validate untrusted plugin output against input evidence and active dependencies."""
    if not isinstance(output, PluginOutput):
        raise ValidationError("plugin must return a PluginOutput instance")
    expected_plugin_id = None if plugin_id is None else nonempty_text(plugin_id, "plugin_id")
    allowed = plugin_input.allowed_evidence_refs()
    active_claims = {
        claim.claim_id: claim for claim in plugin_input.existing_claims if claim.status == "active"
    }
    for draft in output.claims:
        if not isinstance(draft, ClaimDraft):
            raise ValidationError("plugin claims must be ClaimDraft instances")
        if allowed_predicates and draft.predicate not in allowed_predicates:
            raise ValidationError(
                f"claim predicate {draft.predicate!r} is outside manifest produces_predicates"
            )
        missing_refs = [ref for ref in draft.evidence_refs if ref not in allowed]
        if missing_refs:
            raise ValidationError(f"claim references unknown evidence_refs: {missing_refs}")
        bad_deps = [dep for dep in draft.depends_on if dep not in active_claims]
        if bad_deps:
            raise ValidationError(f"claim depends_on non-active or unknown claims: {bad_deps}")
        _validate_supersedes_claim_ids(draft, active_claims, expected_plugin_id)
    for view in output.derived_views:
        if not isinstance(view, PluginDerivedView):
            raise ValidationError("plugin derived_views must be PluginDerivedView instances")
        missing_refs = [ref for ref in view.evidence_refs if ref not in allowed]
        if missing_refs:
            raise ValidationError(f"derived view references unknown evidence_refs: {missing_refs}")
    return output


@runtime_checkable
class OmniPlugin(Protocol):
    """Unified interface implemented by built-in and external SenseMem plugins."""

    @property
    def manifest(self) -> PluginManifest: ...

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadCandidate:
    """Typed read candidate snapshot passed directly to ReadPolicyPlugin."""

    span_id: str
    dense_score: float = 0.0
    lexical_score: float = 0.0
    salience: float = 0.0
    matched_axes: tuple[str, ...] = ()
    summary: str = ""
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "span_id", nonempty_text(self.span_id, "candidate span_id"))


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadContext:
    """Read-only typed context passed to ReadPolicyPlugin.rank()."""

    query_text: str
    candidates: tuple[ReadCandidate, ...]
    limit: int = 10
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        positive_int(self.limit, "read context limit")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, label="ReadContext metadata"),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadProposal:
    """Typed ranking proposal returned by ReadPolicyPlugin.rank()."""

    ranked_scores: tuple[tuple[str, float], ...]
    expanded_query: str | None = None

    def __post_init__(self) -> None:
        normalized: list[tuple[str, float]] = []
        for span_id, score in self.ranked_scores:
            sid = nonempty_text(span_id, "ranked span_id")
            if (
                isinstance(score, bool)
                or not isinstance(score, int | float)
                or not math.isfinite(score)
            ):
                raise ValidationError("ranked score must be a finite number")
            normalized.append((sid, float(score)))
        object.__setattr__(self, "ranked_scores", tuple(normalized))
        object.__setattr__(
            self,
            "expanded_query",
            optional_text(self.expanded_query, "expanded_query"),
        )


@runtime_checkable
class ReadPolicyPlugin(Protocol):
    """Typed read-side query/ranking plugin hosted by the same PluginRuntime."""

    @property
    def manifest(self) -> PluginManifest: ...

    def rank(self, context: ReadContext) -> ReadProposal: ...

    def close(self) -> None: ...


@runtime_checkable
class EmbeddingPlugin(Protocol):
    """Unified embedding plugin hosted by PluginRuntime (role='embedding')."""

    @property
    def manifest(self) -> PluginManifest: ...

    @property
    def embedding_dimension(self) -> int: ...

    @property
    def embedding_space_id(self) -> str: ...

    def embed(
        self, items: Sequence[object], *, task: str = "document"
    ) -> tuple[tuple[float, ...], ...]: ...

    def close(self) -> None: ...


@runtime_checkable
class GenerationPlugin(Protocol):
    """Unified answer-generation plugin hosted by PluginRuntime (role='generation')."""

    @property
    def manifest(self) -> PluginManifest: ...

    def generate(
        self, prompt: object, hits: Sequence[object], *, answer_policy: str = "strict"
    ) -> object: ...

    def close(self) -> None: ...


@runtime_checkable
class AgentToolPlugin(Protocol):
    """Unified agent-callable tool plugin invoked asynchronously by duplex/agentic models."""

    @property
    def manifest(self) -> PluginManifest: ...

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]: ...

    def close(self) -> None: ...


@runtime_checkable
class PolicyPlugin(Protocol):
    """Base protocol for pluggable kernel and duplex control policies."""

    @property
    def manifest(self) -> PluginManifest: ...

    @property
    def policy_kind(self) -> PolicyKind: ...

    def close(self) -> None: ...


@runtime_checkable
class SpanCutterPolicy(PolicyPlugin, Protocol):
    """Pluggable streaming span segmentation policy."""

    def observe(
        self, frame: StreamFrame, *, surprise_signal: float | None = None
    ) -> tuple[int, int] | None: ...

    def is_gyro_shaking(self, stream_id: str) -> bool: ...


@runtime_checkable
class ConsolidationIndex(Protocol):
    """Structural contract for bounded-memory consolidation & reinstatement indexes."""

    @property
    def max_causes(self) -> int: ...

    @property
    def dimension(self) -> int: ...

    def cause_of(self, item_id: str) -> int | None: ...

    def span_cause_of(self, span_id: str) -> int | None: ...

    def transition_affinity(self, from_cause: int, to_cause: int) -> float: ...

    def ingest(
        self,
        item_id: str,
        vector: Sequence[float] | NDArray[np.float32] | NDArray[np.float64],
        *,
        occurred_at_ns: int,
        upsert: bool = False,
    ) -> int: ...

    def rebuild(
        self,
        items: Iterable[
            tuple[str, Sequence[float] | NDArray[np.float32] | NDArray[np.float64], int]
        ],
    ) -> int: ...

    def reinstate(
        self,
        query_vector: Sequence[float] | NDArray[np.float32] | NDArray[np.float64],
        *,
        page_budget: int,
        limit: int,
        thread_chronologically: bool = True,
    ) -> object: ...

    def remove(self, item_ids: Iterable[str]) -> int: ...

    def clear(self) -> None: ...


@runtime_checkable
class ConsolidationHit(Protocol):
    """One reinstated item returned by a ConsolidationIndex."""

    @property
    def item_id(self) -> str: ...

    @property
    def score(self) -> float: ...


@runtime_checkable
class ConsolidationResult(Protocol):
    """Result object returned by ConsolidationIndex.reinstate()."""

    @property
    def items(self) -> Sequence[ConsolidationHit]: ...


@runtime_checkable
class ConsolidationPolicy(PolicyPlugin, Protocol):
    """Pluggable bounded-memory consolidation and reinstatement policy."""

    def create_index(self, *, dimension: int) -> object: ...


@runtime_checkable
class ConflictPolicy(PolicyPlugin, Protocol):
    """Pluggable ClaimGraph conflict resolution tier classifier."""

    def classify(self, kind: str, predicate: str) -> ConflictPolicyTier: ...


@runtime_checkable
class ProactiveGatePolicy(PolicyPlugin, Protocol):
    """Pluggable phase-aware Value-of-Information notification gate."""

    def evaluate(
        self,
        *,
        phase: str,
        salience: float,
        unit_index: int | None,
        dedup_key: str | None = None,
        bypass_cooldown: bool = False,
        defer_when_speaking: bool = True,
    ) -> tuple[bool, str, bool]: ...


@runtime_checkable
class KVPagingPolicy(PolicyPlugin, Protocol):
    """Pluggable active KV residency eviction ordering policy."""

    def select_evictions(
        self,
        active_units: Sequence[tuple[int, int, float]],
        *,
        total_tokens: int,
        low_tokens: int,
    ) -> tuple[int, ...]: ...


RuntimePlugin: TypeAlias = (
    OmniPlugin
    | AgentToolPlugin
    | PolicyPlugin
    | ReadPolicyPlugin
    | EmbeddingPlugin
    | GenerationPlugin
)


@dataclass(frozen=True, slots=True, kw_only=True)
class BreakerSnapshot:
    """Persistent fault-isolation state for one registered plugin."""

    plugin_id: str
    state: BreakerStatus
    consecutive_failures: int
    opened_at_ns: int | None
    total_calls: int
    total_timeouts: int
    latency_ewma_ms: float


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginExecutionResult:
    """Outcome of running one plugin through PluginRuntime (never leaks raw exceptions)."""

    plugin_id: str
    version: str
    tier: TriggerTier
    ok: bool
    output: PluginOutput | None
    error_code: str | None = None
    error_detail: str | None = None
    elapsed_ms: float = 0.0
    breaker_state: BreakerStatus = "closed"
    killed_on_timeout: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ClockReport:
    """Per-stream dual-clock telemetry reported by EvidenceAxis."""

    stream_id: str
    max_mono_ns: int
    watermark_ns: int
    clock_jumps: int
    late_frames: int


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceFlushReport:
    """Exact durable commit watermarks returned by EvidenceAxis.flush()."""

    sensor_chunks_committed: int
    blobs_committed: int
    durable_watermarks_ns: Mapping[str, int]

    def __post_init__(self) -> None:
        strict_bool(self.sensor_chunks_committed >= 0, "sensor_chunks_committed")
        object.__setattr__(
            self,
            "durable_watermarks_ns",
            _FrozenMapping(dict(self.durable_watermarks_ns)),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReduceStats:
    """Bounded local reduction telemetry from ClaimGraph."""

    keys_reduced: int
    clusters_reduced: int
    claims_read: int
    epoch: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RevocationReport:
    """Result of local BFS plugin revocation or counter-evidence rollback."""

    revoked_claim_ids: tuple[str, ...]
    contested_claim_ids: tuple[str, ...]
    retracted_claim_ids: tuple[str, ...]
    reduce_stats: ReduceStats


@dataclass(frozen=True, slots=True, kw_only=True)
class AssociativeQuery:
    """Four-axis (semantic x temporal x spatiotemporal context x entity) recall query.

    Allows zero-keyword queries whenever at least one spatiotemporal, entity, or temporal cue
    is supplied.
    """

    text: str = ""
    embedding: tuple[float, ...] | None = None
    mono_from_ns: int | None = None
    mono_until_ns: int | None = None
    place: str | None = None
    trajectory: tuple[str, str] | None = None
    activity: str | None = None
    co_present_entities: frozenset[str] = frozenset()
    entity_ids: frozenset[str] = frozenset()
    limit: int = 10
    deadline_ms: float | None = None
    max_tier: RecallTier = "L2"
    include_history: bool = False
    temporal_mode: TemporalQueryMode = "current"
    valid_at_ns: int | None = None
    known_at_ns: int | None = None
    voi_zoom_threshold: float = 0.35

    def _validate_temporal_and_budget(self) -> None:
        positive_int(self.limit, "query limit")
        if self.deadline_ms is not None:
            object.__setattr__(
                self,
                "deadline_ms",
                positive_finite(self.deadline_ms, "deadline_ms"),
            )
        if self.max_tier not in {"L0", "L1", "L2", "L3"}:
            raise ValidationError("max_tier must be 'L0', 'L1', 'L2', or 'L3'")
        object.__setattr__(
            self, "include_history", strict_bool(self.include_history, "include_history")
        )
        if self.temporal_mode not in {
            "current",
            "as_of_valid",
            "as_of_known",
            "trajectory",
            "contested",
        }:
            raise ValidationError(
                "temporal_mode must be 'current', 'as_of_valid', 'as_of_known', 'trajectory', or 'contested'"
            )
        if self.valid_at_ns is not None:
            non_negative_int(self.valid_at_ns, "valid_at_ns")
        if self.known_at_ns is not None:
            non_negative_int(self.known_at_ns, "known_at_ns")
        object.__setattr__(
            self,
            "voi_zoom_threshold",
            unit_interval(self.voi_zoom_threshold, "voi_zoom_threshold"),
        )
        if self.mono_from_ns is not None:
            non_negative_int(self.mono_from_ns, "mono_from_ns")
        if self.mono_until_ns is not None:
            non_negative_int(self.mono_until_ns, "mono_until_ns")
        if (
            self.mono_from_ns is not None
            and self.mono_until_ns is not None
            and self.mono_until_ns < self.mono_from_ns
        ):
            raise ValidationError("mono_until_ns must be >= mono_from_ns")

    def __post_init__(self) -> None:
        self._validate_temporal_and_budget()
        if self.embedding is not None:
            vec = tuple(float(v) for v in self.embedding)
            if not vec or any(not math.isfinite(v) for v in vec):
                raise ValidationError("query embedding must contain finite floats")
            object.__setattr__(self, "embedding", vec)
        object.__setattr__(self, "place", optional_text(self.place, "query place"))
        object.__setattr__(self, "activity", optional_text(self.activity, "query activity"))
        if self.trajectory is not None:
            if len(self.trajectory) != 2:
                raise ValidationError("query trajectory must be a (from_place, to_place) pair")
            object.__setattr__(
                self,
                "trajectory",
                (
                    nonempty_text(self.trajectory[0], "trajectory start"),
                    nonempty_text(self.trajectory[1], "trajectory end"),
                ),
            )
        object.__setattr__(
            self,
            "co_present_entities",
            frozenset(
                nonempty_text(item, "co_present_entity") for item in self.co_present_entities
            ),
        )
        object.__setattr__(
            self,
            "entity_ids",
            frozenset(nonempty_text(item, "entity_id") for item in self.entity_ids),
        )
        has_cue = bool(
            self.text.strip()
            or self.embedding is not None
            or self.mono_from_ns is not None
            or self.mono_until_ns is not None
            or self.valid_at_ns is not None
            or self.known_at_ns is not None
            or self.temporal_mode != "current"
            or self.place is not None
            or self.trajectory is not None
            or self.activity is not None
            or self.co_present_entities
            or self.entity_ids
        )
        if not has_cue:
            raise ValidationError("AssociativeQuery requires at least one retrieval cue")


@dataclass(frozen=True, slots=True, kw_only=True)
class RecallHit:
    """One ranked span result from four-axis ClaimGraph associative recall."""

    span_id: str
    score: float
    matched_axes: tuple[str, ...]
    evidence_refs: tuple[str, ...] = ()
    summary: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class SalienceSnapshot:
    """Unified span salience state read by retention, backfill, and recall."""

    span_id: str
    initial_surprise: float
    boost_score: float
    access_count: int
    salience: float
    pinned: bool
    updated_at_ns: int


@dataclass(frozen=True, slots=True, kw_only=True)
class BackfillReport:
    """Outcome of bounded idle backfill execution."""

    executed: int
    succeeded: int
    failed: int
    preempted: int
    remaining: int
    budget_exhausted: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class RetentionOutcome:
    """Result of salience-aware retention evaluation under a byte budget."""

    kept_hot: tuple[str, ...]
    demoted_warm: tuple[str, ...]
    deferred_unconsolidated: tuple[str, ...]
    hot_bytes_after: int
