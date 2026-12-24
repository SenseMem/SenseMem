"""Desktop-robot Direction-of-Arrival (DoA) plugin using pure-NumPy GCC-PHAT / SRP-PHAT.

Runs lazily by default (`trigger_tiers={"lazy_read_time"}`) so quiet streams incur zero
write-path compute. Exposes `doa_localize` as an async agent-callable tool.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    AgentToolContext,
    ChannelSlice,
    ClaimDraft,
    PluginInput,
    PluginManifest,
    PluginOutput,
    ToolSpec,
    TriggerTier,
)

DOA_PLUGIN_ID = "sensemem.builtin.doa"
_EPS = 1e-10


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer")
    return value


def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValidationError(f"{name} must be a positive finite number")
    return result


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
        _positive_int(self.sample_rate_hz, "sample_rate_hz")
        object.__setattr__(
            self,
            "speed_of_sound_mps",
            _positive_finite(self.speed_of_sound_mps, "speed_of_sound_mps"),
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
        r = _positive_finite(radius_m, "radius_m")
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
        d = _positive_finite(spacing_m, "spacing_m")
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


@dataclass(frozen=True, slots=True)
class DoASourceEstimate:
    """One localized acoustic source in world coordinates."""

    azimuth_deg: float
    confidence: float
    in_fov: bool
    power_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "azimuth_deg": round(self.azimuth_deg, 2),
            "confidence": round(self.confidence, 3),
            "in_fov": self.in_fov,
            "power_ratio": round(self.power_ratio, 3),
        }


def synthesize_multichannel_tdoa(
    mono_signal: NDArray[np.float32] | NDArray[np.float64],
    geometry: MicArrayGeometry,
    azimuth_deg: float,
    *,
    head_yaw_deg: float = 0.0,
    noise_std: float = 0.0,
    seed: int = 0,
) -> NDArray[np.float32]:
    """Synthesize physically accurate fractional-delay multichannel PCM for one far-field source."""
    sig = np.asarray(mono_signal, dtype=np.float64)
    n_samples = int(sig.shape[0])
    n_mics = len(geometry.mic_positions_m)
    rel_rad = math.radians(azimuth_deg - head_yaw_deg)
    # Unit vector pointing FROM origin TOWARD the source (x=forward, y=left).
    u = np.array([math.cos(rel_rad), math.sin(rel_rad), 0.0], dtype=np.float64)
    positions = np.asarray(geometry.mic_positions_m, dtype=np.float64)
    # Sound arriving from direction u reaches mic m earlier by (pos_m . u) / c.
    delays_s = -(positions @ u) / geometry.speed_of_sound_mps
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / geometry.sample_rate_hz)
    spectrum = np.fft.rfft(sig)
    out = np.zeros((n_samples, n_mics), dtype=np.float64)
    for mic_idx in range(n_mics):
        phase = np.exp(-2j * np.pi * freqs * delays_s[mic_idx])
        out[:, mic_idx] = np.fft.irfft(spectrum * phase, n=n_samples)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        out += rng.normal(0.0, noise_std, size=out.shape)
    return out.astype(np.float32)


def _azimuth_grid(layout: str) -> NDArray[np.float64]:
    if layout == "linear":
        return np.arange(-90.0, 91.0, 1.0, dtype=np.float64)
    return np.arange(-180.0, 180.0, 1.0, dtype=np.float64)


def _srp_phat_spectrum(
    samples: NDArray[np.float64],
    geometry: MicArrayGeometry,
    *,
    azimuths_deg: NDArray[np.float64],
    frame_size: int = 512,
    hop_size: int = 256,
    min_rms: float = 0.005,
) -> tuple[NDArray[np.float64], bool]:
    n_samples, n_mics = samples.shape
    if n_mics < 2 or n_samples < 64:
        return np.zeros_like(azimuths_deg), False
    eff_frame = min(frame_size, n_samples)
    eff_hop = min(hop_size, max(1, eff_frame // 2))
    window = np.hanning(eff_frame).astype(np.float64)
    n_fft = 1 << math.ceil(math.log2(max(eff_frame * 2, 128)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / geometry.sample_rate_hz)
    # Limit to speech-informative band (120 Hz .. 4000 Hz) for crisp TDOA peaks.
    band_mask = (freqs >= 120.0) & (freqs <= min(4_000.0, geometry.sample_rate_hz * 0.48))
    band_freqs = freqs[band_mask]
    if band_freqs.size == 0:
        return np.zeros_like(azimuths_deg), False

    positions = np.asarray(geometry.mic_positions_m, dtype=np.float64)
    rads = np.radians(azimuths_deg)
    directions = np.stack([np.cos(rads), np.sin(rads), np.zeros_like(rads)], axis=1)  # (A, 3)

    srp = np.zeros(azimuths_deg.shape[0], dtype=np.float64)
    voiced_frames = 0
    accum_pairs: list[tuple[int, int, NDArray[np.complex128]]] = []
    pair_indices = [(i, j) for i in range(n_mics) for j in range(i + 1, n_mics)]
    cross_accum = [np.zeros(band_freqs.size, dtype=np.complex128) for _ in pair_indices]

    for start in range(0, n_samples - eff_frame + 1, eff_hop):
        frame = samples[start : start + eff_frame, :]
        if float(np.sqrt(np.mean(frame * frame))) < min_rms:
            continue
        voiced_frames += 1
        spectra = np.fft.rfft(frame * window[:, None], n=n_fft, axis=0)[band_mask, :]
        for p_idx, (i, j) in enumerate(pair_indices):
            cross = spectra[:, i] * np.conj(spectra[:, j])
            mag = np.abs(cross)
            cross_accum[p_idx] += cross / np.maximum(mag, _EPS)

    if voiced_frames == 0:
        return srp, False

    for p_idx, (i, j) in enumerate(pair_indices):
        accum_pairs.append((i, j, cross_accum[p_idx] / float(voiced_frames)))

    omega = (2.0 * math.pi) * band_freqs  # (F,)
    for i, j, g_ij in accum_pairs:
        delta_pos = positions[i] - positions[j]  # (3,)
        # tau_ij(theta) = t_i - t_j = -((pos_i - pos_j) . u) / c
        tau = -(directions @ delta_pos) / geometry.speed_of_sound_mps  # (A,)
        steering = np.exp(1j * np.outer(tau, omega))  # (A, F)
        srp += np.real(steering @ g_ij)

    srp /= float(len(accum_pairs))
    return srp, True


def estimate_doa(
    samples: NDArray[np.float32] | NDArray[np.float64],
    geometry: MicArrayGeometry,
    *,
    head_yaw_deg: float = 0.0,
    max_sources: int = 2,
    min_peak_separation_deg: float = 20.0,
    min_rms: float = 0.005,
) -> tuple[DoASourceEstimate, ...]:
    """Estimate top acoustic source azimuths in world degrees using SRP-PHAT."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(geometry.mic_positions_m):
        raise ValidationError(
            f"samples shape must be (N, {len(geometry.mic_positions_m)}), got {arr.shape}"
        )
    azimuths = _azimuth_grid(geometry.layout)
    srp, has_signal = _srp_phat_spectrum(arr, geometry, azimuths_deg=azimuths, min_rms=min_rms)
    if not has_signal or srp.size == 0:
        return ()

    median_val = float(np.median(srp))
    spread = float(np.std(srp)) + _EPS
    remaining = srp.copy()
    estimates: list[DoASourceEstimate] = []
    for _ in range(max(1, max_sources)):
        peak_idx = int(np.argmax(remaining))
        peak_val = float(remaining[peak_idx])
        # Reject uncorrelated diffuse noise even before emitting the first peak.
        if peak_val < 0.08 or peak_val <= median_val + 2.0 * spread:
            break
        if estimates and peak_val <= median_val + 2.5 * spread:
            break
        rel_az = float(azimuths[peak_idx])
        world_az = ((rel_az + head_yaw_deg + 180.0) % 360.0) - 180.0
        power_ratio = max(0.0, (peak_val - median_val) / spread)
        confidence = max(0.0, min(1.0, 1.0 - math.exp(-0.35 * power_ratio)))
        estimates.append(
            DoASourceEstimate(
                azimuth_deg=world_az,
                confidence=confidence,
                in_fov=geometry.is_in_fov(world_az, head_yaw_deg=head_yaw_deg),
                power_ratio=power_ratio,
            )
        )
        # Suppress neighborhood around this peak before searching for secondary sources.
        diffs = np.abs(((azimuths - rel_az + 180.0) % 360.0) - 180.0)
        remaining[diffs < min_peak_separation_deg] = -np.inf
    return tuple(estimates)


def _imu_yaw_from_slices(slices: Mapping[str, ChannelSlice]) -> float | None:
    """Extract head yaw (deg) from a `sensor/imu` slice metadata or quaternion if present."""
    for channel_id, sl in slices.items():
        if "imu" not in channel_id.casefold() and not sl.media_type.startswith("sensor/imu"):
            continue
        meta = sl.rollup if isinstance(sl.rollup, Mapping) else {}
        summary = meta.get("summary") if isinstance(meta.get("summary"), Mapping) else {}
        for container in (meta, summary):
            if not isinstance(container, Mapping):
                continue
            for key in ("head_yaw_deg", "yaw_deg"):
                raw = container.get(key)
                if isinstance(raw, int | float) and not isinstance(raw, bool):
                    return float(raw)
            quat = container.get("imu_quat")
            if (
                isinstance(quat, Sequence)
                and not isinstance(quat, str | bytes)
                and len(quat) == 4
                and all(isinstance(v, int | float) and not isinstance(v, bool) for v in quat)
            ):
                w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
                siny_cosp = 2.0 * (w * z + x * y)
                cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
                return math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return None


def _extract_array_slice(
    slices: Mapping[str, ChannelSlice],
) -> tuple[NDArray[np.float32], MicArrayGeometry | None, float] | None:
    imu_yaw = _imu_yaw_from_slices(slices)
    for sl in slices.values():
        if not sl.media_type.startswith("audio/") or sl.axis_count < 2 or not sl.samples_bytes:
            continue
        raw = np.frombuffer(sl.samples_bytes, dtype="<f4")
        usable = (raw.size // sl.axis_count) * sl.axis_count
        if usable <= 0:
            continue
        arr = raw[:usable].reshape(-1, sl.axis_count)
        meta = sl.rollup if isinstance(sl.rollup, Mapping) else {}
        summary = meta.get("summary") if isinstance(meta.get("summary"), Mapping) else {}
        geom_raw = meta.get("mic_geometry") or (
            summary.get("mic_geometry") if isinstance(summary, Mapping) else None
        )
        geometry = (
            MicArrayGeometry.from_metadata(geom_raw) if isinstance(geom_raw, Mapping) else None
        )
        if imu_yaw is not None:
            yaw = imu_yaw
        else:
            yaw_raw = meta.get("head_yaw_deg", 0.0)
            if not isinstance(yaw_raw, int | float) or isinstance(yaw_raw, bool):
                yaw_raw = summary.get("head_yaw_deg", 0.0) if isinstance(summary, Mapping) else 0.0
            yaw = (
                float(yaw_raw)
                if isinstance(yaw_raw, int | float) and not isinstance(yaw_raw, bool)
                else 0.0
            )
        return arr, geometry, yaw
    return None


class DoAPlugin:
    """Lazy-by-default desktop-robot DoA localization plugin (`OmniPlugin` + `AgentToolPlugin`)."""

    def __init__(
        self,
        *,
        geometry: MicArrayGeometry | None = None,
        trigger_tiers: frozenset[TriggerTier] = frozenset({"lazy_read_time"}),
        max_sources: int = 2,
        min_rms: float = 0.005,
    ) -> None:
        self._geometry = MicArrayGeometry.desktop_circular_4mic() if geometry is None else geometry
        self._max_sources = max(1, max_sources)
        self._min_rms = min_rms
        self._manifest = PluginManifest(
            plugin_id=DOA_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"spatial.doa"}),
            accepted_media_types=frozenset({"audio/*"}),
            trigger_tiers=trigger_tiers,
            isolation="thread",
            timeout_ms=500,
            max_concurrency=4,
            cost_units=0.5,
            role="stream",
            produces_predicates=frozenset({"doa_observed"}),
            supported_profiles=frozenset({"mobile", "edge_host"}),
            tool_specs=(
                ToolSpec(
                    name="doa_localize",
                    description=(
                        "Estimate active speaker direction-of-arrival (azimuth degrees) and "
                        "in_fov vs off_screen status from the multichannel microphone array."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "unit_start": {"type": "integer", "minimum": 0},
                            "unit_end": {"type": "integer", "minimum": 0},
                            "max_sources": {"type": "integer", "minimum": 1, "maximum": 4},
                        },
                    },
                    latency_sla_ms=150,
                    cost_units=0.5,
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def geometry(self) -> MicArrayGeometry:
        return self._geometry

    def estimate_from_slices(
        self, slices: Mapping[str, ChannelSlice]
    ) -> tuple[DoASourceEstimate, ...]:
        extracted = _extract_array_slice(slices)
        if extracted is None:
            return ()
        samples, meta_geom, head_yaw_deg = extracted
        geometry = meta_geom if meta_geom is not None else self._geometry
        if samples.shape[1] != len(geometry.mic_positions_m):
            return ()
        return estimate_doa(
            samples,
            geometry,
            head_yaw_deg=head_yaw_deg,
            max_sources=self._max_sources,
            min_rms=self._min_rms,
        )

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        estimates = self.estimate_from_slices(plugin_input.channel_slices)
        if not estimates:
            return PluginOutput()
        mono_start, mono_end = plugin_input.mono_window_ns
        claims = tuple(
            ClaimDraft(
                kind="observation",
                subject_id=plugin_input.span_id,
                predicate="doa_observed",
                object_value=est.to_dict(),
                confidence=est.confidence,
                evidence_refs=(plugin_input.span_id,),
                valid_from_ns=mono_start,
                valid_until_ns=mono_end,
            )
            for est in estimates
        )
        return PluginOutput(claims=claims)

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]:
        del tool_name
        raw_max = arguments.get("max_sources", self._max_sources)
        max_src = (
            int(raw_max)
            if isinstance(raw_max, int) and not isinstance(raw_max, bool)
            else self._max_sources
        )
        window_fn = context.metadata.get("load_slices")
        if callable(window_fn):
            slices = window_fn(arguments.get("unit_start"), arguments.get("unit_end"))
            if isinstance(slices, Mapping):
                extracted = _extract_array_slice(slices)
                if extracted is not None:
                    samples, meta_geom, head_yaw_deg = extracted
                    geom = meta_geom if meta_geom is not None else self._geometry
                    if samples.shape[1] == len(geom.mic_positions_m):
                        ests = estimate_doa(
                            samples,
                            geom,
                            head_yaw_deg=head_yaw_deg,
                            max_sources=max_src,
                            min_rms=self._min_rms,
                        )
                        return {"sources": [e.to_dict() for e in ests], "count": len(ests)}
        return {"sources": [], "count": 0}

    def close(self) -> None:
        pass


__all__ = [
    "DOA_PLUGIN_ID",
    "DoAPlugin",
    "DoASourceEstimate",
    "MicArrayGeometry",
    "estimate_doa",
    "synthesize_multichannel_tdoa",
]
