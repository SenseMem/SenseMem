"""Built-in visual surprise plugin speaking only OmniPluginABI."""

from __future__ import annotations

import importlib
import io
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    ChannelSlice,
    IsolationMode,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

PatchPair = tuple[NDArray[np.float32], NDArray[np.float32]]
PatchReader = Callable[[PluginInput], PatchPair | None]

_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"hot_path", "seal_time"})
_GAIN_MIN = 0.25
_GAIN_MAX = 4.0
_MAD_NORMAL_SCALE = 1.4826
_NOISE_FLOOR_FRACTION = 0.05


def _non_negative_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValidationError(f"{name} must be a non-negative finite number")
    return float(value)


def _positive_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValidationError(f"{name} must be a positive finite number")
    return float(value)


def compute_visual_surprise(
    prev_patch: NDArray[np.float32],
    curr_patch: NDArray[np.float32],
    *,
    gyro_norm_rad_s: float = 0.0,
    gyro_gate_rad_s: float = 2.8,
) -> float:
    """Compute gyro-gated, luminance/gain-normalized localized visual surprise.

    Suppresses camera shake above `gyro_gate_rad_s` and global additive/multiplicative
    brightness flicker while producing a high robust z-score for localized scene changes.
    """
    gyro_norm = _non_negative_finite(gyro_norm_rad_s, "gyro_norm_rad_s")
    gyro_gate = _positive_finite(gyro_gate_rad_s, "gyro_gate_rad_s")
    prev = np.asarray(prev_patch, dtype=np.float32)
    curr = np.asarray(curr_patch, dtype=np.float32)
    if prev.shape != curr.shape or prev.size == 0:
        raise ValidationError("prev_patch and curr_patch must be non-empty arrays with equal shape")
    if not (bool(np.all(np.isfinite(prev))) and bool(np.all(np.isfinite(curr)))):
        raise ValidationError("prev_patch and curr_patch must contain only finite values")
    if gyro_norm > gyro_gate:
        return 0.0

    prev_centered = prev - float(np.mean(prev))
    curr_centered = curr - float(np.mean(curr))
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
    value_scale = max(float(np.max(np.abs(prev))), float(np.max(np.abs(curr))), 1.0)
    scale = max(_MAD_NORMAL_SCALE * mad, _NOISE_FLOOR_FRACTION * value_scale)
    return max(0.0, (peak - med) / scale)


def _is_imu_slice(channel_id: str, sl: ChannelSlice) -> bool:
    cid = channel_id.lower()
    return sl.media_type == "sensor/imu" or "imu" in cid or "gyro" in cid


def _is_visual_slice(channel_id: str, sl: ChannelSlice) -> bool:
    if _is_imu_slice(channel_id, sl):
        return False
    cid = channel_id.lower()
    if sl.media_type.startswith(("image/", "video/")) or sl.media_type in {
        "sensor/patch",
        "sensor/visual_patch",
        "application/x-patch",
    }:
        return True
    return any(tok in cid for tok in ("cam", "camera", "vision", "visual", "patch", "frame"))


def _finite_non_neg(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        return None
    return num


def _vec_norm(seq: object) -> float | None:
    if not isinstance(seq, Sequence) or isinstance(seq, str | bytes | bytearray):
        return None
    vals: list[float] = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, int | float) or not math.isfinite(item):
            return None
        vals.append(float(item))
    if not vals:
        return None
    return math.sqrt(sum(v * v for v in vals))


def _rollup_containers(rollup: Mapping[str, object] | None) -> list[Mapping[str, object]]:
    if not isinstance(rollup, Mapping):
        return []
    containers: list[Mapping[str, object]] = [rollup]
    summary = rollup.get("summary")
    if isinstance(summary, Mapping):
        containers.insert(0, summary)
    return containers


def _max_finite(values: NDArray[np.float64]) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size > 0 else 0.0


def _slice_samples_gyro_norm(channel_id: str, sl: ChannelSlice) -> float:
    arr = sl.samples_array()
    if arr.shape[0] == 0:
        return 0.0
    cid = channel_id.lower()
    if arr.shape[1] >= 6:
        return _max_finite(np.linalg.norm(arr[:, 3:6].astype(np.float64, copy=False), axis=1))
    if arr.shape[1] == 3 and "gyro" in cid:
        return _max_finite(np.linalg.norm(arr[:, :3].astype(np.float64, copy=False), axis=1))
    if arr.shape[1] == 1 and "gyro" in cid:
        return _max_finite(np.abs(arr[:, 0].astype(np.float64, copy=False)))
    return 0.0


def _slice_rollup_gyro_norm(channel_id: str, rollup: Mapping[str, object] | None) -> float:
    cid = channel_id.lower()
    max_gyro = 0.0
    for container in _rollup_containers(rollup):
        for key in ("gyro_norm_rad_s", "gyro_norm"):
            val = _finite_non_neg(container.get(key))
            if val is not None:
                max_gyro = max(max_gyro, val)
        for key in ("max", "mean"):
            seq = container.get(key)
            if not isinstance(seq, Sequence) or isinstance(seq, str | bytes | bytearray):
                continue
            vec = seq[3:6] if len(seq) >= 6 else (seq if len(seq) == 3 and "gyro" in cid else None)
            if vec is not None and (norm := _vec_norm(vec)) is not None:
                max_gyro = max(max_gyro, norm)
    return max_gyro


def _extract_gyro_norm(plugin_input: PluginInput) -> float:
    max_gyro = 0.0
    for channel_id, sl in plugin_input.channel_slices.items():
        if _is_imu_slice(channel_id, sl):
            max_gyro = max(
                max_gyro,
                _slice_samples_gyro_norm(channel_id, sl),
                _slice_rollup_gyro_norm(channel_id, sl.rollup),
            )
    return max_gyro


def _coerce_patch(raw: object) -> NDArray[np.float32] | None:
    if isinstance(raw, np.ndarray):
        arr = np.asarray(raw, dtype=np.float32)
        return arr if arr.size > 0 else None
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        try:
            arr = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError):
            return None
        return arr if arr.size > 0 and arr.dtype != object else None
    return None


def _patch_shape_from_rollup(
    rollup: Mapping[str, object] | None,
    axis_count: int,
) -> tuple[int, ...] | None:
    for container in _rollup_containers(rollup):
        raw_shape = container.get("patch_shape", container.get("shape"))
        if not isinstance(raw_shape, Sequence) or isinstance(raw_shape, str | bytes | bytearray):
            continue
        dims: list[int] = []
        valid = True
        prod = 1
        for item in raw_shape:
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                valid = False
                break
            dims.append(item)
            prod *= item
        if valid and len(dims) in (2, 3) and prod == axis_count:
            return tuple(dims)
    return None


def _extract_rollup_patch_pairs(
    rollup: Mapping[str, object] | None,
) -> tuple[list[PatchPair], NDArray[np.float32] | None]:
    for container in _rollup_containers(rollup):
        if "prev_patch" in container and "curr_patch" in container:
            prev = _coerce_patch(container["prev_patch"])
            curr = _coerce_patch(container["curr_patch"])
            if prev is not None and curr is not None:
                return [(prev, curr)], curr
        raw_patches = container.get("patches")
        if isinstance(raw_patches, Sequence) and not isinstance(
            raw_patches, str | bytes | bytearray
        ):
            coerced = [p for item in raw_patches if (p := _coerce_patch(item)) is not None]
            if len(coerced) >= 2:
                return (
                    [(coerced[idx], coerced[idx + 1]) for idx in range(len(coerced) - 1)],
                    coerced[-1],
                )
            if len(coerced) == 1:
                return [], coerced[0]
        for single_key in ("curr_patch", "patch"):
            if single_key in container:
                single = _coerce_patch(container[single_key])
                if single is not None:
                    return [], single
    return [], None


def _decode_image_patch(raw: bytes) -> NDArray[np.float32] | None:
    if not raw:
        return None
    try:
        pil_image = importlib.import_module("PIL.Image")
    except ImportError:
        return None
    open_fn = getattr(pil_image, "open", None)
    if not callable(open_fn):
        return None
    try:
        with open_fn(io.BytesIO(raw)) as img:
            gray = img.convert("L").resize((32, 32))
            arr = np.asarray(gray, dtype=np.float32)
    except Exception:
        return None
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    return arr


def _raw_image_bytes_from_container(container: Mapping[str, object]) -> bytes | None:
    for key in ("image_bytes", "raw_bytes", "bytes"):
        raw = container.get(key)
        if isinstance(raw, bytes | bytearray):
            return bytes(raw)
    for key in ("asset_path", "path"):
        raw_path = container.get(key)
        if isinstance(raw_path, str | Path):
            path = Path(raw_path)
            if path.is_file():
                return path.read_bytes()
    return None


def _decode_slice_image_patch(sl: ChannelSlice) -> NDArray[np.float32] | None:
    if sl.media_type.startswith("image/") and sl.sample_count == 0 and sl.samples_bytes:
        patch = _decode_image_patch(sl.samples_bytes)
        if patch is not None:
            return patch
    for container in _rollup_containers(sl.rollup):
        raw = _raw_image_bytes_from_container(container)
        if raw is not None and (patch := _decode_image_patch(raw)) is not None:
            return patch
    return None


def _extract_slice_patch_pairs(
    channel_id: str,
    sl: ChannelSlice,
) -> tuple[
    list[PatchPair],
    tuple[int, str, NDArray[np.float32]] | None,
    NDArray[np.float32] | None,
]:
    rollup_pairs, rollup_last = _extract_rollup_patch_pairs(sl.rollup)
    if rollup_pairs:
        return rollup_pairs, None, rollup_last
    arr = sl.samples_array()
    if arr.shape[0] == 0 or arr.shape[1] < 1:
        if rollup_last is not None:
            return [], (sl.mono_start_ns, channel_id, rollup_last), rollup_last
        decoded = _decode_slice_image_patch(sl)
        if decoded is not None:
            return [], (sl.mono_start_ns, channel_id, decoded), decoded
        return [], None, None
    shape = _patch_shape_from_rollup(sl.rollup, arr.shape[1])
    if arr.shape[0] == 1:
        patch = arr[0].reshape(shape) if shape is not None else arr[0]
        return [], (sl.mono_start_ns, channel_id, patch), patch
    pairs: list[PatchPair] = []
    for idx in range(arr.shape[0] - 1):
        prev = arr[idx].reshape(shape) if shape is not None else arr[idx]
        curr = arr[idx + 1].reshape(shape) if shape is not None else arr[idx + 1]
        pairs.append((prev, curr))
    last_patch = arr[-1].reshape(shape) if shape is not None else arr[-1]
    return pairs, None, last_patch


def _resolve_stream_id(plugin_input: PluginInput, sl: ChannelSlice) -> str:
    for container in _rollup_containers(sl.rollup):
        raw = container.get("stream_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    if plugin_input.span_id.startswith("hot:"):
        parts = plugin_input.span_id.split(":")
        if len(parts) >= 3 and parts[1].strip():
            return ":".join(parts[1:-1]).strip()
        if len(parts) == 2 and parts[1].strip():
            return parts[1].strip()
    return "default"


def _extract_patch_pairs(plugin_input: PluginInput) -> list[PatchPair]:
    pairs: list[PatchPair] = []
    single_frames: list[tuple[int, str, NDArray[np.float32]]] = []
    for channel_id, sl in plugin_input.channel_slices.items():
        if not _is_visual_slice(channel_id, sl):
            continue
        slice_pairs, single, _last = _extract_slice_patch_pairs(channel_id, sl)
        pairs.extend(slice_pairs)
        if single is not None:
            single_frames.append(single)
    if len(single_frames) >= 2:
        single_frames.sort(key=lambda item: (item[0], item[1]))
        for idx in range(len(single_frames) - 1):
            prev = single_frames[idx][2]
            curr = single_frames[idx + 1][2]
            if prev.shape == curr.shape:
                pairs.append((prev, curr))
    return pairs


class VisualSurprisePlugin:
    """Built-in OmniPlugin computing gyro-gated, gain-normalized visual surprise."""

    def __init__(
        self,
        *,
        gyro_gate_rad_s: float = 2.8,
        patch_reader: PatchReader | None = None,
        max_cached_channels: int = 128,
        version: str = "1.0.0",
        trigger_tiers: frozenset[TriggerTier] = _DEFAULT_TIERS,
        isolation: IsolationMode = "inline",
        timeout_ms: int = 500,
        max_concurrency: int = 2,
        cost_units: float = 0.5,
        max_standby: int = 0,
    ) -> None:
        if (
            isinstance(max_cached_channels, bool)
            or not isinstance(max_cached_channels, int)
            or max_cached_channels < 1
        ):
            raise ValidationError("max_cached_channels must be an integer >= 1")
        self._gyro_gate_rad_s = _positive_finite(gyro_gate_rad_s, "gyro_gate_rad_s")
        self._patch_reader = patch_reader
        self._max_cached_channels = int(max_cached_channels)
        self._lock = threading.RLock()
        self._prev_patches: OrderedDict[tuple[str, str], NDArray[np.float32]] = OrderedDict()
        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.visual_surprise",
            version=version,
            capabilities=frozenset({"salience.visual_surprise"}),
            accepted_media_types=frozenset({"image/*", "video/*", "sensor/*"}),
            trigger_tiers=trigger_tiers,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            max_standby=max_standby,
            produces_predicates=frozenset({"surprise_signal"}),
        )

    def __getstate__(self) -> dict[str, object]:
        return {
            "gyro_gate_rad_s": self._gyro_gate_rad_s,
            "patch_reader": self._patch_reader,
            "max_cached_channels": self._max_cached_channels,
            "manifest": self._manifest,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        gyro_val = state["gyro_gate_rad_s"]
        max_cached_val = state["max_cached_channels"]
        manifest_val = state["manifest"]
        patch_reader_val = state["patch_reader"]
        assert isinstance(gyro_val, int | float)
        assert isinstance(max_cached_val, int)
        assert isinstance(manifest_val, PluginManifest)
        self._gyro_gate_rad_s = float(gyro_val)
        self._patch_reader = patch_reader_val if callable(patch_reader_val) else None
        self._max_cached_channels = max_cached_val
        self._manifest = manifest_val
        self._lock = threading.RLock()
        self._prev_patches = OrderedDict()

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def gyro_gate_rad_s(self) -> float:
        """Configured gyro angular velocity gate (rad/s) for camera shake suppression."""
        return self._gyro_gate_rad_s

    def _hot_path_pairs(self, plugin_input: PluginInput) -> list[PatchPair]:
        pairs: list[PatchPair] = []
        single_frames: list[tuple[int, str, NDArray[np.float32]]] = []
        with self._lock:
            for channel_id, sl in plugin_input.channel_slices.items():
                if not _is_visual_slice(channel_id, sl):
                    continue
                slice_pairs, single, last_patch = _extract_slice_patch_pairs(channel_id, sl)
                pairs.extend(slice_pairs)
                stream_id = _resolve_stream_id(plugin_input, sl)
                cache_key = (stream_id, channel_id)
                if not slice_pairs and single is not None:
                    curr_patch = single[2]
                    prev_patch = self._prev_patches.get(cache_key)
                    if prev_patch is not None and prev_patch.shape == curr_patch.shape:
                        pairs.append((prev_patch, curr_patch))
                    else:
                        single_frames.append(single)
                if last_patch is not None:
                    self._prev_patches[cache_key] = np.array(
                        last_patch, dtype=np.float32, copy=True
                    )
                    self._prev_patches.move_to_end(cache_key)
                    while len(self._prev_patches) > self._max_cached_channels:
                        self._prev_patches.popitem(last=False)
        if not pairs and len(single_frames) >= 2:
            single_frames.sort(key=lambda item: (item[0], item[1]))
            for idx in range(len(single_frames) - 1):
                prev = single_frames[idx][2]
                curr = single_frames[idx + 1][2]
                if prev.shape == curr.shape:
                    pairs.append((prev, curr))
        return pairs

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        gyro_norm = _extract_gyro_norm(plugin_input)
        pairs: list[PatchPair] = []
        if self._patch_reader is not None:
            pair = self._patch_reader(plugin_input)
            if pair is not None:
                pairs.append(pair)
        if not pairs:
            pairs = (
                self._hot_path_pairs(plugin_input)
                if tier == "hot_path"
                else _extract_patch_pairs(plugin_input)
            )
        if not pairs:
            return PluginOutput()
        surprise = max(
            compute_visual_surprise(
                prev,
                curr,
                gyro_norm_rad_s=gyro_norm,
                gyro_gate_rad_s=self._gyro_gate_rad_s,
            )
            for prev, curr in pairs
        )
        return PluginOutput(surprise_signal=surprise)

    def close(self) -> None:
        with self._lock:
            self._prev_patches.clear()


__all__ = ["PatchPair", "PatchReader", "VisualSurprisePlugin", "compute_visual_surprise"]
