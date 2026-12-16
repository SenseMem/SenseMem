"""Built-in spatiotemporal Grounding plugin speaking only OmniPluginABI."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    ChannelSlice,
    ClaimDraft,
    ClaimView,
    IsolationMode,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset(
    {"boundary", "seal_time", "idle_backfill", "lazy_read_time"}
)
_EARTH_RADIUS_M = 6_371_000.0


def _positive_float(value: float, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValidationError(f"{label} must be a positive finite float")
    return float(value)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _slice_refs(span_id: str, channel_id: str, sl: ChannelSlice) -> tuple[str, ...]:
    refs: list[str] = [f"{span_id}:{channel_id}"]
    refs.extend(sl.blob_ids[:16])
    return tuple(dict.fromkeys(refs))


def _is_gps_slice(channel_id: str, sl: ChannelSlice) -> bool:
    return sl.media_type == "sensor/gps" or "gps" in channel_id.lower()


def _is_imu_slice(channel_id: str, sl: ChannelSlice) -> bool:
    return sl.media_type == "sensor/imu" or "imu" in channel_id.lower()


def _extract_gps_fixes(sl: ChannelSlice, max_accuracy_m: float) -> list[tuple[float, float]]:
    arr = sl.samples_array()
    fixes: list[tuple[float, float]] = []
    if arr.shape[0] > 0 and arr.shape[1] >= 2:
        for row in arr:
            lat = float(row[0])
            lon = float(row[1])
            if not (math.isfinite(lat) and math.isfinite(lon)):
                continue
            if arr.shape[1] >= 3:
                acc = float(row[2])
                if not math.isfinite(acc) or acc > max_accuracy_m:
                    continue
            fixes.append((lat, lon))
        return fixes
    return _gps_fixes_from_rollup(sl.rollup)


def _gps_fixes_from_rollup(rollup: Mapping[str, object] | None) -> list[tuple[float, float]]:
    if not isinstance(rollup, Mapping):
        return []
    mean = rollup.get("mean")
    if (
        isinstance(mean, Sequence)
        and not isinstance(mean, str | bytes | bytearray)
        and len(mean) >= 2
    ):
        lat_raw, lon_raw = mean[0], mean[1]
        if (
            not isinstance(lat_raw, bool)
            and not isinstance(lon_raw, bool)
            and isinstance(lat_raw, int | float)
            and isinstance(lon_raw, int | float)
            and math.isfinite(float(lat_raw))
            and math.isfinite(float(lon_raw))
        ):
            return [(float(lat_raw), float(lon_raw))]
    summary = rollup.get("summary")
    if isinstance(summary, Mapping):
        lat_s = summary.get("lat")
        lon_s = summary.get("lon")
        if (
            not isinstance(lat_s, bool)
            and not isinstance(lon_s, bool)
            and isinstance(lat_s, int | float)
            and isinstance(lon_s, int | float)
            and math.isfinite(float(lat_s))
            and math.isfinite(float(lon_s))
        ):
            return [(float(lat_s), float(lon_s))]
    return []


def _resolve_imu_sample_rate(sl: ChannelSlice, default_sr: float) -> float:
    direct = getattr(sl, "sample_rate_hz", None)
    if (
        not isinstance(direct, bool)
        and isinstance(direct, int | float)
        and math.isfinite(float(direct))
        and float(direct) > 0.0
    ):
        return float(direct)
    if isinstance(sl.rollup, Mapping):
        summary = sl.rollup.get("summary")
        for container in (summary, sl.rollup):
            if isinstance(container, Mapping):
                raw = container.get("sample_rate_hz")
                if (
                    not isinstance(raw, bool)
                    and isinstance(raw, int | float)
                    and math.isfinite(float(raw))
                    and float(raw) > 0.0
                ):
                    return float(raw)
    walls = sl.wall_ns_array()
    if walls.size >= 2:
        diffs = np.diff(walls)
        positive = diffs[diffs > 0]
        if positive.size > 0:
            med_dt_ns = float(np.median(positive))
            if math.isfinite(med_dt_ns) and med_dt_ns > 0.0:
                inferred = 1_000_000_000.0 / med_dt_ns
                if math.isfinite(inferred) and inferred > 0.0:
                    return inferred
    return default_sr


def _classify_imu_samples(
    arr: NDArray[np.float32], sample_rate_hz: float
) -> tuple[str, float, dict[str, object]] | None:
    if arr.shape[0] < 2 or arr.shape[1] < 3:
        return None
    acc = arr[:, :3].astype(np.float64, copy=False)
    gyro = arr[:, 3:6].astype(np.float64, copy=False) if arr.shape[1] >= 6 else np.zeros_like(acc)
    acc_mag = np.linalg.norm(acc, axis=1)
    acc_dev = acc_mag - float(np.mean(acc_mag))
    acc_std = float(np.std(acc_dev))
    acc_z_bias = float(np.mean(acc[:, 2]) - 9.81)
    gyro_mag = np.linalg.norm(gyro, axis=1)
    gyro_peak = float(np.max(gyro_mag))
    gyro_rms = float(np.sqrt(np.mean(gyro_mag * gyro_mag)))
    dom_hz, periodic = _gait_spectrum(acc_dev, sample_rate_hz)
    label, conf = _select_activity(acc_std, acc_z_bias, gyro_peak, dom_hz, periodic)
    if label is None:
        return None
    metrics: dict[str, object] = {
        "activity": label,
        "acc_std": round(acc_std, 4),
        "gyro_peak": round(gyro_peak, 4),
        "gyro_rms": round(gyro_rms, 4),
        "step_hz": round(dom_hz, 2),
        "sample_rate_hz": round(sample_rate_hz, 2),
    }
    return label, round(conf, 4), metrics


def _gait_spectrum(acc_dev: NDArray[np.float64], sample_rate_hz: float) -> tuple[float, float]:
    n = int(acc_dev.shape[0])
    if n < 16:
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(acc_dev * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate_hz)
    band = (freqs >= 0.8) & (freqs <= 3.0)
    if not bool(np.any(band)):
        return 0.0, 0.0
    band_spec = spec[band]
    band_freqs = freqs[band]
    peak_idx = int(np.argmax(band_spec))
    dom_hz = float(band_freqs[peak_idx])
    total = float(np.sum(spec[1:])) + 1e-9
    return dom_hz, float(band_spec[peak_idx]) / total


def _select_activity(
    acc_std: float,
    acc_z_bias: float,
    gyro_peak: float,
    dom_hz: float,
    periodic: float,
) -> tuple[str | None, float]:
    if gyro_peak >= 2.5:
        return None, 0.0
    if acc_std < 0.35:
        if gyro_peak > 0.4:
            return "putting_down", min(1.0, max(0.5, gyro_peak / 0.8))
        return "still", 0.9
    if acc_z_bias > 0.3 or acc_std > 1.6:
        conf = (
            min(1.0, 0.55 + periodic * 2.5) if (periodic > 0.05 and 1.0 <= dom_hz <= 2.8) else 0.75
        )
        return "stairs", conf
    conf = min(1.0, 0.55 + periodic * 2.5) if (periodic > 0.05 and 1.0 <= dom_hz <= 2.8) else 0.7
    return "walking", conf


def _active_identity_entities(
    existing_claims: Sequence[ClaimView], mono_window_ns: tuple[int, int]
) -> tuple[list[str], list[str], list[float]]:
    mono_start, mono_end = mono_window_ns
    entities: set[str] = set()
    claim_ids: list[str] = []
    confs: list[float] = []
    for claim in existing_claims:
        if claim.status != "active" or claim.kind != "identity_binding":
            continue
        if claim.valid_from_ns > mono_end:
            continue
        if claim.valid_until_ns is not None and claim.valid_until_ns < mono_start:
            continue
        entity = claim.subject_id
        if claim.predicate == "same_as" and isinstance(claim.object_value, Mapping):
            for key in ("same_as", "target", "target_id", "entity_id"):
                mapped = claim.object_value.get(key)
                if isinstance(mapped, str) and mapped.strip():
                    entity = mapped.strip()
                    break
        entities.add(entity)
        claim_ids.append(claim.claim_id)
        confs.append(claim.confidence)
    return sorted(entities), sorted(dict.fromkeys(claim_ids)), confs


def _prior_place_from_claims(
    existing_claims: Sequence[ClaimView],
    span_id: str,
    mono_window_ns: tuple[int, int],
) -> tuple[str, str] | None:
    current_start = mono_window_ns[0]
    candidates: list[tuple[int, int, str, str]] = []
    for claim in existing_claims:
        if (
            claim.status == "active"
            and claim.kind == "context_primitive"
            and claim.predicate == "Place"
            and claim.subject_id != span_id
            and claim.valid_from_ns <= current_start
            and isinstance(claim.object_value, Mapping)
        ):
            raw_place = claim.object_value.get("place")
            if isinstance(raw_place, str) and raw_place.strip():
                candidates.append(
                    (claim.valid_from_ns, claim.known_at_ns, claim.claim_id, raw_place.strip())
                )
    if not candidates:
        return None
    candidates.sort()
    _, _, claim_id, place_name = candidates[-1]
    return place_name, claim_id


class GroundingPlugin:
    """Reference built-in spatiotemporal grounding plugin over OmniPluginABI.

    Projects packed IMU and GPS slices plus active upstream identity claims into
    ``Place``, ``Trajectory``, ``Activity``, and ``CoPresence`` context primitives
    and an optional ``spatiotemporal_grounding`` derived view.
    """

    def __init__(
        self,
        *,
        gazetteer: Mapping[str, tuple[float, float]] | None = None,
        radius_m: float = 200.0,
        imu_sample_rate_hz: float = 50.0,
        max_gps_accuracy_m: float = 100.0,
        emit_derived_view: bool = True,
        version: str = "1.0.0",
        isolation: IsolationMode = "inline",
        timeout_ms: int = 300,
        max_concurrency: int = 2,
        cost_units: float = 0.2,
        max_standby: int = 0,
    ) -> None:
        self._radius_m = _positive_float(radius_m, "radius_m")
        self._imu_sample_rate_hz = _positive_float(imu_sample_rate_hz, "imu_sample_rate_hz")
        self._max_gps_accuracy_m = _positive_float(max_gps_accuracy_m, "max_gps_accuracy_m")
        self._emit_derived_view = bool(emit_derived_view)
        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.grounding",
            version=version,
            capabilities=frozenset({"context.place", "context.activity", "context.grounding"}),
            accepted_media_types=frozenset({"sensor/imu", "sensor/gps", "image/*", "*/*"}),
            trigger_tiers=_DEFAULT_TIERS,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            max_standby=max_standby,
            depends_on_capabilities=frozenset({"identity.cross_modal"}),
            produces_predicates=frozenset({"Place", "Trajectory", "Activity", "CoPresence"}),
        )
        parsed_gazetteer: dict[str, tuple[float, float]] = {}
        if gazetteer is not None:
            for raw_name, coords in gazetteer.items():
                name = raw_name.strip()
                if not name:
                    raise ValidationError("gazetteer place name must be non-empty")
                if len(coords) != 2:
                    raise ValidationError("gazetteer coordinates must be (lat, lon) pairs")
                lat, lon = float(coords[0]), float(coords[1])
                if not (math.isfinite(lat) and math.isfinite(lon)):
                    raise ValidationError("gazetteer coordinates must be finite")
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    raise ValidationError("gazetteer coordinates out of latitude/longitude bounds")
                parsed_gazetteer[name] = (lat, lon)
        self._gazetteer = parsed_gazetteer

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        claims: list[ClaimDraft] = []
        summary: dict[str, object] = {}
        self._project_gps(plugin_input, claims, summary)
        self._project_imu(plugin_input, claims, summary)
        self._project_copresence(plugin_input, claims, summary)
        if not claims:
            return PluginOutput()
        views: tuple[PluginDerivedView, ...] = ()
        if self._emit_derived_view:
            views = (self._build_derived_view(plugin_input, claims, summary),)
        return PluginOutput(claims=tuple(claims), derived_views=views)

    def close(self) -> None:
        return None

    def _match_place(self, lat: float, lon: float) -> tuple[str, float] | None:
        if not self._gazetteer:
            return None
        best_name: str | None = None
        best_dist = float("inf")
        for name, (ref_lat, ref_lon) in self._gazetteer.items():
            dist = _haversine_m(lat, lon, ref_lat, ref_lon)
            if dist < best_dist:
                best_dist = dist
                best_name = name
        if best_name is None or best_dist > self._radius_m:
            return None
        return best_name, best_dist

    def _project_gps(
        self,
        plugin_input: PluginInput,
        claims: list[ClaimDraft],
        summary: dict[str, object],
    ) -> None:
        if not self._gazetteer:
            return
        gps_entry = next(
            (
                (cid, sl)
                for cid, sl in plugin_input.channel_slices.items()
                if _is_gps_slice(cid, sl)
            ),
            None,
        )
        if gps_entry is None:
            return
        channel_id, sl = gps_entry
        fixes = _extract_gps_fixes(sl, self._max_gps_accuracy_m)
        if not fixes:
            return
        refs = _slice_refs(plugin_input.span_id, channel_id, sl)
        start_match = self._match_place(fixes[0][0], fixes[0][1])
        end_match = self._match_place(fixes[-1][0], fixes[-1][1])
        med_lat = float(np.median([p[0] for p in fixes]))
        med_lon = float(np.median([p[1] for p in fixes]))
        med_match = self._match_place(med_lat, med_lon)
        chosen = self._choose_place_fix(fixes, start_match, end_match, med_match, med_lat, med_lon)
        if chosen is None:
            return
        place_name, lat, lon, dist_m = chosen
        place_conf = round(max(0.05, min(1.0, math.exp(-dist_m / self._radius_m))), 4)
        mono_start, mono_end = plugin_input.mono_window_ns
        claims.append(
            ClaimDraft(
                kind="context_primitive",
                subject_id=plugin_input.span_id,
                predicate="Place",
                object_value={
                    "place": place_name,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "distance_m": round(dist_m, 2),
                },
                confidence=place_conf,
                evidence_refs=refs,
                valid_from_ns=mono_start,
                valid_until_ns=mono_end,
            )
        )
        summary["place"] = place_name
        origin = self._resolve_trajectory_origin(plugin_input, start_match, place_name)
        if origin is not None and origin[0] != place_name:
            from_place, dep_claim_id = origin
            traj_deps = (dep_claim_id,) if dep_claim_id is not None else ()
            traj_refs = (
                tuple(dict.fromkeys([*refs, dep_claim_id])) if dep_claim_id is not None else refs
            )
            claims.append(
                ClaimDraft(
                    kind="context_primitive",
                    subject_id=plugin_input.span_id,
                    predicate="Trajectory",
                    object_value={"from": from_place, "to": place_name},
                    confidence=place_conf,
                    evidence_refs=traj_refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                    depends_on=traj_deps,
                )
            )
            summary["trajectory"] = {"from": from_place, "to": place_name}

    def _choose_place_fix(
        self,
        fixes: Sequence[tuple[float, float]],
        start_match: tuple[str, float] | None,
        end_match: tuple[str, float] | None,
        med_match: tuple[str, float] | None,
        med_lat: float,
        med_lon: float,
    ) -> tuple[str, float, float, float] | None:
        if start_match is not None and end_match is not None and start_match[0] != end_match[0]:
            return end_match[0], fixes[-1][0], fixes[-1][1], end_match[1]
        if med_match is not None:
            return med_match[0], med_lat, med_lon, med_match[1]
        if end_match is not None:
            return end_match[0], fixes[-1][0], fixes[-1][1], end_match[1]
        if start_match is not None:
            return start_match[0], fixes[0][0], fixes[0][1], start_match[1]
        return None

    def _resolve_trajectory_origin(
        self,
        plugin_input: PluginInput,
        start_match: tuple[str, float] | None,
        current_place: str,
    ) -> tuple[str, str | None] | None:
        if start_match is not None and start_match[0] != current_place:
            return start_match[0], None
        prior = _prior_place_from_claims(
            plugin_input.existing_claims,
            plugin_input.span_id,
            plugin_input.mono_window_ns,
        )
        if prior is not None and prior[0] != current_place:
            return prior
        return None

    def _project_imu(
        self,
        plugin_input: PluginInput,
        claims: list[ClaimDraft],
        summary: dict[str, object],
    ) -> None:
        imu_entry = next(
            (
                (cid, sl)
                for cid, sl in plugin_input.channel_slices.items()
                if _is_imu_slice(cid, sl)
            ),
            None,
        )
        if imu_entry is None:
            return
        channel_id, sl = imu_entry
        sample_rate_hz = _resolve_imu_sample_rate(sl, self._imu_sample_rate_hz)
        result = _classify_imu_samples(sl.samples_array(), sample_rate_hz)
        if result is None:
            return
        label, conf, metrics = result
        refs = _slice_refs(plugin_input.span_id, channel_id, sl)
        mono_start, mono_end = plugin_input.mono_window_ns
        claims.append(
            ClaimDraft(
                kind="context_primitive",
                subject_id=plugin_input.span_id,
                predicate="Activity",
                object_value=metrics,
                confidence=conf,
                evidence_refs=refs,
                valid_from_ns=mono_start,
                valid_until_ns=mono_end,
            )
        )
        summary["activity"] = label

    def _project_copresence(
        self,
        plugin_input: PluginInput,
        claims: list[ClaimDraft],
        summary: dict[str, object],
    ) -> None:
        entities, claim_ids, confs = _active_identity_entities(
            plugin_input.existing_claims, plugin_input.mono_window_ns
        )
        if len(entities) < 2:
            return
        mono_start, mono_end = plugin_input.mono_window_ns
        refs = tuple(dict.fromkeys([plugin_input.span_id, *claim_ids]))
        claims.append(
            ClaimDraft(
                kind="context_primitive",
                subject_id=plugin_input.span_id,
                predicate="CoPresence",
                object_value={"entities": entities},
                confidence=round(min(confs), 4),
                evidence_refs=refs,
                valid_from_ns=mono_start,
                valid_until_ns=mono_end,
                depends_on=tuple(claim_ids),
            )
        )
        summary["entities"] = entities

    def _build_derived_view(
        self,
        plugin_input: PluginInput,
        claims: Sequence[ClaimDraft],
        summary: Mapping[str, object],
    ) -> PluginDerivedView:
        parts: list[str] = []
        if "place" in summary:
            parts.append(f"place={summary['place']}")
        traj = summary.get("trajectory")
        if isinstance(traj, Mapping):
            parts.append(f"trajectory={traj['from']}->{traj['to']}")
        if "activity" in summary:
            parts.append(f"activity={summary['activity']}")
        entities = summary.get("entities")
        if isinstance(entities, Sequence) and not isinstance(entities, str | bytes | bytearray):
            parts.append("co_presence=" + ",".join(str(e) for e in entities))
        refs = tuple(dict.fromkeys(ref for claim in claims for ref in claim.evidence_refs))
        return PluginDerivedView(
            kind="spatiotemporal_grounding",
            text="; ".join(parts) if parts else f"span={plugin_input.span_id}",
            evidence_refs=refs or (plugin_input.span_id,),
            metadata=dict(summary),
        )
