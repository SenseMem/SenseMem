"""Spatial values and pure operations for the public SDK."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sensemem._validation import (
    non_negative_finite,
    nonempty_text,
    optional_text,
    require_aware,
    require_interval,
    trimmed_text,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.types import SpatialAnchor

_VALID_BASES = frozenset({"observation", "user_statement", "model_inference", "response_feedback"})


@dataclass(frozen=True, slots=True, kw_only=True)
class SpatialContext:
    """One metric pose in an application-selected Cartesian coordinate frame."""

    frame_id: str
    anchor: SpatialAnchor
    x: float
    y: float
    z: float = 0.0
    orientation_xyzw: tuple[float, float, float, float] | None = None
    position_uncertainty_m: float | None = None

    def __post_init__(self) -> None:  # noqa: C901 - validates one physical value
        object.__setattr__(self, "frame_id", nonempty_text(self.frame_id, "spatial frame_id"))
        if not isinstance(self.anchor, SpatialAnchor):
            try:
                object.__setattr__(self, "anchor", SpatialAnchor(self.anchor))
            except (TypeError, ValueError):
                raise ValidationError("spatial anchor is invalid") from None
        for name in ("x", "y", "z"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise ValidationError(f"spatial {name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if self.position_uncertainty_m is not None:
            object.__setattr__(
                self,
                "position_uncertainty_m",
                non_negative_finite(self.position_uncertainty_m, "spatial position_uncertainty_m"),
            )
        supplied_orientation = self.orientation_xyzw
        if supplied_orientation is None:
            return
        try:
            values = tuple(float(value) for value in supplied_orientation)
        except (TypeError, ValueError):
            raise ValidationError("spatial orientation_xyzw must contain four numbers") from None
        if len(values) != 4 or any(not math.isfinite(value) for value in values):
            raise ValidationError("spatial orientation_xyzw must contain four finite numbers")
        x, y, z, w = values
        norm = math.hypot(*values)
        if norm == 0:
            raise ValidationError("spatial orientation_xyzw must not be zero")
        normalized: tuple[float, float, float, float] = (
            x / norm,
            y / norm,
            z / norm,
            w / norm,
        )
        sign_value = normalized[3]
        if sign_value == 0:
            sign_value = next(value for value in normalized[:3] if value != 0)
        if sign_value < 0:
            normalized = (
                -normalized[0],
                -normalized[1],
                -normalized[2],
                -normalized[3],
            )
        object.__setattr__(
            self,
            "orientation_xyzw",
            tuple(0.0 if value == 0 else value for value in normalized),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationContext:
    """Typed source provenance, validity, and optional pose.

    The source's basis does not authorize a model's interpretation of extracted subclaims.
    """

    basis: Literal["observation", "user_statement", "model_inference", "response_feedback"] = (
        "observation"
    )
    source_id: str | None = None
    confidence: float = 1.0
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    spatial: SpatialContext | None = None
    # The symbolic room-level place, as distinct from spatial's metric pose: a robot can label
    # "kitchen" when it cannot localise, and "in the kitchen" is the query a household asks.
    # Equality-matched, so a producer must label consistently -- "kitchen" and "the kitchen" would
    # partition the store, and nothing normalises it beyond rejecting untrimmed text.
    place_id: str | None = None

    def __post_init__(self) -> None:
        if self.place_id is not None:
            trimmed_text(self.place_id, "place_id")
        if not isinstance(self.basis, str) or self.basis not in _VALID_BASES:
            raise ValidationError("observation basis is invalid")
        object.__setattr__(
            self,
            "source_id",
            optional_text(self.source_id, "observation source_id"),
        )
        object.__setattr__(
            self,
            "confidence",
            unit_interval(self.confidence, "observation confidence"),
        )
        require_interval(
            self.valid_from,
            self.valid_until,
            "valid_from",
            "valid_until",
        )
        if self.spatial is not None and not isinstance(self.spatial, SpatialContext):
            raise ValidationError("observation spatial context is invalid")


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalScope:
    """Optional world-time, knowledge-time, spatial, and identity retrieval scope.

    Two spatial axes, because a household asks in both. near/radius_m is metric and answers
    "within two metres of here". place_id is symbolic and answers "in the kitchen" — the query a
    person actually asks, and the one a robot can label when it cannot localise metrically. They
    are independent: a symbolic equality is the one spatial predicate SQLite indexes cheaply,
    while the metric radius is a filter over retrieved candidates.

    identity_id answers "about this entity". A memory is in scope when a diarised speech segment or
    a face observation on one of the memory's media assets matches that entity ID.
    """

    valid_at: datetime | None = None
    known_at: datetime | None = None
    near: SpatialContext | None = None
    radius_m: float | None = None
    # None means "do not scope by place", never "memories that have no place".
    place_id: str | None = None
    # None means "do not scope by identity", never "memories about nobody".
    identity_id: str | None = None

    def __post_init__(self) -> None:
        require_aware(self.valid_at, "scope valid_at")
        require_aware(self.known_at, "scope known_at")
        if self.place_id is not None:
            # Matches the store's own rule and its SQLite CHECK, so a value that would be
            # rejected on the write path cannot be silently accepted on the read path.
            trimmed_text(self.place_id, "scope place_id")
        if self.identity_id is not None:
            trimmed_text(self.identity_id, "scope identity_id")
        if (self.near is None) != (self.radius_m is None):
            raise ValidationError("scope near and radius_m must be supplied together")
        if self.near is not None and not isinstance(self.near, SpatialContext):
            raise ValidationError("scope near must be a SpatialContext")
        if self.radius_m is not None:
            object.__setattr__(
                self, "radius_m", non_negative_finite(self.radius_m, "scope radius_m")
            )


def _normalize_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def egocentric_to_allocentric(
    *,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
    range_m: float = 1.0,
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
) -> tuple[tuple[float, float, float], float]:
    """Project an egocentric spherical bearing (e.g. DoA ray) into allocentric SE(3) space.

    Convention: azimuth/yaw are counter-clockwise in the XY plane (0 deg = +X forward,
    +90 deg = +Y left), elevation = +Z up. Returns `(target_xyz, allocentric_azimuth_deg)`.
    """
    if not all(
        math.isfinite(v) for v in (azimuth_deg, elevation_deg, range_m, yaw_deg, *origin_xyz)
    ):
        raise ValidationError("egocentric_to_allocentric inputs must be finite")
    r = non_negative_finite(range_m, "range_m")
    az_ego = math.radians(azimuth_deg)
    el_ego = math.radians(elevation_deg)
    cos_el = math.cos(el_ego)
    x_ego = r * cos_el * math.cos(az_ego)
    y_ego = r * cos_el * math.sin(az_ego)
    z_ego = r * math.sin(el_ego)
    yaw = math.radians(yaw_deg)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    ox, oy, oz = origin_xyz
    tx = ox + cos_y * x_ego - sin_y * y_ego
    ty = oy + sin_y * x_ego + cos_y * y_ego
    tz = oz + z_ego
    return (tx, ty, tz), _normalize_deg(yaw_deg + azimuth_deg)


def allocentric_to_egocentric(
    *,
    target_xyz: tuple[float, float, float],
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Inverse-project an allocentric 3D point into the agent's current egocentric frame.

    Returns `(azimuth_deg, elevation_deg, range_m)` relative to `(origin_xyz, yaw_deg)`.
    """
    if not all(math.isfinite(v) for v in (*target_xyz, *origin_xyz, yaw_deg)):
        raise ValidationError("allocentric_to_egocentric inputs must be finite")
    dx = target_xyz[0] - origin_xyz[0]
    dy = target_xyz[1] - origin_xyz[1]
    dz = target_xyz[2] - origin_xyz[2]
    yaw = math.radians(yaw_deg)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    x_ego = cos_y * dx + sin_y * dy
    y_ego = -sin_y * dx + cos_y * dy
    horiz = math.hypot(x_ego, y_ego)
    dist = math.hypot(horiz, dz)
    az_deg = math.degrees(math.atan2(y_ego, x_ego)) if horiz > 0.0 else 0.0
    el_deg = math.degrees(math.atan2(dz, horiz)) if dist > 0.0 else 0.0
    return (_normalize_deg(az_deg), el_deg, dist)
