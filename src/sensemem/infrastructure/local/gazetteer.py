"""Optional read-only OSM geometry lookup, independent of a memory store."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import date
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict

from sensemem.exceptions import StorageError, ValidationError

DEFAULT_GAZETTEER_RADIUS_M = 500
DEFAULT_GAZETTEER_LIMIT = 8
DEFAULT_GAZETTEER_BUDGET_CHARS = 16_000
_INDEX_RECIPE = "offline-osm-named-geometries-v2-aeqd-wgs84-step0005"
_ATTRIBUTION = "© OpenStreetMap contributors; ODbL 1.0"
_LICENSE_URL = "https://www.openstreetmap.org/copyright"
_MAX_PREFILTER_ROWS = 10_000
_MAX_GEOMETRY_BYTES = 32 * 1024 * 1024
_NAME_KEYS = ("name:en", "name", "official_name", "alt_name")
_GeometryRow = tuple[str, int, str, str, bytes, int]


class GazetteerSource(TypedDict):
    url: str
    sha256: str
    snapshot_date: str
    extract_bbox_lonlat: list[float]
    header: NotRequired[dict[str, object]]


GazetteerCandidate = TypedDict(
    "GazetteerCandidate",
    {
        "osm_type": str,
        "osm_id": int,
        "kind": str,
        "geometry_type": str,
        "name": NotRequired[str],
        "name:en": NotRequired[str],
        "aliases": dict[str, str],
        "address_tags": dict[str, str],
        "distance_m": float,
        "covers_coordinate": bool,
        "coordinate_on_boundary": bool,
        "spatial_relation": str,
        "source_index": int,
    },
)


class GazetteerResponse(TypedDict):
    index_sha256: str
    sources: list[GazetteerSource]
    attribution: str
    license_url: str
    geometry_recipe: str
    runtime_versions: dict[str, str]
    radius_m: float
    limit: int
    budget_chars: int
    status: Literal["unknown", "candidates"]
    candidates: list[GazetteerCandidate]
    global_complete: bool
    photo_identity_confidence: str
    reason: NotRequired[str | None]
    lookup_incomplete: NotRequired[bool]


class _GazetteerLookup(Protocol):
    def __call__(self, latitude: float, longitude: float) -> GazetteerResponse: ...


def _number(value: object, name: str, low: float, high: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not low <= value <= high
        or not math.isfinite(value)
    ):
        raise ValidationError(f"gazetteer {name} must be finite and between {low} and {high}")
    return float(value)


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("invalid mapping")
    result: dict[str, object] = {}
    for key, entry in value.items():
        if not isinstance(key, str):
            raise ValueError("invalid mapping")
        result[key] = entry
    return result


def _validated_source(value: object) -> tuple[GazetteerSource, tuple[float, float, float, float]]:
    source = _mapping(value)
    url = source["url"]
    sha256 = source["sha256"]
    snapshot_date = source["snapshot_date"]
    if (
        not isinstance(url, str)
        or not url.startswith("https://")
        or not isinstance(sha256, str)
        or re.fullmatch("[0-9a-f]{64}", sha256) is None
        or not isinstance(snapshot_date, str)
    ):
        raise ValueError("unsupported index provenance")
    date.fromisoformat(snapshot_date)
    bounds = source["extract_bbox_lonlat"]
    if not isinstance(bounds, list) or len(bounds) != 4:
        raise ValueError("invalid extract bounds")
    west, south, east, north = (
        _number(
            bound, "extract bound", -180 if index % 2 == 0 else -90, 180 if index % 2 == 0 else 90
        )
        for index, bound in enumerate(bounds)
    )
    if west > east or south > north:
        raise ValueError("invalid extract bounds")
    typed_source: GazetteerSource = {
        "url": url,
        "sha256": sha256,
        "snapshot_date": snapshot_date,
        "extract_bbox_lonlat": [west, south, east, north],
    }
    if "header" in source:
        typed_source["header"] = _mapping(source["header"])
    return typed_source, (west, south, east, north)


def _metadata(
    connection: sqlite3.Connection,
) -> tuple[
    dict[str, object], tuple[GazetteerSource, ...], tuple[tuple[float, float, float, float], ...]
]:
    metadata = {
        key: json.loads(value)
        for key, value in connection.execute("SELECT key,value FROM metadata")
    }
    if (
        metadata["recipe"] != _INDEX_RECIPE
        or metadata["attribution"] != _ATTRIBUTION
        or metadata["license_url"] != _LICENSE_URL
        or metadata["geometry_segment_max_degrees"] != 0.0005
        or metadata["complete_world_or_region_map"] is not False
    ):
        raise ValueError("unsupported index provenance")
    expected = {
        "metadata": ("key", "value"),
        "features": (
            "id",
            "osm_type",
            "osm_id",
            "kind",
            "tags_json",
            "geometry_wkb",
            "source_index",
        ),
        "bounds": ("id", "min_lon", "max_lon", "min_lat", "max_lat"),
    }
    for table, columns in expected.items():
        if tuple(row[1] for row in connection.execute(f"PRAGMA table_info({table})")) != columns:
            raise ValueError("unsupported index schema")
    raw_sources = metadata["sources"]
    if "source" in metadata or not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("at least one source is required")
    validated = [_validated_source(source) for source in raw_sources]
    sources = tuple(item[0] for item in validated)
    bboxes = tuple(item[1] for item in validated)
    if (
        connection.execute(
            "SELECT 1 FROM features WHERE typeof(source_index)!='integer' "
            "OR source_index<0 OR source_index>=? LIMIT 1",
            (len(sources),),
        ).fetchone()
        is not None
    ):
        raise ValueError("invalid feature source index")
    if (
        connection.execute(
            "SELECT 1 FROM features GROUP BY osm_type,osm_id HAVING count(*)>1 LIMIT 1"
        ).fetchone()
        is not None
    ):
        raise ValueError("duplicate OSM feature identity")
    return metadata, sources, bboxes


class OfflineGazetteer:
    """Pinned external map candidates near capture GPS, never asserted photo identities.

    This accepts the documented named-geometry v2 SQLite index. Its sources, license and
    complete main-file SHA are checked at construction. The input must be a checkpointed,
    immutable snapshot; SQLite WAL/SHM files are never part of the accepted input.
    No memory data is written, no index is downloaded and no coordinate is sent over a network.
    """

    def __init__(
        self,
        index_path: str | Path,
        *,
        index_sha256: str,
        radius_m: float = DEFAULT_GAZETTEER_RADIUS_M,
        limit: int = DEFAULT_GAZETTEER_LIMIT,
        budget_chars: int = DEFAULT_GAZETTEER_BUDGET_CHARS,
    ) -> None:
        radius = _number(radius_m, "radius_m", 0, DEFAULT_GAZETTEER_RADIUS_M)
        if radius == 0:
            raise ValidationError("gazetteer radius_m must be positive")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= DEFAULT_GAZETTEER_LIMIT
        ):
            raise ValidationError(
                f"gazetteer limit must be an integer between 1 and {DEFAULT_GAZETTEER_LIMIT}"
            )
        if isinstance(budget_chars, bool) or not isinstance(budget_chars, int) or budget_chars <= 0:
            raise ValidationError("gazetteer budget_chars must be a positive integer")
        if not isinstance(index_sha256, str) or re.fullmatch("[0-9a-f]{64}", index_sha256) is None:
            raise ValidationError("gazetteer index_sha256 must be 64 lowercase hexadecimal digits")
        if not isinstance(index_path, str | Path) or not str(index_path).strip():
            raise ValidationError("gazetteer index_path must be a non-empty path")
        try:
            import pyproj  # noqa: F401 - verify this optional capability before accepting it
            import shapely  # noqa: F401 - verify this optional capability before accepting it
        except ImportError:
            raise ValidationError("offline gazetteer requires the 'gazetteer' extra") from None
        self._path = Path(index_path).resolve()
        self._index_sha256, self._radius_m = index_sha256, radius
        self._limit, self._budget_chars = limit, budget_chars
        try:
            self._signature = self._file_signature()
            digest = hashlib.sha256()
            with self._path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != index_sha256:
                raise ValueError("index SHA mismatch")
            with closing(self._connect()) as connection:
                self._metadata, self._sources, self._source_bboxes = _metadata(connection)
            self._check_file()
        except (
            OSError,
            sqlite3.Error,
            KeyError,
            TypeError,
            ValueError,
            StorageError,
        ):
            raise ValidationError(
                "gazetteer index integrity, schema or provenance is invalid"
            ) from None
        self._lookup: _GazetteerLookup = lru_cache(maxsize=512)(self._query)

    @property
    def index_sha256(self) -> str:
        """The explicitly configured complete index SHA256."""
        return self._index_sha256

    @property
    def budget_chars(self) -> int:
        """Total additional serialized map-context characters per answer request."""
        return self._budget_chars

    @property
    def provenance(self) -> dict[str, object]:
        """Return a detached source/license/geometry identity for diagnostics."""
        return copy.deepcopy(
            {
                "index_sha256": self._index_sha256,
                "sources": self._metadata["sources"],
                "attribution": self._metadata["attribution"],
                "license_url": self._metadata["license_url"],
                "geometry_recipe": self._metadata["recipe"],
                "runtime_versions": {name: version(name) for name in ("shapely", "pyproj")},
                "radius_m": self._radius_m,
                "limit": self._limit,
                "budget_chars": self._budget_chars,
            }
        )

    def nearby(self, latitude: float, longitude: float) -> GazetteerResponse:
        """Return nearby/covering geometry; unknown coverage never means no place exists."""
        latitude = _number(latitude, "latitude", -90, 90)
        longitude = _number(longitude, "longitude", -180, 180)
        self._check_file()
        result = self._lookup(latitude, longitude)
        self._check_file()
        return copy.deepcopy(result)

    def _file_signature(self) -> tuple[int, int, int, int]:
        value = self._path.stat()
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    def _check_file(self) -> None:
        try:
            unchanged = self._file_signature() == self._signature
        except OSError:
            unchanged = False
        if not unchanged:
            raise StorageError("offline gazetteer index changed or is unavailable")

    def _connect(self) -> sqlite3.Connection:
        # Only the complete main snapshot is SHA-bound, never adjacent WAL/SHM contents.
        return sqlite3.connect(self._path.as_uri() + "?mode=ro&immutable=1", uri=True)

    def _query(self, latitude: float, longitude: float) -> GazetteerResponse:
        result: GazetteerResponse = {
            "index_sha256": self._index_sha256,
            "sources": list(copy.deepcopy(self._sources)),
            "attribution": str(self._metadata["attribution"]),
            "license_url": str(self._metadata["license_url"]),
            "geometry_recipe": str(self._metadata["recipe"]),
            "runtime_versions": {name: version(name) for name in ("shapely", "pyproj")},
            "radius_m": self._radius_m,
            "limit": self._limit,
            "budget_chars": self._budget_chars,
            "status": "unknown",
            "candidates": [],
            "global_complete": False,
            "photo_identity_confidence": "unknown",
        }
        allowed = [
            index
            for index, (west, south, east, north) in enumerate(self._source_bboxes)
            if west <= longitude <= east and south <= latitude <= north
        ]
        if not allowed:
            return {**result, "reason": "outside_extract_bbox"}
        try:
            with closing(self._connect()) as connection:
                rows = self._prefilter(
                    connection,
                    latitude,
                    longitude,
                    source_indices=tuple(allowed),
                )
            if rows is None:
                return {**result, "reason": "candidate_scan_limit", "lookup_incomplete": True}
            candidates = _nearby_geometries(rows, latitude, longitude, self._radius_m)
        except (OSError, sqlite3.Error):
            raise StorageError("offline gazetteer query failed") from None
        return {
            **result,
            "status": "candidates" if candidates else "unknown",
            "candidates": candidates[: self._limit],
            "reason": None if candidates else "no_indexed_feature_within_radius",
        }

    def _prefilter(
        self,
        connection: sqlite3.Connection,
        latitude: float,
        longitude: float,
        *,
        source_indices: tuple[int, ...],
    ) -> list[_GeometryRow] | None:
        delta_lat = self._radius_m / 110_000
        max_lat = min(90, abs(latitude) + delta_lat)
        delta_lon = min(180, self._radius_m / max(1e-12, 110_000 * math.cos(math.radians(max_lat))))
        intervals = [(max(-180, longitude - delta_lon), min(180, longitude + delta_lon))]
        if longitude - delta_lon < -180:
            intervals.append((longitude - delta_lon + 360, 180))
        if longitude + delta_lon > 180:
            intervals.append((-180, longitude + delta_lon - 360))
        found: dict[int, _GeometryRow] = {}
        used = 0
        source_filter = " AND f.source_index IN (" + ",".join("?" for _ in source_indices) + ")"
        for low, high in intervals:
            for row in connection.execute(
                "SELECT f.id,f.osm_type,f.osm_id,f.kind,f.tags_json,f.geometry_wkb,f.source_index "
                "FROM bounds b JOIN features f ON f.id=b.id "
                "WHERE b.min_lon<=? AND b.max_lon>=? AND b.min_lat<=? AND b.max_lat>=?"
                + source_filter,
                (high, low, latitude + delta_lat, latitude - delta_lat, *source_indices),
            ):
                row_id, osm_type, osm_id, kind, tags_json, raw_wkb, source_index = row
                if (
                    not isinstance(row_id, int)
                    or not isinstance(osm_type, str)
                    or not isinstance(osm_id, int)
                    or not isinstance(kind, str)
                    or not isinstance(tags_json, str)
                    or not isinstance(raw_wkb, bytes)
                    or not isinstance(source_index, int)
                ):
                    raise StorageError("offline gazetteer query failed")
                if row_id not in found:
                    used += len(raw_wkb)
                    if len(found) >= _MAX_PREFILTER_ROWS or used > _MAX_GEOMETRY_BYTES:
                        return None
                    found[row_id] = (
                        osm_type,
                        osm_id,
                        kind,
                        tags_json,
                        raw_wkb,
                        source_index,
                    )
        return list(found.values())


def _nearby_geometries(
    rows: list[_GeometryRow], latitude: float, longitude: float, radius_m: float
) -> list[GazetteerCandidate]:
    import pyproj
    from shapely import transform, wkb
    from shapely.errors import GEOSException
    from shapely.geometry import Point

    # An explicit grid-free mathematical pipeline cannot fetch a remote datum/grid resource.
    projection = pyproj.Transformer.from_pipeline(
        f"+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=aeqd +lat_0={latitude} +lon_0={longitude} +ellps=WGS84 +units=m"
    )

    def project(x: Sequence[float], y: Sequence[float]) -> tuple[list[float], list[float]]:
        # Lists keep single-coordinate arrays out of pyproj's deprecated scalar coercion.
        return projection.transform(list(x), list(y))

    point, source_point = Point(0, 0), Point(longitude, latitude)
    ranked: list[tuple[float, str, int, GazetteerCandidate]] = []
    for row in rows:
        osm_type, osm_id, kind, tags_json, raw = row[0], row[1], row[2], row[3], row[4]
        try:
            source_geometry = wkb.loads(raw)
            if source_geometry.is_empty or not source_geometry.is_valid:
                continue
            tags = _mapping(json.loads(tags_json))
            names = {
                key: value
                for key, value in tags.items()
                if key in _NAME_KEYS and isinstance(value, str) and value.strip()
            }
            if not names:
                continue
            covers = bool(source_geometry.covers(source_point))
            geometry = transform(source_geometry, project, interleaved=False)
            if geometry.is_empty or not geometry.is_valid:
                continue
            distance = 0.0 if covers else float(geometry.distance(point))
            if not math.isfinite(distance) or distance > radius_m + 1e-7:
                continue
            polygon = source_geometry.geom_type in {"Polygon", "MultiPolygon"}
            boundary = polygon and bool(source_geometry.touches(source_point))
            relation = (
                "containing_area"
                if polygon and covers and not boundary
                else "area_boundary"
                if boundary
                else "coincident_node"
                if kind == "named_node" and distance < 1e-7
                else "on_road_geometry"
                if kind == "named_road" and distance < 1e-7
                else "on_waterway_geometry"
                if kind == "named_waterway" and distance < 1e-7
                else "nearby"
            )
            candidate: GazetteerCandidate = {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "kind": kind,
                "geometry_type": str(source_geometry.geom_type),
                "aliases": {
                    key: names[key] for key in ("official_name", "alt_name") if key in names
                },
                "address_tags": {
                    key: value
                    for key, value in tags.items()
                    if key.startswith("addr:") and isinstance(value, str)
                },
                "distance_m": round(distance, 1),
                "covers_coordinate": covers,
                "coordinate_on_boundary": boundary,
                "spatial_relation": relation,
                "source_index": row[5],
            }
            if "name" in names:
                candidate["name"] = names["name"]
            if "name:en" in names:
                candidate["name:en"] = names["name:en"]
            ranked.append((distance, osm_type, osm_id, candidate))
        except (ValueError, GEOSException, pyproj.exceptions.ProjError):
            continue
    ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return [entry[3] for entry in ranked]
