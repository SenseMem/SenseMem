"""Built-in Face identity plugin speaking only OmniPluginABI."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from sensemem.content import AssetRef
from sensemem.exceptions import ValidationError
from sensemem.models.base import FaceBackend
from sensemem.plugin_abi import (
    ChannelSlice,
    ClaimDraft,
    IsolationMode,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)
from sensemem.types import Modality

FaceDetector = Callable[[PluginInput], Sequence[Mapping[str, object]]]
AssetResolver = Callable[[PluginInput], Sequence[object]]


@runtime_checkable
class FaceBackendProtocol(Protocol):
    """Structural FaceBackend interface compatible with sensemem.models.base.FaceBackend."""

    @property
    def face_capabilities(self) -> frozenset[object]: ...

    @property
    def face_model(self) -> str: ...

    @property
    def face_space(self) -> str: ...

    @property
    def face_analysis_space(self) -> str: ...

    def analyze(self, assets: Sequence[object]) -> Sequence[object]: ...

    def close(self) -> None: ...


@runtime_checkable
class _FaceAnalyzeCallable(Protocol):
    def analyze(self, assets: Sequence[object]) -> Sequence[object]: ...


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _image_suffix(media_type: str) -> str:
    lower = media_type.lower()
    if "png" in lower:
        return ".png"
    if "webp" in lower:
        return ".webp"
    if "bmp" in lower:
        return ".bmp"
    return ".jpg"


def _build_asset_ref(
    asset_id: str,
    *,
    media_type: str,
    modality: Modality,
    path: Path | None = None,
) -> AssetRef:
    prefix = "video/" if modality is Modality.VIDEO else "image/"
    resolved_mt = media_type if media_type.lower().startswith(prefix) else f"{prefix}jpeg"
    if modality is Modality.VIDEO and not media_type.lower().startswith("video/"):
        resolved_mt = "video/mp4"
    size_bytes: int | None = None
    sha256: str | None = None
    if path is not None and path.is_file():
        digest = hashlib.sha256()
        total = 0
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                total += len(chunk)
                digest.update(chunk)
        size_bytes = total
        sha256 = digest.hexdigest()
    return AssetRef(
        id=asset_id,
        modality=modality,
        media_type=resolved_mt,
        size_bytes=size_bytes,
        sha256=sha256,
        path=path,
    )


def _is_strict_face_backend(backend: object) -> bool:
    caps = getattr(backend, "face_capabilities", None)
    return isinstance(caps, frozenset) and any(isinstance(item, Modality) for item in caps)


@dataclass(slots=True)
class _FaceMatchBucket:
    scores: list[float] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    mode: str = "embedding"
    mouth_activities: list[float] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    track_id: str | None = None


_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"idle_backfill", "lazy_read_time"})


def _normalize_vector(values: Sequence[object], *, label: str) -> NDArray[np.float64]:
    floats: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValidationError(f"{label} must contain numeric values")
        val = float(item)
        if not math.isfinite(val):
            raise ValidationError(f"{label} must contain finite values")
        floats.append(val)
    if not floats:
        raise ValidationError(f"{label} must be non-empty")
    vec = np.asarray(floats, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValidationError(f"{label} must have non-zero norm")
    return vec / norm


def _try_normalize_vector(value: object) -> NDArray[np.float64] | None:
    if isinstance(value, np.ndarray):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return None
        norm = float(np.linalg.norm(arr))
        return None if norm <= 0.0 else arr / norm
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    try:
        return _normalize_vector(value, label="face descriptor")
    except ValidationError:
        return None


def _unit_float(value: object, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    num = float(value)
    if not math.isfinite(num):
        return default
    return max(0.0, min(1.0, num))


def _slice_refs(span_id: str, channel_id: str, sl: ChannelSlice) -> tuple[str, ...]:
    refs: list[str] = [f"{span_id}:{channel_id}"]
    refs.extend(sl.blob_ids[:16])
    return tuple(dict.fromkeys(refs))


def _filter_refs(
    raw_refs: object, allowed: frozenset[str], fallback: tuple[str, ...]
) -> tuple[str, ...]:
    if isinstance(raw_refs, Sequence) and not isinstance(raw_refs, str | bytes | bytearray):
        valid = tuple(dict.fromkeys(r for r in raw_refs if isinstance(r, str) and r in allowed))
        if valid:
            return valid
    return fallback


def _optional_unit_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return max(0.0, min(1.0, num))


def _parse_bbox(raw: object) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray) or len(raw) != 4:
        return None
    vals: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int | float):
            return None
        num = float(item)
        if not math.isfinite(num):
            return None
        vals.append(num)
    return (vals[0], vals[1], vals[2], vals[3])


def _is_face_slice(channel_id: str, sl: ChannelSlice) -> bool:
    cid = channel_id.lower()
    if cid in {"face.descriptor", "face.embedding"} or "face" in cid:
        return True
    return sl.media_type.startswith(("image/", "video/"))


def _rollup_asset_hints(
    sl: ChannelSlice,
) -> tuple[list[object], dict[str, Path], Path | None]:
    explicit: list[object] = []
    path_map: dict[str, Path] = {}
    fallback_path: Path | None = None
    if not isinstance(sl.rollup, Mapping):
        return explicit, path_map, fallback_path
    summary = sl.rollup.get("summary")
    containers = (summary, sl.rollup) if isinstance(summary, Mapping) else (sl.rollup,)
    for container in containers:
        raw_assets = container.get("assets")
        if isinstance(raw_assets, Sequence) and not isinstance(raw_assets, str | bytes | bytearray):
            explicit.extend(raw_assets)
        raw_paths = container.get("asset_paths", container.get("paths"))
        if isinstance(raw_paths, Mapping):
            for key, val in raw_paths.items():
                if isinstance(key, str) and isinstance(val, str | Path):
                    path_map[key] = Path(val)
        raw_path = container.get("asset_path", container.get("path"))
        if isinstance(raw_path, str | Path) and fallback_path is None:
            fallback_path = Path(raw_path)
    return explicit, path_map, fallback_path


def _extract_face_assets(
    plugin_input: PluginInput,
    asset_resolver: AssetResolver | None,
    stack: ExitStack,
) -> tuple[object, ...]:
    if asset_resolver is not None:
        return tuple(asset_resolver(plugin_input))
    assets: list[object] = []
    tmp_dir: Path | None = None
    for channel_id, sl in plugin_input.channel_slices.items():
        if not _is_face_slice(channel_id, sl):
            continue
        explicit, path_map, fallback_path = _rollup_asset_hints(sl)
        if explicit:
            assets.extend(explicit)
            continue
        modality = Modality.VIDEO if sl.media_type.startswith("video/") else Modality.IMAGE
        if sl.blob_ids:
            assets.extend(
                _build_asset_ref(
                    bid,
                    media_type=sl.media_type,
                    modality=modality,
                    path=path_map.get(bid, fallback_path),
                )
                for bid in sl.blob_ids
            )
        elif (
            sl.media_type.startswith("image/")
            and sl.sample_count == 0
            and sl.samples_bytes
            and fallback_path is None
        ):
            if tmp_dir is None:
                tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sm_face_")))
            safe = _SAFE_FILENAME_RE.sub("_", f"{plugin_input.span_id}_{channel_id}").strip("_")
            img_path = tmp_dir / f"{safe or 'frame'}{_image_suffix(sl.media_type)}"
            img_path.write_bytes(sl.samples_bytes)
            assets.append(
                _build_asset_ref(
                    f"{plugin_input.span_id}:{channel_id}",
                    media_type=sl.media_type,
                    modality=Modality.IMAGE,
                    path=img_path,
                )
            )
        elif sl.sample_count > 0 or sl.rollup is not None or fallback_path is not None:
            assets.append(
                _build_asset_ref(
                    f"{plugin_input.span_id}:{channel_id}",
                    media_type=sl.media_type,
                    modality=modality,
                    path=fallback_path,
                )
            )
    return tuple(assets)


def _validate_face_backend(candidate: object) -> _FaceAnalyzeCallable:
    if not isinstance(candidate, _FaceAnalyzeCallable):
        raise ValidationError("face backend must implement analyze(assets)")
    close_fn = getattr(candidate, "close", None)
    if close_fn is not None and not callable(close_fn):
        raise ValidationError("face backend close attribute must be callable")
    return candidate


def _rollup_records(sl: ChannelSlice) -> list[Mapping[str, object]]:
    if not isinstance(sl.rollup, Mapping):
        return []
    records: list[Mapping[str, object]] = []
    containers: list[Mapping[str, object]] = [sl.rollup]
    summary = sl.rollup.get("summary")
    if isinstance(summary, Mapping):
        containers.append(summary)
    for container in containers:
        for key in ("detections", "faces", "regions"):
            items = container.get(key)
            if isinstance(items, Sequence) and not isinstance(items, str | bytes | bytearray):
                records.extend(item for item in items if isinstance(item, Mapping))
        if any(k in container for k in ("descriptor", "embedding", "entity_id")):
            records.append(container)
    return records


def _resolve_detector_and_backend(
    detector: FaceDetector | FaceBackend | _FaceAnalyzeCallable | None,
    backend: FaceBackend | _FaceAnalyzeCallable | None,
) -> tuple[FaceDetector | None, _FaceAnalyzeCallable | None]:
    if detector is not None and backend is not None:
        raise ValidationError("provide at most one of detector or backend")
    if detector is not None:
        if callable(detector):
            return detector, None
        return None, _validate_face_backend(detector)
    if backend is not None:
        return None, _validate_face_backend(backend)
    return None, None


def _resolve_face_space(
    embedding_space_id: str | None, backend: _FaceAnalyzeCallable | None
) -> str:
    if embedding_space_id is not None:
        stripped = embedding_space_id.strip()
        if not stripped:
            raise ValidationError("embedding_space_id must be non-empty")
        return stripped
    if backend is not None:
        backend_space = getattr(backend, "face_space", None)
        if isinstance(backend_space, str) and backend_space.strip():
            return backend_space.strip()
    return "builtin-face-v1"


def _normalize_gallery(
    gallery: Mapping[str, Sequence[float]] | None,
) -> dict[str, tuple[float, ...]]:
    normalized: dict[str, tuple[float, ...]] = {}
    if gallery is None:
        return normalized
    for raw_id, raw_vec in gallery.items():
        entity_id = raw_id.strip()
        if not entity_id:
            raise ValidationError("gallery entity_id must be non-empty")
        unit = _normalize_vector(raw_vec, label=f"gallery[{entity_id!r}]")
        normalized[entity_id] = tuple(float(v) for v in unit.tolist())
    return normalized


class FacePlugin:
    """Reference built-in face identity plugin over OmniPluginABI.

    Supports cosine-similarity matching against an enrolled embedding gallery over
    ``face.descriptor`` / ``face.embedding`` slices and channel rollups, as well as
    custom detector callables or structural ``FaceBackend`` adapters.
    """

    def __init__(
        self,
        *,
        gallery: Mapping[str, Sequence[float]] | None = None,
        detector: FaceDetector | FaceBackend | _FaceAnalyzeCallable | None = None,
        backend: FaceBackend | _FaceAnalyzeCallable | None = None,
        asset_resolver: AssetResolver | None = None,
        owns_backend: bool = False,
        similarity_threshold: float = 0.6,
        open_set_clustering: bool = False,
        camera_fov_deg: float = 90.0,
        embedding_space_id: str | None = None,
        version: str = "1.0.0",
        trigger_tiers: frozenset[TriggerTier] = _DEFAULT_TIERS,
        isolation: IsolationMode = "thread",
        timeout_ms: int = 500,
        max_concurrency: int = 2,
        cost_units: float = 1.0,
        max_standby: int = 0,
    ) -> None:
        if (
            isinstance(similarity_threshold, bool)
            or not math.isfinite(similarity_threshold)
            or not (0.0 <= similarity_threshold <= 1.0)
        ):
            raise ValidationError("similarity_threshold must be within [0.0, 1.0]")
        if asset_resolver is not None and not callable(asset_resolver):
            raise ValidationError("asset_resolver must be callable")
        resolved_detector, resolved_backend = _resolve_detector_and_backend(detector, backend)
        resolved_space = _resolve_face_space(embedding_space_id, resolved_backend)
        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.face",
            version=version,
            capabilities=frozenset({"identity.face"}),
            accepted_media_types=frozenset({"image/*", "video/*"}),
            trigger_tiers=trigger_tiers,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            embedding_space_id=resolved_space,
            max_standby=max_standby,
            produces_predicates=frozenset({"face_observed"}),
            supported_profiles=frozenset({"mobile", "edge_host"}),
        )
        self._gallery = _normalize_gallery(gallery)
        self._detector = resolved_detector
        self._backend = resolved_backend
        self._asset_resolver = asset_resolver
        self._owns_backend = bool(owns_backend)
        self._similarity_threshold = float(similarity_threshold)
        self._open_set_clustering = bool(open_set_clustering)
        self._camera_fov_deg = float(camera_fov_deg)
        self._cluster_lock = threading.RLock()
        self._open_set_centroids: list[NDArray[np.float64]] = []
        self._open_set_counts: list[int] = []

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state.pop("_cluster_lock", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._cluster_lock = threading.RLock()

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        allowed = plugin_input.allowed_evidence_refs()
        fallback_refs = self._default_refs(plugin_input)
        matches: dict[str, _FaceMatchBucket] = {}
        if self._detector is not None:
            for item in self._detector(plugin_input):
                if isinstance(item, Mapping):
                    self._record_mapping(item, allowed, fallback_refs, matches)
        elif self._backend is not None:
            self._extract_from_backend(plugin_input, allowed, fallback_refs, matches)
        else:
            self._extract_from_slices(plugin_input, allowed, matches)
        return self._build_output(plugin_input, matches)

    def close(self) -> None:
        if self._owns_backend and self._backend is not None:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()
        return None

    def _default_refs(self, plugin_input: PluginInput) -> tuple[str, ...]:
        refs: list[str] = []
        for channel_id, sl in plugin_input.channel_slices.items():
            if _is_face_slice(channel_id, sl):
                refs.extend(_slice_refs(plugin_input.span_id, channel_id, sl))
        return tuple(dict.fromkeys(refs)) if refs else (plugin_input.span_id,)

    def match_or_cluster(
        self, embedding: Sequence[float], *, quality: float = 1.0
    ) -> tuple[str, float]:
        """Match against static gallery or online open-set face clusters (zero enrollment)."""
        unit_vec = _normalize_vector(embedding, label="face embedding")
        matched = self._match_gallery(unit_vec)
        if matched is not None:
            return matched
        if not self._open_set_clustering:
            return ("unknown_face", 0.0)
        with self._cluster_lock:
            best_idx = -1
            best_sim = -1.0
            for idx, centroid in enumerate(self._open_set_centroids):
                if centroid.shape == unit_vec.shape:
                    sim = float(np.dot(unit_vec, centroid))
                    if sim > best_sim:
                        best_sim = sim
                        best_idx = idx
            if best_idx >= 0 and best_sim >= self._similarity_threshold:
                weight = max(0.1, float(quality))
                prev_n = self._open_set_counts[best_idx]
                updated = self._open_set_centroids[best_idx] * prev_n + unit_vec * weight
                norm = float(np.linalg.norm(updated))
                if norm > 0.0:
                    self._open_set_centroids[best_idx] = updated / norm
                self._open_set_counts[best_idx] = prev_n + 1
                return (f"face_cluster_{best_idx}", best_sim)
            new_idx = len(self._open_set_centroids)
            self._open_set_centroids.append(unit_vec.copy())
            self._open_set_counts.append(1)
            return (f"face_cluster_{new_idx}", 1.0)

    def _match_gallery(self, unit_vec: NDArray[np.float64]) -> tuple[str, float] | None:
        if not self._gallery:
            return None
        best_id: str | None = None
        best_sim = -1.0
        for entity_id, ref_tuple in self._gallery.items():
            if len(ref_tuple) != int(unit_vec.shape[0]):
                continue
            ref = np.asarray(ref_tuple, dtype=np.float64)
            sim = float(np.dot(unit_vec, ref))
            if sim > best_sim:
                best_sim = sim
                best_id = entity_id
        if best_id is None or best_sim < self._similarity_threshold:
            return None
        return best_id, max(0.0, min(1.0, best_sim))

    def _record_hit(
        self,
        entity_id: str,
        confidence: float,
        refs: tuple[str, ...],
        mode: str,
        matches: dict[str, _FaceMatchBucket],
        *,
        mouth_activity: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        track_id: str | None = None,
    ) -> None:
        bucket = matches.setdefault(entity_id, _FaceMatchBucket(mode=mode))
        bucket.scores.append(confidence)
        bucket.refs.extend(refs)
        if mouth_activity is not None:
            bucket.mouth_activities.append(mouth_activity)
        if bbox is not None:
            bucket.bbox = bbox
        if track_id is not None:
            bucket.track_id = track_id

    def _record_mapping(
        self,
        item: Mapping[str, object],
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, _FaceMatchBucket],
    ) -> None:
        kind = item.get("kind")
        if isinstance(kind, str) and kind.strip().lower() not in {"", "face"}:
            return
        refs = _filter_refs(item.get("evidence_refs"), allowed, fallback_refs)
        mouth_activity = _optional_unit_float(item.get("mouth_activity"))
        bbox = _parse_bbox(item.get("bbox", item.get("bounding_box")))
        raw_track = item.get("track_id")
        track_id = raw_track.strip() if isinstance(raw_track, str) and raw_track.strip() else None

        raw_entity = item.get("entity_id")
        if isinstance(raw_entity, str) and raw_entity.strip():
            conf = _unit_float(item.get("confidence"), 0.9)
            self._record_hit(
                raw_entity.strip(),
                conf,
                refs,
                "direct",
                matches,
                mouth_activity=mouth_activity,
                bbox=bbox,
                track_id=track_id,
            )
            return
        raw_vec = item.get("embedding")
        if raw_vec is None:
            raw_vec = item.get("descriptor")
        unit = _try_normalize_vector(raw_vec)
        if unit is None:
            return
        matched = self._match_gallery(unit)
        det_conf = _unit_float(item.get("confidence"), 1.0)
        if matched is None:
            if not self._open_set_clustering:
                return
            cluster_id, cluster_sim = self.match_or_cluster(unit.tolist(), quality=det_conf)
            if cluster_id == "unknown_face":
                return
            matched = (cluster_id, max(0.0, min(1.0, cluster_sim)))
        entity_id, sim = matched
        self._record_hit(
            entity_id,
            max(0.0, min(1.0, sim * det_conf)),
            refs,
            "embedding" if not entity_id.startswith("face_cluster_") else "open_set_cluster",
            matches,
            mouth_activity=mouth_activity,
            bbox=bbox,
            track_id=track_id,
        )

    def _record_face_object(
        self,
        face: object,
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, _FaceMatchBucket],
    ) -> None:
        if isinstance(face, Mapping):
            self._record_mapping(face, allowed, fallback_refs, matches)
            return
        rec: dict[str, object] = {}
        raw_entity = getattr(face, "entity_id", None)
        if isinstance(raw_entity, str) and raw_entity.strip():
            rec["entity_id"] = raw_entity.strip()
        raw_vec = getattr(
            face, "values", getattr(face, "embedding", getattr(face, "descriptor", None))
        )
        if raw_vec is not None:
            rec["embedding"] = raw_vec
        if (
            "entity_id" not in rec
            and not self._gallery
            and not (self._open_set_clustering and raw_vec is not None)
        ):
            face_label = getattr(face, "face_label", None)
            if isinstance(face_label, str) and face_label.strip():
                rec["entity_id"] = face_label.strip()
        for attr, key in (
            ("confidence", "confidence"),
            ("mouth_activity", "mouth_activity"),
            ("bounding_box", "bbox"),
            ("bbox", "bbox"),
            ("track_id", "track_id"),
            ("evidence_refs", "evidence_refs"),
        ):
            val = getattr(face, attr, None)
            if val is not None and key not in rec:
                rec[key] = val
        if rec:
            self._record_mapping(rec, allowed, fallback_refs, matches)

    def _extract_from_backend(
        self,
        plugin_input: PluginInput,
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, _FaceMatchBucket],
    ) -> None:
        assert self._backend is not None
        with ExitStack() as stack:
            assets = _extract_face_assets(plugin_input, self._asset_resolver, stack)
            if _is_strict_face_backend(self._backend):
                assets = tuple(
                    asset for asset in assets if isinstance(asset, AssetRef) and asset.is_resolved
                )
                if not assets:
                    self._extract_from_slices(plugin_input, allowed, matches)
                    return
            if not assets:
                return
            for analysis in self._backend.analyze(assets):
                if isinstance(analysis, Mapping):
                    self._record_mapping(analysis, allowed, fallback_refs, matches)
                    continue
                faces = getattr(analysis, "faces", None)
                if isinstance(faces, Iterable) and not isinstance(faces, str | bytes | bytearray):
                    for face in faces:
                        self._record_face_object(face, allowed, fallback_refs, matches)
                else:
                    self._record_face_object(analysis, allowed, fallback_refs, matches)

    def _match_vector_and_record(
        self,
        raw_vec: object,
        refs: tuple[str, ...],
        matches: dict[str, _FaceMatchBucket],
    ) -> None:
        unit = _try_normalize_vector(raw_vec)
        if unit is None:
            return
        matched = self._match_gallery(unit)
        if matched is not None:
            self._record_hit(matched[0], matched[1], refs, "embedding", matches)
            return
        if self._open_set_clustering:
            cluster_id, sim = self.match_or_cluster(unit.tolist())
            if cluster_id != "unknown_face":
                self._record_hit(
                    cluster_id, max(0.0, min(1.0, sim)), refs, "open_set_cluster", matches
                )

    def _extract_from_slices(
        self,
        plugin_input: PluginInput,
        allowed: frozenset[str],
        matches: dict[str, _FaceMatchBucket],
    ) -> None:
        for channel_id, sl in plugin_input.channel_slices.items():
            if not _is_face_slice(channel_id, sl):
                continue
            refs = _slice_refs(plugin_input.span_id, channel_id, sl)
            arr = sl.samples_array()
            if arr.shape[0] > 0 and arr.shape[1] > 0:
                for row in arr:
                    self._match_vector_and_record(row, refs, matches)
            elif isinstance(sl.rollup, Mapping) and "mean" in sl.rollup:
                self._match_vector_and_record(sl.rollup.get("mean"), refs, matches)
            for rec in _rollup_records(sl):
                self._record_mapping(rec, allowed, refs, matches)

    def _build_output(
        self,
        plugin_input: PluginInput,
        matches: dict[str, _FaceMatchBucket],
    ) -> PluginOutput:
        if not matches:
            return PluginOutput()
        mono_start, mono_end = plugin_input.mono_window_ns
        claims: list[ClaimDraft] = []
        for entity_id in sorted(matches):
            bucket = matches[entity_id]
            dedup_refs = tuple(dict.fromkeys(bucket.refs)) or (plugin_input.span_id,)
            confidence = round(sum(bucket.scores) / len(bucket.scores), 4)
            obj: dict[str, object] = {
                "entity_id": entity_id,
                "embedding_space_id": self._manifest.embedding_space_id,
                "match_mode": bucket.mode,
                "detections": len(bucket.scores),
                "confidence": confidence,
            }
            if bucket.mouth_activities:
                obj["mouth_activity"] = round(max(bucket.mouth_activities), 4)
            if bucket.bbox is not None:
                obj["bbox"] = [round(v, 4) for v in bucket.bbox]
                # OpenCVFaceAnalyzer emits normalized (x, y, width, height) boxes.
                center_x = bucket.bbox[0] + 0.5 * bucket.bbox[2]
                if 0.0 <= center_x <= 1.0:
                    # +azimuth is counter-clockwise (left of boresight), matching MicArrayGeometry.
                    obj["visual_azimuth_deg"] = round((0.5 - center_x) * self._camera_fov_deg, 2)
            obj["quality"] = confidence
            if bucket.track_id is not None:
                obj["track_id"] = bucket.track_id
            claims.append(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id=entity_id,
                    predicate="face_observed",
                    object_value=obj,
                    confidence=confidence,
                    evidence_refs=dedup_refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                )
            )
        return PluginOutput(claims=tuple(claims))
