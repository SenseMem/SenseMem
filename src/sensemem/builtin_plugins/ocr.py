"""Built-in OCR text extraction plugin speaking only OmniPluginABI."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol, runtime_checkable

from sensemem.content import AssetRef
from sensemem.exceptions import ValidationError
from sensemem.models.base import ModelInput, VisionDescriptionBackend
from sensemem.plugin_abi import (
    ChannelSlice,
    ClaimDraft,
    IsolationMode,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)
from sensemem.types import Modality

OCRReader = Callable[[PluginInput], Sequence[tuple[str, float]]]
AssetResolver = Callable[[PluginInput], Sequence[object]]


@runtime_checkable
class _OCRReadBackend(Protocol):
    def read(self, plugin_input: PluginInput) -> Sequence[object]: ...


@runtime_checkable
class _VisionDescribeBackend(Protocol):
    def describe(self, assets: Sequence[object]) -> Sequence[object]: ...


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
    resolved_mt = (
        media_type
        if media_type.lower().startswith(prefix)
        else ("video/mp4" if modality is Modality.VIDEO else "image/jpeg")
    )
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


_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"idle_backfill", "lazy_read_time"})


def _is_ocr_slice(channel_id: str, sl: ChannelSlice) -> bool:
    cid = channel_id.lower()
    if cid == "vision.ocr" or "ocr" in cid or "cam" in cid or "vision" in cid:
        return True
    return sl.media_type.startswith(("image/", "video/"))


def _slice_refs(span_id: str, channel_id: str, sl: ChannelSlice) -> tuple[str, ...]:
    refs: list[str] = [f"{span_id}:{channel_id}"]
    refs.extend(sl.blob_ids[:16])
    return tuple(dict.fromkeys(refs))


def _unit_float(value: object, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    num = float(value)
    if not math.isfinite(num):
        return default
    return max(0.0, min(1.0, num))


def _parse_region_entry(entry: object, default_conf: float) -> tuple[str, float] | None:
    if isinstance(entry, str) and entry.strip():
        return entry.strip(), default_conf
    if isinstance(entry, Mapping):
        kind = entry.get("kind")
        if isinstance(kind, str) and kind.strip().lower() not in {"", "text", "ocr"}:
            return None
        raw_text = entry.get("text")
        if raw_text is None:
            raw_text = entry.get("glyphs")
        if isinstance(raw_text, str) and raw_text.strip():
            return raw_text.strip(), _unit_float(entry.get("confidence"), default_conf)
        return None
    if (
        isinstance(entry, Sequence)
        and not isinstance(entry, str | bytes | bytearray)
        and len(entry) == 2
    ):
        raw_text, raw_conf = entry[0], entry[1]
        if isinstance(raw_text, str) and raw_text.strip():
            return raw_text.strip(), _unit_float(raw_conf, default_conf)
    return None


def _regions_from_container(
    container: Mapping[str, object], default_conf: float
) -> list[tuple[str, float]]:
    regions: list[tuple[str, float]] = []
    for key in ("regions", "blocks", "lines", "texts"):
        raw_items = container.get(key)
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, str | bytes | bytearray):
            continue
        for item in raw_items:
            parsed = _parse_region_entry(item, default_conf)
            if parsed is not None:
                regions.append(parsed)
    if regions:
        return regions
    for key in ("ocr_text", "text"):
        raw_text = container.get(key)
        if isinstance(raw_text, str) and raw_text.strip():
            return [(raw_text.strip(), _unit_float(container.get("confidence"), default_conf))]
    return []


def _extract_rollup_regions(
    rollup: Mapping[str, object], default_conf: float
) -> list[tuple[str, float]]:
    summary = rollup.get("summary")
    if isinstance(summary, str) and summary.strip():
        return [(summary.strip(), default_conf)]
    containers: list[Mapping[str, object]] = [rollup]
    if isinstance(summary, Mapping):
        containers.insert(0, summary)
    for container in containers:
        found = _regions_from_container(container, default_conf)
        if found:
            return found
    return []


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


def _extract_ocr_assets(
    plugin_input: PluginInput,
    asset_resolver: AssetResolver | None,
    stack: ExitStack,
) -> tuple[object, ...]:
    if asset_resolver is not None:
        return tuple(asset_resolver(plugin_input))
    assets: list[object] = []
    tmp_dir: Path | None = None
    for channel_id, sl in plugin_input.channel_slices.items():
        if not _is_ocr_slice(channel_id, sl):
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
                tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sm_ocr_")))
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


def _validate_ocr_backend(candidate: object) -> _OCRReadBackend | _VisionDescribeBackend:
    if not isinstance(candidate, _OCRReadBackend) and not isinstance(
        candidate, _VisionDescribeBackend
    ):
        raise ValidationError("OCR backend must implement read(plugin_input) or describe(assets)")
    close_fn = getattr(candidate, "close", None)
    if close_fn is not None and not callable(close_fn):
        raise ValidationError("OCR backend close attribute must be callable")
    return candidate


class OCRPlugin:
    """Reference built-in OCR plugin over OmniPluginABI.

    Accepts a pluggable ``reader`` callable returning ``(text, confidence)`` pairs, a
    structural ``read(plugin_input)`` / ``describe(assets)`` backend, or reads
    ``vision.ocr`` / visual channel ``rollup["summary"]`` text regions. Emits
    structured ``ocr_text`` observation claims with exact ``evidence_refs`` and an
    ``ocr_text`` derived view.
    """

    def __init__(
        self,
        *,
        reader: OCRReader | _OCRReadBackend | _VisionDescribeBackend | None = None,
        backend: _OCRReadBackend | _VisionDescribeBackend | None = None,
        asset_resolver: AssetResolver | None = None,
        owns_backend: bool = False,
        min_confidence: float = 0.0,
        default_confidence: float = 0.85,
        version: str = "1.0.0",
        isolation: IsolationMode = "thread",
        timeout_ms: int = 2000,
        max_concurrency: int = 2,
        cost_units: float = 1.5,
        max_standby: int = 0,
    ) -> None:
        for label, value in (
            ("min_confidence", min_confidence),
            ("default_confidence", default_confidence),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValidationError(f"{label} must be within [0.0, 1.0]")
        if reader is not None and backend is not None:
            raise ValidationError("provide at most one of reader or backend")
        if asset_resolver is not None and not callable(asset_resolver):
            raise ValidationError("asset_resolver must be callable")

        resolved_reader: OCRReader | None = None
        resolved_backend: _OCRReadBackend | _VisionDescribeBackend | None = None
        if reader is not None:
            if callable(reader):
                resolved_reader = reader
            else:
                resolved_backend = _validate_ocr_backend(reader)
        elif backend is not None:
            resolved_backend = _validate_ocr_backend(backend)

        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.ocr",
            version=version,
            capabilities=frozenset({"perception.ocr"}),
            accepted_media_types=frozenset({"image/*", "video/*"}),
            trigger_tiers=_DEFAULT_TIERS,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            max_standby=max_standby,
            produces_predicates=frozenset({"ocr_text"}),
            produced_media_types=frozenset({"text/plain"}),
            fidelity_loss_rank=2,
        )
        self._reader = resolved_reader
        self._backend = resolved_backend
        self._asset_resolver = asset_resolver
        self._owns_backend = bool(owns_backend)
        self._min_confidence = float(min_confidence)
        self._default_confidence = float(default_confidence)

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        regions: list[tuple[str, float, tuple[str, ...]]] = []
        if self._reader is not None:
            refs = self._default_refs(plugin_input)
            for raw_text, raw_conf in self._reader(plugin_input):
                clean = raw_text.strip()
                if not clean:
                    continue
                if (
                    isinstance(raw_conf, bool)
                    or not math.isfinite(raw_conf)
                    or not (0.0 <= raw_conf <= 1.0)
                ):
                    raise ValidationError("OCR region confidence must be within [0.0, 1.0]")
                if raw_conf >= self._min_confidence:
                    regions.append((clean, float(raw_conf), refs))
        elif self._backend is not None:
            self._extract_from_backend(plugin_input, regions)
        else:
            self._extract_from_slices(plugin_input, regions)
        return self._build_output(plugin_input, regions)

    def close(self) -> None:
        if self._owns_backend and self._backend is not None:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()
        return None

    def _extract_from_backend(
        self,
        plugin_input: PluginInput,
        out: list[tuple[str, float, tuple[str, ...]]],
    ) -> None:
        assert self._backend is not None
        refs = self._default_refs(plugin_input)
        with ExitStack() as stack:
            if isinstance(self._backend, _OCRReadBackend):
                raw_entries = self._backend.read(plugin_input)
            else:
                assets = _extract_ocr_assets(plugin_input, self._asset_resolver, stack)
                if isinstance(self._backend, VisionDescriptionBackend):
                    resolved_inputs = [
                        ModelInput(assets=(asset,))
                        for asset in assets
                        if isinstance(asset, AssetRef) and asset.is_resolved
                    ]
                    if not resolved_inputs:
                        self._extract_from_slices(plugin_input, out)
                        return
                    raw_entries = self._backend.describe(resolved_inputs)
                else:
                    if not assets:
                        return
                    raw_entries = self._backend.describe(assets)
            for entry in raw_entries:
                parsed = _parse_region_entry(entry, self._default_confidence)
                if parsed is not None and parsed[1] >= self._min_confidence:
                    out.append((parsed[0], parsed[1], refs))

    def _default_refs(self, plugin_input: PluginInput) -> tuple[str, ...]:
        refs: list[str] = []
        for channel_id, sl in plugin_input.channel_slices.items():
            if _is_ocr_slice(channel_id, sl):
                refs.extend(_slice_refs(plugin_input.span_id, channel_id, sl))
        return tuple(dict.fromkeys(refs)) if refs else (plugin_input.span_id,)

    def _extract_from_slices(
        self,
        plugin_input: PluginInput,
        out: list[tuple[str, float, tuple[str, ...]]],
    ) -> None:
        for channel_id, sl in plugin_input.channel_slices.items():
            if not _is_ocr_slice(channel_id, sl):
                continue
            if not isinstance(sl.rollup, Mapping):
                continue
            refs = _slice_refs(plugin_input.span_id, channel_id, sl)
            for text, conf in _extract_rollup_regions(sl.rollup, self._default_confidence):
                if conf >= self._min_confidence:
                    out.append((text, conf, refs))

    def _build_output(
        self,
        plugin_input: PluginInput,
        regions: Sequence[tuple[str, float, tuple[str, ...]]],
    ) -> PluginOutput:
        if not regions:
            return PluginOutput()
        mono_start, mono_end = plugin_input.mono_window_ns
        claims: list[ClaimDraft] = []
        all_refs: list[str] = []
        texts: list[str] = []
        meta_regions: list[dict[str, object]] = []
        for idx, (text, conf, refs) in enumerate(regions):
            rounded = round(conf, 4)
            all_refs.extend(refs)
            texts.append(text)
            meta_regions.append({"text": text, "confidence": rounded, "region_index": idx})
            claims.append(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="ocr_text",
                    object_value={"text": text, "confidence": rounded, "region_index": idx},
                    confidence=rounded,
                    evidence_refs=refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                )
            )
        combined_refs = tuple(dict.fromkeys(all_refs)) or (plugin_input.span_id,)
        derived = PluginDerivedView(
            kind="ocr_text",
            text="\n".join(texts),
            evidence_refs=combined_refs,
            metadata={"region_count": len(regions), "regions": meta_regions},
        )
        return PluginOutput(claims=tuple(claims), derived_views=(derived,))
