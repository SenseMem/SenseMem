"""ContactSheetPlugin: labeled visual preview grid renderer outside the pure kernel.

Packs up to `rows * cols` raw image/video keyframes into one compact JPEG contact sheet
with `[ref=k]` corner labels so VLMs/Omni-LLMs can triage many candidates in ~1k tokens
before lazily calling `inspect_raw` on full-resolution bytes.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sensemem.plugin_abi import (
    OmniPlugin,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

PLUGIN_ID = "sensemem.plugin.contact_sheet"


@dataclass(frozen=True, slots=True)
class ContactSheetTile:
    """One labeled candidate visual frame to draw on a contact sheet."""

    ref_index: int
    path: Path | None = None
    data: bytes | None = None
    media_type: str = "image/jpeg"
    label: str | None = None


def _extract_video_frame_rgb(path: Path | None, data: bytes | None) -> object:
    import av

    src: str | io.BytesIO = str(path) if path is not None else io.BytesIO(data or b"")
    with av.open(src, mode="r") as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            return None
        target_frame: av.VideoFrame | None = None
        for idx, frame in enumerate(container.decode(stream)):
            if isinstance(frame, av.VideoFrame):
                target_frame = frame
                if idx >= 4:
                    break
        if target_frame is None:
            return None
        return target_frame.to_image().convert("RGB")  # type: ignore[no-untyped-call]


def _load_tile_image(tile: ContactSheetTile) -> object:
    from PIL import Image

    if tile.media_type.lower().startswith("video/"):
        return _extract_video_frame_rgb(tile.path, tile.data)
    if tile.path is not None and tile.path.is_file():
        with Image.open(tile.path) as img:
            return img.convert("RGB")
    if tile.data:
        with Image.open(io.BytesIO(tile.data)) as img:
            return img.convert("RGB")
    return None


def render_contact_sheet_jpeg(
    tiles: Sequence[ContactSheetTile],
    *,
    cols: int = 4,
    tile_size: int = 224,
    quality: int = 82,
) -> bytes | None:
    """Render labeled image/video thumbnails into one compact RGB JPEG byte buffer."""
    if not tiles:
        return None
    from PIL import Image, ImageDraw, ImageOps

    loaded: list[tuple[ContactSheetTile, Image.Image]] = []
    for tile in tiles:
        try:
            img = _load_tile_image(tile)
        except Exception:
            img = None
        if not isinstance(img, Image.Image):
            continue
        loaded.append((tile, img))
    if not loaded:
        return None

    n = len(loaded)
    eff_cols = max(1, min(cols, n))
    eff_rows = (n + eff_cols - 1) // eff_cols
    pad = 4
    canvas_w = eff_cols * tile_size + (eff_cols + 1) * pad
    canvas_h = eff_rows * tile_size + (eff_rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, (tile, img) in enumerate(loaded):
        r = idx // eff_cols
        c = idx % eff_cols
        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + pad)
        fitted = ImageOps.contain(img, (tile_size, tile_size), method=Image.Resampling.BILINEAR)
        px = x0 + (tile_size - fitted.width) // 2
        py = y0 + (tile_size - fitted.height) // 2
        canvas.paste(fitted, (px, py))
        badge = tile.label if tile.label else f"ref={tile.ref_index}"
        bw = min(tile_size - 4, max(44, len(badge) * 7 + 10))
        draw.rectangle([x0 + 2, y0 + 2, x0 + 2 + bw, y0 + 20], fill=(0, 0, 0))
        draw.text((x0 + 6, y0 + 5), badge, fill=(255, 255, 255))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def render_preview_jpeg(
    source_path: Path,
    media_type: str,
    *,
    max_dim: int = 384,
    quality: int = 80,
) -> bytes | None:
    """Render one image or video keyframe into a compact bounded JPEG preview."""
    from PIL import Image, ImageOps

    try:
        img = _load_tile_image(
            ContactSheetTile(ref_index=0, path=source_path, media_type=media_type)
        )
    except Exception:
        return None
    if not isinstance(img, Image.Image):
        return None
    fitted = ImageOps.contain(img, (max_dim, max_dim), method=Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    fitted.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


class ContactSheetPlugin(OmniPlugin):
    """Plugin ABI wrapper declaring `image/jpeg` preview rendering (`fidelity_loss_rank=1`)."""

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"preview.contact_sheet"}),
            accepted_media_types=frozenset({"image/*", "video/*"}),
            produced_media_types=frozenset({"image/jpeg"}),
            fidelity_loss_rank=1,
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="thread",
            timeout_ms=5_000,
            max_concurrency=2,
            cost_units=1.0,
            supported_profiles=frozenset(
                {"glasses", "mobile", "edge_host", "embodied_robot", "desktop_assistant"}
            ),
        )

    def materialize_preview(
        self,
        source_path: Path,
        media_type: str,
        cache_dir: Path,
        *,
        content_sha256: str = "",
    ) -> Path | None:
        """Render and atomically cache a JPEG preview on disk, returning its path."""
        if not source_path.is_file():
            return None
        key = (
            content_sha256[:32]
            if content_sha256
            else hashlib.sha256(f"{source_path}:{source_path.stat().st_size}".encode()).hexdigest()[
                :32
            ]
        )
        target_dir = cache_dir / key[:2]
        target_path = target_dir / f"{key}.jpg"
        if target_path.is_file() and target_path.stat().st_size > 0:
            return target_path
        jpeg = render_preview_jpeg(source_path, media_type)
        if jpeg is None:
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target_dir / f".{key}.{hashlib.sha256(jpeg).hexdigest()[:8]}.tmp"
        tmp_path.write_bytes(jpeg)
        tmp_path.replace(target_path)
        return target_path

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        tiles: list[ContactSheetTile] = []
        ref_idx = 1
        for sl in plugin_input.channel_slices.values():
            if not sl.media_type.lower().startswith(("image/", "video/")):
                continue
            rollup = sl.rollup or {}
            paths = rollup.get("asset_paths")
            if isinstance(paths, dict):
                for bid in sl.blob_ids:
                    raw_path = paths.get(bid)
                    if isinstance(raw_path, str):
                        tiles.append(
                            ContactSheetTile(
                                ref_index=ref_idx,
                                path=Path(raw_path),
                                media_type=sl.media_type,
                            )
                        )
                        ref_idx += 1
            elif sl.samples_bytes:
                tiles.append(
                    ContactSheetTile(
                        ref_index=ref_idx,
                        data=sl.samples_bytes,
                        media_type=sl.media_type,
                    )
                )
                ref_idx += 1
        jpeg = render_contact_sheet_jpeg(tiles[:16])
        if jpeg is None:
            return PluginOutput()
        return PluginOutput(
            derived_views=(
                PluginDerivedView(
                    kind="contact_sheet_meta",
                    text=f"Rendered {min(len(tiles), 16)}-tile JPEG contact sheet ({len(jpeg)} bytes).",
                    evidence_refs=(plugin_input.span_id,),
                    metadata={"tile_count": min(len(tiles), 16), "byte_size": len(jpeg)},
                ),
            ),
        )

    def close(self) -> None:
        return None
