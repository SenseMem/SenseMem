"""Bounded EXIF capture metadata from local images, independent of storage and model adapters."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Protocol


class _ExifFields(Protocol):
    def get(self, key: int, /) -> object: ...


class _ExifMap(_ExifFields, Protocol):
    def __contains__(self, key: object, /) -> bool: ...

    def get_ifd(self, key: int, /) -> Mapping[int, object]: ...


class _ImageInfo(Protocol):
    def get(self, key: str, /) -> object: ...


class _OpenedImage(Protocol):
    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def info(self) -> _ImageInfo: ...

    def getexif(self) -> _ExifMap: ...


def image_capture_metadata(
    path: Path, *, opened_image: _OpenedImage | None = None
) -> dict[str, object]:
    """Read bounded EXIF capture data, without decoding pixels or trusting free-form tags.

    Callers that expose this data must verify the original asset's integrity. Invalid or
    unavailable metadata is optional input and must never prevent the pixels being used.
    """
    try:
        from PIL import Image

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) if opened_image is None else nullcontext(opened_image) as image:
                if image.width * image.height > 64_000_000:
                    return {}
                raw = image.info.get("exif")
                if isinstance(raw, bytes) and len(raw) > 1_048_576:
                    return {}
                exif = image.getexif()
                gps = exif.get_ifd(34853) if 34853 in exif else {}
                details = exif.get_ifd(34665) if 34665 in exif else {}
                return _capture_fields(exif, details, gps)
    except Exception:
        # EXIF is untrusted and parsers reject many malformed offsets, types and rationals.
        # Integrity failures are checked by the caller outside this optional parsing boundary.
        return {}


def _capture_fields(
    exif: _ExifFields, details: Mapping[int, object], gps: Mapping[int, object]
) -> dict[str, object]:
    metadata: dict[str, object] = {}
    latitude = _gps_coordinate(gps.get(2), gps.get(1), latitude=True)
    longitude = _gps_coordinate(gps.get(4), gps.get(3), latitude=False)
    if latitude is not None and longitude is not None:
        metadata["gps"] = {"latitude": latitude, "longitude": longitude}
    for date_tag, offset_tag in ((36867, 36881), (36868, 36882), (306, 36880)):
        value = details.get(date_tag, exif.get(date_tag))
        if not isinstance(value, str):
            continue
        value = value.rstrip("\x00")
        if (
            re.fullmatch(
                r"[0-9]{4}:[0-9]{2}:[0-9]{2} (?:[01][0-9]|2[0-3]):[0-9]{2}:[0-9]{2}", value
            )
            is None
        ):
            continue
        try:
            local = datetime.fromisoformat(
                f"{value[:10].replace(':', '-')}T{value[11:]}"
            ).isoformat()
        except ValueError:
            continue
        capture_time = {"local_datetime": local}
        offset = details.get(offset_tag, exif.get(offset_tag))
        if isinstance(offset, str) and _valid_capture_offset(offset.rstrip("\x00")):
            capture_time["utc_offset"] = offset.rstrip("\x00")
        metadata["capture_time"] = capture_time
        break
    return metadata


def _valid_capture_offset(value: str) -> bool:
    if re.fullmatch(r"[+-][0-9]{2}:[0-9]{2}", value) is None:
        return False
    hours, minutes = int(value[1:3]), int(value[4:])
    return minutes < 60 and (hours < 14 or (hours == 14 and minutes == 0))


def _gps_coordinate(value: object, reference: object, *, latitude: bool) -> float | None:
    if isinstance(reference, bytes):
        try:
            reference = reference.decode("ascii")
        except UnicodeDecodeError:
            return None
    if not isinstance(reference, str):
        return None
    reference = reference.rstrip("\x00")
    if reference not in (("N", "S") if latitude else ("E", "W")):
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        return None
    components = []
    for component in value:
        number = _nonnegative_finite_number(component)
        if number is None:
            return None
        components.append(number)
    degrees, minutes, seconds = components
    limit = 90 if latitude else 180
    coordinate = degrees + minutes / 60 + seconds / 3600
    if minutes >= 60 or seconds >= 60 or coordinate > limit:
        return None
    return round(-coordinate if reference in ("S", "W") else coordinate, 8)


def _nonnegative_finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) and number >= 0 else None
