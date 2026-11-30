"""Small contracts and pure helpers shared only by benchmark modules."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from enum import Enum
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, StringConstraints

from sensemem import Modality

NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=2_048),
]
Identifier = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
]


class ContractModel(BaseModel):
    """Strictly shaped, immutable benchmark value."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class MediaKind(str, Enum):
    """Media kinds present in benchmark releases."""

    IMAGE = "image"
    VIDEO = "video"


MODALITY_BY_SUFFIX: Mapping[str, Modality] = {
    ".aac": Modality.AUDIO,
    ".flac": Modality.AUDIO,
    ".jpeg": Modality.IMAGE,
    ".jpg": Modality.IMAGE,
    ".m4a": Modality.AUDIO,
    ".mkv": Modality.VIDEO,
    ".mov": Modality.VIDEO,
    ".mp3": Modality.AUDIO,
    ".mp4": Modality.VIDEO,
    ".png": Modality.IMAGE,
    ".wav": Modality.AUDIO,
    ".webm": Modality.VIDEO,
}


def absolute_http_url(value: str) -> bool:
    """Check an absolute HTTP(S) URL accepted by benchmark clients."""
    if any(character.isspace() for character in value) or "\\" in value:
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme.casefold() in {"http", "https"}
        and parsed.hostname is not None
        and (port is None or 1 <= port <= 65_535)
    )


def positive_int(value: str) -> int:
    """Parse a positive integer CLI argument."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed
