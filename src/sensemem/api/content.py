"""The one strict content-part contract REST and MCP both accept.

REST and MCP validate the same ordered `input_text`, `input_image`, and `input_file` union and
normalize it into the same public `ContentInput`. This module is that decoder; the transports
only wrap it in their own request and tool models.

`_InputText`, `_InputImage`, and `_InputFile` keep their leading underscore because FastAPI names
OpenAPI schema components after the class: renaming one is a published REST contract change, not a
style fix.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property
from typing import Annotated, Literal, TypeAlias

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)
from pydantic import ValidationError as PydanticValidationError

from sensemem.content import AssetRef, Blob, ContentInput
from sensemem.context_values import ContextBudget, ContextSupplement
from sensemem.exceptions import ValidationError
from sensemem.types import MemoryCategory, Modality

MAX_TEXT_CHARACTERS = 65_536
# Bounds one decoded inline media value before any model or storage work. REST additionally caps
# the whole request body, which is why the two surfaces can share one decoder limit.
MAX_INLINE_MEDIA_BYTES = 8 * 1024 * 1024
MAX_CONTENT_PARTS = 16

# Non-empty, non-padded identifier or short text shared by REST bodies and MCP arguments.
Identifier = Annotated[str, StringConstraints(min_length=1, pattern=r"^\S(?:.*\S)?$")]
Text = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=MAX_TEXT_CHARACTERS,
    ),
]
PartId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
MediaType = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_lower=True,
        pattern=r"^[a-z0-9!#$&^_.+-]+/(?:\*|[a-z0-9!#$&^_.+-]+)$",
    ),
]
Filename = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=255,
        pattern=r"^[^/\\\x00-\x1f\x7f]+$",
    ),
]
Source = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8_192)]
# The numeric bounds the request and tool models share. `strict=True` keeps a float out of an
# integer field, which JSON would otherwise round into a silently different request.
Limit = Annotated[int, Field(strict=True, ge=1, le=100)]
Chars = Annotated[int, Field(strict=True, ge=1, le=MAX_TEXT_CHARACTERS)]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Seconds = Annotated[float, Field(gt=0.0)]
Milliseconds = Annotated[int, Field(strict=True, ge=1)]
# Zero is a real budget here -- a text-only bundle -- so this floor is not one.
MediaItems = Annotated[int, Field(strict=True, ge=0)]
# The published compilation defaults are the SDK value's, never a second copy of the numbers.
_BUDGET = ContextBudget()


class StrictModel(BaseModel):
    """Reject every field the public contract does not name."""

    model_config = ConfigDict(extra="forbid")


class ContextSupplementInput(StrictModel):
    """The shared temporary-evidence input used by REST and MCP compilation."""

    content: Text
    source: Source
    observed_at: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _expiry_follows_observation(self) -> ContextSupplementInput:
        if (
            self.observed_at is not None
            and self.expires_at is not None
            and self.expires_at <= self.observed_at
        ):
            raise ValueError("expires_at must follow observed_at")
        return self


def context_supplements(values: Sequence[ContextSupplementInput]) -> tuple[ContextSupplement, ...]:
    """Decode already-validated transport values at the shared SDK boundary."""
    return tuple(
        ContextSupplement(item.content, item.source, item.observed_at, item.expires_at)
        for item in values
    )


class _InputText(StrictModel):
    type: Literal["input_text"]
    text: Text


@dataclass(frozen=True)
class _DecodedMedia:
    data: bytes
    media_type: str
    name: str | None

    @cached_property
    def blob(self) -> Blob:
        return Blob(data=self.data, media_type=self.media_type, name=self.name)


class _InputImage(StrictModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["input_image"]
    image_url: Source | None = None
    file_id: PartId | None = None
    _value: _DecodedMedia | AssetRef | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def require_one_source(self) -> _InputImage:
        if self._value is not None:
            return self
        _one_source(image_url=self.image_url, file_id=self.file_id)
        if self.image_url is not None:
            media_type, data = _validate_data_url(self.image_url)
            if not media_type.startswith("image/"):
                raise ValueError("input_image data must have an image media type")
            self._value = _DecodedMedia(data, media_type, None)
        else:
            assert self.file_id is not None
            self._value = AssetRef(id=self.file_id, modality=Modality.IMAGE)
        return self


class _InputFile(StrictModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["input_file"]
    file_url: Source | None = None
    file_data: str | None = None
    file_id: PartId | None = None
    media_type: MediaType | None = None
    filename: Filename | None = None
    _value: _DecodedMedia | AssetRef | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def require_one_source(self) -> _InputFile:
        if self._value is not None:
            return self
        _one_source(file_url=self.file_url, file_data=self.file_data, file_id=self.file_id)
        if self.media_type is not None and self.media_type.split("/", 1)[0] not in {
            "image",
            "video",
            "audio",
        }:
            raise ValueError("media_type must be image, video, or audio")
        if self.file_url is not None:
            embedded_type, data = _validate_data_url(self.file_url)
            if self.media_type is not None and not _media_type_matches(
                self.media_type, embedded_type
            ):
                raise ValueError("media_type contradicts the data URL")
            self._value = _DecodedMedia(data, embedded_type, self.filename)
        elif self.file_data is not None:
            if self.media_type is None:
                raise ValueError("media_type is required with file_data")
            if self.media_type.endswith("/*"):
                raise ValueError("file_data requires a concrete media_type")
            self._value = _DecodedMedia(
                decode_base64(self.file_data), self.media_type, self.filename
            )
        else:
            assert self.file_id is not None
            self._value = _file_reference(self.file_id, self.media_type)
        return self


InputPart: TypeAlias = Annotated[
    _InputText | _InputImage | _InputFile,
    Field(discriminator="type"),
]
Parts = Annotated[tuple[InputPart, ...], Field(min_length=1, max_length=MAX_CONTENT_PARTS)]
Content: TypeAlias = Text | Parts
_CONTENT_ADAPTER: TypeAdapter[Content] = TypeAdapter(Content)
_INPUT_PART_ADAPTER: TypeAdapter[InputPart] = TypeAdapter(InputPart)


def content_input(content: Content) -> ContentInput:
    """Normalize validated transport parts into one public ordered content value."""
    if isinstance(content, str):
        return content
    return tuple(_part_atom(part) for part in content)


def decode_input_part(value: object) -> str | Blob | AssetRef:
    """Validate and decode one JSON transport part into its SDK content atom."""
    try:
        part = _INPUT_PART_ADAPTER.validate_python(value)
    except PydanticValidationError as error:
        raise ValidationError(error.errors()[0]["msg"]) from None
    return _part_atom(part)


def decode_content(value: object) -> ContentInput:
    """Validate and decode a JSON string or part list using the shared transport contract."""
    try:
        validated = _CONTENT_ADAPTER.validate_python(value)
    except PydanticValidationError as error:
        raise ValidationError(error.errors()[0]["msg"]) from None
    return content_input(validated)


def _part_atom(part: InputPart) -> str | Blob | AssetRef:
    if isinstance(part, _InputText):
        return part.text
    assert part._value is not None
    return part._value.blob if isinstance(part._value, _DecodedMedia) else part._value


# The compilation bounds both transports accept. REST publishes it as `ContextBudgetRequest` and
# MCP under this name, so REST subclasses rather than reuses the class: each SDK names its schema
# component after the class, and renaming one is a published contract change. No docstring, for
# the same reason -- it would become a schema `description` neither surface publishes today.
class ContextBudgetInput(StrictModel):
    max_chars: Chars = _BUDGET.max_chars
    max_items: Limit = _BUDGET.max_items
    # Grounded media parts, not their price: 0 compiles a text-only bundle, null lets
    # `max_chars` alone decide.
    max_media_items: MediaItems | None = None
    memory_types: Annotated[list[MemoryCategory], Field(min_length=1)] | None = None
    min_confidence: Confidence = _BUDGET.min_confidence
    # `ContextBudget.freshness` is a timedelta; JSON carries the same bound as seconds.
    freshness_seconds: Seconds | None = None
    max_latency_ms: Milliseconds | None = None
    selected_proofs: bool = False

    @field_validator("freshness_seconds")
    @classmethod
    def validate_freshness_range(cls, value: float | None) -> float | None:
        if value is None:
            return None
        try:
            timedelta(seconds=value)
        except OverflowError:
            raise ValueError("freshness_seconds is outside the supported duration range") from None
        return value


def context_budget(request: ContextBudgetInput | None) -> ContextBudget | None:
    """Translate the transport budget into the SDK value, which validates every bound."""
    if request is None:
        return None
    return ContextBudget(
        max_chars=request.max_chars,
        max_items=request.max_items,
        max_media_items=request.max_media_items,
        memory_types=None if request.memory_types is None else frozenset(request.memory_types),
        min_confidence=request.min_confidence,
        freshness=(
            None
            if request.freshness_seconds is None
            else timedelta(seconds=request.freshness_seconds)
        ),
        max_latency_ms=request.max_latency_ms,
        selected_proofs=request.selected_proofs,
    )


def decode_base64(value: str) -> bytes:
    """Decode one bounded inline media value, rejecting oversize input before decoding."""
    maximum_encoded = 4 * ((MAX_INLINE_MEDIA_BYTES + 2) // 3)
    if len(value) > maximum_encoded:
        raise ValueError(f"inline media must not exceed {MAX_INLINE_MEDIA_BYTES} bytes")
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("file_data must be valid base64") from error
    if len(data) > MAX_INLINE_MEDIA_BYTES:
        raise ValueError(f"inline media must not exceed {MAX_INLINE_MEDIA_BYTES} bytes")
    return data


def _file_reference(file_id: str, media_type: str | None) -> AssetRef:
    if media_type is None:
        return AssetRef(id=file_id)
    if media_type.endswith("/*"):
        return AssetRef(id=file_id, modality=Modality(media_type.split("/", 1)[0]))
    return AssetRef(id=file_id, media_type=media_type)


def _one_source(**sources: object) -> None:
    if sum(source is not None for source in sources.values()) != 1:
        raise ValueError(f"exactly one of {', '.join(sources)} is required")


def _media_type_matches(expected: str, actual: str) -> bool:
    return expected == actual or (
        expected.endswith("/*") and expected.split("/", 1)[0] == actual.split("/", 1)[0]
    )


def _validate_data_url(value: str) -> tuple[str, bytes]:
    if not value.startswith("data:"):
        raise ValueError("remote URLs are not accepted; fetch media before calling SenseMem")
    header, separator, payload = value.partition(",")
    if not separator or not header.endswith(";base64"):
        raise ValueError("data URL must contain base64 media bytes")
    media_type = header.removeprefix("data:").removesuffix(";base64").lower()
    if not media_type or "/" not in media_type:
        raise ValueError("data URL must declare a media type")
    return media_type, decode_base64(payload)
