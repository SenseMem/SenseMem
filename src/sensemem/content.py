"""Content values and pure operations for the public SDK."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

from sensemem._validation import (
    SHA256_PATTERN,
    non_negative_int,
    nonempty_text,
    open_media_type,
    optional_media_type,
    optional_text,
    require_matching_media_type,
)
from sensemem.exceptions import ValidationError
from sensemem.types import Modality

MAX_CONTENT_PARTS = 128


@dataclass(frozen=True, slots=True)
class Blob:
    """Immutable inline media bytes with an explicit IANA media type."""

    data: bytes = field(repr=False)
    media_type: str
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes) or not self.data:
            raise ValidationError("Blob data must be non-empty bytes")
        object.__setattr__(self, "media_type", open_media_type(self.media_type))
        object.__setattr__(self, "name", optional_text(self.name, "Blob name"))


@dataclass(frozen=True, slots=True)
class AssetRef:
    """A local asset, or an opaque ID for Memory to resolve from SQLite."""

    id: str
    modality: Modality | None = None
    media_type: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    name: str | None = None
    path: Path | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", nonempty_text(self.id, "asset id"))
        modality = self.modality
        if modality is not None and not isinstance(modality, Modality):
            try:
                modality = Modality(modality)
            except (TypeError, ValueError):
                raise ValidationError("asset modality is invalid") from None
        if modality in {Modality.TEXT, Modality.OMNI}:
            raise ValidationError("asset modality must be image, video, or audio")
        resolved_media_type = optional_media_type(self.media_type)
        if modality is not None and resolved_media_type is not None:
            require_matching_media_type(modality, resolved_media_type)
        if self.size_bytes is not None:
            non_negative_int(self.size_bytes, "asset size_bytes")
        if self.sha256 is not None and (
            not isinstance(self.sha256, str) or SHA256_PATTERN.fullmatch(self.sha256) is None
        ):
            raise ValidationError("asset sha256 must be 64 lowercase hexadecimal characters")
        path = self.path
        if path is not None:
            try:
                path = Path(path)
            except TypeError:
                raise ValidationError("asset path must be a filesystem path") from None
        object.__setattr__(self, "modality", modality)
        object.__setattr__(self, "media_type", resolved_media_type)
        object.__setattr__(self, "name", optional_text(self.name, "asset name"))
        object.__setattr__(self, "path", path)

    @property
    def is_resolved(self) -> bool:
        """Whether this reference carries all metadata required by a model adapter."""
        return (
            self.modality is not None
            and self.media_type is not None
            and self.size_bytes is not None
            and self.sha256 is not None
            and self.path is not None
        )


ContentAtom: TypeAlias = str | Path | Blob | AssetRef


ContentInput: TypeAlias = ContentAtom | Sequence[ContentAtom]


def content_atoms(content: object, *, name: str = "content") -> tuple[ContentAtom, ...]:
    if isinstance(content, (str, Path, Blob, AssetRef)):
        return (content,)
    if isinstance(content, bytes) or not isinstance(content, Sequence):
        raise ValidationError(f"{name} must be text, media, or an ordered sequence of them")
    atoms = tuple(content)
    if not atoms:
        raise ValidationError(f"{name} must not be empty")
    if len(atoms) > MAX_CONTENT_PARTS:
        raise ValidationError(f"{name} must not exceed {MAX_CONTENT_PARTS} parts")
    if any(not isinstance(atom, (str, Path, Blob, AssetRef)) for atom in atoms):
        raise ValidationError(f"{name} contains an unsupported input value")
    return atoms


def normalize_content_input(
    value: object, *, strip_text: bool = False, name: str = "content"
) -> ContentInput:
    atoms = content_atoms(value, name=name)
    if strip_text:
        text_name = "stream text" if len(atoms) > 1 and name == "stream content" else name
        atoms = tuple(
            nonempty_text(atom, text_name) if isinstance(atom, str) else atom for atom in atoms
        )
    return atoms[0] if len(atoms) == 1 else atoms


def snapshot_content(content: ContentInput) -> ContentInput:
    atoms = content_atoms(content)
    if any(isinstance(atom, Path) for atom in atoms):
        raise ValidationError("prefetch paths are mutable; use Blob or AssetRef")
    return atoms[0] if len(atoms) == 1 else atoms


def _stream_content(value: object) -> ContentInput:
    return normalize_content_input(value, strip_text=True, name="stream content")


def _assets(value: Sequence[AssetRef], modality: Modality) -> tuple[AssetRef, ...]:
    assets = tuple(value)
    if any(not isinstance(asset, AssetRef) or not asset.is_resolved for asset in assets):
        raise ValidationError("record assets must contain resolved AssetRef values")
    kinds = {asset.modality for asset in assets}
    if modality is Modality.TEXT and assets:
        raise ValidationError("text memories must not contain media assets")
    if modality in {Modality.IMAGE, Modality.VIDEO, Modality.AUDIO} and (
        not assets or kinds != {modality}
    ):
        raise ValidationError("memory modality does not match its assets")
    if modality is Modality.OMNI and len(kinds) < 2:
        raise ValidationError("omni memories must contain at least two media modalities")
    return assets


@dataclass(frozen=True, slots=True)
class ContentPart:
    """One original text/media position, or a separately labelled derived text section."""

    kind: Literal["text", "asset", "audio_transcript", "visual_description", "model_interpretation"]
    value: str

    def __post_init__(self) -> None:
        if self.kind not in {
            "text",
            "asset",
            "audio_transcript",
            "visual_description",
            "model_interpretation",
        }:
            raise ValidationError("content part kind is invalid")
        nonempty_text(self.value, "content part value")


DerivedViewKind: TypeAlias = Literal[
    "audio_transcript",
    "visual_description",
    "facts",
    "speech_identities",
    "face_identities",
    "model_interpretation",
    "stage_interpretation",
    "tool_output",
]
_DERIVED_VIEW_KINDS = frozenset(
    {
        "audio_transcript",
        "visual_description",
        "facts",
        "speech_identities",
        "face_identities",
        "model_interpretation",
        "stage_interpretation",
        "tool_output",
    }
)


@dataclass(frozen=True, slots=True)
class DerivedView:
    """Machine-derived view stored separately from original caller content."""

    kind: DerivedViewKind
    text: str
    asset_id: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _DERIVED_VIEW_KINDS:
            raise ValidationError("derived view kind is invalid")
        object.__setattr__(self, "text", nonempty_text(self.text, "derived view text"))
        object.__setattr__(self, "asset_id", optional_text(self.asset_id, "derived view asset_id"))
        object.__setattr__(self, "source", optional_text(self.source, "derived view source"))
