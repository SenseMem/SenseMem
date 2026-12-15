"""Speech and visual analysis values, with source-local naming proposals."""

import math
import re
from dataclasses import dataclass

from pydantic import TypeAdapter
from pydantic import ValidationError as SchemaError

from sensemem._validation import (
    SHA256_PATTERN,
    non_negative_int,
    nonempty_text,
    normalized_bounding_box,
    optional_text,
    printable_label,
    require_ms_range,
    unit_interval,
)
from sensemem.exceptions import ModelError, ValidationError


@dataclass(frozen=True, slots=True)
class SpeakerName:
    speaker_label: str
    name: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.speaker_label, str)
            or re.fullmatch(r"speaker_[1-9][0-9]{0,2}", self.speaker_label) is None
        ):
            raise ValidationError("speaker name must refer to a local speaker_N label")
        object.__setattr__(self, "name", nonempty_text(self.name, "speaker name"))


@dataclass(frozen=True, slots=True)
class VisualDescription:
    text: str = ""
    facts: tuple[str, ...] = ()
    speaker_names: tuple[SpeakerName, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValidationError("visual description text must be text")
        facts = tuple(self.facts)
        names = tuple(self.speaker_names)
        if any(not isinstance(fact, str) or not fact.strip() for fact in facts):
            raise ValidationError("visual facts must be non-empty text")
        if any(not isinstance(name, SpeakerName) for name in names):
            raise ValidationError("visual names must contain SpeakerName values")
        if not self.text.strip() and not facts:
            raise ValidationError("visual description must contain text or facts")
        object.__setattr__(self, "text", self.text.strip())
        object.__setattr__(self, "facts", tuple(fact.strip() for fact in facts))
        object.__setattr__(self, "speaker_names", names)

    @property
    def content(self) -> str:
        return "\n".join((self.text, *self.facts)).strip()


_VISUAL_DESCRIPTION = TypeAdapter(VisualDescription)


def encode_description(value: VisualDescription) -> str:
    """Serialize one visual description for storage-independent caching."""
    return _VISUAL_DESCRIPTION.dump_json(value).decode("utf-8")


def decode_description(value: str) -> VisualDescription:
    """Deserialize a cached visual description, rejecting malformed payloads."""
    try:
        return _VISUAL_DESCRIPTION.validate_json(value, strict=True)
    except SchemaError as error:
        raise ModelError(
            "cached visual description is invalid", reason="response_invalid"
        ) from error


@dataclass(frozen=True, slots=True)
class SpeechTurn:
    """One timed local-speaker turn returned by a speech backend."""

    start_ms: int
    end_ms: int
    text: str
    speaker_label: str | None = None

    def __post_init__(self) -> None:
        require_ms_range(self.start_ms, self.end_ms, "speech turn")
        object.__setattr__(self, "text", nonempty_text(self.text, "speech turn text"))
        object.__setattr__(
            self, "speaker_label", optional_text(self.speaker_label, "speech turn speaker_label")
        )


@dataclass(frozen=True, slots=True)
class SpeakerEmbedding:
    """One backend-local speaker label and its voice identity exemplar."""

    speaker_label: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "speaker_label", nonempty_text(self.speaker_label, "speaker embedding label")
        )
        values = tuple(self.values)
        if not values or any(not math.isfinite(value) for value in values):
            raise ValidationError("speaker embedding must contain finite values")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class SpeechAnalysis:
    """Timed transcript and voice identity exemplars for one media asset."""

    turns: tuple[SpeechTurn, ...]
    speakers: tuple[SpeakerEmbedding, ...]

    def __post_init__(self) -> None:
        turns, speakers = tuple(self.turns), tuple(self.speakers)
        if any(not isinstance(turn, SpeechTurn) for turn in turns) or any(
            not isinstance(speaker, SpeakerEmbedding) for speaker in speakers
        ):
            raise ValidationError("speech analysis contains invalid values")
        object.__setattr__(self, "turns", turns)
        object.__setattr__(self, "speakers", speakers)


@dataclass(frozen=True, slots=True)
class FaceEmbedding:
    """One detected face and its backend-local identity exemplar."""

    face_label: str
    values: tuple[float, ...]
    bounding_box: tuple[float, float, float, float]
    observed_at_ms: int | None = None
    track_id: str | None = None
    mouth_activity: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "face_label", nonempty_text(self.face_label, "face embedding label")
        )
        values = tuple(self.values)
        if not values or any(not math.isfinite(value) for value in values):
            raise ValidationError("face embedding must contain finite values")
        box = normalized_bounding_box(self.bounding_box)
        if self.observed_at_ms is not None:
            non_negative_int(self.observed_at_ms, "face observed_at_ms")
        object.__setattr__(self, "track_id", optional_text(self.track_id, "face track_id"))
        if self.mouth_activity is not None:
            object.__setattr__(
                self, "mouth_activity", unit_interval(self.mouth_activity, "face mouth_activity")
            )
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "bounding_box", box)


@dataclass(frozen=True, slots=True)
class FaceAnalysis:
    """Detected face exemplars for one image or sampled video."""

    faces: tuple[FaceEmbedding, ...]

    def __post_init__(self) -> None:
        faces = tuple(self.faces)
        if any(not isinstance(face, FaceEmbedding) for face in faces):
            raise ValidationError("face analysis contains invalid values")
        frame_labels = {(face.face_label, face.observed_at_ms) for face in faces}
        if len(frame_labels) != len(faces):
            raise ValidationError("face analysis labels must be unique within each frame")
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True, slots=True)
class SpeakerSegment:
    """One timed transcript turn linked to a local speaker entity cluster."""

    asset_id: str
    start_ms: int
    end_ms: int
    text: str
    speaker_id: str | None = None
    speaker_name: str | None = None
    identity_score: float | None = None

    def __post_init__(self) -> None:
        if SHA256_PATTERN.fullmatch(self.asset_id) is None:
            raise ValidationError("speaker segment asset_id must be a SHA-256 identifier")
        require_ms_range(self.start_ms, self.end_ms, "speaker segment")
        object.__setattr__(self, "text", nonempty_text(self.text, "speaker segment text"))
        object.__setattr__(self, "speaker_id", optional_text(self.speaker_id, "speaker_id"))
        if self.speaker_name is not None:
            object.__setattr__(
                self, "speaker_name", printable_label(self.speaker_name, "speaker_name")
            )
        if self.identity_score is not None:
            unit_interval(self.identity_score, "identity_score")


@dataclass(frozen=True, slots=True)
class FaceObservation:
    """One detected face linked to a local visual entity cluster."""

    asset_id: str
    bounding_box: tuple[float, float, float, float]
    identity_id: str
    identity_name: str | None = None
    identity_score: float | None = None
    observed_at_ms: int | None = None
    track_id: str | None = None
    mouth_activity: float | None = None

    def __post_init__(self) -> None:
        if SHA256_PATTERN.fullmatch(self.asset_id) is None:
            raise ValidationError("face observation asset_id must be a SHA-256 identifier")
        object.__setattr__(self, "bounding_box", normalized_bounding_box(self.bounding_box))
        object.__setattr__(self, "identity_id", nonempty_text(self.identity_id, "identity_id"))
        if self.identity_name is not None:
            object.__setattr__(
                self, "identity_name", printable_label(self.identity_name, "identity_name")
            )
        if self.identity_score is not None:
            unit_interval(self.identity_score, "identity_score")
        if self.observed_at_ms is not None:
            non_negative_int(self.observed_at_ms, "observed_at_ms")
        object.__setattr__(self, "track_id", optional_text(self.track_id, "face track_id"))
        if self.mouth_activity is not None:
            object.__setattr__(
                self, "mouth_activity", unit_interval(self.mouth_activity, "face mouth_activity")
            )
