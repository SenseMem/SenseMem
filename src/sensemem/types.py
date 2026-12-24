"""Shared enums and literal contracts for the public SDK."""

from __future__ import annotations

from enum import Enum, StrEnum
from typing import Literal, TypeAlias


class Modality(str, Enum):
    """A native SenseMem input modality; omni means multiple media kinds."""

    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    OMNI = "omni"


class MemoryCategory(str, Enum):
    """The cognitive role a memory serves for an agent."""

    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class EventLevel(str, Enum):
    """Hierarchical granularity of a stored or live memory event."""

    RAW = "raw"
    ATOMIC = "atomic"
    EPISODE = "episode"
    DAY = "day"
    STATE = "state"


class RetentionTier(str, Enum):
    """Storage lifecycle tier for multi-resolution audio-visual assets."""

    HOT = "hot"
    WARM = "warm"
    COLD = "cold"


class ZoomResolution(str, Enum):
    """Target fidelity when zooming into a timeline event."""

    CLIP = "clip"
    AUDIO = "audio"
    HIGH_FPS_FRAMES = "high_fps_frames"


class SpatialAnchor(str, Enum):
    """Whether a pose locates the observer or the observed subject."""

    OBSERVER = "observer"
    SUBJECT = "subject"


class AbstentionReason(str, Enum):
    """Why an answer backend declined to answer from retrieved evidence."""

    NO_EVIDENCE = "no_evidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


AnswerPolicy: TypeAlias = Literal["strict", "best_effort"]


class IndexQuantization(str, Enum):
    """Explicit compression applied only to the rebuildable vector index."""

    NONE = "none"
    FP16 = "fp16"
    INT8 = "int8"
    RABITQ = "rabitq"


class RetrievalMode(str, Enum):
    """Candidate route policy for one local memory instance."""

    HYBRID = "hybrid"
    DENSE = "dense"
    LEXICAL = "lexical"


ConsolidationMode: TypeAlias = Literal["fan_ward", "ward", "cosine"]


class CapabilityKind(StrEnum):
    """Normalized model and tool capability kinds for routing and procedural skills."""

    EMBEDDING = "embedding"
    GENERATION = "generation"
    SPEECH = "speech"
    VISION_DESCRIPTION = "vision_description"
    FACE_IDENTITY = "face_identity"
    OCR = "ocr"
    RERANKING = "reranking"
    EVENT_SEGMENTATION = "event_segmentation"
    CUSTOM = "custom"


class StreamBackpressurePolicy(StrEnum):
    """Overflow policy when live stream ingestion outpaces downstream sealing."""

    DROP_OLDEST = "drop_oldest"
    DROP_NON_KEYFRAME = "drop_non_keyframe"
    SPILL_WAL = "spill_wal"
    REJECT = "reject"
