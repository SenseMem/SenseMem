"""Pure immutable IR for SenseMem's Global-Workspace Context Compilation (`GWCC`).

Zero codec, model-weight, prompt, or storage imports belong in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

FidelityTier: TypeAlias = Literal[0, 1, 2, 3]
OrderingProfile: TypeAlias = Literal[
    "chronological", "u_shape", "recency", "cause_threaded", "two_zone_radix"
]
FrameZone: TypeAlias = Literal["prefix_stable", "recency_dynamic"]
BundleKind: TypeAlias = Literal["none", "supersession", "entity_bridge", "cause_thread"]

TIER_POINTER: FidelityTier = 0
TIER_CLAIM: FidelityTier = 1
TIER_PREVIEW: FidelityTier = 2
TIER_NATIVE_RAW: FidelityTier = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class ConsumerCapabilities:
    """Declared modality, budget, and attention-ordering profile of a downstream consumer."""

    accepted_media_types: frozenset[str] = frozenset({"text/*"})
    max_tokens: int = 24_000
    max_media_items: int = 12
    foveal_media_cap: int | None = None
    max_video_items: int = 4
    max_audio_items: int = 8
    latency_budget_ms: float | None = None
    ordering_profile: OrderingProfile = "chronological"
    supports_tool_loop: bool = False

    @property
    def effective_foveal_cap(self) -> int:
        if self.foveal_media_cap is None:
            return self.max_media_items
        return max(0, min(self.max_media_items, self.foveal_media_cap))

    def accepts(self, media_type: str) -> bool:
        norm = media_type.strip().lower()
        for pattern in self.accepted_media_types:
            pat = pattern.strip().lower()
            if pat == "*/*" or pat == norm:
                return True
            if pat.endswith("/*") and norm.split("/", 1)[0] == pat.split("/", 1)[0]:
                return True
        return False

    @property
    def is_text_only(self) -> bool:
        return not any(
            p.strip().lower() not in {"text/*", "text/plain", "text/markdown", "application/json"}
            for p in self.accepted_media_types
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MediaAtom:
    """Addressable raw or preview media reference inside a compiled frame."""

    blob_id: str
    media_type: str
    modality: str
    path: str | None = None
    size_bytes: int = 0
    duration_ms: float | None = None
    is_preview: bool = False
    route_loss_rank: int = 0
    content_sha256: str | None = None
    preview_bytes_path: str | None = None
    transduced_text: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaimAtom:
    """Bitemporal provenanced belief attached to a compiled frame."""

    claim_id: str
    kind: str
    predicate: str
    value_text: str
    confidence: float
    status: str = "active"
    valid_from_ns: int = 0
    valid_until_ns: int | None = None
    known_at_ns: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class SpatialDoAAtom:
    """Non-lossy spatial pose and acoustic direction-of-arrival cue."""

    place_id: str | None = None
    azimuth_deg: float | None = None
    elevation_deg: float | None = None
    in_fov: bool | None = None
    frame_id: str | None = None
    xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class IdentityAtom:
    """Resolved entity/speaker binding preserved without destructive redaction."""

    entity_id: str
    display_name: str | None = None
    confidence: float = 1.0
    source_modalities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class AffectiveArcAtom:
    """Bounded-episode affective valence/arousal trajectory cue."""

    label: str
    valence: float = 0.0
    arousal: float = 0.0
    cue_source: str = "lexical"
    valid_from_ns: int = 0
    valid_until_ns: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextFrame:
    """One compiled memory span at its RD-allocated fidelity tier."""

    span_id: str
    fidelity_tier: FidelityTier
    relevance_score: float
    voi_score: float = 0.0
    occurred_at_ns: int = 0
    occurred_at_iso: str | None = None
    cause_id: int = -1
    token_cost: int = 0
    pointer_text: str = ""
    claim_text: str = ""
    matched_axes: tuple[str, ...] = ()
    media_atoms: tuple[MediaAtom, ...] = ()
    claim_atoms: tuple[ClaimAtom, ...] = ()
    spatial_doa: SpatialDoAAtom | None = None
    identities: tuple[IdentityAtom, ...] = ()
    affective_arcs: tuple[AffectiveArcAtom, ...] = ()
    route_loss_rank: int = 0
    route_plugin_ids: tuple[str, ...] = ()
    ref_index: int = 0
    zone: FrameZone = "prefix_stable"
    bundle_id: str | None = None
    bundle_kind: BundleKind = "none"


@dataclass(frozen=True, slots=True, kw_only=True)
class CompiledContext:
    """Canonical output of OmniContextCompiler ready for any consumer adapter."""

    query: str
    consumer: ConsumerCapabilities
    frames: tuple[ContextFrame, ...]
    total_estimated_tokens: int
    total_media_items: int
    native_media_ratio: float
    average_loss_rank: float
    stopped_at_tier: str = "L2"
    epistemic_margin: float = 0.0
    cause_threads: tuple[tuple[int, tuple[str, ...]], ...] = ()
    budget_diagnostics: dict[str, object] = field(default_factory=dict)
    metacognitive_state: dict[str, object] = field(default_factory=dict)
