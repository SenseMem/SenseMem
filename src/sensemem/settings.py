"""Value-only settings for one local memory instance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Literal, TypeAlias

from pydantic import Field

from sensemem._validation import (
    positive_finite,
    positive_int,
    strict_bool,
    unit_interval,
)
from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import DEFAULT_DEVICE_PROFILE, DeviceProfile, DeviceProfileConfig
from sensemem.types import IndexQuantization, RetrievalMode

ProgressiveZoomMode: TypeAlias = Literal["reactive", "plan"]
_StrictBool = Annotated[bool, Field(strict=True)]
_UnitInterval = Annotated[float, Field(strict=True, ge=0, le=1)]
_PositiveFloat = Annotated[float, Field(strict=True, gt=0)]
_PositiveInt = Annotated[int, Field(strict=True, gt=0)]
_DEVICE_PROFILES = frozenset({"glasses", "mobile", "edge_host"})


@dataclass(frozen=True, slots=True, kw_only=True)
class MemorySettings:
    """Value-only local policy kept separate from runtime capability objects."""

    index_quantization: IndexQuantization = IndexQuantization.NONE
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    minimum_relevance: _UnitInterval = 0.10
    ambiguity_margin: _UnitInterval = 0.01
    evidence_budget_chars: _PositiveInt | None = 24_000
    decay_half_life_days: _PositiveFloat | None = None
    writeback: _StrictBool = True
    access_reinforcement: _StrictBool = True
    progressive_zoom: ProgressiveZoomMode = "reactive"
    device_profile: DeviceProfile | DeviceProfileConfig = DEFAULT_DEVICE_PROFILE
    enable_default_plugins: _StrictBool = True
    auto_span_segmentation: _StrictBool = True
    redact_biometrics_for_remote: _StrictBool = True

    def __post_init__(self) -> None:
        if not isinstance(self.index_quantization, IndexQuantization):
            raise ValidationError("index_quantization must be an IndexQuantization")
        if not isinstance(self.retrieval_mode, RetrievalMode):
            raise ValidationError("retrieval_mode must be a RetrievalMode")
        if self.progressive_zoom not in {"reactive", "plan"}:
            raise ValidationError("progressive_zoom must be 'reactive' or 'plan'")
        if (
            not isinstance(self.device_profile, DeviceProfileConfig)
            and self.device_profile not in _DEVICE_PROFILES
        ):
            raise ValidationError("device_profile must be glasses, mobile, or edge_host")
        for name in (
            "writeback",
            "access_reinforcement",
            "enable_default_plugins",
            "auto_span_segmentation",
            "redact_biometrics_for_remote",
        ):
            strict_bool(getattr(self, name), name)
        for name in ("minimum_relevance", "ambiguity_margin"):
            object.__setattr__(self, name, unit_interval(getattr(self, name), name))
        if self.evidence_budget_chars is not None:
            positive_int(self.evidence_budget_chars, "evidence_budget_chars")
        if self.decay_half_life_days is not None:
            amount = positive_finite(self.decay_half_life_days, "decay_half_life_days")
            try:
                timedelta(days=amount)
            except OverflowError:
                raise ValidationError("decay_half_life_days is too large") from None
            object.__setattr__(self, "decay_half_life_days", amount)
