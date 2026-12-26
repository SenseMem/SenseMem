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
from sensemem.plugin_abi import (
    _DEVICE_PROFILES,
    DEFAULT_DEVICE_PROFILE,
    DeviceProfile,
    DeviceProfileConfig,
)
from sensemem.types import ConsolidationMode, IndexQuantization, RetrievalMode

ProgressiveZoomMode: TypeAlias = Literal["reactive", "plan", "gwcc"]
_StrictBool = Annotated[bool, Field(strict=True)]
_UnitInterval = Annotated[float, Field(strict=True, ge=0, le=1)]
_PositiveFloat = Annotated[float, Field(strict=True, gt=0)]
_PositiveInt = Annotated[int, Field(strict=True, gt=0)]
_CONSOLIDATION_MODES = frozenset({"fan_ward", "ward", "cosine"})


def _validate_decay_half_life(days: float) -> float:
    amount = positive_finite(days, "decay_half_life_days")
    try:
        timedelta(days=amount)
    except OverflowError:
        raise ValidationError("decay_half_life_days is too large") from None
    return amount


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
    enable_default_plugins: _StrictBool = False
    auto_span_segmentation: _StrictBool = True
    redact_biometrics_for_remote: _StrictBool = False
    latent_cause_max_causes: _PositiveInt | None = None
    latent_cause_mode: ConsolidationMode = "fan_ward"
    latent_cause_page_budget: _PositiveInt | None = None
    latent_cause_thread_chronologically: _StrictBool = False

    def __post_init__(self) -> None:
        self._validate_modes()
        for name in (
            "writeback",
            "access_reinforcement",
            "enable_default_plugins",
            "auto_span_segmentation",
            "redact_biometrics_for_remote",
            "latent_cause_thread_chronologically",
        ):
            strict_bool(getattr(self, name), name)
        for name in ("minimum_relevance", "ambiguity_margin"):
            object.__setattr__(self, name, unit_interval(getattr(self, name), name))
        for name in (
            "evidence_budget_chars",
            "latent_cause_max_causes",
            "latent_cause_page_budget",
        ):
            if (value := getattr(self, name)) is not None:
                positive_int(value, name)
        if self.decay_half_life_days is not None:
            object.__setattr__(
                self, "decay_half_life_days", _validate_decay_half_life(self.decay_half_life_days)
            )

    def _validate_modes(self) -> None:
        if not isinstance(self.index_quantization, IndexQuantization):
            raise ValidationError("index_quantization must be an IndexQuantization")
        if not isinstance(self.retrieval_mode, RetrievalMode):
            raise ValidationError("retrieval_mode must be a RetrievalMode")
        if self.progressive_zoom not in {"reactive", "plan", "gwcc"}:
            raise ValidationError("progressive_zoom must be 'reactive', 'plan', or 'gwcc'")
        if self.latent_cause_mode not in _CONSOLIDATION_MODES:
            raise ValidationError("latent_cause_mode must be 'fan_ward', 'ward', or 'cosine'")
        if (
            not isinstance(self.device_profile, DeviceProfileConfig)
            and self.device_profile not in _DEVICE_PROFILES
        ):
            raise ValidationError(
                "device_profile must be one of " + ", ".join(sorted(_DEVICE_PROFILES))
            )
