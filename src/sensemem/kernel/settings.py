"""Validated local policy for one open memory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.zvec_index import index_recipe_for
from sensemem.plugin_abi import DeviceProfileConfig
from sensemem.settings import MemorySettings
from sensemem.types import ConsolidationMode, IndexQuantization, RetrievalMode


@dataclass(frozen=True, slots=True)
class ResolvedSettings:
    """Validated local policy for one open memory, in the units the planes consume."""

    index_quantization: IndexQuantization
    index_recipe: str
    retrieval_mode: RetrievalMode
    minimum_relevance: float
    ambiguity_margin: float
    evidence_budget: int | None
    decay_half_life: timedelta | None
    writeback: bool
    access_reinforcement: bool
    progressive_zoom: Literal["reactive", "plan", "gwcc"]
    device_profile: DeviceProfileConfig
    enable_default_plugins: bool
    auto_span_segmentation: bool
    redact_biometrics_for_remote: bool
    latent_cause_max_causes: int | None = None
    latent_cause_mode: ConsolidationMode = "fan_ward"
    latent_cause_page_budget: int | None = None
    latent_cause_thread_chronologically: bool = False


def resolve_settings(config: MemorySettings | None) -> ResolvedSettings:
    """Convert validated MemorySettings into the units and recipes the kernel planes consume."""
    if config is None:
        config = MemorySettings()
    elif not isinstance(config, MemorySettings):
        raise ValidationError("settings must be a MemorySettings value")
    device_profile = (
        config.device_profile
        if isinstance(config.device_profile, DeviceProfileConfig)
        else DeviceProfileConfig.for_profile(config.device_profile)
    )
    return ResolvedSettings(
        index_quantization=config.index_quantization,
        index_recipe=index_recipe_for(config.index_quantization),
        retrieval_mode=config.retrieval_mode,
        minimum_relevance=config.minimum_relevance,
        ambiguity_margin=config.ambiguity_margin,
        evidence_budget=config.evidence_budget_chars,
        decay_half_life=(
            None
            if config.decay_half_life_days is None
            else timedelta(days=config.decay_half_life_days)
        ),
        writeback=config.writeback,
        access_reinforcement=config.access_reinforcement,
        progressive_zoom=config.progressive_zoom,
        device_profile=device_profile,
        enable_default_plugins=config.enable_default_plugins,
        auto_span_segmentation=config.auto_span_segmentation,
        redact_biometrics_for_remote=config.redact_biometrics_for_remote,
        latent_cause_max_causes=config.latent_cause_max_causes,
        latent_cause_mode=config.latent_cause_mode,
        latent_cause_page_budget=config.latent_cause_page_budget,
        latent_cause_thread_chronologically=config.latent_cause_thread_chronologically,
    )
