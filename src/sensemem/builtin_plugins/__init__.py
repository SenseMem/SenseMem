"""Official built-in reference plugins speaking only OmniPluginABI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sensemem.builtin_plugins.asr import ASRPlugin
from sensemem.builtin_plugins.face import FacePlugin
from sensemem.builtin_plugins.grounding import GroundingPlugin
from sensemem.builtin_plugins.identity_linker import CrossModalIdentityPlugin
from sensemem.builtin_plugins.mcp_adapter import MCPPluginAdapter
from sensemem.builtin_plugins.ocr import OCRPlugin
from sensemem.builtin_plugins.visual_surprise import VisualSurprisePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
from sensemem.plugin_abi import OmniPlugin


def default_builtin_plugins(
    *,
    face_gallery: Mapping[str, Sequence[float]] | None = None,
    voice_gallery_f0: Mapping[str, float] | None = None,
    voice_embedding_gallery: Mapping[str, Sequence[float]] | None = None,
    gazetteer: Mapping[str, tuple[float, float]] | None = None,
    place_radius_m: float = 200.0,
) -> tuple[OmniPlugin, ...]:
    """Instantiate the five official built-in reference OmniPlugin instances."""
    return (
        FacePlugin(gallery=face_gallery),
        VoiceprintPlugin(
            voice_gallery_f0=voice_gallery_f0,
            embedding_gallery=voice_embedding_gallery,
        ),
        ASRPlugin(),
        OCRPlugin(),
        GroundingPlugin(gazetteer=gazetteer, radius_m=place_radius_m),
    )


__all__ = [
    "ASRPlugin",
    "CrossModalIdentityPlugin",
    "FacePlugin",
    "GroundingPlugin",
    "MCPPluginAdapter",
    "OCRPlugin",
    "VisualSurprisePlugin",
    "VoiceprintPlugin",
    "default_builtin_plugins",
]
