"""Official built-in reference plugins speaking only OmniPluginABI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from sensemem.builtin_plugins.agentic_identity import (
    AGENTIC_IDENTITY_PLUGIN_ID,
    AgenticIdentityPlugin,
)
from sensemem.builtin_plugins.asr import (
    ASRPlugin,
    Transcriber,
    _TranscribeCallable,
)
from sensemem.builtin_plugins.asr import (
    _SpeechAnalyzeCallable as _ASRSpeechAnalyzeCallable,
)
from sensemem.builtin_plugins.doa import DOA_PLUGIN_ID, DoAPlugin
from sensemem.builtin_plugins.face import FaceDetector, FacePlugin, _FaceAnalyzeCallable
from sensemem.builtin_plugins.grounding import GroundingPlugin
from sensemem.builtin_plugins.identity_linker import CrossModalIdentityPlugin
from sensemem.builtin_plugins.mcp_adapter import (
    MCPCapabilityDiscovery,
    MCPPluginAdapter,
    MCPToolDescriptor,
)
from sensemem.builtin_plugins.ocr import OCRPlugin
from sensemem.builtin_plugins.visual_surprise import VisualSurprisePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
from sensemem.builtin_plugins.voiceprint import (
    _SpeechAnalyzeCallable as _VoiceSpeechAnalyzeCallable,
)
from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import OmniPlugin


def default_builtin_plugins(
    *,
    face_gallery: Mapping[str, Sequence[float]] | None = None,
    voice_gallery_f0: Mapping[str, float] | None = None,
    voice_embedding_gallery: Mapping[str, Sequence[float]] | None = None,
    gazetteer: Mapping[str, tuple[float, float]] | None = None,
    place_radius_m: float = 200.0,
    transcriber: object | None = None,
    face_analyzer: object | None = None,
) -> tuple[OmniPlugin, ...]:
    """Instantiate the seven official built-in reference OmniPlugin instances."""
    face_detector: FaceDetector | None = None
    face_backend: _FaceAnalyzeCallable | None = None
    if face_analyzer is not None:
        if isinstance(face_analyzer, _FaceAnalyzeCallable):
            face_backend = face_analyzer
        elif callable(face_analyzer):
            face_detector = cast(FaceDetector, face_analyzer)
        else:
            raise ValidationError("face_analyzer must be callable or implement analyze(assets)")

    asr_transcriber: Transcriber | None = None
    asr_backend: _TranscribeCallable | _ASRSpeechAnalyzeCallable | None = None
    voice_backend: _VoiceSpeechAnalyzeCallable | None = None
    if transcriber is not None:
        if isinstance(transcriber, _ASRSpeechAnalyzeCallable) and isinstance(
            transcriber, _VoiceSpeechAnalyzeCallable
        ):
            asr_backend = transcriber
            voice_backend = transcriber
        elif isinstance(transcriber, _TranscribeCallable):
            asr_backend = transcriber
        elif callable(transcriber):
            asr_transcriber = cast(Transcriber, transcriber)
        else:
            raise ValidationError(
                "transcriber must be callable or implement transcribe(assets) / analyze(assets)"
            )

    return (
        FacePlugin(gallery=face_gallery, detector=face_detector, backend=face_backend),
        VoiceprintPlugin(
            voice_gallery_f0=voice_gallery_f0,
            embedding_gallery=voice_embedding_gallery,
            backend=voice_backend,
        ),
        ASRPlugin(transcriber=asr_transcriber, backend=asr_backend),
        OCRPlugin(),
        GroundingPlugin(gazetteer=gazetteer, radius_m=place_radius_m),
        VisualSurprisePlugin(),
        CrossModalIdentityPlugin(),
    )


__all__ = [
    "AGENTIC_IDENTITY_PLUGIN_ID",
    "DOA_PLUGIN_ID",
    "ASRPlugin",
    "AgenticIdentityPlugin",
    "CrossModalIdentityPlugin",
    "DoAPlugin",
    "FacePlugin",
    "GroundingPlugin",
    "MCPCapabilityDiscovery",
    "MCPPluginAdapter",
    "MCPToolDescriptor",
    "OCRPlugin",
    "VisualSurprisePlugin",
    "VoiceprintPlugin",
    "default_builtin_plugins",
]
