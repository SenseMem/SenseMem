"""Official built-in reference plugins speaking only OmniPluginABI."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import cast

from sensemem.builtin_plugins.affective import AffectiveProsodyPlugin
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
from sensemem.builtin_plugins.contact_sheet import ContactSheetPlugin, render_contact_sheet_jpeg
from sensemem.builtin_plugins.doa import DOA_PLUGIN_ID, DoAPlugin, MicArrayGeometry
from sensemem.builtin_plugins.face import FaceDetector, FacePlugin, _FaceAnalyzeCallable
from sensemem.builtin_plugins.grounding import GroundingPlugin
from sensemem.builtin_plugins.mcp_adapter import (
    MCPCapabilityDiscovery,
    MCPPluginAdapter,
    MCPToolDescriptor,
)
from sensemem.builtin_plugins.ocr import OCRPlugin
from sensemem.builtin_plugins.policies import (
    DEFAULT_CONFLICT_POLICY_ID,
    DEFAULT_CONSOLIDATION_POLICY_ID,
    DEFAULT_KV_PAGING_POLICY_ID,
    DEFAULT_PROACTIVE_GATE_POLICY_ID,
    DEFAULT_SPAN_CUTTER_POLICY_ID,
    AdaptiveSpanCutter,
    AdaptiveSpanCutterPolicyPlugin,
    BLCICMRConsolidationPlugin,
    PhaseVoIGatePolicyPlugin,
    PredicateTieredConflictPolicyPlugin,
    SalienceKVPagerPolicyPlugin,
)
from sensemem.builtin_plugins.visual_surprise import VisualSurprisePlugin
from sensemem.builtin_plugins.voiceprint import VoiceprintPlugin
from sensemem.builtin_plugins.voiceprint import (
    _SpeechAnalyzeCallable as _VoiceSpeechAnalyzeCallable,
)
from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import RuntimePlugin


class _CachedSpeechBackend:
    """Thread-safe bounded LRU wrapper avoiding duplicate SpeechBackend.analyze() per span."""

    def __init__(self, backend: _ASRSpeechAnalyzeCallable, *, max_entries: int = 16) -> None:
        self._backend = backend
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, ...], tuple[object, ...]] = OrderedDict()

    def analyze(self, assets: Sequence[object]) -> tuple[object, ...]:
        key = tuple(
            str(getattr(asset, "sha256", None) or getattr(asset, "id", None) or id(asset))
            for asset in assets
        )
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
        result = tuple(self._backend.analyze(assets))
        with self._lock:
            self._cache[key] = result
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return result

    def __getattr__(self, name: str) -> object:
        return getattr(self._backend, name)

    def close(self) -> None:
        close_fn = getattr(self._backend, "close", None)
        if callable(close_fn):
            close_fn()


def default_builtin_plugins(
    *,
    face_gallery: Mapping[str, Sequence[float]] | None = None,
    voice_gallery_f0: Mapping[str, float] | None = None,
    voice_embedding_gallery: Mapping[str, Sequence[float]] | None = None,
    gazetteer: Mapping[str, tuple[float, float]] | None = None,
    place_radius_m: float = 200.0,
    transcriber: object | None = None,
    face_analyzer: object | None = None,
) -> tuple[RuntimePlugin, ...]:
    """Instantiate the official built-in reference plugins (lazy + zero-enrollment identity)."""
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
            shared = _CachedSpeechBackend(transcriber)
            asr_backend = shared
            voice_backend = shared
        elif isinstance(transcriber, _TranscribeCallable):
            asr_backend = transcriber
        elif callable(transcriber):
            asr_transcriber = cast(Transcriber, transcriber)
        else:
            raise ValidationError(
                "transcriber must be callable or implement transcribe(assets) / analyze(assets)"
            )

    return (
        FacePlugin(
            gallery=face_gallery,
            detector=face_detector,
            backend=face_backend,
            open_set_clustering=True,
        ),
        VoiceprintPlugin(
            voice_gallery_f0=voice_gallery_f0,
            embedding_gallery=voice_embedding_gallery,
            backend=voice_backend,
            open_set_clustering=True,
        ),
        ASRPlugin(transcriber=asr_transcriber, backend=asr_backend),
        OCRPlugin(),
        GroundingPlugin(gazetteer=gazetteer, radius_m=place_radius_m),
        VisualSurprisePlugin(),
        ContactSheetPlugin(),
        AffectiveProsodyPlugin(),
        DoAPlugin(),
        AgenticIdentityPlugin(),
    )


__all__ = [
    "AGENTIC_IDENTITY_PLUGIN_ID",
    "DEFAULT_CONFLICT_POLICY_ID",
    "DEFAULT_CONSOLIDATION_POLICY_ID",
    "DEFAULT_KV_PAGING_POLICY_ID",
    "DEFAULT_PROACTIVE_GATE_POLICY_ID",
    "DEFAULT_SPAN_CUTTER_POLICY_ID",
    "DOA_PLUGIN_ID",
    "ASRPlugin",
    "AdaptiveSpanCutter",
    "AdaptiveSpanCutterPolicyPlugin",
    "AffectiveProsodyPlugin",
    "AgenticIdentityPlugin",
    "BLCICMRConsolidationPlugin",
    "ContactSheetPlugin",
    "DoAPlugin",
    "FacePlugin",
    "GroundingPlugin",
    "MCPCapabilityDiscovery",
    "MCPPluginAdapter",
    "MCPToolDescriptor",
    "MicArrayGeometry",
    "OCRPlugin",
    "PhaseVoIGatePolicyPlugin",
    "PredicateTieredConflictPolicyPlugin",
    "SalienceKVPagerPolicyPlugin",
    "VisualSurprisePlugin",
    "VoiceprintPlugin",
    "default_builtin_plugins",
    "render_contact_sheet_jpeg",
]
