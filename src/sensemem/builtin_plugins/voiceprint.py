"""Built-in Voiceprint identity plugin speaking only OmniPluginABI (decoupled from ASR)."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import threading
import wave
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from sensemem.content import AssetRef
from sensemem.exceptions import ValidationError
from sensemem.models.base import SpeechBackend
from sensemem.plugin_abi import (
    ChannelSlice,
    ClaimDraft,
    IsolationMode,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)
from sensemem.types import Modality

VoiceDetector = Callable[[PluginInput], Sequence[Mapping[str, object]]]
AssetResolver = Callable[[PluginInput], Sequence[object]]


@runtime_checkable
class SpeechBackendProtocol(Protocol):
    """Structural SpeechBackend interface compatible with sensemem.models.base.SpeechBackend."""

    @property
    def transcription_capabilities(self) -> frozenset[object]: ...

    @property
    def transcription_model(self) -> str: ...

    @property
    def transcription_space(self) -> str: ...

    def analyze(self, assets: Sequence[object]) -> Sequence[object]: ...

    def close(self) -> None: ...


@runtime_checkable
class _SpeechAnalyzeCallable(Protocol):
    def analyze(self, assets: Sequence[object]) -> Sequence[object]: ...


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _default_channel_sample_rate(channel_id: str, fallback: float) -> float:
    cid = channel_id.lower()
    if cid == "mic_pcm16k_f32" or "16k" in cid:
        return 16_000.0
    return fallback


def _build_asset_ref(
    asset_id: str,
    *,
    media_type: str,
    modality: Modality,
    path: Path | None = None,
) -> AssetRef:
    prefix = "video/" if modality is Modality.VIDEO else "audio/"
    resolved_mt = (
        media_type
        if media_type.lower().startswith(prefix)
        else ("video/mp4" if modality is Modality.VIDEO else "audio/wav")
    )
    size_bytes: int | None = None
    sha256: str | None = None
    if path is not None and path.is_file():
        digest = hashlib.sha256()
        total = 0
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                total += len(chunk)
                digest.update(chunk)
        size_bytes = total
        sha256 = digest.hexdigest()
    return AssetRef(
        id=asset_id,
        modality=modality,
        media_type=resolved_mt,
        size_bytes=size_bytes,
        sha256=sha256,
        path=path,
    )


def _write_temp_wav(channel_id: str, sl: ChannelSlice, wav_path: Path, default_sr: float) -> bool:
    if sl.sample_count > 0 and sl.axis_count > 0 and sl.samples_bytes:
        arr = sl.samples_array()
        mono = arr[:, 0] if arr.ndim == 2 and arr.shape[1] >= 1 else arr.reshape(-1)
        if mono.size == 0:
            return False
        pcm16 = (np.clip(mono.astype(np.float64, copy=False), -1.0, 1.0) * 32767.0).astype("<i2")
        rate = max(
            1, round(_extract_sample_rate(sl, _default_channel_sample_rate(channel_id, default_sr)))
        )
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(pcm16.tobytes())
        return True
    if (
        sl.sample_count == 0
        and sl.samples_bytes
        and sl.media_type.lower() in {"audio/wav", "audio/x-wav", "audio/wave"}
    ):
        wav_path.write_bytes(sl.samples_bytes)
        return True
    return False


def _is_strict_speech_backend(backend: object) -> bool:
    caps = getattr(backend, "transcription_capabilities", None)
    return isinstance(caps, frozenset) and any(isinstance(item, Modality) for item in caps)


def _select_audio_slices(
    channel_slices: Mapping[str, ChannelSlice],
) -> list[tuple[str, ChannelSlice]]:
    audio_items = [(cid, sl) for cid, sl in channel_slices.items() if _is_audio_slice(cid, sl)]
    if len(audio_items) <= 1:
        return audio_items
    embedding_items = [(cid, sl) for cid, sl in audio_items if _is_embedding_slice(cid, sl)]
    pcm_items = [(cid, sl) for cid, sl in audio_items if not _is_embedding_slice(cid, sl)]
    raw_pcm_items = [(cid, sl) for cid, sl in pcm_items if sl.sample_count > 0 and sl.samples_bytes]
    if len(raw_pcm_items) <= 1:
        return audio_items
    preferred = next(
        ((cid, sl) for cid, sl in raw_pcm_items if cid == "mic_pcm16k_f32"),
        None,
    )
    if preferred is None:
        preferred = next(
            ((cid, sl) for cid, sl in raw_pcm_items if sl.axis_count == 1),
            raw_pcm_items[0],
        )
    selected: list[tuple[str, ChannelSlice]] = list(embedding_items)
    for cid, sl in pcm_items:
        has_raw_pcm = sl.sample_count > 0 and bool(sl.samples_bytes)
        if not has_raw_pcm or cid == preferred[0]:
            selected.append((cid, sl))
    return selected


_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"idle_backfill", "lazy_read_time"})


def _positive_float(value: float, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValidationError(f"{label} must be a positive finite float")
    return float(value)


def _normalize_vector(values: Sequence[object], *, label: str) -> NDArray[np.float64]:
    floats: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValidationError(f"{label} must contain numeric values")
        val = float(item)
        if not math.isfinite(val):
            raise ValidationError(f"{label} must contain finite values")
        floats.append(val)
    if not floats:
        raise ValidationError(f"{label} must be non-empty")
    vec = np.asarray(floats, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValidationError(f"{label} must have non-zero norm")
    return vec / norm


def _try_normalize_vector(value: object) -> NDArray[np.float64] | None:
    if isinstance(value, np.ndarray):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return None
        norm = float(np.linalg.norm(arr))
        return None if norm <= 0.0 else arr / norm
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    try:
        return _normalize_vector(value, label="voiceprint embedding")
    except ValidationError:
        return None


def _unit_float(value: object, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    num = float(value)
    if not math.isfinite(num):
        return default
    return max(0.0, min(1.0, num))


def _slice_refs(span_id: str, channel_id: str, sl: ChannelSlice) -> tuple[str, ...]:
    refs: list[str] = [f"{span_id}:{channel_id}"]
    refs.extend(sl.blob_ids[:16])
    return tuple(dict.fromkeys(refs))


def _filter_refs(
    raw_refs: object, allowed: frozenset[str], fallback: tuple[str, ...]
) -> tuple[str, ...]:
    if isinstance(raw_refs, Sequence) and not isinstance(raw_refs, str | bytes | bytearray):
        valid = tuple(dict.fromkeys(r for r in raw_refs if isinstance(r, str) and r in allowed))
        if valid:
            return valid
    return fallback


def _is_audio_slice(channel_id: str, sl: ChannelSlice) -> bool:
    cid = channel_id.lower()
    if cid.startswith(("audio.", "voice.", "mic")) or "voice" in cid or "audio" in cid:
        return True
    return sl.media_type.startswith(("audio/", "video/"))


def _is_embedding_slice(channel_id: str, sl: ChannelSlice) -> bool:
    cid = channel_id.lower()
    return "embedding" in cid or "descriptor" in cid or sl.media_type.endswith("embedding")


def _rollup_asset_hints(
    sl: ChannelSlice,
) -> tuple[list[object], dict[str, Path], Path | None]:
    explicit: list[object] = []
    path_map: dict[str, Path] = {}
    fallback_path: Path | None = None
    if not isinstance(sl.rollup, Mapping):
        return explicit, path_map, fallback_path
    summary = sl.rollup.get("summary")
    containers = (summary, sl.rollup) if isinstance(summary, Mapping) else (sl.rollup,)
    for container in containers:
        raw_assets = container.get("assets")
        if isinstance(raw_assets, Sequence) and not isinstance(raw_assets, str | bytes | bytearray):
            explicit.extend(raw_assets)
        raw_paths = container.get("asset_paths", container.get("paths"))
        if isinstance(raw_paths, Mapping):
            for key, val in raw_paths.items():
                if isinstance(key, str) and isinstance(val, str | Path):
                    path_map[key] = Path(val)
        raw_path = container.get("asset_path", container.get("path"))
        if isinstance(raw_path, str | Path) and fallback_path is None:
            fallback_path = Path(raw_path)
    return explicit, path_map, fallback_path


def _extract_speech_assets(
    plugin_input: PluginInput,
    asset_resolver: AssetResolver | None,
    stack: ExitStack,
    default_sr: float,
) -> tuple[object, ...]:
    if asset_resolver is not None:
        return tuple(asset_resolver(plugin_input))
    assets: list[object] = []
    tmp_dir: Path | None = None
    for channel_id, sl in _select_audio_slices(plugin_input.channel_slices):
        explicit, path_map, fallback_path = _rollup_asset_hints(sl)
        if explicit:
            assets.extend(explicit)
            continue
        modality = Modality.VIDEO if sl.media_type.startswith("video/") else Modality.AUDIO
        if sl.blob_ids:
            assets.extend(
                _build_asset_ref(
                    bid,
                    media_type=sl.media_type,
                    modality=modality,
                    path=path_map.get(bid, fallback_path),
                )
                for bid in sl.blob_ids
            )
        elif sl.samples_bytes and fallback_path is None:
            if tmp_dir is None:
                tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sm_vp_")))
            safe = _SAFE_FILENAME_RE.sub("_", f"{plugin_input.span_id}_{channel_id}").strip("_")
            wav_path = tmp_dir / f"{safe or 'audio'}.wav"
            if _write_temp_wav(channel_id, sl, wav_path, default_sr):
                assets.append(
                    _build_asset_ref(
                        f"{plugin_input.span_id}:{channel_id}",
                        media_type="audio/wav",
                        modality=Modality.AUDIO,
                        path=wav_path,
                    )
                )
        elif sl.sample_count > 0 or sl.rollup is not None or fallback_path is not None:
            assets.append(
                _build_asset_ref(
                    f"{plugin_input.span_id}:{channel_id}",
                    media_type=sl.media_type,
                    modality=modality,
                    path=fallback_path,
                )
            )
    return tuple(assets)


def _validate_speech_backend(candidate: object) -> _SpeechAnalyzeCallable:
    if not isinstance(candidate, _SpeechAnalyzeCallable):
        raise ValidationError("voiceprint backend must implement analyze(assets)")
    close_fn = getattr(candidate, "close", None)
    if close_fn is not None and not callable(close_fn):
        raise ValidationError("voiceprint backend close attribute must be callable")
    return candidate


def _optional_f0_hz(item: Mapping[str, object]) -> float | None:
    raw = item.get("f0_hz", item.get("pitch_hz"))
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    num = float(raw)
    if not math.isfinite(num) or num <= 0.0:
        return None
    return round(num, 2)


def _extract_sample_rate(sl: ChannelSlice, default_sr: float) -> float:
    if not isinstance(sl.rollup, Mapping):
        return default_sr
    summary = sl.rollup.get("summary")
    metadata = sl.rollup.get("metadata")
    for container in (summary, metadata, sl.rollup):
        if isinstance(container, Mapping):
            raw = container.get("sample_rate_hz")
            if (
                not isinstance(raw, bool)
                and isinstance(raw, int | float)
                and math.isfinite(float(raw))
                and float(raw) > 0.0
            ):
                return float(raw)
    return default_sr


def _vad_voiced_frames(mono: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    eff_frame = min(512, mono.size)
    hop = max(1, eff_frame // 2)
    frames = [mono[start : start + eff_frame] for start in range(0, mono.size - eff_frame + 1, hop)]
    if not frames:
        return []
    frame_rms = [float(np.sqrt(np.mean(frame * frame))) for frame in frames]
    max_frame_rms = max(frame_rms)
    vad_threshold = max(0.005, 0.25 * max_frame_rms)
    return [frame for frame, rms in zip(frames, frame_rms, strict=True) if rms >= vad_threshold]


def compute_voice_signature(
    samples: NDArray[np.float32] | NDArray[np.float64],
    sample_rate_hz: float = 16_000.0,
    *,
    num_bands: int = 16,
) -> NDArray[np.float64] | None:
    """Compute a zero-dependency L2-normalized voice signature (log-bands + centroid + rolloff).

    Used only when no external neural speaker-embedding backend (e.g., ECAPA-TDNN / CAM++)
    is attached to `VoiceprintPlugin`. Applies adaptive energy-VAD frame gating so silence
    segments do not dilute the speaker vector.
    """
    arr = np.asarray(samples, dtype=np.float64)
    mono = arr[:, 0].reshape(-1) if arr.ndim == 2 and arr.shape[1] >= 1 else arr.reshape(-1)
    if mono.size < 128 or float(np.sqrt(np.mean(mono * mono))) < 1e-4:
        return None
    voiced = _vad_voiced_frames(mono)
    if not voiced:
        return None

    eff_frame = voiced[0].size
    window = np.hanning(eff_frame).astype(np.float64)
    n_fft = 1 << math.ceil(math.log2(max(eff_frame, 128)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
    low_hz, high_hz = 80.0, min(4_000.0, sample_rate_hz * 0.48)
    edges = np.geomspace(low_hz, max(low_hz + 10.0, high_hz), num_bands + 1)

    accum = np.zeros(num_bands, dtype=np.float64)
    centroid_sum = 0.0
    rolloff_sum = 0.0
    for frame in voiced:
        mag = np.abs(np.fft.rfft(frame * window, n=n_fft)) ** 2
        total_energy = float(np.sum(mag)) + 1e-12
        centroid_sum += float(np.sum(freqs * mag) / total_energy) / max(1.0, high_hz)
        cum = np.cumsum(mag) / total_energy
        roll_idx = min(int(np.searchsorted(cum, 0.85)), freqs.size - 1)
        rolloff_sum += float(freqs[roll_idx]) / max(1.0, high_hz)
        for b_idx in range(num_bands):
            mask = (freqs >= edges[b_idx]) & (freqs < edges[b_idx + 1])
            if np.any(mask):
                accum[b_idx] += float(np.mean(mag[mask]))
    count = float(len(voiced))
    log_bands = np.log1p(accum / count)
    centered = log_bands - float(np.mean(log_bands))
    stats = np.array([centroid_sum / count, rolloff_sum / count], dtype=np.float64)
    feat = np.concatenate([centered, stats])
    norm = float(np.linalg.norm(feat))
    return None if norm <= 1e-9 else feat / norm


def _to_pcm_frames(arr: NDArray[np.float32], frame_size: int) -> NDArray[np.float64] | None:
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    if arr.shape[1] >= 128:
        return arr.astype(np.float64, copy=False)
    # Preserve spatial phase by reading channel 0 rather than downmixing multichannel arrays.
    mono = arr[:, 0]
    n_samples = int(mono.shape[0])
    if n_samples < 64:
        return None
    eff_frame = min(frame_size, n_samples)
    n_frames = n_samples // eff_frame
    if n_frames == 0:
        return None
    trimmed = mono[: n_frames * eff_frame].astype(np.float64, copy=False)
    return trimmed.reshape(n_frames, eff_frame)


def _estimate_f0_frames(
    frames: NDArray[np.float64],
    *,
    sample_rate_hz: float,
    min_rms: float,
    min_autocorr: float,
) -> list[float]:
    frame_len = int(frames.shape[1])
    lo = max(1, int(sample_rate_hz // 400.0))
    hi = min(frame_len - 1, int(sample_rate_hz // 70.0))
    if hi <= lo:
        return []
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(centered * centered, axis=1))
    n_fft = 1 << math.ceil(math.log2(max(2 * frame_len, 256)))
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, n=n_fft, axis=1)
    denom = np.maximum(ac[:, :1], 1e-12)
    norm = ac[:, lo : hi + 1] / denom
    pitches: list[float] = []
    for idx in range(int(frames.shape[0])):
        peak = float(np.max(norm[idx]))
        if float(rms[idx]) < min_rms or peak < min_autocorr:
            continue
        first_peak_offset = int(np.argmax(norm[idx] >= 0.9 * peak))
        lag = lo + first_peak_offset
        pitches.append(sample_rate_hz / float(lag))
    return pitches


def _cluster_pitches(pitches: Sequence[float], min_group: int) -> list[tuple[float, int]]:
    if not pitches:
        return []
    ordered = sorted(pitches)
    groups: list[list[float]] = [[ordered[0]]]
    for pitch in ordered[1:]:
        if pitch > groups[-1][-1] * 1.12:
            groups.append([])
        groups[-1].append(pitch)
    clusters: list[tuple[float, int]] = []
    for grp in groups:
        if len(grp) >= min_group:
            clusters.append((float(np.median(np.asarray(grp, dtype=np.float64))), len(grp)))
    return clusters


def _resolve_voice_detector_and_backend(
    detector: VoiceDetector | SpeechBackend | _SpeechAnalyzeCallable | None,
    backend: SpeechBackend | _SpeechAnalyzeCallable | None,
) -> tuple[VoiceDetector | None, _SpeechAnalyzeCallable | None]:
    if detector is not None and backend is not None:
        raise ValidationError("provide at most one of detector or backend")
    if detector is not None:
        if callable(detector):
            return detector, None
        return None, _validate_speech_backend(detector)
    if backend is not None:
        return None, _validate_speech_backend(backend)
    return None, None


def _resolve_voice_space(
    embedding_space_id: str | None, backend: _SpeechAnalyzeCallable | None
) -> str:
    if embedding_space_id is not None:
        stripped = embedding_space_id.strip()
        if not stripped:
            raise ValidationError("embedding_space_id must be non-empty")
        return stripped
    if backend is not None:
        backend_space = getattr(backend, "transcription_space", None)
        if isinstance(backend_space, str) and backend_space.strip():
            return backend_space.strip()
    return "builtin-voiceprint-v1"


def _parse_f0_gallery(voice_gallery_f0: Mapping[str, float] | None) -> dict[str, float]:
    parsed: dict[str, float] = {}
    if voice_gallery_f0 is None:
        return parsed
    for raw_id, freq in voice_gallery_f0.items():
        entity_id = raw_id.strip()
        if not entity_id:
            raise ValidationError("voice_gallery_f0 entity_id must be non-empty")
        parsed[entity_id] = _positive_float(freq, f"voice_gallery_f0[{entity_id!r}]")
    return parsed


def _parse_voice_embedding_gallery(
    embedding_gallery: Mapping[str, Sequence[float]] | None,
) -> dict[str, tuple[float, ...]]:
    parsed: dict[str, tuple[float, ...]] = {}
    if embedding_gallery is None:
        return parsed
    for raw_id, raw_vec in embedding_gallery.items():
        entity_id = raw_id.strip()
        if not entity_id:
            raise ValidationError("embedding_gallery entity_id must be non-empty")
        unit = _normalize_vector(raw_vec, label=f"embedding_gallery[{entity_id!r}]")
        parsed[entity_id] = tuple(float(v) for v in unit.tolist())
    return parsed


class VoiceprintPlugin:
    """Reference built-in voiceprint plugin decoupled from ASR transcripts or turns.

    Matches speakers from raw PCM float32 audio via autocorrelation F0 estimation,
    from voiceprint embeddings via cosine similarity, or from a pluggable detector or
    structural ``SpeechBackend``. Emits ``identity_binding`` claims and optional
    non-merging ``CoPresence`` when >= 2 distinct speakers are observed in the same span.
    """

    def __init__(
        self,
        *,
        voice_gallery_f0: Mapping[str, float] | None = None,
        embedding_gallery: Mapping[str, Sequence[float]] | None = None,
        detector: VoiceDetector | SpeechBackend | _SpeechAnalyzeCallable | None = None,
        backend: SpeechBackend | _SpeechAnalyzeCallable | None = None,
        asset_resolver: AssetResolver | None = None,
        owns_backend: bool = False,
        emit_copresence: bool = True,
        sample_rate_hz: float = 8000.0,
        frame_size: int = 800,
        f0_tolerance_ratio: float = 0.12,
        similarity_threshold: float = 0.6,
        open_set_clustering: bool = False,
        min_voiced_frames: int = 3,
        min_rms: float = 0.01,
        min_autocorr: float = 0.45,
        embedding_space_id: str | None = None,
        version: str = "1.0.0",
        trigger_tiers: frozenset[TriggerTier] = _DEFAULT_TIERS,
        isolation: IsolationMode = "thread",
        timeout_ms: int = 500,
        max_concurrency: int = 2,
        cost_units: float = 1.0,
        max_standby: int = 0,
    ) -> None:
        self._sample_rate_hz = _positive_float(sample_rate_hz, "sample_rate_hz")
        if isinstance(frame_size, bool) or frame_size < 64:
            raise ValidationError("frame_size must be an integer >= 64")
        self._frame_size = int(frame_size)
        self._f0_tolerance = _positive_float(f0_tolerance_ratio, "f0_tolerance_ratio")
        if (
            isinstance(similarity_threshold, bool)
            or not math.isfinite(similarity_threshold)
            or not (0.0 <= similarity_threshold <= 1.0)
        ):
            raise ValidationError("similarity_threshold must be within [0.0, 1.0]")
        if isinstance(min_voiced_frames, bool) or min_voiced_frames < 1:
            raise ValidationError("min_voiced_frames must be >= 1")
        if asset_resolver is not None and not callable(asset_resolver):
            raise ValidationError("asset_resolver must be callable")
        resolved_detector, resolved_backend = _resolve_voice_detector_and_backend(detector, backend)
        resolved_space = _resolve_voice_space(embedding_space_id, resolved_backend)
        self._similarity_threshold = float(similarity_threshold)
        self._open_set_clustering = bool(open_set_clustering)
        self._cluster_lock = threading.RLock()
        self._open_set_centroids: list[NDArray[np.float64]] = []
        self._open_set_counts: list[int] = []
        self._min_voiced_frames = int(min_voiced_frames)
        self._min_rms = _positive_float(min_rms, "min_rms")
        self._min_autocorr = _unit_float(min_autocorr, 0.45)
        self._emit_copresence = bool(emit_copresence)
        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.voiceprint",
            version=version,
            capabilities=frozenset({"identity.voiceprint"}),
            accepted_media_types=frozenset({"audio/*", "video/*"}),
            trigger_tiers=trigger_tiers,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            embedding_space_id=resolved_space,
            max_standby=max_standby,
            produces_predicates=frozenset({"voice_observed", "CoPresence"}),
            supported_profiles=frozenset({"mobile", "edge_host"}),
        )
        self._f0_gallery = _parse_f0_gallery(voice_gallery_f0)
        self._embedding_gallery = _parse_voice_embedding_gallery(embedding_gallery)
        self._detector = resolved_detector
        self._backend = resolved_backend
        self._asset_resolver = asset_resolver
        self._owns_backend = bool(owns_backend)

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state.pop("_cluster_lock", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._cluster_lock = threading.RLock()

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        allowed = plugin_input.allowed_evidence_refs()
        fallback_refs = self._default_refs(plugin_input)
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]] = {}
        if self._detector is not None:
            for item in self._detector(plugin_input):
                if isinstance(item, Mapping):
                    self._record_mapping(item, allowed, fallback_refs, matches)
        elif self._backend is not None:
            self._extract_from_backend(plugin_input, allowed, fallback_refs, matches)
        else:
            self._extract_from_slices(plugin_input, allowed, matches)
        return self._build_output(plugin_input, matches)

    @staticmethod
    def _best_embedding_match(
        unit_vec: NDArray[np.float64],
        candidates: Sequence[tuple[str, NDArray[np.float64]]],
    ) -> tuple[str | None, float]:
        best_id: str | None = None
        best_sim = -1.0
        for eid, ref in candidates:
            if ref.shape != unit_vec.shape:
                continue
            sim = float(np.dot(unit_vec, ref))
            if sim > best_sim:
                best_sim = sim
                best_id = eid
        return best_id, best_sim

    def match_or_cluster_embedding(
        self, embedding: Sequence[float] | NDArray[np.float64]
    ) -> tuple[str, float]:
        """Match against voice embedding gallery or online open-set speaker clusters."""
        unit_vec = _normalize_vector(
            embedding.tolist() if isinstance(embedding, np.ndarray) else embedding,
            label="voice embedding",
        )
        gallery_pairs = [
            (eid, np.asarray(ref_tuple, dtype=np.float64))
            for eid, ref_tuple in self._embedding_gallery.items()
        ]
        best_id, best_sim = self._best_embedding_match(unit_vec, gallery_pairs)
        if best_id is not None and best_sim >= self._similarity_threshold:
            return best_id, best_sim
        if not self._open_set_clustering:
            return "unknown_voice", 0.0
        with self._cluster_lock:
            cluster_pairs = [
                (f"voice_cluster_{idx}", centroid)
                for idx, centroid in enumerate(self._open_set_centroids)
            ]
            c_label, c_sim = self._best_embedding_match(unit_vec, cluster_pairs)
            if c_label is not None and c_sim >= self._similarity_threshold:
                c_idx = int(c_label.rsplit("_", 1)[1])
                n = self._open_set_counts[c_idx]
                updated = self._open_set_centroids[c_idx] * n + unit_vec
                norm = float(np.linalg.norm(updated))
                if norm > 0.0:
                    self._open_set_centroids[c_idx] = updated / norm
                self._open_set_counts[c_idx] = n + 1
                return c_label, c_sim
            new_idx = len(self._open_set_centroids)
            self._open_set_centroids.append(unit_vec.copy())
            self._open_set_counts.append(1)
            return f"voice_cluster_{new_idx}", 1.0

    def close(self) -> None:
        if self._owns_backend and self._backend is not None:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()
        return None

    def _default_refs(self, plugin_input: PluginInput) -> tuple[str, ...]:
        refs: list[str] = []
        for channel_id, sl in plugin_input.channel_slices.items():
            if _is_audio_slice(channel_id, sl):
                refs.extend(_slice_refs(plugin_input.span_id, channel_id, sl))
        return tuple(dict.fromkeys(refs)) if refs else (plugin_input.span_id,)

    def _match_f0(self, pitch_hz: float) -> tuple[str, float] | None:
        if not self._f0_gallery or pitch_hz <= 0.0:
            return None
        best_id: str | None = None
        best_err = float("inf")
        for entity_id, ref_f0 in self._f0_gallery.items():
            err = abs(math.log(ref_f0 / pitch_hz))
            if err < best_err:
                best_err = err
                best_id = entity_id
        if best_id is None or best_err > self._f0_tolerance:
            return None
        conf = max(0.05, min(1.0, 1.0 - best_err / self._f0_tolerance))
        return best_id, conf

    def _match_embedding(self, unit_vec: NDArray[np.float64]) -> tuple[str, float] | None:
        if not self._embedding_gallery:
            return None
        best_id: str | None = None
        best_sim = -1.0
        for entity_id, ref_tuple in self._embedding_gallery.items():
            if len(ref_tuple) != int(unit_vec.shape[0]):
                continue
            sim = float(np.dot(unit_vec, np.asarray(ref_tuple, dtype=np.float64)))
            if sim > best_sim:
                best_sim = sim
                best_id = entity_id
        if best_id is None or best_sim < self._similarity_threshold:
            return None
        return best_id, max(0.0, min(1.0, best_sim))

    def _record_hit(
        self,
        entity_id: str,
        confidence: float,
        refs: tuple[str, ...],
        extra: dict[str, object],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        bucket = matches.setdefault(entity_id, ([], [], {}))
        bucket[0].append(confidence)
        bucket[1].extend(refs)
        bucket[2].update(extra)

    def _record_embedding_match(
        self,
        unit: NDArray[np.float64],
        det_conf: float,
        f0_hz: float | None,
        refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        matched = self._match_embedding(unit)
        match_mode = "embedding"
        if matched is None and self._open_set_clustering:
            cluster_id, cluster_sim = self.match_or_cluster_embedding(unit)
            if cluster_id != "unknown_voice":
                matched = (cluster_id, max(0.0, min(1.0, cluster_sim)))
                match_mode = "open_set_cluster"
        if matched is None:
            return
        extra: dict[str, object] = {"match_mode": match_mode}
        if f0_hz is not None:
            extra["f0_hz"] = f0_hz
            extra["pitch_hz"] = f0_hz
        self._record_hit(
            matched[0],
            max(0.0, min(1.0, matched[1] * det_conf)),
            refs,
            extra,
            matches,
        )

    def _record_mapping(
        self,
        item: Mapping[str, object],
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        refs = _filter_refs(item.get("evidence_refs"), allowed, fallback_refs)
        f0_hz = _optional_f0_hz(item)
        raw_entity = item.get("entity_id")
        if isinstance(raw_entity, str) and raw_entity.strip():
            conf = _unit_float(item.get("confidence"), 0.9)
            extra: dict[str, object] = {"match_mode": "direct"}
            if f0_hz is not None:
                extra["f0_hz"] = f0_hz
                extra["pitch_hz"] = f0_hz
            self._record_hit(raw_entity.strip(), conf, refs, extra, matches)
            return
        raw_vec = item.get("embedding")
        if raw_vec is None:
            raw_vec = item.get("descriptor")
        unit = _try_normalize_vector(raw_vec)
        if unit is not None:
            self._record_embedding_match(
                unit, _unit_float(item.get("confidence"), 1.0), f0_hz, refs, matches
            )
            return
        if f0_hz is not None:
            matched_f0 = self._match_f0(f0_hz)
            if matched_f0 is not None:
                self._record_hit(
                    matched_f0[0],
                    matched_f0[1],
                    refs,
                    {"match_mode": "f0", "f0_hz": f0_hz, "pitch_hz": f0_hz},
                    matches,
                )

    def _record_speaker_object(
        self,
        speaker: object,
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        if isinstance(speaker, Mapping):
            self._record_mapping(speaker, allowed, fallback_refs, matches)
            return
        rec: dict[str, object] = {}
        raw_entity = getattr(speaker, "entity_id", None)
        if isinstance(raw_entity, str) and raw_entity.strip():
            rec["entity_id"] = raw_entity.strip()
        raw_vec = getattr(
            speaker, "values", getattr(speaker, "embedding", getattr(speaker, "descriptor", None))
        )
        if raw_vec is not None:
            rec["embedding"] = raw_vec
        if (
            "entity_id" not in rec
            and not self._embedding_gallery
            and not (self._open_set_clustering and raw_vec is not None)
        ):
            speaker_label = getattr(speaker, "speaker_label", None)
            if isinstance(speaker_label, str) and speaker_label.strip():
                rec["entity_id"] = speaker_label.strip()
        for attr, key in (
            ("confidence", "confidence"),
            ("f0_hz", "f0_hz"),
            ("pitch_hz", "pitch_hz"),
            ("evidence_refs", "evidence_refs"),
        ):
            val = getattr(speaker, attr, None)
            if val is not None and key not in rec:
                rec[key] = val
        if rec:
            self._record_mapping(rec, allowed, fallback_refs, matches)

    def _record_speech_analysis(
        self,
        analysis: object,
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        if isinstance(analysis, Mapping):
            self._record_mapping(analysis, allowed, fallback_refs, matches)
            return
        speakers = getattr(analysis, "speakers", None)
        recorded = False
        if isinstance(speakers, Iterable) and not isinstance(speakers, str | bytes | bytearray):
            for spk in speakers:
                self._record_speaker_object(spk, allowed, fallback_refs, matches)
                recorded = True
        if not recorded and not self._embedding_gallery:
            turns = getattr(analysis, "turns", None)
            if isinstance(turns, Iterable) and not isinstance(turns, str | bytes | bytearray):
                for turn in turns:
                    label = getattr(turn, "speaker_label", None)
                    if isinstance(label, str) and label.strip():
                        self._record_mapping(
                            {"entity_id": label.strip()}, allowed, fallback_refs, matches
                        )
                        recorded = True
        if not recorded:
            self._record_speaker_object(analysis, allowed, fallback_refs, matches)

    def _extract_from_backend(
        self,
        plugin_input: PluginInput,
        allowed: frozenset[str],
        fallback_refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        assert self._backend is not None
        with ExitStack() as stack:
            assets = _extract_speech_assets(
                plugin_input, self._asset_resolver, stack, self._sample_rate_hz
            )
            if _is_strict_speech_backend(self._backend):
                assets = tuple(
                    asset for asset in assets if isinstance(asset, AssetRef) and asset.is_resolved
                )
                if not assets:
                    self._extract_from_slices(plugin_input, allowed, matches)
                    return
            if not assets:
                return
            for analysis in self._backend.analyze(assets):
                self._record_speech_analysis(analysis, allowed, fallback_refs, matches)

    def _extract_from_slices(
        self,
        plugin_input: PluginInput,
        allowed: frozenset[str],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        for channel_id, sl in _select_audio_slices(plugin_input.channel_slices):
            refs = _slice_refs(plugin_input.span_id, channel_id, sl)
            arr = sl.samples_array()
            default_sr = _default_channel_sample_rate(channel_id, self._sample_rate_hz)
            if _is_embedding_slice(channel_id, sl):
                self._match_embedding_array(arr, refs, matches)
            elif self._f0_gallery and arr.shape[0] > 0:
                self._match_pcm_slice(channel_id, sl, arr, refs, matches)
            elif self._open_set_clustering and arr.shape[0] > 0:
                sr = _extract_sample_rate(sl, default_sr)
                sig = compute_voice_signature(arr, sample_rate_hz=sr)
                if sig is not None:
                    cluster_id, sim = self.match_or_cluster_embedding(sig)
                    if cluster_id != "unknown_voice":
                        self._record_hit(
                            cluster_id,
                            max(0.0, min(1.0, sim)),
                            refs,
                            {"match_mode": "open_set_signature"},
                            matches,
                        )
            elif (
                self._embedding_gallery
                and not sl.media_type.startswith("audio/pcm")
                and arr.shape[0] > 0
                and arr.shape[1] > 1
            ):
                self._match_embedding_array(arr, refs, matches)
            self._extract_rollup(sl, allowed, refs, matches)

    def _match_embedding_array(
        self,
        arr: NDArray[np.float32],
        refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        for row in arr:
            unit = _try_normalize_vector(row)
            if unit is None:
                continue
            matched = self._match_embedding(unit)
            if matched is not None:
                self._record_hit(matched[0], matched[1], refs, {"match_mode": "embedding"}, matches)
            elif self._open_set_clustering:
                cluster_id, sim = self.match_or_cluster_embedding(unit)
                if cluster_id != "unknown_voice":
                    self._record_hit(
                        cluster_id,
                        max(0.0, min(1.0, sim)),
                        refs,
                        {"match_mode": "open_set_cluster"},
                        matches,
                    )

    def _match_pcm_slice(
        self,
        channel_id: str,
        sl: ChannelSlice,
        arr: NDArray[np.float32],
        refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        frames = _to_pcm_frames(arr, self._frame_size)
        if frames is None:
            return
        sr = _extract_sample_rate(
            sl, _default_channel_sample_rate(channel_id, self._sample_rate_hz)
        )
        pitches = _estimate_f0_frames(
            frames,
            sample_rate_hz=sr,
            min_rms=self._min_rms,
            min_autocorr=self._min_autocorr,
        )
        min_group = min(self._min_voiced_frames, max(1, int(frames.shape[0]) // 2))
        for median_pitch, frame_count in _cluster_pitches(pitches, min_group):
            matched = self._match_f0(median_pitch)
            if matched is not None:
                support = min(1.0, frame_count / max(1.0, float(self._min_voiced_frames)))
                conf = max(0.05, min(1.0, matched[1] * (0.5 + 0.5 * support)))
                self._record_hit(
                    matched[0],
                    conf,
                    refs,
                    {
                        "match_mode": "f0",
                        "f0_hz": round(median_pitch, 2),
                        "pitch_hz": round(median_pitch, 2),
                        "voiced_frames": frame_count,
                    },
                    matches,
                )

    def _extract_rollup(
        self,
        sl: ChannelSlice,
        allowed: frozenset[str],
        refs: tuple[str, ...],
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> None:
        if not isinstance(sl.rollup, Mapping):
            return
        containers: list[Mapping[str, object]] = [sl.rollup]
        summary = sl.rollup.get("summary")
        if isinstance(summary, Mapping):
            containers.append(summary)
        for container in containers:
            for key in ("speakers", "detections", "voices"):
                items = container.get(key)
                if isinstance(items, Sequence) and not isinstance(items, str | bytes | bytearray):
                    for item in items:
                        if isinstance(item, Mapping):
                            self._record_mapping(item, allowed, refs, matches)
            if any(
                k in container
                for k in ("entity_id", "embedding", "descriptor", "pitch_hz", "f0_hz")
            ):
                self._record_mapping(container, allowed, refs, matches)

    def _build_output(
        self,
        plugin_input: PluginInput,
        matches: dict[str, tuple[list[float], list[str], dict[str, object]]],
    ) -> PluginOutput:
        if not matches:
            return PluginOutput()
        mono_start, mono_end = plugin_input.mono_window_ns
        claims: list[ClaimDraft] = []
        all_refs: list[str] = []
        speaker_confs: list[float] = []
        sorted_speakers = sorted(matches)
        for entity_id in sorted_speakers:
            scores, raw_refs, extra = matches[entity_id]
            dedup_refs = tuple(dict.fromkeys(raw_refs)) or (plugin_input.span_id,)
            all_refs.extend(dedup_refs)
            confidence = round(sum(scores) / len(scores), 4)
            speaker_confs.append(confidence)
            obj: dict[str, object] = {
                "entity_id": entity_id,
                "embedding_space_id": self._manifest.embedding_space_id,
                "detections": len(scores),
                "confidence": confidence,
                **extra,
            }
            claims.append(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id=entity_id,
                    predicate="voice_observed",
                    object_value=obj,
                    confidence=confidence,
                    evidence_refs=dedup_refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                )
            )
        if self._emit_copresence and len(sorted_speakers) >= 2:
            copres_refs = tuple(dict.fromkeys([plugin_input.span_id, *all_refs]))
            claims.append(
                ClaimDraft(
                    kind="context_primitive",
                    subject_id=plugin_input.span_id,
                    predicate="CoPresence",
                    object_value={"entities": sorted_speakers, "source": "voiceprint"},
                    confidence=min(speaker_confs),
                    evidence_refs=copres_refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                )
            )
        return PluginOutput(claims=tuple(claims))
