"""Built-in ASR speech transcription plugin speaking only OmniPluginABI."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import wave
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from sensemem.content import AssetRef
from sensemem.exceptions import ValidationError
from sensemem.models.base import SpeechBackend, TranscriptionBackend
from sensemem.plugin_abi import (
    ChannelSlice,
    ClaimDraft,
    IsolationMode,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)
from sensemem.types import Modality

Transcriber = Callable[[PluginInput], Sequence[tuple[str, int, int]]]
AssetResolver = Callable[[PluginInput], Sequence[object]]


@runtime_checkable
class TranscriptionBackendProtocol(Protocol):
    """Structural TranscriptionBackend interface compatible with sensemem.models.base."""

    @property
    def transcription_capabilities(self) -> frozenset[object]: ...

    @property
    def transcription_model(self) -> str: ...

    @property
    def transcription_space(self) -> str: ...

    def transcribe(self, assets: Sequence[object]) -> Sequence[str]: ...

    def close(self) -> None: ...


@runtime_checkable
class _TranscribeCallable(Protocol):
    def transcribe(self, assets: Sequence[object]) -> Sequence[object]: ...


@runtime_checkable
class _SpeechAnalyzeCallable(Protocol):
    def analyze(self, assets: Sequence[object]) -> Sequence[object]: ...


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _extract_sample_rate(channel_id: str, sl: ChannelSlice, fallback: float = 16_000.0) -> float:
    default_sr = (
        16_000.0
        if channel_id.lower() == "mic_pcm16k_f32" or "16k" in channel_id.lower()
        else fallback
    )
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


def _write_temp_wav(channel_id: str, sl: ChannelSlice, wav_path: Path) -> bool:
    if sl.sample_count > 0 and sl.axis_count > 0 and sl.samples_bytes:
        arr = sl.samples_array()
        mono = arr[:, 0] if arr.ndim == 2 and arr.shape[1] >= 1 else arr.reshape(-1)
        if mono.size == 0:
            return False
        pcm16 = (np.clip(mono.astype(np.float64, copy=False), -1.0, 1.0) * 32767.0).astype("<i2")
        rate = max(1, round(_extract_sample_rate(channel_id, sl)))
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


_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"idle_backfill", "lazy_read_time"})


def _is_asr_slice(channel_id: str, sl: ChannelSlice) -> bool:
    cid = channel_id.lower()
    if cid == "audio.transcript" or "transcript" in cid or "audio" in cid or "mic" in cid:
        return True
    return sl.media_type.startswith(("audio/", "video/"))


def _slice_refs(span_id: str, channel_id: str, sl: ChannelSlice) -> tuple[str, ...]:
    refs: list[str] = [f"{span_id}:{channel_id}"]
    refs.extend(sl.blob_ids[:16])
    return tuple(dict.fromkeys(refs))


def _non_neg_int(value: object, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        return default
    return round(num)


def _span_duration_ms(plugin_input: PluginInput) -> int:
    mono_start, mono_end = plugin_input.mono_window_ns
    return max(0, (mono_end - mono_start) // 1_000_000)


def _extract_segment_mapping(
    item: Mapping[str, object], default_end_ms: int
) -> tuple[str, int, int] | None:
    raw_text = item.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    start_ms = _non_neg_int(item.get("start_ms"), 0)
    end_ms = _non_neg_int(item.get("end_ms"), max(start_ms, default_end_ms))
    return raw_text.strip(), start_ms, max(start_ms, end_ms)


def _segments_from_container(
    container: Mapping[str, object], default_end_ms: int
) -> list[tuple[str, int, int]]:
    segments: list[tuple[str, int, int]] = []
    for key in ("segments", "turns"):
        raw_items = container.get(key)
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, str | bytes | bytearray):
            continue
        for entry in raw_items:
            parsed = _parse_raw_segment(entry, default_end_ms)
            if parsed is not None:
                segments.append(parsed)
    if segments:
        return segments
    for key in ("transcript", "text"):
        raw_text = container.get(key)
        if isinstance(raw_text, str) and raw_text.strip():
            return [(raw_text.strip(), 0, default_end_ms)]
    return []


def _extract_rollup_segments(
    rollup: Mapping[str, object], default_end_ms: int
) -> list[tuple[str, int, int]]:
    summary = rollup.get("summary")
    if isinstance(summary, str) and summary.strip():
        return [(summary.strip(), 0, default_end_ms)]
    containers: list[Mapping[str, object]] = [rollup]
    if isinstance(summary, Mapping):
        containers.insert(0, summary)
    for container in containers:
        found = _segments_from_container(container, default_end_ms)
        if found:
            return found
    return []


def _parse_raw_segment(entry: object, default_end_ms: int) -> tuple[str, int, int] | None:
    if isinstance(entry, Mapping):
        return _extract_segment_mapping(entry, default_end_ms)
    if (
        isinstance(entry, Sequence)
        and not isinstance(entry, str | bytes | bytearray)
        and len(entry) == 3
    ):
        raw_text, raw_start, raw_end = entry[0], entry[1], entry[2]
        if isinstance(raw_text, str) and raw_text.strip():
            start_ms = _non_neg_int(raw_start, 0)
            end_ms = max(start_ms, _non_neg_int(raw_end, start_ms))
            return raw_text.strip(), start_ms, end_ms
    return None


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


def _extract_asr_assets(
    plugin_input: PluginInput,
    asset_resolver: AssetResolver | None,
    stack: ExitStack,
) -> tuple[object, ...]:
    if asset_resolver is not None:
        return tuple(asset_resolver(plugin_input))
    assets: list[object] = []
    tmp_dir: Path | None = None
    for channel_id, sl in plugin_input.channel_slices.items():
        if not _is_asr_slice(channel_id, sl):
            continue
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
                tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sm_asr_")))
            safe = _SAFE_FILENAME_RE.sub("_", f"{plugin_input.span_id}_{channel_id}").strip("_")
            wav_path = tmp_dir / f"{safe or 'audio'}.wav"
            if _write_temp_wav(channel_id, sl, wav_path):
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


def _validate_asr_backend(candidate: object) -> _TranscribeCallable | _SpeechAnalyzeCallable:
    if not isinstance(candidate, _TranscribeCallable) and not isinstance(
        candidate, _SpeechAnalyzeCallable
    ):
        raise ValidationError(
            "ASR backend must implement TranscriptionBackend.transcribe(assets) or SpeechBackend.analyze(assets)"
        )
    close_fn = getattr(candidate, "close", None)
    if close_fn is not None and not callable(close_fn):
        raise ValidationError("ASR backend close attribute must be callable")
    return candidate


class ASRPlugin:
    """Reference built-in speech transcription plugin over OmniPluginABI.

    Accepts a pluggable ``transcriber`` callable returning ``(text, start_ms, end_ms)``
    segments, a structural ``TranscriptionBackend`` / ``SpeechBackend`` object, or reads
    pre-attached ``audio.transcript`` / ``rollup["summary"]`` text. Emits
    ``speech_transcript`` observation claims and an ``audio_transcript`` derived view.
    """

    def __init__(
        self,
        *,
        transcriber: (
            Transcriber
            | SpeechBackend
            | TranscriptionBackend
            | _TranscribeCallable
            | _SpeechAnalyzeCallable
            | None
        ) = None,
        backend: (
            SpeechBackend
            | TranscriptionBackend
            | _TranscribeCallable
            | _SpeechAnalyzeCallable
            | None
        ) = None,
        asset_resolver: AssetResolver | None = None,
        owns_backend: bool = False,
        default_confidence: float = 0.85,
        version: str = "1.0.0",
        isolation: IsolationMode = "thread",
        timeout_ms: int = 3000,
        max_concurrency: int = 2,
        cost_units: float = 2.0,
        max_standby: int = 0,
    ) -> None:
        if (
            isinstance(default_confidence, bool)
            or not math.isfinite(default_confidence)
            or not (0.0 <= default_confidence <= 1.0)
        ):
            raise ValidationError("default_confidence must be within [0.0, 1.0]")
        if transcriber is not None and backend is not None:
            raise ValidationError("provide at most one of transcriber or backend")
        if asset_resolver is not None and not callable(asset_resolver):
            raise ValidationError("asset_resolver must be callable")

        resolved_transcriber: Transcriber | None = None
        resolved_backend: _TranscribeCallable | _SpeechAnalyzeCallable | None = None
        if transcriber is not None:
            if callable(transcriber):
                resolved_transcriber = transcriber
            else:
                resolved_backend = _validate_asr_backend(transcriber)
        elif backend is not None:
            resolved_backend = _validate_asr_backend(backend)

        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.asr",
            version=version,
            capabilities=frozenset({"perception.asr"}),
            accepted_media_types=frozenset({"audio/*", "video/*"}),
            trigger_tiers=_DEFAULT_TIERS,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            max_standby=max_standby,
            produces_predicates=frozenset({"speech_transcript"}),
            produced_media_types=frozenset({"text/plain"}),
            fidelity_loss_rank=2,
        )
        self._transcriber = resolved_transcriber
        self._backend = resolved_backend
        self._asset_resolver = asset_resolver
        self._owns_backend = bool(owns_backend)
        self._default_confidence = float(default_confidence)

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        segments_with_refs: list[tuple[str, int, int, tuple[str, ...]]] = []
        if self._transcriber is not None:
            default_refs = self._default_refs(plugin_input)
            for raw_text, raw_start, raw_end in self._transcriber(plugin_input):
                clean = raw_text.strip()
                if not clean:
                    continue
                if isinstance(raw_start, bool) or isinstance(raw_end, bool):
                    raise ValidationError("ASR segment bounds must be non-negative integers")
                if raw_start < 0 or raw_end < raw_start:
                    raise ValidationError("ASR segment must satisfy 0 <= start_ms <= end_ms")
                segments_with_refs.append((clean, int(raw_start), int(raw_end), default_refs))
        elif self._backend is not None:
            self._extract_from_backend(plugin_input, segments_with_refs)
        else:
            self._extract_from_slices(plugin_input, segments_with_refs)
        return self._build_output(plugin_input, segments_with_refs)

    def close(self) -> None:
        if self._owns_backend and self._backend is not None:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()
        return None

    def _append_speech_analysis(
        self,
        analysis: object,
        refs: tuple[str, ...],
        duration_ms: int,
        out: list[tuple[str, int, int, tuple[str, ...]]],
    ) -> None:
        turns = getattr(analysis, "turns", None)
        if isinstance(turns, Iterable) and not isinstance(turns, str | bytes | bytearray):
            for turn in turns:
                raw_text = getattr(turn, "text", None)
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue
                start_ms = _non_neg_int(getattr(turn, "start_ms", 0), 0)
                end_ms = max(
                    start_ms,
                    _non_neg_int(getattr(turn, "end_ms", duration_ms), duration_ms),
                )
                out.append((raw_text.strip(), start_ms, end_ms, refs))
        elif isinstance(analysis, str) and analysis.strip():
            out.append((analysis.strip(), 0, duration_ms, refs))

    def _extract_from_backend(
        self,
        plugin_input: PluginInput,
        out: list[tuple[str, int, int, tuple[str, ...]]],
    ) -> None:
        assert self._backend is not None
        with ExitStack() as stack:
            assets = _extract_asr_assets(plugin_input, self._asset_resolver, stack)
            if _is_strict_speech_backend(self._backend):
                assets = tuple(
                    asset for asset in assets if isinstance(asset, AssetRef) and asset.is_resolved
                )
                if not assets:
                    self._extract_from_slices(plugin_input, out)
                    return
            if not assets:
                return
            refs = self._default_refs(plugin_input)
            duration_ms = _span_duration_ms(plugin_input)
            if isinstance(self._backend, _SpeechAnalyzeCallable):
                for analysis in self._backend.analyze(assets):
                    self._append_speech_analysis(analysis, refs, duration_ms, out)
                return
            for raw_item in self._backend.transcribe(assets):
                if isinstance(raw_item, str) and raw_item.strip():
                    out.append((raw_item.strip(), 0, duration_ms, refs))
                else:
                    parsed = _parse_raw_segment(raw_item, duration_ms)
                    if parsed is not None:
                        out.append((*parsed, refs))

    def _default_refs(self, plugin_input: PluginInput) -> tuple[str, ...]:
        refs: list[str] = []
        for channel_id, sl in plugin_input.channel_slices.items():
            if _is_asr_slice(channel_id, sl):
                refs.extend(_slice_refs(plugin_input.span_id, channel_id, sl))
        return tuple(dict.fromkeys(refs)) if refs else (plugin_input.span_id,)

    def _extract_from_slices(
        self,
        plugin_input: PluginInput,
        out: list[tuple[str, int, int, tuple[str, ...]]],
    ) -> None:
        duration_ms = _span_duration_ms(plugin_input)
        for channel_id, sl in plugin_input.channel_slices.items():
            if not _is_asr_slice(channel_id, sl):
                continue
            if not isinstance(sl.rollup, Mapping):
                continue
            refs = _slice_refs(plugin_input.span_id, channel_id, sl)
            for text, start_ms, end_ms in _extract_rollup_segments(sl.rollup, duration_ms):
                out.append((text, start_ms, end_ms, refs))

    def _build_output(
        self,
        plugin_input: PluginInput,
        segments: Sequence[tuple[str, int, int, tuple[str, ...]]],
    ) -> PluginOutput:
        if not segments:
            return PluginOutput()
        mono_start = plugin_input.mono_window_ns[0]
        claims: list[ClaimDraft] = []
        all_refs: list[str] = []
        texts: list[str] = []
        meta_segments: list[dict[str, object]] = []
        for idx, (text, start_ms, end_ms, refs) in enumerate(segments):
            valid_from = mono_start + start_ms * 1_000_000
            valid_until = mono_start + end_ms * 1_000_000
            all_refs.extend(refs)
            texts.append(text)
            meta_segments.append({"text": text, "start_ms": start_ms, "end_ms": end_ms})
            claims.append(
                ClaimDraft(
                    kind="observation",
                    subject_id=plugin_input.span_id,
                    predicate="speech_transcript",
                    object_value={
                        "text": text,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "segment_index": idx,
                    },
                    confidence=self._default_confidence,
                    evidence_refs=refs,
                    valid_from_ns=valid_from,
                    valid_until_ns=valid_until,
                )
            )
        combined_refs = tuple(dict.fromkeys(all_refs)) or (plugin_input.span_id,)
        derived = PluginDerivedView(
            kind="audio_transcript",
            text=" ".join(texts),
            evidence_refs=combined_refs,
            metadata={"segment_count": len(segments), "segments": meta_segments},
        )
        return PluginOutput(claims=tuple(claims), derived_views=(derived,))
