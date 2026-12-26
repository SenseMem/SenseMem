"""AffectiveProsodyPlugin: zero-LLM acoustic prosody + lexical bounded-episode emotion plugin.

Emits `kind="affect", predicate="emotional_state"` claims classified as `bounded_episode`
in `ClaimGraph`, preserving emotional trajectories and boosting `surprise_signal` on
high-arousal emotional peaks so raw audio stays HOT.
"""

from __future__ import annotations

import io
import math
import re
import wave
from collections.abc import Mapping

import numpy as np

from sensemem.plugin_abi import (
    ClaimDraft,
    OmniPlugin,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

PLUGIN_ID = "sensemem.plugin.affective_prosody"

_POS_EN = frozenset(
    {
        "happy",
        "excited",
        "glad",
        "great",
        "love",
        "wonderful",
        "relieved",
        "proud",
        "calm",
        "peaceful",
        "grateful",
        "joy",
        "awesome",
        "cheerful",
        "delighted",
    }
)
_POS_ZH = frozenset(
    {"开心", "高兴", "兴奋", "轻松", "放心", "满意", "感谢", "喜欢", "愉快", "太棒", "期待"}
)
_NEG_HIGH_EN = frozenset(
    {
        "anxious",
        "stressed",
        "angry",
        "furious",
        "panic",
        "worried",
        "frustrated",
        "overwhelmed",
        "terrified",
        "upset",
        "afraid",
        "urgent",
        "nervous",
    }
)
_NEG_HIGH_ZH = frozenset(
    {"焦虑", "紧张", "崩溃", "生气", "愤怒", "担心", "压力", "烦躁", "害怕", "难受", "很急", "着急"}
)
_NEG_LOW_EN = frozenset(
    {
        "sad",
        "tired",
        "exhausted",
        "lonely",
        "depressed",
        "burned",
        "burnout",
        "drained",
        "disappointed",
        "hopeless",
        "unhappy",
        "gloomy",
    }
)
_NEG_LOW_ZH = frozenset(
    {"难过", "伤心", "好累", "很累", "累死", "疲惫", "低落", "失落", "孤独", "失望", "无力", "沮丧"}
)
_ASCII_WORD_RE = re.compile(r"\b[a-z]+\b")


def _estimate_pitch_f0_hz(pcm_f32: np.ndarray, sample_rate_hz: float) -> float:
    """Lightweight autocorrelation pitch/F0 estimate in [70 Hz, 400 Hz] (0.0 if unvoiced)."""
    if sample_rate_hz <= 0 or pcm_f32.size < int(sample_rate_hz * 0.04):
        return 0.0
    win_len = min(pcm_f32.size, int(sample_rate_hz * 0.06))
    sig = pcm_f32[:win_len] - float(np.mean(pcm_f32[:win_len]))
    energy = float(np.dot(sig, sig))
    if energy < 1e-4:
        return 0.0
    corr = np.correlate(sig, sig, mode="full")[win_len - 1 :]
    min_lag = max(1, int(sample_rate_hz / 400.0))
    max_lag = min(win_len - 1, int(sample_rate_hz / 70.0))
    if max_lag <= min_lag:
        return 0.0
    seg = corr[min_lag : max_lag + 1]
    peak_idx = int(np.argmax(seg))
    peak_val = float(seg[peak_idx])
    if peak_val < 0.30 * float(corr[0]):
        return 0.0
    return round(sample_rate_hz / float(min_lag + peak_idx), 1)


def analyze_pcm_prosody(pcm_f32: np.ndarray, sample_rate_hz: float = 16_000.0) -> dict[str, float]:
    """Compute lightweight RMS energy, ZCR, dynamic range, pause ratio, F0, and arousal hint."""
    if pcm_f32.size < 160:
        return {
            "rms": 0.0,
            "energy_std": 0.0,
            "zcr": 0.0,
            "pause_ratio": 1.0,
            "pitch_f0_hz": 0.0,
            "speech_rate_proxy": 0.0,
            "arousal_hint": 0.0,
        }
    arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    frame_len = max(160, int(sample_rate_hz * 0.025))
    n_frames = arr.size // frame_len
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(arr * arr)))
        return {
            "rms": rms,
            "energy_std": 0.0,
            "zcr": 0.0,
            "pause_ratio": 0.0,
            "pitch_f0_hz": _estimate_pitch_f0_hz(arr, sample_rate_hz),
            "speech_rate_proxy": 0.0,
            "arousal_hint": min(1.0, rms * 3.0),
        }
    framed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
    mean_rms = float(np.mean(frame_rms))
    std_rms = float(np.std(frame_rms))
    signs = np.signbit(framed)
    zcr = float(np.mean(signs[:, 1:] != signs[:, :-1]))
    pause_thresh = max(0.008, 0.25 * mean_rms)
    active = frame_rms >= pause_thresh
    pause_ratio = float(np.mean(~active))
    # Envelope-modulation transitions approximate syllabic speaking rate without ASR.
    dur_s = max(0.05, float(arr.size) / max(1.0, sample_rate_hz))
    onsets = int(np.sum((~active[:-1]) & active[1:])) if active.size > 1 else 0
    speech_rate_proxy = round(onsets / dur_s, 3)
    # Estimate F0 on the loudest frame for robustness against leading silence.
    loud_idx = int(np.argmax(frame_rms))
    start = max(0, (loud_idx - 1) * frame_len)
    pitch_f0_hz = _estimate_pitch_f0_hz(arr[start : start + frame_len * 3], sample_rate_hz)
    dynamic_norm = min(1.0, std_rms / max(0.02, mean_rms))
    pitch_hint = min(1.0, max(0.0, (pitch_f0_hz - 120.0) / 180.0)) if pitch_f0_hz > 0.0 else 0.0
    arousal_hint = max(
        0.0,
        min(
            1.0,
            0.38 * min(1.0, mean_rms * 4.5)
            + 0.28 * dynamic_norm
            + 0.17 * min(1.0, zcr * 4.0)
            + 0.17 * pitch_hint,
        ),
    )
    return {
        "rms": round(mean_rms, 4),
        "energy_std": round(std_rms, 4),
        "zcr": round(zcr, 4),
        "pause_ratio": round(pause_ratio, 4),
        "pitch_f0_hz": pitch_f0_hz,
        "speech_rate_proxy": speech_rate_proxy,
        "arousal_hint": round(arousal_hint, 4),
    }


def analyze_lexical_affect(text: str) -> tuple[float, float, str] | None:
    """Return `(valence, arousal, label)` via boundary-safe EN/ZH cues, or None if neutral."""
    if not text.strip():
        return None
    low = text.casefold()
    en_tokens = set(_ASCII_WORD_RE.findall(low))
    pos = len(en_tokens & _POS_EN) + sum(1 for w in _POS_ZH if w in low)
    neg_hi = len(en_tokens & _NEG_HIGH_EN) + sum(1 for w in _NEG_HIGH_ZH if w in low)
    neg_lo = len(en_tokens & _NEG_LOW_EN) + sum(1 for w in _NEG_LOW_ZH if w in low)
    total = pos + neg_hi + neg_lo
    if total == 0:
        return None
    exclam = min(2, text.count("!") + text.count("\uff01"))
    valence = max(-1.0, min(1.0, (pos - (neg_hi + neg_lo)) / max(1, total)))
    base_arousal = (0.75 * neg_hi + 0.55 * pos + 0.25 * neg_lo) / max(1, total)
    arousal = max(0.0, min(1.0, base_arousal + 0.1 * exclam))
    if valence >= 0.25:
        label = "excited" if arousal >= 0.6 else "calm_positive"
    elif valence <= -0.25:
        label = "anxious_or_stressed" if arousal >= 0.5 else "tired_or_low"
    else:
        label = "mixed"
    return (round(valence, 3), round(arousal, 3), label)


def _decode_wav_bytes(data: bytes) -> tuple[np.ndarray, float] | None:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = float(wf.getframerate())
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        else:
            return None
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return arr, sr
    except Exception:
        return None


class AffectiveProsodyPlugin(OmniPlugin):
    """Lightweight affective + prosodic episode tracker (`bounded_episode` in ClaimGraph)."""

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"affective.prosody", "affective.episode"}),
            accepted_media_types=frozenset({"audio/*", "text/*"}),
            produced_media_types=frozenset({"text/plain"}),
            fidelity_loss_rank=2,
            trigger_tiers=frozenset({"seal_time", "lazy_read_time"}),
            isolation="inline",
            timeout_ms=500,
            max_concurrency=4,
            cost_units=0.5,
            produces_predicates=frozenset({"emotional_state"}),
        )

    @staticmethod
    def _extract_prosody(sl: object) -> tuple[dict[str, float] | None, str | None]:
        samples_arr_fn = getattr(sl, "samples_array", None)
        sample_count = int(getattr(sl, "sample_count", 0) or 0)
        if sample_count > 0 and callable(samples_arr_fn):
            arr = np.asarray(samples_arr_fn(), dtype=np.float32)
            if arr.size > 0:
                if arr.ndim == 2:
                    arr = arr.mean(axis=1)
                return analyze_pcm_prosody(arr, 16_000.0), "prosody"
        rollup = getattr(sl, "rollup", None)
        if rollup and isinstance(rollup.get("audio_rms"), int | float):
            rms = float(rollup["audio_rms"])
            return {
                "rms": round(rms, 4),
                "energy_std": 0.0,
                "zcr": 0.0,
                "pause_ratio": 0.0,
                "arousal_hint": round(min(1.0, rms * 4.5), 4),
            }, "prosody_rms"
        return None, None

    @staticmethod
    def _extract_inputs(
        plugin_input: PluginInput,
    ) -> tuple[dict[str, float] | None, list[str], list[str]]:
        prosody: dict[str, float] | None = None
        text_chunks: list[str] = []
        cue_sources: list[str] = []
        for sl in plugin_input.channel_slices.values():
            mt = sl.media_type.lower()
            if mt.startswith("audio/"):
                found, src = AffectiveProsodyPlugin._extract_prosody(sl)
                if found is not None and src is not None:
                    prosody = found
                    cue_sources.append(src)
            elif mt.startswith("text/") and sl.rollup:
                text_chunks.extend(
                    raw.strip()
                    for key in ("text", "transcript", "summary")
                    if isinstance((raw := sl.rollup.get(key)), str) and raw.strip()
                )
        for clm in plugin_input.existing_claims:
            if clm.status != "active" or clm.predicate not in {"transcript", "memory.record"}:
                continue
            val = clm.object_value
            if isinstance(val, Mapping):
                text_chunks.extend(
                    raw.strip()
                    for key in ("text", "content", "summary")
                    if isinstance((raw := val.get(key)), str) and raw.strip()
                )
            elif isinstance(val, str) and val.strip():
                text_chunks.append(val.strip())
        return prosody, text_chunks, cue_sources

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        prosody, text_chunks, cue_sources = self._extract_inputs(plugin_input)

        lex = analyze_lexical_affect(" ".join(text_chunks))
        if lex is not None:
            cue_sources.append("lexical")
        if lex is None and (prosody is None or prosody["arousal_hint"] < 0.45):
            return PluginOutput()

        if lex is not None:
            valence, lex_arousal, label = lex
            arousal = (
                round(min(1.0, 0.65 * lex_arousal + 0.35 * prosody["arousal_hint"]), 3)
                if prosody is not None
                else lex_arousal
            )
        else:
            assert prosody is not None
            valence = 0.0
            arousal = prosody["arousal_hint"]
            label = "high_energy_vocal"

        surprise = max(0.0, min(1.0, 0.45 * arousal + 0.35 * abs(valence)))
        obj: dict[str, object] = {
            "valence": valence,
            "arousal": arousal,
            "label": label,
            "cue_source": "+".join(dict.fromkeys(cue_sources)),
        }
        if prosody is not None:
            obj["prosody"] = prosody
        subject_id = plugin_input.span_id
        draft = ClaimDraft(
            kind="affect",
            subject_id=subject_id,
            predicate="emotional_state",
            object_value=obj,
            confidence=round(min(0.95, 0.55 + 0.35 * max(arousal, abs(valence))), 3),
            evidence_refs=(plugin_input.span_id,),
            valid_from_ns=plugin_input.wall_window_ns[0],
        )
        summary_txt = f"affect={label} (valence={valence:+.2f}, arousal={arousal:.2f}, via={obj['cue_source']})"
        return PluginOutput(
            claims=(draft,),
            derived_views=(
                PluginDerivedView(
                    kind="affective_episode",
                    text=summary_txt,
                    evidence_refs=(plugin_input.span_id,),
                    metadata={"valence": valence, "arousal": arousal, "label": label},
                ),
            ),
            surprise_signal=surprise,
        )

    def close(self) -> None:
        return None


def analyze_wav_affect_hint(wav_bytes: bytes) -> dict[str, float] | None:
    """Decode WAV bytes and return acoustic prosody summary (helper for live duplex streams)."""
    decoded = _decode_wav_bytes(wav_bytes)
    if decoded is None:
        return None
    pcm, sr = decoded
    if not math.isfinite(sr) or sr <= 0:
        return None
    return analyze_pcm_prosody(pcm, sr)
