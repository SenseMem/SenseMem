"""Built-in evidence-gated cross-modal identity linker speaking only OmniPluginABI."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    ClaimDraft,
    ClaimView,
    IsolationMode,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
)

_DEFAULT_TIERS: frozenset[TriggerTier] = frozenset({"seal_time", "idle_backfill", "lazy_read_time"})
_FACE_PREDICATES = frozenset({"face_observed", "face_obs"})
_VOICE_PREDICATES = frozenset({"voice_observed", "voice_obs"})
_TRANSCRIPT_PREDICATES = frozenset({"speech_transcript"})
_LABEL_PREDICATES = frozenset({"label"})

_SELF_INTRO_EN_IM_RE = re.compile(
    r"\b(?:I|i)(?:'m|\u2019m|\s+am)\s+([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)(?=$|[\s,!.?;:])"
)
_SELF_INTRO_EN_MYNAME_RE = re.compile(
    r"\b[Mm]y\s+name(?:'s|\u2019s|\s+is)\s+([A-Za-z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)(?=$|[\s,!.?;:])"
)
_SELF_INTRO_ZH_RE = re.compile(
    r"(?:\u6211\u662f|\u6211\u53eb)\s*([A-Za-z][a-zA-Z'-]+(?:\s+[A-Za-z][a-zA-Z'-]+)?|[\u4e00-\u9fff]{1,4})(?=$|[\s\uff0c,\u3002\uff01\uff1f!.?;:])"
)
_DIRECT_ADDR_EN_RE = re.compile(
    r"\b(?:[Hh]ey|[Hh]i|[Hh]ello|[Tt]hanks)(?:\s*,\s*|\s+)([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)(?=\s*[,!.?;:]|$|\s+[a-z])"
)
_DIRECT_ADDR_ZH_RE = re.compile(
    r"\u4f60\u597d[\s\uff0c,]*([A-Za-z][a-zA-Z'-]+|[\u4e00-\u9fff]{1,4})(?=$|[\s\uff0c,\u3002\uff01\uff1f!.?;:])"
)
_QUOTED_SPEECH_RE = re.compile(
    r'"[^"\n]*"'
    r"|\u201c[^\u201d\n]*\u201d"
    r"|\u300c[^\u300d\n]*\u300d"
    r"|\u300e[^\u300f\n]*\u300f"
    r"|(?<![A-Za-z])'(?:[^'\n]|(?<=[A-Za-z])'(?=[A-Za-z]))*'(?![A-Za-z])"
    r"|(?<![A-Za-z])\u2018(?:[^\u2019\n]|(?<=[A-Za-z])\u2019(?=[A-Za-z]))*\u2019(?![A-Za-z])"
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?\n\u3002\uff01\uff1f\uff1b;]")
_REPORTED_SPEECH_EN_RE = re.compile(r"\b(?:said|told|asked|wrote|says)\b", re.IGNORECASE)
_REPORTED_SPEECH_ZH_RE = re.compile(r"(?:\u8bf4|\u8bb2|\u95ee|\u5199)")
_EN_NON_NAME_STOPWORDS = frozenset(
    {
        "sorry",
        "fine",
        "good",
        "here",
        "not",
        "back",
        "ready",
        "okay",
        "ok",
        "busy",
        "well",
        "great",
        "happy",
        "glad",
        "sure",
        "welcome",
        "home",
        "done",
        "tired",
        "hungry",
        "sick",
        "late",
        "early",
        "new",
        "lost",
        "stuck",
        "safe",
        "free",
        "alive",
        "alone",
        "afraid",
        "excited",
        "confused",
        "worried",
        "pleased",
        "thrilled",
        "honored",
        "i",
        "i'm",
        "i\u2019m",
        "im",
        "there",
        "everyone",
        "everybody",
        "all",
        "guys",
        "team",
        "folks",
        "friend",
        "friends",
        "sir",
        "ma'am",
        "man",
        "dude",
        "bro",
        "mate",
        "just",
        "still",
        "already",
        "almost",
        "really",
        "very",
        "so",
        "too",
        "also",
        "only",
        "even",
        "now",
        "then",
        "yes",
        "no",
        "please",
        "thanks",
        "thank",
        "hello",
        "hi",
        "hey",
        "bye",
        "goodbye",
        "morning",
        "afternoon",
        "evening",
        "night",
        "today",
        "tomorrow",
        "yesterday",
        "calling",
        "talking",
        "speaking",
        "listening",
        "looking",
        "waiting",
        "coming",
        "going",
        "leaving",
        "staying",
        "working",
        "trying",
        "helping",
        "asking",
        "telling",
        "saying",
        "writing",
        "reading",
    }
)
_ZH_NON_NAME_STOPWORDS = frozenset(
    {
        "吗",
        "啊",
        "呀",
        "呢",
        "吧",
        "哦",
        "嘛",
        "学生",
        "工程师",
        "老师",
        "医生",
        "人类",
        "助手",
        "朋友",
        "大家",
        "各位",
        "同学",
        "同事",
        "先生",
        "女士",
        "小姐",
        "经理",
        "老板",
        "教授",
        "护士",
        "警察",
        "司机",
        "记者",
        "程序员",
        "客服",
        "助理",
        "机器人",
        "模型",
        "系统",
        "用户",
        "人",
        "这里",
        "那里",
        "这",
        "那",
        "谁",
        "什么",
        "哪",
        "怎么",
        "你们",
        "我们",
        "他们",
        "她们",
        "它们",
        "自己",
        "别人",
        "好",
        "对",
        "错",
        "真",
        "假",
        "来",
        "去",
        "说",
        "讲",
        "问",
        "写",
        "想",
        "知道",
        "觉得",
        "开心",
        "高兴",
        "抱歉",
        "不好意思",
        "对不起",
        "谢谢",
        "再见",
        "我",
        "你",
        "他",
        "她",
        "它",
        "的",
        "了",
        "在",
        "有",
        "不",
        "没",
        "很",
        "都",
        "也",
        "还",
        "就",
        "要",
        "会",
        "能",
        "看",
        "听",
        "做",
        "是",
    }
)
_ZH_NON_NAME_ROLE_SUBSTRINGS = (
    "学生",
    "工程师",
    "老师",
    "医生",
    "人类",
    "助手",
    "朋友",
    "同事",
    "同学",
    "助理",
    "机器人",
    "程序员",
    "什么",
    "你们",
    "我们",
    "他们",
)


@dataclass(frozen=True, slots=True)
class _FaceObs:
    subject_id: str
    claim_id: str
    confidence: float
    mouth_activity: float | None


@dataclass(frozen=True, slots=True)
class _VoiceObs:
    subject_id: str
    claim_id: str
    confidence: float


@dataclass(frozen=True, slots=True)
class _ResolvedTarget:
    entity_id: str
    claim_ids: tuple[str, ...]
    confidence: float


def _unit_threshold(value: float, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValidationError(f"{label} must be within [0.0, 1.0]")
    return float(value)


def _positive_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError(f"{label} must be an integer >= 1")
    return int(value)


def _non_neg_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{label} must be an integer >= 0")
    return int(value)


def _optional_unit_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return max(0.0, min(1.0, num))


def _claim_matches_span(
    claim: ClaimView,
    span_id: str,
    span_blobs: frozenset[str],
    mono_window_ns: tuple[int, int],
) -> bool:
    for ref in claim.evidence_refs:
        if ref == span_id or ref == f"span:{span_id}" or ref.startswith(f"{span_id}:"):
            return True
    if span_blobs and any(ref in span_blobs for ref in claim.evidence_refs):
        mono_start, mono_end = mono_window_ns
        if claim.valid_from_ns <= mono_end and (
            claim.valid_until_ns is None or claim.valid_until_ns >= mono_start
        ):
            return True
    return False


def _claim_in_window(claim: ClaimView, win_start: int, win_end: int) -> bool:
    if claim.valid_from_ns > win_end:
        return False
    return claim.valid_until_ns is None or claim.valid_until_ns >= win_start


def _collect_container_mouth(
    container: Mapping[str, object],
    by_entity: dict[str, float],
    scalar_mouth: float | None,
) -> float | None:
    raw_mouth = container.get("mouth_activity")
    if isinstance(raw_mouth, Mapping):
        for key, val in raw_mouth.items():
            if isinstance(key, str) and key.strip():
                parsed = _optional_unit_float(val)
                if parsed is not None:
                    eid = key.strip()
                    by_entity[eid] = max(by_entity.get(eid, 0.0), parsed)
    else:
        parsed_scalar = _optional_unit_float(raw_mouth)
        if parsed_scalar is not None:
            scalar_mouth = (
                parsed_scalar if scalar_mouth is None else max(scalar_mouth, parsed_scalar)
            )
    for list_key in ("detections", "faces", "regions"):
        items = container.get(list_key)
        if not isinstance(items, Sequence) or isinstance(items, str | bytes | bytearray):
            continue
        for item in items:
            if isinstance(item, Mapping):
                _record_entity_mouth(item, by_entity)
    _record_entity_mouth(container, by_entity)
    return scalar_mouth


def _record_entity_mouth(item: Mapping[str, object], by_entity: dict[str, float]) -> None:
    raw_eid = item.get("entity_id", item.get("face_label"))
    parsed = _optional_unit_float(item.get("mouth_activity"))
    if isinstance(raw_eid, str) and raw_eid.strip() and parsed is not None:
        eid = raw_eid.strip()
        by_entity[eid] = max(by_entity.get(eid, 0.0), parsed)


def _extract_rollup_mouth_map(plugin_input: PluginInput) -> tuple[dict[str, float], float | None]:
    by_entity: dict[str, float] = {}
    scalar_mouth: float | None = None
    for sl in plugin_input.channel_slices.values():
        if not isinstance(sl.rollup, Mapping):
            continue
        summary = sl.rollup.get("summary")
        containers = (summary, sl.rollup) if isinstance(summary, Mapping) else (sl.rollup,)
        for container in containers:
            scalar_mouth = _collect_container_mouth(container, by_entity, scalar_mouth)
    return by_entity, scalar_mouth


def _extract_claim_mouth(
    claim: ClaimView,
    rollup_by_entity: Mapping[str, float],
) -> float | None:
    if isinstance(claim.object_value, Mapping):
        direct = _optional_unit_float(claim.object_value.get("mouth_activity"))
        if direct is not None:
            return direct
        raw_eid = claim.object_value.get("entity_id")
        if isinstance(raw_eid, str) and raw_eid.strip() in rollup_by_entity:
            return rollup_by_entity[raw_eid.strip()]
    return rollup_by_entity.get(claim.subject_id)


def _merge_face_obs(existing: _FaceObs | None, incoming: _FaceObs) -> _FaceObs:
    if existing is None:
        return incoming
    if incoming.mouth_activity is not None and existing.mouth_activity is not None:
        if incoming.mouth_activity > existing.mouth_activity:
            return incoming
        if incoming.mouth_activity < existing.mouth_activity:
            return existing
    elif incoming.mouth_activity is not None and existing.mouth_activity is None:
        return incoming
    elif existing.mouth_activity is not None and incoming.mouth_activity is None:
        return existing
    return incoming if incoming.confidence > existing.confidence else existing


def _extract_target_id(object_value: object) -> str | None:
    if not isinstance(object_value, Mapping):
        return None
    raw = object_value.get("target")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _is_contradicting_same_as(claim: ClaimView, face_id: str, voice_id: str) -> bool:
    if claim.status != "active" or claim.predicate != "same_as":
        return False
    target = _extract_target_id(claim.object_value)
    if target is None:
        return False
    return (
        (target == voice_id and claim.subject_id != face_id)
        or (claim.subject_id == face_id and target != voice_id)
        or (claim.subject_id == voice_id and target != face_id)
        or (target == face_id and claim.subject_id != voice_id)
    )


def _sa_signature(sa: ClaimView) -> tuple[str, set[str], str | None, set[str]]:
    sa_target = _extract_target_id(sa.object_value)
    entities = {sa.subject_id}
    if sa_target is not None:
        entities.add(sa_target)
    sa_span = _claim_span_ref(sa)
    non_span_refs = {
        ref
        for ref in sa.evidence_refs
        if ref != sa_span
        and not ref.startswith("span:")
        and not (sa_span is not None and ref.startswith(f"{sa_span}:"))
    }
    return sa.claim_id, entities, sa_span, non_span_refs


def _label_derived_from_sa(
    claim: ClaimView, signatures: Sequence[tuple[str, set[str], str | None, set[str]]]
) -> bool:
    role = (
        claim.object_value.get("discourse_role")
        if isinstance(claim.object_value, Mapping)
        else None
    )
    label_refs = set(claim.evidence_refs)
    label_span = _claim_span_ref(claim)
    for sa_id, entities, sa_span, non_span_refs in signatures:
        if sa_id in label_refs:
            return True
        if claim.subject_id in entities and role != "direct_address":
            same_span = sa_span is not None and label_span == sa_span
            shared_obs = bool(non_span_refs) and len(label_refs & non_span_refs) >= 2
            if same_span or shared_obs:
                return True
    return False


def _find_superseded_same_as(
    existing_claims: Sequence[ClaimView], face_id: str, voice_id: str
) -> tuple[str, ...]:
    superseded_sa = [c for c in existing_claims if _is_contradicting_same_as(c, face_id, voice_id)]
    if not superseded_sa:
        return ()
    superseded_ids = [c.claim_id for c in superseded_sa]
    signatures = [_sa_signature(sa) for sa in superseded_sa]
    for claim in existing_claims:
        if claim.status != "active":
            continue
        if claim.kind != "entity_label" and claim.predicate not in _LABEL_PREDICATES:
            continue
        if _label_derived_from_sa(claim, signatures):
            superseded_ids.append(claim.claim_id)
    return tuple(dict.fromkeys(superseded_ids))


def _candidate_span_ref(claim: ClaimView) -> str:
    if isinstance(claim.object_value, Mapping):
        raw_span = claim.object_value.get("span_id")
        if isinstance(raw_span, str) and raw_span.strip():
            return raw_span.strip()
    ref = _claim_span_ref(claim)
    if ref is not None:
        return ref
    for ev in claim.evidence_refs:
        if not ev.startswith("clm_"):
            return ev
    return claim.evidence_refs[0] if claim.evidence_refs else claim.claim_id


def _find_candidate_accumulation(
    existing_claims: Sequence[ClaimView],
    face_id: str,
    voice_id: str,
    *,
    current_span_id: str | None = None,
) -> tuple[tuple[str, ...], int, bool]:
    distinct_spans: set[str] = set()
    matching_ids: list[str] = []
    has_conflict = False
    for claim in existing_claims:
        if claim.status != "active" or claim.predicate != "candidate_same_as":
            continue
        target = _extract_target_id(claim.object_value)
        if target is None:
            continue
        if (claim.subject_id == face_id and target == voice_id) or (
            claim.subject_id == voice_id and target == face_id
        ):
            reason = (
                claim.object_value.get("reason")
                if isinstance(claim.object_value, Mapping)
                else None
            )
            if reason != "missing_mouth_telemetry":
                continue
            span_ref = _candidate_span_ref(claim)
            if current_span_id is not None and span_ref == current_span_id:
                continue
            distinct_spans.add(span_ref)
            matching_ids.append(claim.claim_id)
        elif claim.subject_id in {face_id, voice_id} or target in {face_id, voice_id}:
            has_conflict = True
    return tuple(dict.fromkeys(matching_ids)), len(distinct_spans), has_conflict


def _extract_transcript_text(claim: ClaimView) -> str | None:
    if isinstance(claim.object_value, Mapping):
        raw = claim.object_value.get("text")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    elif isinstance(claim.object_value, str) and claim.object_value.strip():
        return claim.object_value.strip()
    return None


def _is_non_name_token(clean: str) -> bool:
    if not clean:
        return True
    if clean in _ZH_NON_NAME_STOPWORDS:
        return True
    if any(sub in clean for sub in _ZH_NON_NAME_ROLE_SUBSTRINGS):
        return True
    if clean.casefold() in _EN_NON_NAME_STOPWORDS:
        return True
    tokens = clean.split()
    return any(tok.casefold() in _EN_NON_NAME_STOPWORDS for tok in tokens)


def _in_reported_speech(text: str, match_start: int) -> bool:
    clause_start = 0
    for boundary in _SENTENCE_BOUNDARY_RE.finditer(text, 0, match_start):
        clause_start = boundary.end()
    clause_prefix = text[clause_start:match_start]
    return bool(
        _REPORTED_SPEECH_EN_RE.search(clause_prefix) or _REPORTED_SPEECH_ZH_RE.search(clause_prefix)
    )


def _extract_discourse_names(text: str) -> list[tuple[str, str]]:
    unquoted = _QUOTED_SPEECH_RE.sub(" ", text)
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(name: str, role: str, match_start: int) -> None:
        clean = name.strip()
        if _is_non_name_token(clean):
            return
        if _in_reported_speech(unquoted, match_start):
            return
        key = (clean, role)
        if key not in seen:
            seen.add(key)
            found.append(key)

    for pattern in (_SELF_INTRO_EN_IM_RE, _SELF_INTRO_EN_MYNAME_RE, _SELF_INTRO_ZH_RE):
        for match in pattern.finditer(unquoted):
            add(match.group(1), "self_intro", match.start())
    for pattern in (_DIRECT_ADDR_EN_RE, _DIRECT_ADDR_ZH_RE):
        for match in pattern.finditer(unquoted):
            add(match.group(1), "direct_address", match.start())
    return found


def _claim_span_ref(claim: ClaimView) -> str | None:
    if isinstance(claim.object_value, Mapping):
        raw_span = claim.object_value.get("span_id")
        if isinstance(raw_span, str) and raw_span.strip():
            return raw_span.strip()
    for ref in claim.evidence_refs:
        if ref.startswith("span:"):
            return ref.removeprefix("span:")
        if ":" in ref:
            return ref.split(":", 1)[0]
    for ref in claim.evidence_refs:
        if ref.startswith("span"):
            return ref
    return None


def _collect_observations_in_window(
    existing_claims: Sequence[ClaimView],
    win_start: int,
    win_end: int,
    *,
    rollup_mouth_by_entity: Mapping[str, float],
    target_span_id: str | None = None,
) -> tuple[list[_FaceObs], list[_VoiceObs]]:
    faces_by_subj: dict[str, _FaceObs] = {}
    voices_by_subj: dict[str, _VoiceObs] = {}
    for claim in existing_claims:
        if claim.status != "active":
            continue
        matches_span = target_span_id is not None and _claim_span_ref(claim) == target_span_id
        if not matches_span and not _claim_in_window(claim, win_start, win_end):
            continue
        if claim.predicate in _FACE_PREDICATES:
            obs = _FaceObs(
                subject_id=claim.subject_id,
                claim_id=claim.claim_id,
                confidence=claim.confidence,
                mouth_activity=_extract_claim_mouth(claim, rollup_mouth_by_entity),
            )
            faces_by_subj[claim.subject_id] = _merge_face_obs(
                faces_by_subj.get(claim.subject_id), obs
            )
        elif claim.predicate in _VOICE_PREDICATES:
            v_obs = _VoiceObs(
                subject_id=claim.subject_id,
                claim_id=claim.claim_id,
                confidence=claim.confidence,
            )
            prev_v = voices_by_subj.get(claim.subject_id)
            if prev_v is None or v_obs.confidence > prev_v.confidence:
                voices_by_subj[claim.subject_id] = v_obs
    faces = list(faces_by_subj.values())
    voices = sorted(voices_by_subj.values(), key=lambda v: (-v.confidence, v.subject_id))
    return faces, voices


def _active_same_as_map(
    existing_claims: Sequence[ClaimView],
) -> dict[str, tuple[str, tuple[str, ...]]]:
    grouped: dict[str, tuple[str, list[str]]] = {}
    for claim in existing_claims:
        if claim.status != "active" or claim.predicate != "same_as":
            continue
        target = _extract_target_id(claim.object_value)
        if target is None:
            continue
        if target not in grouped:
            grouped[target] = (claim.subject_id, [claim.claim_id])
        elif grouped[target][0] == claim.subject_id:
            grouped[target][1].append(claim.claim_id)
    return {
        voice_id: (face_id, tuple(dict.fromkeys(claim_ids)))
        for voice_id, (face_id, claim_ids) in grouped.items()
    }


def _label_already_present(
    existing_claims: Sequence[ClaimView],
    subject_id: str,
    name: str,
    role: str,
    transcript_claim_id: str,
) -> bool:
    for claim in existing_claims:
        if claim.status != "active":
            continue
        if claim.kind != "entity_label" and claim.predicate not in _LABEL_PREDICATES:
            continue
        if claim.subject_id != subject_id:
            continue
        if transcript_claim_id not in claim.evidence_refs:
            continue
        if (
            isinstance(claim.object_value, Mapping)
            and claim.object_value.get("name") == name
            and claim.object_value.get("discourse_role", role) == role
        ):
            return True
    return False


class CrossModalIdentityPlugin:
    """Evidence-gated cross-modal face <-> voice <-> name identity linker over OmniPluginABI.

    Consumes active atomic ``face_observed`` and ``voice_observed`` claims for the
    current span and emits ``same_as`` merges only when visual mouth activity,
    multi-face disambiguation margins, or accumulated unambiguous co-occurrence
    satisfy strict evidence gates, otherwise emitting non-merging ``candidate_same_as``
    links. Also binds discourse-gated self-introductions and direct addresses from
    ``speech_transcript`` claims within ``delayed_name_window_ns`` into
    ``entity_label`` claims.
    """

    def __init__(
        self,
        *,
        active_speaker_min_mouth: float = 0.70,
        active_speaker_min_margin: float = 0.35,
        off_screen_max_mouth: float = 0.30,
        min_candidate_hits: int = 2,
        delayed_name_window_ns: int = 30_000_000_000,
        require_mouth_for_single_face: bool = True,
        version: str = "1.0.0",
        isolation: IsolationMode = "inline",
        timeout_ms: int = 300,
        max_concurrency: int = 2,
        cost_units: float = 0.2,
        max_standby: int = 0,
    ) -> None:
        self._active_speaker_min_mouth = _unit_threshold(
            active_speaker_min_mouth, "active_speaker_min_mouth"
        )
        self._active_speaker_min_margin = _unit_threshold(
            active_speaker_min_margin, "active_speaker_min_margin"
        )
        self._off_screen_max_mouth = _unit_threshold(off_screen_max_mouth, "off_screen_max_mouth")
        self._min_candidate_hits = _positive_int(min_candidate_hits, "min_candidate_hits")
        self._delayed_name_window_ns = _non_neg_int(
            delayed_name_window_ns, "delayed_name_window_ns"
        )
        self._require_mouth_for_single_face = bool(require_mouth_for_single_face)
        self._manifest = PluginManifest(
            plugin_id="sensemem.builtin.identity_linker",
            version=version,
            capabilities=frozenset({"identity.cross_modal"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=_DEFAULT_TIERS,
            isolation=isolation,
            timeout_ms=timeout_ms,
            max_concurrency=max_concurrency,
            cost_units=cost_units,
            max_standby=max_standby,
            depends_on_capabilities=frozenset(
                {"identity.face", "identity.voiceprint", "perception.asr"}
            ),
            produces_predicates=frozenset({"same_as", "candidate_same_as", "label"}),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    def _collect_span_observations(
        self,
        plugin_input: PluginInput,
        rollup_mouth_by_entity: Mapping[str, float],
        scalar_mouth: float | None,
    ) -> tuple[list[_FaceObs], list[_VoiceObs]]:
        span_blobs = frozenset(
            bid for sl in plugin_input.channel_slices.values() for bid in sl.blob_ids
        )
        faces_by_subj: dict[str, _FaceObs] = {}
        voices_by_subj: dict[str, _VoiceObs] = {}
        for claim in plugin_input.existing_claims:
            if claim.status != "active":
                continue
            if not _claim_matches_span(
                claim, plugin_input.span_id, span_blobs, plugin_input.mono_window_ns
            ):
                continue
            if claim.predicate in _FACE_PREDICATES:
                obs = _FaceObs(
                    subject_id=claim.subject_id,
                    claim_id=claim.claim_id,
                    confidence=claim.confidence,
                    mouth_activity=_extract_claim_mouth(claim, rollup_mouth_by_entity),
                )
                faces_by_subj[claim.subject_id] = _merge_face_obs(
                    faces_by_subj.get(claim.subject_id), obs
                )
            elif claim.predicate in _VOICE_PREDICATES:
                v_obs = _VoiceObs(
                    subject_id=claim.subject_id,
                    claim_id=claim.claim_id,
                    confidence=claim.confidence,
                )
                prev_v = voices_by_subj.get(claim.subject_id)
                if prev_v is None or v_obs.confidence > prev_v.confidence:
                    voices_by_subj[claim.subject_id] = v_obs
        faces = list(faces_by_subj.values())
        if len(faces) == 1 and faces[0].mouth_activity is None and scalar_mouth is not None:
            faces[0] = _FaceObs(
                subject_id=faces[0].subject_id,
                claim_id=faces[0].claim_id,
                confidence=faces[0].confidence,
                mouth_activity=scalar_mouth,
            )
        voices = sorted(voices_by_subj.values(), key=lambda v: (-v.confidence, v.subject_id))
        return faces, voices

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        del tier
        rollup_mouth_by_entity, scalar_mouth = _extract_rollup_mouth_map(plugin_input)
        faces, voices = self._collect_span_observations(
            plugin_input, rollup_mouth_by_entity, scalar_mouth
        )
        mono_start, mono_end = plugin_input.mono_window_ns

        linking_claims: list[ClaimDraft] = []
        new_same_as: dict[str, tuple[str, tuple[str, ...]]] = {}
        if faces and voices:
            if len(voices) > 1:
                linking_claims.extend(
                    self._emit_multi_voice_candidates(
                        plugin_input.span_id, faces, voices, mono_start, mono_end
                    )
                )
            elif len(faces) == 1:
                linking_claims.extend(
                    self._link_single_face(
                        plugin_input.span_id,
                        faces[0],
                        voices[0],
                        mono_start,
                        mono_end,
                        plugin_input.existing_claims,
                        new_same_as,
                    )
                )
            else:
                linking_claims.extend(
                    self._link_multi_face(
                        plugin_input.span_id,
                        faces,
                        voices[0],
                        mono_start,
                        mono_end,
                        plugin_input.existing_claims,
                        new_same_as,
                    )
                )

        name_claims = self._bind_discourse_names(
            plugin_input=plugin_input,
            span_faces=faces,
            span_voices=voices,
            new_same_as=new_same_as,
            linking_claims=linking_claims,
            rollup_mouth_by_entity=rollup_mouth_by_entity,
        )
        all_claims = (*linking_claims, *name_claims)
        if not all_claims:
            return PluginOutput()
        return PluginOutput(claims=all_claims)

    def close(self) -> None:
        return None

    def _same_as_claim(
        self,
        *,
        span_id: str,
        face: _FaceObs,
        voice: _VoiceObs,
        reason: str,
        confidence: float,
        mono_start: int,
        mono_end: int,
        existing_claims: Sequence[ClaimView],
        extra_obj: Mapping[str, object] | None = None,
        extra_claim_ids: tuple[str, ...] = (),
        new_same_as: dict[str, tuple[str, tuple[str, ...]]],
    ) -> ClaimDraft:
        refs = tuple(dict.fromkeys([span_id, face.claim_id, voice.claim_id, *extra_claim_ids]))
        deps = tuple(dict.fromkeys([face.claim_id, voice.claim_id, *extra_claim_ids]))
        obj: dict[str, object] = {
            "target": voice.subject_id,
            "reason": reason,
            "span_id": span_id,
        }
        if extra_obj is not None:
            obj.update(extra_obj)
        superseded = _find_superseded_same_as(existing_claims, face.subject_id, voice.subject_id)
        if superseded:
            obj["supersedes_claim_ids"] = list(superseded)
        new_same_as[voice.subject_id] = (face.subject_id, (face.claim_id, voice.claim_id))
        return ClaimDraft(
            kind="identity_binding",
            subject_id=face.subject_id,
            predicate="same_as",
            object_value=obj,
            confidence=confidence,
            evidence_refs=refs,
            valid_from_ns=mono_start,
            valid_until_ns=mono_end,
            depends_on=deps,
        )

    def _candidate_claim(
        self,
        *,
        span_id: str,
        face: _FaceObs,
        voice: _VoiceObs,
        reason: str,
        mono_start: int,
        mono_end: int,
        mouth_activity: float | None = None,
    ) -> ClaimDraft:
        obj: dict[str, object] = {
            "target": voice.subject_id,
            "reason": reason,
            "span_id": span_id,
        }
        if mouth_activity is not None:
            obj["mouth_activity"] = round(mouth_activity, 4)
        return ClaimDraft(
            kind="candidate_link",
            subject_id=face.subject_id,
            predicate="candidate_same_as",
            object_value=obj,
            confidence=round(min(face.confidence, voice.confidence) * 0.5, 4),
            evidence_refs=(span_id, face.claim_id, voice.claim_id),
            valid_from_ns=mono_start,
            valid_until_ns=mono_end,
            depends_on=(face.claim_id, voice.claim_id),
        )

    def _link_single_face(
        self,
        span_id: str,
        face: _FaceObs,
        voice: _VoiceObs,
        mono_start: int,
        mono_end: int,
        existing_claims: Sequence[ClaimView],
        new_same_as: dict[str, tuple[str, tuple[str, ...]]],
    ) -> tuple[ClaimDraft, ...]:
        if face.subject_id == voice.subject_id:
            return ()

        if face.mouth_activity is not None:
            if face.mouth_activity < self._off_screen_max_mouth:
                return (
                    self._candidate_claim(
                        span_id=span_id,
                        face=face,
                        voice=voice,
                        reason="off_screen_voice",
                        mono_start=mono_start,
                        mono_end=mono_end,
                        mouth_activity=face.mouth_activity,
                    ),
                )
            if face.mouth_activity >= self._active_speaker_min_mouth:
                return (
                    self._same_as_claim(
                        span_id=span_id,
                        face=face,
                        voice=voice,
                        reason="single_face_active_speaker",
                        confidence=round(min(face.confidence, voice.confidence), 4),
                        mono_start=mono_start,
                        mono_end=mono_end,
                        existing_claims=existing_claims,
                        extra_obj={"mouth_activity": round(face.mouth_activity, 4)},
                        new_same_as=new_same_as,
                    ),
                )
            return (
                self._candidate_claim(
                    span_id=span_id,
                    face=face,
                    voice=voice,
                    reason="weak_mouth_activity",
                    mono_start=mono_start,
                    mono_end=mono_end,
                    mouth_activity=face.mouth_activity,
                ),
            )

        # face.mouth_activity is None
        if not self._require_mouth_for_single_face:
            return (
                self._same_as_claim(
                    span_id=span_id,
                    face=face,
                    voice=voice,
                    reason="single_face_cooccurrence",
                    confidence=round(min(face.confidence, voice.confidence), 4),
                    mono_start=mono_start,
                    mono_end=mono_end,
                    existing_claims=existing_claims,
                    new_same_as=new_same_as,
                ),
            )

        prior_hits, prior_span_count, has_conflict = _find_candidate_accumulation(
            existing_claims, face.subject_id, voice.subject_id, current_span_id=span_id
        )
        if not has_conflict and prior_span_count >= self._min_candidate_hits - 1:
            return (
                self._same_as_claim(
                    span_id=span_id,
                    face=face,
                    voice=voice,
                    reason="accumulated_cooccurrence",
                    confidence=round(min(face.confidence, voice.confidence), 4),
                    mono_start=mono_start,
                    mono_end=mono_end,
                    existing_claims=existing_claims,
                    extra_obj={"candidate_hits": prior_span_count + 1},
                    extra_claim_ids=prior_hits,
                    new_same_as=new_same_as,
                ),
            )
        return (
            self._candidate_claim(
                span_id=span_id,
                face=face,
                voice=voice,
                reason="missing_mouth_telemetry",
                mono_start=mono_start,
                mono_end=mono_end,
            ),
        )

    def _link_multi_face(
        self,
        span_id: str,
        faces: Sequence[_FaceObs],
        voice: _VoiceObs,
        mono_start: int,
        mono_end: int,
        existing_claims: Sequence[ClaimView],
        new_same_as: dict[str, tuple[str, tuple[str, ...]]],
    ) -> tuple[ClaimDraft, ...]:
        ranked = sorted(
            faces,
            key=lambda f: (
                -(-1.0 if f.mouth_activity is None else f.mouth_activity),
                -f.confidence,
                f.subject_id,
            ),
        )
        top = ranked[0]
        second = ranked[1]
        all_known = all(f.mouth_activity is not None for f in ranked)
        if all_known and top.mouth_activity is not None and second.mouth_activity is not None:
            top_mouth = top.mouth_activity
            second_mouth = second.mouth_activity
            margin = top_mouth - second_mouth
            if (
                top_mouth >= self._active_speaker_min_mouth
                and margin >= self._active_speaker_min_margin
            ):
                if top.subject_id == voice.subject_id:
                    return ()
                return (
                    self._same_as_claim(
                        span_id=span_id,
                        face=top,
                        voice=voice,
                        reason="active_speaker",
                        confidence=round(min(top.confidence, voice.confidence, top_mouth), 4),
                        mono_start=mono_start,
                        mono_end=mono_end,
                        existing_claims=existing_claims,
                        extra_obj={
                            "mouth_activity": round(top_mouth, 4),
                            "margin": round(margin, 4),
                        },
                        new_same_as=new_same_as,
                    ),
                )

        reason = (
            "off_screen_voice"
            if (
                all_known
                and top.mouth_activity is not None
                and top.mouth_activity < self._off_screen_max_mouth
            )
            else "ambiguous_speaker"
        )
        drafts: list[ClaimDraft] = []
        for face in ranked:
            if face.subject_id == voice.subject_id:
                continue
            drafts.append(
                self._candidate_claim(
                    span_id=span_id,
                    face=face,
                    voice=voice,
                    reason=reason,
                    mono_start=mono_start,
                    mono_end=mono_end,
                    mouth_activity=face.mouth_activity,
                )
            )
        return tuple(drafts)

    def _emit_multi_voice_candidates(
        self,
        span_id: str,
        faces: Sequence[_FaceObs],
        voices: Sequence[_VoiceObs],
        mono_start: int,
        mono_end: int,
    ) -> tuple[ClaimDraft, ...]:
        ranked_faces = sorted(
            faces,
            key=lambda f: (
                -(0.0 if f.mouth_activity is None else f.mouth_activity),
                -f.confidence,
                f.subject_id,
            ),
        )
        top_voice = voices[0]
        drafts: list[ClaimDraft] = []
        for face in ranked_faces:
            if face.subject_id == top_voice.subject_id:
                continue
            mouth_val = 0.0 if face.mouth_activity is None else face.mouth_activity
            drafts.append(
                self._candidate_claim(
                    span_id=span_id,
                    face=face,
                    voice=top_voice,
                    reason="multiple_voices",
                    mono_start=mono_start,
                    mono_end=mono_end,
                    mouth_activity=mouth_val,
                )
            )
        return tuple(drafts)

    def _resolve_active_speaker(
        self,
        faces: Sequence[_FaceObs],
        voices: Sequence[_VoiceObs],
        same_as_existing: Mapping[str, tuple[str, tuple[str, ...]]],
        new_same_as: Mapping[str, tuple[str, tuple[str, ...]]],
    ) -> _ResolvedTarget | None:
        if len(voices) == 1:
            voice = voices[0]
            if voice.subject_id in new_same_as:
                face_id, pair_claims = new_same_as[voice.subject_id]
                face_conf = next(
                    (f.confidence for f in faces if f.subject_id == face_id), voice.confidence
                )
                return _ResolvedTarget(
                    entity_id=face_id,
                    claim_ids=pair_claims,
                    confidence=min(face_conf, voice.confidence),
                )
            if voice.subject_id in same_as_existing:
                face_id, sa_claim_ids = same_as_existing[voice.subject_id]
                matching_face = next((f for f in faces if f.subject_id == face_id), None)
                cids = (
                    (matching_face.claim_id, voice.claim_id, *sa_claim_ids)
                    if matching_face is not None
                    else (voice.claim_id, *sa_claim_ids)
                )
                conf = (
                    min(matching_face.confidence, voice.confidence)
                    if matching_face is not None
                    else voice.confidence
                )
                return _ResolvedTarget(entity_id=face_id, claim_ids=cids, confidence=conf)
            return _ResolvedTarget(
                entity_id=voice.subject_id,
                claim_ids=(voice.claim_id,),
                confidence=voice.confidence,
            )

        if len(voices) > 1:
            return None

        if len(faces) == 1:
            f = faces[0]
            if f.mouth_activity is not None and f.mouth_activity >= self._active_speaker_min_mouth:
                return _ResolvedTarget(
                    entity_id=f.subject_id,
                    claim_ids=(f.claim_id,),
                    confidence=f.confidence,
                )
            return None

        if len(faces) > 1:
            ranked = sorted(
                faces,
                key=lambda f: (
                    -(-1.0 if f.mouth_activity is None else f.mouth_activity),
                    -f.confidence,
                    f.subject_id,
                ),
            )
            if not all(f.mouth_activity is not None for f in ranked):
                return None
            top = ranked[0]
            second = ranked[1]
            assert top.mouth_activity is not None and second.mouth_activity is not None
            top_mouth = top.mouth_activity
            second_mouth = second.mouth_activity
            if (
                top_mouth >= self._active_speaker_min_mouth
                and (top_mouth - second_mouth) >= self._active_speaker_min_margin
            ):
                return _ResolvedTarget(
                    entity_id=top.subject_id,
                    claim_ids=(top.claim_id,),
                    confidence=top.confidence,
                )
        return None

    def _resolve_addressee(
        self,
        faces: Sequence[_FaceObs],
        speaker: _ResolvedTarget | None,
    ) -> _ResolvedTarget | None:
        speaker_id = speaker.entity_id if speaker is not None else None
        listeners = [
            f
            for f in faces
            if f.subject_id != speaker_id
            and (f.mouth_activity is None or f.mouth_activity < self._active_speaker_min_mouth)
        ]
        if len(listeners) == 1:
            listener = listeners[0]
            return _ResolvedTarget(
                entity_id=listener.subject_id,
                claim_ids=(listener.claim_id,),
                confidence=listener.confidence,
            )
        return None

    def _resolve_transcript_targets(
        self,
        claim: ClaimView,
        *,
        in_current_span: bool,
        span_speaker: _ResolvedTarget | None,
        span_addressee: _ResolvedTarget | None,
        window_speaker: _ResolvedTarget | None,
        window_addressee: _ResolvedTarget | None,
        existing_claims: Sequence[ClaimView],
        same_as_existing: Mapping[str, tuple[str, tuple[str, ...]]],
        new_same_as: Mapping[str, tuple[str, tuple[str, ...]]],
        superseded_entities: frozenset[str],
        superseded_spans: frozenset[str],
        superseded_tx_ids: frozenset[str],
        rollup_mouth_by_entity: Mapping[str, float],
    ) -> tuple[_ResolvedTarget | None, _ResolvedTarget | None]:
        if in_current_span:
            return (
                span_speaker if span_speaker is not None else window_speaker,
                span_addressee if span_addressee is not None else window_addressee,
            )
        tx_span = _claim_span_ref(claim)
        if claim.claim_id in superseded_tx_ids or (
            tx_span is not None and tx_span in superseded_spans
        ):
            return None, None
        tx_end = claim.valid_until_ns if claim.valid_until_ns is not None else claim.valid_from_ns
        tx_faces, tx_voices = _collect_observations_in_window(
            existing_claims,
            claim.valid_from_ns,
            tx_end,
            rollup_mouth_by_entity=rollup_mouth_by_entity,
            target_span_id=tx_span,
        )
        if any(f.subject_id in superseded_entities for f in tx_faces) or any(
            v.subject_id in superseded_entities for v in tx_voices
        ):
            return None, None

        tx_face_ids = {f.subject_id for f in tx_faces}
        has_prior_cluster = any(v.subject_id in same_as_existing for v in tx_voices)
        effective_new_same_as = new_same_as if (not tx_faces and not has_prior_cluster) else {}
        tx_speaker = self._resolve_active_speaker(
            tx_faces, tx_voices, same_as_existing, effective_new_same_as
        )
        if tx_speaker is not None and tx_speaker.entity_id in new_same_as:
            new_face_id = new_same_as[tx_speaker.entity_id][0]
            if tx_face_ids and new_face_id not in tx_face_ids:
                tx_speaker = None
        tx_addressee = self._resolve_addressee(tx_faces, tx_speaker)

        resolved_speaker = tx_speaker
        if resolved_speaker is None and window_speaker is not None:
            can_use_window = (not tx_faces or window_speaker.entity_id in tx_face_ids) and (
                window_speaker.entity_id not in superseded_entities
            )
            if can_use_window:
                resolved_speaker = window_speaker

        resolved_addressee = tx_addressee
        if resolved_addressee is None and window_addressee is not None:
            can_use_window_addr = (not tx_faces or window_addressee.entity_id in tx_face_ids) and (
                window_addressee.entity_id not in superseded_entities
            )
            if can_use_window_addr:
                resolved_addressee = window_addressee

        return resolved_speaker, resolved_addressee

    def _window_targets(
        self,
        *,
        plugin_input: PluginInput,
        span_faces: Sequence[_FaceObs],
        span_voices: Sequence[_VoiceObs],
        same_as_existing: Mapping[str, tuple[str, tuple[str, ...]]],
        new_same_as: Mapping[str, tuple[str, tuple[str, ...]]],
        rollup_mouth_by_entity: Mapping[str, float],
        window_start: int,
        mono_end: int,
    ) -> tuple[_ResolvedTarget | None, _ResolvedTarget | None]:
        window_faces, window_voices = _collect_observations_in_window(
            plugin_input.existing_claims,
            window_start,
            mono_end,
            rollup_mouth_by_entity=rollup_mouth_by_entity,
        )
        merged_faces_map: dict[str, _FaceObs] = {f.subject_id: f for f in window_faces}
        for f in span_faces:
            merged_faces_map[f.subject_id] = _merge_face_obs(merged_faces_map.get(f.subject_id), f)
        merged_voices_map: dict[str, _VoiceObs] = {v.subject_id: v for v in window_voices}
        for v in span_voices:
            prev_v = merged_voices_map.get(v.subject_id)
            if prev_v is None or v.confidence > prev_v.confidence:
                merged_voices_map[v.subject_id] = v
        merged_faces = list(merged_faces_map.values())
        merged_voices = sorted(
            merged_voices_map.values(), key=lambda v: (-v.confidence, v.subject_id)
        )
        window_speaker = self._resolve_active_speaker(
            merged_faces, merged_voices, same_as_existing, new_same_as
        )
        return window_speaker, self._resolve_addressee(merged_faces, window_speaker)

    @staticmethod
    def _superseded_ids_from_drafts(linking_claims: Sequence[ClaimDraft]) -> set[str]:
        superseded_ids: set[str] = set()
        for draft in linking_claims:
            if not isinstance(draft.object_value, Mapping):
                continue
            raw_sup = draft.object_value.get("supersedes_claim_ids")
            if isinstance(raw_sup, Sequence) and not isinstance(raw_sup, str | bytes | bytearray):
                superseded_ids.update(cid for cid in raw_sup if isinstance(cid, str))
        return superseded_ids

    @classmethod
    def _collect_superseded_context(
        cls,
        existing_claims: Sequence[ClaimView],
        linking_claims: Sequence[ClaimDraft],
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
        superseded_ids = cls._superseded_ids_from_drafts(linking_claims)
        if not superseded_ids:
            return frozenset(), frozenset(), frozenset(), frozenset()
        tx_ids = {
            c.claim_id
            for c in existing_claims
            if c.status == "active" and c.predicate in _TRANSCRIPT_PREDICATES
        }
        superseded_entities: set[str] = set()
        superseded_spans: set[str] = set()
        superseded_tx_ids: set[str] = set()
        for claim in existing_claims:
            if claim.claim_id not in superseded_ids:
                continue
            superseded_entities.add(claim.subject_id)
            if (target := _extract_target_id(claim.object_value)) is not None:
                superseded_entities.add(target)
            if (sp := _claim_span_ref(claim)) is not None:
                superseded_spans.add(sp)
            superseded_tx_ids.update(ref for ref in claim.evidence_refs if ref in tx_ids)
        return (
            frozenset(superseded_ids),
            frozenset(superseded_entities),
            frozenset(superseded_spans),
            frozenset(superseded_tx_ids),
        )

    def _bind_discourse_names(
        self,
        *,
        plugin_input: PluginInput,
        span_faces: Sequence[_FaceObs],
        span_voices: Sequence[_VoiceObs],
        new_same_as: Mapping[str, tuple[str, tuple[str, ...]]],
        linking_claims: Sequence[ClaimDraft],
        rollup_mouth_by_entity: Mapping[str, float],
    ) -> list[ClaimDraft]:
        mono_start, mono_end = plugin_input.mono_window_ns
        window_start = max(0, mono_start - self._delayed_name_window_ns)
        span_blobs = frozenset(
            bid for sl in plugin_input.channel_slices.values() for bid in sl.blob_ids
        )
        superseded_ids, superseded_entities, superseded_spans, superseded_tx_ids = (
            self._collect_superseded_context(plugin_input.existing_claims, linking_claims)
        )
        same_as_existing = _active_same_as_map(
            [c for c in plugin_input.existing_claims if c.claim_id not in superseded_ids]
        )
        span_speaker = self._resolve_active_speaker(
            span_faces, span_voices, same_as_existing, new_same_as
        )
        span_addressee = self._resolve_addressee(span_faces, span_speaker)
        window_speaker, window_addressee = self._window_targets(
            plugin_input=plugin_input,
            span_faces=span_faces,
            span_voices=span_voices,
            same_as_existing=same_as_existing,
            new_same_as=new_same_as,
            rollup_mouth_by_entity=rollup_mouth_by_entity,
            window_start=window_start,
            mono_end=mono_end,
        )

        drafts: list[ClaimDraft] = []
        emitted_keys: set[tuple[str, str, str, str]] = set()
        for claim in plugin_input.existing_claims:
            if claim.status != "active" or claim.predicate not in _TRANSCRIPT_PREDICATES:
                continue
            in_current_span = _claim_matches_span(
                claim, plugin_input.span_id, span_blobs, plugin_input.mono_window_ns
            )
            if not in_current_span and not (window_start <= claim.valid_from_ns <= mono_end):
                continue
            text = _extract_transcript_text(claim)
            names = _extract_discourse_names(text) if text is not None else []
            if not names:
                continue
            tx_speaker, tx_addressee = self._resolve_transcript_targets(
                claim,
                in_current_span=in_current_span,
                span_speaker=span_speaker,
                span_addressee=span_addressee,
                window_speaker=window_speaker,
                window_addressee=window_addressee,
                existing_claims=plugin_input.existing_claims,
                same_as_existing=same_as_existing,
                new_same_as=new_same_as,
                superseded_entities=superseded_entities,
                superseded_spans=superseded_spans,
                superseded_tx_ids=superseded_tx_ids,
                rollup_mouth_by_entity=rollup_mouth_by_entity,
            )
            for name, role in names:
                target = tx_speaker if role == "self_intro" else tx_addressee
                if target is None:
                    continue
                dedup_key = (target.entity_id, name, role, claim.claim_id)
                if dedup_key in emitted_keys or _label_already_present(
                    plugin_input.existing_claims, target.entity_id, name, role, claim.claim_id
                ):
                    continue
                emitted_keys.add(dedup_key)
                refs = tuple(
                    dict.fromkeys([plugin_input.span_id, claim.claim_id, *target.claim_ids])
                )
                deps = tuple(dict.fromkeys([claim.claim_id, *target.claim_ids]))
                drafts.append(
                    ClaimDraft(
                        kind="entity_label",
                        subject_id=target.entity_id,
                        predicate="label",
                        object_value={
                            "name": name,
                            "discourse_role": role,
                            "span_id": plugin_input.span_id,
                        },
                        confidence=round(min(claim.confidence, target.confidence), 4),
                        evidence_refs=refs,
                        valid_from_ns=mono_start,
                        valid_until_ns=mono_end,
                        depends_on=deps,
                    )
                )
        return drafts


__all__ = ["CrossModalIdentityPlugin"]
