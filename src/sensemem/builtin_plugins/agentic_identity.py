"""Zero-enrollment probabilistic AgenticIdentityPlugin (`Face + Voiceprint + DoA` factor graph).

Replaces brittle pre-registration and static regex heuristics with model-driven async tool calls:
  - `identity_probe`: lazily fuses open-set face, voice, and DoA cues via log-odds factor graph.
  - `identity_bind`: commits provenanced zero-enrollment name/relation bindings into ClaimGraph.
  - `identity_correct`: reversibly rolls back wrong bindings via BFS counter-evidence.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sensemem.builtin_plugins.doa import DoASourceEstimate
from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    AgentToolContext,
    ClaimDraft,
    ClaimView,
    PluginManifest,
    ToolSpec,
)

AGENTIC_IDENTITY_PLUGIN_ID = "sensemem.builtin.agentic_identity"


def angular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Shortest signed-free angular distance in [0, 180] degrees."""
    return abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0)


@dataclass(frozen=True, slots=True)
class FaceObservationCue:
    """Open-set or gallery face detection cue for factor-graph fusion."""

    cluster_id: str
    similarity: float
    quality: float = 1.0
    visual_azimuth_deg: float | None = None
    mouth_activity: float | None = None


@dataclass(frozen=True, slots=True)
class VoiceObservationCue:
    """Open-set or gallery voiceprint cue for factor-graph fusion."""

    cluster_id: str
    similarity: float
    snr_weight: float = 1.0


@dataclass(frozen=True, slots=True)
class FusedIdentityHypothesis:
    """Result of log-odds factor-graph fusion for one observed speaker/person."""

    entity_id: str
    face_cluster_id: str | None
    voice_cluster_id: str | None
    azimuth_deg: float | None
    in_fov: bool
    display_name: str | None
    log_odds: float
    posterior: float
    status: str  # "confirmed" | "off_screen_voice" | "candidate" | "unknown"

    def to_dict(self) -> dict[str, object]:
        return {
            "entity_id": self.entity_id,
            "face_cluster_id": self.face_cluster_id,
            "voice_cluster_id": self.voice_cluster_id,
            "azimuth_deg": None if self.azimuth_deg is None else round(self.azimuth_deg, 1),
            "in_fov": self.in_fov,
            "display_name": self.display_name,
            "log_odds": round(self.log_odds, 3),
            "posterior": round(self.posterior, 3),
            "status": self.status,
        }


def _sigmoid(x: float) -> float:
    if x >= 20.0:
        return 1.0
    if x <= -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _best_face_for_doa(
    src: DoASourceEstimate,
    faces: Sequence[FaceObservationCue],
    primary_voice: VoiceObservationCue | None,
    doa_kappa: float,
) -> tuple[FaceObservationCue | None, float]:
    best_face: FaceObservationCue | None = None
    best_log_odds = -1e9
    for face in faces:
        l_face = 1.6 * face.similarity * max(0.2, face.quality)
        l_voice = (
            1.4 * primary_voice.similarity * max(0.2, primary_voice.snr_weight)
            if primary_voice is not None
            else 0.0
        )
        l_doa = 0.0
        if face.visual_azimuth_deg is not None:
            diff_rad = math.radians(angular_diff_deg(src.azimuth_deg, face.visual_azimuth_deg))
            l_doa = doa_kappa * src.confidence * math.cos(diff_rad)
        l_mouth = (face.mouth_activity - 0.5) * 1.4 if face.mouth_activity is not None else 0.0
        total_l = l_face + l_voice + l_doa + l_mouth - 1.2
        if total_l > best_log_odds:
            best_log_odds = total_l
            best_face = face
    return best_face, best_log_odds


def _match_doa_source(
    src: DoASourceEstimate,
    faces: Sequence[FaceObservationCue],
    primary_voice: VoiceObservationCue | None,
    labels: Mapping[str, str],
    doa_kappa: float,
    off_screen_penalty: float,
) -> tuple[FusedIdentityHypothesis, str | None]:
    best_face, best_log_odds = (
        _best_face_for_doa(src, faces, primary_voice, doa_kappa)
        if src.in_fov and faces
        else (None, -1e9)
    )
    if not src.in_fov or best_face is None or best_log_odds < 0.0:
        voice_id = (
            primary_voice.cluster_id
            if primary_voice is not None
            else f"doa_{round(src.azimuth_deg)}"
        )
        l_off = (
            (1.5 * primary_voice.similarity * primary_voice.snr_weight)
            + (1.2 * src.confidence)
            - (off_screen_penalty * 0.25)
            if primary_voice is not None
            else src.confidence - 0.2
        )
        return (
            FusedIdentityHypothesis(
                entity_id=voice_id,
                face_cluster_id=None,
                voice_cluster_id=primary_voice.cluster_id if primary_voice else None,
                azimuth_deg=src.azimuth_deg,
                in_fov=src.in_fov,
                display_name=labels.get(voice_id),
                log_odds=l_off,
                posterior=_sigmoid(l_off),
                status="off_screen_voice" if not src.in_fov else "unknown",
            ),
            None,
        )
    eid = best_face.cluster_id
    name = labels.get(eid) or (
        labels.get(primary_voice.cluster_id) if primary_voice is not None else None
    )
    post = _sigmoid(best_log_odds)
    return (
        FusedIdentityHypothesis(
            entity_id=eid,
            face_cluster_id=best_face.cluster_id,
            voice_cluster_id=primary_voice.cluster_id if primary_voice is not None else None,
            azimuth_deg=src.azimuth_deg,
            in_fov=True,
            display_name=name,
            log_odds=best_log_odds,
            posterior=post,
            status="confirmed" if post >= 0.72 else "candidate",
        ),
        best_face.cluster_id,
    )


def _assign_doa_to_faces(
    doa_voice_pairs: Sequence[tuple[DoASourceEstimate, VoiceObservationCue | None]],
    faces: Sequence[FaceObservationCue],
    doa_kappa: float,
) -> dict[int, tuple[FaceObservationCue, float]]:
    candidate_edges: list[tuple[float, int, FaceObservationCue]] = []
    for d_idx, (src, assigned_voice) in enumerate(doa_voice_pairs):
        if not src.in_fov or not faces:
            continue
        for face in faces:
            _, score = _best_face_for_doa(src, (face,), assigned_voice, doa_kappa)
            if score >= 0.0:
                candidate_edges.append((score, d_idx, face))
    candidate_edges.sort(key=lambda item: (-item[0], item[1], item[2].cluster_id))
    assigned: dict[int, tuple[FaceObservationCue, float]] = {}
    used_faces: set[str] = set()
    for score, d_idx, face in candidate_edges:
        if d_idx in assigned or face.cluster_id in used_faces:
            continue
        assigned[d_idx] = (face, score)
        used_faces.add(face.cluster_id)
    return assigned


def _build_doa_hypothesis(
    src: DoASourceEstimate,
    assigned_voice: VoiceObservationCue | None,
    face_hit: tuple[FaceObservationCue, float] | None,
    labels: Mapping[str, str],
    off_screen_penalty: float,
) -> FusedIdentityHypothesis:
    if face_hit is not None:
        best_face, best_log_odds = face_hit
        eid = best_face.cluster_id
        name = labels.get(eid) or (
            labels.get(assigned_voice.cluster_id) if assigned_voice is not None else None
        )
        post = _sigmoid(best_log_odds)
        return FusedIdentityHypothesis(
            entity_id=eid,
            face_cluster_id=best_face.cluster_id,
            voice_cluster_id=assigned_voice.cluster_id if assigned_voice is not None else None,
            azimuth_deg=src.azimuth_deg,
            in_fov=True,
            display_name=name,
            log_odds=best_log_odds,
            posterior=post,
            status="confirmed" if post >= 0.72 else "candidate",
        )
    voice_id = (
        assigned_voice.cluster_id if assigned_voice is not None else f"doa_{round(src.azimuth_deg)}"
    )
    l_off = (
        (1.5 * assigned_voice.similarity * assigned_voice.snr_weight)
        + (1.2 * src.confidence)
        - (off_screen_penalty * 0.25)
        if assigned_voice is not None
        else src.confidence - 0.2
    )
    return FusedIdentityHypothesis(
        entity_id=voice_id,
        face_cluster_id=None,
        voice_cluster_id=assigned_voice.cluster_id if assigned_voice is not None else None,
        azimuth_deg=src.azimuth_deg,
        in_fov=src.in_fov,
        display_name=labels.get(voice_id),
        log_odds=l_off,
        posterior=_sigmoid(l_off),
        status="off_screen_voice" if not src.in_fov else "unknown",
    )


def fuse_identity_factors(
    *,
    faces: Sequence[FaceObservationCue],
    voices: Sequence[VoiceObservationCue],
    doa_sources: Sequence[DoASourceEstimate],
    names_by_entity: Mapping[str, str] | None = None,
    doa_kappa: float = 2.6,
    off_screen_penalty: float = 3.0,
) -> tuple[FusedIdentityHypothesis, ...]:
    """Fuse multi-speaker face, voice, and DoA cues via 1-to-1 bipartite log-odds matching."""
    labels = {} if names_by_entity is None else names_by_entity
    hypotheses: list[FusedIdentityHypothesis] = []
    matched_faces: set[str] = set()
    matched_voices: set[str] = set()

    if doa_sources:
        doa_voice_pairs: list[tuple[DoASourceEstimate, VoiceObservationCue | None]] = []
        for idx, src in enumerate(doa_sources):
            chosen_v = voices[idx] if idx < len(voices) else None
            if chosen_v is not None:
                matched_voices.add(chosen_v.cluster_id)
            doa_voice_pairs.append((src, chosen_v))
        assigned_faces = _assign_doa_to_faces(doa_voice_pairs, faces, doa_kappa)
        matched_faces.update(face.cluster_id for face, _ in assigned_faces.values())
        for d_idx, (src, assigned_voice) in enumerate(doa_voice_pairs):
            hypotheses.append(
                _build_doa_hypothesis(
                    src, assigned_voice, assigned_faces.get(d_idx), labels, off_screen_penalty
                )
            )
    elif voices and len(faces) == 1 and (faces[0].mouth_activity or 0.0) >= 0.7:
        primary_voice = voices[0]
        matched_voices.add(primary_voice.cluster_id)
        face = faces[0]
        matched_faces.add(face.cluster_id)
        total_l = 1.6 * face.similarity + 1.4 * primary_voice.similarity - 0.8
        post = _sigmoid(total_l)
        hypotheses.append(
            FusedIdentityHypothesis(
                entity_id=face.cluster_id,
                face_cluster_id=face.cluster_id,
                voice_cluster_id=primary_voice.cluster_id,
                azimuth_deg=face.visual_azimuth_deg,
                in_fov=True,
                display_name=labels.get(face.cluster_id) or labels.get(primary_voice.cluster_id),
                log_odds=total_l,
                posterior=post,
                status="confirmed" if post >= 0.72 else "candidate",
            )
        )

    # Preserve any unmatched voices distinctly (never drop extra speakers or falsely merge).
    for voice in voices:
        if voice.cluster_id in matched_voices:
            continue
        hypotheses.append(
            FusedIdentityHypothesis(
                entity_id=voice.cluster_id,
                face_cluster_id=None,
                voice_cluster_id=voice.cluster_id,
                azimuth_deg=None,
                in_fov=False,
                display_name=labels.get(voice.cluster_id),
                log_odds=0.2,
                posterior=_sigmoid(0.2),
                status="unknown",
            )
        )

    # Keep silent visible onlookers separate without false merging.
    for face in faces:
        if face.cluster_id in matched_faces:
            continue
        hypotheses.append(
            FusedIdentityHypothesis(
                entity_id=face.cluster_id,
                face_cluster_id=face.cluster_id,
                voice_cluster_id=None,
                azimuth_deg=face.visual_azimuth_deg,
                in_fov=True,
                display_name=labels.get(face.cluster_id),
                log_odds=face.similarity,
                posterior=_sigmoid(face.similarity),
                status="confirmed" if labels.get(face.cluster_id) else "unknown",
            )
        )
    return tuple(hypotheses)


class AgenticIdentityPlugin:
    """Async agentic Who-is-Who plugin providing probe, zero-enrollment bind, and rollback tools."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._names_by_entity: dict[str, str] = {}
        self._last_roster: tuple[FusedIdentityHypothesis, ...] = ()
        self._manifest = PluginManifest(
            plugin_id=AGENTIC_IDENTITY_PLUGIN_ID,
            version="1.0.0",
            capabilities=frozenset({"identity.agentic_binding"}),
            accepted_media_types=frozenset({"*/*"}),
            trigger_tiers=frozenset({"lazy_read_time"}),
            isolation="inline",
            timeout_ms=1_500,
            max_concurrency=4,
            cost_units=1.0,
            role="agent_tool",
            tool_specs=(
                ToolSpec(
                    name="identity_probe",
                    description=(
                        "Lazily probe face, voiceprint, and DoA cues for a unit range and "
                        "return a compact Active Entity Roster with posterior confidence."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "unit_start": {"type": "integer", "minimum": 0},
                            "unit_end": {"type": "integer", "minimum": 0},
                            "cues": {
                                "type": "array",
                                "items": {"type": "string", "enum": ["face", "voice", "doa"]},
                            },
                        },
                    },
                    latency_sla_ms=300,
                    cost_units=1.0,
                ),
                ToolSpec(
                    name="identity_bind",
                    description=(
                        "Bind a display name or role to an open-set face/voice cluster or "
                        "azimuth track based on live conversational cues (no pre-enrollment)."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "display_name": {"type": "string"},
                            "relation": {"type": "string"},
                            "voice_cluster_id": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                            "evidence_span_id": {"type": "string"},
                        },
                        "required": ["target_id", "display_name"],
                    },
                    latency_sla_ms=200,
                    mutates_state=True,
                    cost_units=0.5,
                ),
                ToolSpec(
                    name="identity_correct",
                    description=(
                        "Reversibly retract mistaken identity binding claims and optionally "
                        "bind the corrected name using ClaimGraph BFS rollback."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "wrong_claim_ids": {"type": "array", "items": {"type": "string"}},
                            "replacement_name": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["target_id", "wrong_claim_ids"],
                    },
                    latency_sla_ms=250,
                    mutates_state=True,
                    cost_units=0.5,
                ),
            ),
        )

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def last_roster(self) -> tuple[FusedIdentityHypothesis, ...]:
        with self._lock:
            return self._last_roster

    def roster_summary(self) -> str:
        """Compact L0 entity roster text for minimal-token context injection."""
        with self._lock:
            roster = self._last_roster
        if not roster:
            return ""
        parts: list[str] = []
        for item in roster:
            label = item.display_name or item.entity_id
            az = f" {item.azimuth_deg:+.0f}deg" if item.azimuth_deg is not None else ""
            vis = "in-FoV" if item.in_fov else "off-screen"
            parts.append(f"[{label}{az} {vis} p={item.posterior:.2f}]")
        return "; ".join(parts)

    def fuse_and_record(
        self,
        *,
        faces: Sequence[FaceObservationCue],
        voices: Sequence[VoiceObservationCue],
        doa_sources: Sequence[DoASourceEstimate],
    ) -> tuple[FusedIdentityHypothesis, ...]:
        with self._lock:
            fused = fuse_identity_factors(
                faces=faces,
                voices=voices,
                doa_sources=doa_sources,
                names_by_entity=self._names_by_entity,
            )
            self._last_roster = fused
        return fused

    def invoke_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> Mapping[str, object]:
        if tool_name == "identity_probe":
            return self._handle_probe(arguments, context)
        if tool_name == "identity_bind":
            return self._handle_bind(arguments, context)
        if tool_name == "identity_correct":
            return self._handle_correct(arguments, context)
        raise ValidationError(f"unsupported tool: {tool_name}")

    def _load_existing_labels(self, memory: object) -> dict[str, str]:
        labels = dict(self._names_by_entity)
        query_fn = getattr(memory, "query_claims", None)
        if callable(query_fn):
            for claim in query_fn(kind="entity_label", status="active"):
                if isinstance(claim, ClaimView):
                    val = claim.object_value
                    if isinstance(val, Mapping) and isinstance(val.get("name"), str):
                        labels[claim.subject_id] = str(val["name"])
                    elif isinstance(val, str) and val.strip():
                        labels[claim.subject_id] = val.strip()
        return labels

    def _handle_probe(
        self, arguments: Mapping[str, object], context: AgentToolContext
    ) -> Mapping[str, object]:
        del arguments
        with self._lock:
            self._names_by_entity.update(self._load_existing_labels(context.memory))
            refreshed: list[FusedIdentityHypothesis] = []
            for item in self._last_roster:
                resolved_name = self._names_by_entity.get(item.entity_id) or (
                    self._names_by_entity.get(item.voice_cluster_id)
                    if item.voice_cluster_id is not None
                    else None
                )
                refreshed.append(
                    FusedIdentityHypothesis(
                        entity_id=item.entity_id,
                        face_cluster_id=item.face_cluster_id,
                        voice_cluster_id=item.voice_cluster_id,
                        azimuth_deg=item.azimuth_deg,
                        in_fov=item.in_fov,
                        display_name=resolved_name or item.display_name,
                        log_odds=item.log_odds,
                        posterior=item.posterior,
                        status="confirmed" if resolved_name else item.status,
                    )
                )
            self._last_roster = tuple(refreshed)
            roster = [h.to_dict() for h in self._last_roster]
        return {
            "roster": roster,
            "summary": self.roster_summary(),
            "count": len(roster),
        }

    def _handle_bind(
        self, arguments: Mapping[str, object], context: AgentToolContext
    ) -> Mapping[str, object]:
        target_id = str(arguments.get("target_id") or "").strip()
        display_name = str(arguments.get("display_name") or "").strip()
        if not target_id or not display_name:
            raise ValidationError("target_id and display_name are required")
        relation = str(arguments.get("relation") or "speaker").strip()
        voice_id_raw = arguments.get("voice_cluster_id")
        voice_id = (
            str(voice_id_raw).strip()
            if isinstance(voice_id_raw, str) and voice_id_raw.strip()
            else None
        )
        raw_conf = arguments.get("confidence", 0.9)
        confidence = (
            max(0.0, min(1.0, float(raw_conf)))
            if isinstance(raw_conf, int | float) and not isinstance(raw_conf, bool)
            else 0.9
        )
        ev_ref = str(arguments.get("evidence_span_id") or context.stream_id).strip()
        now_ns = time.time_ns()
        drafts: list[ClaimDraft] = [
            ClaimDraft(
                kind="entity_label",
                subject_id=target_id,
                predicate="name",
                object_value={"name": display_name, "relation": relation},
                confidence=confidence,
                evidence_refs=(ev_ref,),
                valid_from_ns=now_ns,
            )
        ]
        if voice_id is not None and voice_id != target_id:
            drafts.append(
                ClaimDraft(
                    kind="identity_binding",
                    subject_id=voice_id,
                    predicate="same_as",
                    object_value={"target_id": target_id},
                    confidence=confidence,
                    evidence_refs=(ev_ref,),
                    valid_from_ns=now_ns,
                )
            )
        append_fn = getattr(context.memory, "append_claims", None)
        claim_ids: list[str] = []
        if callable(append_fn):
            inserted = append_fn(AGENTIC_IDENTITY_PLUGIN_ID, self._manifest.version, tuple(drafts))
            claim_ids = [c.claim_id for c in inserted]
        with self._lock:
            self._names_by_entity[target_id] = display_name
            if voice_id is not None:
                self._names_by_entity[voice_id] = display_name
        return {
            "target_id": target_id,
            "display_name": display_name,
            "voice_cluster_id": voice_id,
            "claim_ids": claim_ids,
            "status": "bound",
        }

    def _handle_correct(
        self, arguments: Mapping[str, object], context: AgentToolContext
    ) -> Mapping[str, object]:
        target_id = str(arguments.get("target_id") or "").strip()
        raw_wrong = arguments.get("wrong_claim_ids")
        if (
            not target_id
            or not isinstance(raw_wrong, Sequence)
            or isinstance(raw_wrong, str | bytes)
        ):
            raise ValidationError("target_id and wrong_claim_ids are required")
        wrong_ids = tuple(str(cid).strip() for cid in raw_wrong if str(cid).strip())
        replacement_raw = arguments.get("replacement_name")
        replacement_name = (
            str(replacement_raw).strip()
            if isinstance(replacement_raw, str) and replacement_raw.strip()
            else None
        )
        reason = str(arguments.get("reason") or "agentic_identity_correction").strip()
        drafts: tuple[ClaimDraft, ...] = ()
        if replacement_name is not None:
            drafts = (
                ClaimDraft(
                    kind="entity_label",
                    subject_id=target_id,
                    predicate="name",
                    object_value={"name": replacement_name},
                    confidence=0.95,
                    evidence_refs=(context.stream_id,),
                    valid_from_ns=time.time_ns(),
                ),
            )
        inject_fn = getattr(context.memory, "inject_counter_evidence", None)
        retracted: list[str] = []
        contested: list[str] = []
        if callable(inject_fn):
            report = inject_fn(
                AGENTIC_IDENTITY_PLUGIN_ID,
                wrong_ids,
                replacement_drafts=drafts,
                reason=reason,
            )
            retracted = list(report.retracted_claim_ids)
            contested = list(report.contested_claim_ids)
        with self._lock:
            if replacement_name is not None:
                self._names_by_entity[target_id] = replacement_name
            else:
                self._names_by_entity.pop(target_id, None)
        return {
            "target_id": target_id,
            "retracted_claim_ids": retracted,
            "contested_claim_ids": contested,
            "replacement_name": replacement_name,
        }

    def close(self) -> None:
        pass


__all__ = [
    "AGENTIC_IDENTITY_PLUGIN_ID",
    "AgenticIdentityPlugin",
    "FaceObservationCue",
    "FusedIdentityHypothesis",
    "VoiceObservationCue",
    "angular_diff_deg",
    "fuse_identity_factors",
]
