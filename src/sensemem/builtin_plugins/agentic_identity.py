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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from sensemem.builtin_plugins.doa import DoASourceEstimate
from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    AgentToolContext,
    ChannelSlice,
    ClaimDraft,
    ClaimView,
    PluginInput,
    PluginManifest,
    PluginOutput,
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
    azimuth_deg: float | None = None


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
    claim_ids: tuple[str, ...] = ()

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
            "claim_ids": list(self.claim_ids),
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


def _pair_doa_and_voices(
    doa_sources: Sequence[DoASourceEstimate],
    voices: Sequence[VoiceObservationCue],
    *,
    max_azimuth_diff_deg: float = 35.0,
) -> tuple[list[VoiceObservationCue | None], list[VoiceObservationCue]]:
    """Pair DoA sources with voice cues without cross-wiring power vs sorted order."""
    paired: list[VoiceObservationCue | None] = [None] * len(doa_sources)
    used_voices: set[int] = set()
    used_doa: set[int] = set()

    # First pass: match voices that carry explicit azimuth hints to the nearest DoA source.
    candidates: list[tuple[float, int, int]] = []
    for d_idx, src in enumerate(doa_sources):
        for v_idx, voice in enumerate(voices):
            if voice.azimuth_deg is None:
                continue
            diff = angular_diff_deg(src.azimuth_deg, voice.azimuth_deg)
            if diff <= max_azimuth_diff_deg:
                candidates.append((diff, d_idx, v_idx))
    for _diff, d_idx, v_idx in sorted(candidates):
        if d_idx in used_doa or v_idx in used_voices:
            continue
        paired[d_idx] = voices[v_idx]
        used_doa.add(d_idx)
        used_voices.add(v_idx)

    # Second pass: unambiguous 1-to-1 remaining DoA and voice pair.
    rem_doa = [i for i in range(len(doa_sources)) if i not in used_doa]
    rem_voices = [i for i in range(len(voices)) if i not in used_voices]
    if len(rem_doa) == 1 and len(rem_voices) == 1:
        paired[rem_doa[0]] = voices[rem_voices[0]]
        used_voices.add(rem_voices[0])

    unmatched_voices = [voice for idx, voice in enumerate(voices) if idx not in used_voices]
    return paired, unmatched_voices


def _voice_only_hypothesis(
    voice: VoiceObservationCue, labels: Mapping[str, str]
) -> FusedIdentityHypothesis:
    log_odds = voice.similarity * voice.snr_weight
    display_name = labels.get(voice.cluster_id)
    return FusedIdentityHypothesis(
        entity_id=voice.cluster_id,
        face_cluster_id=None,
        voice_cluster_id=voice.cluster_id,
        azimuth_deg=voice.azimuth_deg,
        in_fov=False,
        display_name=display_name,
        log_odds=log_odds,
        posterior=_sigmoid(log_odds),
        status="confirmed" if display_name else "unknown",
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
        paired_voices, unmatched_voices = _pair_doa_and_voices(doa_sources, voices)
        doa_voice_pairs = list(zip(doa_sources, paired_voices, strict=True))
        for _src, chosen_v in doa_voice_pairs:
            if chosen_v is not None:
                matched_voices.add(chosen_v.cluster_id)
        assigned_faces = _assign_doa_to_faces(doa_voice_pairs, faces, doa_kappa)
        matched_faces.update(face.cluster_id for face, _ in assigned_faces.values())
        for d_idx, (src, assigned_voice) in enumerate(doa_voice_pairs):
            hypotheses.append(
                _build_doa_hypothesis(
                    src, assigned_voice, assigned_faces.get(d_idx), labels, off_screen_penalty
                )
            )
        for voice in unmatched_voices:
            hypotheses.append(_voice_only_hypothesis(voice, labels))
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
    else:
        for voice in voices:
            hypotheses.append(_voice_only_hypothesis(voice, labels))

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


def _face_cue_from_mapping(
    subject_id: str, confidence: float, payload: Mapping[str, object]
) -> FaceObservationCue:
    raw_az = payload.get("visual_azimuth_deg")
    raw_q = payload.get("quality", confidence)
    raw_m = payload.get("mouth_activity")
    return FaceObservationCue(
        cluster_id=subject_id,
        similarity=confidence,
        quality=float(raw_q)
        if isinstance(raw_q, int | float) and not isinstance(raw_q, bool)
        else 1.0,
        visual_azimuth_deg=float(raw_az)
        if isinstance(raw_az, int | float) and not isinstance(raw_az, bool)
        else None,
        mouth_activity=float(raw_m)
        if isinstance(raw_m, int | float) and not isinstance(raw_m, bool)
        else None,
    )


def _add_undirected_edge(adj: dict[str, set[str]], a: str, b: str) -> None:
    if a and b and a != b:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)


def _propagate_component_labels(
    labels: dict[str, str], adj: Mapping[str, set[str]]
) -> dict[str, str]:
    resolved = dict(labels)
    for seed_id, seed_name in list(labels.items()):
        stack = [seed_id]
        visited = {seed_id}
        while stack:
            current = stack.pop()
            for neighbor in adj.get(current, ()):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                resolved.setdefault(neighbor, seed_name)
                stack.append(neighbor)
    return resolved


def _attach_claim_ids(
    hypotheses: Sequence[FusedIdentityHypothesis],
    claim_ids_by_entity: Mapping[str, tuple[str, ...]],
) -> tuple[FusedIdentityHypothesis, ...]:
    enriched: list[FusedIdentityHypothesis] = []
    for item in hypotheses:
        collected: list[str] = []
        for eid in (item.entity_id, item.face_cluster_id, item.voice_cluster_id):
            if eid is not None:
                collected.extend(claim_ids_by_entity.get(eid, ()))
        dedup = tuple(dict.fromkeys(collected)) if collected else item.claim_ids
        enriched.append(
            FusedIdentityHypothesis(
                entity_id=item.entity_id,
                face_cluster_id=item.face_cluster_id,
                voice_cluster_id=item.voice_cluster_id,
                azimuth_deg=item.azimuth_deg,
                in_fov=item.in_fov,
                display_name=item.display_name,
                log_odds=item.log_odds,
                posterior=item.posterior,
                status=item.status,
                claim_ids=dedup,
            )
        )
    return tuple(enriched)


def _claim_in_window(claim: ClaimView, window_ns: tuple[int, int] | None) -> bool:
    if window_ns is None:
        return True
    if claim.valid_until_ns is not None and claim.valid_until_ns < window_ns[0]:
        return False
    return claim.valid_from_ns <= window_ns[1]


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
            isolation="thread",
            timeout_ms=1_500,
            max_concurrency=4,
            cost_units=1.0,
            role="agent_tool",
            supported_profiles=frozenset({"mobile", "edge_host"}),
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
                    ephemeral_handles="outbound",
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
                    ephemeral_handles="bidirectional",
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
                    ephemeral_handles="bidirectional",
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

    def __getstate__(self) -> dict[str, object]:
        with self._lock:
            return {
                "_names_by_entity": dict(self._names_by_entity),
                "_last_roster": self._last_roster,
                "_manifest": self._manifest,
            }

    def __setstate__(self, state: dict[str, object]) -> None:
        self._lock = threading.RLock()
        raw_names = state.get("_names_by_entity")
        self._names_by_entity = (
            {str(k): str(v) for k, v in raw_names.items()} if isinstance(raw_names, Mapping) else {}
        )
        self._last_roster = state["_last_roster"]  # type: ignore[assignment]
        self._manifest = state["_manifest"]  # type: ignore[assignment]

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

    @staticmethod
    def _record_cluster_labels(
        memory: object, labels: dict[str, str], adj: dict[str, set[str]]
    ) -> None:
        clusters_fn = getattr(memory, "entity_clusters", None)
        if not callable(clusters_fn):
            return
        clusters = clusters_fn()
        if not isinstance(clusters, Sequence):
            return
        for cluster in clusters:
            if not isinstance(cluster, Mapping):
                continue
            raw_members = cluster.get("members")
            if not isinstance(raw_members, Sequence) or isinstance(raw_members, str):
                continue
            members = [m.strip() for m in raw_members if isinstance(m, str) and m.strip()]
            for member in members[1:]:
                _add_undirected_edge(adj, members[0], member)
            disp = cluster.get("display_name")
            if isinstance(disp, str) and disp.strip() and members:
                labels.setdefault(members[0], disp.strip())

    def _load_existing_labels(self, memory: object) -> dict[str, str]:
        labels: dict[str, str] = {}
        adj: dict[str, set[str]] = {}
        query_fn = getattr(memory, "query_claims", None)
        if callable(query_fn):
            for claim in query_fn(kind="entity_label", status="active"):
                if isinstance(claim, ClaimView):
                    val = claim.object_value
                    if isinstance(val, Mapping) and isinstance(val.get("name"), str):
                        labels[claim.subject_id] = str(val["name"])
                    elif isinstance(val, str) and val.strip():
                        labels[claim.subject_id] = val.strip()
            for claim in query_fn(kind="identity_binding", status="active"):
                if (
                    isinstance(claim, ClaimView)
                    and claim.predicate == "same_as"
                    and isinstance(claim.object_value, Mapping)
                ):
                    target = claim.object_value.get("target_id")
                    if isinstance(target, str) and target.strip():
                        _add_undirected_edge(adj, claim.subject_id, target.strip())
        self._record_cluster_labels(memory, labels, adj)
        return _propagate_component_labels(labels, adj)

    def _load_entity_claim_ids(self, memory: object) -> dict[str, tuple[str, ...]]:
        query_fn = getattr(memory, "query_claims", None)
        if not callable(query_fn):
            return {}
        buckets: dict[str, list[str]] = {}
        for claim in query_fn(kind="entity_label", status="active"):
            if isinstance(claim, ClaimView):
                buckets.setdefault(claim.subject_id, []).append(claim.claim_id)
        for claim in query_fn(kind="identity_binding", status="active"):
            if isinstance(claim, ClaimView) and claim.predicate == "same_as":
                buckets.setdefault(claim.subject_id, []).append(claim.claim_id)
                if isinstance(claim.object_value, Mapping):
                    target = claim.object_value.get("target_id")
                    if isinstance(target, str) and target.strip():
                        buckets.setdefault(target.strip(), []).append(claim.claim_id)
        return {k: tuple(dict.fromkeys(v)) for k, v in buckets.items()}

    @staticmethod
    def _extract_doa_cues(
        invoke_caps: Callable[..., object], probe_input: PluginInput
    ) -> list[DoASourceEstimate]:
        doa_sources: list[DoASourceEstimate] = []
        results = invoke_caps("spatial.doa", probe_input, tier="lazy_read_time")
        for res in results if isinstance(results, Sequence) else ():
            out = getattr(res, "output", None)
            if not (getattr(res, "ok", False) and isinstance(out, PluginOutput)):
                continue
            for draft in out.claims:
                obj = draft.object_value
                if not isinstance(obj, Mapping) or "azimuth_deg" not in obj:
                    continue
                raw_az = obj["azimuth_deg"]
                if not (isinstance(raw_az, int | float) and not isinstance(raw_az, bool)):
                    continue
                raw_pwr = obj.get("power_ratio", obj.get("power", 1.0))
                power = (
                    float(raw_pwr)
                    if isinstance(raw_pwr, int | float) and not isinstance(raw_pwr, bool)
                    else 1.0
                )
                doa_sources.append(
                    DoASourceEstimate(
                        azimuth_deg=float(raw_az),
                        confidence=draft.confidence,
                        in_fov=bool(obj.get("in_fov", True)),
                        power_ratio=power,
                    )
                )
        return doa_sources

    @staticmethod
    def _extract_face_cues(
        invoke_caps: Callable[..., object], probe_input: PluginInput
    ) -> list[FaceObservationCue]:
        faces: list[FaceObservationCue] = []
        results = invoke_caps("identity.face", probe_input, tier="lazy_read_time")
        for res in results if isinstance(results, Sequence) else ():
            out = getattr(res, "output", None)
            if getattr(res, "ok", False) and isinstance(out, PluginOutput):
                faces.extend(
                    _face_cue_from_mapping(d.subject_id, d.confidence, d.object_value)
                    for d in out.claims
                    if d.predicate == "face_observed" and isinstance(d.object_value, Mapping)
                )
        return faces

    @staticmethod
    def _extract_voice_cues(
        invoke_caps: Callable[..., object], probe_input: PluginInput
    ) -> list[VoiceObservationCue]:
        voices: list[VoiceObservationCue] = []
        results = invoke_caps("identity.voiceprint", probe_input, tier="lazy_read_time")
        for res in results if isinstance(results, Sequence) else ():
            out = getattr(res, "output", None)
            if getattr(res, "ok", False) and isinstance(out, PluginOutput):
                for d in out.claims:
                    if d.predicate != "voice_observed":
                        continue
                    az: float | None = None
                    if isinstance(d.object_value, Mapping):
                        raw_az = d.object_value.get("azimuth_deg")
                        if isinstance(raw_az, int | float) and not isinstance(raw_az, bool):
                            az = float(raw_az)
                    voices.append(
                        VoiceObservationCue(
                            cluster_id=d.subject_id, similarity=d.confidence, azimuth_deg=az
                        )
                    )
        return voices

    def _extract_cues_via_capabilities(
        self,
        invoke_caps: Callable[..., object],
        probe_input: PluginInput,
        cues: frozenset[str],
    ) -> tuple[list[FaceObservationCue], list[VoiceObservationCue], list[DoASourceEstimate]]:
        doa_sources = self._extract_doa_cues(invoke_caps, probe_input) if "doa" in cues else []
        faces = self._extract_face_cues(invoke_caps, probe_input) if "face" in cues else []
        voices = self._extract_voice_cues(invoke_caps, probe_input) if "voice" in cues else []
        return faces, voices, doa_sources

    @staticmethod
    def _merge_cues_from_claim_graph(
        query_fn: object,
        window_ns: tuple[int, int] | None,
        cues: frozenset[str],
        faces: list[FaceObservationCue],
        voices: list[VoiceObservationCue],
        doa_sources: list[DoASourceEstimate],
    ) -> None:
        if not callable(query_fn):
            return
        seen_faces = {f.cluster_id for f in faces}
        seen_voices = {v.cluster_id for v in voices}
        active_claims = query_fn(status="active")
        if not isinstance(active_claims, Sequence):
            return
        for claim in active_claims:
            if not isinstance(claim, ClaimView) or not _claim_in_window(claim, window_ns):
                continue
            val = claim.object_value if isinstance(claim.object_value, Mapping) else {}
            if (
                claim.predicate == "face_observed"
                and "face" in cues
                and claim.subject_id not in seen_faces
            ):
                faces.append(_face_cue_from_mapping(claim.subject_id, claim.confidence, val))
                seen_faces.add(claim.subject_id)
            elif (
                claim.predicate == "voice_observed"
                and "voice" in cues
                and claim.subject_id not in seen_voices
            ):
                raw_az = val.get("azimuth_deg")
                az = (
                    float(raw_az)
                    if isinstance(raw_az, int | float) and not isinstance(raw_az, bool)
                    else None
                )
                voices.append(
                    VoiceObservationCue(
                        cluster_id=claim.subject_id, similarity=claim.confidence, azimuth_deg=az
                    )
                )
                seen_voices.add(claim.subject_id)
            elif claim.predicate == "doa_observed" and "doa" in cues and not doa_sources:
                raw_az = val.get("azimuth_deg")
                if isinstance(raw_az, int | float) and not isinstance(raw_az, bool):
                    raw_pwr = val.get("power_ratio", 1.0)
                    doa_sources.append(
                        DoASourceEstimate(
                            azimuth_deg=float(raw_az),
                            confidence=claim.confidence,
                            in_fov=bool(val.get("in_fov", True)),
                            power_ratio=float(raw_pwr)
                            if isinstance(raw_pwr, int | float) and not isinstance(raw_pwr, bool)
                            else 1.0,
                        )
                    )

    def _extract_cues_from_memory(
        self,
        memory: object,
        *,
        stream_id: str,
        slices: Mapping[str, ChannelSlice],
        window_ns: tuple[int, int] | None,
        cues: frozenset[str],
    ) -> tuple[
        list[FaceObservationCue],
        list[VoiceObservationCue],
        list[DoASourceEstimate],
    ]:
        mono_start, mono_end = window_ns if window_ns is not None else (0, 0)
        invoke_caps = getattr(memory, "invoke_capability_probes", None)
        if slices and callable(invoke_caps):
            probe_input = PluginInput(
                span_id=f"probe:{stream_id}:{mono_start}:{mono_end}",
                mono_window_ns=(mono_start, max(mono_start, mono_end)),
                wall_window_ns=(mono_start, max(mono_start, mono_end)),
                channel_slices=dict(slices),
                env_bucket="agentic_probe",
                existing_claims=(),
            )
            faces, voices, doa_sources = self._extract_cues_via_capabilities(
                invoke_caps, probe_input, cues
            )
        else:
            faces, voices, doa_sources = [], [], []
        self._merge_cues_from_claim_graph(
            getattr(memory, "query_claims", None),
            window_ns,
            cues,
            faces,
            voices,
            doa_sources,
        )
        return faces, voices, doa_sources

    def _handle_probe(
        self, arguments: Mapping[str, object], context: AgentToolContext
    ) -> Mapping[str, object]:
        raw_cues = arguments.get("cues")
        if isinstance(raw_cues, Sequence) and not isinstance(raw_cues, str | bytes):
            cues = frozenset(str(c).strip().lower() for c in raw_cues if str(c).strip())
        else:
            cues = frozenset({"face", "voice", "doa"})
        unit_start = arguments.get("unit_start")
        unit_end = arguments.get("unit_end")

        load_slices_fn = context.metadata.get("load_slices")
        window_fn = context.metadata.get("unit_window_ns")
        slices: Mapping[str, ChannelSlice] = {}
        window_ns: tuple[int, int] | None = None
        if callable(load_slices_fn):
            raw_slices = load_slices_fn(unit_start, unit_end)
            if isinstance(raw_slices, Mapping):
                slices = {str(k): v for k, v in raw_slices.items() if isinstance(v, ChannelSlice)}
        if callable(window_fn):
            raw_win = window_fn(unit_start, unit_end)
            if (
                isinstance(raw_win, tuple)
                and len(raw_win) == 2
                and isinstance(raw_win[0], int)
                and isinstance(raw_win[1], int)
            ):
                window_ns = (raw_win[0], raw_win[1])

        faces, voices, doa_sources = self._extract_cues_from_memory(
            context.memory,
            stream_id=context.stream_id,
            slices=slices,
            window_ns=window_ns,
            cues=cues,
        )
        claim_ids_by_entity = self._load_entity_claim_ids(context.memory)
        with self._lock:
            self._names_by_entity = self._load_existing_labels(context.memory)
            if faces or voices or doa_sources:
                fused = fuse_identity_factors(
                    faces=faces,
                    voices=voices,
                    doa_sources=doa_sources,
                    names_by_entity=self._names_by_entity,
                )
                self._last_roster = _attach_claim_ids(fused, claim_ids_by_entity)
            else:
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
                            claim_ids=item.claim_ids,
                        )
                    )
                self._last_roster = _attach_claim_ids(refreshed, claim_ids_by_entity)
            roster = [h.to_dict() for h in self._last_roster]
        return {
            "roster": roster,
            "summary": self.roster_summary(),
            "count": len(roster),
            "doa_sources": [d.to_dict() for d in doa_sources],
        }

    def _commit_bind_drafts(self, memory: object, drafts: list[ClaimDraft]) -> list[str]:
        append_fn = getattr(memory, "append_validated_claims", None)
        claim_graph = None if callable(append_fn) else getattr(memory, "_claim_graph", None)
        if not callable(append_fn) and claim_graph is None:
            return []

        def _commit(batch: tuple[ClaimDraft, ...]) -> tuple[ClaimView, ...]:
            if callable(append_fn):
                res = append_fn(AGENTIC_IDENTITY_PLUGIN_ID, self._manifest.version, batch)
                return tuple(res) if isinstance(res, Sequence) else ()
            assert claim_graph is not None
            return tuple(
                claim_graph.append_claims(AGENTIC_IDENTITY_PLUGIN_ID, self._manifest.version, batch)
            )

        claim_ids: list[str] = []
        inserted_label = _commit((drafts[0],))
        claim_ids.extend(c.claim_id for c in inserted_label)
        if len(drafts) > 1 and inserted_label:
            linked = ClaimDraft(
                kind=drafts[1].kind,
                subject_id=drafts[1].subject_id,
                predicate=drafts[1].predicate,
                object_value=drafts[1].object_value,
                confidence=drafts[1].confidence,
                evidence_refs=drafts[1].evidence_refs,
                valid_from_ns=drafts[1].valid_from_ns,
                depends_on=(inserted_label[0].claim_id,),
            )
            claim_ids.extend(c.claim_id for c in _commit((linked,)))
        return claim_ids

    @staticmethod
    def _resolve_bind_evidence_ref(
        arguments: Mapping[str, object], context: AgentToolContext
    ) -> str:
        raw_ev_arg = arguments.get("evidence_span_id")
        if isinstance(raw_ev_arg, str) and raw_ev_arg.strip():
            return raw_ev_arg.strip()
        ensure_span_fn = context.metadata.get("ensure_evidence_span")
        if callable(ensure_span_fn):
            ensured = ensure_span_fn(context.active_unit_index, context.active_unit_index)
            if isinstance(ensured, str) and ensured.strip():
                return ensured.strip()
        return context.stream_id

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
        ev_ref = self._resolve_bind_evidence_ref(arguments, context)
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
        claim_ids = self._commit_bind_drafts(context.memory, drafts)
        with self._lock:
            self._names_by_entity[target_id] = display_name
            if voice_id is not None:
                self._names_by_entity[voice_id] = display_name
            updated_roster: list[FusedIdentityHypothesis] = []
            matched_any = False
            for item in self._last_roster:
                if item.entity_id == target_id or (
                    voice_id is not None and item.voice_cluster_id == voice_id
                ):
                    matched_any = True
                    updated_roster.append(
                        FusedIdentityHypothesis(
                            entity_id=item.entity_id,
                            face_cluster_id=item.face_cluster_id,
                            voice_cluster_id=item.voice_cluster_id,
                            azimuth_deg=item.azimuth_deg,
                            in_fov=item.in_fov,
                            display_name=display_name,
                            log_odds=item.log_odds,
                            posterior=max(item.posterior, confidence),
                            status="confirmed",
                            claim_ids=tuple(dict.fromkeys((*item.claim_ids, *claim_ids))),
                        )
                    )
                else:
                    updated_roster.append(item)
            if not matched_any:
                updated_roster.append(
                    FusedIdentityHypothesis(
                        entity_id=target_id,
                        face_cluster_id=target_id if target_id.startswith("face_") else None,
                        voice_cluster_id=voice_id,
                        azimuth_deg=None,
                        in_fov=True,
                        display_name=display_name,
                        log_odds=2.0,
                        posterior=confidence,
                        status="confirmed",
                        claim_ids=tuple(claim_ids),
                    )
                )
            self._last_roster = tuple(updated_roster)
        return {
            "target_id": target_id,
            "display_name": display_name,
            "voice_cluster_id": voice_id,
            "claim_ids": claim_ids,
            "summary": self.roster_summary(),
            "status": "bound",
        }

    @staticmethod
    def _resolve_correction_refs(
        memory: object,
        wrong_ids: tuple[str, ...],
        arguments: Mapping[str, object],
        stream_id: str,
    ) -> tuple[str, ...]:
        get_claims_fn = getattr(memory, "get_claims_by_ids", None)
        if callable(get_claims_fn) and wrong_ids:
            fetched_wrong = get_claims_fn(wrong_ids)
            if isinstance(fetched_wrong, Sequence):
                refs_acc = [
                    ref
                    for c in fetched_wrong
                    if isinstance(c, ClaimView)
                    for ref in c.evidence_refs
                ]
                if refs_acc:
                    return tuple(dict.fromkeys(refs_acc))
        raw_ev = arguments.get("evidence_span_id")
        if isinstance(raw_ev, str) and raw_ev.strip():
            return (raw_ev.strip(),)
        return (stream_id,)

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
        correction_refs = self._resolve_correction_refs(
            context.memory, wrong_ids, arguments, context.stream_id
        )
        drafts: tuple[ClaimDraft, ...] = ()
        if replacement_name is not None:
            drafts = (
                ClaimDraft(
                    kind="entity_label",
                    subject_id=target_id,
                    predicate="name",
                    object_value={"name": replacement_name},
                    confidence=0.95,
                    evidence_refs=correction_refs,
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
        linked_voice_ids: set[str] = set()
        claim_ids_by_entity = self._load_entity_claim_ids(context.memory)
        with self._lock:
            for item in self._last_roster:
                if item.entity_id == target_id and item.voice_cluster_id:
                    linked_voice_ids.add(item.voice_cluster_id)
            if replacement_name is not None:
                self._names_by_entity[target_id] = replacement_name
                for vid in linked_voice_ids:
                    self._names_by_entity[vid] = replacement_name
            else:
                self._names_by_entity.pop(target_id, None)
                for vid in linked_voice_ids:
                    self._names_by_entity.pop(vid, None)
            self._last_roster = tuple(
                FusedIdentityHypothesis(
                    entity_id=item.entity_id,
                    face_cluster_id=item.face_cluster_id,
                    voice_cluster_id=item.voice_cluster_id,
                    azimuth_deg=item.azimuth_deg,
                    in_fov=item.in_fov,
                    display_name=replacement_name
                    if item.entity_id == target_id
                    else item.display_name,
                    log_odds=item.log_odds,
                    posterior=item.posterior,
                    status=(
                        ("confirmed" if replacement_name is not None else "unknown")
                        if item.entity_id == target_id
                        else item.status
                    ),
                    claim_ids=claim_ids_by_entity.get(item.entity_id, ()),
                )
                for item in self._last_roster
            )
        return {
            "target_id": target_id,
            "retracted_claim_ids": retracted,
            "contested_claim_ids": contested,
            "replacement_name": replacement_name,
            "summary": self.roster_summary(),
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
