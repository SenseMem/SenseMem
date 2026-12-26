"""Pure Global-Workspace Rate-Distortion Context Compiler (`OmniContextCompiler`).

Implements a cause-factorized Submodular Multiple-Choice Knapsack (SMCKP) allocator over
fidelity tiers `{POINTER=0, CLAIM=1, PREVIEW=2, NATIVE_RAW=3}` with minimum-loss
Blackwell-monotone modality routing and a single-best-feasible-upgrade guard yielding the
standard `0.5 * (1 - 1/e)` Pareto approximation guarantee.

Zero codec, model-weight, prompt, or storage imports belong in this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from sensemem.kernel.context_ir import (
    TIER_CLAIM,
    TIER_NATIVE_RAW,
    TIER_POINTER,
    TIER_PREVIEW,
    AffectiveArcAtom,
    ClaimAtom,
    CompiledContext,
    ConsumerCapabilities,
    ContextFrame,
    FidelityTier,
    FrameZone,
    IdentityAtom,
    MediaAtom,
    SpatialDoAAtom,
)
from sensemem.kernel.plugin_runtime import PluginRuntime

# Default normalized fidelity curve phi_m(tier) preserving native modalities strictly above text.
# Policies/plugins can inject custom curves via `fidelity_fn` without changing kernel code.
_DEFAULT_FIDELITY_BY_MODALITY: dict[str, tuple[float, float, float, float]] = {
    "text": (0.15, 0.72, 0.85, 1.00),
    "image": (0.08, 0.34, 0.68, 1.00),
    "audio": (0.08, 0.38, 0.66, 1.00),
    "video": (0.06, 0.28, 0.62, 1.00),
    "omni": (0.06, 0.30, 0.64, 1.00),
}

_PREVIEW_TOKEN_ESTIMATE: dict[str, int] = {
    "image": 160,
    "audio": 180,
    "video": 260,
    "omni": 280,
}

_RAW_TOKEN_ESTIMATE: dict[str, int] = {
    "image": 768,
    "audio": 960,
    "video": 2_400,
    "omni": 2_600,
}

# Approximate per-second native token rates when MediaAtom.duration_ms is populated.
_RAW_TOKENS_PER_SEC: dict[str, float] = {
    "audio": 25.0,
    "video": 260.0,
    "omni": 285.0,
}

FidelityOracle = Callable[["CompilerCandidate", FidelityTier, ConsumerCapabilities], float]
CostOracle = Callable[["CompilerCandidate", FidelityTier], tuple[int, int, int, int]]


@dataclass(frozen=True, slots=True, kw_only=True)
class CompilerCandidate:
    """Typed pure input representing one retrieved EvidenceAxis span for compilation."""

    span_id: str
    relevance_score: float
    voi_score: float = 0.0
    occurred_at_ns: int = 0
    occurred_at_iso: str | None = None
    cause_id: int = -1
    matched_axes: tuple[str, ...] = ()
    pointer_text: str = ""
    claim_text: str = ""
    media_atoms: tuple[MediaAtom, ...] = ()
    claim_atoms: tuple[ClaimAtom, ...] = ()
    spatial_doa: SpatialDoAAtom | None = None
    identities: tuple[IdentityAtom, ...] = ()
    affective_arcs: tuple[AffectiveArcAtom, ...] = ()
    raw_token_estimate_override: int | None = None
    has_conflict: bool = False


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 0x7F)
    ascii_n = len(text) - non_ascii
    return max(1, math.ceil(non_ascii * 1.4 + ascii_n / 4.0))


def _primary_modality(cand: CompilerCandidate) -> str:
    if not cand.media_atoms:
        return "text"
    mods = {m.modality.lower() for m in cand.media_atoms}
    for key in ("video", "omni", "audio", "image"):
        if key in mods:
            return key
    return "text"


def _estimate_media_raw_tokens(atom: MediaAtom) -> int:
    mod = atom.modality.lower()
    if atom.duration_ms is not None and atom.duration_ms > 0.0 and mod in _RAW_TOKENS_PER_SEC:
        secs = max(1.0, atom.duration_ms / 1_000.0)
        return max(128, min(16_000, math.ceil(secs * _RAW_TOKENS_PER_SEC[mod])))
    if mod == "image" and atom.size_bytes > 0:
        # Very rough resolution-proxy scaling clamped to [256, 2048].
        kb = atom.size_bytes / 1024.0
        return max(256, min(2_048, int(384 + kb * 0.6)))
    return _RAW_TOKEN_ESTIMATE.get(mod, 768)


def _tier_costs(cand: CompilerCandidate, tier: FidelityTier) -> tuple[int, int, int, int]:
    """Return `(tokens, media_count, video_count, audio_count)` for `cand` at `tier`."""
    base_ptr = max(12, _estimate_text_tokens(cand.pointer_text[:160]) + 10)
    if tier == TIER_POINTER:
        return (base_ptr, 0, 0, 0)
    claim_tok = base_ptr + _estimate_text_tokens(cand.claim_text)
    if tier == TIER_CLAIM or not cand.media_atoms:
        return (claim_tok, 0, 0, 0)
    if tier == TIER_PREVIEW:
        preview_tok = claim_tok + min(
            384,
            sum(_PREVIEW_TOKEN_ESTIMATE.get(m.modality.lower(), 160) for m in cand.media_atoms),
        )
        return (preview_tok, min(1, len(cand.media_atoms)), 0, 0)
    vid_n = sum(1 for m in cand.media_atoms if m.modality.lower() == "video")
    aud_n = sum(1 for m in cand.media_atoms if m.modality.lower() == "audio")
    raw_media_tok = (
        cand.raw_token_estimate_override
        if cand.raw_token_estimate_override is not None
        else sum(_estimate_media_raw_tokens(m) for m in cand.media_atoms)
    )
    return (claim_tok + raw_media_tok, len(cand.media_atoms), vid_n, aud_n)


def _is_visually_previewable(atom: MediaAtom, consumer: ConsumerCapabilities) -> bool:
    return atom.modality.lower() in {"image", "video"} and consumer.accepts("image/jpeg")


def _deduplicate_candidate_media(
    candidates: Sequence[CompilerCandidate],
) -> tuple[list[CompilerCandidate], int]:
    """Deduplicate identical `MediaAtom`s by SHA-256 (or blob_id), keeping highest-relevance owner."""
    if not candidates:
        return [], 0
    order = sorted(
        range(len(candidates)),
        key=lambda i: (
            -candidates[i].relevance_score,
            candidates[i].occurred_at_ns,
            candidates[i].span_id,
        ),
    )
    seen_owner: dict[str, str] = {}
    out: list[CompilerCandidate] = list(candidates)
    dup_count = 0
    for idx in order:
        cand = candidates[idx]
        if not cand.media_atoms:
            continue
        kept: list[MediaAtom] = []
        dup_owners: list[str] = []
        for atom in cand.media_atoms:
            key = atom.content_sha256 or atom.blob_id
            owner = seen_owner.get(key)
            if owner is None:
                seen_owner[key] = cand.span_id
                kept.append(atom)
            else:
                dup_count += 1
                if owner != cand.span_id and owner not in dup_owners:
                    dup_owners.append(owner)
        if dup_owners:
            note = " ".join(f"[same media as span={oid}]" for oid in dup_owners)
            new_claim = f"{cand.claim_text} {note}".strip() if cand.claim_text else ""
            new_ptr = (
                cand.pointer_text if cand.claim_text else f"{cand.pointer_text} {note}".strip()
            )
            out[idx] = replace(
                cand,
                media_atoms=tuple(kept),
                claim_text=new_claim,
                pointer_text=new_ptr,
            )
        elif len(kept) != len(cand.media_atoms):
            out[idx] = replace(cand, media_atoms=tuple(kept))
    return out, dup_count


def _default_fidelity(
    cand: CompilerCandidate, tier: FidelityTier, consumer: ConsumerCapabilities
) -> float:
    mod = _primary_modality(cand)
    phi = _DEFAULT_FIDELITY_BY_MODALITY.get(mod, _DEFAULT_FIDELITY_BY_MODALITY["text"])[tier]
    if tier >= TIER_PREVIEW and cand.media_atoms:
        if all(consumer.accepts(m.media_type) for m in cand.media_atoms):
            return phi
        # Transduced previews lose fidelity relative to native passthrough.
        return phi * 0.85
    return phi


def _group_key(cand: CompilerCandidate, index: int) -> int:
    # Distinct singleton groups for unassigned spans avoid spurious cross-span saturation.
    return cand.cause_id if cand.cause_id >= 0 else -(index + 1)


def _item_weight(cand: CompilerCandidate, *, eta_voi: float) -> float:
    return max(0.0, cand.relevance_score) + eta_voi * max(0.0, cand.voi_score)


def _submodular_objective(
    group_sums: dict[int, float],
    group_weights: dict[int, float],
) -> float:
    total = 0.0
    for gid, mass in group_sums.items():
        if mass > 0.0:
            total += group_weights.get(gid, 1.0) * math.log1p(mass)
    return total


def _within_budget(
    spent: tuple[int, int, int, int],
    delta: tuple[int, int, int, int],
    consumer: ConsumerCapabilities,
) -> bool:
    return (
        spent[0] + delta[0] <= consumer.max_tokens
        and spent[1] + delta[1] <= consumer.max_media_items
        and spent[2] + delta[2] <= consumer.max_video_items
        and spent[3] + delta[3] <= consumer.max_audio_items
    )


def _find_best_upgrade(  # noqa: C901 - SMCKP marginal slope scan with preview eligibility
    candidates: Sequence[CompilerCandidate],
    tiers: Sequence[FidelityTier],
    max_tier_for: Sequence[FidelityTier],
    group_ids: Sequence[int],
    group_sums: dict[int, float],
    group_weights: dict[int, float],
    spent: tuple[int, int, int, int],
    consumer: ConsumerCapabilities,
    *,
    eta_voi: float,
    fidelity_fn: FidelityOracle,
    cost_fn: CostOracle,
) -> tuple[int, FidelityTier, tuple[int, int, int, int], float, float] | None:
    best_slope = 0.0
    best_choice: tuple[int, FidelityTier, tuple[int, int, int, int], float, float] | None = None
    for i, cand in enumerate(candidates):
        cur = tiers[i]
        if cur >= max_tier_for[i]:
            continue
        cur_cost = cost_fn(cand, cur)
        alpha = _item_weight(cand, eta_voi=eta_voi)
        if alpha <= 0.0:
            continue
        gid = group_ids[i]
        gw = group_weights[gid]
        cur_mass = group_sums[gid]
        cur_phi = fidelity_fn(cand, cur, consumer)
        cur_group_val = gw * math.log1p(max(0.0, cur_mass))
        for nxt in (TIER_CLAIM, TIER_PREVIEW, TIER_NATIVE_RAW):
            if nxt <= cur or nxt > max_tier_for[i]:
                continue
            if nxt >= TIER_PREVIEW and not cand.media_atoms:
                continue
            if nxt == TIER_PREVIEW and not any(
                _is_visually_previewable(m, consumer) for m in cand.media_atoms
            ):
                continue
            nxt_cost = cost_fn(cand, nxt)
            delta = (
                nxt_cost[0] - cur_cost[0],
                nxt_cost[1] - cur_cost[1],
                nxt_cost[2] - cur_cost[2],
                nxt_cost[3] - cur_cost[3],
            )
            if not _within_budget(spent, delta, consumer):
                continue
            d_mass = alpha * (fidelity_fn(cand, nxt, consumer) - cur_phi)
            if d_mass <= 0.0:
                continue
            du = gw * math.log1p(max(0.0, cur_mass + d_mass)) - cur_group_val
            slope = du / max(1.0, float(delta[0]))
            if du > 0.0 and slope > best_slope:
                best_slope = slope
                best_choice = (i, nxt, delta, d_mass, du)
    return best_choice


def allocate_rd_tiers(  # noqa: C901 - SMCKP greedy + single-best-upgrade guard
    candidates: Sequence[CompilerCandidate],
    consumer: ConsumerCapabilities,
    *,
    eta_voi: float = 0.25,
    fidelity_fn: FidelityOracle | None = None,
    cost_fn: CostOracle | None = None,
) -> tuple[list[FidelityTier], dict[str, object]]:
    """Cause-factorized Submodular Multiple-Choice Knapsack allocator over tiers 0..3.

    Optimizes `sum_k w_k * log(1 + sum_{i in C_k} alpha_{q,i} * phi_{i,M}(f_i))` starting
    from `POINTER` (0). Compares the greedy density solution against the best feasible
    single-item upgrade, securing the standard `0.5 * (1 - 1/e)` approximation guarantee.
    """
    n = len(candidates)
    if n == 0:
        return [], {
            "upgrades_applied": 0,
            "budget_saturated": False,
            "objective_value": 0.0,
            "single_best_override": False,
            "deduplicated_media": 0,
        }
    deduped, dup_count = _deduplicate_candidate_media(candidates)
    eff_fid: FidelityOracle = _default_fidelity if fidelity_fn is None else fidelity_fn
    eff_cost: CostOracle = _tier_costs if cost_fn is None else cost_fn

    base_tiers: list[FidelityTier] = [TIER_POINTER] * n
    group_ids = [_group_key(c, i) for i, c in enumerate(deduped)]
    group_sums: dict[int, float] = {}
    group_weights: dict[int, float] = {}
    spent = [0, 0, 0, 0]
    for i, cand in enumerate(deduped):
        c0 = eff_cost(cand, TIER_POINTER)
        for j in range(4):
            spent[j] += c0[j]
        gid = group_ids[i]
        alpha = _item_weight(cand, eta_voi=eta_voi)
        group_sums[gid] = group_sums.get(gid, 0.0) + alpha * eff_fid(cand, TIER_POINTER, consumer)
        group_weights[gid] = max(group_weights.get(gid, 0.0), max(0.25, cand.relevance_score))
    base_spent = (spent[0], spent[1], spent[2], spent[3])
    base_obj = _submodular_objective(group_sums, group_weights)

    max_tier_for: list[FidelityTier] = []
    for cand in deduped:
        if not cand.media_atoms:
            max_tier_for.append(TIER_CLAIM)
        elif any(consumer.accepts(m.media_type) for m in cand.media_atoms):
            max_tier_for.append(TIER_NATIVE_RAW)
        elif any(_is_visually_previewable(m, consumer) for m in cand.media_atoms):
            max_tier_for.append(TIER_PREVIEW)
        else:
            max_tier_for.append(TIER_CLAIM)

    # Single-best feasible upgrade guard (SMCKP 0.5*(1 - 1/e) guarantee).
    best_single_obj = base_obj
    best_single_choice: tuple[int, FidelityTier, tuple[int, int, int, int]] | None = None
    for i, cand in enumerate(deduped):
        if max_tier_for[i] <= TIER_POINTER:
            continue
        c0 = eff_cost(cand, TIER_POINTER)
        alpha = _item_weight(cand, eta_voi=eta_voi)
        gid = group_ids[i]
        gw = group_weights[gid]
        cur_mass = group_sums[gid]
        phi0 = eff_fid(cand, TIER_POINTER, consumer)
        for nxt in (TIER_CLAIM, TIER_PREVIEW, TIER_NATIVE_RAW):
            if nxt > max_tier_for[i] or (nxt >= TIER_PREVIEW and not cand.media_atoms):
                continue
            if nxt == TIER_PREVIEW and not any(
                _is_visually_previewable(m, consumer) for m in cand.media_atoms
            ):
                continue
            cn = eff_cost(cand, nxt)
            delta = (cn[0] - c0[0], cn[1] - c0[1], cn[2] - c0[2], cn[3] - c0[3])
            if not _within_budget(base_spent, delta, consumer):
                continue
            d_mass = alpha * (eff_fid(cand, nxt, consumer) - phi0)
            cand_obj = base_obj + gw * (
                math.log1p(max(0.0, cur_mass + d_mass)) - math.log1p(max(0.0, cur_mass))
            )
            if cand_obj > best_single_obj:
                best_single_obj = cand_obj
                best_single_choice = (i, nxt, delta)

    tiers = list(base_tiers)
    g_spent = base_spent
    g_sums = dict(group_sums)
    upgrades = 0
    while True:
        choice = _find_best_upgrade(
            deduped,
            tiers,
            max_tier_for,
            group_ids,
            g_sums,
            group_weights,
            g_spent,
            consumer,
            eta_voi=eta_voi,
            fidelity_fn=eff_fid,
            cost_fn=eff_cost,
        )
        if choice is None:
            saturated = upgrades > 0 or g_spent[0] >= consumer.max_tokens
            break
        best_i, best_next, delta, d_mass, _du = choice
        tiers[best_i] = best_next
        g_spent = (
            g_spent[0] + delta[0],
            g_spent[1] + delta[1],
            g_spent[2] + delta[2],
            g_spent[3] + delta[3],
        )
        gid = group_ids[best_i]
        g_sums[gid] = g_sums.get(gid, 0.0) + d_mass
        upgrades += 1

    greedy_obj = _submodular_objective(g_sums, group_weights)
    single_override = False
    if best_single_choice is not None and best_single_obj > greedy_obj + 1e-9:
        si, s_tier, s_delta = best_single_choice
        tiers = list(base_tiers)
        tiers[si] = s_tier
        g_spent = (
            base_spent[0] + s_delta[0],
            base_spent[1] + s_delta[1],
            base_spent[2] + s_delta[2],
            base_spent[3] + s_delta[3],
        )
        greedy_obj = best_single_obj
        upgrades = 1
        single_override = True

    return tiers, {
        "upgrades_applied": upgrades,
        "budget_saturated": saturated,
        "spent_tokens": g_spent[0],
        "spent_media": g_spent[1],
        "spent_video": g_spent[2],
        "spent_audio": g_spent[3],
        "objective_value": round(greedy_obj, 5),
        "single_best_override": single_override,
        "deduplicated_media": dup_count,
    }


class OmniContextCompiler:
    """Pure compiler mapping retrieved spans into a Pareto-optimal `CompiledContext` IR."""

    def __init__(
        self,
        plugin_runtime: PluginRuntime | None = None,
        *,
        fidelity_fn: FidelityOracle | None = None,
        cost_fn: CostOracle | None = None,
    ) -> None:
        self._plugin_runtime = plugin_runtime
        self._fidelity_fn = fidelity_fn
        self._cost_fn = cost_fn

    def _route_media(
        self,
        media: MediaAtom,
        consumer: ConsumerCapabilities,
    ) -> tuple[bool, int, tuple[str, ...]]:
        """Return `(native_ok, max_loss_rank, plugin_ids)` for delivering `media` to `consumer`."""
        if consumer.accepts(media.media_type):
            return True, 0, ()
        if self._plugin_runtime is None:
            return False, 3, ()
        route = self._plugin_runtime.negotiate_modality_route(
            media.media_type,
            consumer.accepted_media_types,
            latency_budget_ms=consumer.latency_budget_ms,
        )
        return route.native_passthrough, route.max_loss_rank, route.plugin_ids

    @staticmethod
    def _assign_zone(cand: CompilerCandidate) -> FrameZone:
        if cand.has_conflict or cand.affective_arcs:
            return "recency_dynamic"
        return "prefix_stable"

    @staticmethod
    def _order_frames(
        frames: list[ContextFrame], consumer: ConsumerCapabilities
    ) -> list[ContextFrame]:
        profile = consumer.ordering_profile
        if profile == "two_zone_radix":
            # Zone 1: canonical chronological prefix (maximizes RadixAttention / vLLM APC reuse).
            # Zone 2: dynamic zoomed/contested/affective tail adjacent to the user query.
            z1 = sorted(
                (f for f in frames if f.zone == "prefix_stable"),
                key=lambda f: (f.occurred_at_ns, f.span_id),
            )
            z2 = sorted(
                (f for f in frames if f.zone == "recency_dynamic"),
                key=lambda f: (-f.relevance_score, f.occurred_at_ns, f.span_id),
            )
            return z1 + z2
        if profile == "chronological":
            return sorted(frames, key=lambda f: (f.occurred_at_ns, -f.relevance_score, f.span_id))
        if profile == "recency":
            return sorted(frames, key=lambda f: (-f.occurred_at_ns, -f.relevance_score, f.span_id))
        if profile == "u_shape":
            by_rel = sorted(frames, key=lambda f: (-f.relevance_score, f.span_id))
            front: list[ContextFrame] = []
            back: list[ContextFrame] = []
            for idx, frame in enumerate(by_rel):
                if idx % 2 == 0:
                    front.append(frame)
                else:
                    back.append(frame)
            return front + list(reversed(back))
        # cause_threaded: group by latent cause ordered by peak relevance, chronologically inside.
        groups: dict[int, list[ContextFrame]] = {}
        for frame in frames:
            groups.setdefault(frame.cause_id, []).append(frame)
        ranked_causes = sorted(
            groups.items(),
            key=lambda kv: (-max(f.relevance_score for f in kv[1]), kv[0]),
        )
        ordered: list[ContextFrame] = []
        for _cid, members in ranked_causes:
            members.sort(key=lambda f: (f.occurred_at_ns, f.span_id))
            ordered.extend(members)
        return ordered

    def compile(
        self,
        query: str,
        candidates: Sequence[CompilerCandidate],
        consumer: ConsumerCapabilities | None = None,
        *,
        stopped_at_tier: str = "L2",
        epistemic_margin: float = 0.0,
        eta_voi: float = 0.25,
        metacognitive_state: dict[str, object] | None = None,
    ) -> CompiledContext:
        """Allocate per-span fidelity tiers, negotiate plugin routes, and emit CompiledContext."""
        target = ConsumerCapabilities() if consumer is None else consumer
        deduped, _dup_count = _deduplicate_candidate_media(candidates)
        tiers, diag = allocate_rd_tiers(
            deduped,
            target,
            eta_voi=eta_voi,
            fidelity_fn=self._fidelity_fn,
            cost_fn=self._cost_fn,
        )
        diag["deduplicated_media"] = _dup_count
        frames: list[ContextFrame] = []
        total_tok = 0
        total_med = 0
        native_med = 0
        downgraded_med = 0
        loss_sum = 0
        loss_count = 0

        for idx, (cand, tier) in enumerate(zip(deduped, tiers, strict=True), start=1):
            tok_cost, _mc, _vc, _ac = _tier_costs(cand, tier)
            routed_atoms: list[MediaAtom] = []
            frame_loss = 0
            frame_plugins: list[str] = []
            if tier >= TIER_PREVIEW and cand.media_atoms:
                for atom in cand.media_atoms:
                    if tier == TIER_PREVIEW and not _is_visually_previewable(atom, target):
                        native_ok, loss_rank, pids = self._route_media(atom, target)
                        frame_loss = max(frame_loss, loss_rank)
                        frame_plugins.extend(pids)
                        loss_sum += loss_rank
                        loss_count += 1
                        downgraded_med += 1
                        continue
                    native_ok, loss_rank, pids = self._route_media(atom, target)
                    frame_loss = max(frame_loss, loss_rank)
                    frame_plugins.extend(pids)
                    if native_ok:
                        native_med += 1
                    loss_sum += loss_rank
                    loss_count += 1
                    routed_atoms.append(
                        replace(
                            atom,
                            is_preview=(tier == TIER_PREVIEW),
                            route_loss_rank=loss_rank,
                        )
                    )
                    total_med += 1
            elif cand.media_atoms and tier <= TIER_CLAIM:
                downgraded_med += len(cand.media_atoms)
                loss_sum += 2
                loss_count += 1
                frame_loss = 2
            total_tok += tok_cost
            zone: FrameZone = self._assign_zone(cand)
            frames.append(
                ContextFrame(
                    span_id=cand.span_id,
                    fidelity_tier=tier,
                    relevance_score=cand.relevance_score,
                    voi_score=cand.voi_score,
                    occurred_at_ns=cand.occurred_at_ns,
                    occurred_at_iso=cand.occurred_at_iso,
                    cause_id=cand.cause_id,
                    token_cost=tok_cost,
                    pointer_text=cand.pointer_text,
                    claim_text=cand.claim_text if tier >= TIER_CLAIM else "",
                    matched_axes=cand.matched_axes,
                    media_atoms=tuple(routed_atoms),
                    claim_atoms=cand.claim_atoms if tier >= TIER_CLAIM else (),
                    spatial_doa=cand.spatial_doa,
                    identities=cand.identities,
                    affective_arcs=cand.affective_arcs,
                    route_loss_rank=frame_loss,
                    route_plugin_ids=tuple(dict.fromkeys(frame_plugins)),
                    ref_index=idx,
                    zone=zone,
                )
            )

        ordered = self._order_frames(frames, target)
        threads_map: dict[int, list[str]] = {}
        for frame in ordered:
            threads_map.setdefault(frame.cause_id, []).append(frame.span_id)
        cause_threads = tuple((cid, tuple(sids)) for cid, sids in threads_map.items())
        media_denom = total_med + downgraded_med
        native_ratio = (native_med / media_denom) if media_denom > 0 else 1.0
        avg_loss = (loss_sum / loss_count) if loss_count > 0 else 0.0
        return CompiledContext(
            query=query,
            consumer=target,
            frames=tuple(ordered),
            total_estimated_tokens=total_tok,
            total_media_items=total_med,
            native_media_ratio=round(native_ratio, 4),
            average_loss_rank=round(avg_loss, 4),
            stopped_at_tier=stopped_at_tier,
            epistemic_margin=round(epistemic_margin, 4),
            cause_threads=cause_threads,
            budget_diagnostics=diag,
            metacognitive_state={} if metacognitive_state is None else dict(metacognitive_state),
        )
