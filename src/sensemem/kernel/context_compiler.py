"""Pure Global-Workspace Rate-Distortion Context Compiler (`OmniContextCompiler`).

Implements a cause-factorized, bundle-lifted heuristic inspired by Submodular Multiple-Choice
Knapsack (SMCKP) over fidelity tiers `{POINTER=0, CLAIM=1, PREVIEW=2, NATIVE_RAW=3}` with
minimum-loss modality routing across five simultaneous resource caps (tokens, total media,
video, audio, and visual-only foveal cap). The classical `0.5 * (1 - 1/e)` guarantee applies
only to the idealized single-constraint, monotone-submodular, disjoint-bundle special case
(Khuller et al., 1999), not to this multi-constraint heuristic.

Zero codec, model-weight, prompt, or storage imports belong in this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from sensemem.kernel.context_ir import (
    TIER_CLAIM,
    TIER_NATIVE_RAW,
    TIER_POINTER,
    TIER_PREVIEW,
    AffectiveArcAtom,
    BundleKind,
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
    supersedes_span_ids: tuple[str, ...] = ()
    entity_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _CA3Bundle:
    bundle_id: str
    kind: BundleKind
    member_indices: tuple[int, ...]
    synergy_bonus: float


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
    spent: tuple[int, int, int, int, int],
    delta: tuple[int, int, int, int, int],
    consumer: ConsumerCapabilities,
) -> bool:
    return (
        spent[0] + delta[0] <= consumer.max_tokens
        and spent[1] + delta[1] <= consumer.max_media_items
        and spent[2] + delta[2] <= consumer.max_video_items
        and spent[3] + delta[3] <= consumer.max_audio_items
        and spent[4] + delta[4] <= consumer.effective_foveal_cap
    )


def _cost_with_foveal(
    cost_fn: CostOracle,
    cand: CompilerCandidate,
    tier: FidelityTier,
) -> tuple[int, int, int, int, int]:
    tok, med, vid, aud = cost_fn(cand, tier)
    # Only visual media (image/video) compete for the visual foveal crowding cap because
    # audio clips have no visual contact-sheet preview fallback.
    fov = (
        sum(1 for m in cand.media_atoms if m.modality.lower() in {"image", "video"})
        if tier == TIER_NATIVE_RAW
        else 0
    )
    return (tok, med, vid, aud, fov)


def _candidate_modality_set(cand: CompilerCandidate) -> frozenset[str]:
    if not cand.media_atoms:
        return frozenset({"text"})
    mods = {m.modality.lower() for m in cand.media_atoms}
    if cand.claim_text.strip():
        mods.add("text")
    return frozenset(mods)


def _build_ca3_bundles(  # noqa: C901 - supersession + cross-modal entity bridge detection
    candidates: Sequence[CompilerCandidate],
    *,
    eta_voi: float,
) -> tuple[
    dict[int, str],
    dict[int, BundleKind],
    dict[int, set[int]],
    list[_CA3Bundle],
]:
    """Identify CA3 associative bundles and supersession dominance constraints.

    Returns `(bundle_id_by_idx, bundle_kind_by_idx, required_partners_by_idx, bundles)`.
    - `supersession`: `(stale_idx, new_idx)` where `new` supersedes `stale`; prevents
      promoting `stale` alone without `new` (Theorem 2 temporal non-monotonicity fix).
    - `entity_bridge`: complementary-modality pairs sharing an active entity ID (or
      non-negative latent cause ID), lifting synergistic 2-hop pairs into atomic choices.
    """
    idx_by_span = {c.span_id: i for i, c in enumerate(candidates)}
    bundle_id_by_idx: dict[int, str] = {}
    bundle_kind_by_idx: dict[int, BundleKind] = {}
    required_partners: dict[int, set[int]] = {}
    bundles: list[_CA3Bundle] = []
    seen_pairs: set[tuple[int, int]] = set()

    # 1. Supersession / state-delta bundles.
    sup_n = 0
    for new_i, cand in enumerate(candidates):
        for old_sid in cand.supersedes_span_ids:
            old_i = idx_by_span.get(old_sid)
            if old_i is None or old_i == new_i:
                continue
            pair = (min(old_i, new_i), max(old_i, new_i))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            sup_n += 1
            bid = f"sup:{sup_n}"
            bundle_id_by_idx[old_i] = bid
            bundle_id_by_idx[new_i] = bid
            bundle_kind_by_idx[old_i] = "supersession"
            bundle_kind_by_idx[new_i] = "supersession"
            # Do not upgrade stale evidence without its superseding update.
            required_partners.setdefault(old_i, set()).add(new_i)
            a_old = _item_weight(candidates[old_i], eta_voi=eta_voi)
            a_new = _item_weight(candidates[new_i], eta_voi=eta_voi)
            bundles.append(
                _CA3Bundle(
                    bundle_id=bid,
                    kind="supersession",
                    member_indices=(old_i, new_i),
                    synergy_bonus=0.18 * min(a_old, a_new),
                )
            )

    # 2. Cross-modal entity bridge bundles (cap at 12 highest-weight pairs).
    bridge_cands: list[tuple[float, int, int]] = []
    mod_sets = [_candidate_modality_set(c) for c in candidates]
    for i in range(len(candidates)):
        ci = candidates[i]
        ents_i = set(ci.entity_ids)
        for j in range(i + 1, len(candidates)):
            if (i, j) in seen_pairs:
                continue
            cj = candidates[j]
            shared_ent = bool(ents_i and (ents_i & set(cj.entity_ids)))
            shared_cause = ci.cause_id >= 0 and ci.cause_id == cj.cause_id
            if not (shared_ent or shared_cause):
                continue
            # Require complementary media/modality signal so single-modality repeats aren't bundled.
            if mod_sets[i] == mod_sets[j]:
                continue
            if not (ci.media_atoms or cj.media_atoms):
                continue
            w = min(
                _item_weight(ci, eta_voi=eta_voi),
                _item_weight(cj, eta_voi=eta_voi),
            )
            if shared_ent:
                w *= 1.25
            bridge_cands.append((w, i, j))
    bridge_cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    br_n = 0
    for _w, i, j in bridge_cands[:12]:
        if i in bundle_id_by_idx or j in bundle_id_by_idx:
            continue
        seen_pairs.add((i, j))
        br_n += 1
        bid = f"br:{br_n}"
        bundle_id_by_idx[i] = bid
        bundle_id_by_idx[j] = bid
        bundle_kind_by_idx[i] = "entity_bridge"
        bundle_kind_by_idx[j] = "entity_bridge"
        a_i = _item_weight(candidates[i], eta_voi=eta_voi)
        a_j = _item_weight(candidates[j], eta_voi=eta_voi)
        bundles.append(
            _CA3Bundle(
                bundle_id=bid,
                kind="entity_bridge",
                member_indices=(i, j),
                synergy_bonus=0.14 * min(a_i, a_j),
            )
        )
    return bundle_id_by_idx, bundle_kind_by_idx, required_partners, bundles


def _find_best_upgrade(  # noqa: C901 - BL-FPMCKP marginal slope scan with bundles & foveal cap
    candidates: Sequence[CompilerCandidate],
    tiers: Sequence[FidelityTier],
    max_tier_for: Sequence[FidelityTier],
    group_ids: Sequence[int],
    group_sums: dict[int, float],
    group_weights: dict[int, float],
    spent: tuple[int, int, int, int, int],
    consumer: ConsumerCapabilities,
    *,
    eta_voi: float,
    fidelity_fn: FidelityOracle,
    cost_fn: CostOracle,
    required_partners: Mapping[int, set[int]] | None = None,
    bundles: Sequence[_CA3Bundle] = (),
) -> tuple[list[tuple[int, FidelityTier]], tuple[int, int, int, int, int], float] | None:
    best_slope = 0.0
    best_choice: (
        tuple[list[tuple[int, FidelityTier]], tuple[int, int, int, int, int], float] | None
    ) = None
    req_map = {} if required_partners is None else required_partners

    # 1. Single-item upgrades (respecting supersession dominance and foveal cap).
    for i, cand in enumerate(candidates):
        cur = tiers[i]
        if cur >= max_tier_for[i]:
            continue
        partners = req_map.get(i)
        if partners and any(tiers[p] == TIER_POINTER for p in partners):
            continue
        cur_cost = _cost_with_foveal(cost_fn, cand, cur)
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
            nxt_cost = _cost_with_foveal(cost_fn, cand, nxt)
            delta = (
                nxt_cost[0] - cur_cost[0],
                nxt_cost[1] - cur_cost[1],
                nxt_cost[2] - cur_cost[2],
                nxt_cost[3] - cur_cost[3],
                nxt_cost[4] - cur_cost[4],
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
                best_choice = ([(i, nxt)], delta, du)

    # 2. Atomic CA3 bundle co-upgrades (lifting synergistic/supersession pairs above myopic trap).
    for bundle in bundles:
        m_idxs = bundle.member_indices
        if not any(
            tiers[idx] == TIER_POINTER and max_tier_for[idx] > TIER_POINTER for idx in m_idxs
        ):
            continue
        upgrades_list: list[tuple[int, FidelityTier]] = []
        delta_acc = [0, 0, 0, 0, 0]
        group_deltas: dict[int, float] = {}
        feasible = True
        for idx in m_idxs:
            if tiers[idx] > TIER_POINTER:
                continue
            cand = candidates[idx]
            target_t = max_tier_for[idx]
            if target_t == TIER_PREVIEW and not any(
                _is_visually_previewable(m, consumer) for m in cand.media_atoms
            ):
                target_t = TIER_CLAIM
            if target_t <= TIER_POINTER:
                feasible = False
                break
            c0 = _cost_with_foveal(cost_fn, cand, tiers[idx])
            cn = _cost_with_foveal(cost_fn, cand, target_t)
            for k in range(5):
                delta_acc[k] += cn[k] - c0[k]
            alpha = _item_weight(cand, eta_voi=eta_voi)
            d_mass = alpha * (
                fidelity_fn(cand, target_t, consumer) - fidelity_fn(cand, tiers[idx], consumer)
            )
            if d_mass > 0.0:
                gid = group_ids[idx]
                group_deltas[gid] = group_deltas.get(gid, 0.0) + d_mass
            upgrades_list.append((idx, target_t))
        if not feasible or not upgrades_list:
            continue
        delta_t = (delta_acc[0], delta_acc[1], delta_acc[2], delta_acc[3], delta_acc[4])
        if not _within_budget(spent, delta_t, consumer):
            continue
        du_bundle = bundle.synergy_bonus
        for gid, d_mass in group_deltas.items():
            gw = group_weights[gid]
            cm = group_sums[gid]
            du_bundle += gw * (math.log1p(max(0.0, cm + d_mass)) - math.log1p(max(0.0, cm)))
        slope = du_bundle / max(1.0, float(delta_t[0]))
        if du_bundle > 0.0 and slope > best_slope:
            best_slope = slope
            best_choice = (upgrades_list, delta_t, du_bundle)
    return best_choice


def allocate_rd_tiers(  # noqa: C901 - BL-FPMCKP greedy + single-best-upgrade guard
    candidates: Sequence[CompilerCandidate],
    consumer: ConsumerCapabilities,
    *,
    eta_voi: float = 0.25,
    fidelity_fn: FidelityOracle | None = None,
    cost_fn: CostOracle | None = None,
) -> tuple[list[FidelityTier], dict[str, object]]:
    """CA3 Bundle-Lifted, Crowding-Constrained Foveal-Peripheral MCKP (`BL-FPMCKP`).

    Extends cause-factorized SMCKP with:
    1. Foveal media capacity constraint (`consumer.effective_foveal_cap`) preventing
       cross-media visual crowding while keeping overflow candidates at PREVIEW/CLAIM.
    2. Atomic CA3 supersession & cross-modal entity-bridge bundle lifting (Theorem 2).
    3. Single-best feasible non-partner upgrade guard (inspired by the idealized
       single-constraint `0.5 * (1 - 1/e)` guard of Khuller et al., 1999).
    """
    n = len(candidates)
    if n == 0:
        return [], {
            "upgrades_applied": 0,
            "budget_saturated": False,
            "objective_value": 0.0,
            "single_best_override": False,
            "deduplicated_media": 0,
            "bundles_lifted": 0,
            "supersession_bundles": 0,
            "bridge_bundles": 0,
            "foveal_media_used": 0,
            "foveal_media_cap": consumer.effective_foveal_cap,
        }
    deduped, dup_count = _deduplicate_candidate_media(candidates)
    eff_fid: FidelityOracle = _default_fidelity if fidelity_fn is None else fidelity_fn
    eff_cost: CostOracle = _tier_costs if cost_fn is None else cost_fn
    _bid_map, _bkind_map, required_partners, bundles = _build_ca3_bundles(deduped, eta_voi=eta_voi)

    base_tiers: list[FidelityTier] = [TIER_POINTER] * n
    group_ids = [_group_key(c, i) for i, c in enumerate(deduped)]
    group_sums: dict[int, float] = {}
    group_weights: dict[int, float] = {}
    spent = [0, 0, 0, 0, 0]
    for i, cand in enumerate(deduped):
        c0 = _cost_with_foveal(eff_cost, cand, TIER_POINTER)
        for j in range(5):
            spent[j] += c0[j]
        gid = group_ids[i]
        alpha = _item_weight(cand, eta_voi=eta_voi)
        group_sums[gid] = group_sums.get(gid, 0.0) + alpha * eff_fid(cand, TIER_POINTER, consumer)
        group_weights[gid] = max(group_weights.get(gid, 0.0), max(0.25, cand.relevance_score))
    base_spent = (spent[0], spent[1], spent[2], spent[3], spent[4])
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

    # Single-best feasible non-partner upgrade guard (inspired by Khuller et al., 1999;
    # heuristic extension under five simultaneous caps and partner bundles).
    best_single_obj = base_obj
    best_single_choice: tuple[int, FidelityTier, tuple[int, int, int, int, int]] | None = None
    for i, cand in enumerate(deduped):
        if max_tier_for[i] <= TIER_POINTER:
            continue
        partners = required_partners.get(i)
        if partners:
            continue
        c0 = _cost_with_foveal(eff_cost, cand, TIER_POINTER)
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
            cn = _cost_with_foveal(eff_cost, cand, nxt)
            delta = (cn[0] - c0[0], cn[1] - c0[1], cn[2] - c0[2], cn[3] - c0[3], cn[4] - c0[4])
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
            required_partners=required_partners,
            bundles=bundles,
        )
        if choice is None:
            saturated = upgrades > 0 or g_spent[0] >= consumer.max_tokens
            break
        upgrade_list, delta, _du = choice
        for best_i, best_next in upgrade_list:
            cand = deduped[best_i]
            prev_t = tiers[best_i]
            if best_next <= prev_t:
                continue
            alpha = _item_weight(cand, eta_voi=eta_voi)
            d_mass = alpha * (eff_fid(cand, best_next, consumer) - eff_fid(cand, prev_t, consumer))
            tiers[best_i] = best_next
            gid = group_ids[best_i]
            g_sums[gid] = g_sums.get(gid, 0.0) + d_mass
            upgrades += 1
        g_spent = (
            g_spent[0] + delta[0],
            g_spent[1] + delta[1],
            g_spent[2] + delta[2],
            g_spent[3] + delta[3],
            g_spent[4] + delta[4],
        )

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
            base_spent[4] + s_delta[4],
        )
        greedy_obj = best_single_obj
        upgrades = 1
        single_override = True

    sup_count = sum(1 for b in bundles if b.kind == "supersession")
    br_count = sum(1 for b in bundles if b.kind == "entity_bridge")
    return tiers, {
        "upgrades_applied": upgrades,
        "budget_saturated": saturated,
        "spent_tokens": g_spent[0],
        "spent_media": g_spent[1],
        "spent_video": g_spent[2],
        "spent_audio": g_spent[3],
        "foveal_media_used": g_spent[4],
        "foveal_media_cap": consumer.effective_foveal_cap,
        "bundles_lifted": len(bundles),
        "supersession_bundles": sup_count,
        "bridge_bundles": br_count,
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
        bundle_id_by_idx, bundle_kind_by_idx, _req_map, _bundles = _build_ca3_bundles(
            deduped, eta_voi=eta_voi
        )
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
                    bundle_id=bundle_id_by_idx.get(idx - 1),
                    bundle_kind=bundle_kind_by_idx.get(idx - 1, "none"),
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
