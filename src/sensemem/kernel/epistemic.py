"""Pure-kernel Dual-Process Epistemic Control & Conformal Risk Control (`DP-CRC`).

Operationalizes:
- Dual-Process Signal Detection (Yonelinas 2002; Brainerd et al. 2003; Gallo 2004):
  Decouples cue Familiarity (used strictly to trigger retrieval/foveation) from
  verbatim Recollection, Disqualifying Conflict veto, and Index Scope Closure.
- Finite-Sample Conformal Risk Control (Angelopoulos et al., ICLR 2024;
  Cherian, Gibbs & Candes, NeurIPS 2024 conditional stratum reweighting).
- Two-Threshold Bayes Hysteresis Policy (Chow 1970 + Friston et al. 2015 active saccade).

Zero codec, model-weight, prompt, or storage imports belong in this module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

HysteresisAction = Literal["accept", "foveal_saccade", "reject"]


@dataclass(frozen=True, slots=True, kw_only=True)
class DualProcessScores:
    """Decomposed recognition and disqualifying-monitoring signals for one query."""

    familiarity: float
    recollection: float
    disqualifying_conflict: float = 0.0
    scope_closure: float = 0.5
    stratum: str = "default"


@dataclass(frozen=True, slots=True, kw_only=True)
class ConformalCalibration:
    """Result of fitting a finite-sample Conformal Risk Control threshold."""

    lambda_hat: float
    alpha: float
    empirical_far: float
    sample_count: int
    total_accepted: int


def _clamp_unit(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def dual_process_sufficiency(
    scores: DualProcessScores,
    *,
    kappa_disq: float = 1.0,
    kappa_scope: float = 0.25,
) -> float:
    """Compute recollection-based sufficiency `tau` strictly excluding cue Familiarity.

    `tau = s_rec - kappa_disq * s_disq + kappa_scope * s_scope`

    Excluding `scores.familiarity` prevents accessibility-driven false acceptance on
    high-familiarity near-miss lures (Koriat 1993; Brainerd et al. 2003).
    """
    rec = _clamp_unit(scores.recollection)
    disq = _clamp_unit(scores.disqualifying_conflict)
    scope = _clamp_unit(scores.scope_closure)
    return rec - max(0.0, float(kappa_disq)) * disq + max(0.0, float(kappa_scope)) * scope


def calibrate_conformal_risk_threshold(
    cal_scores: Sequence[float],
    cal_false_accepts: Sequence[bool],
    *,
    alpha: float,
    weights: Sequence[float] | None = None,
    w_max: float | None = None,
) -> ConformalCalibration:
    """Compute exact (optionally weighted) CRC threshold bounding false-acceptance risk.

    selecting the smallest `lambda` in the observed score grid (plus `+inf` fallback) such that:
        (sum_j w_j * 1[tau_j >= lambda and FA_j] + w_max) / (sum_j w_j + w_max) <= alpha
    For covariate-only weights `w_j = w(X_j) >= 1` bounded by a known global ceiling `w_max`
    (pass `w_max` explicitly for the strict finite-sample guarantee; defaults to `max(eff_w)`),
    this bounds `E[w_test * ell_test(lambda_hat)] <= alpha * E[w_test]` under exchangeability
    (unweighted `E[ell_test(lambda_hat)] <= alpha` when `w_j == 1`; Angelopoulos et al., ICLR 2024;
    weighted conditional framing following Cherian, Gibbs & Candes, NeurIPS 2024).
    """
    n = len(cal_scores)
    if n != len(cal_false_accepts):
        raise ValueError("cal_scores and cal_false_accepts must have identical length")
    if weights is not None and len(weights) != n:
        raise ValueError("weights must match cal_scores length when provided")
    target_alpha = _clamp_unit(alpha)
    if n == 0:
        return ConformalCalibration(
            lambda_hat=math.inf,
            alpha=target_alpha,
            empirical_far=0.0,
            sample_count=0,
            total_accepted=0,
        )
    eff_w = [1.0] * n if weights is None else [max(0.0, float(w)) for w in weights]
    w_sum = sum(eff_w)
    if w_sum <= 0.0:
        eff_w = [1.0] * n
        w_sum = float(n)
    eff_w_max = max(eff_w) if w_max is None else float(w_max)
    if eff_w_max < max(eff_w):
        raise ValueError("w_max must be at least max(weights)")
    denom = w_sum + eff_w_max

    pairs = sorted(
        (
            (float(s), bool(fa), w)
            for s, fa, w in zip(cal_scores, cal_false_accepts, eff_w, strict=True)
        ),
        key=lambda item: item[0],
    )
    # Candidate thresholds: every unique score and +inf (always abstain).
    thresholds = sorted({p[0] for p in pairs})
    chosen = math.inf
    chosen_far = 0.0
    chosen_acc = 0

    for cand in thresholds:
        fa_w = sum(w for s, fa, w in pairs if s >= cand and fa)
        bound = (fa_w + eff_w_max) / denom
        if bound <= target_alpha + 1e-12:
            chosen = cand
            chosen_acc = sum(1 for s, _fa, _w in pairs if s >= cand)
            chosen_far = sum(1 for s, fa, _w in pairs if s >= cand and fa) / n
            break

    return ConformalCalibration(
        lambda_hat=chosen,
        alpha=target_alpha,
        empirical_far=round(chosen_far, 6),
        sample_count=n,
        total_accepted=chosen_acc,
    )


def select_hysteresis_action(
    tau: float,
    *,
    s_disq: float,
    scope_closed: bool,
    lambda_low: float,
    lambda_hat: float,
    disq_veto: float = 0.65,
) -> HysteresisAction:
    """Two-threshold Chow/DPSD control policy coupling recollection rejection with saccades."""
    disq = _clamp_unit(s_disq)
    if disq >= disq_veto:
        return "reject"
    if tau >= lambda_hat:
        return "accept"
    if tau < lambda_low and scope_closed:
        return "reject"
    return "foveal_saccade"
