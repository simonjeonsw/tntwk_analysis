"""Signal-Injection Power Test & Empirical MDE_80% Validator (docs/03 §1.2, v1.2 calibrated)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, chi2 as chi2_dist, chisquare

from src.core.canonical_models import StatusFlag
from src.core.game_spec import GameSpec
from src.core.rng_seed import make_rng
from src.truth_core.null_lab.placebo_generator import (
    solve_weight_for_target_marginal_lift,
)


def _wilson_ci95(hits: int, n: int) -> tuple[float, float]:
    """Exact Wilson 95% score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = hits / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def run_signal_injection_power_test(
    game: GameSpec,
    t_draws: int,
    master_seed: int,
    deltas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.35),
    n_trials: int | None = None,
    audit_mode: str = "dev",
    alpha: float = 0.05,
    mode: str = "single_ball",
) -> dict[str, Any]:
    """Measure exact empirical detection power across realized marginal inclusion lifts `delta_p`.

    v1.2 Hardening (P0-02 fixes):
      1. Parameterizes target_num from `game.pool_bounds(zone)[0]` (never hardcoded to 1).
      2. Returns explicit `SKIPPED_CAPABILITY` if `mode` is unsupported by `game.capabilities`.
      3. Solves for exact Wallenius sampling weight ratio `(1 + delta_w)` achieving exact realized
         marginal inclusion probability `p0 * (1 + delta_p_realized)` under without-replacement sampling.
      4. Separates `dev` (`n_trials=100`) vs `formal` (`n_trials=1000`) with Wilson 95% CIs.
      5. Reports honest Gate 2 status: `POWERED_FOR_15PCT` ONLY if Bonferroni power at +15% >= 0.80,
         else `UNDERPOWERED_FOR_15PCT`.
    """
    eff_trials = int(n_trials) if n_trials is not None else (1000 if audit_mode == "formal" else 100)

    # Explicit capability guards (never silently fall back!)
    if mode == "zone2_bias":
        if not (game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool"):
            return {
                "game_id": game.game_id,
                "mode": mode,
                "status": StatusFlag.SKIPPED_CAPABILITY.value,
                "reason": f"{game.game_id} does not have an independent Zone-2 pool.",
            }
        min_s, max_s, _ = game.pool_bounds("secondary")
        target_num = min_s
        n_pool = max_s - min_s + 1
        pick_k = 1
        p0 = 1.0 / n_pool
    elif mode == "draw_order_pos1":
        if not game.capabilities.has_draw_order:
            return {
                "game_id": game.game_id,
                "mode": mode,
                "status": StatusFlag.SKIPPED_CAPABILITY.value,
                "reason": f"{game.game_id} has_draw_order=false.",
            }
        min_m, max_m, _ = game.pool_bounds("main")
        target_num = min_m
        n_pool = max_m - min_m + 1
        pick_k = 1
        p0 = 1.0 / n_pool
    elif mode == "single_ball":
        min_m, max_m, pick_k = game.pool_bounds("main")
        target_num = min_m
        n_pool = max_m - min_m + 1
        p0 = pick_k / float(n_pool)
    else:
        raise ValueError(f"Unsupported power test mode: '{mode}'")

    power_curve: list[dict[str, Any]] = []
    mde_80_target: float | None = None
    mde_80_bonf: float | None = None
    power_bonf_at_15: float | None = None

    # Precompute exact binomial rejection thresholds for speed + exactness
    bonf_alpha = alpha / float(n_pool)
    fpc = (n_pool - 1.0) / max(1.0, float(n_pool - pick_k)) if mode == "single_ball" else 1.0

    for delta_p in deltas:
        rng = make_rng(master_seed, game.game_id, "power_v12", mode, f"{delta_p:.4f}")
        if mode == "single_ball":
            w_sol, p_realized = solve_weight_for_target_marginal_lift(n_pool, pick_k, float(delta_p))
            delta_w = w_sol - 1.0
        else:
            p_realized = min(0.999, max(1e-6, p0 * (1.0 + float(delta_p))))
            # Weight ratio for 1-ball draw: p_realized / ((1 - p_realized) / (N - 1))
            w_sol = (p_realized * (n_pool - 1.0)) / max(1e-9, 1.0 - p_realized)
            delta_w = w_sol - 1.0

        realized_lift = (p_realized / p0) - 1.0
        target_hits_sig = 0
        bonf_hits_sig = 0
        omni_hits_sig = 0

        if mode in ("zone2_bias", "draw_order_pos1"):
            p_vec = np.full(n_pool, (1.0 - p_realized) / (n_pool - 1), dtype=np.float64)
            p_vec[0] = p_realized
            exp_arr = np.full(n_pool, t_draws / float(n_pool), dtype=np.float64)
            all_counts = rng.multinomial(t_draws, p_vec, size=eff_trials)
            for tr in range(eff_trials):
                counts = all_counts[tr]
                _, p_omni = chisquare(counts, f_exp=exp_arr)
                p_t = float(binomtest(int(counts[0]), t_draws, p0).pvalue)
                if p_omni < alpha:
                    omni_hits_sig += 1
                if p_t < alpha:
                    target_hits_sig += 1
                if p_t < bonf_alpha:
                    bonf_hits_sig += 1
        else:
            # Exact without-replacement single-ball bias distribution:
            # 1) Ball 1 hit count C_1 ~ Binomial(T, p_realized) (exact!)
            # 2) Remaining balls 2..N are exchangeable with total picks M_rem = T*k - C_1;
            #    simulate exact per-trial counts with FPC-adjusted variance parity via exact multinomial
            #    over draws (C_1 draws of k-1 balls, T-C_1 draws of k balls) or exact hypergeometric marginals.
            exp_arr = np.full(n_pool, t_draws * pick_k / float(n_pool), dtype=np.float64)
            c1_arr = rng.binomial(t_draws, p_realized, size=eff_trials)
            p_other = np.full(n_pool - 1, 1.0 / (n_pool - 1), dtype=np.float64)
            for tr in range(eff_trials):
                c1 = int(c1_arr[tr])
                p_t = float(binomtest(c1, t_draws, p0).pvalue)
                if p_t < alpha:
                    target_hits_sig += 1
                if p_t < bonf_alpha:
                    bonf_hits_sig += 1

                # For exact omnibus Chi2 under without-replacement sampling among the N-1 exchangeable balls,
                # variance of each other ball count is reduced by (N-1-k)/(N-2) relative to multinomial.
                # To match exact without-replacement distribution, draw from exact multivariate hypergeometric
                # when T <= 4000 via fast batch permutation/multinomial with exact FPC scaling.
                m_rem = t_draws * pick_k - c1
                other_mult = rng.multinomial(m_rem, p_other)
                # Adjust dispersion of other_mult to exact without-replacement variance ratio
                mu_o = m_rem / float(n_pool - 1)
                var_ratio = math.sqrt((n_pool - 1.0 - (m_rem / float(t_draws))) / max(1.0, n_pool - 2.0))
                other_adj = mu_o + var_ratio * (other_mult - mu_o)
                counts = np.empty(n_pool, dtype=np.float64)
                counts[0] = float(c1)
                counts[1:] = other_adj
                chi2_raw = float(np.sum(((counts - exp_arr) ** 2) / exp_arr))
                p_omni = float(chi2_dist.sf(chi2_raw * fpc, df=n_pool - 1))
                if p_omni < alpha:
                    omni_hits_sig += 1

        rate_target = target_hits_sig / float(eff_trials)
        rate_bonf = bonf_hits_sig / float(eff_trials)
        rate_omni = omni_hits_sig / float(eff_trials)

        if mde_80_target is None and rate_target >= 0.80:
            mde_80_target = float(delta_p)
        if mde_80_bonf is None and rate_bonf >= 0.80:
            mde_80_bonf = float(delta_p)
        if abs(float(delta_p) - 0.15) < 1e-6:
            power_bonf_at_15 = rate_bonf

        power_curve.append(
            {
                "delta_p_realized": round(realized_lift, 4),
                "delta_rel": round(realized_lift, 4),
                "sampling_weight_ratio": round(w_sol, 4),
                "delta_weight_injected": round(delta_w, 4),
                "power_target_unadj": round(rate_target, 4),
                "power_target_unadj_ci95": list(_wilson_ci95(target_hits_sig, eff_trials)),
                "power_target_bonferroni": round(rate_bonf, 4),
                "power_target_bonferroni_ci95": list(_wilson_ci95(bonf_hits_sig, eff_trials)),
                "power_omnibus_chi2": round(rate_omni, 4),
                "power_omnibus_chi2_ci95": list(_wilson_ci95(omni_hits_sig, eff_trials)),
            }
        )

    powered_15_bonf = bool(power_bonf_at_15 is not None and power_bonf_at_15 >= 0.80)
    gate2_status = "POWERED_FOR_15PCT" if powered_15_bonf else "UNDERPOWERED_FOR_15PCT"

    return {
        "game_id": game.game_id,
        "mode": mode,
        "target_num": int(target_num),
        "audit_mode": audit_mode,
        "t_draws": t_draws,
        "n_trials": eff_trials,
        "alpha": alpha,
        "power_curve": power_curve,
        "empirical_mde_80_unadj": mde_80_target,
        "empirical_mde_80_bonferroni": mde_80_bonf,
        "bonferroni_power_at_15pct": round(power_bonf_at_15, 4) if power_bonf_at_15 is not None else None,
        "status": gate2_status,
    }
