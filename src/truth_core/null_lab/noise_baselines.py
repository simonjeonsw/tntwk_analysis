"""Exact Closed-Form Theoretical Noise Baseline Tables per GameSpec (docs/03 §4)."""

from __future__ import annotations

import math
from typing import Any

from scipy.stats import hypergeom, norm

from src.core.game_spec import GameSpec

EULER_GAMMA = 0.5772156649015329


def _binomial_mde(p0: float, t_draws: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Two-sided normal-approx MDE in absolute probability points (percentage points / 100)."""
    if t_draws <= 0 or p0 <= 0.0 or p0 >= 1.0:
        return 1.0
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    return (z_alpha + z_beta) * math.sqrt(p0 * (1.0 - p0) / t_draws)


def compute_pool_noise_baseline(
    pool_size: int, pick_count: int, t_draws: int, label: str = "main"
) -> dict[str, Any]:
    """Compute exact pure-random null expectations for a pool of size N, pick k, T draws."""
    n = int(pool_size)
    k = int(pick_count)
    t = max(1, int(t_draws))
    p1 = k / n
    q1 = 1.0 - p1

    mu1 = t * p1
    sd1 = math.sqrt(t * p1 * q1)
    mu_100 = 100.0 * p1
    sd_100 = math.sqrt(100.0 * p1 * q1)

    # Pairs & triplets (only defined when k >= 2 / k >= 3)
    pairs_info: dict[str, Any] | None = None
    triplets_info: dict[str, Any] | None = None
    if k >= 2:
        n_pairs = math.comb(n, 2)
        p2 = (k * (k - 1)) / (n * (n - 1))
        mu2 = t * p2
        sd2 = math.sqrt(t * p2 * (1.0 - p2))
        pairs_info = {
            "count": n_pairs,
            "p2": p2,
            "expected_cohits": round(mu2, 2),
            "sd_cohits": round(sd2, 2),
            "expected_false_z_gt_2": round(0.04550026 * n_pairs, 1),
        }
    if k >= 3:
        n_triplets = math.comb(n, 3)
        p3 = (k * (k - 1) * (k - 2)) / (n * (n - 1) * (n - 2))
        triplets_info = {
            "count": n_triplets,
            "p3": p3,
            "expected_cohits": round(t * p3, 2),
        }

    # Exact Lag-1 overlap PMF
    lag1_pmf = {
        "0": round(float(hypergeom.pmf(0, n, k, k)), 4),
        "1": round(float(hypergeom.pmf(1, n, k, k)), 4),
    }
    if k >= 2:
        lag1_pmf["2"] = round(float(hypergeom.pmf(2, n, k, k)), 4)
        lag1_pmf["3+"] = round(float(1.0 - hypergeom.cdf(2, n, k, k)), 4)

    mean_gap = q1 / p1
    denom_gap = -math.log(q1)
    e_max_gap_single = (math.log(max(1.0, t * p1)) + EULER_GAMMA) / denom_gap - 0.5
    e_max_gap_all = (math.log(max(1.0, n * t * p1)) + EULER_GAMMA) / denom_gap - 0.5

    # Completed gap >= 30 episodes vs pooled state exposures
    completed_gap30 = t * k * (q1 ** 30)
    pooled_exp_gap30 = completed_gap30 / p1
    se_pooled_gap30 = math.sqrt(p1 * q1 / max(1.0, pooled_exp_gap30))
    se_exact_g30 = math.sqrt(p1 * q1 / max(1.0, completed_gap30))

    mde_unadj = _binomial_mde(p1, t, alpha=0.05, power=0.80)
    mde_bonf = _binomial_mde(p1, t, alpha=0.05 / n, power=0.80)

    return {
        "label": label,
        "pool_size": n,
        "pick_count": k,
        "t_draws": t,
        "p0": round(p1, 6),
        "single_ball_hits": {
            "mean": round(mu1, 1),
            "sd": round(sd1, 1),
            "band_2sd": [round(mu1 - 2 * sd1), round(mu1 + 2 * sd1)],
        },
        "rolling_100_hits": {
            "mean": round(mu_100, 1),
            "sd": round(sd_100, 1),
            "band_2sd": [round(mu_100 - 2 * sd_100), round(mu_100 + 2 * sd_100)],
        },
        "pairs": pairs_info,
        "triplets": triplets_info,
        "lag1_overlap_pmf": lag1_pmf,
        "absence_gaps": {
            "mean_gap": round(mean_gap, 2),
            "expected_max_gap_single": round(e_max_gap_single, 1),
            "expected_max_gap_all": round(e_max_gap_all, 1),
            "completed_episodes_ge_30": round(completed_gap30, 1),
            "pooled_state_exposures_ge_30": round(pooled_exp_gap30, 1),
            "se_pooled_ge_30_pp": round(se_pooled_gap30 * 100.0, 2),
            "se_exact_g30_pp": round(se_exact_g30 * 100.0, 2),
        },
        "mde_80_power": {
            "unadjusted_abs_pp": round(mde_unadj * 100.0, 2),
            "unadjusted_rel_pct": round(100.0 * mde_unadj / p1, 1),
            "bonferroni_abs_pp": round(mde_bonf * 100.0, 2),
            "bonferroni_rel_pct": round(100.0 * mde_bonf / p1, 1),
        },
    }


def compute_game_noise_baselines(game: GameSpec, t_draws: int) -> dict[str, Any]:
    """Compute exact Noise Baseline Banner dict for a GameSpec (main + independent secondary)."""
    min_m, max_m, pick_m = game.pool_bounds("main")
    out: dict[str, Any] = {
        "game_id": game.game_id,
        "total_combinations": game.total_combinations,
        "main": compute_pool_noise_baseline(max_m - min_m + 1, pick_m, t_draws, label="main"),
    }
    if game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool":
        min_s, max_s, pick_s = game.pool_bounds("secondary")
        out["secondary"] = compute_pool_noise_baseline(
            max_s - min_s + 1, pick_s, t_draws, label="secondary"
        )
    return out
