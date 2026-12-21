"""Exact Lag 1-5 Hypergeometric Overlap & Miller-Madow Mutual Information (docs/03 §3.4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import chisquare, hypergeom

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec
from src.core.rng_seed import make_rng


def lag_hypergeometric_overlap_audit(
    game: GameSpec,
    draws: list[DrawRecord],
    max_lag: int = 5,
) -> dict[str, Any]:
    """Compare empirical Lag-L overlap distributions against exact Hypergeometric PMF."""
    regular = [d for d in draws if not d.is_special_event]
    min_m, max_m, k = game.pool_bounds("main")
    n = max_m - min_m + 1
    masks = [d.main_bitmask_u64 for d in regular]
    t = len(masks)

    # Exact PMF grouped into bins: 0, 1, 2, 3+ (ensures expected count >= 5)
    exact_pmf = np.array(
        [
            float(hypergeom.pmf(0, n, k, k)),
            float(hypergeom.pmf(1, n, k, k)),
            float(hypergeom.pmf(2, n, k, k)),
            float(1.0 - hypergeom.cdf(2, n, k, k)),
        ],
        dtype=np.float64,
    )
    expected_mean = float(k * k) / float(n)

    results: dict[str, Any] = {
        "expected_mean_overlap": round(expected_mean, 4),
        "exact_pmf_0_1_2_3p": [round(float(x), 4) for x in exact_pmf],
        "lags": {},
    }

    for lag in range(1, max_lag + 1):
        if t <= lag + 10:
            continue
        overlaps = np.array(
            [(masks[i] & masks[i - lag]).bit_count() for i in range(lag, t)],
            dtype=np.int32,
        )
        obs = np.array(
            [
                int(np.sum(overlaps == 0)),
                int(np.sum(overlaps == 1)),
                int(np.sum(overlaps == 2)),
                int(np.sum(overlaps >= 3)),
            ],
            dtype=np.float64,
        )
        exp = exact_pmf * float(overlaps.size)
        chi2_stat, p_val = chisquare(obs, f_exp=exp)
        results["lags"][f"lag_{lag}"] = {
            "n_pairs": int(overlaps.size),
            "observed_mean": round(float(np.mean(overlaps)), 4),
            "obs_counts_0_1_2_3p": [int(x) for x in obs],
            "exp_counts_0_1_2_3p": [round(float(x), 1) for x in exp],
            "chi2": round(float(chi2_stat), 4),
            "p_value": round(float(p_val), 6),
        }
    return results


def miller_madow_mutual_info(x: np.ndarray, y: np.ndarray) -> float:
    """Miller-Madow bias-corrected discrete Mutual Information (in nats, floored at 0)."""
    x_arr = np.asarray(x, dtype=np.int64)
    y_arr = np.asarray(y, dtype=np.int64)
    n = x_arr.size
    if n < 5:
        return 0.0

    _, x_inv = np.unique(x_arr, return_inverse=True)
    _, y_inv = np.unique(y_arr, return_inverse=True)
    mx = int(x_inv.max()) + 1
    my = int(y_inv.max()) + 1

    joint = np.zeros((mx, my), dtype=np.float64)
    np.add.at(joint, (x_inv, y_inv), 1.0)
    px = joint.sum(axis=1) / n
    py = joint.sum(axis=0) / n
    pxy = joint / n

    nz = pxy > 0
    mi_mle = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])))
    m_xy = int(np.sum(nz))
    m_x = int(np.sum(px > 0))
    m_y = int(np.sum(py > 0))
    bias = (m_xy - m_x - m_y + 1) / (2.0 * n)
    return max(0.0, mi_mle - bias)


def macro_lag_mutual_info_audit(
    game: GameSpec,
    draws: list[DrawRecord],
    master_seed: int,
    n_perms: int = 200,
) -> dict[str, Any]:
    """Evaluate Miller-Madow MI at Lag 1 on discretized draw sum, odd-count & secondary ball."""
    regular = [d for d in draws if not d.is_special_event]
    if len(regular) < 30:
        return {}

    sums = np.array([sum(d.main_nums_sorted) for d in regular], dtype=np.float64)
    sum_bins = np.digitize(sums, np.quantile(sums, [0.2, 0.4, 0.6, 0.8]))
    odds = np.array([sum(x & 1 for x in d.main_nums_sorted) for d in regular], dtype=np.int64)

    series_map: dict[str, np.ndarray] = {
        "sum_quintile": sum_bins,
        "odd_count": odds,
    }
    if game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool":
        sec = np.array([d.secondary_num or 0 for d in regular], dtype=np.int64)
        series_map["zone2_ball"] = sec

    rng = make_rng(master_seed, game.game_id, "mi_perm")
    out: dict[str, Any] = {}
    for name, seq in series_map.items():
        x = seq[:-1]
        y = seq[1:]
        obs_mi = miller_madow_mutual_info(x, y)
        perm_mis = np.empty(n_perms, dtype=np.float64)
        for b in range(n_perms):
            perm_mis[b] = miller_madow_mutual_info(x, rng.permutation(y))
        p_perm = float((1 + int(np.sum(perm_mis >= obs_mi))) / (1 + n_perms))
        out[name] = {
            "mi_mm_nats": round(obs_mi, 6),
            "perm_mean_nats": round(float(np.mean(perm_mis)), 6),
            "p_perm": round(p_perm, 4),
        }
    return out
