"""Initial Uniformity & Column-Shift Smoke Diagnostics (Gate G8, docs/02 §5)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chisquare

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec


def run_uniformity_smoke_test(
    game_spec: GameSpec, draws: list[DrawRecord]
) -> dict[str, Any]:
    """Run global Chi-Square sanity checks on main and secondary pools (Gate G8).

    Catches catastrophic parsing bugs such as column shifts, off-by-one indexing (count(0) > 0),
    or duplicated columns (p < 1e-9).
    """
    regular = [d for d in draws if not d.is_special_event]
    t_count = len(regular)
    if t_count == 0:
        return {"passed": False, "reason": "No regular draws available."}

    min_m, max_m, pick_m = game_spec.pool_bounds("main")
    n_main = max_m - min_m + 1
    counts_main = np.zeros(n_main, dtype=np.int64)
    out_of_bounds_main = 0

    for d in regular:
        for num in d.main_nums_sorted:
            if min_m <= num <= max_m:
                counts_main[num - min_m] += 1
            else:
                out_of_bounds_main += 1

    total_valid_main = int(counts_main.sum())
    expected_main = np.full(
        n_main, max(1, total_valid_main) / n_main, dtype=np.float64
    )
    # Without-replacement finite-population correction factor (N-1)/(N-k) scales Pearson chi2
    if total_valid_main > 0:
        chi2_raw, _ = chisquare(counts_main, f_exp=expected_main)
    else:
        chi2_raw = float("inf")
    fpc = (n_main - 1.0) / max(1.0, float(n_main - pick_m))
    # Report standard Pearson chi2 (conservative) and FPC-adjusted chi2
    from scipy.stats import chi2 as chi2_dist

    p_main_raw = float(chi2_dist.sf(chi2_raw, df=n_main - 1)) if np.isfinite(chi2_raw) else 0.0
    chi2_fpc = float(chi2_raw * fpc) if np.isfinite(chi2_raw) else float("inf")
    p_main_fpc = float(chi2_dist.sf(chi2_fpc, df=n_main - 1)) if np.isfinite(chi2_fpc) else 0.0

    result: dict[str, Any] = {
        "regular_draw_count": t_count,
        "main_pool": {
            "pool_size": n_main,
            "min_count": int(counts_main.min()),
            "max_count": int(counts_main.max()),
            "expected_per_ball": round(float(expected_main[0]), 2),
            "out_of_bounds": out_of_bounds_main,
            "chi2_raw": round(float(chi2_raw), 4),
            "p_value_raw": p_main_raw,
            "chi2_fpc": round(chi2_fpc, 4),
            "p_value_fpc": p_main_fpc,
        },
        "secondary_pool": None,
    }

    sec_ok = True
    if game_spec.pools.secondary.enabled:
        min_s, max_s, _ = game_spec.pool_bounds("secondary")
        n_sec = max_s - min_s + 1
        counts_sec = np.zeros(n_sec, dtype=np.int64)
        out_of_bounds_sec = 0
        non_null_sec = 0
        for d in regular:
            if d.secondary_num is not None:
                non_null_sec += 1
                if min_s <= d.secondary_num <= max_s:
                    counts_sec[d.secondary_num - min_s] += 1
                else:
                    out_of_bounds_sec += 1
        total_valid_sec = int(counts_sec.sum())
        if non_null_sec > 0:
            if total_valid_sec > 0:
                exp_sec = np.full(n_sec, total_valid_sec / n_sec, dtype=np.float64)
                chi2_s, p_sec = chisquare(counts_sec, f_exp=exp_sec)
            else:
                exp_sec = np.full(n_sec, non_null_sec / n_sec, dtype=np.float64)
                chi2_s, p_sec = float("inf"), 0.0
            sec_ok = (out_of_bounds_sec == 0) and (float(p_sec) >= 1e-9)
            result["secondary_pool"] = {
                "pool_size": n_sec,
                "non_null_count": non_null_sec,
                "min_count": int(counts_sec.min()),
                "max_count": int(counts_sec.max()),
                "expected_per_ball": round(float(exp_sec[0]), 2),
                "out_of_bounds": out_of_bounds_sec,
                "chi2": round(float(chi2_s), 4),
                "p_value": float(p_sec),
            }

    main_ok = (out_of_bounds_main == 0) and (p_main_fpc >= 1e-9)
    result["passed"] = bool(main_ok and sec_ok)
    return result
