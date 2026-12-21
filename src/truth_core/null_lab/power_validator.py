"""Signal-Injection Power Test & Empirical MDE_80% Validator (docs/03 §1.2)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
from scipy.stats import binomtest, chisquare

from src.core.game_spec import GameSpec
from src.truth_core.null_lab.placebo_generator import generate_placebo_history


def run_signal_injection_power_test(
    game: GameSpec,
    t_draws: int,
    master_seed: int,
    deltas: tuple[float, ...] = (0.03, 0.08, 0.15, 0.25),
    n_trials: int = 30,
    alpha: float = 0.05,
    mode: str = "single_ball",
) -> dict[str, Any]:
    """Measure empirical detection power across injected bias magnitudes delta.

    Modes:
      - "single_ball": injects weight (1+delta) on ball 1 in main pool; tests omnibus Chi2 & max-ball Bonferroni.
      - "zone2_bias": (tw_superlotto638) injects (1+delta) on Zone-2 ball 1; tests df=7 Chi2 & Bonferroni.
      - "draw_order_pos1": injects (1+delta) at drop position 1; tests positional Chi2.
    """
    start_dt = date(2005, 1, 1)
    dummy_dates = [start_dt + timedelta(days=3 * i) for i in range(t_draws)]

    min_m, max_m, pick_m = game.pool_bounds("main")
    n_main = max_m - min_m + 1
    p0_main = pick_m / n_main

    power_curve: list[dict[str, Any]] = []
    mde_80_target: float | None = None
    mde_80_bonf: float | None = None

    for delta in deltas:
        target_hits_sig = 0
        bonf_hits_sig = 0
        omni_hits_sig = 0

        for tr in range(n_trials):
            bias_cfg = {"type": mode, "target_num": 1, "delta": float(delta)}
            draws = generate_placebo_history(
                game=game,
                real_dates=dummy_dates,
                master_seed=master_seed,
                stream_idx=int(round(delta * 1000)) * 1000 + tr,
                bias_config=bias_cfg,
            )

            if mode == "zone2_bias" and game.pools.secondary.mode == "independent_pool":
                min_s, max_s, _ = game.pool_bounds("secondary")
                n_s = max_s - min_s + 1
                counts = np.zeros(n_s, dtype=np.int64)
                for d in draws:
                    if d.secondary_num is not None:
                        counts[d.secondary_num - min_s] += 1
                _, p_omni = chisquare(counts, f_exp=np.full(n_s, t_draws / n_s))
                p_target = float(binomtest(int(counts[0]), t_draws, 1.0 / n_s).pvalue)
                if p_omni < alpha:
                    omni_hits_sig += 1
                if p_target < alpha:
                    target_hits_sig += 1
                if p_target < (alpha / n_s):
                    bonf_hits_sig += 1

            elif mode == "draw_order_pos1" and game.capabilities.has_draw_order:
                counts_p1 = np.zeros(n_main, dtype=np.int64)
                for d in draws:
                    if d.main_nums_draw_order:
                        counts_p1[d.main_nums_draw_order[0] - min_m] += 1
                _, p_omni = chisquare(counts_p1, f_exp=np.full(n_main, t_draws / n_main))
                p_target = float(binomtest(int(counts_p1[0]), t_draws, 1.0 / n_main).pvalue)
                if p_omni < alpha:
                    omni_hits_sig += 1
                if p_target < alpha:
                    target_hits_sig += 1
                if p_target < (alpha / n_main):
                    bonf_hits_sig += 1

            else:
                counts = np.zeros(n_main, dtype=np.int64)
                for d in draws:
                    for num in d.main_nums_sorted:
                        counts[num - min_m] += 1
                exp = np.full(n_main, t_draws * pick_m / n_main)
                chi2_raw, _ = chisquare(counts, f_exp=exp)
                from scipy.stats import chi2 as chi2_dist

                fpc = (n_main - 1.0) / max(1.0, float(n_main - pick_m))
                p_omni = float(chi2_dist.sf(chi2_raw * fpc, df=n_main - 1))
                p_target = float(binomtest(int(counts[0]), t_draws, p0_main).pvalue)
                if p_omni < alpha:
                    omni_hits_sig += 1
                if p_target < alpha:
                    target_hits_sig += 1
                if p_target < (alpha / n_main):
                    bonf_hits_sig += 1

        rate_target = target_hits_sig / n_trials
        rate_bonf = bonf_hits_sig / n_trials
        rate_omni = omni_hits_sig / n_trials
        if mde_80_target is None and rate_target >= 0.80:
            mde_80_target = float(delta)
        if mde_80_bonf is None and rate_bonf >= 0.80:
            mde_80_bonf = float(delta)

        power_curve.append(
            {
                "delta_rel": float(delta),
                "power_target_unadj": round(rate_target, 3),
                "power_target_bonferroni": round(rate_bonf, 3),
                "power_omnibus_chi2": round(rate_omni, 3),
            }
        )

    return {
        "game_id": game.game_id,
        "mode": mode,
        "t_draws": t_draws,
        "n_trials": n_trials,
        "alpha": alpha,
        "power_curve": power_curve,
        "empirical_mde_80_unadj": mde_80_target,
        "empirical_mde_80_bonferroni": mde_80_bonf,
        "status": (
            "POWERED"
            if (mde_80_target is not None and mde_80_target <= 0.25)
            else "UNDERPOWERED_AT_CURRENT_T"
        ),
    }
