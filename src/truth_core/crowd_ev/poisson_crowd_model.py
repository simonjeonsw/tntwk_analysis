"""Multi-Tier Poisson / NB2 GLM Crowd Popularity Regression (docs/04 §3, INV-02)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import statsmodels.api as sm

from src.core.canonical_models import DrawRecord, StatusFlag
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.features.grid_projector import get_official_slip_projection


CROWD_FEATURE_NAMES = [
    "birthday_count",
    "all_birthday",
    "month_count",
    "draw_date_match_count",
    "lucky_count",
    "unlucky_count",
    "consec_pair_count",
    "same_last_digit_max",
    "slip_max_collinear",
    "sum_z",
    "sum_z_sq",
    "carryover_prev1",
    "top5_hot_recent50",
    "top5_cold_recent50",
    "sum_deconv_gamma",
]


def extract_draw_crowd_features(
    draws: tuple[DrawRecord, ...],
    game: GameSpec,
    deconv_gamma: dict[int, float] | None = None,
) -> np.ndarray:
    """Compute strictly point-in-time parameterized crowd feature matrix (T, F)."""
    min_m, max_m, k = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    proj = get_official_slip_projection(game, "main")

    b_lo, b_hi = game.cultural_crowd_priors.birthday_range
    m_lo, m_hi = game.cultural_crowd_priors.month_range
    lucky = set(game.cultural_crowd_priors.lucky_numbers)
    unlucky = set(game.cultural_crowd_priors.unlucky_numbers)

    exp_sum = k * (min_m + max_m) / 2.0
    sd_sum = math.sqrt(k * (n_pool - k) * (n_pool + 1) / 12.0)

    t_len = len(draws)
    feats = np.zeros((t_len, len(CROWD_FEATURE_NAMES)), dtype=np.float64)

    # Track strictly past rolling-50 counts incrementally (zero look-ahead)
    recent_counts = np.zeros(n_pool, dtype=np.int32)
    prev_set: set[int] = set()

    for i, d in enumerate(draws):
        nums = d.main_nums_sorted
        b_cnt = sum(1 for x in nums if b_lo <= x <= b_hi)
        all_b = 1.0 if b_cnt == k else 0.0
        m_cnt = sum(1 for x in nums if m_lo <= x <= m_hi)

        date_vals = {d.draw_date.month, d.draw_date.day, d.draw_date.year % 100}
        date_match = sum(1 for x in nums if x in date_vals)

        l_cnt = sum(1 for x in nums if x in lucky)
        u_cnt = sum(1 for x in nums if x in unlucky)
        consec = sum(1 for a, b in zip(nums[:-1], nums[1:]) if b - a == 1)

        ld_c = np.bincount([x % 10 for x in nums], minlength=10)
        same_ld_max = float(ld_c.max())

        # Official slip collinearity (rows, cols, main/anti diagonals)
        rc = [proj.coords[x] for x in nums]
        r_map: dict[int, int] = {}
        c_map: dict[int, int] = {}
        d1_map: dict[int, int] = {}
        d2_map: dict[int, int] = {}
        for r_i, c_i in rc:
            r_map[r_i] = r_map.get(r_i, 0) + 1
            c_map[c_i] = c_map.get(c_i, 0) + 1
            d1_map[r_i - c_i] = d1_map.get(r_i - c_i, 0) + 1
            d2_map[r_i + c_i] = d2_map.get(r_i + c_i, 0) + 1
        max_col = float(max(max(r_map.values()), max(c_map.values()), max(d1_map.values()), max(d2_map.values())))

        s_z = (sum(nums) - exp_sum) / max(1e-9, sd_sum)
        carry = sum(1 for x in nums if x in prev_set)

        if i >= 50:
            order = np.argsort(recent_counts)
            cold5 = {min_m + int(idx) for idx in order[:5]}
            hot5 = {min_m + int(idx) for idx in order[-5:]}
            hot_cnt = sum(1 for x in nums if x in hot5)
            cold_cnt = sum(1 for x in nums if x in cold5)
        else:
            hot_cnt = 0
            cold_cnt = 0

        sum_gamma = (
            sum(float(deconv_gamma.get(x, 0.0)) for x in nums)
            if deconv_gamma is not None
            else 0.0
        )

        feats[i] = [
            b_cnt,
            all_b,
            m_cnt,
            date_match,
            l_cnt,
            u_cnt,
            consec,
            same_ld_max,
            max_col,
            s_z,
            s_z * s_z,
            carry,
            hot_cnt,
            cold_cnt,
            sum_gamma,
        ]

        # Update strictly past state AFTER computing draw i features
        prev_set = set(nums)
        for x in nums:
            recent_counts[x - min_m] += 1
        if i >= 50:
            for old_x in draws[i - 50].main_nums_sorted:
                recent_counts[old_x - min_m] -= 1

    return feats


def fit_tier1_crowd_glm(
    view: HistoricalView,
    game: GameSpec,
    deconv_gamma: dict[int, float] | None = None,
    min_draw_seq: int = 51,
) -> dict[str, Any]:
    """Fit Poisson / NB2 GLM on 1st-tier winner counts with fixed offset ln(S_t / |Omega|).

    Auto-selects Negative Binomial (NB2) when Cameron-Trivedi overdispersion test p < 0.05.
    """
    if not game.capabilities.has_multi_tier_winners:
        return {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_multi_tier_winners=false",
        }

    draws = view.draws
    if len(draws) < min_draw_seq + 30:
        return {"status": StatusFlag.BURN_IN_PENDING.value, "reason": "Insufficient history."}

    all_feats = extract_draw_crowd_features(draws, game, deconv_gamma=deconv_gamma)
    omega = float(game.total_combinations)

    valid_rows: list[int] = []
    y_t1: list[float] = []
    offsets: list[float] = []

    for i, d in enumerate(draws):
        if d.draw_seq < min_draw_seq:
            continue
        if d.ticket_count_est is None or d.ticket_count_est <= 0:
            continue
        pts = view.prize_tiers_for(d.draw_seq)
        t1 = next((p for p in pts if p.tier_rank == 1), None)
        if t1 is None or t1.winner_count is None:
            continue
        valid_rows.append(i)
        y_t1.append(float(t1.winner_count))
        offsets.append(math.log(float(d.ticket_count_est) / omega))

    if len(valid_rows) < 40:
        return {"status": StatusFlag.BURN_IN_PENDING.value, "reason": f"Only {len(valid_rows)} Tier-1 rows."}

    x_raw = all_feats[valid_rows]
    # Drop zero-variance columns cleanly (e.g., sum_deconv_gamma if None)
    col_std = x_raw.std(axis=0)
    active_cols = [idx for idx, s in enumerate(col_std) if s > 1e-9]
    active_names = ["intercept"] + [CROWD_FEATURE_NAMES[idx] for idx in active_cols]
    x_design = sm.add_constant(x_raw[:, active_cols], has_constant="add")

    y_arr = np.asarray(y_t1, dtype=np.float64)
    off_arr = np.asarray(offsets, dtype=np.float64)

    # 1. Fit Poisson GLM first
    pois_model = sm.GLM(y_arr, x_design, family=sm.families.Poisson(), offset=off_arr)
    pois_res = pois_model.fit(maxiter=100)
    mu_hat = pois_res.mu

    # 2. Cameron-Trivedi (1990) auxiliary overdispersion test:
    # regress ((y - mu)^2 - y) / mu on mu (no intercept)
    aux_y = ((y_arr - mu_hat) ** 2 - y_arr) / np.maximum(1e-6, mu_hat)
    aux_ols = sm.OLS(aux_y, mu_hat[:, None]).fit()
    ct_alpha = float(aux_ols.params[0])
    ct_p = float(aux_ols.pvalues[0])
    overdispersed = (ct_alpha > 0.0) and (ct_p < 0.05)

    selected_family = "Poisson"
    final_res = pois_res
    nb_alpha = 0.0

    if overdispersed:
        nb_alpha = float(min(5.0, max(0.01, ct_alpha)))
        try:
            nb_model = sm.GLM(
                y_arr,
                x_design,
                family=sm.families.NegativeBinomial(alpha=nb_alpha),
                offset=off_arr,
            )
            final_res = nb_model.fit(maxiter=100)
            selected_family = "NB2"
        except Exception:
            final_res = pois_res
            selected_family = "Poisson_Fallback"

    coefs = {}
    for name, b, se, pv in zip(
        active_names, final_res.params, final_res.bse, final_res.pvalues
    ):
        coefs[name] = {
            "beta": round(float(b), 5),
            "se": round(float(se), 5),
            "p_value": round(float(pv), 6),
            "mult_per_unit": round(math.exp(float(b)), 4),
        }

    # Predicted multiplier on training draws: exp(beta0 + x^T beta)
    pred_mult = np.exp(x_design @ final_res.params)

    return {
        "status": StatusFlag.OK.value,
        "game_id": game.game_id,
        "n_draws": len(valid_rows),
        "selected_family": selected_family,
        "cameron_trivedi_alpha": round(ct_alpha, 5),
        "cameron_trivedi_p": round(ct_p, 6),
        "nb2_alpha_used": round(nb_alpha, 5),
        "deviance": round(float(final_res.deviance), 3),
        "null_deviance": round(float(final_res.null_deviance), 3),
        "pseudo_r2_deviance": round(
            1.0 - float(final_res.deviance) / max(1e-9, float(final_res.null_deviance)), 4
        ),
        "coefficients": coefs,
        "causal_draw_date_beta": coefs.get("draw_date_match_count"),
        "pred_multiplier_summary": {
            "min": round(float(np.min(pred_mult)), 4),
            "median": round(float(np.median(pred_mult)), 4),
            "max": round(float(np.max(pred_mult)), 4),
            "mean": round(float(np.mean(pred_mult)), 4),
        },
    }
