"""Multi-Tier Poisson / NB2 GLM Crowd Popularity Regression (docs/04 §3, INV-02, v1.2 leak-free)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import statsmodels.api as sm

from src.core.canonical_models import DrawRecord, StatusFlag
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.features.grid_projector import get_official_slip_projection
from src.truth_core.crowd_ev.popularity_deconv import fit_tier_deconvolution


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


def compute_oot_deconv_gamma_series(
    view: HistoricalView,
    game: GameSpec,
    tier_rank: int = 5,
    refit_step: int = 50,
    min_burn_in: int = 150,
    l2_lambda: float = 5.0,
    recency_kappa: float = 0.001,
) -> dict[int, dict[int, float]]:
    """Compute strictly expanding-window (< t) deconvolved gamma_n for every draw_seq in view.

    Eliminates BUG-02 (in-sample target leakage into sum_deconv_gamma): every draw `t`
    only receives a gamma vector fitted on draws strictly earlier than `t` (cutoff_draw_seq <= t).
    """
    if not game.capabilities.has_multi_tier_winners:
        return {}

    draws = view.draws
    all_tiers = [pt for d in draws for pt in view.prize_tiers_for(d.draw_seq)]
    gamma_by_seq: dict[int, dict[int, float]] = {}

    last_refit_idx = -1
    current_gamma: dict[int, float] | None = None

    for idx, d in enumerate(draws):
        if idx < min_burn_in:
            continue
        if current_gamma is None or (idx - last_refit_idx) >= refit_step:
            past_view = HistoricalView(
                game_spec=game,
                draws=draws,
                cutoff_draw_seq=d.draw_seq,  # strict < d.draw_seq!
                prize_tiers=all_tiers,
            )
            fit = fit_tier_deconvolution(
                past_view, game, tier_rank=tier_rank, l2_lambda=l2_lambda, recency_kappa=recency_kappa
            )
            if fit.get("status") == StatusFlag.OK.value:
                current_gamma = fit["gamma_by_number"]
                last_refit_idx = idx
        if current_gamma is not None:
            gamma_by_seq[d.draw_seq] = current_gamma

    return gamma_by_seq


def extract_draw_crowd_features(
    draws: tuple[DrawRecord, ...],
    game: GameSpec,
    deconv_gamma: dict[int, float] | None = None,
    deconv_gamma_by_seq: dict[int, dict[int, float]] | None = None,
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

        if deconv_gamma_by_seq is not None:
            g_map = deconv_gamma_by_seq.get(d.draw_seq)
        else:
            g_map = deconv_gamma
        sum_gamma = sum(float(g_map.get(x, 0.0)) for x in nums) if g_map is not None else 0.0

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
    min_draw_seq: int = 151,
    use_strict_oot_deconv: bool = True,
    refit_step: int = 50,
) -> dict[str, Any]:
    """Fit Poisson / NB2 GLM on 1st-tier winner counts with fixed offset ln(S_t / |Omega|).

    v1.2 Hardening (BUG-02 fix): When `use_strict_oot_deconv=True` (default), `sum_deconv_gamma`
    for draw `t` is computed strictly from `draw_seq < t` via expanding-window deconvolution,
    guaranteeing zero in-sample target leakage (INV-02).
    """
    if not game.capabilities.has_multi_tier_winners:
        return {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_multi_tier_winners=false",
        }

    draws = view.draws
    eff_min_seq = min_draw_seq if use_strict_oot_deconv else min(min_draw_seq, 51)
    if len(draws) < eff_min_seq + 30:
        return {"status": StatusFlag.BURN_IN_PENDING.value, "reason": "Insufficient history."}

    gamma_by_seq: dict[int, dict[int, float]] | None = None
    oot_mode = "NO_DECONV_FEATURE"
    if use_strict_oot_deconv:
        gamma_by_seq = compute_oot_deconv_gamma_series(
            view, game, tier_rank=5, refit_step=refit_step, min_burn_in=max(80, eff_min_seq - 1)
        )
        oot_mode = f"STRICT_EXPANDING_WINDOW_LT_T(refit_step={refit_step})"
    elif deconv_gamma is not None:
        oot_mode = "EXTERNAL_FIXED_GAMMA"

    all_feats = extract_draw_crowd_features(
        draws, game, deconv_gamma=deconv_gamma, deconv_gamma_by_seq=gamma_by_seq
    )
    omega = float(game.total_combinations)

    valid_rows: list[int] = []
    y_t1: list[float] = []
    offsets: list[float] = []

    for i, d in enumerate(draws):
        if d.draw_seq < eff_min_seq:
            continue
        if use_strict_oot_deconv and gamma_by_seq is not None and d.draw_seq not in gamma_by_seq:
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
    col_std = x_raw.std(axis=0)
    active_cols = [idx for idx, s in enumerate(col_std) if s > 1e-9]
    active_names = ["intercept"] + [CROWD_FEATURE_NAMES[idx] for idx in active_cols]
    x_design = sm.add_constant(x_raw[:, active_cols], has_constant="add")

    y_arr = np.asarray(y_t1, dtype=np.float64)
    off_arr = np.asarray(offsets, dtype=np.float64)

    pois_model = sm.GLM(y_arr, x_design, family=sm.families.Poisson(), offset=off_arr)
    pois_res = pois_model.fit(maxiter=100)
    mu_hat = pois_res.mu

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

    coefs: dict[str, dict[str, float]] = {}
    raw_betas: dict[str, float] = {}
    for name, b, se, pv in zip(
        active_names, final_res.params, final_res.bse, final_res.pvalues
    ):
        b_f = float(b)
        raw_betas[name] = b_f
        coefs[name] = {
            "beta": round(b_f, 5),
            "se": round(float(se), 5),
            "p_value": round(float(pv), 6),
            "mult_per_unit": round(math.exp(b_f), 4),
        }

    pred_mult = np.exp(x_design @ final_res.params)

    return {
        "status": StatusFlag.OK.value,
        "game_id": game.game_id,
        "n_draws": len(valid_rows),
        "oot_deconv_mode": oot_mode,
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
        "raw_betas": raw_betas,
        "causal_draw_date_beta": coefs.get("draw_date_match_count"),
        "pred_multiplier_summary": {
            "min": round(float(np.min(pred_mult)), 4),
            "median": round(float(np.median(pred_mult)), 4),
            "max": round(float(np.max(pred_mult)), 4),
            "mean": round(float(np.mean(pred_mult)), 4),
        },
    }


def evaluate_empirical_crowd_log_mult(
    batch_dict: dict[str, np.ndarray],
    game: GameSpec,
    deconv_gamma: dict[int, float] | None,
    fitted_glm_betas: dict[str, float] | None = None,
) -> np.ndarray:
    """Evaluate combo log-popularity M(c) strictly from empirical NB2 GLM + Deconvolution (NO magic numbers!).

    Replaces hardcoded cultural priors in importance_sampler.py (BUG-03 fix).
    """
    min_m, max_m, k = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    m = len(batch_dict["num_sum"])
    nums = np.column_stack([batch_dict[f"n{i}"] for i in range(1, k + 1)]).astype(np.int32)

    log_m = np.zeros(m, dtype=np.float64)

    sum_gamma = np.zeros(m, dtype=np.float64)
    if deconv_gamma:
        lut = np.zeros(max_m + 1, dtype=np.float64)
        for num, g in deconv_gamma.items():
            if 0 <= num <= max_m:
                lut[num] = float(g)
        sum_gamma = lut[nums].sum(axis=1)

    if fitted_glm_betas:
        # Use strictly fitted NB2/Poisson GLM coefficients over Parquet features!
        b = fitted_glm_betas
        b_cnt = batch_dict["birthday_count_1_31"].astype(np.float64)
        all_b = (b_cnt == k).astype(np.float64)
        m_lo, m_hi = game.cultural_crowd_priors.month_range
        m_cnt = ((nums >= m_lo) & (nums <= m_hi)).sum(axis=1).astype(np.float64)
        exp_sum = k * (min_m + max_m) / 2.0
        sd_sum = math.sqrt(k * (n_pool - k) * (n_pool + 1) / 12.0)
        s_z = (batch_dict["num_sum"].astype(np.float64) - exp_sum) / max(1e-9, sd_sum)

        log_m += (
            b.get("birthday_count", 0.0) * b_cnt
            + b.get("all_birthday", 0.0) * all_b
            + b.get("month_count", 0.0) * m_cnt
            + b.get("lucky_count", 0.0) * batch_dict["lucky_count"].astype(np.float64)
            + b.get("unlucky_count", 0.0) * batch_dict["unlucky_count"].astype(np.float64)
            + b.get("consec_pair_count", 0.0) * batch_dict["consec_pair_count"].astype(np.float64)
            + b.get("same_last_digit_max", 0.0) * batch_dict["same_last_digit_max"].astype(np.float64)
            + b.get("slip_max_collinear", 0.0) * batch_dict["slip_max_collinear"].astype(np.float64)
            + b.get("sum_z", 0.0) * s_z
            + b.get("sum_z_sq", 0.0) * (s_z * s_z)
            + b.get("sum_deconv_gamma", 0.0) * sum_gamma
        )
    elif deconv_gamma:
        # Pure empirical deconvolution fallback (no contradictory hardcoded cultural priors!)
        log_m += sum_gamma

    return np.clip(log_m, -3.5, 3.5)
