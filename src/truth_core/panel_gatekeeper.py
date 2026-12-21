"""Unified Penalized Panel Logistic Gatekeeper & ML Permuted-Null Guard (docs/06 §4 G1-G2)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.core.canonical_models import ZoneType
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.rng_seed import make_rng
from src.features.feature_cache import build_feature_cache
from src.truth_core.null_lab.multiple_testing import purged_embargoed_splits
from src.truth_core.null_lab.scoring_rules import evaluate_probability_forecasts


PANEL_FEATURE_NAMES = [
    "rolling_z_30",
    "rolling_z_100",
    "ema_rate_30",
    "current_gap",
    "delay_ratio",
    "current_streak",
    "carryover_lag1",
    "neighbor_lag1",
    "skip_lag2",
    "calendar_day_match",
]


def build_panel_dataset(
    view: HistoricalView,
    game: GameSpec,
    min_burn_in: int = 100,
    zone: ZoneType = ZoneType.MAIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly point-in-time panel (X, y, draw_seq_arr) where row (t, n) uses ONLY < t."""
    cache = build_feature_cache(view, zone)
    y_mat = cache.y_mat
    t_len, n_pool = y_mat.shape
    p0 = cache.pick_count / n_pool
    geom_mean = (1.0 - p0) / p0
    draws = view.draws

    if t_len <= min_burn_in + 5:
        return (
            np.zeros((0, len(PANEL_FEATURE_NAMES)), dtype=np.float64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )

    n_eval = t_len - min_burn_in
    x_out = np.zeros((n_eval * n_pool, len(PANEL_FEATURE_NAMES)), dtype=np.float64)
    y_out = np.zeros(n_eval * n_pool, dtype=np.int32)
    seq_out = np.zeros(n_eval * n_pool, dtype=np.int32)

    # Maintain strictly past incremental state (gaps, streaks, EMA-30)
    cur_gap = np.zeros(n_pool, dtype=np.float64)
    cur_streak = np.zeros(n_pool, dtype=np.float64)
    ema30 = np.full(n_pool, p0, dtype=np.float64)
    alpha_ema = 2.0 / 31.0

    sd30 = np.sqrt(30.0 * p0 * (1.0 - p0))
    sd100 = np.sqrt(100.0 * p0 * (1.0 - p0))

    row_ptr = 0
    for s in range(t_len):
        if s >= min_burn_in:
            # All features strictly from < s
            c30 = cache.prefix_counts[s] - cache.prefix_counts[s - 30]
            c100 = cache.prefix_counts[s] - cache.prefix_counts[s - 100]
            z30 = (c30 - 30.0 * p0) / max(1e-9, sd30)
            z100 = (c100 - 100.0 * p0) / max(1e-9, sd100)

            prev1 = y_mat[s - 1]
            prev2 = y_mat[s - 2]
            nb1 = np.zeros(n_pool, dtype=np.float64)
            nb1[1:] = np.maximum(nb1[1:], prev1[:-1])
            nb1[:-1] = np.maximum(nb1[:-1], prev1[1:])
            skip2 = ((prev2 == 1) & (prev1 == 0)).astype(np.float64)

            dt = draws[s].draw_date
            cal_set = {dt.month, dt.day}
            cal_match = np.array(
                [1.0 if (cache.min_num + j) in cal_set else 0.0 for j in range(n_pool)],
                dtype=np.float64,
            )

            block = np.column_stack(
                [
                    z30,
                    z100,
                    ema30,
                    cur_gap,
                    cur_gap / geom_mean,
                    cur_streak,
                    prev1.astype(np.float64),
                    nb1,
                    skip2,
                    cal_match,
                ]
            )
            x_out[row_ptr : row_ptr + n_pool] = block
            y_out[row_ptr : row_ptr + n_pool] = y_mat[s]
            seq_out[row_ptr : row_ptr + n_pool] = draws[s].draw_seq
            row_ptr += n_pool

        # Update state AFTER recording draw s features (zero look-ahead)
        ys = y_mat[s].astype(np.float64)
        cur_gap = np.where(ys == 1.0, 0.0, cur_gap + 1.0)
        cur_streak = np.where(ys == 1.0, cur_streak + 1.0, 0.0)
        ema30 = alpha_ema * ys + (1.0 - alpha_ema) * ema30

    return x_out, y_out, seq_out


def _calibrate_draw_intercepts(
    raw_logits: np.ndarray, n_pool: int, pick_count: int
) -> np.ndarray:
    """Solve draw-specific intercept alpha_t so sum_{n=1}^N sigmoid(alpha_t + eta_{t,n}) == k."""
    n_draws = raw_logits.size // n_pool
    eta = raw_logits.reshape(n_draws, n_pool)
    probs = np.empty_like(eta, dtype=np.float64)
    eps = 1e-6
    for i in range(n_draws):
        row = eta[i]

        def _res(a: float) -> float:
            return float(np.sum(np.clip(expit(row + a), eps, 1.0 - eps))) - float(pick_count)

        a_star = float(brentq(_res, -25.0, 25.0, xtol=1e-10, maxiter=100))
        probs[i] = np.clip(expit(row + a_star), eps, 1.0 - eps)
    return probs


def run_panel_logistic_gatekeeper(
    view: HistoricalView,
    game: GameSpec,
    n_splits: int = 3,
    embargo_draws: int = 100,
    c_reg: float = 0.05,
    master_seed: int = 2026122100,
    run_ml_perm_guard: bool = False,
    ml_perm_iters: int = 20,
) -> dict[str, Any]:
    """Run Purged/Embargoed Expanding-Window Panel Logistic Gatekeeper (docs/06 G1-G2)."""
    min_m, max_m, pick_k = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    x_all, y_all, seq_all = build_panel_dataset(view, game, min_burn_in=100)
    if x_all.shape[0] == 0:
        return {"status": "BURN_IN_PENDING"}

    max_seq = int(seq_all.max())
    splits = purged_embargoed_splits(
        total_draws=max_seq,
        n_splits=n_splits,
        embargo_draws=embargo_draws,
        min_train_draws=max(250, int(max_seq * 0.35)),
    )
    if not splits:
        return {"status": "INSUFFICIENT_SPLITS"}

    oos_probs_list: list[np.ndarray] = []
    oos_y_list: list[np.ndarray] = []
    fold_reports: list[dict[str, Any]] = []

    for f_idx, ((tr_lo, tr_hi), (va_lo, va_hi)) in enumerate(splits):
        tr_mask = (seq_all >= tr_lo) & (seq_all <= tr_hi)
        va_mask = (seq_all >= va_lo) & (seq_all <= va_hi)
        if int(np.sum(tr_mask)) < n_pool * 50 or int(np.sum(va_mask)) < n_pool * 10:
            continue

        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_all[tr_mask])
        x_va = scaler.transform(x_all[va_mask])

        clf = LogisticRegression(C=c_reg, max_iter=300, random_state=master_seed + f_idx)
        clf.fit(x_tr, y_all[tr_mask])
        logits_va = clf.decision_function(x_va)
        p_va = _calibrate_draw_intercepts(logits_va, n_pool=n_pool, pick_count=pick_k)
        y_va = y_all[va_mask].reshape(-1, n_pool)

        ev = evaluate_probability_forecasts(
            p_va, y_va, pool_size=n_pool, pick_count=pick_k, bootstrap_iters=200, seed=master_seed + f_idx
        )
        fold_reports.append(
            {
                "fold": f_idx + 1,
                "train_range": [tr_lo, tr_hi],
                "val_range": [va_lo, va_hi],
                "mean_delta_bits": round(ev["mean_delta_bits"], 6),
                "ci95": [round(x, 6) for x in ev["delta_bits_ci95"]],
            }
        )
        oos_probs_list.append(p_va)
        oos_y_list.append(y_va)

    if not oos_probs_list:
        return {"status": "NO_VALID_FOLDS"}

    all_p = np.vstack(oos_probs_list)
    all_y = np.vstack(oos_y_list)
    overall = evaluate_probability_forecasts(
        all_p, all_y, pool_size=n_pool, pick_count=pick_k, bootstrap_iters=400, seed=master_seed
    )

    ml_guard_res = None
    if run_ml_perm_guard:
        # Optional ML Permuted-Null Importance Guard (docs/06 G2)
        rng = make_rng(master_seed, game.game_id, "ml_perm_guard")
        # Subsample last 250 draws for speed
        sub_rows = min(x_all.shape[0], 250 * n_pool)
        x_sub = x_all[-sub_rows:]
        y_sub = y_all[-sub_rows:]
        rf = RandomForestClassifier(
            n_estimators=40, max_depth=4, random_state=master_seed, n_jobs=1
        )
        rf.fit(x_sub, y_sub)
        real_imp = rf.feature_importances_
        perm_imps = np.zeros((ml_perm_iters, x_sub.shape[1]), dtype=np.float64)
        n_sub_draws = sub_rows // n_pool
        y_2d = y_sub.reshape(n_sub_draws, n_pool)
        for r in range(ml_perm_iters):
            y_shuf = np.array([rng.permutation(row) for row in y_2d]).ravel()
            rf_p = RandomForestClassifier(
                n_estimators=25, max_depth=4, random_state=master_seed + 100 + r, n_jobs=1
            )
            rf_p.fit(x_sub, y_shuf)
            perm_imps[r] = rf_p.feature_importances_
        q95 = np.quantile(perm_imps, 0.95, axis=0)
        ml_guard_res = {
            fname: {
                "real_imp": round(float(real_imp[i]), 5),
                "perm_q95": round(float(q95[i]), 5),
                "adjusted_imp": round(float(real_imp[i] - q95[i]), 5),
                "tag": "SIGNAL_ABOVE_Q95" if real_imp[i] > q95[i] else "NOISE_IMPORTANCE",
            }
            for i, fname in enumerate(PANEL_FEATURE_NAMES)
        }

    return {
        "status": "OK",
        "game_id": game.game_id,
        "n_oos_draws": overall["n_draws_evaluated"],
        "mean_delta_bits": round(overall["mean_delta_bits"], 6),
        "total_delta_bits": round(overall["total_delta_bits"], 4),
        "delta_bits_ci95": [round(x, 6) for x in overall["delta_bits_ci95"]],
        "mean_brier": round(overall["mean_brier"], 6),
        "ece_10bin": round(overall["ece_10bin"], 6),
        "verdict": (
            "NO_PREDICTIVE_LIFT_VS_UNIFORM"
            if overall["delta_bits_ci95"][0] <= 0.0
            else "POSITIVE_OOS_BIT_GAIN"
        ),
        "folds": fold_reports,
        "ml_permuted_null_guard": ml_guard_res,
    }
