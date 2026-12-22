"""Anytime-Valid Sequential Monitors: Pool-Adjusted Beta-Binomial e-process, SPRT, CUSUM, Pettitt (v1.2 hardened)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import betaln


def beta_binomial_eprocess_series(
    y_seq: np.ndarray, p0: float, kappa: float = 20.0
) -> np.ndarray:
    """Return full time-series of Beta-Binomial Universal Mixture e-values E_1..E_T."""
    y = np.asarray(y_seq, dtype=np.float64)
    if y.size == 0:
        return np.ones(1, dtype=np.float64)
    t_arr = np.arange(1, y.size + 1, dtype=np.float64)
    c_arr = np.cumsum(y)

    a = kappa * p0
    b = kappa * (1.0 - p0)
    log_b0 = float(betaln(a, b))
    log_num = betaln(a + c_arr, b + (t_arr - c_arr)) - log_b0
    log_den = c_arr * math.log(p0) + (t_arr - c_arr) * math.log(1.0 - p0)
    log_e = np.clip(log_num - log_den, -500.0, 500.0)
    return np.exp(log_e)


def beta_binomial_eprocess(
    y_seq: np.ndarray, p0: float, kappa: float = 20.0
) -> dict[str, Any]:
    """Closed-form Beta-Binomial Universal Mixture e-process (default per ADR-005).

    Strictly positive, exact test martingale under H0: E[E_tau] <= 1 at any stopping time tau.
    """
    e_vals = beta_binomial_eprocess_series(y_seq, p0=p0, kappa=kappa)
    current_e = float(e_vals[-1])
    max_e = float(np.max(e_vals))
    max_t = int(np.argmax(e_vals) + 1)
    return {
        "current_e": current_e,
        "max_e": max_e,
        "max_e_draw_idx": max_t,
        "status": _watchdog_status(current_e),
        "historical_status": _watchdog_status(max_e),
    }


def bounded_betting_martingale_eprocess(
    y_seq: np.ndarray,
    p0: float,
    n_grid: int = 11,
) -> dict[str, Any]:
    """Bounded Betting Martingale with strict non-negativity domain lambda in [-0.5*p0, +0.5*p0]."""
    y = np.asarray(y_seq, dtype=np.float64)
    if y.size == 0:
        return {"current_e": 1.0, "max_e": 1.0, "status": "GREEN"}
    lam_max = min(0.5 * p0, 0.5 * (1.0 - p0))
    lambdas = np.linspace(-lam_max, lam_max, n_grid)
    denom = p0 * (1.0 - p0)
    factors = 1.0 + lambdas[:, None] * ((y[None, :] - p0) / denom)
    if np.any(factors <= 0.0):
        raise ValueError("Non-negativity violation in bounded betting martingale.")
    log_cum = np.cumsum(np.log(factors), axis=1)
    m_shift = np.max(log_cum, axis=0)
    e_vals = np.exp(m_shift) * np.mean(np.exp(log_cum - m_shift[None, :]), axis=0)
    max_e = float(np.max(e_vals))
    return {
        "current_e": float(e_vals[-1]),
        "max_e": max_e,
        "status": _watchdog_status(float(e_vals[-1])),
        "historical_status": _watchdog_status(max_e),
    }


def _watchdog_status(e_val: float, amber_thresh: float = 10.0, red_thresh: float = 100.0) -> str:
    if e_val >= red_thresh:
        return "RED"
    if e_val >= amber_thresh:
        return "AMBER"
    return "GREEN"


def run_pool_eprocess_watchdog(
    y_matrix: np.ndarray,
    min_num: int,
    pick_count: int,
    kappa: float = 20.0,
    recent_window: int = 200,
) -> dict[str, Any]:
    """Pool-level multiplicity-controlled Beta-Binomial e-process Watchdog (P0-03 & BUG-06 fixed!).

    Key v1.2 guarantees:
      1. Exact Global Pool Mixture e-process: E_bar_t = (1/N) * sum_{n=1}^N E_t^(n), preserving
         E_{H0}[E_bar_tau] <= 1 at AMBER >= 10 (alpha=0.10) and RED >= 100 (alpha=0.01) across all N balls.
      2. Bonferroni-scaled single-ball thresholds: AMBER >= 10*N, RED >= 100*N.
      3. Eliminates Sticky Alarm (BUG-06): tracks `current_e` at latest draw T, `historical_supremum_e`
         over 1..T, AND a rolling `recent_era_eprocess` over the latest `recent_window` draws.
      4. Separates `unadjusted_candidate_balls` (single-ball E >= 10) from `pool_level_alert_status`.
    """
    t_draws, n_pool = y_matrix.shape
    p0 = pick_count / float(n_pool)

    e_mat = np.zeros((t_draws, n_pool), dtype=np.float64)
    per_ball: dict[int, dict[str, Any]] = {}
    for idx in range(n_pool):
        ball = min_num + idx
        e_series = beta_binomial_eprocess_series(y_matrix[:, idx], p0=p0, kappa=kappa)
        e_mat[:, idx] = e_series
        per_ball[ball] = {
            "current_e": float(e_series[-1]),
            "max_e": float(np.max(e_series)),
            "max_e_draw_idx": int(np.argmax(e_series) + 1),
        }

    # Global Pool Mixture e-process: exact anytime-valid multiplicity control across all N balls!
    pool_mix_series = np.mean(e_mat, axis=1)
    pool_mix_current = float(pool_mix_series[-1]) if t_draws > 0 else 1.0
    pool_mix_sup = float(np.max(pool_mix_series)) if t_draws > 0 else 1.0
    pool_mix_sup_idx = int(np.argmax(pool_mix_series) + 1) if t_draws > 0 else 0

    # Recent-era rolling e-process (last `recent_window` draws) to detect active physical machine drift
    rec_slice = y_matrix[-recent_window:] if t_draws > recent_window else y_matrix
    rec_t = rec_slice.shape[0]
    rec_e_mat = np.column_stack(
        [beta_binomial_eprocess_series(rec_slice[:, idx], p0=p0, kappa=kappa) for idx in range(n_pool)]
    ) if rec_t > 0 else np.ones((1, n_pool))
    rec_mix_series = np.mean(rec_e_mat, axis=1)
    rec_mix_current = float(rec_mix_series[-1])
    rec_mix_sup = float(np.max(rec_mix_series))

    # Max single-ball current and historical supremum
    max_hist_ball = max(per_ball.keys(), key=lambda b: per_ball[b]["max_e"])
    max_hist_e = per_ball[max_hist_ball]["max_e"]
    max_curr_ball = max(per_ball.keys(), key=lambda b: per_ball[b]["current_e"])
    max_curr_e = per_ball[max_curr_ball]["current_e"]

    # Pool-level alert thresholds:
    # - Mixture e-process >= 10 (AMBER) / >= 100 (RED)
    # - OR Bonferroni-scaled max single ball >= 10*N (AMBER) / >= 100*N (RED)
    bonf_amber = 10.0 * n_pool
    bonf_red = 100.0 * n_pool

    def _pool_status_from_metrics(mix_e: float, max_ball_e: float) -> str:
        if mix_e >= 100.0 or max_ball_e >= bonf_red:
            return "RED"
        if mix_e >= 10.0 or max_ball_e >= bonf_amber:
            return "AMBER"
        return "GREEN"

    # Live status uses CURRENT pool mixture + RECENT-ERA pool mixture (no 20-year-old sticky alarm!)
    live_mix_e = max(pool_mix_current, rec_mix_current)
    pool_level_alert_status = _pool_status_from_metrics(live_mix_e, max_curr_e)
    historical_pool_alert_status = _pool_status_from_metrics(pool_mix_sup, max_hist_e)

    # Separate unadjusted single-ball candidates from Bonferroni-adjusted pool alerts
    unadj_amber_hist = [b for b, v in per_ball.items() if 10.0 <= v["max_e"] < 100.0]
    unadj_red_hist = [b for b, v in per_ball.items() if v["max_e"] >= 100.0]
    unadj_amber_curr = [b for b, v in per_ball.items() if v["current_e"] >= 10.0]
    pool_adj_amber = [b for b, v in per_ball.items() if bonf_amber <= v["current_e"] < bonf_red]
    pool_adj_red = [b for b, v in per_ball.items() if v["current_e"] >= bonf_red]

    return {
        "t_draws": t_draws,
        "pool_size": n_pool,
        "p0": round(p0, 6),
        "overall_status": pool_level_alert_status,
        "pool_level_alert_status": pool_level_alert_status,
        "historical_pool_alert_status": historical_pool_alert_status,
        "pool_mixture_e_current": round(pool_mix_current, 4),
        "pool_mixture_e_historical_sup": round(pool_mix_sup, 4),
        "pool_mixture_e_historical_sup_idx": pool_mix_sup_idx,
        "recent_era_window": int(rec_t),
        "recent_era_pool_mixture_e_current": round(rec_mix_current, 4),
        "recent_era_pool_mixture_e_sup": round(rec_mix_sup, 4),
        "bonferroni_amber_threshold": round(bonf_amber, 1),
        "bonferroni_red_threshold": round(bonf_red, 1),
        "current_max_e_value": round(max_curr_e, 4),
        "current_max_e_ball": max_curr_ball,
        "max_e_value": round(max_hist_e, 4),
        "max_e_ball": max_hist_ball,
        "historical_supremum_e_value": round(max_hist_e, 4),
        "historical_supremum_e_ball": max_hist_ball,
        "amber_balls": pool_adj_amber,
        "red_balls": pool_adj_red,
        "unadjusted_candidate_balls": {
            "current_e_ge_10": unadj_amber_curr,
            "historical_sup_e_10_to_100": unadj_amber_hist,
            "historical_sup_e_ge_100": unadj_red_hist,
        },
        "top5_balls": sorted(
            [
                (b, round(v["max_e"], 3), round(v["current_e"], 3), v["max_e_draw_idx"])
                for b, v in per_ball.items()
            ],
            key=lambda x: x[1],
            reverse=True,
        )[:5],
    }


def sprt_bernoulli(
    y_seq: np.ndarray,
    p0: float,
    rel_delta: float = 0.20,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> dict[str, Any]:
    """Two-sided Sequential Probability Ratio Test against p1 = p0 * (1 ± rel_delta)."""
    y = np.asarray(y_seq, dtype=np.float64)
    bound_a = math.log((1.0 - beta) / alpha)
    bound_b = math.log(beta / (1.0 - alpha))

    out: dict[str, Any] = {"bound_A": round(bound_a, 4), "bound_B": round(bound_b, 4)}
    for direction, sign in (("high", +1.0), ("low", -1.0)):
        p1 = min(0.999, max(1e-6, p0 * (1.0 + sign * rel_delta)))
        llr_step = y * math.log(p1 / p0) + (1.0 - y) * math.log((1.0 - p1) / (1.0 - p0))
        cum_llr = np.cumsum(llr_step)
        cross_a = np.where(cum_llr >= bound_a)[0]
        cross_b = np.where(cum_llr <= bound_b)[0]
        decision = "CONTINUE"
        stop_t = None
        if cross_a.size > 0 and (cross_b.size == 0 or cross_a[0] < cross_b[0]):
            decision = "REJECT_H0"
            stop_t = int(cross_a[0] + 1)
        elif cross_b.size > 0:
            decision = "ACCEPT_H0"
            stop_t = int(cross_b[0] + 1)
        out[direction] = {
            "p1": round(p1, 6),
            "final_llr": round(float(cum_llr[-1]), 4) if cum_llr.size else 0.0,
            "max_llr": round(float(np.max(cum_llr)), 4) if cum_llr.size else 0.0,
            "decision": decision,
            "stop_draw_idx": stop_t,
        }
    return out


def tabular_cusum(
    series: np.ndarray,
    mean_0: float,
    std_0: float,
    k_slack: float = 0.5,
    h_threshold: float = 5.0,
) -> dict[str, Any]:
    """Two-sided Tabular CUSUM drift monitor on standardized series."""
    x = np.asarray(series, dtype=np.float64)
    if x.size == 0 or std_0 <= 0:
        return {"max_c_pos": 0.0, "max_c_neg": 0.0, "alarm": False}
    z = (x - mean_0) / std_0
    c_pos = np.zeros(x.size, dtype=np.float64)
    c_neg = np.zeros(x.size, dtype=np.float64)
    for t in range(x.size):
        prev_p = c_pos[t - 1] if t > 0 else 0.0
        prev_n = c_neg[t - 1] if t > 0 else 0.0
        c_pos[t] = max(0.0, prev_p + (z[t] - k_slack))
        c_neg[t] = max(0.0, prev_n + (-z[t] - k_slack))
    max_p = float(np.max(c_pos))
    max_n = float(np.max(c_neg))
    return {
        "max_c_pos": round(max_p, 4),
        "max_c_pos_idx": int(np.argmax(c_pos) + 1),
        "max_c_neg": round(max_n, 4),
        "max_c_neg_idx": int(np.argmax(c_neg) + 1),
        "threshold_h": h_threshold,
        "alarm": bool(max_p >= h_threshold or max_n >= h_threshold),
    }


def pettitt_change_point_test(series: np.ndarray) -> dict[str, Any]:
    """Pettitt (1979) non-parametric change-point test with explicit min(1.0, ...) p-value cap."""
    x = np.asarray(series, dtype=np.float64)
    t = x.size
    if t < 5:
        return {"K_T": 0.0, "change_point_idx": 0, "p_value": 1.0}
    from scipy.stats import rankdata

    ranks = rankdata(x, method="average")
    k_arr = np.arange(1, t, dtype=np.float64)
    u_vals = 2.0 * np.cumsum(ranks[:-1]) - k_arr * (t + 1.0)
    abs_u = np.abs(u_vals)
    best_idx = int(np.argmax(abs_u))
    k_stat = float(abs_u[best_idx])
    p_val = min(1.0, 2.0 * math.exp((-6.0 * (k_stat ** 2)) / (float(t ** 3) + float(t ** 2))))
    return {
        "K_T": round(k_stat, 2),
        "change_point_idx": best_idx + 1,
        "p_value": round(p_val, 6),
        "significant_005": bool(p_val < 0.05),
    }
