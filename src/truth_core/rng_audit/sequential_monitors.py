"""Anytime-Valid Sequential Monitors: Beta-Binomial e-process, Betting Martingale, SPRT, CUSUM, Pettitt (docs/03 §3.1-3.2, ADR-005)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import betaln


def beta_binomial_eprocess(
    y_seq: np.ndarray, p0: float, kappa: float = 20.0
) -> dict[str, Any]:
    """Closed-form Beta-Binomial Universal Mixture e-process (default per ADR-005).

    Strictly positive, exact test martingale under H0: E[E_tau] <= 1 at any stopping time tau.
    """
    y = np.asarray(y_seq, dtype=np.float64)
    t_arr = np.arange(1, y.size + 1, dtype=np.float64)
    c_arr = np.cumsum(y)

    a = kappa * p0
    b = kappa * (1.0 - p0)
    log_b0 = float(betaln(a, b))
    log_num = betaln(a + c_arr, b + (t_arr - c_arr)) - log_b0
    log_den = c_arr * math.log(p0) + (t_arr - c_arr) * math.log(1.0 - p0)
    log_e = np.clip(log_num - log_den, -500.0, 500.0)
    e_vals = np.exp(log_e)

    current_e = float(e_vals[-1]) if e_vals.size else 1.0
    max_e = float(np.max(e_vals)) if e_vals.size else 1.0
    max_t = int(np.argmax(e_vals) + 1) if e_vals.size else 0
    return {
        "current_e": current_e,
        "max_e": max_e,
        "max_e_draw_idx": max_t,
        "status": _watchdog_status(max_e),
    }


def bounded_betting_martingale_eprocess(
    y_seq: np.ndarray,
    p0: float,
    n_grid: int = 11,
) -> dict[str, Any]:
    """Bounded Betting Martingale with strict non-negativity domain lambda in [-0.5*p0, +0.5*p0].

    Since [-0.5*p0, +0.5*p0] is strictly inside [-p0, 1 - p0], every factor
    1 + lambda * (y - p0) / (p0 * (1 - p0)) is strictly > 0.
    """
    y = np.asarray(y_seq, dtype=np.float64)
    if y.size == 0:
        return {"current_e": 1.0, "max_e": 1.0, "status": "GREEN"}
    lam_max = min(0.5 * p0, 0.5 * (1.0 - p0))
    lambdas = np.linspace(-lam_max, lam_max, n_grid)
    denom = p0 * (1.0 - p0)
    # shape (n_grid, T)
    factors = 1.0 + lambdas[:, None] * ((y[None, :] - p0) / denom)
    if np.any(factors <= 0.0):
        raise ValueError("Non-negativity violation in bounded betting martingale.")
    log_cum = np.cumsum(np.log(factors), axis=1)
    # Log-mean-exp over uniform prior across grid
    m_shift = np.max(log_cum, axis=0)
    e_vals = np.exp(m_shift) * np.mean(np.exp(log_cum - m_shift[None, :]), axis=0)
    max_e = float(np.max(e_vals))
    return {
        "current_e": float(e_vals[-1]),
        "max_e": max_e,
        "status": _watchdog_status(max_e),
    }


def _watchdog_status(max_e: float) -> str:
    if max_e >= 100.0:
        return "RED"
    if max_e >= 10.0:
        return "AMBER"
    return "GREEN"


def run_pool_eprocess_watchdog(
    y_matrix: np.ndarray,
    min_num: int,
    pick_count: int,
    kappa: float = 20.0,
) -> dict[str, Any]:
    """Run anytime-valid Beta-Binomial e-process across every ball in a pool."""
    t_draws, n_pool = y_matrix.shape
    p0 = pick_count / n_pool
    per_ball: dict[int, dict[str, Any]] = {}
    max_all_e = 1.0
    worst_ball = min_num
    amber_balls: list[int] = []
    red_balls: list[int] = []

    for idx in range(n_pool):
        ball = min_num + idx
        res = beta_binomial_eprocess(y_matrix[:, idx], p0=p0, kappa=kappa)
        per_ball[ball] = res
        if res["max_e"] > max_all_e:
            max_all_e = res["max_e"]
            worst_ball = ball
        if res["status"] == "RED":
            red_balls.append(ball)
        elif res["status"] == "AMBER":
            amber_balls.append(ball)

    return {
        "t_draws": t_draws,
        "pool_size": n_pool,
        "p0": round(p0, 6),
        "overall_status": _watchdog_status(max_all_e),
        "max_e_value": round(max_all_e, 4),
        "max_e_ball": worst_ball,
        "amber_balls": amber_balls,
        "red_balls": red_balls,
        "top5_balls": sorted(
            [(b, round(v["max_e"], 3), round(v["current_e"], 3)) for b, v in per_ball.items()],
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
    # O(T log T) exact calculation using average ranks:
    # U_{k,T} = 2 * sum_{i=1}^k R_i - k * (T + 1), mathematically identical to sum_{i<=k} sum_{j>k} sgn(x_i - x_j)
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
        "change_point_idx": best_idx + 1,  # 1-based draw index
        "p_value": round(p_val, 6),
        "significant_005": bool(p_val < 0.05),
    }
