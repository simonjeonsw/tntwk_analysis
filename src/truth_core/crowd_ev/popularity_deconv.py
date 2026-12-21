"""4th/5th-Tier Individual-Number Popularity Deconvolution (docs/04 §4, INV-02)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from src.core.canonical_models import StatusFlag
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.truth_core.crowd_ev.split_payout_ev import exact_tier_probability


def _draw_structural_controls(view: HistoricalView, draw_indices: list[int]) -> np.ndarray:
    """Compute point-in-time structural controls u_t = [consec_pairs, same_last_max, date_matches]."""
    draws = view.draws
    controls = np.zeros((len(draw_indices), 3), dtype=np.float64)
    for row_i, d_idx in enumerate(draw_indices):
        d = draws[d_idx]
        nums = d.main_nums_sorted
        consec = sum(1 for a, b in zip(nums[:-1], nums[1:]) if b - a == 1)
        ld_counts = np.bincount([x % 10 for x in nums], minlength=10)
        same_ld_max = int(ld_counts.max())
        date_set = {d.draw_date.month, d.draw_date.day, d.draw_date.year % 100}
        date_matches = sum(1 for x in nums if x in date_set)
        controls[row_i, 0] = consec
        controls[row_i, 1] = same_ld_max
        controls[row_i, 2] = date_matches
    return controls


def fit_tier_deconvolution(
    view: HistoricalView,
    game: GameSpec,
    tier_rank: int,
    l2_lambda: float = 5.0,
    recency_kappa: float = 0.001,
    include_controls: bool = True,
    method: str = "ridge_log_ratio",
) -> dict[str, Any]:
    """Fit constrained individual-number log-popularity gamma_n (sum(gamma_n) == 0) strictly on HistoricalView.

    Methods:
      - "ridge_log_ratio": Weighted constrained Ridge OLS on z_{t,r} = ln(W_{t,r} / (S_t * p0_r)).
      - "poisson_glm_l2": L2-penalized Poisson GLM with fixed offset ln(S_t * p0_r) for sparse tiers.
    """
    if not game.capabilities.has_multi_tier_winners:
        return {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_multi_tier_winners=false",
        }

    tier_spec = next((t for t in game.prize_tiers if t.tier_rank == tier_rank), None)
    if tier_spec is None:
        return {"status": StatusFlag.DEGRADED_METADATA.value, "reason": f"tier_rank={tier_rank} undefined"}

    p0_r = exact_tier_probability(game, tier_spec.match_rule_code)
    min_m, max_m, _ = game.pool_bounds("main")
    n_pool = max_m - min_m + 1

    draws = view.draws
    y_mat = view.to_binary_matrix()  # (T, N)

    valid_idx: list[int] = []
    w_counts: list[float] = []
    expected_counts: list[float] = []
    ages: list[int] = []

    latest_seq = draws[-1].draw_seq if draws else 0
    for i, d in enumerate(draws):
        if d.ticket_count_est is None or d.ticket_count_est <= 0:
            continue
        pts = view.prize_tiers_for(d.draw_seq)
        pt = next((p for p in pts if p.tier_rank == tier_rank), None)
        if pt is None or pt.winner_count is None:
            continue
        if method == "ridge_log_ratio" and pt.winner_count <= 0:
            continue
        valid_idx.append(i)
        w_counts.append(float(pt.winner_count))
        expected_counts.append(float(d.ticket_count_est) * p0_r)
        ages.append(latest_seq - d.draw_seq)

    if len(valid_idx) < n_pool + 10:
        return {
            "status": StatusFlag.BURN_IN_PENDING.value,
            "reason": f"Only {len(valid_idx)} valid draws for tier {tier_rank} deconvolution.",
        }

    x_bin = y_mat[valid_idx].astype(np.float64)  # (M, N)
    w_obs = np.asarray(w_counts, dtype=np.float64)
    mu_0 = np.asarray(expected_counts, dtype=np.float64)
    sample_w = np.exp(-recency_kappa * np.asarray(ages, dtype=np.float64))
    sample_w /= np.mean(sample_w)

    if include_controls:
        u_ctrl = _draw_structural_controls(view, valid_idx)
        u_mean = u_ctrl.mean(axis=0)
        u_std = np.where(u_ctrl.std(axis=0) > 1e-9, u_ctrl.std(axis=0), 1.0)
        u_norm = (u_ctrl - u_mean) / u_std
    else:
        u_norm = np.zeros((len(valid_idx), 0), dtype=np.float64)

    n_ctrl = u_norm.shape[1]

    if method == "poisson_glm_l2":
        log_offset = np.log(np.maximum(1e-9, mu_0))

        def _neg_ll(theta: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = theta[0]
            gamma_raw = theta[1 : 1 + n_pool]
            # Enforce sum(gamma) = 0 smoothly via centering + tiny penalty on mean
            gamma = gamma_raw - np.mean(gamma_raw)
            delta = theta[1 + n_pool :]
            eta = log_offset + alpha + x_bin @ gamma + (u_norm @ delta if n_ctrl else 0.0)
            eta = np.clip(eta, -20.0, 25.0)
            lam = np.exp(eta)
            # Normalize deviance by M for numerical conditioning
            m_scale = float(w_obs.size)
            resid = sample_w * (lam - w_obs)
            loss = (
                float(np.sum(sample_w * (lam - w_obs * eta))) / m_scale
                + (l2_lambda / m_scale) * float(np.sum(gamma * gamma))
                + 10.0 * float(np.mean(gamma_raw) ** 2)
                + (1.0 / m_scale) * float(np.sum(delta * delta))
            )
            g_alpha = float(np.sum(resid)) / m_scale
            g_gamma_c = (x_bin.T @ resid) / m_scale + (2.0 * l2_lambda / m_scale) * gamma
            # Project gradient through centering operator + mean penalty
            g_gamma = g_gamma_c - np.mean(g_gamma_c) + (20.0 / n_pool) * float(np.mean(gamma_raw))
            g_delta = ((u_norm.T @ resid) / m_scale + (2.0 / m_scale) * delta) if n_ctrl else np.array([])
            return loss, np.concatenate([[g_alpha], g_gamma, g_delta])

        init = np.zeros(1 + n_pool + n_ctrl, dtype=np.float64)
        opt = minimize(_neg_ll, init, jac=True, method="L-BFGS-B")
        alpha_hat = float(opt.x[0])
        gamma_hat = opt.x[1 : 1 + n_pool] - np.mean(opt.x[1 : 1 + n_pool])
        delta_hat = opt.x[1 + n_pool :]
        pred_z = alpha_hat + x_bin @ gamma_hat + (u_norm @ delta_hat if n_ctrl else 0.0)
        z_obs = np.log(np.maximum(0.5, w_obs) / mu_0)
    else:
        # Exact closed-form weighted constrained Ridge OLS via KKT system enforcing sum(gamma) = 0
        z_obs = np.log(w_obs / mu_0)
        # Design matrix: [1, X_bin, U_norm]
        d_mat = np.hstack([np.ones((len(valid_idx), 1)), x_bin, u_norm])
        p_dim = d_mat.shape[1]
        sw = sample_w[:, None]
        xtwx = d_mat.T @ (sw * d_mat)
        xtwz = d_mat.T @ (sample_w * z_obs)

        # Ridge penalty on gamma (indices 1..N) and light L2 on controls
        pen = np.zeros(p_dim, dtype=np.float64)
        pen[1 : 1 + n_pool] = l2_lambda
        if n_ctrl > 0:
            pen[1 + n_pool :] = 1.0
        h_mat = xtwx + np.diag(pen)

        # KKT linear constraint: sum_{n=1}^N gamma_n = 0
        c_vec = np.zeros(p_dim, dtype=np.float64)
        c_vec[1 : 1 + n_pool] = 1.0
        kkt = np.zeros((p_dim + 1, p_dim + 1), dtype=np.float64)
        kkt[:p_dim, :p_dim] = h_mat
        kkt[:p_dim, p_dim] = c_vec
        kkt[p_dim, :p_dim] = c_vec
        rhs = np.zeros(p_dim + 1, dtype=np.float64)
        rhs[:p_dim] = xtwz

        sol = np.linalg.solve(kkt, rhs)
        alpha_hat = float(sol[0])
        gamma_hat = sol[1 : 1 + n_pool]
        delta_hat = sol[1 + n_pool : p_dim]
        pred_z = d_mat @ sol[:p_dim]

    ss_res = float(np.sum(sample_w * (z_obs - pred_z) ** 2))
    ss_tot = float(np.sum(sample_w * (z_obs - np.average(z_obs, weights=sample_w)) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)

    gamma_dict = {min_m + i: float(gamma_hat[i]) for i in range(n_pool)}
    ranked = sorted(gamma_dict.items(), key=lambda kv: kv[1], reverse=True)

    return {
        "status": StatusFlag.OK.value,
        "game_id": game.game_id,
        "tier_rank": tier_rank,
        "tier_label": tier_spec.tier_label,
        "method": method,
        "n_draws_used": len(valid_idx),
        "p0_tier": p0_r,
        "intercept_alpha": round(alpha_hat, 6),
        "weighted_r2": round(r2, 4),
        "gamma_sum_check": round(float(np.sum(gamma_hat)), 10),
        "gamma_by_number": {k: round(v, 6) for k, v in gamma_dict.items()},
        "control_betas": (
            {
                "consec_pair_count": round(float(delta_hat[0]), 6),
                "same_last_digit_max": round(float(delta_hat[1]), 6),
                "draw_date_match_count": round(float(delta_hat[2]), 6),
            }
            if n_ctrl == 3
            else {}
        ),
        "most_popular_top10": [(k, round(v, 5), round(math.exp(v), 4)) for k, v in ranked[:10]],
        "least_popular_bottom10": [(k, round(v, 5), round(math.exp(v), 4)) for k, v in ranked[-10:][::-1]],
    }


def cross_tier_deconvolution_audit(
    view: HistoricalView,
    game: GameSpec,
    tier_a: int = 4,
    tier_b: int = 5,
    l2_lambda: float = 5.0,
    recency_kappa: float = 0.001,
) -> dict[str, Any]:
    """Fit independent Tier-4 & Tier-5 deconvolutions and verify cross-tier Spearman replication."""
    res_a = fit_tier_deconvolution(
        view, game, tier_rank=tier_a, l2_lambda=l2_lambda, recency_kappa=recency_kappa
    )
    res_b = fit_tier_deconvolution(
        view, game, tier_rank=tier_b, l2_lambda=l2_lambda, recency_kappa=recency_kappa
    )
    if res_a["status"] != StatusFlag.OK.value or res_b["status"] != StatusFlag.OK.value:
        return {
            "status": res_a["status"] if res_a["status"] != StatusFlag.OK.value else res_b["status"],
            "tier_a": res_a,
            "tier_b": res_b,
        }

    nums = sorted(res_a["gamma_by_number"].keys())
    ga = np.array([res_a["gamma_by_number"][n] for n in nums], dtype=np.float64)
    gb = np.array([res_b["gamma_by_number"][n] for n in nums], dtype=np.float64)
    rho, p_val = spearmanr(ga, gb)

    return {
        "status": StatusFlag.OK.value,
        "tier_a": res_a,
        "tier_b": res_b,
        "cross_tier_spearman_rho": round(float(rho), 4),
        "cross_tier_spearman_p": float(p_val),
        "replication_strong_gt_070": bool(rho > 0.70),
    }
