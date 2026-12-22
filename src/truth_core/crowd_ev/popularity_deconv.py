"""4th/5th-Tier Individual-Number Popularity Deconvolution (docs/04 §4, INV-02, v1.2 hardened)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr

from src.core.canonical_models import StatusFlag
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.rng_seed import make_rng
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


def _solve_ridge_kkt(
    x_bin: np.ndarray,
    u_norm: np.ndarray,
    z_obs: np.ndarray,
    sample_w: np.ndarray,
    l2_lambda: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact closed-form weighted constrained Ridge OLS via KKT system enforcing sum(gamma) = 0."""
    n_pool = x_bin.shape[1]
    n_ctrl = u_norm.shape[1]
    d_mat = np.hstack([np.ones((x_bin.shape[0], 1)), x_bin, u_norm])
    p_dim = d_mat.shape[1]
    sw = sample_w[:, None]
    xtwx = d_mat.T @ (sw * d_mat)
    xtwz = d_mat.T @ (sample_w * z_obs)

    pen = np.zeros(p_dim, dtype=np.float64)
    pen[1 : 1 + n_pool] = l2_lambda
    if n_ctrl > 0:
        pen[1 + n_pool :] = 1.0
    h_mat = xtwx + np.diag(pen)

    c_vec = np.zeros(p_dim, dtype=np.float64)
    c_vec[1 : 1 + n_pool] = 1.0
    kkt = np.zeros((p_dim + 1, p_dim + 1), dtype=np.float64)
    kkt[:p_dim, :p_dim] = h_mat
    kkt[:p_dim, p_dim] = c_vec
    kkt[p_dim, :p_dim] = c_vec
    rhs = np.zeros(p_dim + 1, dtype=np.float64)
    rhs[:p_dim] = xtwz

    sol = np.linalg.solve(kkt, rhs)
    return float(sol[0]), sol[1 : 1 + n_pool], sol[1 + n_pool : p_dim]


def fit_tier_deconvolution(
    view: HistoricalView,
    game: GameSpec,
    tier_rank: int,
    l2_lambda: float = 5.0,
    recency_kappa: float = 0.001,
    include_controls: bool = True,
    method: str = "ridge_log_ratio",
) -> dict[str, Any]:
    """Fit constrained individual-number log-popularity gamma_n (sum(gamma_n) == 0) strictly on HistoricalView."""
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

    x_bin = y_mat[valid_idx].astype(np.float64)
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
        u_mean = np.zeros(0, dtype=np.float64)
        u_std = np.ones(0, dtype=np.float64)
        u_norm = np.zeros((len(valid_idx), 0), dtype=np.float64)

    n_ctrl = u_norm.shape[1]
    opt_diag: dict[str, Any] = {}

    if method == "poisson_glm_l2":
        log_offset = np.log(np.maximum(1e-9, mu_0))

        def _neg_ll(theta: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = theta[0]
            gamma_raw = theta[1 : 1 + n_pool]
            gamma = gamma_raw - np.mean(gamma_raw)
            delta = theta[1 + n_pool :]
            eta = log_offset + alpha + x_bin @ gamma + (u_norm @ delta if n_ctrl else 0.0)
            eta = np.clip(eta, -20.0, 25.0)
            lam = np.exp(eta)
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
            g_gamma = g_gamma_c - np.mean(g_gamma_c) + (20.0 / n_pool) * float(np.mean(gamma_raw))
            g_delta = ((u_norm.T @ resid) / m_scale + (2.0 / m_scale) * delta) if n_ctrl else np.array([])
            return loss, np.concatenate([[g_alpha], g_gamma, g_delta])

        init = np.zeros(1 + n_pool + n_ctrl, dtype=np.float64)
        opt = minimize(_neg_ll, init, jac=True, method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-6})
        grad_inf = float(np.linalg.norm(opt.jac, ord=np.inf)) if opt.jac is not None else float("inf")
        opt_diag = {
            "optimizer_converged": bool(opt.success),
            "optimizer_message": str(opt.message),
            "grad_inf_norm": round(grad_inf, 8) if math.isfinite(grad_inf) else None,
            "n_iterations": int(getattr(opt, "nit", 0)),
        }
        if (not opt.success) or (not np.all(np.isfinite(opt.x))):
            return {
                "status": StatusFlag.MODEL_FIT_FAILED.value,
                "game_id": game.game_id,
                "tier_rank": tier_rank,
                "method": method,
                "reason": f"L-BFGS-B non-convergence: {opt.message}",
                "optimizer_diagnostics": opt_diag,
            }
        alpha_hat = float(opt.x[0])
        gamma_hat = opt.x[1 : 1 + n_pool] - np.mean(opt.x[1 : 1 + n_pool])
        delta_hat = opt.x[1 + n_pool :]
        pred_z = alpha_hat + x_bin @ gamma_hat + (u_norm @ delta_hat if n_ctrl else 0.0)
        z_obs = np.log(np.maximum(0.5, w_obs) / mu_0)
    else:
        z_obs = np.log(w_obs / mu_0)
        alpha_hat, gamma_hat, delta_hat = _solve_ridge_kkt(x_bin, u_norm, z_obs, sample_w, l2_lambda)
        pred_z = alpha_hat + x_bin @ gamma_hat + (u_norm @ delta_hat if n_ctrl else 0.0)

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
        "control_scaler": {
            "mean": [float(x) for x in u_mean],
            "std": [float(x) for x in u_std],
        } if n_ctrl == 3 else {},
        "optimizer_diagnostics": opt_diag,
        "most_popular_top10": [(k, round(v, 5), round(math.exp(v), 4)) for k, v in ranked[:10]],
        "least_popular_bottom10": [(k, round(v, 5), round(math.exp(v), 4)) for k, v in ranked[-10:][::-1]],
    }


def out_of_time_deconvolution_validation(
    view: HistoricalView,
    game: GameSpec,
    tier_ranks: tuple[int, ...] = (4, 5),
    train_frac: float = 0.75,
    l2_lambda: float = 5.0,
    recency_kappa: float = 0.001,
    n_bootstrap: int = 100,
    master_seed: int = 2026122100,
) -> dict[str, Any]:
    """Chronological Out-of-Time validation: train on first 75% of dev draws, predict final 25% z_{t,r}."""
    if not game.capabilities.has_multi_tier_winners:
        return {"status": StatusFlag.SKIPPED_CAPABILITY.value}

    draws = view.draws
    if len(draws) < 120:
        return {"status": StatusFlag.BURN_IN_PENDING.value, "reason": "Insufficient draws for OOT split."}

    split_idx = int(len(draws) * train_frac)
    split_seq = draws[split_idx].draw_seq
    all_tiers = [pt for d in draws for pt in view.prize_tiers_for(d.draw_seq)]
    train_view = HistoricalView(game, draws, cutoff_draw_seq=split_seq, prize_tiers=all_tiers)

    min_m, max_m, _ = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    y_all = view.to_binary_matrix().astype(np.float64)

    tiers_out: dict[str, Any] = {}
    for tr in tier_ranks:
        fit = fit_tier_deconvolution(
            train_view, game, tier_rank=tr, l2_lambda=l2_lambda, recency_kappa=recency_kappa
        )
        if fit.get("status") != StatusFlag.OK.value:
            tiers_out[f"tier_{tr}"] = {"status": fit.get("status")}
            continue

        p0_r = float(fit["p0_tier"])
        alpha = float(fit["intercept_alpha"])
        gamma_vec = np.array([fit["gamma_by_number"][min_m + i] for i in range(n_pool)], dtype=np.float64)
        ctrl_b = fit.get("control_betas", {})
        ctrl_s = fit.get("control_scaler", {})
        delta_vec = np.array(
            [
                ctrl_b.get("consec_pair_count", 0.0),
                ctrl_b.get("same_last_digit_max", 0.0),
                ctrl_b.get("draw_date_match_count", 0.0),
            ],
            dtype=np.float64,
        )
        u_mean = np.array(ctrl_s.get("mean", [0.0, 0.0, 0.0]), dtype=np.float64)
        u_std = np.array(ctrl_s.get("std", [1.0, 1.0, 1.0]), dtype=np.float64)

        test_indices: list[int] = []
        z_true: list[float] = []
        for i in range(split_idx, len(draws)):
            d = draws[i]
            if d.ticket_count_est is None or d.ticket_count_est <= 0:
                continue
            pts = view.prize_tiers_for(d.draw_seq)
            pt = next((p for p in pts if p.tier_rank == tr), None)
            if pt is None or pt.winner_count is None or pt.winner_count <= 0:
                continue
            test_indices.append(i)
            z_true.append(math.log(float(pt.winner_count) / (float(d.ticket_count_est) * p0_r)))

        if len(test_indices) < 20:
            tiers_out[f"tier_{tr}"] = {"status": StatusFlag.BURN_IN_PENDING.value}
            continue

        x_test = y_all[test_indices]
        u_test = (_draw_structural_controls(view, test_indices) - u_mean) / np.where(u_std > 1e-9, u_std, 1.0)
        z_pred = alpha + x_test @ gamma_vec + u_test @ delta_vec
        z_true_arr = np.asarray(z_true, dtype=np.float64)
        # De-meaned OOT R^2 (invariant to overall era shift in intercept) & raw OOT R^2
        ss_res = float(np.sum((z_true_arr - z_pred) ** 2))
        ss_tot = float(np.sum((z_true_arr - np.mean(z_true_arr)) ** 2))
        oot_r2_raw = 1.0 - ss_res / max(1e-12, ss_tot)
        z_pred_c = z_pred - np.mean(z_pred) + np.mean(z_true_arr)
        oot_r2_demeaned = 1.0 - float(np.sum((z_true_arr - z_pred_c) ** 2)) / max(1e-12, ss_tot)
        pr_r, pr_p = pearsonr(z_true_arr, z_pred)
        sp_rho, sp_p = spearmanr(z_true_arr, z_pred)

        # Bootstrap SEs for gamma_n on train set (for highest-count tier)
        boot_se_summary: dict[str, Any] = {}
        if tr == max(tier_ranks) and n_bootstrap > 0:
            rng = make_rng(master_seed, game.game_id, f"deconv_boot_t{tr}")
            tr_idx: list[int] = []
            tr_z: list[float] = []
            tr_ages: list[int] = []
            tr_latest = train_view.draws[-1].draw_seq
            for j, d in enumerate(train_view.draws):
                if d.ticket_count_est is None or d.ticket_count_est <= 0:
                    continue
                pt = next((p for p in train_view.prize_tiers_for(d.draw_seq) if p.tier_rank == tr), None)
                if pt is None or pt.winner_count is None or pt.winner_count <= 0:
                    continue
                tr_idx.append(j)
                tr_z.append(math.log(float(pt.winner_count) / (float(d.ticket_count_est) * p0_r)))
                tr_ages.append(tr_latest - d.draw_seq)
            x_tr = train_view.to_binary_matrix()[tr_idx].astype(np.float64)
            u_tr_raw = _draw_structural_controls(train_view, tr_idx)
            u_tr = (u_tr_raw - u_tr_raw.mean(axis=0)) / np.where(u_tr_raw.std(axis=0) > 1e-9, u_tr_raw.std(axis=0), 1.0)
            z_tr = np.asarray(tr_z, dtype=np.float64)
            w_tr = np.exp(-recency_kappa * np.asarray(tr_ages, dtype=np.float64))
            w_tr /= np.mean(w_tr)
            m_tr = len(tr_idx)
            boot_gammas = np.zeros((n_bootstrap, n_pool), dtype=np.float64)
            for b in range(n_bootstrap):
                b_sel = rng.integers(0, m_tr, size=m_tr)
                _, g_b, _ = _solve_ridge_kkt(x_tr[b_sel], u_tr[b_sel], z_tr[b_sel], w_tr[b_sel], l2_lambda)
                boot_gammas[b] = g_b
            se_vec = boot_gammas.std(axis=0, ddof=1)
            boot_se_summary = {
                "n_bootstrap": n_bootstrap,
                "median_gamma_se": round(float(np.median(se_vec)), 6),
                "max_gamma_se": round(float(np.max(se_vec)), 6),
                "gamma_se_by_number": {min_m + i: round(float(se_vec[i]), 6) for i in range(n_pool)},
            }

        tiers_out[f"tier_{tr}"] = {
            "status": StatusFlag.OK.value,
            "train_draws": fit["n_draws_used"],
            "test_draws": len(test_indices),
            "oot_r2_raw": round(float(oot_r2_raw), 4),
            "oot_r2_demeaned": round(float(oot_r2_demeaned), 4),
            "oot_pearson_r": round(float(pr_r), 4),
            "oot_pearson_p": float(pr_p),
            "oot_spearman_rho": round(float(sp_rho), 4),
            "oot_spearman_p": float(sp_p),
            "bootstrap_se": boot_se_summary,
        }

    return {
        "status": StatusFlag.OK.value,
        "train_frac": train_frac,
        "split_draw_seq": split_seq,
        "tiers": tiers_out,
    }


def cross_tier_deconvolution_audit(
    view: HistoricalView,
    game: GameSpec,
    tier_a: int = 4,
    tier_b: int = 5,
    l2_lambda: float = 5.0,
    recency_kappa: float = 0.001,
    master_seed: int = 2026122100,
) -> dict[str, Any]:
    """Fit independent Tier-4 & Tier-5 deconvolutions, cross-tier consistency, and strict OOT validation."""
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

    oot_val = out_of_time_deconvolution_validation(
        view, game, tier_ranks=(tier_a, tier_b), l2_lambda=l2_lambda, recency_kappa=recency_kappa,
        master_seed=master_seed,
    )

    return {
        "status": StatusFlag.OK.value,
        "tier_a": res_a,
        "tier_b": res_b,
        "cross_tier_label": "Cross-Tier Internal Consistency (Disjoint Tier-4 vs Tier-5 Winner Sets)",
        "cross_tier_internal_consistency_rho": round(float(rho), 4),
        "cross_tier_spearman_rho": round(float(rho), 4),
        "cross_tier_spearman_p": float(p_val),
        "replication_strong_gt_070": bool(rho > 0.70),
        "out_of_time_validation": oot_val,
    }
