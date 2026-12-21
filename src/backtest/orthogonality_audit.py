"""Strategy Orthogonality, Multicollinearity (VIF) & PCA Effective Rank Auditor (docs/06 §4 G3)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr


def compute_orthogonality_audit(
    plugin_score_matrix: dict[str, np.ndarray],
    collinear_threshold: float = 0.70,
) -> dict[str, Any]:
    """Compute P x P Spearman correlation matrix, VIF, PCA Effective Rank r_eff & inverse-corr weights.

    Args:
        plugin_score_matrix: mapping plugin_id -> 1D flattened score array (same length M across all plugins).
    """
    names = sorted(plugin_score_matrix.keys())
    p = len(names)
    if p == 0:
        return {"n_plugins": 0, "effective_rank_r_eff": 0.0}
    if p == 1:
        return {
            "n_plugins": 1,
            "plugin_ids": names,
            "spearman_matrix": [[1.0]],
            "vif": {names[0]: 1.0},
            "effective_rank_r_eff": 1.0,
            "redundancy_ratio": 1.0,
            "collinear_warnings": [],
            "inverse_corr_weights": {names[0]: 1.0},
        }

    mat = np.column_stack([np.asarray(plugin_score_matrix[k], dtype=np.float64).ravel() for k in names])
    # Handle constant columns gracefully
    valid_names: list[str] = []
    valid_cols: list[np.ndarray] = []
    constant_plugins: list[str] = []
    for idx, name in enumerate(names):
        col = mat[:, idx]
        if float(np.std(col)) > 1e-12:
            valid_names.append(name)
            valid_cols.append(col)
        else:
            constant_plugins.append(name)

    pv = len(valid_names)
    if pv < 2:
        return {
            "n_plugins": p,
            "active_non_constant": pv,
            "constant_plugins": constant_plugins,
            "effective_rank_r_eff": float(pv),
            "collinear_warnings": [],
        }

    v_mat = np.column_stack(valid_cols)
    rho_raw, _ = spearmanr(v_mat, axis=0)
    if np.ndim(rho_raw) == 0:
        corr = np.array([[1.0, float(rho_raw)], [float(rho_raw), 1.0]], dtype=np.float64)
    else:
        corr = np.asarray(rho_raw, dtype=np.float64)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)

    # PCA Effective Rank (Participation Ratio): r_eff = (sum lambda_i)^2 / sum (lambda_i^2)
    eigvals = np.maximum(0.0, np.linalg.eigvalsh(corr))
    sum_l = float(np.sum(eigvals))
    sum_l2 = float(np.sum(eigvals * eigvals))
    r_eff = (sum_l * sum_l) / max(1e-12, sum_l2)

    # VIF via regularized inverse of correlation matrix
    corr_reg = corr + np.eye(pv) * 1e-6
    inv_corr = np.linalg.inv(corr_reg)
    vifs = {valid_names[i]: round(float(max(1.0, inv_corr[i, i])), 3) for i in range(pv)}

    # Collinear warnings |r| > threshold
    warnings_list: list[dict[str, Any]] = []
    for i in range(pv):
        for j in range(i + 1, pv):
            r_ij = float(corr[i, j])
            if abs(r_ij) > collinear_threshold:
                warnings_list.append(
                    {
                        "pair": [valid_names[i], valid_names[j]],
                        "spearman_r": round(r_ij, 4),
                        "flag": "COLLINEAR_REDUNDANCY_WARN",
                    }
                )

    # Inverse-correlation equal-cluster weights: w_i proportional to 1 / sum_j |r_{ij}|
    abs_row_sum = np.sum(np.abs(corr), axis=1)
    inv_w = (1.0 / np.maximum(1e-9, abs_row_sum))
    inv_w /= np.sum(inv_w)
    inv_weights = {valid_names[i]: round(float(inv_w[i]), 4) for i in range(pv)}

    return {
        "n_plugins": p,
        "active_non_constant": pv,
        "constant_plugins": constant_plugins,
        "plugin_ids": valid_names,
        "spearman_matrix": [[round(float(x), 4) for x in row] for row in corr],
        "vif": vifs,
        "effective_rank_r_eff": round(float(r_eff), 3),
        "redundancy_ratio": round(float(pv / max(1e-9, r_eff)), 3),
        "collinear_warnings": warnings_list,
        "inverse_corr_weights": inv_weights,
    }
