"""Proper Scoring Rules: Composite Bernoulli Log-Loss (ΔBits), Brier & ECE (docs/03 §2.1)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


EPS = 1e-6


def uniform_bernoulli_log_loss(pool_size: int, pick_count: int) -> float:
    """Exact constant uniform baseline composite Bernoulli log-likelihood LL_0."""
    p0 = pick_count / pool_size
    return float(pick_count * math.log(p0) + (pool_size - pick_count) * math.log(1.0 - p0))


def composite_bernoulli_log_loss(
    prob_matrix: np.ndarray, y_matrix: np.ndarray
) -> np.ndarray:
    """Per-draw composite Bernoulli pseudo-log-likelihood LL_t(p_t).

    Args:
        prob_matrix: shape (T, N) with probabilities in [EPS, 1-EPS] summing to k per row.
        y_matrix: shape (T, N) binary draw indicators {0, 1}.
    Returns:
        1D array of shape (T,) containing LL_t for each draw.
    """
    p = np.clip(np.asarray(prob_matrix, dtype=np.float64), EPS, 1.0 - EPS)
    y = np.asarray(y_matrix, dtype=np.float64)
    return np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), axis=1)


def information_bit_gain(
    prob_matrix: np.ndarray, y_matrix: np.ndarray, pool_size: int, pick_count: int
) -> np.ndarray:
    """Per-draw Information Bit Gain ΔBits_t = (LL_t - LL_0) / ln(2)."""
    ll_t = composite_bernoulli_log_loss(prob_matrix, y_matrix)
    ll_0 = uniform_bernoulli_log_loss(pool_size, pick_count)
    return (ll_t - ll_0) / math.log(2.0)


def brier_score_per_draw(prob_matrix: np.ndarray, y_matrix: np.ndarray) -> np.ndarray:
    p = np.asarray(prob_matrix, dtype=np.float64)
    y = np.asarray(y_matrix, dtype=np.float64)
    return np.mean((p - y) ** 2, axis=1)


def expected_calibration_error(
    prob_matrix: np.ndarray, y_matrix: np.ndarray, n_bins: int = 10
) -> float:
    """10-bin Expected Calibration Error (ECE) over flattened (draw, number) probabilities."""
    p = np.asarray(prob_matrix, dtype=np.float64).ravel()
    y = np.asarray(y_matrix, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    # Use quantile/adaptive edges near p0 so bins are populated even when p_t ~ 0.13
    edges = np.linspace(float(p.min()) - 1e-9, float(p.max()) + 1e-9, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / p.size) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def evaluate_probability_forecasts(
    prob_matrix: np.ndarray,
    y_matrix: np.ndarray,
    pool_size: int,
    pick_count: int,
    bootstrap_iters: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute complete proper-scoring summary with paired bootstrap 95% CI on ΔBits."""
    dbits = information_bit_gain(prob_matrix, y_matrix, pool_size, pick_count)
    brier = brier_score_per_draw(prob_matrix, y_matrix)
    p0 = pick_count / pool_size
    brier_unif = p0 * (1.0 - p0)
    ece = expected_calibration_error(prob_matrix, y_matrix)

    mean_dbits = float(np.mean(dbits)) if dbits.size else 0.0
    ci_lo, ci_hi = mean_dbits, mean_dbits
    if dbits.size >= 5 and bootstrap_iters > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, dbits.size, size=(bootstrap_iters, dbits.size))
        boot_means = dbits[idx].mean(axis=1)
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))

    return {
        "n_draws_evaluated": int(dbits.size),
        "mean_delta_bits": mean_dbits,
        "total_delta_bits": float(np.sum(dbits)),
        "delta_bits_ci95": [ci_lo, ci_hi],
        "mean_brier": float(np.mean(brier)) if brier.size else 0.0,
        "uniform_brier": float(brier_unif),
        "brier_skill_score": float(1.0 - (np.mean(brier) / brier_unif)) if brier.size else 0.0,
        "ece_10bin": ece,
    }
