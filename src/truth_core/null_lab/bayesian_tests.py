"""Bayesian Model Comparison (Dirichlet-Multinomial BF_10) & Empirical Bayes tau^2 (docs/03 §2.2-2.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import gammaln


def dirichlet_multinomial_bf10(
    counts: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 10.0, 50.0, 200.0),
) -> dict[str, Any]:
    """Compute log10(BF_10) comparing Symmetric Dirichlet(alpha) vs Uniform H0 (docs/03 §2.2)."""
    c = np.asarray(counts, dtype=np.float64)
    n = c.size
    m = float(np.sum(c))
    results: dict[str, Any] = {}
    for alpha in alphas:
        a = float(alpha)
        log_bf = (
            m * math.log(n)
            + float(gammaln(n * a))
            - float(gammaln(m + n * a))
            + float(np.sum(gammaln(c + a) - gammaln(a)))
        )
        log10_bf = log_bf / math.log(10.0)
        bf_val = float(math.exp(min(700.0, max(-700.0, log_bf))))
        results[f"alpha_{alpha:g}"] = {
            "log10_bf10": round(log10_bf, 4),
            "bf10": bf_val,
            "favors": "H1_BIASED" if log10_bf > 0.5 else ("H0_UNIFORM" if log10_bf < -0.5 else "INCONCLUSIVE"),
        }
    return results


def empirical_bayes_variance_audit(
    counts: np.ndarray,
    t_draws: int,
    pick_count: int,
) -> dict[str, Any]:
    """Estimate true between-number variance component tau^2 with exact without-replacement V_null.

    Exact H0 expectation (verified via simulation in docs/03 §2.3):
        V_null = (p0 * (1 - p0) / T) * (N / (N - 1))
    """
    c = np.asarray(counts, dtype=np.float64)
    n = c.size
    t = max(1, int(t_draws))
    p0 = pick_count / n
    p_hat = c / float(t)

    s2 = float(np.sum((p_hat - p0) ** 2) / max(1, n - 1))
    v_null = (p0 * (1.0 - p0) / float(t)) * (n / max(1.0, float(n - 1)))
    tau2 = max(0.0, s2 - v_null)
    shrinkage = float(tau2 / (tau2 + v_null)) if (tau2 + v_null) > 0 else 0.0
    p_eb = p0 + shrinkage * (p_hat - p0)

    return {
        "pool_size": n,
        "t_draws": t,
        "p0": round(p0, 6),
        "observed_s2": s2,
        "expected_v_null": v_null,
        "tau2_hat": tau2,
        "shrinkage_factor": round(shrinkage, 6),
        "max_raw_deviation": float(np.max(np.abs(p_hat - p0))),
        "max_eb_deviation": float(np.max(np.abs(p_eb - p0))),
        "eb_shrunk_rates": [round(float(x), 6) for x in p_eb],
        "verdict": (
            "ZERO_TRUE_VARIANCE_PURE_NOISE"
            if tau2 == 0.0
            else f"NONZERO_TAU2 (shrinkage={shrinkage:.3f})"
        ),
    }
