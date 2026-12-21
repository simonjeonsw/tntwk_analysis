"""Common Score Normalization & Brent-Solved Bernoulli Probability Calibration (docs/05 §0)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

from src.core.canonical_models import (
    JustificationTag,
    NumberScoreResult,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec

EPS = 1e-6


def normalize_scores(
    raw_scores: dict[int, float],
    method: Literal["minmax", "rank_percentile", "sigmoid_zscore"] = "rank_percentile",
) -> dict[int, float]:
    """Map arbitrary raw scores into [0.0, 1.0] for ensemble blending."""
    keys = sorted(raw_scores.keys())
    vals = np.array([float(raw_scores[k]) for k in keys], dtype=np.float64)
    n = vals.size
    if n == 0:
        return {}
    if np.allclose(vals, vals[0], atol=1e-12):
        return {k: 0.5 for k in keys}

    if method == "minmax":
        lo, hi = float(np.min(vals)), float(np.max(vals))
        normed = (vals - lo) / max(1e-12, hi - lo)
    elif method == "sigmoid_zscore":
        sd = float(np.std(vals))
        z = (vals - float(np.mean(vals))) / max(1e-12, sd)
        normed = expit(z)
    else:
        # Default: rank_percentile (average ranks for ties -> unbiased)
        ranks = rankdata(vals, method="average")
        normed = (ranks - 1.0) / max(1.0, float(n - 1))

    normed = np.clip(normed, 0.0, 1.0)
    return {k: float(normed[i]) for i, k in enumerate(keys)}


def calibrate_bernoulli_probabilities(
    raw_scores: dict[int, float],
    pick_count: int,
    beta_temp: float = 0.05,
) -> dict[int, float]:
    """Solve for unique shift delta_t so sum_n clip(sigmoid(logit(p0) + beta_temp * z_n + delta_t)) == k.

    Properties (docs/05 §0):
      - beta_temp == 0.0 collapses exactly to uniform p0 = k / N.
      - Every p_t(n) lies strictly in [1e-6, 1 - 1e-6].
      - sum_n p_t(n) == k to machine precision (< 1e-9).
    """
    keys = sorted(raw_scores.keys())
    n = len(keys)
    if n == 0:
        return {}
    p0 = float(pick_count) / float(n)
    vals = np.array([float(raw_scores[k]) for k in keys], dtype=np.float64)
    sd = float(np.std(vals))

    if beta_temp <= 0.0 or sd < 1e-12:
        return {k: p0 for k in keys}

    z = (vals - float(np.mean(vals))) / sd
    if pick_count == 1:
        # Exact softmax for single-pick independent pools (e.g. TW Zone 2)
        logits = beta_temp * z
        logits -= np.max(logits)
        ex = np.exp(logits)
        probs = np.clip(ex / np.sum(ex), EPS, 1.0 - EPS)
        probs /= np.sum(probs)
        return {k: float(probs[i]) for i, k in enumerate(keys)}

    base = float(logit(p0)) + beta_temp * z

    def _residual(delta: float) -> float:
        p = np.clip(expit(base + delta), EPS, 1.0 - EPS)
        return float(np.sum(p)) - float(pick_count)

    lo, hi = -30.0, 30.0
    delta_star = float(brentq(_residual, lo, hi, xtol=1e-12, maxiter=200))
    probs = np.clip(expit(base + delta_star), EPS, 1.0 - EPS)
    return {k: float(probs[i]) for i, k in enumerate(keys)}


def build_uniform_status_result(
    plugin_id: str,
    game: GameSpec,
    zone: ZoneType,
    cutoff_draw_seq: int,
    status: StatusFlag,
    justification_tag: JustificationTag,
    diagnostics: dict[str, Any] | None = None,
) -> NumberScoreResult:
    """Emit a clean uniform-safe NumberScoreResult for SKIPPED_CAPABILITY / BURN_IN_PENDING (INV-09)."""
    if zone == ZoneType.SECONDARY and not game.pools.secondary.enabled:
        return NumberScoreResult(
            plugin_id=plugin_id,
            zone=zone,
            cutoff_draw_seq=cutoff_draw_seq,
            raw_scores={},
            prob_vector={},
            normalized_scores={},
            status=status,
            justification_tag=justification_tag,
            diagnostics=diagnostics or {},
        )
    min_n, max_n, pick_k = game.pool_bounds(zone.value)
    p0 = float(pick_k) / float(max_n - min_n + 1)
    uniform_p = {n: p0 for n in range(min_n, max_n + 1)}
    uniform_norm = {n: 0.5 for n in range(min_n, max_n + 1)}
    return NumberScoreResult(
        plugin_id=plugin_id,
        zone=zone,
        cutoff_draw_seq=cutoff_draw_seq,
        raw_scores=uniform_p,
        prob_vector=uniform_p,
        normalized_scores=uniform_norm,
        status=status,
        justification_tag=justification_tag,
        diagnostics=diagnostics or {},
    )


def build_number_score_result(
    plugin_id: str,
    raw_scores: dict[int, float],
    game: GameSpec,
    zone: ZoneType,
    cutoff_draw_seq: int,
    justification_tag: JustificationTag,
    norm_method: Literal["minmax", "rank_percentile", "sigmoid_zscore"] = "rank_percentile",
    beta_temp: float = 0.05,
    status: StatusFlag = StatusFlag.OK,
    diagnostics: dict[str, Any] | None = None,
) -> NumberScoreResult:
    """Standard factory applying common normalization and calibrated Bernoulli probabilities."""
    _, _, pick_k = game.pool_bounds(zone.value)
    normed = normalize_scores(raw_scores, method=norm_method)
    probs = calibrate_bernoulli_probabilities(raw_scores, pick_count=pick_k, beta_temp=beta_temp)
    return NumberScoreResult(
        plugin_id=plugin_id,
        zone=zone,
        cutoff_draw_seq=cutoff_draw_seq,
        raw_scores={int(k): float(v) for k, v in raw_scores.items()},
        prob_vector=probs,
        normalized_scores=normed,
        status=status,
        justification_tag=justification_tag,
        diagnostics=diagnostics or {},
    )
