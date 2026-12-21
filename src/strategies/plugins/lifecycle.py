"""Plugin Group A: Core Frequency, Streaks, Survival Hazard/Cold Cutoff & Record Proximity (docs/05 §1)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import minimize
from scipy.stats import chi2_contingency, norm

from src.core.canonical_models import (
    JustificationTag,
    NumberScoreResult,
    PluginCategory,
    PluginSpec,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.features.feature_cache import build_feature_cache
from src.strategies.base import BaseNumberScorer
from src.strategies.calibration import (
    build_number_score_result,
    build_uniform_status_result,
)


def _wilson_ci(hits: int, exposures: int, z: float = 1.959964) -> tuple[float, float]:
    if exposures <= 0:
        return (0.0, 1.0)
    p = hits / exposures
    denom = 1.0 + (z * z) / exposures
    center = (p + (z * z) / (2.0 * exposures)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * exposures)) / exposures)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ---------------------------------------------------------------------------
# Plugin A1: FrequencyAndRollingWindowScorer
# ---------------------------------------------------------------------------
class FreqRollingParams(BaseModel):
    windows: list[int | Literal["ALL"]] = Field(
        default_factory=lambda: [10, 30, 50, 100, 150, 200, 250, 500, "ALL"]
    )
    window_weights: list[float] | None = None
    ema_half_lives: list[int] = Field(default_factory=lambda: [15, 50, 150])
    direction: Literal["hot", "cold", "bell_mid"] = "hot"
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class FrequencyAndRollingWindowScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="freq_rolling_v1",
        display_name="Frequency & Rolling Window Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=10,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Multi-window frequency, Binomial Z-score & EMA half-life scorer.",
    )
    param_schema = FreqRollingParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: FreqRollingParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
                {"history": view.count, "required": self.spec.min_history_required},
            )

        cache = build_feature_cache(view, zone)
        n_pool = cache.n_pool
        p0 = cache.pick_count / n_pool
        t = cache.t_draws

        weights = cfg.window_weights
        if weights is None or len(weights) != len(cfg.windows):
            weights = [1.0 / len(cfg.windows)] * len(cfg.windows)

        blended_z = np.zeros(n_pool, dtype=np.float64)
        win_diag: dict[str, Any] = {}
        w_sum = 0.0
        for w, wt in zip(cfg.windows, weights):
            eff_w = t if w == "ALL" else min(t, int(w))
            cnts = cache.window_counts(w).astype(np.float64)
            sd = math.sqrt(eff_w * p0 * (1.0 - p0))
            z_vec = (cnts - eff_w * p0) / max(1e-9, sd)
            blended_z += wt * z_vec
            w_sum += wt
            win_diag[str(w)] = {
                "eff_w": eff_w,
                "max_abs_z": round(float(np.max(np.abs(z_vec))), 3),
                "outside_2sd_count": int(np.sum(np.abs(z_vec) > 2.0)),
            }
        blended_z /= max(1e-9, w_sum)

        ema_diag = {}
        for hl in cfg.ema_half_lives:
            er = cache.ema_rates(hl)
            ema_diag[f"ema_{hl}"] = {"min": round(float(er.min()), 4), "max": round(float(er.max()), 4)}

        if cfg.direction == "cold":
            signal = -blended_z
        elif cfg.direction == "bell_mid":
            signal = -np.abs(blended_z)
        else:
            signal = blended_z

        raw = {cache.min_num + i: float(signal[i]) for i in range(n_pool)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={"direction": cfg.direction, "windows": win_diag, "ema": ema_diag},
        )


# ---------------------------------------------------------------------------
# Plugin A2: ConsecutiveStreakTransitionScorer
# ---------------------------------------------------------------------------
class StreakParams(BaseModel):
    max_tracked_streak: int = Field(default=5, ge=2, le=10)
    laplace_prior_strength: float = Field(default=10.0, ge=0.1)
    mode: Literal["empirical_continuation", "fade_long_streak", "ride_hot_streak"] = "empirical_continuation"
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class ConsecutiveStreakTransitionScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="streak_transition_v1",
        display_name="Consecutive Streak Transition Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=30,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Point-in-time empirical P(Hit_t | Streak_{t-1}=s) with Laplace smoothing.",
    )
    param_schema = StreakParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: StreakParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool
        max_s = cfg.max_tracked_streak

        exposures = np.zeros(max_s + 1, dtype=np.int64)
        hits = np.zeros(max_s + 1, dtype=np.int64)
        cur_streak = np.zeros(n_pool, dtype=np.int32)
        max_hist_streak = np.zeros(n_pool, dtype=np.int32)

        for row in range(t):
            if row > 0:
                buckets = np.minimum(cur_streak, max_s)
                y_row = y[row]
                for b in range(max_s + 1):
                    mask = buckets == b
                    cnt = int(np.sum(mask))
                    if cnt > 0:
                        exposures[b] += cnt
                        hits[b] += int(np.sum(y_row[mask]))
            cur_streak = np.where(y[row] == 1, cur_streak + 1, 0)
            max_hist_streak = np.maximum(max_hist_streak, cur_streak)

        alpha0 = cfg.laplace_prior_strength
        p_hat = (hits + alpha0 * p0) / (exposures + alpha0)
        lift = p_hat / p0

        final_buckets = np.minimum(cur_streak, max_s)
        raw: dict[int, float] = {}
        for i in range(n_pool):
            num = cache.min_num + i
            s_val = int(cur_streak[i])
            if cfg.mode == "fade_long_streak":
                raw[num] = -float(s_val)
            elif cfg.mode == "ride_hot_streak":
                raw[num] = float(s_val)
            else:
                raw[num] = float(p_hat[final_buckets[i]])

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "streak_table": {
                    str(b): {
                        "exposures": int(exposures[b]),
                        "hits": int(hits[b]),
                        "p_hat": round(float(p_hat[b]), 5),
                        "lift": round(float(lift[b]), 4),
                    }
                    for b in range(max_s + 1)
                },
                "max_hist_streak_global": int(max_hist_streak.max()),
            },
        )


# ---------------------------------------------------------------------------
# Plugin A3: SurvivalHazardAndColdCutoffScorer
# ---------------------------------------------------------------------------
class SurvivalHazardParams(BaseModel):
    pooling_scope: Literal["global_pool", "per_number_shrunk"] = "global_pool"
    hazard_estimator: Literal["empirical_smoothed", "kaplan_meier", "weibull"] = "empirical_smoothed"
    policy_mode: Literal["hazard_empirical", "dead_zone_exclude", "mean_reversion_boost"] = "hazard_empirical"
    cold_cutoff_type: Literal["fixed_gap", "empirical_quantile"] = "fixed_gap"
    cold_cutoff_value: float = Field(default=30.0, gt=0.0)
    min_exposure_for_reliable_bin: int = Field(default=30, ge=5)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


def _fit_discrete_weibull_kappa(completed_gaps: np.ndarray, censored_gaps: np.ndarray) -> tuple[float, float]:
    """MLE fit for discrete Weibull survival S(g) = exp(-((g+1)/eta)^kappa) on completed + right-censored gaps."""
    comp = completed_gaps.astype(np.float64)
    cens = censored_gaps.astype(np.float64)
    if comp.size < 20:
        return (1.0, float(np.mean(comp) + 1.0) if comp.size else 7.0)

    def _nll(theta: np.ndarray) -> float:
        kappa = math.exp(float(np.clip(theta[0], -2.0, 2.0)))
        eta = math.exp(float(np.clip(theta[1], -1.0, 6.0)))
        # P(G = g) = S(g-1) - S(g) where S(-1) = 1, S(g) = exp(-((g+1)/eta)^kappa)
        s_prev = np.where(comp > 0, np.exp(-np.power(comp / eta, kappa)), 1.0)
        s_curr = np.exp(-np.power((comp + 1.0) / eta, kappa))
        pmf = np.maximum(1e-12, s_prev - s_curr)
        ll_comp = float(np.sum(np.log(pmf)))
        ll_cens = float(np.sum(-np.power((cens + 1.0) / eta, kappa))) if cens.size else 0.0
        return -(ll_comp + ll_cens)

    init_eta = max(1.5, float(np.mean(comp) + 1.0))
    res = minimize(_nll, np.array([0.0, math.log(init_eta)]), method="Nelder-Mead")
    kappa_hat = math.exp(float(np.clip(res.x[0], -2.0, 2.0)))
    eta_hat = math.exp(float(np.clip(res.x[1], -1.0, 6.0)))
    return (kappa_hat, eta_hat)


class SurvivalHazardAndColdCutoffScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="survival_hazard_cutoff_v1",
        display_name="Survival Hazard & Cold Cutoff Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Gap lifecycle, Kaplan-Meier/Weibull hazard, Wilson CI & cold-cutoff policies.",
    )
    param_schema = SurvivalHazardParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: SurvivalHazardParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool

        # Collect strictly point-in-time completed gaps + (gap, hit) hazard exposures
        completed_all: list[int] = []
        per_num_gaps: list[list[int]] = [[] for _ in range(n_pool)]
        max_bin = 60
        exp_by_g = np.zeros(max_bin + 1, dtype=np.int64)
        hit_by_g = np.zeros(max_bin + 1, dtype=np.int64)

        cur_gap = np.full(n_pool, -1, dtype=np.int32)  # -1 = before first hit (left-truncated)
        for row in range(t):
            y_row = y[row]
            valid = cur_gap >= 0
            if np.any(valid):
                g_clipped = np.minimum(cur_gap[valid], max_bin)
                y_val = y_row[valid]
                np.add.at(exp_by_g, g_clipped, 1)
                np.add.at(hit_by_g, g_clipped, y_val)
                for col in np.flatnonzero(valid & (y_row == 1)):
                    g_done = int(cur_gap[col])
                    completed_all.append(g_done)
                    per_num_gaps[col].append(g_done)
            cur_gap = np.where(y_row == 1, 0, np.where(cur_gap >= 0, cur_gap + 1, -1))

        # Ongoing gaps at cutoff t-1 (right-censored)
        ongoing = cache.current_gaps.astype(np.int32)
        comp_arr = np.asarray(completed_all, dtype=np.int32)
        kappa_hat, eta_hat = _fit_discrete_weibull_kappa(comp_arr, ongoing)

        # Stratified hazard Chi2 across (0..4, 5..10, 11..20, 21..29, 30+)
        strata_defs = [("0..4", 0, 4), ("5..10", 5, 10), ("11..20", 11, 20), ("21..29", 21, 29), ("30+", 30, max_bin)]
        strata_table = []
        strata_diag = {}
        for lbl, lo, hi in strata_defs:
            e_s = int(exp_by_g[lo : hi + 1].sum())
            h_s = int(hit_by_g[lo : hi + 1].sum())
            ci_lo, ci_hi = _wilson_ci(h_s, e_s)
            strata_diag[lbl] = {
                "exposures": e_s,
                "hits": h_s,
                "hazard": round(h_s / max(1, e_s), 5),
                "wilson_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
                "reliable": e_s >= cfg.min_exposure_for_reliable_bin,
            }
            if e_s >= 5:
                strata_table.append([h_s, e_s - h_s])
        strata_p = float(chi2_contingency(strata_table)[1]) if len(strata_table) >= 2 else 1.0

        # Cold cutoff threshold
        if cfg.cold_cutoff_type == "empirical_quantile" and comp_arr.size > 0:
            q_val = min(0.999, max(0.5, cfg.cold_cutoff_value))
            cutoff_g = float(np.quantile(comp_arr, q_val))
        else:
            cutoff_g = float(cfg.cold_cutoff_value)

        # Empirical-Bayes smoothed hazard per gap bin
        alpha_h = 30.0
        h_emp = (hit_by_g + alpha_h * p0) / (exp_by_g + alpha_h)

        raw: dict[int, float] = {}
        geom_mean = (1.0 - p0) / p0
        for i in range(n_pool):
            num = cache.min_num + i
            g = int(ongoing[i])
            if cfg.policy_mode == "dead_zone_exclude":
                raw[num] = 0.0 if g > cutoff_g else 1.0
            elif cfg.policy_mode == "mean_reversion_boost":
                raw[num] = float(1.0 - (1.0 - p0) ** (g + 1))
            elif cfg.hazard_estimator == "weibull":
                # Discrete Weibull hazard h(g) = 1 - S(g)/S(g-1)
                s_prev = math.exp(-((g / eta_hat) ** kappa_hat)) if g > 0 else 1.0
                s_curr = math.exp(-(((g + 1) / eta_hat) ** kappa_hat))
                raw[num] = float(1.0 - s_curr / max(1e-12, s_prev))
            else:
                raw[num] = float(h_emp[min(g, max_bin)])

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "geom_mean_gap": round(geom_mean, 3),
                "empirical_mean_gap": round(float(np.mean(comp_arr)), 3) if comp_arr.size else None,
                "empirical_median_gap": round(float(np.median(comp_arr)), 2) if comp_arr.size else None,
                "weibull_kappa": round(kappa_hat, 4),
                "weibull_eta": round(eta_hat, 4),
                "cold_cutoff_threshold": round(cutoff_g, 2),
                "strata_chi2_p": round(strata_p, 6),
                "strata_hazard_wilson": strata_diag,
            },
        )


# ---------------------------------------------------------------------------
# Plugin A4: RecordProximityBounceScorer (RecordProximityAnalyzer)
# ---------------------------------------------------------------------------
class RecordProximityParams(BaseModel):
    min_burn_in_draws: int = Field(default=200, ge=20)
    proximity_bands: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0.70, 0.85), (0.85, 1.00), (1.00, 99.0)]
    )
    record_reference: Literal["per_number_max", "global_max", "hybrid"] = "per_number_max"
    scoring_mode: Literal["bounce_boost", "empirical_band_rate", "contrarian_fade"] = "bounce_boost"
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class RecordProximityBounceScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="record_proximity_v1",
        display_name="Record-Proximity Bounce Analyzer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=200,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Point-in-time record proximity with episode-level first-entry deduplication & geometric null bounce benchmark.",
    )
    param_schema = RecordProximityParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: RecordProximityParams = self.parse_params(params)  # type: ignore[assignment]
        min_req = max(self.spec.min_history_required, cfg.min_burn_in_draws)
        if view.count < min_req:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
                {"history": view.count, "required": min_req},
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool
        bands = cfg.proximity_bands

        # Track point-in-time historical max completed gap M_{s-1}(n) and episode-level first entries!
        hist_max = np.zeros(n_pool, dtype=np.int32)
        cur_gap = np.full(n_pool, -1, dtype=np.int32)
        # Active episode first-entry flags per (number, band_idx): stores (entered_gap, ref_max) or None
        active_entries: list[list[tuple[int, int] | None]] = [
            [None] * len(bands) for _ in range(n_pool)
        ]

        # Resolved episode stats per band (strictly excluding unresolved right-censored ongoing episodes!)
        band_resolved = [0] * len(bands)
        band_bounced = [0] * len(bands)
        band_null_probs: list[list[float]] = [[] for _ in bands]

        for row in range(t):
            y_row = y[row]
            # Evaluate entries ONLY after burn-in
            if row >= cfg.min_burn_in_draws:
                g_max_global = int(hist_max.max())
                for col in range(n_pool):
                    g = int(cur_gap[col])
                    if g <= 0:
                        continue
                    m_num = int(hist_max[col])
                    if cfg.record_reference == "global_max":
                        m_ref = g_max_global
                    elif cfg.record_reference == "hybrid":
                        m_ref = max(1, int(round(0.5 * (m_num + g_max_global))))
                    else:
                        m_ref = m_num
                    if m_ref <= 0:
                        continue
                    ratio = g / float(m_ref)
                    for b_i, (lo, hi) in enumerate(bands):
                        if lo <= ratio < hi and active_entries[col][b_i] is None:
                            # First entry into band b_i for this continuous episode!
                            active_entries[col][b_i] = (g, m_ref)

            # Update episode outcomes on draw `row`
            for col in range(n_pool):
                if y_row[col] == 1:
                    if cur_gap[col] >= 0:
                        completed_g = int(cur_gap[col])
                        # Resolve any active band entries for this episode
                        for b_i in range(len(bands)):
                            entry = active_entries[col][b_i]
                            if entry is not None:
                                g0, m_ref = entry
                                band_resolved[b_i] += 1
                                if completed_g <= m_ref:
                                    band_bounced[b_i] += 1
                                d_rem = max(0, m_ref - g0 + 1)
                                p_null_bounce = 1.0 - ((1.0 - p0) ** d_rem)
                                band_null_probs[b_i].append(p_null_bounce)
                                active_entries[col][b_i] = None
                        if completed_g > hist_max[col]:
                            hist_max[col] = completed_g
                    cur_gap[col] = 0
                else:
                    if cur_gap[col] >= 0:
                        cur_gap[col] += 1

        # Count right-censored ongoing episodes (explicitly excluded from resolved rates!)
        right_censored_counts = [
            sum(1 for col in range(n_pool) if active_entries[col][b_i] is not None)
            for b_i in range(len(bands))
        ]

        # Summarize band bounce vs exact geometric null benchmark
        band_summary: dict[str, Any] = {}
        emp_band_lift = []
        for b_i, (lo, hi) in enumerate(bands):
            n_res = band_resolved[b_i]
            obs_rate = (band_bounced[b_i] / n_res) if n_res > 0 else 0.0
            null_mean = float(np.mean(band_null_probs[b_i])) if band_null_probs[b_i] else 0.0
            if n_res >= 5:
                var_null = float(np.sum([p * (1.0 - p) for p in band_null_probs[b_i]])) / (n_res * n_res)
                z_val = (obs_rate - null_mean) / math.sqrt(max(1e-12, var_null))
                p_val = float(2.0 * norm.sf(abs(z_val)))
            else:
                z_val, p_val = 0.0, 1.0
            emp_band_lift.append(obs_rate - null_mean)
            band_summary[f"[{lo:.2f},{hi:.2f})"] = {
                "resolved_episodes": n_res,
                "right_censored_excluded": right_censored_counts[b_i],
                "observed_bounce_rate": round(obs_rate, 4),
                "exact_geom_null_bounce_rate": round(null_mean, 4),
                "z_stat": round(z_val, 3),
                "p_value": round(p_val, 5),
            }

        # Score each number at target draw t using its current ratio R_t(n) = g_{t-1}(n) / M_{t-1}(n)
        g_max_now = int(hist_max.max())
        raw: dict[int, float] = {}
        per_num_ratios: dict[int, float] = {}
        for col in range(n_pool):
            num = cache.min_num + col
            g_now = int(cache.current_gaps[col])
            m_num = int(hist_max[col])
            if cfg.record_reference == "global_max":
                m_ref = max(1, g_max_now)
            elif cfg.record_reference == "hybrid":
                m_ref = max(1, int(round(0.5 * (m_num + g_max_now))))
            else:
                m_ref = max(1, m_num)
            ratio = g_now / float(m_ref)
            per_num_ratios[num] = round(ratio, 4)

            if cfg.scoring_mode == "contrarian_fade":
                raw[num] = -ratio
            elif cfg.scoring_mode == "empirical_band_rate":
                val = 0.0
                for b_i, (lo, hi) in enumerate(bands):
                    if lo <= ratio < hi:
                        val = emp_band_lift[b_i]
                        break
                raw[num] = float(val)
            else:
                raw[num] = ratio

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "band_bounce_audit": band_summary,
                "max_current_proximity_ratio": max(per_num_ratios.values()) if per_num_ratios else 0.0,
                "top5_proximity": sorted(per_num_ratios.items(), key=lambda x: x[1], reverse=True)[:5],
            },
        )
