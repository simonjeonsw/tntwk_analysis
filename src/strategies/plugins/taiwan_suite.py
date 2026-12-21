"""Plugin E2: Taiwan Pattern Suite — 5 Modular Capability-Gated Sub-Plugins (docs/06 §2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import binomtest, chi2_contingency, chisquare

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
from src.truth_core.null_lab.multiple_testing import benjamini_hochberg_fdr


# ---------------------------------------------------------------------------
# E2.1: DrawOrderPositionalScorer (tw_draw_order_v1)
# ---------------------------------------------------------------------------
class DrawOrderParams(BaseModel):
    window: int = Field(default=300, ge=30)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class DrawOrderPositionalScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="tw_draw_order_v1",
        display_name="Draw-Order Positional Scorer (落球順序)",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=("has_draw_order",),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Scores numbers via drop-order positional excess & N x k contingency test.",
    )
    param_schema = DrawOrderParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: DrawOrderParams = self.parse_params(params)  # type: ignore[assignment]
        if self.missing_capabilities(game):
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.SKIPPED_CAPABILITY, self.spec.justification_tag,
                {"missing_capabilities": self.missing_capabilities(game)},
            )
        ordered_draws = [d for d in view.draws if d.main_nums_draw_order is not None]
        if len(ordered_draws) < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        min_m, max_m, k = game.pool_bounds("main")
        n_pool = max_m - min_m + 1
        recent = ordered_draws[-cfg.window :]
        tab = np.zeros((n_pool, k), dtype=np.int64)
        for d in recent:
            for pos_i, num in enumerate(d.main_nums_draw_order):  # type: ignore[arg-type]
                tab[num - min_m, pos_i] += 1

        chi2_stat, p_val, _, exp = chi2_contingency(tab + 1e-9)
        # Score each number by max positional excess z-score (captures slot affinity)
        z_mat = (tab - exp) / np.sqrt(np.maximum(1e-9, exp))
        sig = np.max(z_mat, axis=1)
        raw = {min_m + i: float(sig[i]) for i in range(n_pool)}

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={"draws_used": len(recent), "chi2": round(float(chi2_stat), 3), "p_value": round(float(p_val), 5)},
        )


# ---------------------------------------------------------------------------
# E2.2: TuoPaiCoTriggerScorer (tuopai_cotrigger_v1 — 拖牌)
# ---------------------------------------------------------------------------
class TuoPaiParams(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3])
    laplace_alpha: float = Field(default=15.0, ge=0.5)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class TuoPaiCoTriggerScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="tuopai_cotrigger_v1",
        display_name="TuoPai Lagged Co-Trigger Scorer (拖牌)",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Smoothed lagged conditional lift P(B_t | A_{t-l}) aggregated across active trigger balls.",
    )
    param_schema = TuoPaiParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: TuoPaiParams = self.parse_params(params)  # type: ignore[assignment]
        max_lag = max(cfg.lags) if cfg.lags else 1
        if view.count < max(self.spec.min_history_required, max_lag + 10):
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat.astype(np.float64)
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool
        alpha = cfg.laplace_alpha

        agg_lift = np.zeros(n_pool, dtype=np.float64)
        used_lags = 0
        for lag in cfg.lags:
            if t <= lag + 5:
                continue
            # Transition matrix C[A, B] = count(A at s-lag AND B at s)
            c_ab = y[:-lag].T @ y[lag:]  # (N, N)
            c_a = y[:-lag].sum(axis=0)[:, None]  # (N, 1)
            p_b_given_a = (c_ab + alpha * p0) / (c_a + alpha)
            lift_ab = p_b_given_a / p0  # (N, N)
            # Active triggers for target draw t are balls present at draw t - lag (index t - lag)
            active_a = y[t - lag] > 0.5
            if np.any(active_a):
                agg_lift += lift_ab[active_a].mean(axis=0)
                used_lags += 1

        if used_lags > 0:
            agg_lift /= float(used_lags)
        raw = {cache.min_num + i: float(agg_lift[i]) for i in range(n_pool)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={"lags_evaluated": cfg.lags, "max_lift": round(float(agg_lift.max()), 4)},
        )


# ---------------------------------------------------------------------------
# E2.3: BanLuGridRuleMiner (banlu_miner_v1 — 版路)
# ---------------------------------------------------------------------------
def banlu_modular_wrap(x: int, offset: int, pool_size: int) -> int:
    """Exact 1-based modular wrap: ((x - 1 + offset) mod N) + 1 (docs/06 E2.3)."""
    return ((int(x) - 1 + int(offset)) % int(pool_size)) + 1


class BanLuParams(BaseModel):
    max_lag: int = Field(default=3, ge=1, le=5)
    max_offset: int = Field(default=10, ge=1, le=20)
    top_k_rules: int = Field(default=10, ge=1, le=50)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class BanLuGridRuleMiner(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="banlu_miner_v1",
        display_name="BanLu Modular Grid Rule Miner (版路, OOS-Guarded)",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=100,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="1-based modular arithmetic rule scan ((x-1±c) mod N)+1 with mandatory discovery/validation OOS split & BH FDR.",
    )
    param_schema = BanLuParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: BanLuParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        min_m, max_m, k = game.pool_bounds("main")
        n_pool = max_m - min_m + 1
        p0 = k / n_pool
        draws = view.draws
        t = len(draws)

        # Build matrix X of shape (T, k) using draw order if available else sorted numbers
        x_mat = np.array(
            [
                d.main_nums_draw_order if d.main_nums_draw_order is not None else d.main_nums_sorted
                for d in draws
            ],
            dtype=np.int32,
        )
        y_mat = view.to_binary_matrix(ZoneType.MAIN)

        # Mandatory internal split inside HistoricalView: discovery (first 60%) -> OOS validation (last 40%)
        split_idx = max(cfg.max_lag + 20, int(t * 0.6))
        offsets = list(range(-cfg.max_offset, cfg.max_offset + 1))

        candidates_info = []
        for lag in range(1, cfg.max_lag + 1):
            src_disc = x_mat[0 : split_idx - lag]        # predicts [lag .. split_idx-1]
            tgt_disc = y_mat[lag:split_idx]
            src_val = x_mat[split_idx - lag : t - lag]   # predicts [split_idx .. t-1]
            tgt_val = y_mat[split_idx:t]
            n_val = tgt_val.shape[0]
            if n_val < 15:
                continue

            row_disc = np.arange(tgt_disc.shape[0])
            row_val = np.arange(n_val)

            for pos in range(k):
                col_disc = src_disc[:, pos]
                col_val = src_val[:, pos]
                for c_off in offsets:
                    pred_disc_idx = ((col_disc - min_m + c_off) % n_pool)
                    disc_rate = float(np.mean(tgt_disc[row_disc, pred_disc_idx]))

                    pred_val_idx = ((col_val - min_m + c_off) % n_pool)
                    val_hits = int(np.sum(tgt_val[row_val, pred_val_idx]))
                    candidates_info.append((disc_rate, lag, pos, c_off, val_hits, n_val))

        # Rank strictly by discovery hit rate; test top_k on held-out internal validation slice with BH FDR
        candidates_info.sort(key=lambda r: r[0], reverse=True)
        top_rules = candidates_info[: cfg.top_k_rules]
        val_pvals = [
            float(binomtest(r[4], r[5], p0, alternative="greater").pvalue) for r in top_rules
        ]
        val_qvals = benjamini_hochberg_fdr(val_pvals) if val_pvals else np.array([])

        raw = {n: 0.0 for n in range(min_m, max_m + 1)}
        rule_summary = []
        for idx, (d_rate, lag, pos, c_off, v_hits, n_val) in enumerate(top_rules):
            v_rate = v_hits / max(1, n_val)
            # Predict target draw t from x_mat[t - lag, pos]
            src_num = int(x_mat[t - lag, pos])
            pred_num = banlu_modular_wrap(src_num, c_off, n_pool)
            weight = max(0.0, v_rate - p0)
            raw[pred_num] += weight
            rule_summary.append(
                {
                    "rule": f"lag={lag},pos={pos+1},offset={c_off:+d}",
                    "disc_rate": round(d_rate, 4),
                    "oos_val_rate": round(v_rate, 4),
                    "oos_fdr_q": round(float(val_qvals[idx]), 4),
                    "predicted_ball": pred_num,
                }
            )

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "rules_scanned": len(candidates_info),
                "top_rules_oos": rule_summary[:5],
                "min_oos_fdr_q": round(float(np.min(val_qvals)), 4) if val_qvals.size else 1.0,
            },
        )


# ---------------------------------------------------------------------------
# E2.4: CarryoverNeighborDiagonalScorer (taiwan_carry_diag_v1 — 重號/隣號/隔期/斜連號)
# ---------------------------------------------------------------------------
class CarryDiagParams(BaseModel):
    laplace_alpha: float = Field(default=20.0, ge=1.0)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class CarryoverNeighborDiagonalScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="taiwan_carry_diag_v1",
        display_name="Carryover / Neighbor / Skip / Diagonal Streak Scorer (重號·隣號·斜連號)",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=30,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Scores carryover (lag-1), neighbor (±1), skip carryover (lag-2) & diagonal streaks weighted by empirical continuation rates.",
    )
    param_schema = CarryDiagParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: CarryDiagParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool

        def _pattern_masks(prev1: np.ndarray, prev2: np.ndarray) -> dict[str, np.ndarray]:
            carry = prev1 == 1
            nb = np.zeros(n_pool, dtype=bool)
            nb[1:] |= prev1[:-1] == 1
            nb[:-1] |= prev1[1:] == 1
            skip2 = (prev2 == 1) & (prev1 == 0)
            diag = np.zeros(n_pool, dtype=bool)
            # Ascending: n-2 at t-2 AND n-1 at t-1
            diag[2:] |= (prev2[:-2] == 1) & (prev1[1:-1] == 1)
            # Descending: n+2 at t-2 AND n+1 at t-1
            diag[:-2] |= (prev2[2:] == 1) & (prev1[1:-1] == 1)
            return {"carryover_lag1": carry, "neighbor_lag1": nb, "skip_lag2": skip2, "diagonal": diag}

        exp_c = {k: 0 for k in ("carryover_lag1", "neighbor_lag1", "skip_lag2", "diagonal")}
        hit_c = {k: 0 for k in exp_c}
        for s in range(2, t):
            masks = _pattern_masks(y[s - 1], y[s - 2])
            ys = y[s]
            for name, m in masks.items():
                exp_c[name] += int(np.sum(m))
                hit_c[name] += int(np.sum(ys[m]))

        alpha = cfg.laplace_alpha
        lifts = {
            name: ((hit_c[name] + alpha * p0) / (exp_c[name] + alpha)) / p0
            for name in exp_c
        }

        now_masks = _pattern_masks(y[t - 1], y[t - 2])
        raw_vec = np.zeros(n_pool, dtype=np.float64)
        for name, m in now_masks.items():
            raw_vec += m.astype(np.float64) * (lifts[name] - 1.0)

        raw = {cache.min_num + i: float(raw_vec[i]) for i in range(n_pool)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "pattern_lifts": {k: round(v, 4) for k, v in lifts.items()},
                "active_counts_now": {k: int(np.sum(v)) for k, v in now_masks.items()},
            },
        )


# ---------------------------------------------------------------------------
# E2.5: Zone2DedicatedEngine (tw_zone2_engine_v1)
# ---------------------------------------------------------------------------
class Zone2Params(BaseModel):
    rolling_window: int = Field(default=100, ge=20)
    markov_alpha: float = Field(default=5.0, ge=0.5)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class Zone2DedicatedEngine(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="tw_zone2_engine_v1",
        display_name="Zone-2 Dedicated Engine (TW Super Lotto 1..8)",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.SECONDARY,
        required_capabilities=("secondary_independent_pool",),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Dedicated Zone-2 frequency, gap, 8x8 Markov transition & df=7 uniformity scorer.",
    )
    param_schema = Zone2Params

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.SECONDARY,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: Zone2Params = self.parse_params(params)  # type: ignore[assignment]
        if self.missing_capabilities(game):
            return build_uniform_status_result(
                self.spec.plugin_id, game, ZoneType.MAIN, view.cutoff_draw_seq,
                StatusFlag.SKIPPED_CAPABILITY, self.spec.justification_tag,
                {"missing_capabilities": self.missing_capabilities(game)},
            )
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, ZoneType.SECONDARY, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, ZoneType.SECONDARY)
        y = cache.y_mat
        t, n_s = y.shape
        p0 = 1.0 / n_s

        # 8x8 Dirichlet-smoothed Markov transition
        seq = np.argmax(y, axis=1)
        trans = np.zeros((n_s, n_s), dtype=np.float64)
        for i in range(1, t):
            trans[seq[i - 1], seq[i]] += 1.0
        last_state = int(seq[-1])
        markov_p = (trans[last_state] + cfg.markov_alpha * p0) / (
            trans[last_state].sum() + cfg.markov_alpha
        )

        # Global df=7 uniformity test
        total_counts = y.sum(axis=0).astype(np.int64)
        chi2_u, p_u = chisquare(total_counts, f_exp=np.full(n_s, t / n_s))

        raw = {cache.min_num + i: float(markov_p[i]) for i in range(n_s)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, ZoneType.SECONDARY, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "zone2_counts": {cache.min_num + i: int(total_counts[i]) for i in range(n_s)},
                "df7_chi2": round(float(chi2_u), 4),
                "df7_p_value": round(float(p_u), 5),
                "last_zone2_ball": cache.min_num + last_state,
            },
        )
