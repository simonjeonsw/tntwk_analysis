"""Plugin E3: Bonus-to-Main Spillover & Neighbor Gravity Scorer (docs/06 §2)."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import binomtest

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


class BonusSpilloverParams(BaseModel):
    max_lag: int = Field(default=5, ge=1, le=10)
    laplace_alpha: float = Field(default=20.0, ge=1.0)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class BonusSpilloverScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="bonus_spillover_v1",
        display_name="Bonus-to-Main Spillover & Neighbor Gravity Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=("secondary_same_pool_bonus",),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Measures bonus-to-main promotion & ±1 neighbor gravity across lags 1..5.",
    )
    param_schema = BonusSpilloverParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: BonusSpilloverParams = self.parse_params(params)  # type: ignore[assignment]
        if self.missing_capabilities(game):
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.SKIPPED_CAPABILITY, self.spec.justification_tag,
                {"missing_capabilities": self.missing_capabilities(game)},
            )
        if view.count < max(self.spec.min_history_required, cfg.max_lag + 10):
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, ZoneType.MAIN)
        y = cache.y_mat
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool
        draws = view.draws
        alpha = cfg.laplace_alpha

        lag_stats: dict[str, Any] = {}
        raw = {n: 0.0 for n in range(cache.min_num, cache.max_num + 1)}

        for lag in range(1, cfg.max_lag + 1):
            exp_direct, hit_direct = 0, 0
            exp_nb, hit_nb = 0, 0
            for s in range(lag, t):
                b_prev = draws[s - lag].secondary_num
                if b_prev is None or not (cache.min_num <= b_prev <= cache.max_num):
                    continue
                exp_direct += 1
                hit_direct += int(y[s, b_prev - cache.min_num])
                for nb in (b_prev - 1, b_prev + 1):
                    if cache.min_num <= nb <= cache.max_num:
                        exp_nb += 1
                        hit_nb += int(y[s, nb - cache.min_num])

            p_dir = (hit_direct + alpha * p0) / (exp_direct + alpha)
            p_nb = (hit_nb + alpha * p0) / (exp_nb + alpha)
            pv_dir = float(binomtest(hit_direct, exp_direct, p0).pvalue) if exp_direct >= 10 else 1.0
            lag_stats[f"lag_{lag}"] = {
                "direct_lift": round(p_dir / p0, 4),
                "direct_p": round(pv_dir, 5),
                "neighbor_lift": round(p_nb / p0, 4),
            }

            # Apply to active bonus at draw t - lag
            active_b = draws[t - lag].secondary_num
            if active_b is not None and cache.min_num <= active_b <= cache.max_num:
                raw[active_b] += (p_dir / p0 - 1.0)
                for nb in (active_b - 1, active_b + 1):
                    if cache.min_num <= nb <= cache.max_num:
                        raw[nb] += 0.5 * (p_nb / p0 - 1.0)

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={"lag_spillover": lag_stats},
        )
