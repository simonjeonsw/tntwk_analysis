"""Plugin E5: Draw-Level Macro Phase Markov & Pendulum Mean-Reversion Scorer (docs/06 §2)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from src.core.canonical_models import (
    ComboScoreResult,
    JustificationTag,
    PluginCategory,
    PluginSpec,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.features.combo_features import ensure_combo_batch_dict
from src.strategies.base import BaseCombinationScorer


class MacroPhaseParams(BaseModel):
    excursion_window: int = Field(default=5, ge=2, le=20)
    dirichlet_alpha: float = Field(default=2.0, ge=0.1)
    mode: Literal["reversion", "persistence", "markov_mle"] = "reversion"


class MacroPhaseMarkovScorer(BaseCombinationScorer):
    spec = PluginSpec(
        plugin_id="macro_phase_markov_v1",
        display_name="Macro Phase State-Space Markov & Pendulum Mean-Reversion Scorer",
        category=PluginCategory.COMBO_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=30,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Dirichlet-smoothed draw-level state Markov transitions + Pendulum Mean-Reversion Vector.",
    )
    param_schema = MacroPhaseParams

    def score_batch(
        self,
        candidates: Any,
        view: HistoricalView,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> ComboScoreResult:
        cfg: MacroPhaseParams = self.parse_params(params)  # type: ignore[assignment]
        batch = ensure_combo_batch_dict(candidates, game)
        n_rows = len(batch["num_sum"])

        if view.count < self.spec.min_history_required:
            return ComboScoreResult(
                plugin_id=self.spec.plugin_id,
                cutoff_draw_seq=view.cutoff_draw_seq,
                scores=np.zeros(n_rows, dtype=np.float32),
                status=StatusFlag.BURN_IN_PENDING,
                justification_tag=self.spec.justification_tag,
            )

        min_m, max_m, k = game.pool_bounds("main")
        n_pool = max_m - min_m + 1
        mu_sum = k * (min_m + max_m) / 2.0
        sd_sum = math.sqrt(k * (n_pool - k) * (n_pool + 1) / 12.0)
        mu_odd = k * (math.ceil(n_pool / 2.0) / n_pool)

        # Historical draw-level macro states (sum_bin in {0=low,1=mid,2=high} x odd_bin in {0=even_heavy,1=bal,2=odd_heavy})
        draws = view.draws
        h_sums = np.array([sum(d.main_nums_sorted) for d in draws], dtype=np.float64)
        h_odds = np.array([sum(x & 1 for x in d.main_nums_sorted) for d in draws], dtype=np.float64)

        def _state_id(s_arr: np.ndarray, o_arr: np.ndarray) -> np.ndarray:
            sb = np.where(s_arr < mu_sum - 0.5 * sd_sum, 0, np.where(s_arr > mu_sum + 0.5 * sd_sum, 2, 1))
            ob = np.where(o_arr <= 2, 0, np.where(o_arr >= 4, 2, 1))
            return (sb * 3 + ob).astype(np.int32)

        h_states = _state_id(h_sums, h_odds)
        trans = np.full((9, 9), cfg.dirichlet_alpha, dtype=np.float64)
        for i in range(1, len(h_states)):
            trans[h_states[i - 1], h_states[i]] += 1.0
        trans /= trans.sum(axis=1, keepdims=True)

        last_state = int(h_states[-1])
        next_state_probs = trans[last_state]

        c_sums = batch["num_sum"].astype(np.float64)
        c_odds = batch["odd_count"].astype(np.float64)
        c_states = _state_id(c_sums, c_odds)

        if cfg.mode == "markov_mle":
            scores = np.log(np.maximum(1e-9, next_state_probs[c_states])).astype(np.float32)
        else:
            # Pendulum excursion of last m draws
            m_win = min(len(h_sums), cfg.excursion_window)
            exc_sum = float(np.mean(h_sums[-m_win:]) - mu_sum) / max(1e-9, sd_sum)
            exc_odd = float(np.mean(h_odds[-m_win:]) - mu_odd)
            target_sum = mu_sum + (-exc_sum if cfg.mode == "reversion" else exc_sum) * sd_sum
            target_odd = mu_odd + (-exc_odd if cfg.mode == "reversion" else exc_odd)
            d_sum = (c_sums - target_sum) / max(1e-9, sd_sum)
            d_odd = c_odds - target_odd
            scores = (-(d_sum * d_sum + 0.5 * d_odd * d_odd)).astype(np.float32)

        return ComboScoreResult(
            plugin_id=self.spec.plugin_id,
            cutoff_draw_seq=view.cutoff_draw_seq,
            scores=scores,
            status=StatusFlag.OK,
            justification_tag=self.spec.justification_tag,
            diagnostics={
                "last_macro_state": last_state,
                "recent_sum_excursion_z": round(float((np.mean(h_sums[-cfg.excursion_window :]) - mu_sum) / sd_sum), 3),
                "markov_next_state_top": int(np.argmax(next_state_probs)),
            },
        )
