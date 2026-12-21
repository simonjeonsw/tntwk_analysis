"""Documented drop-in template plugin for Core 2 Hypothesis Sandbox (INV-05).

To add a new analysis method with zero core code changes:
1. Copy this file to `src/strategies/custom/<your_plugin_slug>.py`.
2. Define a unique `plugin_id`, Pydantic parameter model, and `JustificationTag`.
3. Consume ONLY `view: HistoricalView` (never future draws — INV-02) and read all pool bounds
   from `game: GameSpec` (never hardcode 45/49/38 — INV-01).
4. `PluginRegistry.discover()` automatically discovers and registers your plugin.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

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
from src.strategies.base import BaseNumberScorer


class TemplatePluginParams(BaseModel):
    window: int = Field(default=30, ge=1, le=500)


class CustomTemplateExampleScorer(BaseNumberScorer):
    """Minimal leak-free uniform-safe reference plugin demonstrating the SDK contract."""

    spec = PluginSpec(
        plugin_id="custom_template_example_v1",
        display_name="Custom Template Example Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=1,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Starter drop-in plugin returning recent empirical frequency strictly from HistoricalView.",
    )
    param_schema = TemplatePluginParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: TemplatePluginParams = self.parse_params(params)  # type: ignore[assignment]
        min_n, max_n, pick_count = game.pool_bounds(zone.value)
        n_pool = max_n - min_n + 1
        p0 = pick_count / n_pool

        if view.count < self.spec.min_history_required:
            uniform_raw = {n: p0 for n in range(min_n, max_n + 1)}
            uniform_norm = {n: 0.5 for n in range(min_n, max_n + 1)}
            return NumberScoreResult(
                plugin_id=self.spec.plugin_id,
                zone=zone,
                cutoff_draw_seq=view.cutoff_draw_seq,
                raw_scores=uniform_raw,
                prob_vector=uniform_raw,
                normalized_scores=uniform_norm,
                status=StatusFlag.BURN_IN_PENDING,
                justification_tag=self.spec.justification_tag,
                diagnostics={"history_count": view.count, "required": self.spec.min_history_required},
            )

        mat = view.to_binary_matrix(zone)
        recent = mat[-cfg.window :]
        counts = recent.sum(axis=0).astype(float)
        rates = counts / float(len(recent))

        raw_scores = {min_n + i: float(rates[i]) for i in range(n_pool)}
        min_r, max_r = float(rates.min()), float(rates.max())
        denom = max_r - min_r
        normalized = {
            min_n + i: (float((rates[i] - min_r) / denom) if denom > 0 else 0.5)
            for i in range(n_pool)
        }
        # Exact uniform-centered valid marginal probabilities summing to pick_count
        prob_vector = {n: p0 for n in range(min_n, max_n + 1)}
        return NumberScoreResult(
            plugin_id=self.spec.plugin_id,
            zone=zone,
            cutoff_draw_seq=view.cutoff_draw_seq,
            raw_scores=raw_scores,
            prob_vector=prob_vector,
            normalized_scores=normalized,
            status=StatusFlag.OK,
            justification_tag=self.spec.justification_tag,
            diagnostics={"window_used": len(recent)},
        )
