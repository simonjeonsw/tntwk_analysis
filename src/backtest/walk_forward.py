"""Reusable Purged/Embargoed Walk-Forward Evaluation Engine (Layer 5, INV-02)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.canonical_models import DrawRecord, StatusFlag, ZoneType
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.registry import PluginRegistry
from src.strategies.base import BaseMetaRanker
from src.strategies.calibration import calibrate_bernoulli_probabilities
from src.truth_core.null_lab.scoring_rules import evaluate_probability_forecasts


def evaluate_plugin_ensemble_walk_forward(
    game: GameSpec,
    draws: list[DrawRecord],
    plugin_ids: list[str],
    eval_cutoffs: list[int],
    registry: PluginRegistry,
    plugin_weights: dict[str, float] | None = None,
    beta_temp: float = 0.05,
    master_seed: int = 2026122100,
) -> dict[str, Any]:
    """Evaluate a weighted blend of plugins strictly point-in-time on `eval_cutoffs`."""
    min_m, max_m, pick_m = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    by_seq = {d.draw_seq: d for d in draws}

    probs = np.full((len(eval_cutoffs), n_pool), pick_m / n_pool, dtype=np.float64)
    ys = np.zeros((len(eval_cutoffs), n_pool), dtype=np.uint8)
    active_plugins = []
    for pid in plugin_ids:
        ok, _ = registry.check_capabilities(pid, game)
        if ok:
            active_plugins.append((pid, registry.instantiate(pid)))

    for idx, cutoff in enumerate(eval_cutoffs):
        view = HistoricalView(game, draws, cutoff_draw_seq=cutoff)
        blend = {n: 0.0 for n in range(min_m, max_m + 1)}
        w_tot = 0.0
        for pid, plugin in active_plugins:
            w = float((plugin_weights or {}).get(pid, 1.0))
            if isinstance(plugin, BaseMetaRanker):
                res = plugin.score_meta(
                    view,
                    game,
                    params={
                        "base_windows": [50, 100, 150],
                        "meta_windows": [80, 80],
                        "run_compressed_slot_test": False,
                    },
                )
            else:
                res = plugin.score(view, game, zone=ZoneType.MAIN)  # type: ignore[attr-defined]
            if res.status == StatusFlag.OK and res.normalized_scores:
                for n in blend:
                    blend[n] += w * float(res.normalized_scores[n])
                w_tot += w
        if w_tot > 0:
            blend = {n: v / w_tot for n, v in blend.items()}
            p_vec = calibrate_bernoulli_probabilities(blend, pick_count=pick_m, beta_temp=beta_temp)
            for col in range(n_pool):
                probs[idx, col] = p_vec[min_m + col]

        target = by_seq[cutoff]
        for num in target.main_nums_sorted:
            ys[idx, num - min_m] = 1

    ev = evaluate_probability_forecasts(
        probs, ys, pool_size=n_pool, pick_count=pick_m, bootstrap_iters=200, seed=master_seed
    )
    ev["active_plugins"] = [pid for pid, _ in active_plugins]
    return ev
