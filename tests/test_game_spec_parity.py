"""3-Game Parity, Capability Gating & Drop-In Custom Plugin Auto-Discovery Tests (docs/08 §2.2, INV-01/05/09)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np

from src.core.canonical_models import StatusFlag, ZoneType
from src.core.game_spec import load_all_game_specs
from src.core.historical_view import HistoricalView
from src.core.registry import PluginRegistry
from src.strategies.base import (
    BaseCombinationScorer,
    BaseHardFilter,
    BaseMetaRanker,
    BaseNumberScorer,
)
from src.truth_core.null_lab.placebo_generator import generate_placebo_history


def test_3game_parity_and_capability_gating() -> None:
    specs = load_all_game_specs("configs/games")
    reg = PluginRegistry()
    discovered = reg.discover()
    assert len(discovered) >= 15

    dates = [date(2015, 1, 3) + timedelta(days=4 * i) for i in range(360)]
    sample_combos = np.array(
        [[1, 5, 12, 19, 27, 35], [2, 8, 14, 21, 30, 38]], dtype=np.uint8
    )

    for gid, spec in specs.items():
        draws = generate_placebo_history(spec, dates, master_seed=9999, stream_idx=0)
        # Verify TW638 independent pool permits secondary_num equal to a main number
        if gid == "tw_superlotto638":
            collisions = sum(1 for d in draws if d.secondary_num in d.main_nums_sorted)
            assert collisions > 0

        view = HistoricalView(spec, draws, cutoff_draw_seq=361)

        for pid in discovered:
            plugin = reg.instantiate(pid)
            if isinstance(plugin, BaseMetaRanker):
                res = plugin.score_meta(
                    view, spec, params={"base_windows": [50, 100], "meta_windows": [80, 80], "slot_perm_iters": 20}
                )
                assert res.status == StatusFlag.OK
                assert abs(sum(res.prob_vector.values()) - spec.pools.main.pick_count) < 1e-6
            elif isinstance(plugin, BaseNumberScorer):
                zone = ZoneType.SECONDARY if plugin.spec.target_zone == ZoneType.SECONDARY else ZoneType.MAIN
                res = plugin.score(view, spec, zone=zone)
                if pid == "tw_zone2_engine_v1":
                    if gid == "tw_superlotto638":
                        assert res.status == StatusFlag.OK
                        assert len(res.prob_vector) == 8
                    else:
                        assert res.status == StatusFlag.SKIPPED_CAPABILITY
                elif pid == "bonus_spillover_v1":
                    if gid == "tw_superlotto638":
                        assert res.status == StatusFlag.SKIPPED_CAPABILITY
                    else:
                        assert res.status == StatusFlag.OK
                else:
                    assert res.status == StatusFlag.OK
                    expected_k = spec.pools.main.pick_count
                    assert abs(sum(res.prob_vector.values()) - expected_k) < 1e-6
            elif isinstance(plugin, BaseCombinationScorer):
                res = plugin.score_batch(sample_combos, view, spec)
                assert res.status == StatusFlag.OK
                assert len(res.scores) == 2
            elif isinstance(plugin, BaseHardFilter):
                res = plugin.apply(sample_combos, view, spec)
                assert len(res.mask) == 2

    # Explicitly test has_draw_order=False -> tw_draw_order_v1 emits SKIPPED_CAPABILITY
    kr_no_order = specs["kr_lotto645"].model_copy(
        update={
            "capabilities": specs["kr_lotto645"].capabilities.model_copy(
                update={"has_draw_order": False}
            )
        }
    )
    draws_kr = generate_placebo_history(kr_no_order, dates[:100], master_seed=1, stream_idx=0)
    view_kr = HistoricalView(kr_no_order, draws_kr, cutoff_draw_seq=101)
    do_plugin = reg.instantiate("tw_draw_order_v1")
    res_skip = do_plugin.score(view_kr, kr_no_order)  # type: ignore[attr-defined]
    assert res_skip.status == StatusFlag.SKIPPED_CAPABILITY


def test_dropin_custom_plugin_autodiscovery() -> None:
    """Dropping a brand-new plugin file into src/strategies/custom/ auto-discovers without core edits (INV-05)."""
    custom_file = Path("src/strategies/custom/_temp_dropin_test_plugin.py")
    code = '''
from src.core.canonical_models import JustificationTag, PluginCategory, PluginSpec, ZoneType
from src.strategies.base import BaseNumberScorer
from src.strategies.calibration import build_number_score_result

class TempDropInScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="temp_dropin_test_v1",
        display_name="Temp Drop-In Test",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=1,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
    )
    def score(self, view, game, zone=ZoneType.MAIN, params=None):
        lo, hi, _ = game.pool_bounds(zone.value)
        raw = {n: float(n) for n in range(lo, hi + 1)}
        return build_number_score_result(self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq, self.spec.justification_tag)
'''
    try:
        custom_file.write_text(code, encoding="utf-8")
        reg = PluginRegistry()
        discovered = reg.discover_directory(custom_file.parent)
        assert "temp_dropin_test_v1" in discovered
    finally:
        if custom_file.exists():
            custom_file.unlink()
