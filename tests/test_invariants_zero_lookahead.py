"""Mandatory Zero Look-Ahead Future-Mutation Contract Tests (INV-02, docs/08 §2.1)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from src.core.canonical_models import DrawRecord, PrizeTierRecord, ZoneType
from src.core.game_spec import load_game_spec
from src.core.historical_view import HistoricalView
from src.core.registry import PluginRegistry
from src.strategies.base import (
    BaseCombinationScorer,
    BaseHardFilter,
    BaseMetaRanker,
    BaseNumberScorer,
)
from src.truth_core.crowd_ev.popularity_deconv import fit_tier_deconvolution
from src.truth_core.null_lab.placebo_generator import generate_placebo_history
from src.truth_core.panel_gatekeeper import build_panel_dataset


def _make_history_with_tiers(game_path: str, total_draws: int = 420):
    spec = load_game_spec(game_path)
    dates = [date(2012, 1, 7) + timedelta(days=7 * i) for i in range(total_draws)]
    draws = generate_placebo_history(spec, dates, master_seed=20260303, stream_idx=1)
    # Add synthetic sales & tier 5 winners so deconvolution can run too
    enriched = []
    tiers = []
    for d in draws:
        enriched.append(d.model_copy(update={"ticket_count_est": 80_000_000.0}))
        tiers.append(
            PrizeTierRecord(
                game_id=spec.game_id,
                draw_seq=d.draw_seq,
                tier_rank=5,
                tier_label="5등",
                match_rule_code="3+0",
                winner_count=1_800_000 + (d.draw_seq % 5000),
                prize_per_winner_local=5000.0,
                is_fixed_prize=True,
            )
        )
    return spec, enriched, tiers


def _mutate_future(draws: list[DrawRecord], tiers: list[PrizeTierRecord], cutoff: int):
    mut_draws = []
    for d in draws:
        if d.draw_seq >= cutoff:
            # Radically alter all future winning numbers, dates, and sales!
            mut_draws.append(
                d.model_copy(
                    update={
                        "main_nums_sorted": (1, 2, 3, 4, 5, 6),
                        "main_nums_draw_order": (6, 5, 4, 3, 2, 1) if d.main_nums_draw_order else None,
                        "secondary_num": 7,
                        "draw_date": date(2099, 12, 31),
                        "ticket_count_est": 999_999_999.0,
                    }
                )
            )
        else:
            mut_draws.append(d)

    mut_tiers = []
    for t in tiers:
        if t.draw_seq >= cutoff:
            mut_tiers.append(t.model_copy(update={"winner_count": 99_999_999}))
        else:
            mut_tiers.append(t)
    return mut_draws, mut_tiers


def test_zero_lookahead_bit_identical_all_registered_plugins() -> None:
    cutoff = 360
    spec, draws, tiers = _make_history_with_tiers("configs/games/kr_lotto645.yaml", total_draws=420)
    mut_draws, mut_tiers = _mutate_future(draws, tiers, cutoff)

    v_orig = HistoricalView(spec, draws, cutoff_draw_seq=cutoff, prize_tiers=tiers)
    v_mut = HistoricalView(spec, mut_draws, cutoff_draw_seq=cutoff, prize_tiers=mut_tiers)

    # Guard direct slice access
    with pytest.raises(PermissionError, match="INV-02"):
        v_orig.get_draw(cutoff)

    reg = PluginRegistry()
    discovered = reg.discover()
    assert len(discovered) >= 15

    sample_combos = np.array(
        [
            [2, 8, 15, 24, 33, 44],
            [1, 2, 3, 4, 5, 6],
            [5, 11, 19, 27, 36, 41],
            [3, 9, 14, 22, 30, 45],
        ],
        dtype=np.uint8,
    )

    for pid in discovered:
        plugin = reg.instantiate(pid)
        if isinstance(plugin, BaseMetaRanker):
            r1 = plugin.score_meta(v_orig, spec, params={"base_windows": [50, 100], "meta_windows": [80, 80], "slot_perm_iters": 20})
            r2 = plugin.score_meta(v_mut, spec, params={"base_windows": [50, 100], "meta_windows": [80, 80], "slot_perm_iters": 20})
            for k in r1.raw_scores:
                assert abs(r1.raw_scores[k] - r2.raw_scores[k]) <= 1e-12, f"{pid} raw_scores leaked!"
                assert abs(r1.prob_vector[k] - r2.prob_vector[k]) <= 1e-12, f"{pid} prob_vector leaked!"
                assert abs(r1.normalized_scores[k] - r2.normalized_scores[k]) <= 1e-12, f"{pid} norm leaked!"
        elif isinstance(plugin, BaseNumberScorer):
            zone = ZoneType.SECONDARY if plugin.spec.target_zone == ZoneType.SECONDARY else ZoneType.MAIN
            r1 = plugin.score(v_orig, spec, zone=zone)
            r2 = plugin.score(v_mut, spec, zone=zone)
            assert r1.status == r2.status
            for k in r1.raw_scores:
                assert abs(r1.raw_scores[k] - r2.raw_scores[k]) <= 1e-12, f"{pid} raw_scores leaked!"
                assert abs(r1.prob_vector[k] - r2.prob_vector[k]) <= 1e-12, f"{pid} prob_vector leaked!"
                assert abs(r1.normalized_scores[k] - r2.normalized_scores[k]) <= 1e-12, f"{pid} norm leaked!"
        elif isinstance(plugin, BaseCombinationScorer):
            r1 = plugin.score_batch(sample_combos, v_orig, spec)
            r2 = plugin.score_batch(sample_combos, v_mut, spec)
            np.testing.assert_allclose(r1.scores, r2.scores, atol=1e-12, err_msg=f"{pid} leaked!")
        elif isinstance(plugin, BaseHardFilter):
            r1 = plugin.apply(sample_combos, v_orig, spec)
            r2 = plugin.apply(sample_combos, v_mut, spec)
            np.testing.assert_array_equal(r1.mask, r2.mask, err_msg=f"{pid} mask leaked!")
            np.testing.assert_allclose(r1.penalty, r2.penalty, atol=1e-12, err_msg=f"{pid} penalty leaked!")

    # PanelGatekeeper dataset & PopularityDeconvolution bit-identical future-mutation checks
    x1, y1, s1 = build_panel_dataset(v_orig, spec, min_burn_in=100)
    x2, y2, s2 = build_panel_dataset(v_mut, spec, min_burn_in=100)
    np.testing.assert_allclose(x1, x2, atol=1e-12)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(s1, s2)

    d1 = fit_tier_deconvolution(v_orig, spec, tier_rank=5)
    d2 = fit_tier_deconvolution(v_mut, spec, tier_rank=5)
    assert d1["gamma_by_number"] == d2["gamma_by_number"]
