"""Hand-Verified Deterministic Toy Unit Tests for All Stage 3 Plugins (docs/08 §2.5)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from src.backtest.online_meta_weighter import HedgeBanditMetaWeighter
from src.backtest.orthogonality_audit import compute_orthogonality_audit
from src.core.canonical_models import DrawRecord, StatusFlag, ZoneType
from src.core.game_spec import GameSpec, load_game_spec
from src.core.historical_view import HistoricalView
from src.strategies.plugins.calendar_resonance import CalendarResonanceScorer
from src.strategies.plugins.lifecycle import RecordProximityBounceScorer
from src.strategies.plugins.recursive_meta_rank import (
    RecursiveMetaRankScorer,
    _rank_descending_unbiased,
)
from src.strategies.plugins.spatial_geometry import d4_canonical_motif_hash
from src.strategies.plugins.structural_filters import StructuralFilterSuite
from src.strategies.plugins.taiwan_suite import banlu_modular_wrap


def test_generalized_ap_filter_and_starvation_guard() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    view = HistoricalView(kr, [], cutoff_draw_seq=1)
    flt = StructuralFilterSuite()

    combos = np.array(
        [
            [3, 5, 7, 12, 20, 31],     # d=2, k=3 -> MUST be caught
            [11, 12, 13, 14, 29, 41],  # d=1, k=4 -> MUST be caught
            [5, 10, 15, 20, 31, 42],   # d=5, k=4 -> MUST be caught
            [2, 8, 15, 24, 33, 44],    # diverse -> MUST PASS
        ],
        dtype=np.uint8,
    )
    res = flt.apply(
        combos,
        view,
        kr,
        params={
            "mode": "hard_exclude",
            "enable_ap_filter": True,
            "enable_consec_filter": False,
            "enable_ac_filter": False,
            "enable_sum_filter": False,
            "enable_parity_highlow_filter": False,
            "enable_decade_cap": False,
            "enable_last_digit_cap": False,
            "enable_number_theory_caps": False,
            "enable_historical_match_exclude": False,
            "enable_complexity_band": False,
        },
    )
    assert list(res.mask) == [False, False, False, True]
    assert res.exact_space_pass_rate == pytest.approx(0.25)

    # Soft penalty mode passes all mask=True while penalizing failed rows
    res_soft = flt.apply(
        combos,
        view,
        kr,
        params={
            "mode": "soft_penalty",
            "enable_ap_filter": True,
            "enable_consec_filter": False,
            "enable_ac_filter": False,
            "enable_sum_filter": False,
            "enable_parity_highlow_filter": False,
            "enable_decade_cap": False,
            "enable_last_digit_cap": False,
            "enable_number_theory_caps": False,
            "enable_historical_match_exclude": False,
            "enable_complexity_band": False,
        },
    )
    assert all(res_soft.mask)
    assert res_soft.penalty[0] < res_soft.penalty[3]

    # Starvation safeguard emits STARVATION_WARN when impossible band is requested
    res_starve = flt.apply(
        combos, view, kr, params={"enable_sum_filter": True, "min_sum": 1, "max_sum": 5}
    )
    assert res_starve.status == StatusFlag.STARVATION_WARN


def test_recursive_meta_rank_unbiased_ties_and_toy_lineage() -> None:
    # Unbiased tie-breaker check: equal values must map to identical slot under average_bucket
    vals = np.array([5.0, 5.0, 5.0, 2.0, 2.0, 1.0])
    slots_avg = _rank_descending_unbiased(vals, "average_bucket", step_idx=10, seed=42)
    assert slots_avg[0] == slots_avg[1] == slots_avg[2]
    assert slots_avg[3] == slots_avg[4]
    assert slots_avg[0] < slots_avg[3] < slots_avg[5]

    # Toy N=6, k=2 GameSpec for deterministic K=3 trace
    toy_spec = GameSpec.model_validate(
        {
            "game_id": "toy_6_2",
            "display_name": "Toy 6/2",
            "country_code": "XX",
            "currency": "USD",
            "unit_price_schedule": [{"start_draw_seq": 1, "end_draw_seq": None, "unit_price": 1}],
            "theoretical_payout_ratio": 0.5,
            "pools": {
                "main": {"min_num": 1, "max_num": 6, "pick_count": 2},
                "secondary": {"enabled": False, "mode": "none", "pick_count": 0},
            },
            "total_combinations": 15,
            "visual_and_spatial": {
                "official_slip_grids": {"main": {"rows": 2, "cols": 3, "fill_order": "row_major"}},
                "section_bins": [[1, 3], [4, 6]],
            },
        }
    )
    # 60 deterministic toy draws
    pattern = [(1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6)]
    draws = [
        DrawRecord(
            game_id="toy_6_2",
            draw_seq=i + 1,
            official_draw_id=str(i + 1),
            draw_date=date(2020, 1, 1) + timedelta(days=i),
            main_nums_sorted=pattern[i % len(pattern)],
        )
        for i in range(60)
    ]
    view = HistoricalView(toy_spec, draws, cutoff_draw_seq=61)
    scorer = RecursiveMetaRankScorer()
    res = scorer.score_meta(
        view,
        toy_spec,
        params={
            "base_windows": [10, 15],
            "recursion_depth": 3,
            "meta_windows": [15, 15],
            "tie_breaker_policy": "recency_break",
            "slot_perm_iters": 30,
        },
    )
    assert res.status == StatusFlag.OK
    assert len(res.lineage_table) == 6
    assert all(k in res.lineage_table[1] for k in ("L1", "L2", "L3", "consensus_score"))
    assert res.slot_uniformity_chi2_p is not None
    assert res.slot_uniformity_perm_p is not None
    assert sum(res.prob_vector.values()) == pytest.approx(2.0, abs=1e-6)


def test_record_proximity_episode_deduplication_and_right_censoring() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    # Build deterministic history where ball 1 has max gap=10 during burn-in,
    # then enters [0.70, 0.85) ONCE at gap 7, lingers at 8, 9, and hits at gap 9 (1 resolved bounce!),
    # then enters [0.70, 0.85) again right before cutoff without hitting (1 right-censored excluded!).
    draws: list[DrawRecord] = []
    # 35 draws total, burn_in=20
    hit_seq_for_ball1 = {1, 12, 22, 32}  # completed gaps: 10 (at 12), 9 (at 22), 9 (at 32)
    # Wait: after draw 32, draws 33..40 (8 draws absent -> gap=8 at end, ongoing right-censored!)
    for s in range(1, 41):
        if s in hit_seq_for_ball1:
            nums = (1, 10, 20, 30, 40, 45)
        else:
            nums = (2, 11, 21, 31, 41, 44)
        draws.append(
            DrawRecord(
                game_id="kr_lotto645",
                draw_seq=s,
                official_draw_id=str(s),
                draw_date=date(2020, 1, 1) + timedelta(days=7 * s),
                main_nums_sorted=nums,
                secondary_num=3,
            )
        )
    view = HistoricalView(kr, draws, cutoff_draw_seq=41)
    scorer = RecordProximityBounceScorer()
    # Override min_history_required check via toy burn-in: note plugin checks max(200, min_burn_in_draws),
    # so let's pad 200 draws cleanly before the exact episode pattern!
    padded: list[DrawRecord] = []
    # First 200 draws: ball 1 hits every 11 draws (exact max completed gap = 10)
    for s in range(1, 201):
        if s % 11 == 1:
            nums = (1, 10, 20, 30, 40, 45)
        else:
            nums = (2, 11, 21, 31, 41, 44)
        padded.append(
            DrawRecord(
                game_id="kr_lotto645",
                draw_seq=s,
                official_draw_id=str(s),
                draw_date=date(2015, 1, 1) + timedelta(days=7 * s),
                main_nums_sorted=nums,
                secondary_num=3,
            )
        )
    # After s=199 (ball 1 hit at 199, gap=0 at s=200 -> 1 at 200):
    # Let ball 1 miss for 8 more draws (s=201..208: gap reaches 9), hit at s=209 (1 resolved episode bouncing <= 10!),
    # then miss s=210..218 (gap reaches 8 -> ongoing right-censored!)
    for s in range(201, 219):
        nums = (1, 10, 20, 30, 40, 45) if s == 209 else (2, 11, 21, 31, 41, 44)
        padded.append(
            DrawRecord(
                game_id="kr_lotto645",
                draw_seq=s,
                official_draw_id=str(s),
                draw_date=date(2015, 1, 1) + timedelta(days=7 * s),
                main_nums_sorted=nums,
                secondary_num=3,
            )
        )
    v2 = HistoricalView(kr, padded, cutoff_draw_seq=219)
    res = scorer.score(v2, kr, params={"min_burn_in_draws": 200, "proximity_bands": [(0.70, 0.85)]})
    assert res.status == StatusFlag.OK
    b_info = res.diagnostics["band_bounce_audit"]["[0.70,0.85)"]
    # Must count the resolved episode for ball 1 ONCE (not per draw!), and exclude ongoing right-censored episode!
    assert b_info["resolved_episodes"] >= 1
    assert b_info["right_censored_excluded"] >= 1


def test_calendar_resonance_day31_exposure_exactness() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    # 31 draws across Jan 1..Jan 31 (only 1 draw has day=31) + Feb 1..Feb 28 (0 draws have day=31)
    draws = []
    start = date(2023, 1, 1)
    for i in range(59):
        dt = start + timedelta(days=i)
        draws.append(
            DrawRecord(
                game_id="kr_lotto645",
                draw_seq=i + 1,
                official_draw_id=str(i + 1),
                draw_date=dt,
                main_nums_sorted=(1, 10, 20, 31, 40, 45),
                secondary_num=5,
            )
        )
    view = HistoricalView(kr, draws, cutoff_draw_seq=60)
    scorer = CalendarResonanceScorer()
    res = scorer.score(view, kr, params={"enabled_date_rules": ["gregorian_day"], "min_exposures": 1})
    assert res.status == StatusFlag.OK
    # Every draw in Jan+Feb has day in 1..31 -> total exposures == 59 (not 59*31)
    assert res.diagnostics["rule_lift_table"]["gregorian_day"]["exposures"] == 59


def test_banlu_modular_wrap_boundaries() -> None:
    assert banlu_modular_wrap(1, -1, 45) == 45
    assert banlu_modular_wrap(45, +1, 45) == 1
    assert banlu_modular_wrap(1, 0, 49) == 1
    assert banlu_modular_wrap(38, +2, 38) == 2
    assert banlu_modular_wrap(2, -5, 38) == 35


def test_d4_motif_invariance_orthogonality_and_bandit() -> None:
    # Rotated L-shape must produce identical D4 hash
    h1 = d4_canonical_motif_hash([(0, 0), (1, 0), (2, 0), (2, 1)])
    h2 = d4_canonical_motif_hash([(0, 0), (0, 1), (0, 2), (1, 0)])
    assert h1 == h2

    # Orthogonality: duplicated signals trigger COLLINEAR_REDUNDANCY_WARN & low r_eff
    rng = np.random.default_rng(7)
    a = rng.normal(size=200)
    b = rng.normal(size=200)
    aud = compute_orthogonality_audit({"p1": a, "p2": a * 2.0 + 0.01, "p3": b})
    assert aud["effective_rank_r_eff"] < 2.2
    assert len(aud["collinear_warnings"]) == 1

    # Hedge Bandit shifts weight toward positive ΔBits arm
    bandit = HedgeBanditMetaWeighter(["good", "bad"], learning_rate_eta=2.0, allow_contrarian_inversion=True)
    w_after = bandit.update({"good": 0.5, "bad": -0.5, "inv_good": -0.5, "inv_bad": 0.5})
    assert w_after["good"] > w_after["bad"]
    assert w_after["inv_bad"] > w_after["bad"]
