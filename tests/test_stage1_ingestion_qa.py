"""Stage 1 Ingestion, Reconciler, Exhaustive Feature Math & QA Gate Unit Tests."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.core.canonical_models import DrawRecord
from src.core.game_spec import load_game_spec
from src.ingestion.exhaustive_builder import _compute_chunk_table, _prepare_game_precomp
from src.ingestion.reconciler import (
    CrossSourceRecord,
    enrich_draw_order,
    reconcile_overlap,
    roc_to_iso_date,
)
from src.qa.contract_gate import evaluate_contract_gates


def test_roc_to_iso_date() -> None:
    assert roc_to_iso_date(93, 1, 5) == date(2004, 1, 5)
    assert roc_to_iso_date(115, 12, 18) == date(2026, 12, 18)
    with pytest.raises(ValueError):
        roc_to_iso_date(50, 1, 1)


def test_reconcile_overlap_detects_zero_and_nonzero_diff() -> None:
    spec = load_game_spec("configs/games/tw_biglotto649.yaml")
    prim = [
        DrawRecord(
            game_id=spec.game_id,
            draw_seq=i,
            official_draw_id=f"103{i:03d}",
            draw_date=date(2014, 1, i),
            main_nums_sorted=(1, 2, 3, 4, 5, 6),
            secondary_num=7,
        )
        for i in range(1, 11)
    ]
    sec_ok = [
        CrossSourceRecord(
            draw_date=date(2014, 1, i),
            main_nums_sorted=(1, 2, 3, 4, 5, 6),
            secondary_num=7,
        )
        for i in range(1, 11)
    ]
    rep_ok = reconcile_overlap(
        spec.game_id, prim, sec_ok, "A", "B", min_overlap_draws=5
    )
    assert rep_ok["gate_g6_pass"] is True
    assert rep_ok["mismatch_count"] == 0

    sec_bad = list(sec_ok)
    sec_bad[3] = CrossSourceRecord(
        draw_date=date(2014, 1, 4),
        main_nums_sorted=(1, 2, 3, 4, 5, 9),
        secondary_num=7,
    )
    rep_bad = reconcile_overlap(
        spec.game_id, prim, sec_bad, "A", "B", min_overlap_draws=5
    )
    assert rep_bad["gate_g6_pass"] is False
    assert rep_bad["mismatch_count"] == 1


def test_enrich_draw_order_rejects_set_mismatch() -> None:
    rec = DrawRecord(
        game_id="kr_lotto645",
        draw_seq=1,
        official_draw_id="1",
        draw_date=date(2002, 12, 7),
        main_nums_sorted=(10, 23, 29, 33, 37, 40),
        secondary_num=16,
    )
    ok_list, ok_stats = enrich_draw_order(
        [rec], {"1": ((37, 23, 10, 33, 29, 40), 16)}
    )
    assert ok_list[0].main_nums_draw_order == (37, 23, 10, 33, 29, 40)
    assert ok_stats["draw_order_rejected_mismatch"] == 0

    bad_list, bad_stats = enrich_draw_order(
        [rec], {"1": ((1, 2, 3, 4, 5, 6), 16)}
    )
    assert bad_list[0].main_nums_draw_order is None
    assert bad_stats["draw_order_rejected_mismatch"] == 1


def test_exhaustive_static_features_exact_hand_verified() -> None:
    spec = load_game_spec("configs/games/kr_lotto645.yaml")
    precomp = _prepare_game_precomp(spec)
    combos = np.array(
        [
            [1, 2, 3, 4, 5, 6],        # d=1 run=6, AC=0, collinear=6, hull=0, MST=5.0, LZ low
            [3, 5, 7, 12, 20, 31],     # d=2 AP len=3 (3,5,7), birthday_count=6
            [5, 10, 15, 20, 31, 42],   # d=5 AP len=4 (5,10,15,20)
            [2, 8, 15, 24, 33, 44],    # diverse spread
        ],
        dtype=np.uint8,
    )
    tbl = _compute_chunk_table(combos, 0, spec, precomp)
    d = tbl.to_pydict()

    # Row 0: [1,2,3,4,5,6]
    assert d["num_sum"][0] == 21
    assert d["ac_value"][0] == 0
    assert d["max_consec_run"][0] == 6
    assert d["consec_pair_count"][0] == 5
    assert d["slip_max_collinear"][0] == 6
    assert d["convex_hull_area"][0] == pytest.approx(0.0, abs=1e-5)
    assert d["mst_length"][0] == pytest.approx(5.0, abs=1e-5)
    assert d["lz_complexity_norm"][0] < d["lz_complexity_norm"][3]
    assert int(d["bitmask_u64"][0]).bit_count() == 6

    # Row 1: [3,5,7,12,20,31]
    assert d["max_ap_len_d2"][1] == 3
    assert d["birthday_count_1_31"][1] == 6

    # Row 2: [5,10,15,20,31,42]
    assert d["max_ap_len_any_d"][2] >= 4
    assert d["mult5_count"][2] == 4


def test_qa_contract_gate_catches_domain_breach() -> None:
    spec = load_game_spec("configs/games/kr_lotto645.yaml")
    bad_draw = DrawRecord(
        game_id=spec.game_id,
        draw_seq=1,
        official_draw_id="1",
        draw_date=date(2002, 12, 7),
        main_nums_sorted=(1, 2, 3, 4, 5, 46),  # 46 > 45!
        secondary_num=10,
    )
    rep = evaluate_contract_gates(spec, [bad_draw], [])
    g3 = next(g for g in rep["gates"] if g["gate"] == "G3")
    assert g3["passed"] is False
    assert g3["error_count"] == 1
