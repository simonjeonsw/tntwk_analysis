"""Stage 0 Kernel & Invariant Contract Tests (INV-01, INV-02, INV-05, INV-07)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from src.core.canonical_models import DrawRecord, PrizeTierRecord, StatusFlag, ZoneType
from src.core.game_spec import GameSpec, load_all_game_specs
from src.core.historical_view import HistoricalView
from src.core.parallel_runner import ParallelRunner
from src.core.registry import PluginRegistry
from src.core.rng_seed import derive_seed_u32, derive_seed_u64, make_rng, tie_break_key
from src.core.storage import StorageManager


def _sample_kr_spec() -> GameSpec:
    return GameSpec.model_validate(
        {
            "game_id": "kr_lotto645",
            "display_name": "Korea Lotto 6/45",
            "country_code": "KR",
            "currency": "KRW",
            "unit_price_schedule": [
                {"start_draw_seq": 1, "end_draw_seq": 87, "unit_price": 2000},
                {"start_draw_seq": 88, "end_draw_seq": None, "unit_price": 1000},
            ],
            "theoretical_payout_ratio": 0.50,
            "pools": {
                "main": {"min_num": 1, "max_num": 45, "pick_count": 6, "with_replacement": False},
                "secondary": {
                    "enabled": True,
                    "mode": "same_pool_bonus",
                    "min_num": 1,
                    "max_num": 45,
                    "pick_count": 1,
                },
            },
            "total_combinations": 8145060,
            "capabilities": {
                "has_draw_order": False,
                "has_multi_tier_winners": True,
                "has_auto_manual_split": True,
                "has_equipment_metadata": False,
                "has_special_promo_events": False,
            },
            "visual_and_spatial": {
                "official_slip_grids": {"main": {"rows": 7, "cols": 7, "fill_order": "row_major"}},
                "section_bins": [[1, 10], [11, 20], [21, 30], [31, 40], [41, 45]],
            },
        }
    )


def _sample_draws(spec: GameSpec, n: int = 10) -> list[DrawRecord]:
    rows = []
    for i in range(1, n + 1):
        nums = tuple(sorted(((i + j * 3) % 45) + 1 for j in range(6)))
        # Ensure 6 distinct numbers
        seen = set(nums)
        cur = 1
        while len(seen) < 6:
            seen.add(cur)
            cur += 1
        nums = tuple(sorted(seen))
        bonus = next(x for x in range(1, 46) if x not in seen)
        rows.append(
            DrawRecord(
                game_id=spec.game_id,
                draw_seq=i,
                official_draw_id=str(i),
                draw_date=date(2020, 1, i),
                era_regime="TEST",
                main_nums_sorted=nums,
                secondary_num=bonus,
                is_special_event=(i == 5),
                ticket_unit_price=spec.unit_price_for_draw(i),
            )
        )
    return rows


def test_rng_seed_determinism_and_guard() -> None:
    s1 = derive_seed_u64(2026122100, "kr_lotto645", "placebo", 1)
    s2 = derive_seed_u64(2026122100, "kr_lotto645", "placebo", 1)
    s3 = derive_seed_u64(2026122100, "kr_lotto645", "placebo", 2)
    assert s1 == s2
    assert s1 != s3
    assert derive_seed_u32(42, "a") == derive_seed_u32(42, "a")
    assert tie_break_key(42, 100, 7) != tie_break_key(42, 100, 8)

    r1 = make_rng(999, "test").random(5)
    r2 = make_rng(999, "test").random(5)
    np.testing.assert_array_equal(r1, r2)

    with pytest.raises(ValueError, match="INV-07"):
        derive_seed_u64(None, "x")  # type: ignore[arg-type]


def test_game_spec_validation_and_unit_price() -> None:
    spec = _sample_kr_spec()
    assert spec.main_combinations == 8145060
    assert spec.secondary_combinations == 1
    assert spec.unit_price_for_draw(1) == 2000
    assert spec.unit_price_for_draw(87) == 2000
    assert spec.unit_price_for_draw(88) == 1000
    assert spec.has_capability("secondary_same_pool_bonus") is True
    assert spec.has_capability("secondary_independent_pool") is False

    bad = spec.model_dump()
    bad["total_combinations"] = 9999999
    with pytest.raises(ValueError, match="does not match exact mathematical cardinality"):
        GameSpec.model_validate(bad)


def test_historical_view_zero_lookahead_and_immutability() -> None:
    spec = _sample_kr_spec()
    draws = _sample_draws(spec, n=10)
    view = HistoricalView(spec, draws, cutoff_draw_seq=7)

    # Draw 5 was marked is_special_event=True -> excluded by default
    assert [d.draw_seq for d in view.draws] == [1, 2, 3, 4, 6]
    assert view.latest_draw_seq == 6

    # Future access strictly forbidden
    with pytest.raises(PermissionError, match="INV-02"):
        view.get_draw(7)
    with pytest.raises(PermissionError, match="INV-02"):
        view.get_draw(9)
    with pytest.raises(PermissionError, match="INV-02"):
        view.slice_draws(1, 7)
    with pytest.raises(PermissionError, match="INV-02"):
        view.as_of(8)

    # Narrowing backwards works
    earlier = view.as_of(4)
    assert [d.draw_seq for d in earlier.draws] == [1, 2, 3]

    # Binary matrix is read-only & exact
    mat = view.to_binary_matrix(ZoneType.MAIN)
    assert mat.shape == (5, 45)
    assert np.all(mat.sum(axis=1) == 6)
    with pytest.raises(ValueError):
        mat[0, 0] = 1

    # Bitmasks popcount == 6
    masks = view.to_bitmasks()
    for m in masks:
        assert int(m).bit_count() == 6


def test_plugin_registry_autodiscovers_custom_template() -> None:
    reg = PluginRegistry()
    discovered = reg.discover()
    assert "custom_template_example_v1" in discovered

    spec = _sample_kr_spec()
    ok, missing = reg.check_capabilities("custom_template_example_v1", spec)
    assert ok is True
    assert missing == []

    plugin = reg.instantiate("custom_template_example_v1")
    draws = _sample_draws(spec, n=10)
    view = HistoricalView(spec, draws, cutoff_draw_seq=8)
    res = plugin.score(view, spec, ZoneType.MAIN, {"window": 5})  # type: ignore[attr-defined]
    assert res.status == StatusFlag.OK
    assert len(res.raw_scores) == 45
    assert pytest.approx(sum(res.prob_vector.values()), abs=1e-9) == 6.0


def test_storage_duckdb_and_parquet_roundtrip(tmp_path: Path) -> None:
    spec = _sample_kr_spec()
    draws = _sample_draws(spec, n=4)
    sm = StorageManager(db_path=tmp_path / "test.db", data_root=tmp_path)
    assert sm.upsert_draws(draws) == 4
    loaded = sm.load_draws(spec.game_id, include_special_events=True)
    assert len(loaded) == 4
    assert loaded[0].main_nums_sorted == draws[0].main_nums_sorted

    tiers = [
        PrizeTierRecord(
            game_id=spec.game_id,
            draw_seq=1,
            tier_rank=1,
            tier_label="1등",
            match_rule_code="6+0",
            winner_count=3,
            prize_per_winner_local=1_000_000_000.0,
            total_tier_payout_local=3_000_000_000.0,
            is_fixed_prize=False,
        )
    ]
    assert sm.upsert_prize_tiers(tiers) == 1
    loaded_tiers = sm.load_prize_tiers(spec.game_id)
    assert len(loaded_tiers) == 1
    assert loaded_tiers[0].winner_count == 3

    pq_path = tmp_path / "sample.parquet"
    tbl = pa.table({"a": [1, 2, 3], "b": [10, 20, 30]})
    sm.write_parquet(tbl, pq_path)
    batches = list(sm.read_parquet_batches(pq_path, batch_size=2))
    assert sum(b.num_rows for b in batches) == 3


def _square_with_seed(x: int, seed: int) -> tuple[int, int]:
    return (x * x, seed)


def test_parallel_runner_determinism() -> None:
    items = [(f"t{i}", i) for i in range(4)]
    r_seq = ParallelRunner(max_workers=1, backend="sequential").map_seeded(
        _square_with_seed, items, master_seed=12345, scope="unit"
    )
    r_thr = ParallelRunner(max_workers=2, backend="thread").map_seeded(
        _square_with_seed, items, master_seed=12345, scope="unit"
    )
    assert r_seq == r_thr


def test_all_config_game_specs_load_and_validate() -> None:
    config_dir = Path("configs/games")
    yaml_files = list(config_dir.glob("*.yaml"))
    if not yaml_files:
        pytest.skip("GameSpec YAMLs not yet generated")
    specs = load_all_game_specs(config_dir)
    assert set(specs.keys()) == {"kr_lotto645", "tw_biglotto649", "tw_superlotto638"}
    assert specs["kr_lotto645"].total_combinations == 8_145_060
    assert specs["tw_biglotto649"].total_combinations == 13_983_816
    assert specs["tw_superlotto638"].total_combinations == 22_085_448
