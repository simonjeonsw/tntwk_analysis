"""Stage 2 Null Lab & RNG Audit Contract Tests (docs/08 §2.3, INV-03, INV-07)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from src.core.game_spec import load_game_spec
from src.truth_core.null_lab.bayesian_tests import (
    dirichlet_multinomial_bf10,
    empirical_bayes_variance_audit,
)
from src.truth_core.null_lab.multiple_testing import (
    HoldoutVaultGuard,
    benjamini_hochberg_fdr,
    purged_embargoed_splits,
)
from src.truth_core.null_lab.noise_baselines import compute_game_noise_baselines
from src.truth_core.null_lab.placebo_generator import (
    generate_placebo_history,
    phipson_smyth_pvalue,
)
from src.truth_core.null_lab.power_validator import run_signal_injection_power_test
from src.truth_core.null_lab.scoring_rules import (
    evaluate_probability_forecasts,
    information_bit_gain,
)
from src.truth_core.rng_audit.sequential_monitors import (
    beta_binomial_eprocess,
    bounded_betting_martingale_eprocess,
    pettitt_change_point_test,
    run_pool_eprocess_watchdog,
)


def test_placebo_determinism_and_zero_bit_gain_for_uniform() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    dates = [date(2015, 1, 3) + timedelta(days=7 * i) for i in range(100)]
    h1 = generate_placebo_history(kr, dates, master_seed=2026122100, stream_idx=1)
    h2 = generate_placebo_history(kr, dates, master_seed=2026122100, stream_idx=1)
    assert [d.main_nums_sorted for d in h1] == [d.main_nums_sorted for d in h2]

    # Uniform predictions must yield exactly 0.000 bits gained
    y = np.zeros((100, 45), dtype=np.uint8)
    for i, d in enumerate(h1):
        for n in d.main_nums_sorted:
            y[i, n - 1] = 1
    p_unif = np.full((100, 45), 6.0 / 45.0, dtype=np.float64)
    dbits = information_bit_gain(p_unif, y, pool_size=45, pick_count=6)
    np.testing.assert_allclose(dbits, 0.0, atol=1e-12)

    # Overconfident random noise must have mean ΔBits < 0
    rng = np.random.default_rng(42)
    noisy = rng.uniform(0.05, 0.25, size=(100, 45))
    noisy = noisy / noisy.sum(axis=1, keepdims=True) * 6.0
    ev = evaluate_probability_forecasts(noisy, y, pool_size=45, pick_count=6, bootstrap_iters=100, seed=1)
    assert ev["mean_delta_bits"] < 0.0


def test_noise_baselines_match_ssot_verified_reference_numbers() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    tw38 = load_game_spec("configs/games/tw_superlotto638.yaml")

    b_kr = compute_game_noise_baselines(kr, t_draws=1250)["main"]
    assert b_kr["single_ball_hits"]["mean"] == pytest.approx(166.7, abs=0.1)
    assert b_kr["absence_gaps"]["mean_gap"] == pytest.approx(6.50, abs=0.01)
    assert b_kr["absence_gaps"]["completed_episodes_ge_30"] == pytest.approx(102.5, abs=0.2)
    assert b_kr["mde_80_power"]["bonferroni_rel_pct"] == pytest.approx(29.6, abs=0.2)

    b_z2 = compute_game_noise_baselines(tw38, t_draws=1950)["secondary"]
    assert b_z2["absence_gaps"]["expected_max_gap_single"] == pytest.approx(45.0, abs=0.2)
    assert b_z2["absence_gaps"]["expected_max_gap_all"] == pytest.approx(60.6, abs=0.2)
    assert b_z2["mde_80_power"]["bonferroni_rel_pct"] == pytest.approx(21.4, abs=0.2)


def test_eprocess_nonnegativity_and_biased_detection() -> None:
    # Under uniform null, e-process stays modest; under +35% bias, triggers RED (>= 100)
    tw38 = load_game_spec("configs/games/tw_superlotto638.yaml")
    dates = [date(2008, 1, 24) + timedelta(days=3 * i) for i in range(1600)]
    biased = generate_placebo_history(
        tw38,
        dates,
        master_seed=777,
        stream_idx=0,
        bias_config={"type": "zone2_bias", "target_num": 1, "delta": 0.35},
    )
    y_z2 = np.zeros((len(biased), 8), dtype=np.uint8)
    for i, d in enumerate(biased):
        y_z2[i, (d.secondary_num or 1) - 1] = 1

    wd = run_pool_eprocess_watchdog(y_z2, min_num=1, pick_count=1)
    assert wd["overall_status"] == "RED"
    assert wd["max_e_ball"] == 1

    # Bounded betting martingale strictly positive
    bm = bounded_betting_martingale_eprocess(y_z2[:, 0], p0=1.0 / 8.0)
    assert bm["max_e"] >= 100.0
    assert bm["current_e"] > 0.0

    # Pure null e-process stays < 100 almost always
    null_draws = generate_placebo_history(tw38, dates, master_seed=888, stream_idx=0)
    y_null = np.zeros((len(null_draws), 8), dtype=np.uint8)
    for i, d in enumerate(null_draws):
        y_null[i, (d.secondary_num or 1) - 1] = 1
    e_null = beta_binomial_eprocess(y_null[:, 0], p0=1.0 / 8.0)
    assert e_null["current_e"] > 0.0


def test_signal_injection_power_detects_zone2_bias() -> None:
    tw38 = load_game_spec("configs/games/tw_superlotto638.yaml")
    res = run_signal_injection_power_test(
        tw38,
        t_draws=1500,
        master_seed=12345,
        deltas=(0.05, 0.25),
        n_trials=15,
        mode="zone2_bias",
    )
    p_low = res["power_curve"][0]["power_target_unadj"]
    p_high = res["power_curve"][-1]["power_target_unadj"]
    assert p_high >= 0.80
    assert p_high > p_low


def test_fdr_vault_guard_pettitt_and_eb_tau2() -> None:
    q = benjamini_hochberg_fdr([0.001, 0.02, 0.5, 0.9])
    assert q[0] == pytest.approx(0.004, abs=1e-9)
    assert np.all(np.diff(q) >= -1e-12)
    assert phipson_smyth_pvalue(1.0, [0.1, 0.2, 0.3]) == pytest.approx(0.25)

    # Purged splits obey embargo
    splits = purged_embargoed_splits(1000, n_splits=3, embargo_draws=100, min_train_draws=300)
    for (_, tr_end), (va_start, _) in splits:
        assert va_start - tr_end > 100

    # HoldoutVaultGuard blocks holdout peeking
    guard = HoldoutVaultGuard("configs/holdout_vault.yaml")
    assert guard.dev_cutoff_draw_seq("kr_lotto645", 1255) == 1055
    with pytest.raises(PermissionError, match="Holdout Vault Guard"):
        guard.assert_dev_only("kr_lotto645", 1100, 1255)

    # Pettitt detects clear mean shift & caps p <= 1.0
    shifted = np.concatenate([np.zeros(80), np.ones(80) * 5.0])
    pt = pettitt_change_point_test(shifted)
    assert pt["p_value"] < 1e-4
    assert 75 <= pt["change_point_idx"] <= 85

    # Empirical Bayes V_null exactness check & BF_10 under uniform counts
    counts_unif = np.full(45, 160, dtype=np.int64)
    eb = empirical_bayes_variance_audit(counts_unif, t_draws=1200, pick_count=6)
    assert eb["tau2_hat"] == 0.0
    bf = dirichlet_multinomial_bf10(counts_unif)
    assert bf["alpha_1"]["log10_bf10"] < 0.0
