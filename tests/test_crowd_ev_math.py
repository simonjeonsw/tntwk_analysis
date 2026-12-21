"""Stage 2 Crowd-EV & Deconvolution Math Verification Tests (docs/08 §2.4)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest
from scipy.stats import pearsonr

from src.core.canonical_models import DrawRecord, PrizeTierRecord
from src.core.game_spec import load_game_spec
from src.core.historical_view import HistoricalView
from src.truth_core.crowd_ev.auto_manual_elasticity import estimate_3class_latent_shares
from src.truth_core.crowd_ev.popularity_deconv import fit_tier_deconvolution
from src.truth_core.crowd_ev.split_payout_ev import (
    compute_ticket_ev_summary,
    exact_tier_probability,
    expected_share_poisson,
    jackpot_lift_ratio,
)


def test_expected_share_poisson_matches_monte_carlo_and_limit() -> None:
    assert expected_share_poisson(0.0) == pytest.approx(1.0, abs=1e-12)
    assert expected_share_poisson(1e-9) == pytest.approx(1.0, abs=1e-8)

    rng = np.random.default_rng(2026)
    for lam in (0.5, 3.0, 13.5):
        k_samples = rng.poisson(lam, size=300_000)
        mc_mean = float(np.mean(1.0 / (1.0 + k_samples)))
        exact = float(expected_share_poisson(lam))
        assert abs(mc_mean - exact) < 2e-3

    # Lower crowd multiplier strictly raises jackpot lift
    assert float(jackpot_lift_ratio(3.38, 13.5)) > 3.0


def test_exact_tier_probabilities_kr_and_tw() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    p5 = exact_tier_probability(kr, "3+0")
    p4 = exact_tier_probability(kr, "4+0")
    p3 = exact_tier_probability(kr, "5+0")
    p2 = exact_tier_probability(kr, "5+1")
    p1 = exact_tier_probability(kr, "6+0")
    assert p5 == pytest.approx(0.022440596, rel=1e-6)
    assert p4 == pytest.approx(0.001364631, rel=1e-6)
    assert p3 == pytest.approx(228 / 8_145_060, rel=1e-6)
    assert p2 == pytest.approx(6 / 8_145_060, rel=1e-6)
    assert p1 == pytest.approx(1 / 8_145_060, rel=1e-6)

    # Fixed tiers must NOT be diluted; EV summary honest reporting
    ev_low = compute_ticket_ev_summary(
        kr,
        crowd_multiplier=0.30,
        ticket_count_est=100_000_000,
        tier_pools_local={1: 25_000_000_000, 2: 4_000_000_000, 3: 4_000_000_000},
        unit_price=1000.0,
    )
    assert ev_low["relative_ev_lift_pct"] > 50.0
    assert ev_low["absolute_ev_ratio_to_price"] > 0.50


def test_synthetic_deconvolution_recovers_true_gamma_gt_090() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    rng = np.random.default_rng(101)
    true_gamma = rng.normal(0.0, 0.08, size=45)
    true_gamma -= true_gamma.mean()

    p0_5 = exact_tier_probability(kr, "3+0")
    n_draws = 500
    draws: list[DrawRecord] = []
    tiers: list[PrizeTierRecord] = []
    for seq in range(1, n_draws + 1):
        nums = tuple(sorted(int(x) for x in rng.choice(np.arange(1, 46), size=6, replace=False)))
        sales_t = 100_000_000.0
        log_excess = float(np.sum([true_gamma[n - 1] for n in nums])) + float(rng.normal(0.0, 0.005))
        w5 = max(1, int(round(sales_t * p0_5 * math.exp(log_excess))))
        draws.append(
            DrawRecord(
                game_id=kr.game_id,
                draw_seq=seq,
                official_draw_id=str(seq),
                draw_date=date(2010, 1, 2) + timedelta(days=7 * seq),
                main_nums_sorted=nums,
                secondary_num=next(x for x in range(1, 46) if x not in nums),
                ticket_count_est=sales_t,
            )
        )
        tiers.append(
            PrizeTierRecord(
                game_id=kr.game_id,
                draw_seq=seq,
                tier_rank=5,
                tier_label="5등",
                match_rule_code="3+0",
                winner_count=w5,
                prize_per_winner_local=5000.0,
                is_fixed_prize=True,
            )
        )

    view = HistoricalView(kr, draws, cutoff_draw_seq=n_draws + 1, prize_tiers=tiers)
    res = fit_tier_deconvolution(
        view, kr, tier_rank=5, l2_lambda=0.5, recency_kappa=0.0, include_controls=False
    )
    assert res["status"] == "OK"
    assert abs(res["gamma_sum_check"]) < 1e-8
    est = np.array([res["gamma_by_number"][n] for n in range(1, 46)])
    r_val, _ = pearsonr(est, true_gamma)
    assert r_val > 0.95


def test_3class_bayes_manual_share_recovery() -> None:
    rng = np.random.default_rng(2026)
    true_shares = np.array([0.60, 0.05, 0.35])  # auto, semi, manual
    n_draws = 800
    m_manual = np.exp(rng.normal(0.0, 0.6, size=n_draws))
    m_semi = 1.0 + 0.5 * (m_manual - 1.0)

    a_w, s_w, m_w = [], [], []
    for i in range(n_draws):
        weights = np.array([true_shares[0] * 1.0, true_shares[1] * m_semi[i], true_shares[2] * m_manual[i]])
        probs = weights / weights.sum()
        cnts = rng.multinomial(20, probs)
        a_w.append(cnts[0])
        s_w.append(cnts[1])
        m_w.append(cnts[2])

    res = estimate_3class_latent_shares(
        np.array(a_w), np.array(s_w), np.array(m_w), m_manual, rho_semi=0.5
    )
    assert res["status"] == "OK"
    est = res["bayes_corrected_population_shares"]
    assert abs(est["manual"] - 0.35) < 0.025
    assert abs(est["auto"] - 0.60) < 0.025
    assert abs(est["semi_auto"] - 0.05) < 0.015
