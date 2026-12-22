"""Stage 4 Generator, Covering Wheel, Commit-Reveal Ledger & 4-Bot ROI Contract Tests (docs/08 §2.4-2.5)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from src.backtest.counterfactual_roi import run_counterfactual_4bot_roi
from src.core.canonical_models import DrawRecord, PrizeTierRecord, Ticket
from src.core.game_spec import load_game_spec
from src.generator.commit_ledger import CommitRevealLedger
from src.generator.importance_sampler import (
    efraimidis_spirakis_log_keys,
    gumbel_top_k_keys,
)
from src.generator.portfolio_optimizer import (
    build_covering_wheel,
    schoenheim_lower_bound,
)


def test_gumbel_topk_matches_efraimidis_spirakis_exact_full_ranking() -> None:
    rng = np.random.default_rng(2026)
    probs = rng.dirichlet(np.ones(500))
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=500)

    es_keys = efraimidis_spirakis_log_keys(probs, u)
    gb_keys = gumbel_top_k_keys(np.log(probs), u)

    np.testing.assert_array_equal(np.argsort(-es_keys), np.argsort(-gb_keys))


def test_schoenheim_bounds_and_exact_100pct_wheel_certificate() -> None:
    # Verified bounds in docs/07 §2.2
    assert schoenheim_lower_bound(7, 4, 3) == 11
    assert schoenheim_lower_bound(12, 6, 3) == 14
    assert schoenheim_lower_bound(10, 6, 4) == 19
    assert schoenheim_lower_bound(12, 6, 4) == 36

    # L(7, 4, 3) = 11 -> check 100% coverage at B=12 (and verify VARIANCE_SHAPING_ONLY tag)
    cert = build_covering_wheel(
        candidate_numbers=[1, 2, 3, 4, 5, 6, 7],
        k=4,
        t_guarantee=3,
        m_if=3,
        budget_tickets=12,
        seed=42,
        sa_iters=500,
    )
    assert cert["schoenheim_lower_bound"] == 11
    assert cert["exact_100pct_guarantee"] is True
    assert cert["coverage_pct"] == pytest.approx(100.0)
    assert cert["justification_tag"] == "VARIANCE_SHAPING_ONLY"
    assert "VARIANCE_SHAPING_ONLY" in cert["certificate_text"]

    # Budget below Schönheim bound triggers impossible warning
    cert_low = build_covering_wheel(
        candidate_numbers=[1, 2, 3, 4, 5, 6, 7],
        k=4,
        t_guarantee=3,
        budget_tickets=5,
        seed=42,
        sa_iters=50,
    )
    assert cert_low["budget_below_lower_bound_warn"] is True
    assert cert_low["exact_100pct_guarantee"] is False


def test_commit_reveal_ledger_integrity_tamper_detection_and_fixed_tier_protection(
    tmp_path: Path,
) -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    ledger_file = tmp_path / "commit_ledger.jsonl"
    ledger = CommitRevealLedger(ledger_file)

    now_utc = datetime(2026, 12, 26, 8, 0, 0, tzinfo=timezone.utc)
    cutoff_utc = datetime(2026, 12, 26, 11, 0, 0, tzinfo=timezone.utc)
    tickets = [
        Ticket(ticket_idx=1, main=(1, 2, 3, 10, 20, 30)),  # will match 3 -> 5th tier fixed 5,000 KRW
        Ticket(ticket_idx=2, main=(1, 2, 3, 4, 5, 6)),     # will match 6 -> 1st tier pari-mutuel
    ]
    c_entry, _ = ledger.append_commit(
        game_id="kr_lotto645",
        target_official_draw_id="1256",
        mode_id="MODE_C",
        tickets=tickets,
        draw_cutoff_utc=cutoff_utc,
        master_random_seed=123,
        experiment_config_sha256="abc123",
        commit_timestamp_utc=now_utc,
    )
    v1 = ledger.verify_ledger()
    assert v1["valid"] is True
    assert v1["entry_count"] == 1

    # Blind SALTED_HASH commit + reveal check
    c_blind, salt = ledger.append_commit(
        game_id="kr_lotto645",
        target_official_draw_id="1256",
        mode_id="MODE_B",
        tickets=[tickets[0]],
        draw_cutoff_utc=cutoff_utc,
        master_random_seed=456,
        experiment_config_sha256="def456",
        privacy_mode="SALTED_HASH",
        commit_timestamp_utc=now_utc,
    )
    assert c_blind["tickets"] is None
    assert salt is not None

    # Reveal & score against actual draw: verify fixed 5th tier = 5,000 (NOT divided) and 1st tier divided by (W+1)
    actual = DrawRecord(
        game_id="kr_lotto645",
        draw_seq=1256,
        official_draw_id="1256",
        draw_date=date(2026, 12, 26),
        main_nums_sorted=(1, 2, 3, 4, 5, 6),
        secondary_num=7,
    )
    tiers = [
        PrizeTierRecord(
            game_id="kr_lotto645",
            draw_seq=1256,
            tier_rank=1,
            tier_label="1등",
            match_rule_code="6+0",
            winner_count=3,
            total_tier_payout_local=4_000_000_000.0,
            is_fixed_prize=False,
        ),
        PrizeTierRecord(
            game_id="kr_lotto645",
            draw_seq=1256,
            tier_rank=5,
            tier_label="5등",
            match_rule_code="3+0",
            winner_count=2_000_000,
            prize_per_winner_local=5000.0,
            is_fixed_prize=True,
        ),
    ]
    rev = ledger.reveal_and_score_commit(c_entry["entry_id"], actual, kr, prize_tiers=tiers)
    assert rev["ticket_results"][0]["payout_local"] == pytest.approx(5000.0)
    assert rev["ticket_results"][1]["payout_local"] == pytest.approx(4_000_000_000.0 / 4.0)
    assert ledger.verify_ledger()["valid"] is True

    # Blind reveal verifies salted hash
    rev_b = ledger.reveal_and_score_commit(
        c_blind["entry_id"],
        actual,
        kr,
        prize_tiers=tiers,
        blind_tickets=[tickets[0].model_dump()],
        blind_salt=salt,
    )
    assert rev_b["ticket_results"][0]["payout_local"] == pytest.approx(5000.0)

    # Tamper 1 digit in ticket 1 -> verify_ledger MUST FAIL immediately!
    lines = ledger_file.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["tickets"][0]["main"][0] = 9
    lines[0] = json.dumps(tampered, ensure_ascii=False)
    ledger_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    v_bad = ledger.verify_ledger()
    assert v_bad["valid"] is False
    assert any("TAMPERED" in err for err in v_bad["errors"])


def test_counterfactual_4bot_roi_anticrowd_beats_crowd_mimic() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    draws = [
        DrawRecord(
            game_id="kr_lotto645",
            draw_seq=i + 1,
            official_draw_id=str(i + 1),
            draw_date=date(2024, 1, 6) + timedelta(days=7 * i),
            main_nums_sorted=(3, 11, 19, 27, 35, 42),
            secondary_num=45,
            ticket_unit_price=1000.0,
            ticket_count_est=100_000_000.0,
        )
        for i in range(15)
    ]
    # Supply empirical deconvolved gamma (popular 1..15, unpopular 31..45) to verify empirical Crowd-EV path
    deconv_gamma = {n: (0.04 if n <= 15 else (-0.04 if n >= 31 else 0.0)) for n in range(1, 46)}
    res = run_counterfactual_4bot_roi(
        kr,
        eval_draws=draws,
        prize_tiers_by_seq={},
        budget_tickets_per_draw=3,
        deconv_gamma=deconv_gamma,
        master_seed=42,
        semi_synthetic_draws=20_000,
    )
    ss = res["semi_synthetic_100k_bootstrap"]
    assert ss["BOT_ANTICROWD_EV"]["expected_return_per_unit"] > ss["BOT_UNIFORM_RANDOM"]["expected_return_per_unit"]
    assert ss["BOT_UNIFORM_RANDOM"]["expected_return_per_unit"] > ss["BOT_CROWD_MIMIC"]["expected_return_per_unit"]
