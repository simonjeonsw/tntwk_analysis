"""v1.2 Hardening Regression Tests covering BUG-01..08 and Audit P0/P1/P2 Fixes."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from scripts.build_bundle import build_bundle, build_tree_from_files
from src.backtest.counterfactual_roi import run_counterfactual_4bot_roi
from src.core.canonical_models import (
    DrawRecord,
    ExperimentManifest,
    PrizeTierRecord,
    StatusFlag,
    Ticket,
)
from src.core.game_spec import load_game_spec
from src.core.historical_view import HistoricalView
from src.core.parallel_runner import ParallelRunner
from src.core.storage import StorageManager
from src.generator.commit_ledger import CommitRevealLedger
from src.generator.portfolio_optimizer import build_covering_wheel, build_wheel_portfolio
from src.modes.cli import app as cli_app
from src.modes.mode_a_anticrowd import ModeAAntiCrowdEV
from src.qa.contract_gate import evaluate_contract_gates
from src.truth_core.crowd_ev.poisson_crowd_model import (
    compute_oot_deconv_gamma_series,
    evaluate_empirical_crowd_log_mult,
)
from src.truth_core.crowd_ev.popularity_deconv import out_of_time_deconvolution_validation
from src.truth_core.crowd_ev.split_payout_ev import exact_tier_probability
from src.truth_core.null_lab.placebo_generator import (
    exact_without_replacement_marginal_p,
    generate_placebo_history,
    solve_weight_for_target_marginal_lift,
)
from src.truth_core.null_lab.power_validator import run_signal_injection_power_test
from src.truth_core.rng_audit.nist_battery import run_nist_rng_battery
from src.truth_core.rng_audit.sequential_monitors import run_pool_eprocess_watchdog


# ---------------------------------------------------------------------------
# BUG-01, P1-07, P1-08: Exact next draw IDs, real UTC cutoffs & fail-closed ledger
# ---------------------------------------------------------------------------

def test_exact_next_draw_id_and_real_utc_cutoffs() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    nid, ndt, cutoff = kr.next_draw_schedule("1255", date(2026, 12, 19))
    assert nid == "1256"
    assert ndt == date(2026, 12, 26)
    # Saturday 20:00 KST (UTC+9) == 11:00 UTC
    assert cutoff == datetime(2026, 12, 26, 11, 0, tzinfo=timezone.utc)

    tw649 = load_game_spec("configs/games/tw_biglotto649.yaml")
    nid_tw, ndt_tw, cutoff_tw = tw649.next_draw_schedule("115115", date(2026, 12, 18))
    assert nid_tw == "115116"
    assert ndt_tw == date(2026, 12, 22)  # Friday -> Tuesday
    assert cutoff_tw == datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)  # 20:00 CST (UTC+8)

    # Year rollover resets ROC period to YYY001!
    nid_roll, ndt_roll, _ = tw649.next_draw_schedule("115118", date(2026, 12, 29))
    assert ndt_roll == date(2027, 1, 1)
    assert nid_roll == "116001"


def test_ledger_fail_closed_post_draw_duplicate_mismatch_and_blind_persistence(
    tmp_path: Path,
) -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    ledger = CommitRevealLedger(tmp_path / "ledger.jsonl")
    cutoff = datetime(2026, 12, 26, 11, 0, tzinfo=timezone.utc)
    tk = [Ticket(ticket_idx=1, main=(1, 2, 3, 10, 20, 30))]

    # 1. Post-draw commit MUST raise ValueError and leave ledger empty (fail-closed)
    with pytest.raises(ValueError, match="Fail-closed pre-draw violation"):
        ledger.append_commit(
            game_id="kr_lotto645",
            target_official_draw_id="1256",
            mode_id="MODE_C",
            tickets=tk,
            draw_cutoff_utc=cutoff,
            master_random_seed=1,
            experiment_config_sha256="cfg",
            commit_timestamp_utc=cutoff + timedelta(minutes=1),
        )
    assert ledger.read_entries() == []

    # 2. Valid blind commit persists salt + real provenance hashes (not HEAD / LOCAL_SNAPSHOT)
    entry, _ = ledger.append_commit(
        game_id="kr_lotto645",
        target_official_draw_id="1256",
        target_draw_date_est="2026-12-26",
        mode_id="MODE_C",
        tickets=tk,
        draw_cutoff_utc=cutoff,
        master_random_seed=1,
        experiment_config_sha256="cfg",
        privacy_mode="SALTED_HASH",
        commit_timestamp_utc=cutoff - timedelta(hours=2),
    )
    assert entry["git_commit_sha"] != "HEAD"
    assert entry["data_snapshot_sha256"] != "LOCAL_SNAPSHOT"
    assert len(entry["env_hash"]) == 64

    # 3. Wrong official_draw_id on reveal MUST raise ValueError
    wrong_draw = DrawRecord(
        game_id="kr_lotto645",
        draw_seq=1257,
        official_draw_id="1257",
        draw_date=date(2027, 1, 2),
        main_nums_sorted=(1, 2, 3, 4, 5, 6),
        secondary_num=7,
    )
    with pytest.raises(ValueError, match="Draw ID mismatch"):
        ledger.reveal_and_score_commit(entry["entry_id"], wrong_draw, kr)

    # 4. Exact matching draw auto-loads blind salt & scores cleanly
    good_draw = DrawRecord(
        game_id="kr_lotto645",
        draw_seq=1256,
        official_draw_id="1256",
        draw_date=date(2026, 12, 26),
        main_nums_sorted=(1, 2, 3, 4, 5, 6),
        secondary_num=7,
    )
    rev = ledger.reveal_and_score_commit(entry["entry_id"], good_draw, kr)
    assert rev["actual_official_draw_id"] == "1256"
    assert rev["ticket_results"][0]["payout_local"] == pytest.approx(5000.0)

    # 5. Duplicate reveal MUST raise ValueError
    with pytest.raises(ValueError, match="Duplicate reveal rejected"):
        ledger.reveal_and_score_commit(entry["entry_id"], good_draw, kr)


def test_weekly_cycle_fails_closed_on_tampered_ledger(tmp_path: Path) -> None:
    ledger_path = tmp_path / "tampered.jsonl"
    ledger = CommitRevealLedger(ledger_path)
    cutoff = datetime(2026, 12, 26, 11, 0, tzinfo=timezone.utc)
    ledger.append_commit(
        game_id="kr_lotto645",
        target_official_draw_id="1256",
        mode_id="MODE_C",
        tickets=[Ticket(ticket_idx=1, main=(1, 2, 3, 4, 5, 6))],
        draw_cutoff_utc=cutoff,
        master_random_seed=1,
        experiment_config_sha256="cfg",
        commit_timestamp_utc=cutoff - timedelta(hours=1),
    )
    # Tamper payload
    obj = json.loads(ledger_path.read_text(encoding="utf-8").strip())
    obj["tickets"][0]["main"][0] = 45
    ledger_path.write_text(json.dumps(obj) + "\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["verify-ledger", "--ledger-path", str(ledger_path)],
    )
    assert res.exit_code != 0


# ---------------------------------------------------------------------------
# P0-01 & P1-06: Block Synthetic Taiwan Crowd-EV & Purpose-Split QA Gates
# ---------------------------------------------------------------------------

def test_taiwan_synthetic_ev_blocked_by_default_and_qa_readiness_split(tmp_path: Path) -> None:
    tw649 = load_game_spec("configs/games/tw_biglotto649.yaml")
    draws = [
        DrawRecord(
            game_id="tw_biglotto649",
            draw_seq=i + 1,
            official_draw_id=f"1150{i+1:02d}",
            draw_date=date(2026, 1, 2) + timedelta(days=3 * i),
            era_regime="TW_2014_ONWARD",
            main_nums_sorted=(1, 10, 20, 30, 40, 49),
            main_nums_draw_order=(49, 1, 20, 10, 40, 30),
            secondary_num=7,
        )
        for i in range(15)
    ]

    # Counterfactual ROI must refuse synthetic TW sales by default
    roi_blocked = run_counterfactual_4bot_roi(tw649, draws, {}, allow_synthetic_ev_simulation=False)
    assert roi_blocked["status"] == StatusFlag.CROWD_EV_UNAVAILABLE_DEGRADED_METADATA.value

    # Explicitly allowing synthetic simulation must stamp ILLUSTRATIVE_ONLY
    roi_sim = run_counterfactual_4bot_roi(
        tw649, draws, {}, semi_synthetic_draws=2000, allow_synthetic_ev_simulation=True
    )
    assert roi_sim["status"] == StatusFlag.OK.value
    assert roi_sim["simulation_label"] == "SYNTHETIC_ASSUMPTION_ILLUSTRATIVE_ONLY"

    # MODE_A on TW without empirical sales must return CROWD_EV_UNAVAILABLE_DEGRADED_METADATA
    st = StorageManager(tmp_path / "tw_test.db")
    st.upsert_draws(draws)
    manifest = ExperimentManifest(
        experiment_id="test_tw_mode_a",
        mode_id="MODE_A",
        games=["tw_biglotto649"],
        master_seed=42,
    )
    arts = ModeAAntiCrowdEV().run(manifest, [tw649], st)
    assert len(arts) == 1
    assert arts[0].status == StatusFlag.CROWD_EV_UNAVAILABLE_DEGRADED_METADATA

    # QA contract gate splits data_integrity_pass vs crowd_ev_ready
    qa = evaluate_contract_gates(tw649, draws, prize_tiers=[])
    assert qa["readiness"]["crowd_ev_ready"] is False
    assert qa["readiness"]["draw_order_ready"] is True
    assert qa["readiness"]["equipment_audit_ready"] is False


# ---------------------------------------------------------------------------
# BUG-02, BUG-03 & P1-03: OOT Deconvolution & Empirical Crowd Wiring
# ---------------------------------------------------------------------------

def test_oot_deconvolution_and_empirical_crowd_wiring_no_cultural_inversion() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    rng = np.random.default_rng(2026)
    true_gamma = np.zeros(45, dtype=np.float64)
    # Intentionally make #4 popular (+0.08) and #29 unpopular (-0.08) like real KR data!
    true_gamma[3] = 0.08   # ball 4
    true_gamma[28] = -0.08  # ball 29
    true_gamma -= true_gamma.mean()

    p0_5 = exact_tier_probability(kr, "3+0")
    draws: list[DrawRecord] = []
    tiers: list[PrizeTierRecord] = []
    for seq in range(1, 221):
        nums = tuple(sorted(int(x) for x in rng.choice(np.arange(1, 46), size=6, replace=False)))
        sales_t = 100_000_000.0
        log_ex = float(sum(true_gamma[n - 1] for n in nums)) + float(rng.normal(0.0, 0.004))
        w5 = max(1, int(round(sales_t * p0_5 * math.exp(log_ex))))
        draws.append(
            DrawRecord(
                game_id="kr_lotto645",
                draw_seq=seq,
                official_draw_id=str(seq),
                draw_date=date(2015, 1, 3) + timedelta(days=7 * seq),
                main_nums_sorted=nums,
                secondary_num=next(x for x in range(1, 46) if x not in nums),
                ticket_count_est=sales_t,
            )
        )
        tiers.append(
            PrizeTierRecord(
                game_id="kr_lotto645",
                draw_seq=seq,
                tier_rank=5,
                tier_label="5등",
                match_rule_code="3+0",
                winner_count=w5,
                prize_per_winner_local=5000.0,
                is_fixed_prize=True,
            )
        )

    view = HistoricalView(kr, draws, cutoff_draw_seq=221, prize_tiers=tiers)
    oot = out_of_time_deconvolution_validation(view, kr, tier_ranks=(5,), train_frac=0.75, n_bootstrap=30)
    assert oot["status"] == "OK"
    assert oot["tiers"]["tier_5"]["oot_r2_demeaned"] > 0.70
    assert oot["tiers"]["tier_5"]["bootstrap_se"]["n_bootstrap"] == 30

    # Strict < t expanding window gamma series has zero entries before burn-in
    oot_series = compute_oot_deconv_gamma_series(view, kr, tier_rank=5, refit_step=50, min_burn_in=120)
    assert all(seq > 120 for seq in oot_series.keys())

    # Empirical evaluator MUST rank ticket with popular #4 HIGHER M than ticket with unpopular #29!
    gamma_map = {n + 1: float(true_gamma[n]) for n in range(45)}
    bd = {
        "n1": np.array([4, 29], dtype=np.uint8),
        "n2": np.array([10, 10], dtype=np.uint8),
        "n3": np.array([20, 20], dtype=np.uint8),
        "n4": np.array([32, 32], dtype=np.uint8),
        "n5": np.array([38, 38], dtype=np.uint8),
        "n6": np.array([42, 42], dtype=np.uint8),
        "num_sum": np.array([146, 171], dtype=np.uint16),
        "birthday_count_1_31": np.array([3, 3], dtype=np.uint8),
        "lucky_count": np.array([0, 0], dtype=np.uint8),
        "unlucky_count": np.array([1, 0], dtype=np.uint8),
        "consec_pair_count": np.array([0, 0], dtype=np.uint8),
        "same_last_digit_max": np.array([1, 1], dtype=np.uint8),
        "slip_max_collinear": np.array([2, 2], dtype=np.uint8),
    }
    log_m = evaluate_empirical_crowd_log_mult(bd, kr, gamma_map, fitted_glm_betas={"sum_deconv_gamma": 2.0})
    assert log_m[0] > log_m[1]  # #4 MUST be more popular than #29 (BUG-03 fixed!)


# ---------------------------------------------------------------------------
# BUG-04: Wheel Portfolio Replacement
# ---------------------------------------------------------------------------

def test_wheel_portfolio_replaces_tickets_with_high_score_candidates() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    # High-scoring candidates are high integers (36..45), NOT 1..10
    high_cands = [36, 37, 38, 39, 40, 41, 42, 43, 44, 45]
    cert = build_covering_wheel(high_cands, k=6, t_guarantee=3, m_if=3, budget_tickets=6, seed=42)
    port = build_wheel_portfolio(
        wheel_cert=cert,
        game=kr,
        lam_unif=12.0,
        deconv_gamma={n: -0.02 if n >= 36 else 0.01 for n in range(1, 46)},
        seed=42,
    )
    assert len(port.tickets) == len(cert["tickets"])
    assert all(all(x >= 36 for x in tk.main) for tk in port.tickets)
    assert all(tk.relative_jackpot_share_lift_pct is not None for tk in port.tickets)


# ---------------------------------------------------------------------------
# P0-02: Power Validator Exact Marginal Lift, SKIPPED_CAPABILITY & Honest Gate 2
# ---------------------------------------------------------------------------

def test_power_validator_exact_marginal_solver_and_honest_gate2() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    w_sol, p_real = solve_weight_for_target_marginal_lift(45, 6, 0.15)
    assert p_real == pytest.approx((6.0 / 45.0) * 1.15, abs=1e-9)
    assert exact_without_replacement_marginal_p(45, 6, w_sol) == pytest.approx(p_real, abs=1e-12)
    # Without-replacement weight lift MUST exceed 1.15 due to finite-pool compression
    assert w_sol > 1.15

    # Unsupported mode must explicitly return SKIPPED_CAPABILITY (no silent fallback)
    sk = run_signal_injection_power_test(kr, t_draws=500, master_seed=1, mode="zone2_bias")
    assert sk["status"] == StatusFlag.SKIPPED_CAPABILITY.value

    # KR 6/45 at T=1055 is genuinely underpowered at +15% under Bonferroni control
    pw = run_signal_injection_power_test(
        kr, t_draws=1055, master_seed=2026, deltas=(0.15,), n_trials=200, mode="single_ball"
    )
    assert pw["status"] == "UNDERPOWERED_FOR_15PCT"
    assert pw["target_num"] == 1
    assert len(pw["power_curve"][0]["power_target_bonferroni_ci95"]) == 2


# ---------------------------------------------------------------------------
# P0-03 & BUG-06: Pool-Level Multiplicity Control & No Sticky Alarm
# ---------------------------------------------------------------------------

def test_watchdog_pool_false_alarm_rate_controlled_under_null() -> None:
    rng = np.random.default_rng(20261222)
    n_pools = 200
    t_draws = 300
    n_balls = 45
    pick_k = 6
    false_alarms = 0

    for _ in range(n_pools):
        u = rng.random((t_draws, n_balls))
        idx = np.argpartition(u, pick_k, axis=1)[:, :pick_k]
        y = np.zeros((t_draws, n_balls), dtype=np.uint8)
        y[np.arange(t_draws)[:, None], idx] = 1
        wd = run_pool_eprocess_watchdog(y, min_num=1, pick_count=pick_k)
        if wd["pool_level_alert_status"] != "GREEN":
            false_alarms += 1

    # Under H0 at AMBER >= 10 (alpha=0.10), empirical false-alarm rate must stay <= 0.10
    assert (false_alarms / n_pools) <= 0.10


def test_watchdog_distinguishes_old_historical_spike_from_clean_current_state() -> None:
    rng = np.random.default_rng(999)
    n_balls, pick_k = 45, 6
    # Early 40 draws strongly biased on ball 1, followed by 500 clean uniform draws
    y_early = np.zeros((40, n_balls), dtype=np.uint8)
    for t in range(40):
        rest = rng.choice(np.arange(1, n_balls), size=pick_k - 1, replace=False)
        y_early[t, 0] = 1
        y_early[t, rest] = 1
    u = rng.random((500, n_balls))
    idx = np.argpartition(u, pick_k, axis=1)[:, :pick_k]
    y_late = np.zeros((500, n_balls), dtype=np.uint8)
    y_late[np.arange(500)[:, None], idx] = 1

    y_all = np.vstack([y_early, y_late])
    wd = run_pool_eprocess_watchdog(y_all, min_num=1, pick_count=pick_k, recent_window=200)
    assert wd["historical_pool_alert_status"] in ("AMBER", "RED")
    assert wd["recent_era_pool_mixture_e_current"] < 10.0


# ---------------------------------------------------------------------------
# BUG-05 & P1-05: ApEn Median-Tie Fix & Lottery-Null Calibration
# ---------------------------------------------------------------------------

def test_nist_apen_tie_fix_and_lottery_null_calibration_no_false_zero_p() -> None:
    kr = load_game_spec("configs/games/kr_lotto645.yaml")
    dates = [date(2005, 1, 1) + timedelta(days=7 * i) for i in range(1000)]
    draws = generate_placebo_history(kr, dates, master_seed=4242, stream_idx=0)
    y = np.zeros((len(draws), 45), dtype=np.uint8)
    for i, d in enumerate(draws):
        for n in d.main_nums_sorted:
            y[i, n - 1] = 1
    res = run_nist_rng_battery(kr, draws, y, b_calib=60, master_seed=4242)
    apen = res["approximate_entropy_m2"]
    assert 0.45 <= apen["bit1_frac"] <= 0.55
    assert apen["p_value"] > 0.01
    assert apen["calibrated_lottery_null_p"] is not None
    assert apen["calibrated_lottery_null_p"] > 0.01


# ---------------------------------------------------------------------------
# P2-01 & P2-02: ParallelRunner Determinism & Bundler Tree-Payload 1:1 Parity
# ---------------------------------------------------------------------------

def test_parallel_runner_deterministic_parity_with_sequential() -> None:
    def _work(x: int, seed: int) -> int:
        return int(np.random.default_rng(seed).integers(0, 1_000_000)) + x

    items = [(f"item_{i}", i) for i in range(12)]
    seq_res = ParallelRunner(max_workers=1, backend="sequential").map_seeded(_work, items, master_seed=777)
    thr_res = ParallelRunner(max_workers=4, backend="thread").map_seeded(_work, items, master_seed=777)
    assert seq_res == thr_res


def test_build_bundle_tree_matches_payload_files_exactly(tmp_path: Path) -> None:
    # Create mini synthetic repo
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("print('a')\n", encoding="utf-8")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "secret.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "data" / "reports").mkdir(parents=True)
    (tmp_path / "data" / "reports" / "summary.md").write_text("# hi\n", encoding="utf-8")
    (tmp_path / "data" / "reports" / "big.json").write_text("{}\n", encoding="utf-8")

    out_txt = tmp_path / "data" / "reports" / "TEST_BUNDLE.txt"
    stats = build_bundle(tmp_path, out_txt)
    content = out_txt.read_text(encoding="utf-8")

    # Every FILE: entry matches included_rel_paths exactly
    file_headers = re.findall(r"^FILE: ([^\s]+)", content, flags=re.MULTILINE)
    assert set(file_headers) == {"src/a.py", "data/reports/summary.md"}
    assert "AI SOURCE & AUDIT HANDOFF BUNDLE" in content
    assert "big.json" not in content
    assert "secret.json" not in content
    assert stats["file_count"] == 2
