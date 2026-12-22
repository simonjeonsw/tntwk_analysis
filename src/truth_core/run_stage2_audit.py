"""Stage 2 Core 1 Full Diagnostic Runner across all 3 games (strictly excluding Holdout Vault, v1.2 hardened)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.core.canonical_models import StatusFlag, ZoneType
from src.core.game_spec import GameSpec, load_all_game_specs
from src.core.historical_view import HistoricalView
from src.core.parallel_runner import ParallelRunner
from src.core.storage import StorageManager
from src.truth_core.crowd_ev.auto_manual_elasticity import fit_auto_manual_and_rollover_audit
from src.truth_core.crowd_ev.poisson_crowd_model import fit_tier1_crowd_glm
from src.truth_core.crowd_ev.popularity_deconv import cross_tier_deconvolution_audit
from src.truth_core.null_lab.bayesian_tests import (
    dirichlet_multinomial_bf10,
    empirical_bayes_variance_audit,
)
from src.truth_core.null_lab.multiple_testing import HoldoutVaultGuard
from src.truth_core.null_lab.noise_baselines import compute_game_noise_baselines
from src.truth_core.null_lab.placebo_generator import (
    generate_placebo_history,
    phipson_smyth_pvalue,
)
from src.truth_core.null_lab.power_validator import run_signal_injection_power_test
from src.truth_core.rng_audit.equipment_audit import (
    draw_order_positional_audit,
    equipment_stratified_audit,
    zone2_high_power_audit,
)
from src.truth_core.rng_audit.lag_overlap import (
    lag_hypergeometric_overlap_audit,
    macro_lag_mutual_info_audit,
)
from src.truth_core.rng_audit.nist_battery import run_nist_rng_battery
from src.truth_core.rng_audit.sequential_monitors import (
    pettitt_change_point_test,
    run_pool_eprocess_watchdog,
    tabular_cusum,
)


def _render_stage2_markdown(rep: dict[str, Any]) -> str:
    gid = rep["game_id"]
    nb = rep["noise_baselines"]["main"]
    eb = rep["empirical_bayes_main"]
    bf = rep["bayes_factor_main"]
    wd = rep["watchdog_main"]
    nist = rep["nist_battery"]
    do = rep["draw_order_audit"]
    z2 = rep["zone2_audit"]
    pw = rep["power_test"]
    deconv = rep["crowd_ev_deconvolution"]
    glm = rep["crowd_ev_tier1_glm"]
    am = rep["crowd_ev_auto_manual_rollover"]

    lines = [
        f"# Stage 2 Core 1 Truth & Crowd-EV Report — `{gid}` (v1.2 Hardened)",
        f"**Game:** {rep['display_name']}  ",
        f"**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..{rep['dev_draws_count']}` "
        f"(excluded final `{rep['holdout_locked_draws']}` draws in Locked Holdout Vault)  ",
        f"**Master Seed:** `{rep['master_seed']}` | **Placebo Streams:** `B={rep['placebo_runs']}`",
        "",
        "## 1. Exact Theoretical Noise Baseline Banner (Pure Random Null)",
        "| Metric | Exact Null Value |",
        "| :--- | :--- |",
        f"| Single-Number Total Hits ($\\mu \\pm 2\\sigma$) | `{nb['single_ball_hits']['mean']} ± {2*nb['single_ball_hits']['sd']:.1f}` (`{nb['single_ball_hits']['band_2sd'][0]}–{nb['single_ball_hits']['band_2sd'][1]}`) |",
        f"| Expected False $|z|>2$ Pairs by Chance | `~{nb['pairs']['expected_false_z_gt_2']}` of `{nb['pairs']['count']}` pairs |",
        f"| Mean Gap / E[Max Gap Single] / E[Max Gap All] | `{nb['absence_gaps']['mean_gap']}` / `{nb['absence_gaps']['expected_max_gap_single']}` / `{nb['absence_gaps']['expected_max_gap_all']}` |",
        f"| Completed Gaps $\\ge 30$ (Pooled State Exposures) | `{nb['absence_gaps']['completed_episodes_ge_30']}` (`{nb['absence_gaps']['pooled_state_exposures_ge_30']}`, SE `±{nb['absence_gaps']['se_pooled_ge_30_pp']}%p`) |",
        f"| Single-Ball MDE (80% Power): Unadj / Bonferroni | `±{nb['mde_80_power']['unadjusted_rel_pct']}%` / `±{nb['mde_80_power']['bonferroni_rel_pct']}%` rel. |",
        "",
        "## 2. Bayesian Uniformity, Empirical Bayes $\\hat{\\tau}^2$ & Placebo Audit",
        f"- **Empirical Bayes $\\hat{{\\tau}}^2$:** `{eb['tau2_hat']:.8f}` (observed $S^2={eb['observed_s2']:.6e}$ vs $V_{{\\text{{null}}}}={eb['expected_v_null']:.6e}$, shrinkage=`{eb['shrinkage_factor']}`) -> **`{eb['verdict']}`**",
        f"- **Dirichlet-Multinomial $\\log_{{10}}(\\text{{BF}}_{{10}})$:** "
        + ", ".join(f"`{k}: {v['log10_bf10']} ({v['favors']})`" for k, v in bf.items()),
        f"- **Placebo Max-Ball Chi2 p-value (`B={rep['placebo_runs']}`):** `{rep['placebo_uniformity_p']:.4f}`",
        "",
        "## 3. Multiplicity-Adjusted Sequential Watchdog & Lottery-Null Calibrated NIST Battery",
        f"- **Pool-Level Alert Status (Multiplicity-Adjusted):** **`{wd['pool_level_alert_status']}`** (Historical Pool Status: `{wd['historical_pool_alert_status']}`)",
        f"  - Global Pool Mixture $\\bar{{E}}_T$ (current): `{wd['pool_mixture_e_current']}` | Historical Sup $\\sup \\bar{{E}}_t$: `{wd['pool_mixture_e_historical_sup']}` (at draw `{wd['pool_mixture_e_historical_sup_idx']}`) | Recent-{wd['recent_era_window']} $\\bar{{E}}$: `{wd['recent_era_pool_mixture_e_current']}` (sup `{wd['recent_era_pool_mixture_e_sup']}`)",
        f"  - Bonferroni Max-Ball Thresholds: AMBER `>= {wd['bonferroni_amber_threshold']}`, RED `>= {wd['bonferroni_red_threshold']}` | Current Max Ball: `#{wd['current_max_e_ball']}` (`E={wd['current_max_e_value']}`) | Historical Max Ball: `#{wd['max_e_ball']}` (`E={wd['max_e_value']}`)",
        f"  - Unadjusted Single-Ball Candidates (`E>=10`, NOT pool alerts): current=`{wd['unadjusted_candidate_balls']['current_e_ge_10']}`, hist_sup=`{wd['unadjusted_candidate_balls']['historical_sup_e_10_to_100']}`",
        f"- **Draw-Sum CUSUM Alarm:** `{rep['cusum_draw_sum']['alarm']}` (max $C^+={rep['cusum_draw_sum']['max_c_pos']}$, $C^-={rep['cusum_draw_sum']['max_c_neg']}$)",
        f"- **Draw-Sum Pettitt Change-Point:** `K_T={rep['pettitt_draw_sum']['K_T']}` at draw `{rep['pettitt_draw_sum']['change_point_idx']}` (`p={rep['pettitt_draw_sum']['p_value']}`)",
        f"- **NIST Runs Test:** min FDR-$q$ = `{nist['runs_test']['min_fdr_q']}` (sig={nist['runs_test']['fdr_sig_count_005']})",
        f"- **Serial/Pair Uniformity:** observed $|z|>2$ = `{nist['serial_pair_uniformity']['observed_z_gt_2_count']}` (expected `{nist['serial_pair_uniformity']['expected_z_gt_2_by_chance']}`), min FDR-$q$ = `{nist['serial_pair_uniformity']['min_fdr_q']}`",
        f"- **NIST DFT Spectral (Draw Sum):** below-threshold=`{nist['dft_spectral_draw_sum']['below_threshold_frac']*100:.1f}%` (raw `p={nist['dft_spectral_draw_sum']['p_value']}`, **lottery-null calibrated `p={nist['dft_spectral_draw_sum'].get('calibrated_lottery_null_p')}`**)",
        f"- **ApEn (m=2, tie-unbiased `bit1_frac={nist['approximate_entropy_m2'].get('bit1_frac')}`):** raw `p={nist['approximate_entropy_m2']['p_value']}`, **lottery-null calibrated `p={nist['approximate_entropy_m2'].get('calibrated_lottery_null_p')}`**",
        f"- **Maurer Universal:** raw `p={nist['maurer_universal'].get('p_value')}`, **calibrated `p={nist['maurer_universal'].get('calibrated_lottery_null_p')}`** | **Birthday Spacings:** collisions=`{nist['birthday_spacings']['observed_spacing_collisions']}` (exp `{nist['birthday_spacings']['expected_lambda']}`, `p={nist['birthday_spacings']['p_value_upper']}`)",
        "",
        "## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)",
        f"- **Draw-Order Positional ($N \\times k$):** status=`{do['status']}`"
        + (
            f", draws=`{do['draws_audited']}`, $\\chi^2={do['chi2']}$ (df=`{do['dof']}`, `p={do['p_value']}`), Cramér's $V={do['cramers_v']}$, min cell FDR-$q={do['min_cell_fdr_q']}$"
            if do["status"] == "OK"
            else f" ({do.get('reason')})"
        ),
        f"- **Independent Zone-2 Audit:** status=`{z2['status']}`"
        + (
            f", $\\chi^2={z2['omnibus_chi2']}$ (df=`{z2['omnibus_df']}`, `p={z2['omnibus_p_value']}`), 8×8 Markov `p={z2['markov_8x8_p_value']}`, Pool Watchdog=`{z2['eprocess_watchdog']['pool_level_alert_status']}` (poolMixE={z2['eprocess_watchdog']['pool_mixture_e_current']})"
            if z2["status"] == "OK"
            else f" ({z2.get('reason')})"
        ),
        f"- **Equipment Stratification:** status=`{rep['equipment_audit']['status']}` ({rep['equipment_audit'].get('reason', '')})",
        "",
        "## 5. Signal-Injection Power Test (`MDE_80%`, `n_trials=" + str(pw.get("n_trials")) + "`)",
        f"- Mode=`{pw['mode']}` (target_num=`{pw.get('target_num')}`), Gate 2 Status=**`{pw['status']}`**, Bonferroni Power @+15%=`{pw.get('bonferroni_power_at_15pct')}`, Empirical Unadj MDE80=`{pw.get('empirical_mde_80_unadj')}`, Bonferroni MDE80=`{pw.get('empirical_mde_80_bonferroni')}`",
        "| Realized Marginal Lift $\\delta_p$ | Sampling Weight Ratio | Unadj Power (95% CI) | Bonferroni Power (95% CI) | Omnibus $\\chi^2$ Power |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in pw.get("power_curve", []):
        lines.append(
            f"| `+{row['delta_p_realized']*100:.1f}%` | `{row['sampling_weight_ratio']:.4f}x` | "
            f"`{row['power_target_unadj']*100:.1f}%` `{row['power_target_unadj_ci95']}` | "
            f"`{row['power_target_bonferroni']*100:.1f}%` `{row['power_target_bonferroni_ci95']}` | "
            f"`{row['power_omnibus_chi2']*100:.1f}%` |"
        )

    lines.extend(["", "## 6. Core 1 Crowd-EV, Out-of-Time Deconvolution & Leak-Free NB2 GLM"])
    if deconv.get("status") == "OK":
        t4 = deconv["tier_a"]
        t5 = deconv["tier_b"]
        oot = deconv.get("out_of_time_validation", {})
        oot_t5 = (oot.get("tiers") or {}).get("tier_5", {})
        oot_t4 = (oot.get("tiers") or {}).get("tier_4", {})
        lines.extend(
            [
                f"- **Cross-Tier Internal Consistency (Disjoint Tier 4 vs Tier 5):** Spearman $\\rho = {deconv['cross_tier_internal_consistency_rho']}$ (`p={deconv['cross_tier_spearman_p']:.2e}`)",
                f"- **In-Sample Fit:** Tier 5 Weighted $R^2={t5['weighted_r2']}$ (`n={t5['n_draws_used']}`) | Tier 4 Weighted $R^2={t4['weighted_r2']}$",
                f"- **Out-of-Time Validation (75% Train -> 25% Future Dev, split seq={oot.get('split_draw_seq')}):**",
                f"  - Tier 5 OOT (`n_test={oot_t5.get('test_draws')}`): de-meaned $R^2={oot_t5.get('oot_r2_demeaned')}$ (raw $R^2={oot_t5.get('oot_r2_raw')}$), Pearson $r={oot_t5.get('oot_pearson_r')}$ (`p={oot_t5.get('oot_pearson_p')}`), Spearman $\\rho={oot_t5.get('oot_spearman_rho')}$, Bootstrap median SE(`gamma`)=`{(oot_t5.get('bootstrap_se') or {}).get('median_gamma_se')}`",
                f"  - Tier 4 OOT (`n_test={oot_t4.get('test_draws')}`): de-meaned $R^2={oot_t4.get('oot_r2_demeaned')}$ (raw $R^2={oot_t4.get('oot_r2_raw')}$), Pearson $r={oot_t4.get('oot_pearson_r')}$ (`p={oot_t4.get('oot_pearson_p')}`)",
                "- **Top 5 Most Popular Numbers (Tier 5 $\\hat{\\gamma}_n$, exp mult):** "
                + ", ".join(f"`#{n} ({g:+.4f}, {m:.3f}x)`" for n, g, m in t5["most_popular_top10"][:5]),
                "- **Top 5 Most Unpopular / Anti-Crowd Numbers (Tier 5):** "
                + ", ".join(f"`#{n} ({g:+.4f}, {m:.3f}x)`" for n, g, m in t5["least_popular_bottom10"][:5]),
            ]
        )
    else:
        lines.append(f"- **Deconvolution:** `{deconv.get('status')}` ({deconv.get('reason', '')})")

    if glm.get("status") == "OK":
        cd = glm.get("causal_draw_date_beta") or {}
        lines.extend(
            [
                f"- **Tier-1 Crowd Regression (Leak-Free `{glm.get('oot_deconv_mode')}`):** Family=`{glm['selected_family']}` (`n={glm['n_draws']}`, Cameron-Trivedi $\\alpha={glm['cameron_trivedi_alpha']}$, `p={glm['cameron_trivedi_p']}`), Deviance Pseudo-$R^2$=`{glm['pseudo_r2_deviance']}`",
                f"- **Causal Draw-Date Instrument (`draw_date_match_count`):** $\\hat{{\\beta}}={cd.get('beta')}$ (`p={cd.get('p_value')}`, mult=`{cd.get('mult_per_unit')}x`)",
                f"- **Birthday Count Beta:** `{glm['coefficients'].get('birthday_count')}`",
                f"- **Strictly Out-of-Time Deconvolved Gamma Sum Beta:** `{glm['coefficients'].get('sum_deconv_gamma')}`",
            ]
        )
    else:
        lines.append(f"- **Tier-1 Crowd Regression:** `{glm.get('status')}` ({glm.get('reason', '')})")

    am3 = am.get("auto_manual_3class", {})
    if am3.get("status") == "OK":
        lines.append(
            f"- **3-Class Bayes Population Shares:** `{am3['bayes_corrected_population_shares']}` "
            f"(raw winner shares: `{am3['raw_winner_shares']}`, `n={am3['n_draws']}` draws)"
        )
    else:
        lines.append(f"- **3-Class Auto/Manual Share:** `{am3.get('status')}` ({am3.get('reason', '')})")

    re_el = am.get("rollover_sales_elasticity", {})
    if re_el.get("status") == "OK":
        lines.append(
            f"- **Rollover Sales Elasticity:** $\\hat{{\\eta}}_{{\\text{{jackpot}}}}={re_el['eta_jackpot_elasticity']}$ (`p={re_el['eta_p_value']}`, $R^2={re_el['r2']}$)"
        )

    return "\n".join(lines) + "\n"


def run_stage2_for_game(
    game: GameSpec,
    storage: StorageManager,
    vault_guard: HoldoutVaultGuard,
    master_seed: int = 2026122100,
    placebo_runs: int = 200,
    power_audit_mode: str = "formal",
) -> dict[str, Any]:
    all_draws = storage.load_draws(game.game_id, include_special_events=False)
    all_tiers = storage.load_prize_tiers(game.game_id)
    total_t = len(all_draws)

    dev_cutoff = vault_guard.dev_cutoff_draw_seq(game.game_id, total_t)
    vault_guard.assert_dev_only(game.game_id, dev_cutoff, total_t)

    view = HistoricalView(
        game_spec=game,
        draws=all_draws,
        cutoff_draw_seq=dev_cutoff + 1,
        prize_tiers=all_tiers,
    )
    dev_draws = list(view.draws)
    y_main = view.to_binary_matrix(ZoneType.MAIN)
    min_m, max_m, pick_m = game.pool_bounds("main")
    n_main = max_m - min_m + 1
    counts_main = y_main.sum(axis=0).astype(np.int64)

    baselines = compute_game_noise_baselines(game, t_draws=len(dev_draws))
    eb_main = empirical_bayes_variance_audit(counts_main, t_draws=len(dev_draws), pick_count=pick_m)
    bf_main = dirichlet_multinomial_bf10(counts_main)

    # Fast exact vectorized uniform Placebo Chi2 comparison (B >= 200)
    exp_c = np.full(n_main, len(dev_draws) * pick_m / n_main)
    real_chi2 = float(np.sum(((counts_main - exp_c) ** 2) / exp_c))
    rng_p = np.random.default_rng(master_seed + sum(ord(c) for c in game.game_id))
    placebo_chi2s: list[float] = []
    t_dev = len(dev_draws)
    for _ in range(placebo_runs):
        u = rng_p.random((t_dev, n_main))
        picked_idx = np.argpartition(u, pick_m, axis=1)[:, :pick_m]
        pc = np.bincount(picked_idx.ravel(), minlength=n_main).astype(np.float64)
        placebo_chi2s.append(float(np.sum(((pc - exp_c) ** 2) / exp_c)))
    p_placebo_unif = phipson_smyth_pvalue(real_chi2, placebo_chi2s, higher_is_better=True)

    wd_main = run_pool_eprocess_watchdog(y_main, min_num=min_m, pick_count=pick_m)
    draw_sums = np.array([sum(d.main_nums_sorted) for d in dev_draws], dtype=np.float64)
    exp_sum = pick_m * (min_m + max_m) / 2.0
    sd_sum = math.sqrt(pick_m * (n_main - pick_m) * (n_main + 1) / 12.0)
    cusum_sum = tabular_cusum(draw_sums, mean_0=exp_sum, std_0=sd_sum)
    pettitt_sum = pettitt_change_point_test(draw_sums)
    nist = run_nist_rng_battery(game, dev_draws, y_main, b_calib=200, master_seed=master_seed)
    lag_ov = lag_hypergeometric_overlap_audit(game, dev_draws, max_lag=5)
    mi_aud = macro_lag_mutual_info_audit(game, dev_draws, master_seed=master_seed, n_perms=150)
    do_aud = draw_order_positional_audit(game, dev_draws)
    z2_aud = zone2_high_power_audit(game, dev_draws)
    eq_aud = equipment_stratified_audit(game, dev_draws)

    # Signal-Injection Power Test (formal n_trials=1000 with exact realized marginal lifts & Wilson CIs)
    pw_mode = "zone2_bias" if game.pools.secondary.mode == "independent_pool" else "single_ball"
    power_res = run_signal_injection_power_test(
        game,
        t_draws=len(dev_draws),
        master_seed=master_seed,
        deltas=(0.05, 0.10, 0.15, 0.25, 0.35),
        audit_mode=power_audit_mode,
        mode=pw_mode,
    )

    # Crowd-EV & Deconvolution (BUG-02 fixed: strictly expanding-window < t OOT gamma into Tier-1 NB2 GLM!)
    if game.capabilities.has_multi_tier_winners:
        deconv = cross_tier_deconvolution_audit(
            view, game, tier_a=4, tier_b=5, master_seed=master_seed
        )
        t5_gamma = (
            deconv["tier_b"]["gamma_by_number"]
            if deconv.get("status") == StatusFlag.OK.value
            else None
        )
        glm = fit_tier1_crowd_glm(view, game, use_strict_oot_deconv=True, refit_step=50)
        am_roll = fit_auto_manual_and_rollover_audit(view, game, deconv_gamma=t5_gamma)
    else:
        deconv = {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_multi_tier_winners=false (TW Tier-1 API 403 geo-blocked)",
        }
        glm = {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_multi_tier_winners=false",
        }
        am_roll = fit_auto_manual_and_rollover_audit(view, game, deconv_gamma=None)

    report = {
        "game_id": game.game_id,
        "display_name": game.display_name,
        "master_seed": master_seed,
        "placebo_runs": placebo_runs,
        "total_regular_draws": total_t,
        "dev_draws_count": len(dev_draws),
        "holdout_locked_draws": total_t - len(dev_draws),
        "noise_baselines": baselines,
        "empirical_bayes_main": eb_main,
        "bayes_factor_main": bf_main,
        "placebo_uniformity_p": p_placebo_unif,
        "watchdog_main": wd_main,
        "cusum_draw_sum": cusum_sum,
        "pettitt_draw_sum": pettitt_sum,
        "nist_battery": nist,
        "lag_overlap": lag_ov,
        "macro_mutual_info": mi_aud,
        "draw_order_audit": do_aud,
        "zone2_audit": z2_aud,
        "equipment_audit": eq_aud,
        "power_test": power_res,
        "crowd_ev_deconvolution": deconv,
        "crowd_ev_tier1_glm": glm,
        "crowd_ev_auto_manual_rollover": am_roll,
    }

    out_dir = Path("data/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"stage2_truth_and_crowd_report_{game.game_id}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"stage2_truth_and_crowd_report_{game.game_id}.md").write_text(
        _render_stage2_markdown(report), encoding="utf-8"
    )
    print(
        f"[stage2_audit] {game.game_id}: PoolWatchdog={wd_main['pool_level_alert_status']} "
        f"(poolMixE={wd_main['pool_mixture_e_current']}, rawMaxE={wd_main['max_e_value']}), "
        f"ApEn_calib_p={nist['approximate_entropy_m2'].get('calibrated_lottery_null_p')}, "
        f"PowerGate={power_res['status']}, deconv={deconv.get('status')}",
        flush=True,
    )
    return report


def run_stage2_all(
    master_seed: int = 2026122100,
    placebo_runs: int = 200,
    power_audit_mode: str = "formal",
    max_workers: int = 3,
) -> dict[str, Any]:
    specs = load_all_game_specs("configs/games")
    storage = StorageManager("data/processed/lottery_master.db")
    vault = HoldoutVaultGuard("configs/holdout_vault.yaml")

    def _run_one(gid: str, _seed: int) -> dict[str, Any]:
        return run_stage2_for_game(
            specs[gid],
            storage,
            vault,
            master_seed=master_seed,
            placebo_runs=placebo_runs,
            power_audit_mode=power_audit_mode,
        )

    # Wire ParallelRunner cleanly across the 3 games (P2-01!)
    runner = ParallelRunner(max_workers=max_workers, backend="thread")
    return runner.map_seeded(
        _run_one,
        [(gid, gid) for gid in ("kr_lotto645", "tw_biglotto649", "tw_superlotto638")],
        master_seed=master_seed,
        scope="stage2_audit_games",
    )


if __name__ == "__main__":
    run_stage2_all()
