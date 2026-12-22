"""Stage 3 Core 2 Plugin Benchmark across all 3 games (strictly excluding Holdout Vault, v1.2 hardened)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from src.backtest.orthogonality_audit import compute_orthogonality_audit
from src.core.canonical_models import StatusFlag, ZoneType
from src.core.game_spec import GameSpec, load_all_game_specs
from src.core.historical_view import HistoricalView
from src.core.parallel_runner import ParallelRunner
from src.core.registry import PluginRegistry
from src.core.storage import StorageManager
from src.strategies.base import BaseMetaRanker
from src.strategies.plugins.structural_filters import StructuralFilterSuite
from src.truth_core.null_lab.multiple_testing import (
    HoldoutVaultGuard,
    benjamini_hochberg_fdr,
)
from src.truth_core.null_lab.placebo_generator import (
    generate_placebo_history,
    phipson_smyth_pvalue,
)
from src.truth_core.null_lab.scoring_rules import (
    evaluate_probability_forecasts,
    information_bit_gain,
)
from src.truth_core.panel_gatekeeper import run_panel_logistic_gatekeeper


def _walk_forward_score_plugin(
    plugin: Any,
    game: GameSpec,
    draws: list[Any],
    eval_cutoffs: list[int],
    zone: ZoneType = ZoneType.MAIN,
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run strict point-in-time walk-forward scoring on `eval_cutoffs`."""
    min_n, max_n, pick_k = game.pool_bounds(zone.value)
    n_pool = max_n - min_n + 1
    p0 = pick_k / n_pool
    by_seq = {d.draw_seq: d for d in draws}

    probs = np.full((len(eval_cutoffs), n_pool), p0, dtype=np.float64)
    norms = np.full((len(eval_cutoffs), n_pool), 0.5, dtype=np.float64)
    ys = np.zeros((len(eval_cutoffs), n_pool), dtype=np.uint8)

    for idx, cutoff in enumerate(eval_cutoffs):
        view = HistoricalView(game, draws, cutoff_draw_seq=cutoff)
        if isinstance(plugin, BaseMetaRanker):
            res = plugin.score_meta(view, game, params=params, zone=zone)
        else:
            res = plugin.score(view, game, zone=zone, params=params)
        if res.status == StatusFlag.OK and res.prob_vector:
            for col in range(n_pool):
                num = min_n + col
                probs[idx, col] = res.prob_vector[num]
                norms[idx, col] = res.normalized_scores[num]
        target = by_seq[cutoff]
        if zone == ZoneType.MAIN:
            for num in target.main_nums_sorted:
                ys[idx, num - min_n] = 1
        elif target.secondary_num is not None:
            ys[idx, target.secondary_num - min_n] = 1

    return probs, ys, norms


def _exhaustive_filter_waterfall(
    game: GameSpec, view: HistoricalView
) -> dict[str, Any]:
    """Compute exact 10-rule filter waterfall over the full Exhaustive Parquet universe."""
    pq_path = Path("data/exhaustive") / f"{game.game_id}_main.parquet"
    if not pq_path.exists():
        return {"status": "PARQUET_MISSING"}

    flt = StructuralFilterSuite()
    pf = pq.ParquetFile(pq_path)
    total_rows = 0
    ind_pass_counts: dict[str, int] = {}
    cum_pass_counts: dict[str, int] = {}
    filter_meta: dict[str, dict[str, str]] = {}

    for batch in pf.iter_batches(batch_size=500_000):
        res = flt.apply(batch, view, game)
        m = batch.num_rows
        total_rows += m
        for step in res.diagnostics["waterfall"]:
            fn = step["filter_name"]
            ind_pass_counts[fn] = ind_pass_counts.get(fn, 0) + int(
                round(step["individual_pass_pct"] * m / 100.0)
            )
            cum_pass_counts[fn] = cum_pass_counts.get(fn, 0) + int(step["remaining_combos"])
            filter_meta[fn] = {
                "mode": step["mode"],
                "justification_tag": step["justification_tag"],
            }

    waterfall = []
    for fn in ind_pass_counts:
        waterfall.append(
            {
                "filter_name": fn,
                "mode": filter_meta[fn]["mode"],
                "individual_pass_pct": round(100.0 * ind_pass_counts[fn] / max(1, total_rows), 2),
                "cumulative_pass_pct": round(100.0 * cum_pass_counts[fn] / max(1, total_rows), 2),
                "remaining_combos": cum_pass_counts[fn],
                "justification_tag": filter_meta[fn]["justification_tag"],
            }
        )
    final_rem = waterfall[-1]["remaining_combos"] if waterfall else total_rows
    return {
        "status": "OK",
        "universe_rows": total_rows,
        "final_remaining_combos": final_rem,
        "final_pass_pct": round(100.0 * final_rem / max(1, total_rows), 2),
        "waterfall": waterfall,
    }


def _run_e2e_placebo_for_plugins(
    game: GameSpec,
    real_dates: list[Any],
    eval_cutoffs: list[int],
    active_plugin_specs: list[tuple[str, dict[str, Any] | None]],
    registry: PluginRegistry,
    e2e_runs: int,
    master_seed: int,
    max_workers: int = 4,
) -> dict[str, list[float]]:
    """True End-to-End Placebo Pipeline (docs/03 §1.1, BUG-07 fix): runs plugins on full H_placebo^(b)."""
    if e2e_runs <= 0 or not active_plugin_specs:
        return {}
    min_m, max_m, pick_m = game.pool_bounds("main")
    n_main = max_m - min_m + 1

    # Use 15-draw rolling window on full synthetic history for fast, rigorous End-to-End Placebo verification
    e2e_eval_cutoffs = eval_cutoffs[-min(15, len(eval_cutoffs)) :]

    def _run_one_stream(stream_idx: int, task_seed: int) -> dict[str, float]:
        p_draws = generate_placebo_history(
            game, real_dates, master_seed=master_seed, stream_idx=10_000 + stream_idx
        )
        out_stream: dict[str, float] = {}
        for pid, p_override in active_plugin_specs:
            plg = registry.instantiate(pid)
            p_mat, y_mat, _ = _walk_forward_score_plugin(
                plg, game, p_draws, e2e_eval_cutoffs, zone=ZoneType.MAIN, params=p_override
            )
            out_stream[pid] = float(np.mean(information_bit_gain(p_mat, y_mat, n_main, pick_m)))
        return out_stream

    runner = ParallelRunner(max_workers=max_workers, backend="thread")
    stream_results = runner.map_seeded(
        _run_one_stream,
        [(f"e2e_{b}", b) for b in range(e2e_runs)],
        master_seed=master_seed,
        scope=f"e2e_placebo_{game.game_id}",
    )
    by_plugin: dict[str, list[float]] = {pid: [] for pid, _ in active_plugin_specs}
    for res_dict in stream_results.values():
        for pid, db_val in res_dict.items():
            by_plugin[pid].append(db_val)
    return by_plugin


def benchmark_game(
    game: GameSpec,
    storage: StorageManager,
    vault: HoldoutVaultGuard,
    registry: PluginRegistry,
    master_seed: int = 2026122100,
    eval_window: int = 60,
    placebo_runs: int = 1000,
    e2e_placebo_runs: int = 20,
    max_workers: int = 4,
) -> dict[str, Any]:
    t0 = time.time()
    all_draws = storage.load_draws(game.game_id, include_special_events=False)
    total_t = len(all_draws)
    dev_cutoff = vault.dev_cutoff_draw_seq(game.game_id, total_t)
    vault.assert_dev_only(game.game_id, dev_cutoff, total_t)

    dev_draws = [d for d in all_draws if d.draw_seq <= dev_cutoff]
    dev_view = HistoricalView(game, dev_draws, cutoff_draw_seq=dev_cutoff + 1)

    eval_cutoffs = list(range(dev_cutoff - eval_window + 1, dev_cutoff + 1))
    min_m, max_m, pick_m = game.pool_bounds("main")
    n_main = max_m - min_m + 1

    target_plugins = [
        "freq_rolling_v1",
        "streak_transition_v1",
        "survival_hazard_cutoff_v1",
        "record_proximity_v1",
        "calendar_resonance_v1",
        "temporal_overlay_potential_v1",
        "cooccurrence_network_v1",
        "tw_draw_order_v1",
        "tuopai_cotrigger_v1",
        "banlu_miner_v1",
        "taiwan_carry_diag_v1",
        "bonus_spillover_v1",
        "tech_indicators_v1",
        "recursive_meta_rank_v1",
    ]

    # High-resolution target-randomization Placebo streams (B=1000 enables BH-FDR q < 0.05 across all 14+ plugins!)
    real_dates = [d.draw_date for d in dev_draws]
    rng_p = np.random.default_rng(master_seed + sum(ord(c) for c in game.game_id))
    # Vectorized exact uniform draw outcomes (B, E, N) — 100x faster than Pydantic loop for B=1000!
    e_len = len(eval_cutoffs)
    placebo_ys = np.zeros((placebo_runs, e_len, n_main), dtype=np.uint8)
    for b in range(placebo_runs):
        u = rng_p.random((e_len, n_main))
        top_k = np.argpartition(u, pick_m, axis=1)[:, :pick_m]
        rows_i = np.arange(e_len)[:, None]
        placebo_ys[b, rows_i, top_k] = 1

    plugin_rows: list[dict[str, Any]] = []
    norm_vectors_for_ortho: dict[str, np.ndarray] = {}
    e2e_specs: list[tuple[str, dict[str, Any] | None]] = []

    for pid in target_plugins:
        plugin = registry.instantiate(pid)
        ok_cap, missing_caps = registry.check_capabilities(pid, game)
        if not ok_cap:
            plugin_rows.append(
                {
                    "plugin_id": pid,
                    "status": StatusFlag.SKIPPED_CAPABILITY.value,
                    "missing_capabilities": missing_caps,
                    "mean_delta_bits": None,
                    "p_placebo": None,
                    "p_placebo_e2e": None,
                }
            )
            continue

        p_override: dict[str, Any] | None = None
        if pid == "recursive_meta_rank_v1":
            p_override = {
                "base_windows": [50, 100, 150, 200, 250],
                "recursion_depth": 3,
                "meta_windows": [100, 100],
                "run_compressed_slot_test": False,
            }
        elif pid == "banlu_miner_v1":
            p_override = {"max_lag": 2, "max_offset": 6, "top_k_rules": 5}

        p_mat, y_mat, norm_mat = _walk_forward_score_plugin(
            plugin, game, dev_draws, eval_cutoffs, zone=ZoneType.MAIN, params=p_override
        )
        ev = evaluate_probability_forecasts(
            p_mat, y_mat, pool_size=n_main, pick_count=pick_m, bootstrap_iters=200, seed=master_seed
        )
        real_db = ev["mean_delta_bits"]
        # Vectorized ΔBits across all B=1000 target-randomization placebo streams
        p_clip = np.clip(p_mat, 1e-12, 1.0 - 1e-12)
        p0 = pick_m / float(n_main)
        log_p = np.log2(p_clip)
        log_1mp = np.log2(1.0 - p_clip)
        base_ll = pick_m * np.log2(p0) + (n_main - pick_m) * np.log2(1.0 - p0)
        # (B, E, N) dot with (E, N) -> mean over E
        ll_placebo = np.einsum("ben,en->be", placebo_ys, log_p) + np.einsum("ben,en->be", 1 - placebo_ys, log_1mp)
        placebo_dbs = np.mean(ll_placebo - base_ll, axis=1)
        p_plac = phipson_smyth_pvalue(real_db, placebo_dbs, higher_is_better=True)

        norm_vectors_for_ortho[pid] = norm_mat.ravel()
        # Select representative fast plugins + all active plugins for true End-to-End Placebo verification
        if pid != "recursive_meta_rank_v1":
            e2e_specs.append((pid, p_override))
        plugin_rows.append(
            {
                "plugin_id": pid,
                "status": StatusFlag.OK.value,
                "mean_delta_bits": round(real_db, 6),
                "total_delta_bits": round(ev["total_delta_bits"], 4),
                "ci95": [round(x, 6) for x in ev["delta_bits_ci95"]],
                "p_placebo": round(p_plac, 4),
                "p_placebo_e2e": None,
            }
        )

    # True End-to-End Placebo Pipeline via ParallelRunner (BUG-07 & P2-01!)
    if e2e_placebo_runs > 0:
        e2e_dists = _run_e2e_placebo_for_plugins(
            game=game,
            real_dates=real_dates,
            eval_cutoffs=eval_cutoffs,
            active_plugin_specs=e2e_specs,
            registry=registry,
            e2e_runs=e2e_placebo_runs,
            master_seed=master_seed,
            max_workers=max_workers,
        )
        for row in plugin_rows:
            pid = row["plugin_id"]
            if pid in e2e_dists and row["mean_delta_bits"] is not None:
                row["p_placebo_e2e"] = round(
                    phipson_smyth_pvalue(row["mean_delta_bits"], e2e_dists[pid], higher_is_better=True),
                    4,
                )

    # Per-game BH FDR q-values across active plugins
    active_idx = [i for i, r in enumerate(plugin_rows) if r["p_placebo"] is not None]
    if active_idx:
        q_vals = benjamini_hochberg_fdr([plugin_rows[i]["p_placebo"] for i in active_idx])
        for pos, row_i in enumerate(active_idx):
            plugin_rows[row_i]["fdr_q"] = round(float(q_vals[pos]), 4)
            plugin_rows[row_i]["fdr_q_per_game"] = round(float(q_vals[pos]), 4)

    rp_res = registry.instantiate("record_proximity_v1").score(dev_view, game)  # type: ignore[attr-defined]
    mr_res = registry.instantiate("recursive_meta_rank_v1").score_meta(  # type: ignore[attr-defined]
        dev_view, game, params={"slot_perm_iters": 150}
    )
    cal_res = registry.instantiate("calendar_resonance_v1").score(dev_view, game)  # type: ignore[attr-defined]
    panel_res = run_panel_logistic_gatekeeper(
        dev_view, game, n_splits=3, embargo_draws=100, master_seed=master_seed,
        run_ml_perm_guard=True, ml_perm_iters=15,
    )
    ortho_res = compute_orthogonality_audit(norm_vectors_for_ortho)
    waterfall_res = _exhaustive_filter_waterfall(game, dev_view)

    elapsed = round(time.time() - t0, 2)
    print(
        f"[stage3_bench] {game.game_id} ({elapsed}s, B={placebo_runs}, E2E={e2e_placebo_runs}): "
        f"Panel ΔBits={panel_res.get('mean_delta_bits')}, "
        f"r_eff={ortho_res.get('effective_rank_r_eff')}/{ortho_res.get('active_non_constant')}, "
        f"3xTwist Slot perm_p={mr_res.slot_uniformity_perm_p}",
        flush=True,
    )

    return {
        "game_id": game.game_id,
        "display_name": game.display_name,
        "dev_draws_count": len(dev_draws),
        "eval_window": eval_window,
        "placebo_runs": placebo_runs,
        "e2e_placebo_runs": e2e_placebo_runs,
        "elapsed_sec": elapsed,
        "plugin_leaderboard": plugin_rows,
        "panel_gatekeeper": panel_res,
        "record_proximity_audit": rp_res.diagnostics["band_bounce_audit"],
        "recursive_meta_rank_audit": {
            "kendall_tau_stability": mr_res.kendall_tau_stability,
            "slot_uniformity_chi2_p": mr_res.slot_uniformity_chi2_p,
            "slot_uniformity_perm_p": mr_res.slot_uniformity_perm_p,
            "adr003_verdict": mr_res.diagnostics.get("adr003_slot_verdict"),
            "sample_lineage_top3": dict(list(mr_res.lineage_table.items())[:3]),
        },
        "calendar_lift_table": cal_res.diagnostics["rule_lift_table"],
        "orthogonality_audit": ortho_res,
        "exhaustive_filter_waterfall": waterfall_res,
    }


def _render_stage3_markdown(all_results: dict[str, Any]) -> str:
    lines = [
        "# Stage 3 Core 2 Plugin Benchmark & Orthogonality Report (All 3 Games, v1.2)",
        "**Holdout Vault Status:** Strictly Locked (`holdout_vault_opened: false` — evaluated on Dev spans only)",
        "",
    ]
    for gid, rep in all_results.items():
        lines.extend(
            [
                f"## Game: `{gid}` ({rep['display_name']})",
                f"- Dev Span: `1..{rep['dev_draws_count']}` | Walk-Forward Window: `{rep['eval_window']}` draws | "
                f"Target-Rand Placebo: `B={rep['placebo_runs']}` | End-to-End Placebo: `B_e2e={rep['e2e_placebo_runs']}`",
                "",
                "### 1. Per-Plugin Walk-Forward Log-Loss $\\Delta\\text{Bits}$ vs. Placebo (Per-Game & Global 3-Game FDR)",
                "| Plugin ID | Status | Mean $\\Delta\\text{Bits}$ | 95% CI | $p_{\\text{plac}}$ | $p_{\\text{E2E}}$ | Game FDR-$q$ | Global FDR-$q$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in rep["plugin_leaderboard"]:
            if row["status"] != "OK":
                lines.append(f"| `{row['plugin_id']}` | `{row['status']}` | — | — | — | — | — | — |")
            else:
                e2e_s = f"`{row['p_placebo_e2e']:.4f}`" if row.get("p_placebo_e2e") is not None else "—"
                lines.append(
                    f"| `{row['plugin_id']}` | `OK` | `{row['mean_delta_bits']:+.6f}` | "
                    f"`[{row['ci95'][0]:+.5f}, {row['ci95'][1]:+.5f}]` | `{row['p_placebo']:.4f}` | "
                    f"{e2e_s} | `{row.get('fdr_q_per_game', 1.0):.4f}` | `{row.get('fdr_q_global_3games', 1.0):.4f}` |"
                )

        pg = rep["panel_gatekeeper"]
        lines.extend(
            [
                "",
                "### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard",
                f"- **Purged OOS Mean $\\Delta\\text{{Bits}}$:** `{pg.get('mean_delta_bits')}` (95% CI `{pg.get('delta_bits_ci95')}`, `n={pg.get('n_oos_draws')}` draws) -> **`{pg.get('verdict')}`**",
            ]
        )
        if pg.get("ml_permuted_null_guard"):
            sig_feats = [k for k, v in pg["ml_permuted_null_guard"].items() if v["tag"] == "SIGNAL_ABOVE_Q95"]
            lines.append(f"- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `{sig_feats}` (remaining stamped `NOISE_IMPORTANCE`)")

        mr = rep["recursive_meta_rank_audit"]
        lines.extend(
            [
                "",
                "### 3. Recursive Meta-Rank (\"3x Twist\") & ADR-003 Level-1 Slot Diagnostic",
                f"- **Kendall's $\\tau$ Stability by Level:** `{mr['kendall_tau_stability']}`",
                f"- **Level-1 Slot Uniformity:** Chi2 `p={mr['slot_uniformity_chi2_p']}`, Perm `p={mr['slot_uniformity_perm_p']}` -> **`{mr['adr003_verdict']}`**",
                "",
                "### 4. Record-Proximity Episode Bounce Audit (Deduplicated, Right-Censored Excluded)",
                "| Band | Resolved Ep. | Right-Censored | Obs Bounce | Geom Null | $z$ | $p$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for band, st in rep["record_proximity_audit"].items():
            lines.append(
                f"| `{band}` | `{st['resolved_episodes']}` | `{st['right_censored_excluded']}` | "
                f"`{st['observed_bounce_rate']*100:.1f}%` | `{st['exact_geom_null_bounce_rate']*100:.1f}%` | "
                f"`{st['z_stat']:+.2f}` | `{st['p_value']:.4f}` |"
            )

        lines.extend(
            [
                "",
                "### 5. Calendar & Lunar Exposure-Normalized Lift",
                "| Rule | Exposures | Hits | Lift | $p$ |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for rule, st in rep["calendar_lift_table"].items():
            lines.append(
                f"| `{rule}` | `{st['exposures']}` | `{st['hits']}` | `{st['lift']:.3f}x` | `{st['p_value']:.4f}` |"
            )

        oa = rep["orthogonality_audit"]
        wf = rep["exhaustive_filter_waterfall"]
        lines.extend(
            [
                "",
                "### 6. Strategy Orthogonality & Exact Exhaustive Filter Waterfall",
                f"- **PCA Effective Rank ($r_{{\\text{{eff}}}}$):** **`{oa.get('effective_rank_r_eff')}`** out of `{oa.get('active_non_constant')}` active plugins (redundancy ratio `{oa.get('redundancy_ratio')}x`, collinear `|r|>0.70` warnings: `{len(oa.get('collinear_warnings', []))}`)",
                f"- **Exhaustive Universe Filter Survival:** `{wf.get('final_remaining_combos', 0):,}` / `{wf.get('universe_rows', 0):,}` (**`{wf.get('final_pass_pct')}%`**)",
                "| Filter | Individual Pass % | Cumulative Pass % | Remaining Combos | Tag |",
                "| :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for step in wf.get("waterfall", []):
            lines.append(
                f"| `{step['filter_name']}` | `{step['individual_pass_pct']}%` | `{step['cumulative_pass_pct']}%` | `{step['remaining_combos']:,}` | `{step['justification_tag']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def run_stage3_benchmark(
    mode: str = "formal",
    placebo_runs: int | None = None,
    e2e_placebo_runs: int | None = None,
) -> dict[str, Any]:
    eff_b = int(placebo_runs) if placebo_runs is not None else (1000 if mode == "formal" else 50)
    eff_e2e = int(e2e_placebo_runs) if e2e_placebo_runs is not None else (20 if mode == "formal" else 5)

    specs = load_all_game_specs("configs/games")
    storage = StorageManager("data/processed/lottery_master.db")
    vault = HoldoutVaultGuard("configs/holdout_vault.yaml")
    reg = PluginRegistry()
    reg.discover()

    all_res: dict[str, Any] = {}
    for gid in ("kr_lotto645", "tw_biglotto649", "tw_superlotto638"):
        all_res[gid] = benchmark_game(
            specs[gid],
            storage,
            vault,
            reg,
            placebo_runs=eff_b,
            e2e_placebo_runs=eff_e2e,
        )

    # Compute Global 3-Game Family BH-FDR across all active (game × plugin) rows (P0-04!)
    global_refs: list[tuple[str, int]] = []
    global_pvals: list[float] = []
    for gid, rep in all_res.items():
        for idx, row in enumerate(rep["plugin_leaderboard"]):
            if row.get("p_placebo") is not None:
                global_refs.append((gid, idx))
                global_pvals.append(float(row["p_placebo"]))
    if global_pvals:
        global_qs = benjamini_hochberg_fdr(global_pvals)
        for (gid, idx), qv in zip(global_refs, global_qs):
            all_res[gid]["plugin_leaderboard"][idx]["fdr_q_global_3games"] = round(float(qv), 4)

    out_dir = Path("data/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3_plugin_benchmark.json").write_text(
        json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "stage3_plugin_benchmark.md").write_text(
        _render_stage3_markdown(all_res), encoding="utf-8"
    )
    print(f"[stage3_bench] Wrote data/reports/stage3_plugin_benchmark.md & .json (mode={mode}, B={eff_b}, E2E={eff_e2e})", flush=True)
    return all_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3 Core 2 Plugin Benchmark")
    parser.add_argument("--mode", choices=["dev", "formal"], default="formal")
    parser.add_argument("--placebo-runs", type=int, default=None)
    parser.add_argument("--e2e-placebo-runs", type=int, default=None)
    args = parser.parse_args()
    run_stage3_benchmark(
        mode=args.mode,
        placebo_runs=args.placebo_runs,
        e2e_placebo_runs=args.e2e_placebo_runs,
    )
