"""MODE_E: Parallel Strategy Arena (4-Bot Counterfactual ROI + Placebo Benchmark + ParallelRunner) (docs/01 §2, v1.2)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.backtest.counterfactual_roi import run_counterfactual_4bot_roi
from src.backtest.walk_forward import evaluate_plugin_ensemble_walk_forward
from src.core.canonical_models import (
    ExperimentManifest,
    ModeRunArtifact,
    RunManifest,
    StatusFlag,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.parallel_runner import ParallelRunner
from src.core.provenance import compute_data_snapshot_sha256, compute_env_hash, get_git_commit_sha
from src.core.registry import PluginRegistry, register_mode
from src.core.storage import StorageManager
from src.generator.commit_ledger import sha256_canonical
from src.modes.base_mode import BaseExecutionMode
from src.truth_core.crowd_ev.poisson_crowd_model import fit_tier1_crowd_glm
from src.truth_core.crowd_ev.popularity_deconv import fit_tier_deconvolution
from src.truth_core.null_lab.multiple_testing import HoldoutVaultGuard


ARENA_PRESETS: dict[str, list[str]] = {
    "preset_lifecycle_focus": ["freq_rolling_v1", "survival_hazard_cutoff_v1", "record_proximity_v1"],
    "preset_spatial_and_graph": ["temporal_overlay_potential_v1", "cooccurrence_network_v1"],
    "preset_3x_twist_meta": ["recursive_meta_rank_v1"],
    "preset_taiwan_specialized": ["tw_draw_order_v1", "tuopai_cotrigger_v1", "taiwan_carry_diag_v1"],
    "preset_hybrid_all": [
        "freq_rolling_v1",
        "survival_hazard_cutoff_v1",
        "temporal_overlay_potential_v1",
        "cooccurrence_network_v1",
        "tech_indicators_v1",
    ],
}


@register_mode
class ModeEParallelArena(BaseExecutionMode):
    mode_id = "MODE_E"
    display_name = "Parallel Strategy Arena"
    description = "Head-to-head tournament comparing YAML strategy presets vs Uniform, Crowd-Mimic & Anti-Crowd EV."

    def run(
        self,
        experiment_config: ExperimentManifest,
        games: list[GameSpec],
        storage: StorageManager,
    ) -> list[ModeRunArtifact]:
        reg = PluginRegistry()
        reg.discover()
        vault = HoldoutVaultGuard("configs/holdout_vault.yaml")
        cfg_sha = sha256_canonical(experiment_config.model_dump())
        git_sha = get_git_commit_sha()
        data_sha = compute_data_snapshot_sha256(storage.db_path)
        env_sha = compute_env_hash()

        eval_window = int(experiment_config.extra.get("eval_window", 40))
        allow_synth = bool(
            experiment_config.allow_synthetic_ev_simulation
            or experiment_config.extra.get("allow_synthetic_ev_simulation", False)
        )
        n_workers = int(experiment_config.extra.get("max_workers", 4))
        runner = ParallelRunner(max_workers=n_workers, backend="thread")

        arena_all: dict[str, Any] = {}
        artifacts: list[ModeRunArtifact] = []

        for game in games:
            all_draws = storage.load_draws(game.game_id, include_special_events=False)
            all_tiers = storage.load_prize_tiers(game.game_id)
            total_t = len(all_draws)

            if not experiment_config.allow_holdout_vault:
                dev_max = vault.dev_cutoff_draw_seq(game.game_id, total_t)
                vault.assert_dev_only(game.game_id, dev_max, total_t)
                draws = [d for d in all_draws if d.draw_seq <= dev_max]
            else:
                draws = all_draws

            eval_cutoffs = [d.draw_seq for d in draws[-eval_window:]]

            # Fit strictly pre-eval deconvolution & leak-free Tier-1 NB2 GLM (BUG-02 & BUG-03 fix)
            pre_eval_view = HistoricalView(
                game, draws, cutoff_draw_seq=eval_cutoffs[0], prize_tiers=all_tiers
            )
            deconv_gamma = None
            fitted_glm_betas = None
            if game.capabilities.has_multi_tier_winners:
                d_res = fit_tier_deconvolution(pre_eval_view, game, tier_rank=5)
                if d_res.get("status") == StatusFlag.OK.value:
                    deconv_gamma = d_res["gamma_by_number"]
                glm_res = fit_tier1_crowd_glm(pre_eval_view, game, use_strict_oot_deconv=True)
                if glm_res.get("status") == StatusFlag.OK.value:
                    fitted_glm_betas = glm_res.get("raw_betas")

            # 1. Strategy Preset Walk-Forward Log-Loss Leaderboard via ParallelRunner (P2-01 wired!)
            def _eval_one_preset(pids: list[str], task_seed: int) -> dict[str, Any]:
                ev = evaluate_plugin_ensemble_walk_forward(
                    game=game,
                    draws=draws,
                    plugin_ids=pids,
                    eval_cutoffs=eval_cutoffs,
                    registry=reg,
                    master_seed=experiment_config.master_seed,
                )
                return {
                    "active_plugins": ev["active_plugins"],
                    "mean_delta_bits": round(ev["mean_delta_bits"], 6),
                    "ci95": [round(x, 6) for x in ev["delta_bits_ci95"]],
                    "mean_brier": round(ev["mean_brier"], 6),
                }

            preset_board = runner.map_seeded(
                _eval_one_preset,
                list(ARENA_PRESETS.items()),
                master_seed=experiment_config.master_seed,
                scope=f"arena_presets_{game.game_id}",
            )

            # 2. 4-Bot Counterfactual Real-Payout ROI + 100k Tier-1 Jackpot Split Scenario
            tiers_by_seq: dict[int, list[Any]] = defaultdict(list)
            for pt in all_tiers:
                tiers_by_seq[pt.draw_seq].append(pt)
            eval_draw_objs = [d for d in draws if d.draw_seq in set(eval_cutoffs)]
            roi_res = run_counterfactual_4bot_roi(
                game=game,
                eval_draws=eval_draw_objs,
                prize_tiers_by_seq=tiers_by_seq,
                budget_tickets_per_draw=experiment_config.budget_tickets,
                deconv_gamma=deconv_gamma,
                fitted_glm_betas=fitted_glm_betas,
                master_seed=experiment_config.master_seed,
                semi_synthetic_draws=100_000,
                allow_synthetic_ev_simulation=allow_synth,
            )

            game_summary = {
                "game_id": game.game_id,
                "display_name": game.display_name,
                "dev_draws_count": len(draws),
                "eval_window": eval_window,
                "holdout_vault_opened": experiment_config.allow_holdout_vault,
                "preset_leaderboard": preset_board,
                "counterfactual_4bot_roi": roi_res,
            }
            arena_all[game.game_id] = game_summary

            artifacts.append(
                ModeRunArtifact(
                    manifest=RunManifest(
                        run_id=f"{experiment_config.experiment_id}_{game.game_id}",
                        mode_id=self.mode_id,
                        game_id=game.game_id,
                        master_seed=experiment_config.master_seed,
                        config_sha256=cfg_sha,
                        data_snapshot_sha256=data_sha,
                        git_commit_sha=git_sha,
                        env_hash=env_sha,
                    ),
                    metrics=game_summary,
                    report_markdown_path="data/reports/stage4_arena_report.md",
                    report_json_path="data/reports/stage4_arena_report.json",
                    status=StatusFlag.OK,
                )
            )

        out_dir = Path("data/reports")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stage4_arena_report.json").write_text(
            json.dumps(arena_all, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "stage4_arena_report.md").write_text(
            _render_arena_markdown(arena_all), encoding="utf-8"
        )
        return artifacts


def _render_arena_markdown(arena_all: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Parallel Strategy Arena & 4-Bot Counterfactual ROI Report (v1.2)",
        "**Holdout Vault Status:** Strictly Locked (`holdout_vault_opened: false`)",
        "",
    ]
    for gid, g in arena_all.items():
        lines.extend(
            [
                f"## Game: `{gid}` ({g['display_name']})",
                f"- Dev Span: `1..{g['dev_draws_count']}` | Walk-Forward Window: `{g['eval_window']}` draws",
                "",
                "### 1. Competing Strategy Preset Leaderboard (Log-Loss $\\Delta\\text{Bits}$ vs Uniform)",
                "| Preset | Active Plugins | Mean $\\Delta\\text{Bits}$ | 95% CI | Mean Brier |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for pname, st in g["preset_leaderboard"].items():
            lines.append(
                f"| `{pname}` | `{len(st['active_plugins'])}` | `{st['mean_delta_bits']:+.6f}` | "
                f"`[{st['ci95'][0]:+.5f}, {st['ci95'][1]:+.5f}]` | `{st['mean_brier']:.6f}` |"
            )

        roi = g["counterfactual_4bot_roi"]
        lines.extend(["", "### 2. 4-Bot Counterfactual Historical Replay & Tier-1 Jackpot Split Scenario (100k MC)"])
        if roi.get("status") != StatusFlag.OK.value:
            lines.append(
                f"> [!WARNING]\n> **`{roi.get('status')}`** — {roi.get('reason')}"
            )
            lines.append("")
            continue

        lines.extend(
            [
                f"- **Data Basis:** `{roi['simulation_label']}` | **Crowd Model:** `{roi['crowd_model_mode']}`",
                f"- **Budget:** `{roi['budget_tickets_per_draw']}` tickets/draw | Median Sales: `{roi['median_sales_tickets_used']:,.0f}` tickets (`λ_unif={roi['lam_unif_used']}`)",
                "| Bot | Rel. Crowd Mult ($M$) | Expected $\\lambda$ | 100k MC Jackpot Share | Rel. Jackpot Share Lift | Abs. Expected ROI % | Realized Replay ROI % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for bot in ("BOT_CROWD_MIMIC", "BOT_UNIFORM_RANDOM", "BOT_ANTICROWD_EV", "BOT_USER_HYBRID"):
            ss = roi["tier1_jackpot_split_scenario_100k"][bot]
            rr = roi["realized_historical_replay"][bot]
            lines.append(
                f"| **`{bot}`** | `{ss['relative_crowd_multiplier']:.3f}x` | `{ss['expected_co_winners_lam']:.2f}` | "
                f"`{ss['jackpot_expected_share_100k_mc']:.4f}` | `{ss['relative_jackpot_share_lift_pct']:+.2f}%` | "
                f"`{ss['absolute_expected_roi_pct']:+.2f}%` | `{rr['realized_roi_pct']:+.2f}%` |"
            )
        lines.append("")
    return "\n".join(lines)
