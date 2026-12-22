"""MODE_D: RNG Watchdog & Regime Monitor (docs/01 §2, Core 1 only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.core.canonical_models import (
    ExperimentManifest,
    ModeRunArtifact,
    RunManifest,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.registry import register_mode
from src.core.storage import StorageManager
from src.generator.commit_ledger import sha256_canonical
from src.modes.base_mode import BaseExecutionMode
from src.truth_core.rng_audit.equipment_audit import (
    draw_order_positional_audit,
    equipment_stratified_audit,
    zone2_high_power_audit,
)
from src.truth_core.rng_audit.sequential_monitors import (
    pettitt_change_point_test,
    run_pool_eprocess_watchdog,
    tabular_cusum,
)


@register_mode
class ModeDRngWatchdog(BaseExecutionMode):
    mode_id = "MODE_D"
    display_name = "RNG Watchdog & Regime Monitor"
    description = "Continuous anytime-valid e-process, CUSUM, Pettitt, Draw-Order & Zone-2 physical fairness monitor."

    def run(
        self,
        experiment_config: ExperimentManifest,
        games: list[GameSpec],
        storage: StorageManager,
    ) -> list[ModeRunArtifact]:
        cfg_sha = sha256_canonical(experiment_config.model_dump())
        out_dir = Path("data/reports")
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts: list[ModeRunArtifact] = []

        for game in games:
            draws = storage.load_draws(game.game_id, include_special_events=False)
            if not draws:
                continue
            view = HistoricalView(game, draws, cutoff_draw_seq=draws[-1].draw_seq + 1)
            y_main = view.to_binary_matrix(ZoneType.MAIN)
            min_m, max_m, pick_m = game.pool_bounds("main")
            n_pool = max_m - min_m + 1

            wd = run_pool_eprocess_watchdog(y_main, min_num=min_m, pick_count=pick_m)
            sums = np.array([sum(d.main_nums_sorted) for d in draws], dtype=np.float64)
            mu_s = pick_m * (min_m + max_m) / 2.0
            sd_s = math.sqrt(pick_m * (n_pool - pick_m) * (n_pool + 1) / 12.0)
            cusum = tabular_cusum(sums, mean_0=mu_s, std_0=sd_s)
            pettitt = pettitt_change_point_test(sums)
            do_aud = draw_order_positional_audit(game, draws)
            z2_aud = zone2_high_power_audit(game, draws)
            eq_aud = equipment_stratified_audit(game, draws)

            payload = {
                "game_id": game.game_id,
                "latest_draw": f"{draws[-1].official_draw_id} ({draws[-1].draw_date})",
                "total_draws": len(draws),
                "overall_status": wd["overall_status"],
                "main_eprocess": wd,
                "cusum_draw_sum": cusum,
                "pettitt_draw_sum": pettitt,
                "draw_order_audit": do_aud,
                "zone2_audit": z2_aud,
                "equipment_audit": eq_aud,
            }
            jp = out_dir / f"watchdog_report_{game.game_id}.json"
            mp = out_dir / f"watchdog_report_{game.game_id}.md"
            jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            md = [
                f"# MODE_D RNG Watchdog Report — `{game.game_id}` (v1.2 Multiplicity-Adjusted)",
                f"**Latest Draw:** `{payload['latest_draw']}` (`T={len(draws)}`) | **Pool-Level Status:** **`{wd['pool_level_alert_status']}`** (Historical: `{wd['historical_pool_alert_status']}`)",
                f"- **Global Pool Mixture e-process $\\bar{{E}}_t$:** current=`{wd['pool_mixture_e_current']}`, historical sup=`{wd['pool_mixture_e_historical_sup']}` (draw `{wd['pool_mixture_e_historical_sup_idx']}`), recent-{wd['recent_era_window']} current=`{wd['recent_era_pool_mixture_e_current']}` (sup=`{wd['recent_era_pool_mixture_e_sup']}`)",
                f"- **Max Single Ball (Bonferroni AMBER `>={wd['bonferroni_amber_threshold']}`, RED `>={wd['bonferroni_red_threshold']}`):** current=`#{wd['current_max_e_ball']}` (`E={wd['current_max_e_value']}`), hist_sup=`#{wd['max_e_ball']}` (`E={wd['max_e_value']}`)",
                f"- **Unadjusted Single-Ball Candidates (`E>=10`, NOT pool alerts):** current=`{wd['unadjusted_candidate_balls']['current_e_ge_10']}`, hist_sup=`{wd['unadjusted_candidate_balls']['historical_sup_e_10_to_100']}`",
                f"- **Draw-Sum CUSUM Alarm:** `{cusum['alarm']}` | **Pettitt Change-Point:** draw `{pettitt['change_point_idx']}` (`p={pettitt['p_value']}`)",
                f"- **Draw-Order Positional ($N \\times k$):** `{do_aud.get('status')}` (p=`{do_aud.get('p_value')}`)",
                f"- **Zone-2 Audit:** `{z2_aud.get('status')}` (p=`{z2_aud.get('omnibus_p_value')}`)",
                f"- **Equipment Audit:** `{eq_aud.get('status')}`",
            ]
            mp.write_text("\n".join(md) + "\n", encoding="utf-8")

            artifacts.append(
                ModeRunArtifact(
                    manifest=RunManifest(
                        run_id=f"{experiment_config.experiment_id}_{game.game_id}",
                        mode_id=self.mode_id,
                        game_id=game.game_id,
                        master_seed=experiment_config.master_seed,
                        config_sha256=cfg_sha,
                    ),
                    metrics=payload,
                    report_markdown_path=str(mp),
                    report_json_path=str(jp),
                    status=StatusFlag.OK,
                )
            )
        return artifacts
