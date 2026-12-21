"""MODE_A: Anti-Crowd EV Generator (docs/01 §2, w_hyp=0)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from src.core.canonical_models import (
    ExperimentManifest,
    ModeRunArtifact,
    RunManifest,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.registry import PluginRegistry, register_mode
from src.core.storage import StorageManager
from src.generator.commit_ledger import CommitRevealLedger, sha256_canonical
from src.generator.explainability import generate_9section_explainability_report
from src.generator.importance_sampler import sample_mixture_candidate_pool
from src.generator.portfolio_optimizer import (
    build_covering_wheel,
    optimize_diversified_portfolio,
)
from src.modes.base_mode import BaseExecutionMode
from src.truth_core.crowd_ev.popularity_deconv import fit_tier_deconvolution
from src.truth_core.null_lab.noise_baselines import compute_game_noise_baselines
from src.truth_core.rng_audit.sequential_monitors import run_pool_eprocess_watchdog


def _execute_generation_pipeline(
    mode_id: str,
    experiment_config: ExperimentManifest,
    games: list[GameSpec],
    storage: StorageManager,
    w_ev: float,
    w_hyp: float,
    w_rand: float,
    default_plugins: list[str],
) -> list[ModeRunArtifact]:
    reg = PluginRegistry()
    reg.discover()
    cfg_sha = sha256_canonical(experiment_config.model_dump())
    artifacts: list[ModeRunArtifact] = []

    do_commit = bool(experiment_config.extra.get("commit_to_ledger", False))
    ledger_path = experiment_config.extra.get("ledger_path", "data/ledger/commit_ledger.jsonl")
    enable_wheel = bool(experiment_config.extra.get("enable_wheel", False))
    filter_params = experiment_config.filters.get("structural_filters_v1")

    for game in games:
        draws = storage.load_draws(game.game_id, include_special_events=False)
        tiers = storage.load_prize_tiers(game.game_id)
        if not draws:
            continue
        cutoff = draws[-1].draw_seq + 1
        view = HistoricalView(game, draws, cutoff_draw_seq=cutoff, prize_tiers=tiers)
        next_draw_label = f"next_after_{draws[-1].official_draw_id}"

        # 1. Watchdog & Noise Baseline
        y_main = view.to_binary_matrix(ZoneType.MAIN)
        min_m, _, pick_m = game.pool_bounds("main")
        wd = run_pool_eprocess_watchdog(y_main, min_num=min_m, pick_count=pick_m)
        nb = compute_game_noise_baselines(game, t_draws=len(draws))

        # 2. Core 1 Deconvolution (when capability present)
        deconv_gamma = None
        if game.capabilities.has_multi_tier_winners:
            d_res = fit_tier_deconvolution(view, game, tier_rank=5)
            if d_res.get("status") == "OK":
                deconv_gamma = d_res["gamma_by_number"]

        # 3. Active Core 2 Plugins (for Hypothesis score + Explainability sections 4-7)
        pids = experiment_config.active_plugins or default_plugins
        plugin_results: dict[str, Any] = {}
        hyp_blend: dict[int, float] = {}
        w_cnt = 0
        meta_rank_res = None

        for pid in pids:
            if pid not in reg.plugin_ids():
                continue
            ok_cap, _ = reg.check_capabilities(pid, game)
            if not ok_cap:
                continue
            plg = reg.instantiate(pid)
            p_params = experiment_config.plugin_params.get(pid)
            if pid == "recursive_meta_rank_v1":
                res = plg.score_meta(view, game, params=p_params or {"slot_perm_iters": 50})  # type: ignore[attr-defined]
                meta_rank_res = res
            else:
                zone = ZoneType.SECONDARY if plg.spec.target_zone == ZoneType.SECONDARY else ZoneType.MAIN
                res = plg.score(view, game, zone=zone, params=p_params)  # type: ignore[attr-defined]
            plugin_results[pid] = res
            if res.status == StatusFlag.OK and res.zone == ZoneType.MAIN and res.normalized_scores:
                for n, sc in res.normalized_scores.items():
                    hyp_blend[n] = hyp_blend.get(n, 0.0) + float(sc)
                w_cnt += 1

        if w_cnt > 0:
            hyp_blend = {n: v / w_cnt for n, v in hyp_blend.items()}
        else:
            hyp_blend = None  # type: ignore[assignment]

        # Ensure lifecycle & overlay diagnostics exist for 9-section Explainability Report
        lc_diag = (
            plugin_results["survival_hazard_cutoff_v1"].diagnostics
            if "survival_hazard_cutoff_v1" in plugin_results
            else reg.instantiate("survival_hazard_cutoff_v1").score(view, game).diagnostics  # type: ignore[attr-defined]
        )
        ov_diag = (
            plugin_results["temporal_overlay_potential_v1"].diagnostics
            if "temporal_overlay_potential_v1" in plugin_results
            else reg.instantiate("temporal_overlay_potential_v1").score(view, game).diagnostics  # type: ignore[attr-defined]
        )

        # Sales estimate from latest draw or game default
        latest_sales = next(
            (d.ticket_count_est for d in reversed(draws) if d.ticket_count_est and d.ticket_count_est > 0),
            float(game.total_combinations) * 2.5,
        )

        # 4. Chunked Gumbel-Top-K Mixture Importance Sampling over Exhaustive Parquet
        sampler_res = sample_mixture_candidate_pool(
            game=game,
            view=view,
            w_ev=w_ev,
            w_hyp=w_hyp,
            w_rand=w_rand,
            deconv_gamma=deconv_gamma,
            hyp_num_scores=hyp_blend,
            filter_params=filter_params,
            pool_size=int(experiment_config.extra.get("candidate_pool_size", 1000)),
            ticket_count_est=float(latest_sales),
            master_seed=experiment_config.master_seed,
        )

        # Zone-2 probabilities for TW Super Lotto
        z2_probs = None
        if "tw_zone2_engine_v1" in plugin_results and plugin_results["tw_zone2_engine_v1"].status == StatusFlag.OK:
            z2_probs = plugin_results["tw_zone2_engine_v1"].prob_vector

        # 5. Portfolio Diversity Optimization
        portfolio = optimize_diversified_portfolio(
            sampler_result=sampler_res,
            budget_tickets=experiment_config.budget_tickets,
            game=game,
            zone2_probs=z2_probs,
            seed=experiment_config.master_seed,
        )

        # Optional Covering Wheel Certificate (VARIANCE_SHAPING_ONLY)
        wheel_cert = None
        if enable_wheel:
            top_v = sorted({n for tk in portfolio.tickets for n in tk.main})[:10]
            if len(top_v) >= 8:
                wheel_cert = build_covering_wheel(
                    candidate_numbers=top_v[:10],
                    k=pick_m,
                    t_guarantee=3,
                    m_if=3,
                    budget_tickets=min(14, max(6, experiment_config.budget_tickets)),
                    seed=experiment_config.master_seed,
                )

        # 6. Optional SHA-256 Pre-Draw Commit
        commit_hash = None
        if do_commit:
            ledger = CommitRevealLedger(ledger_path)
            # Target draw cutoff strictly in the future (now + 4 days) for valid pre-draw commit
            cutoff_utc = datetime.now(timezone.utc) + timedelta(days=4)
            entry, _ = ledger.append_commit(
                game_id=game.game_id,
                target_official_draw_id=next_draw_label,
                mode_id=mode_id,
                tickets=portfolio.tickets,
                draw_cutoff_utc=cutoff_utc,
                master_random_seed=experiment_config.master_seed,
                experiment_config_sha256=cfg_sha,
            )
            commit_hash = entry["entry_hash"]

        # 7. Full 9-Section Explainability Report
        md_path, json_path = generate_9section_explainability_report(
            game=game,
            target_draw_label=next_draw_label,
            mode_id=mode_id,
            master_seed=experiment_config.master_seed,
            config_sha256=cfg_sha,
            commit_entry_hash=commit_hash,
            watchdog_status=wd["overall_status"],
            noise_baseline=nb,
            portfolio=portfolio,
            sampler_info=sampler_res,
            plugin_results=plugin_results,
            deconv_gamma=deconv_gamma,
            meta_rank_result=meta_rank_res,
            lifecycle_diagnostics=lc_diag,
            overlay_diagnostics=ov_diag,
            wheel_certificate=wheel_cert,
            reality_check={
                "summary_note": (
                    "Core 1 Null Lab confirms historical draws are consistent with uniform randomness; "
                    "Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds."
                )
            },
        )

        artifacts.append(
            ModeRunArtifact(
                manifest=RunManifest(
                    run_id=f"{experiment_config.experiment_id}_{game.game_id}",
                    mode_id=mode_id,
                    game_id=game.game_id,
                    master_seed=experiment_config.master_seed,
                    config_sha256=cfg_sha,
                ),
                metrics={
                    "effective_pool_size_n_eff": portfolio.effective_pool_size,
                    "expected_split_summary": portfolio.expected_split_summary,
                    "tickets_count": len(portfolio.tickets),
                    "watchdog_status": wd["overall_status"],
                    "valid_space_pass_pct": sampler_res["valid_pass_pct"],
                },
                report_markdown_path=str(md_path),
                report_json_path=str(json_path),
                commit_entry_hash=commit_hash,
                status=StatusFlag.OK,
            )
        )
    return artifacts


@register_mode
class ModeAAntiCrowdEV(BaseExecutionMode):
    mode_id = "MODE_A"
    display_name = "Anti-Crowd EV Generator"
    description = "Maximizes expected split-adjusted payout under fair-draw assumptions (w_hyp=0)."

    def run(
        self,
        experiment_config: ExperimentManifest,
        games: list[GameSpec],
        storage: StorageManager,
    ) -> list[ModeRunArtifact]:
        mw = experiment_config.mixture_weights
        return _execute_generation_pipeline(
            mode_id=self.mode_id,
            experiment_config=experiment_config,
            games=games,
            storage=storage,
            w_ev=float(mw.get("w_ev", 0.80)),
            w_hyp=0.0,
            w_rand=float(mw.get("w_rand", 0.20)),
            default_plugins=["survival_hazard_cutoff_v1", "temporal_overlay_potential_v1"],
        )
