"""MODE_A: Anti-Crowd EV Generator & Shared Generation Pipeline (docs/01 §2, v1.2 hardened)."""

from __future__ import annotations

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
from src.core.provenance import compute_data_snapshot_sha256, compute_env_hash, get_git_commit_sha
from src.core.registry import PluginRegistry, register_mode
from src.core.storage import StorageManager
from src.generator.commit_ledger import CommitRevealLedger, sha256_canonical
from src.generator.explainability import generate_9section_explainability_report
from src.generator.importance_sampler import sample_mixture_candidate_pool
from src.generator.portfolio_optimizer import (
    build_covering_wheel,
    build_wheel_portfolio,
    optimize_diversified_portfolio,
)
from src.modes.base_mode import BaseExecutionMode
from src.strategies.base import (
    BaseCombinationScorer,
    BaseHardFilter,
    BaseMetaRanker,
    BaseNumberScorer,
)
from src.truth_core.crowd_ev.poisson_crowd_model import fit_tier1_crowd_glm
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
    git_sha = get_git_commit_sha()
    data_sha = compute_data_snapshot_sha256(storage.db_path)
    env_sha = compute_env_hash()
    artifacts: list[ModeRunArtifact] = []

    do_commit = bool(experiment_config.extra.get("commit_to_ledger", False))
    ledger_path = experiment_config.extra.get("ledger_path", "data/ledger/commit_ledger.jsonl")
    enable_wheel = bool(experiment_config.extra.get("enable_wheel", False))
    wheel_mode = str(experiment_config.extra.get("wheel_mode", "replace_portfolio"))
    wheel_v = int(experiment_config.extra.get("wheel_v", 10))
    filter_params = experiment_config.filters.get("structural_filters_v1")
    allow_synth = bool(
        experiment_config.allow_synthetic_ev_simulation
        or experiment_config.extra.get("allow_synthetic_ev_simulation", False)
    )

    for game in games:
        draws = storage.load_draws(game.game_id, include_special_events=False)
        tiers = storage.load_prize_tiers(game.game_id)
        if not draws:
            continue
        cutoff = draws[-1].draw_seq + 1
        view = HistoricalView(game, draws, cutoff_draw_seq=cutoff, prize_tiers=tiers)

        # BUG-01 & P1-07 fix: Exact next official_draw_id, date estimate, and real UTC cutoff!
        next_draw_id, next_draw_dt, draw_cutoff_utc = game.next_draw_schedule(
            draws[-1].official_draw_id, draws[-1].draw_date
        )

        # 1. Watchdog & Noise Baseline
        y_main = view.to_binary_matrix(ZoneType.MAIN)
        min_m, max_m, pick_m = game.pool_bounds("main")
        wd = run_pool_eprocess_watchdog(y_main, min_num=min_m, pick_count=pick_m)
        nb = compute_game_noise_baselines(game, t_draws=len(draws))

        # 2. Core 1 Empirical Sales, Deconvolution & NB2 GLM (P0-01 & BUG-03 fix)
        latest_sales = next(
            (d.ticket_count_est for d in reversed(draws) if d.ticket_count_est and d.ticket_count_est > 0),
            None,
        )
        has_empirical_crowd_ev = bool(
            game.capabilities.has_multi_tier_winners and latest_sales is not None
        )

        if mode_id == "MODE_A" and not has_empirical_crowd_ev and not allow_synth:
            artifacts.append(
                ModeRunArtifact(
                    manifest=RunManifest(
                        run_id=f"{experiment_config.experiment_id}_{game.game_id}",
                        mode_id=mode_id,
                        game_id=game.game_id,
                        master_seed=experiment_config.master_seed,
                        config_sha256=cfg_sha,
                        data_snapshot_sha256=data_sha,
                        git_commit_sha=git_sha,
                        env_hash=env_sha,
                    ),
                    metrics={
                        "reason": (
                            f"{game.game_id} lacks empirical sales/multi-tier winner data "
                            "(sales fill-rate=0%). MODE_A blocked per v1.2 P0-01 unless "
                            "allow_synthetic_ev_simulation=true."
                        ),
                        "target_official_draw_id": next_draw_id,
                        "target_draw_date_est": next_draw_dt.isoformat(),
                        "watchdog_status": wd["overall_status"],
                    },
                    status=StatusFlag.CROWD_EV_UNAVAILABLE_DEGRADED_METADATA,
                )
            )
            continue

        deconv_gamma = None
        fitted_glm_betas = None
        if has_empirical_crowd_ev:
            d_res = fit_tier_deconvolution(view, game, tier_rank=5)
            if d_res.get("status") == StatusFlag.OK.value:
                deconv_gamma = d_res["gamma_by_number"]
            glm_res = fit_tier1_crowd_glm(view, game, use_strict_oot_deconv=True)
            if glm_res.get("status") == StatusFlag.OK.value:
                fitted_glm_betas = glm_res.get("raw_betas")

        # Auto-zero w_ev in MODE_C when empirical Crowd-EV is unavailable (P0-01)
        eff_w_ev, eff_w_hyp, eff_w_rand = float(w_ev), float(w_hyp), float(w_rand)
        degraded_banner: str | None = None
        if eff_w_ev > 0.0 and not has_empirical_crowd_ev:
            if allow_synth:
                degraded_banner = (
                    f"SYNTHETIC_ASSUMPTION_ILLUSTRATIVE_ONLY: {game.game_id} lacks empirical sales/prize-tier "
                    "metadata; running under CULTURAL_PRIOR_SIMULATION because allow_synthetic_ev_simulation=true."
                )
            else:
                eff_w_ev = 0.0
                rem = eff_w_hyp + eff_w_rand
                if rem > 0.0:
                    eff_w_hyp, eff_w_rand = eff_w_hyp / rem, eff_w_rand / rem
                else:
                    eff_w_hyp, eff_w_rand = 0.0, 1.0
                degraded_banner = (
                    f"CROWD_EV_UNAVAILABLE_DEGRADED_METADATA: {game.game_id} lacks empirical sales/multi-tier "
                    f"winner data. Automatically set w_ev=0.0 and renormalized (w_hyp={eff_w_hyp:.2f}, w_rand={eff_w_rand:.2f})."
                )

        # 3. Active Core 2 Plugins — Interface-Aware Dispatch + Custom plugin_weights (BUG-04 fix!)
        pids = experiment_config.active_plugins or default_plugins
        plugin_weights = experiment_config.plugin_weights or {}
        plugin_results: dict[str, Any] = {}
        hyp_blend_acc: dict[int, float] = {}
        hyp_weight_sum = 0.0
        combo_scorers: list[tuple[Any, float, dict[str, Any] | None]] = []
        meta_rank_res = None

        for pid in pids:
            if pid not in reg.plugin_ids():
                continue
            ok_cap, _ = reg.check_capabilities(pid, game)
            if not ok_cap:
                continue
            plg = reg.instantiate(pid)
            p_params = experiment_config.plugin_params.get(pid)
            p_weight = float(plugin_weights.get(pid, 1.0))
            if p_weight <= 0.0:
                continue

            if isinstance(plg, BaseHardFilter):
                continue
            elif isinstance(plg, BaseCombinationScorer):
                combo_scorers.append((plg, p_weight, p_params))
                continue
            elif isinstance(plg, BaseMetaRanker):
                res = plg.score_meta(view, game, params=p_params or {"slot_perm_iters": 50})
                meta_rank_res = res
            elif isinstance(plg, BaseNumberScorer):
                zone = ZoneType.SECONDARY if plg.spec.target_zone == ZoneType.SECONDARY else ZoneType.MAIN
                res = plg.score(view, game, zone=zone, params=p_params)
            else:
                continue

            plugin_results[pid] = res
            if res.status == StatusFlag.OK and res.zone == ZoneType.MAIN and res.normalized_scores:
                for n, sc in res.normalized_scores.items():
                    hyp_blend_acc[n] = hyp_blend_acc.get(n, 0.0) + p_weight * float(sc)
                hyp_weight_sum += p_weight

        hyp_blend: dict[int, float] | None = (
            {n: v / hyp_weight_sum for n, v in hyp_blend_acc.items()} if hyp_weight_sum > 0.0 else None
        )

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

        # 4. Chunked Gumbel-Top-K Mixture Importance Sampling over Exhaustive Parquet
        sampler_res = sample_mixture_candidate_pool(
            game=game,
            view=view,
            w_ev=eff_w_ev,
            w_hyp=eff_w_hyp,
            w_rand=eff_w_rand,
            deconv_gamma=deconv_gamma,
            fitted_glm_betas=fitted_glm_betas,
            hyp_num_scores=hyp_blend,
            combo_scorers=combo_scorers or None,
            filter_params=filter_params,
            pool_size=int(experiment_config.extra.get("candidate_pool_size", 1000)),
            ticket_count_est=latest_sales,
            allow_synthetic_ev_simulation=allow_synth,
            master_seed=experiment_config.master_seed,
        )

        z2_probs = None
        if "tw_zone2_engine_v1" in plugin_results and plugin_results["tw_zone2_engine_v1"].status == StatusFlag.OK:
            z2_probs = plugin_results["tw_zone2_engine_v1"].prob_vector

        # 5. Portfolio Diversity Optimization & Optional Covering Wheel (BUG-04 fix!)
        portfolio = optimize_diversified_portfolio(
            sampler_result=sampler_res,
            budget_tickets=experiment_config.budget_tickets,
            game=game,
            zone2_probs=z2_probs,
            seed=experiment_config.master_seed,
        )

        wheel_cert = None
        if enable_wheel:
            # Rank all numbers in pool by composite score (NOT sorted(set)[:10]!)
            pool_nums = list(range(min_m, max_m + 1))
            composite: dict[int, float] = {}
            for n in pool_nums:
                sc_h = float(hyp_blend.get(n, 0.5)) if hyp_blend else 0.5
                sc_ev = -float(deconv_gamma.get(n, 0.0)) * 5.0 if deconv_gamma else 0.0
                composite[n] = eff_w_hyp * sc_h + eff_w_ev * sc_ev + 0.001 * sc_h
            top_v = [n for n, _ in sorted(composite.items(), key=lambda kv: (-kv[1], kv[0]))[:wheel_v]]
            if len(top_v) >= max(pick_m + 1, 8):
                wheel_cert = build_covering_wheel(
                    candidate_numbers=top_v,
                    k=pick_m,
                    t_guarantee=int(experiment_config.extra.get("wheel_t", 3)),
                    m_if=int(experiment_config.extra.get("wheel_m", 3)),
                    budget_tickets=experiment_config.budget_tickets,
                    seed=experiment_config.master_seed,
                )
                if wheel_mode == "replace_portfolio":
                    portfolio = build_wheel_portfolio(
                        wheel_cert=wheel_cert,
                        game=game,
                        lam_unif=float(sampler_res["lam_unif"]),
                        effective_pool_size=portfolio.effective_pool_size,
                        deconv_gamma=deconv_gamma,
                        fitted_glm_betas=fitted_glm_betas,
                        mean_m_norm=float(sampler_res.get("mean_m_norm", 1.0)),
                        crowd_model_mode=str(sampler_res.get("crowd_model_mode", "")),
                        zone2_probs=z2_probs,
                        seed=experiment_config.master_seed,
                    )

        # 6. Optional Fail-Closed SHA-256 Pre-Draw Commit with Real Cutoff & Real Provenance
        commit_hash = None
        if do_commit:
            ledger = CommitRevealLedger(ledger_path)
            privacy_mode = str(experiment_config.extra.get("privacy_mode", "PLAINTEXT"))
            entry, _ = ledger.append_commit(
                game_id=game.game_id,
                target_official_draw_id=next_draw_id,
                target_draw_date_est=next_draw_dt.isoformat(),
                mode_id=mode_id,
                tickets=portfolio.tickets,
                draw_cutoff_utc=draw_cutoff_utc,
                master_random_seed=experiment_config.master_seed,
                experiment_config_sha256=cfg_sha,
                data_snapshot_sha256=data_sha,
                git_commit_sha=git_sha,
                env_hash=env_sha,
                privacy_mode=privacy_mode,  # type: ignore[arg-type]
            )
            commit_hash = entry["entry_hash"]

        # 7. Full 9-Section Explainability Report
        md_path, json_path = generate_9section_explainability_report(
            game=game,
            target_draw_label=next_draw_id,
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
                "degraded_ev_banner": degraded_banner,
                "target_draw_date_est": next_draw_dt.isoformat(),
                "draw_cutoff_utc": draw_cutoff_utc.isoformat(),
                "crowd_model_mode": sampler_res["crowd_model_mode"],
                "summary_note": (
                    "Core 1 Null Lab confirms historical draws are consistent with uniform randomness; "
                    "Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds."
                ),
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
                    data_snapshot_sha256=data_sha,
                    git_commit_sha=git_sha,
                    env_hash=env_sha,
                ),
                metrics={
                    "target_official_draw_id": next_draw_id,
                    "target_draw_date_est": next_draw_dt.isoformat(),
                    "draw_cutoff_utc": draw_cutoff_utc.isoformat(),
                    "crowd_model_mode": sampler_res["crowd_model_mode"],
                    "mixture_weights_effective": sampler_res["mixture_weights"],
                    "effective_pool_size_n_eff": portfolio.effective_pool_size,
                    "expected_split_summary": portfolio.expected_split_summary,
                    "tickets_count": len(portfolio.tickets),
                    "combo_scorers_active": [p.spec.plugin_id for p, _, _ in combo_scorers],
                    "wheel_applied": bool(wheel_cert and wheel_mode == "replace_portfolio"),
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
