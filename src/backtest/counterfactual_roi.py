"""4-Bot Counterfactual Real-Payout ROI Simulator (docs/04 §6, INV-08, v1.2 hardened)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.core.canonical_models import DrawRecord, PrizeTierRecord, StatusFlag
from src.core.game_spec import GameSpec
from src.core.rng_seed import make_rng
from src.truth_core.crowd_ev.split_payout_ev import (
    exact_tier_probability,
    expected_share_poisson,
    jackpot_lift_ratio,
)


def _match_prize_payout(
    ticket_main: tuple[int, ...],
    ticket_sec: int | None,
    draw: DrawRecord,
    game: GameSpec,
    tier_by_code: dict[str, PrizeTierRecord],
    spec_tier_by_code: dict[str, Any],
) -> tuple[str, float]:
    """Compute exact real split-adjusted payout for one virtual ticket.

    Strictly protects fixed-prize tiers from +1 pari-mutuel winner dilution (docs/04 §6)!
    """
    actual_main = set(draw.main_nums_sorted)
    main_hits = len(set(ticket_main) & actual_main)
    actual_sec = draw.secondary_num

    if game.pools.secondary.mode == "independent_pool":
        sec_hit = 1 if (actual_sec is not None and ticket_sec == actual_sec) else 0
        code = f"Z1:{main_hits}+Z2:{sec_hit}"
    else:
        sec_hit = 1 if (actual_sec is not None and actual_sec in set(ticket_main)) else 0
        code = f"{main_hits}+{sec_hit}"

    pt = tier_by_code.get(code)
    sp = spec_tier_by_code.get(code)
    if sp is None and game.pools.secondary.mode == "same_pool_bonus" and sec_hit == 1:
        fb = f"{main_hits}+0"
        pt = tier_by_code.get(fb)
        sp = spec_tier_by_code.get(fb)

    if sp is None:
        return ("NO_PRIZE", 0.0)

    if sp.is_fixed_prize and sp.fixed_prize_local is not None:
        return (sp.tier_label, float(sp.fixed_prize_local))

    if pt is not None:
        if pt.is_fixed_prize and pt.prize_per_winner_local is not None:
            return (sp.tier_label, float(pt.prize_per_winner_local))
        if pt.total_tier_payout_local is not None and pt.winner_count is not None:
            return (sp.tier_label, float(pt.total_tier_payout_local) / float(pt.winner_count + 1))
        if pt.prize_per_winner_local is not None:
            return (sp.tier_label, float(pt.prize_per_winner_local))

    return (sp.tier_label, 0.0)


def _sample_bot_tickets(
    game: GameSpec,
    bot_name: str,
    n_tickets: int,
    rng: np.random.Generator,
    deconv_gamma: dict[int, float] | None,
    fitted_glm_betas: dict[str, float] | None,
    hyp_scores: dict[int, float] | None,
    use_cultural_prior_simulation: bool = False,
) -> list[tuple[tuple[int, ...], int | None, float]]:
    """Sample `n_tickets` using unified calibrated empirical Crowd model (BUG-03 fixed)."""
    min_m, max_m, k = game.pool_bounds("main")
    pool = np.arange(min_m, max_m + 1, dtype=np.int32)
    n_pool = pool.size

    pop_log = np.zeros(n_pool, dtype=np.float64)
    if deconv_gamma:
        # Strictly empirical popularity from deconvolved gamma + fitted GLM scale (NO contradictory magic priors!)
        gamma_scale = float((fitted_glm_betas or {}).get("sum_deconv_gamma", 1.5))
        gamma_scale = max(0.5, min(4.0, gamma_scale))
        b_beta = float((fitted_glm_betas or {}).get("birthday_count", 0.0))
        b_lo, b_hi = game.cultural_crowd_priors.birthday_range
        for i, num in enumerate(pool):
            pop_log[i] = gamma_scale * float(deconv_gamma.get(int(num), 0.0))
            if fitted_glm_betas and (b_lo <= num <= b_hi):
                pop_log[i] += b_beta
    elif use_cultural_prior_simulation:
        b_lo, b_hi = game.cultural_crowd_priors.birthday_range
        lucky = set(game.cultural_crowd_priors.lucky_numbers)
        unlucky = set(game.cultural_crowd_priors.unlucky_numbers)
        for i, num in enumerate(pool):
            if b_lo <= num <= b_hi:
                pop_log[i] += 0.15
            if int(num) in lucky:
                pop_log[i] += 0.10
            if int(num) in unlucky:
                pop_log[i] -= 0.10

    pop_log -= np.mean(pop_log)
    # Normalize ball-level selection intensity while keeping ticket multiplier true to calibrated log-scale
    sd_pop = float(np.std(pop_log))
    sel_z = (pop_log / sd_pop) if sd_pop > 1e-9 else np.zeros_like(pop_log)

    if bot_name == "BOT_CROWD_MIMIC":
        w = np.exp(0.9 * sel_z)
    elif bot_name == "BOT_ANTICROWD_EV":
        w = np.exp(-0.9 * sel_z)
    elif bot_name == "BOT_USER_HYBRID":
        h_vec = np.array([float((hyp_scores or {}).get(int(n), 0.5)) - 0.5 for n in pool])
        w = np.exp(-0.65 * sel_z + 0.8 * h_vec)
    else:
        w = np.ones(n_pool, dtype=np.float64)

    p = w / np.sum(w)
    sec_mode = game.pools.secondary.mode
    if sec_mode == "independent_pool":
        min_s, max_s, _ = game.pool_bounds("secondary")
        sec_pool = np.arange(min_s, max_s + 1, dtype=np.int32)
    else:
        sec_pool = np.array([], dtype=np.int32)

    out: list[tuple[tuple[int, ...], int | None, float]] = []
    for _ in range(n_tickets):
        picked = tuple(sorted(int(x) for x in rng.choice(pool, size=k, replace=False, p=p)))
        sec_v = int(rng.choice(sec_pool)) if sec_pool.size > 0 else None
        m_ticket = float(math.exp(np.clip(sum(pop_log[x - min_m] for x in picked), -3.0, 3.0)))
        out.append((picked, sec_v, m_ticket))
    return out


def run_counterfactual_4bot_roi(
    game: GameSpec,
    eval_draws: list[DrawRecord],
    prize_tiers_by_seq: dict[int, list[PrizeTierRecord]],
    budget_tickets_per_draw: int = 5,
    deconv_gamma: dict[int, float] | None = None,
    fitted_glm_betas: dict[str, float] | None = None,
    hyp_scores: dict[int, float] | None = None,
    master_seed: int = 2026122100,
    semi_synthetic_draws: int = 100_000,
    allow_synthetic_ev_simulation: bool = False,
) -> dict[str, Any]:
    """Replay 4 competing bots across historical draws + 100k Tier-1 Jackpot Split Scenario bootstrap.

    v1.2 Hardening (P0-01): NEVER falls back to synthetic `total_combinations * 2.5` sales when
    empirical sales & multi-tier winner data are absent, unless `allow_synthetic_ev_simulation=True`.
    """
    sales_list = [d.ticket_count_est for d in eval_draws if d.ticket_count_est and d.ticket_count_est > 0]
    has_empirical_sales = len(sales_list) > 0 and game.capabilities.has_multi_tier_winners

    if not has_empirical_sales and not allow_synthetic_ev_simulation:
        return {
            "status": StatusFlag.CROWD_EV_UNAVAILABLE_DEGRADED_METADATA.value,
            "game_id": game.game_id,
            "reason": (
                f"{game.game_id} lacks empirical sales/multi-tier winner data "
                "(sales fill-rate=0%). Synthetic sales fallback blocked per v1.2 P0-01."
            ),
            "budget_tickets_per_draw": budget_tickets_per_draw,
            "realized_historical_replay": None,
            "tier1_jackpot_split_scenario_100k": None,
            "semi_synthetic_100k_bootstrap": None,
        }

    is_synthetic = not has_empirical_sales
    crowd_model_mode = (
        "EMPIRICAL_NB2_GLM_DECONV"
        if (has_empirical_sales and fitted_glm_betas)
        else ("EMPIRICAL_DECONV_ONLY" if has_empirical_sales else "CULTURAL_PRIOR_SIMULATION")
    )
    sim_stamp = "SYNTHETIC_ASSUMPTION_ILLUSTRATIVE_ONLY" if is_synthetic else "EMPIRICAL_SALES_AND_PRIZES"

    bots = ["BOT_CROWD_MIMIC", "BOT_UNIFORM_RANDOM", "BOT_ANTICROWD_EV", "BOT_USER_HYBRID"]
    spec_tier_by_code = {t.match_rule_code: t for t in game.prize_tiers}

    realized: dict[str, dict[str, Any]] = {}
    mean_mult_by_bot: dict[str, float] = {}

    for bot in bots:
        rng = make_rng(master_seed, game.game_id, "roi_bot", bot)
        total_cost = 0.0
        total_payout = 0.0
        tier_hits: dict[str, int] = {}
        mults: list[float] = []

        for d in eval_draws:
            price = d.ticket_unit_price or game.unit_price_for_draw(d.draw_seq)
            pts = prize_tiers_by_seq.get(d.draw_seq, [])
            tier_by_code = {pt.match_rule_code: pt for pt in pts}
            tickets = _sample_bot_tickets(
                game,
                bot,
                budget_tickets_per_draw,
                rng,
                deconv_gamma,
                fitted_glm_betas,
                hyp_scores,
                use_cultural_prior_simulation=is_synthetic,
            )
            for main_t, sec_t, m_tk in tickets:
                total_cost += price
                mults.append(m_tk)
                t_lbl, pay = _match_prize_payout(
                    main_t, sec_t, d, game, tier_by_code, spec_tier_by_code
                )
                total_payout += pay
                if t_lbl != "NO_PRIZE":
                    tier_hits[t_lbl] = tier_hits.get(t_lbl, 0) + 1

        roi_pct = 100.0 * (total_payout - total_cost) / max(1e-9, total_cost)
        mean_m = float(np.mean(mults)) if mults else 1.0
        mean_mult_by_bot[bot] = mean_m
        realized[bot] = {
            "n_draws": len(eval_draws),
            "tickets_played": len(eval_draws) * budget_tickets_per_draw,
            "total_cost_local": round(total_cost, 2),
            "total_payout_local": round(total_payout, 2),
            "net_balance_local": round(total_payout - total_cost, 2),
            "realized_roi_pct": round(roi_pct, 2),
            "mean_crowd_multiplier": round(mean_m, 4),
            "tier_hit_counts": tier_hits,
        }

    unif_ref = max(1e-6, mean_mult_by_bot["BOT_UNIFORM_RANDOM"])
    med_sales = float(np.median(sales_list)) if sales_list else (game.total_combinations * 2.5)
    med_price = game.unit_price_for_draw(eval_draws[-1].draw_seq) if eval_draws else game.unit_price_for_draw(1)
    omega = float(game.total_combinations)
    lam_unif = max(0.25, med_sales / omega)
    total_prize_pool = med_sales * med_price * game.theoretical_payout_ratio

    fixed_ev = sum(
        exact_tier_probability(game, t.match_rule_code) * float(t.fixed_prize_local)
        for t in game.prize_tiers
        if t.is_fixed_prize and t.fixed_prize_local is not None
    )
    pm_pool = max(0.0, total_prize_pool - med_sales * fixed_ev)
    p1 = exact_tier_probability(game, game.prize_tiers[0].match_rule_code)
    t1_share = (game.prize_tiers[0].pari_mutuel_share_pct or 75.0) / 100.0
    jp_pool = pm_pool * t1_share
    other_pm_ev = (pm_pool * (1.0 - t1_share)) / max(1.0, med_sales)

    rng_boot = make_rng(master_seed, game.game_id, "semi_synth_100k")
    semi_synth: dict[str, Any] = {}
    for bot in bots:
        m_rel = mean_mult_by_bot[bot] / unif_ref
        lam_b = max(1e-4, lam_unif * m_rel)
        k_other = rng_boot.poisson(lam_b, size=semi_synthetic_draws)
        mean_share = float(np.mean(1.0 / (1.0 + k_other)))
        exact_share = float(expected_share_poisson(lam_b))
        jp_lift = float(jackpot_lift_ratio(lam_b, lam_unif))
        ev_t1 = p1 * jp_pool * mean_share
        ev_total = fixed_ev + other_pm_ev + ev_t1
        abs_roi_pct = 100.0 * (ev_total / max(1e-9, med_price) - 1.0)
        semi_synth[bot] = {
            "relative_crowd_multiplier": round(m_rel, 4),
            "expected_co_winners_lam": round(lam_b, 4),
            "jackpot_expected_share_100k_mc": round(mean_share, 5),
            "jackpot_expected_share_exact": round(exact_share, 5),
            "relative_jackpot_share_lift_pct": round((jp_lift - 1.0) * 100.0, 2),
            "expected_return_per_unit": round(ev_total / max(1e-9, med_price), 4),
            "absolute_expected_roi_pct": round(abs_roi_pct, 2),
            "expected_roi_pct": round(abs_roi_pct, 2),
        }

    return {
        "status": StatusFlag.OK.value,
        "simulation_label": sim_stamp,
        "crowd_model_mode": crowd_model_mode,
        "scenario_note": "Tier-1 Jackpot Split Scenario (100k Poisson Co-Winner Bootstrap)",
        "game_id": game.game_id,
        "budget_tickets_per_draw": budget_tickets_per_draw,
        "median_sales_tickets_used": round(med_sales, 1),
        "lam_unif_used": round(lam_unif, 4),
        "realized_historical_replay": realized,
        "tier1_jackpot_split_scenario_100k": semi_synth,
        "semi_synthetic_100k_bootstrap": semi_synth,
    }
