"""Exact Split-Payout Expected Share & Multi-Tier Pari-Mutuel EV Formula (docs/04 §2, INV-08, v1.2)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from src.core.game_spec import GameSpec


def expected_share_poisson(lam: float | np.ndarray) -> float | np.ndarray:
    """Exact E[1 / (1 + K)] for K ~ Poisson(lam) = (1 - exp(-lam)) / lam.

    Uses smooth Taylor expansion 1 - lam/2 + lam^2/6 for |lam| < 1e-6 so limit -> 1.0 cleanly.
    """
    if isinstance(lam, np.ndarray):
        arr = np.maximum(0.0, lam.astype(np.float64))
        small = arr < 1e-6
        safe = np.where(small, 1.0, arr)
        exact = -np.expm1(-safe) / safe
        taylor = 1.0 - 0.5 * arr + (arr * arr) / 6.0
        return np.where(small, taylor, exact)

    val = max(0.0, float(lam))
    if val < 1e-6:
        return 1.0 - 0.5 * val + (val * val) / 6.0
    return float(-math.expm1(-val) / val)


def jackpot_lift_ratio(
    lam_combo: float | np.ndarray, lam_unif: float
) -> float | np.ndarray:
    """Relative jackpot share lift vs uniform random ticket."""
    base_share = float(expected_share_poisson(lam_unif))
    combo_share = expected_share_poisson(lam_combo)
    return combo_share / max(1e-12, base_share)


def exact_tier_probability(game: GameSpec, match_rule_code: str) -> float:
    """Compute exact mathematical hit probability for any canonical match_rule_code."""
    min_m, max_m, k = game.pool_bounds("main")
    n = max_m - min_m + 1
    total_main = math.comb(n, k)

    code = match_rule_code.strip()
    if code.startswith("Z1:"):
        parts = code.split("+")
        m_hits = int(parts[0].split(":")[1])
        z2_hit = int(parts[1].split(":")[1])
        min_s, max_s, _ = game.pool_bounds("secondary")
        n_sec = max_s - min_s + 1
        p_main = math.comb(k, m_hits) * math.comb(n - k, k - m_hits) / total_main
        p_sec = (1.0 / n_sec) if z2_hit == 1 else ((n_sec - 1.0) / n_sec)
        return float(p_main * p_sec)

    if "+" in code:
        m_str, b_str = code.split("+", 1)
        m_hits = int(m_str)
        b_hit = int(b_str)
        if m_hits == k:
            return float(1.0 / total_main)
        if game.pools.secondary.enabled and game.pools.secondary.mode == "same_pool_bonus":
            if b_hit == 1:
                return float(
                    math.comb(k, m_hits)
                    * math.comb(n - k - 1, k - m_hits - 1)
                    / total_main
                )
            else:
                if m_hits == k - 1:
                    return float(
                        math.comb(k, m_hits)
                        * math.comb(n - k - 1, k - m_hits)
                        / total_main
                    )
                has_m_plus_1 = any(
                    t.match_rule_code == f"{m_hits}+1" for t in game.prize_tiers
                )
                if has_m_plus_1:
                    return float(
                        math.comb(k, m_hits)
                        * math.comb(n - k - 1, k - m_hits)
                        / total_main
                    )
                return float(
                    math.comb(k, m_hits) * math.comb(n - k, k - m_hits) / total_main
                )
        return float(math.comb(k, m_hits) * math.comb(n - k, k - m_hits) / total_main)

    raise ValueError(f"Unsupported match_rule_code: '{match_rule_code}'")


def _neighbor_tier_multiplier(
    combo_nums: tuple[int, ...] | None,
    match_k: int,
    k_pick: int,
    crowd_multiplier: float,
    deconv_gamma: dict[int, float] | None,
) -> float:
    """Compute pari-mutuel neighbor-tier popularity multiplier using deconvolved gamma when available."""
    if match_k >= k_pick:
        return max(1e-6, float(crowd_multiplier))
    if combo_nums is not None and deconv_gamma is not None and 0 < match_k < k_pick:
        # Average deconvolved popularity multiplier over all m-subsets of the winning ticket
        sub_mults = [
            math.exp(sum(float(deconv_gamma.get(x, 0.0)) for x in sub))
            for sub in itertools.combinations(combo_nums, match_k)
        ]
        return max(1e-6, float(np.mean(sub_mults)))
    damp = (match_k / float(k_pick)) ** 2
    return max(1e-6, float(crowd_multiplier) ** damp)


def compute_ticket_ev_summary(
    game: GameSpec,
    crowd_multiplier: float,
    ticket_count_est: float,
    tier_pools_local: dict[int, float],
    unit_price: float,
    combo_nums: tuple[int, ...] | None = None,
    deconv_gamma: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Compute Relative Jackpot Share Lift (%), Multi-Tier Split EV Lift (%), & Honest Absolute ROI (INV-08)."""
    omega = float(game.total_combinations)
    lam_unif = max(1e-9, (ticket_count_est - 1.0) / omega)
    lam_combo = max(1e-9, lam_unif * max(1e-6, crowd_multiplier))
    k_pick = game.pools.main.pick_count

    ev_combo = 0.0
    ev_unif = 0.0
    tier_breakdown: list[dict[str, Any]] = []

    for tier in game.prize_tiers:
        p_r = exact_tier_probability(game, tier.match_rule_code)
        if tier.is_fixed_prize and tier.fixed_prize_local is not None:
            t_ev = p_r * tier.fixed_prize_local
            ev_combo += t_ev
            ev_unif += t_ev
            tier_breakdown.append(
                {
                    "tier_rank": tier.tier_rank,
                    "tier_label": tier.tier_label,
                    "is_fixed": True,
                    "ev_combo_local": round(t_ev, 4),
                    "ev_unif_local": round(t_ev, 4),
                }
            )
        else:
            pool_r = float(tier_pools_local.get(tier.tier_rank, 0.0))
            if pool_r <= 0.0:
                continue
            lam_r_unif = max(1e-9, (ticket_count_est - 1.0) * p_r)
            match_k = int(tier.match_rule_code.split("+")[0].replace("Z1:", ""))
            m_r = _neighbor_tier_multiplier(combo_nums, match_k, k_pick, crowd_multiplier, deconv_gamma)
            lam_r_combo = max(1e-9, lam_r_unif * m_r)
            t_ev_c = p_r * pool_r * float(expected_share_poisson(lam_r_combo))
            t_ev_u = p_r * pool_r * float(expected_share_poisson(lam_r_unif))
            ev_combo += t_ev_c
            ev_unif += t_ev_u
            tier_breakdown.append(
                {
                    "tier_rank": tier.tier_rank,
                    "tier_label": tier.tier_label,
                    "is_fixed": False,
                    "tier_crowd_mult": round(m_r, 4),
                    "ev_combo_local": round(t_ev_c, 4),
                    "ev_unif_local": round(t_ev_u, 4),
                }
            )

    jp_lift = float(jackpot_lift_ratio(lam_combo, lam_unif))
    rel_jp_lift_pct = (jp_lift - 1.0) * 100.0
    rel_ev_lift_pct = 100.0 * (ev_combo - ev_unif) / ev_unif if ev_unif > 0 else 0.0
    abs_roi_pct = 100.0 * (ev_combo / max(1e-9, unit_price) - 1.0)

    return {
        "crowd_multiplier": round(float(crowd_multiplier), 4),
        "lambda_unif": round(lam_unif, 4),
        "lambda_combo": round(lam_combo, 4),
        "jackpot_lift_ratio": round(jp_lift, 4),
        "relative_jackpot_share_lift_pct": round(rel_jp_lift_pct, 2),
        "relative_multi_tier_ev_lift_pct": round(rel_ev_lift_pct, 2),
        "relative_ev_lift_pct": round(rel_ev_lift_pct, 2),
        "ev_combo_local": round(ev_combo, 2),
        "ev_unif_local": round(ev_unif, 2),
        "absolute_ev_ratio_to_price": round(ev_combo / max(1e-9, unit_price), 4),
        "absolute_expected_roi_pct": round(abs_roi_pct, 2),
        "is_positive_absolute_ev": bool(ev_combo > unit_price),
        "tier_breakdown": tier_breakdown,
    }
