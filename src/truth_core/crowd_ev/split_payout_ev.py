"""Exact Split-Payout Expected Share & Multi-Tier EV Formula (docs/04 §2, INV-08)."""

from __future__ import annotations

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
    # Dual-pool format: "Z1:m+Z2:b"
    if code.startswith("Z1:"):
        parts = code.split("+")
        m_hits = int(parts[0].split(":")[1])
        z2_hit = int(parts[1].split(":")[1])
        min_s, max_s, _ = game.pool_bounds("secondary")
        n_sec = max_s - min_s + 1
        p_main = math.comb(k, m_hits) * math.comb(n - k, k - m_hits) / total_main
        p_sec = (1.0 / n_sec) if z2_hit == 1 else ((n_sec - 1.0) / n_sec)
        return float(p_main * p_sec)

    # Single-pool + same-pool bonus format: "m+b" (b in {0, 1})
    if "+" in code:
        m_str, b_str = code.split("+", 1)
        m_hits = int(m_str)
        b_hit = int(b_str)
        if m_hits == k:
            return float(1.0 / total_main)
        if game.pools.secondary.enabled and game.pools.secondary.mode == "same_pool_bonus":
            if b_hit == 1:
                # Choose m from k winning main, 1 bonus ball, remaining k-m-1 from N-k-1
                return float(
                    math.comb(k, m_hits)
                    * math.comb(n - k - 1, k - m_hits - 1)
                    / total_main
                )
            else:
                # Choose m from k winning main, remaining k-m from N-k-1 (excluding bonus)
                # Note: for KR 5+0 (3rd tier), 4+0 (4th), 3+0 (5th), matching bonus doesn't elevate 4+1 or 3+1
                if m_hits == k - 1:
                    return float(
                        math.comb(k, m_hits)
                        * math.comb(n - k - 1, k - m_hits)
                        / total_main
                    )
                # Check if game has a separate m+1 bonus tier (e.g., TW649 has 4+1, 3+1, 2+1)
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


def compute_ticket_ev_summary(
    game: GameSpec,
    crowd_multiplier: float,
    ticket_count_est: float,
    tier_pools_local: dict[int, float],
    unit_price: float,
) -> dict[str, Any]:
    """Compute both Relative EV Lift (%) and Honest Absolute EV per Ticket (INV-08)."""
    omega = float(game.total_combinations)
    lam_unif = max(1e-9, (ticket_count_est - 1.0) / omega)
    lam_combo = max(1e-9, lam_unif * max(1e-6, crowd_multiplier))

    ev_combo = 0.0
    ev_unif = 0.0
    for tier in game.prize_tiers:
        p_r = exact_tier_probability(game, tier.match_rule_code)
        if tier.is_fixed_prize and tier.fixed_prize_local is not None:
            ev_combo += p_r * tier.fixed_prize_local
            ev_unif += p_r * tier.fixed_prize_local
        else:
            pool_r = float(tier_pools_local.get(tier.tier_rank, 0.0))
            if pool_r <= 0.0:
                continue
            # Scale expected competing winners for tier r using probability p_r * S_t
            lam_r_unif = max(1e-9, (ticket_count_est - 1.0) * p_r)
            # Partial-match tiers dilute popularity toward 1.0 smoothly (power exponent by match fraction)
            match_k = int(tier.match_rule_code.split("+")[0].replace("Z1:", ""))
            damp = (match_k / float(game.pools.main.pick_count)) ** 2
            m_r = max(1e-6, float(crowd_multiplier) ** damp)
            lam_r_combo = max(1e-9, lam_r_unif * m_r)
            ev_combo += p_r * pool_r * float(expected_share_poisson(lam_r_combo))
            ev_unif += p_r * pool_r * float(expected_share_poisson(lam_r_unif))

    jp_lift = float(jackpot_lift_ratio(lam_combo, lam_unif))
    rel_ev_lift_pct = (
        100.0 * (ev_combo - ev_unif) / ev_unif if ev_unif > 0 else 0.0
    )
    return {
        "crowd_multiplier": round(float(crowd_multiplier), 4),
        "lambda_unif": round(lam_unif, 4),
        "lambda_combo": round(lam_combo, 4),
        "jackpot_lift_ratio": round(jp_lift, 4),
        "ev_combo_local": round(ev_combo, 2),
        "ev_unif_local": round(ev_unif, 2),
        "absolute_ev_ratio_to_price": round(ev_combo / max(1e-9, unit_price), 4),
        "relative_ev_lift_pct": round(rel_ev_lift_pct, 2),
        "is_positive_absolute_ev": bool(ev_combo > unit_price),
    }
