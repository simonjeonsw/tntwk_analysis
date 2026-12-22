"""Synthetic Uniform & Controlled Bias-Injection Placebo Generator (docs/03 §1.1, INV-07, v1.2)."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec
from src.core.rng_seed import make_rng


def exact_without_replacement_marginal_p(
    n_pool: int, pick_count: int, target_weight: float
) -> float:
    """Exact marginal inclusion probability of ball 1 under weighted without-replacement sampling.

    When ball 1 has weight `w` and the remaining (N-1) balls have weight 1, the probability of
    NOT selecting ball 1 in `k` sequential draws without replacement is exactly:
        prod_{j=0}^{k-1} (N - 1 - j) / (w + N - 1 - j).
    """
    w = max(1e-9, float(target_weight))
    q_not_picked = 1.0
    for j in range(pick_count):
        rem = float(n_pool - 1 - j)
        q_not_picked *= rem / (w + rem)
    return float(1.0 - q_not_picked)


def solve_weight_for_target_marginal_lift(
    n_pool: int, pick_count: int, target_delta_p: float
) -> tuple[float, float]:
    """Solve for sampling weight `w = 1 + delta_w` yielding exact realized marginal lift `p0 * (1 + target_delta_p)`.

    Returns: (target_weight, realized_marginal_p)
    """
    p0 = pick_count / float(n_pool)
    p_target = min(0.999, max(1e-6, p0 * (1.0 + float(target_delta_p))))
    if abs(p_target - p0) < 1e-12:
        return 1.0, p0

    lo, hi = 1e-6, 1.0
    if p_target > p0:
        lo, hi = 1.0, 2.0
        while exact_without_replacement_marginal_p(n_pool, pick_count, hi) < p_target and hi < 1e6:
            hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if exact_without_replacement_marginal_p(n_pool, pick_count, mid) < p_target:
            lo = mid
        else:
            hi = mid
    w_sol = 0.5 * (lo + hi)
    return float(w_sol), exact_without_replacement_marginal_p(n_pool, pick_count, w_sol)


def generate_placebo_history(
    game: GameSpec,
    real_dates: list[date],
    master_seed: int,
    stream_idx: int = 0,
    bias_config: dict[str, Any] | None = None,
) -> list[DrawRecord]:
    """Generate a synthetic uniform (or controlled biased) history matching exact T and draw dates.

    Supported bias_config types (docs/03 §1.2):
      - {"type": "single_ball", "target_num": int, "delta": float, "exact_marginal_lift": bool}
      - {"type": "zone2_bias", "target_num": int, "delta": float}
      - {"type": "draw_order_pos1", "target_num": int, "delta": float}
      - {"type": "lag1_carryover", "delta": float}
    """
    rng = make_rng(master_seed, game.game_id, "placebo", stream_idx, str(bias_config or "null"))
    min_m, max_m, pick_m = game.pool_bounds("main")
    main_pool = np.arange(min_m, max_m + 1, dtype=np.int32)
    n_main = len(main_pool)

    sec_enabled = game.pools.secondary.enabled
    sec_mode = game.pools.secondary.mode
    if sec_enabled and sec_mode == "independent_pool":
        min_s, max_s, _ = game.pool_bounds("secondary")
        sec_pool = np.arange(min_s, max_s + 1, dtype=np.int32)
    else:
        sec_pool = np.array([], dtype=np.int32)

    b_type = (bias_config or {}).get("type")
    b_target = (bias_config or {}).get("target_num")
    b_delta = float((bias_config or {}).get("delta", 0.0))
    exact_marginal = bool((bias_config or {}).get("exact_marginal_lift", False))

    base_weights = np.ones(n_main, dtype=np.float64)
    if b_type == "single_ball" and b_target is not None:
        if exact_marginal:
            w_sol, _ = solve_weight_for_target_marginal_lift(n_main, pick_m, b_delta)
            base_weights[int(b_target) - min_m] = w_sol
        else:
            base_weights[int(b_target) - min_m] = max(1e-6, 1.0 + b_delta)

    sec_probs = None
    if len(sec_pool) > 0:
        sec_probs = np.full(len(sec_pool), 1.0 / len(sec_pool), dtype=np.float64)
        if b_type == "zone2_bias" and b_target is not None:
            idx = int(b_target) - int(sec_pool[0])
            p_star = min(0.99, max(1e-6, (1.0 / len(sec_pool)) * (1.0 + b_delta)))
            rem = (1.0 - p_star) / (len(sec_pool) - 1)
            sec_probs[:] = rem
            sec_probs[idx] = p_star

    draws: list[DrawRecord] = []
    prev_main: set[int] = set()

    for seq, dt in enumerate(real_dates, start=1):
        w = base_weights.copy()
        if b_type == "lag1_carryover" and prev_main:
            for prev_n in prev_main:
                w[prev_n - min_m] *= max(1e-6, 1.0 + b_delta)

        if b_type == "draw_order_pos1" and b_target is not None:
            w1 = np.ones(n_main, dtype=np.float64)
            if exact_marginal:
                p_star1 = min(0.99, max(1e-6, (1.0 / n_main) * (1.0 + b_delta)))
                w1[:] = (1.0 - p_star1) / (n_main - 1)
                w1[int(b_target) - min_m] = p_star1
            else:
                w1[int(b_target) - min_m] = max(1e-6, 1.0 + b_delta)
            first_ball = int(rng.choice(main_pool, p=w1 / w1.sum()))
            rem_pool = main_pool[main_pool != first_ball]
            rest = rng.choice(rem_pool, size=pick_m - 1, replace=False)
            draw_order = tuple([first_ball] + [int(x) for x in rest])
        else:
            p_vec = w / w.sum()
            picked = rng.choice(main_pool, size=pick_m, replace=False, p=p_vec)
            draw_order = tuple(int(x) for x in picked)

        main_sorted = tuple(sorted(draw_order))
        prev_main = set(main_sorted)

        sec_num: int | None = None
        if sec_enabled:
            if sec_mode == "same_pool_bonus":
                avail = main_pool[~np.isin(main_pool, main_sorted)]
                sec_num = int(rng.choice(avail))
            elif sec_mode == "independent_pool" and sec_probs is not None:
                sec_num = int(rng.choice(sec_pool, p=sec_probs))

        draws.append(
            DrawRecord(
                game_id=game.game_id,
                draw_seq=seq,
                official_draw_id=f"PLACEBO_{stream_idx}_{seq}",
                draw_date=dt,
                era_regime="PLACEBO_SYNTHETIC",
                main_nums_sorted=main_sorted,
                main_nums_draw_order=draw_order if game.capabilities.has_draw_order else None,
                secondary_num=sec_num,
                is_special_event=False,
                source_tier="SYNTHETIC_PLACEBO",
            )
        )
    return draws


def phipson_smyth_pvalue(
    real_metric: float, placebo_metrics: list[float] | np.ndarray, higher_is_better: bool = True
) -> float:
    """Exact Phipson-Smyth (2010) permutation/placebo empirical p-value: (1 + count) / (1 + B)."""
    arr = np.asarray(placebo_metrics, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    if higher_is_better:
        exceed = int(np.sum(arr >= real_metric))
    else:
        exceed = int(np.sum(arr <= real_metric))
    return float((1 + exceed) / (1 + arr.size))
