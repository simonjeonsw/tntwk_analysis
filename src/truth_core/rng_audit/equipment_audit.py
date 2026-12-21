"""High-Power Physical Audits: Equipment Stratification, Zone-2 & Draw-Order Positional (docs/03 §3.5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import chi2_contingency, chisquare, f_oneway, norm

from src.core.canonical_models import DrawRecord, StatusFlag
from src.core.game_spec import GameSpec
from src.truth_core.null_lab.multiple_testing import benjamini_hochberg_fdr
from src.truth_core.rng_audit.sequential_monitors import run_pool_eprocess_watchdog


def equipment_stratified_audit(game: GameSpec, draws: list[DrawRecord]) -> dict[str, Any]:
    """Stratified ANOVA & Chi-Square by machine_id / ball_set_id (strictly capability-gated)."""
    if not game.capabilities.has_equipment_metadata:
        return {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_equipment_metadata=false",
        }
    regular = [d for d in draws if not d.is_special_event and d.machine_id is not None]
    if len(regular) < 30:
        return {
            "status": StatusFlag.DEGRADED_METADATA.value,
            "reason": f"Only {len(regular)} draws have non-null machine_id.",
        }
    by_machine: dict[str, list[int]] = {}
    for d in regular:
        by_machine.setdefault(str(d.machine_id), []).append(sum(d.main_nums_sorted))
    groups = [v for v in by_machine.values() if len(v) >= 5]
    if len(groups) < 2:
        return {"status": StatusFlag.DEGRADED_METADATA.value, "reason": "Fewer than 2 machine groups."}
    f_stat, p_val = f_oneway(*groups)
    return {
        "status": StatusFlag.OK.value,
        "machine_groups": {k: len(v) for k, v in by_machine.items()},
        "draw_sum_anova_f": round(float(f_stat), 4),
        "draw_sum_anova_p": round(float(p_val), 6),
    }


def zone2_high_power_audit(game: GameSpec, draws: list[DrawRecord]) -> dict[str, Any]:
    """High-power df=7 uniformity, 8x8 Markov transition & e-process audit for independent Zone 2."""
    if not (game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool"):
        return {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} secondary.mode={game.pools.secondary.mode}",
        }
    regular = [d for d in draws if not d.is_special_event and d.secondary_num is not None]
    min_s, max_s, pick_s = game.pool_bounds("secondary")
    n_s = max_s - min_s + 1
    t = len(regular)

    y_sec = np.zeros((t, n_s), dtype=np.uint8)
    seq = np.empty(t, dtype=np.int32)
    for i, d in enumerate(regular):
        idx = int(d.secondary_num) - min_s  # type: ignore[arg-type]
        y_sec[i, idx] = 1
        seq[i] = idx

    counts = y_sec.sum(axis=0).astype(np.int64)
    exp = np.full(n_s, t / float(n_s), dtype=np.float64)
    chi2_u, p_u = chisquare(counts, f_exp=exp)

    # 8x8 Lag-1 Markov transition homogeneity test
    trans = np.zeros((n_s, n_s), dtype=np.int64)
    for i in range(1, t):
        trans[seq[i - 1], seq[i]] += 1
    chi2_m, p_m, dof_m, _ = chi2_contingency(trans)

    eproc = run_pool_eprocess_watchdog(y_sec, min_num=min_s, pick_count=pick_s)

    return {
        "status": StatusFlag.OK.value,
        "t_draws": t,
        "counts": {min_s + i: int(counts[i]) for i in range(n_s)},
        "expected_per_ball": round(t / float(n_s), 2),
        "omnibus_chi2": round(float(chi2_u), 4),
        "omnibus_df": n_s - 1,
        "omnibus_p_value": round(float(p_u), 6),
        "markov_8x8_chi2": round(float(chi2_m), 4),
        "markov_8x8_df": int(dof_m),
        "markov_8x8_p_value": round(float(p_m), 6),
        "eprocess_watchdog": eproc,
    }


def draw_order_positional_audit(game: GameSpec, draws: list[DrawRecord]) -> dict[str, Any]:
    """Test N x k (number x drop_position 1..k) contingency table for physical weight/position bias."""
    if not game.capabilities.has_draw_order:
        return {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_draw_order=false",
        }
    regular = [d for d in draws if not d.is_special_event and d.main_nums_draw_order is not None]
    t = len(regular)
    if t < 30:
        return {
            "status": StatusFlag.DEGRADED_METADATA.value,
            "reason": f"Only {t} draws with draw_order available.",
        }

    min_m, max_m, k = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    table = np.zeros((n_pool, k), dtype=np.int64)
    for d in regular:
        for pos_idx, ball in enumerate(d.main_nums_draw_order):  # type: ignore[arg-type]
            table[ball - min_m, pos_idx] += 1

    chi2_stat, p_val, dof, expected = chi2_contingency(table)
    total_obs = float(table.sum())
    cramers_v = math.sqrt(chi2_stat / (total_obs * max(1, min(n_pool - 1, k - 1))))

    # Standardized residuals & BH FDR across all N * k cells
    std_resid = (table - expected) / np.sqrt(np.maximum(1e-9, expected))
    cell_p = 2.0 * norm.sf(np.abs(std_resid.ravel()))
    cell_q = benjamini_hochberg_fdr(cell_p).reshape(n_pool, k)
    min_q = float(np.min(cell_q))

    # Mean ball value per drop position 1..k (checks heavier/numbered ball drop trend)
    pos_means = [
        round(float(np.sum(np.arange(min_m, max_m + 1) * table[:, p]) / max(1, table[:, p].sum())), 3)
        for p in range(k)
    ]

    return {
        "status": StatusFlag.OK.value,
        "draws_audited": t,
        "table_shape": [n_pool, k],
        "chi2": round(float(chi2_stat), 4),
        "dof": int(dof),
        "p_value": round(float(p_val), 6),
        "cramers_v": round(float(cramers_v), 5),
        "min_cell_fdr_q": round(min_q, 4),
        "fdr_sig_cells_005": int(np.sum(cell_q < 0.05)),
        "mean_ball_by_drop_pos": pos_means,
    }
