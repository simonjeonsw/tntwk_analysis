"""Chunked Mixture Importance Sampler — Gumbel-Top-K & Efraimidis-Spirakis (docs/07 §1, ADR-004)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.rng_seed import make_rng
from src.strategies.plugins.structural_filters import StructuralFilterSuite
from src.truth_core.crowd_ev.split_payout_ev import jackpot_lift_ratio


def efraimidis_spirakis_log_keys(probs: np.ndarray, u_uniform: np.ndarray) -> np.ndarray:
    """Exact Efraimidis-Spirakis log-key: ln(v_c) / P_mix(c) (descending = exact Plackett-Luce)."""
    v = np.clip(u_uniform.astype(np.float64), 1e-15, 1.0 - 1e-15)
    p = np.maximum(1e-300, probs.astype(np.float64))
    return np.log(v) / p


def gumbel_top_k_keys(log_weights: np.ndarray, u_uniform: np.ndarray) -> np.ndarray:
    """Numerically stable log-space Gumbel-Top-K key: ln(W_c) - ln(-ln(v_c)).

    Algebraically identical full ranking to Efraimidis-Spirakis since x -> -ln(-x) is
    strictly increasing on (-inf, 0) (ADR-004).
    """
    v = np.clip(u_uniform.astype(np.float64), 1e-15, 1.0 - 1e-15)
    return log_weights.astype(np.float64) - np.log(-np.log(v))


def _score_chunk_components(
    batch_dict: dict[str, np.ndarray],
    game: GameSpec,
    deconv_gamma: dict[int, float] | None,
    hyp_num_scores: dict[int, float] | None,
    lam_unif: float,
    tau_crowd: float,
    tau_hyp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unnormalized (ev_w, hyp_w, crowd_mult) vectors for a chunk of combinations."""
    min_m, max_m, k = game.pool_bounds("main")
    m = len(batch_dict["num_sum"])
    nums = np.column_stack([batch_dict[f"n{i}"] for i in range(1, k + 1)]).astype(np.int32)

    # 1. Crowd popularity multiplier M(c) combining deconvolved gamma + structural/birthday priors
    log_m = np.zeros(m, dtype=np.float64)
    if deconv_gamma:
        lut = np.zeros(max_m + 1, dtype=np.float64)
        for num, g in deconv_gamma.items():
            if 0 <= num <= max_m:
                lut[num] = float(g)
        log_m += lut[nums].sum(axis=1) * 1.9
    # Add light cultural/structural crowd prior so Anti-Crowd works cleanly even when Tier-1/5 data is degraded (TW)
    b_cnt = batch_dict["birthday_count_1_31"].astype(np.float64)
    collin = batch_dict["slip_max_collinear"].astype(np.float64)
    consec = batch_dict["consec_pair_count"].astype(np.float64)
    lucky = batch_dict["lucky_count"].astype(np.float64)
    unlucky = batch_dict["unlucky_count"].astype(np.float64)
    log_m += (
        0.08 * (b_cnt - 4.0)
        + 0.15 * np.maximum(0.0, collin - 2.0)
        + 0.12 * consec
        + 0.05 * lucky
        - 0.06 * unlucky
    )
    crowd_mult = np.exp(np.clip(log_m, -3.0, 3.0))

    # JackpotLift(c)^tau_crowd
    lam_c = np.maximum(1e-6, lam_unif * crowd_mult)
    jp_lift = np.asarray(jackpot_lift_ratio(lam_c, lam_unif), dtype=np.float64)
    ev_w = np.power(np.maximum(1e-9, jp_lift), tau_crowd)

    # 2. Hypothesis component exp(tau_hyp * U_t(c))
    if hyp_num_scores:
        h_lut = np.full(max_m + 1, 0.5, dtype=np.float64)
        for num, sc in hyp_num_scores.items():
            if 0 <= num <= max_m:
                h_lut[num] = float(sc)
        u_c = h_lut[nums].mean(axis=1)
        hyp_w = np.exp(tau_hyp * (u_c - 0.5))
    else:
        hyp_w = np.ones(m, dtype=np.float64)

    return ev_w, hyp_w, crowd_mult


def sample_mixture_candidate_pool(
    game: GameSpec,
    view: HistoricalView,
    w_ev: float = 0.5,
    w_hyp: float = 0.3,
    w_rand: float = 0.2,
    tau_crowd: float = 1.5,
    tau_hyp: float = 2.0,
    deconv_gamma: dict[int, float] | None = None,
    hyp_num_scores: dict[int, float] | None = None,
    filter_params: dict[str, Any] | None = None,
    pool_size: int = 2000,
    ticket_count_est: float = 100_000_000.0,
    master_seed: int = 2026122100,
    exhaustive_dir: str | Path = "data/exhaustive",
    chunk_size: int = 500_000,
) -> dict[str, Any]:
    """Stream Exhaustive Parquet in bounded RAM using exact Gumbel-Top-K mixture importance sampling."""
    w_tot = w_ev + w_hyp + w_rand
    if abs(w_tot - 1.0) > 1e-6:
        w_ev, w_hyp, w_rand = w_ev / w_tot, w_hyp / w_tot, w_rand / w_tot

    pq_path = Path(exhaustive_dir) / f"{game.game_id}_main.parquet"
    if not pq_path.exists():
        raise FileNotFoundError(f"Exhaustive Parquet not found: {pq_path}")

    _, _, k = game.pool_bounds("main")
    omega = float(game.total_combinations)
    lam_unif = max(1e-4, ticket_count_est / omega)

    flt = StructuralFilterSuite()
    use_filters = filter_params is not None

    # Pass 1: Compute exact normalization constants (Z_ev, Z_hyp, N_valid, mean_M) over full universe
    z_ev = 0.0
    z_hyp = 0.0
    n_valid = 0
    sum_m_valid = 0.0
    pf = pq.ParquetFile(pq_path)

    needed_cols = [
        "combo_id", "bitmask_u64", "n1", "n2", "n3", "n4", "n5", "n6",
        "num_sum", "odd_count", "low_count", "ac_value", "prime_count", "mult5_count",
        "max_consec_run", "consec_pair_count", "same_last_digit_max",
        "empty_decade_count", "max_decade_count", "section_shannon_entropy", "lz_complexity_norm",
        "slip_max_collinear", "birthday_count_1_31", "lucky_count", "unlucky_count",
    ]
    filter_waterfall_agg: dict[str, dict[str, Any]] = {}
    total_scanned = 0

    for batch in pf.iter_batches(batch_size=chunk_size, columns=needed_cols):
        bd = {name: batch.column(name).to_numpy(zero_copy_only=False) for name in batch.schema.names}
        total_scanned += batch.num_rows
        if use_filters:
            fres = flt.apply(bd, view, game, params=filter_params)
            mask = fres.mask
            pen = fres.penalty.astype(np.float64)
            for st in fres.diagnostics.get("waterfall", []):
                fn = st["filter_name"]
                if fn not in filter_waterfall_agg:
                    filter_waterfall_agg[fn] = {
                        "filter_name": fn,
                        "mode": st["mode"],
                        "ind_pass": 0,
                        "cum_pass": 0,
                        "justification_tag": st["justification_tag"],
                    }
                filter_waterfall_agg[fn]["ind_pass"] += int(round(st["individual_pass_pct"] * batch.num_rows / 100.0))
                filter_waterfall_agg[fn]["cum_pass"] += int(st["remaining_combos"])
        else:
            mask = np.ones(batch.num_rows, dtype=bool)
            pen = np.ones(batch.num_rows, dtype=np.float64)

        valid_cnt = int(np.sum(mask))
        if valid_cnt == 0:
            continue
        ev_w, hyp_w, c_mult = _score_chunk_components(
            bd, game, deconv_gamma, hyp_num_scores, lam_unif, tau_crowd, tau_hyp
        )
        ev_w = ev_w[mask] * pen[mask]
        hyp_w = hyp_w[mask] * pen[mask]
        z_ev += float(np.sum(ev_w))
        z_hyp += float(np.sum(hyp_w))
        sum_m_valid += float(np.sum(c_mult[mask]))
        n_valid += valid_cnt

    if n_valid == 0:
        raise RuntimeError(f"Filter starvation: 0 valid combinations remain for {game.game_id}.")

    mean_m_norm = sum_m_valid / float(n_valid)
    p_unif_val = 1.0 / float(n_valid)

    # Pass 2: Exact Entropy H(P_mix), N_eff = exp(H) & Gumbel-Top-K streaming reservoir
    rng = make_rng(master_seed, game.game_id, "gumbel_topk", view.cutoff_draw_seq)
    entropy_h = 0.0

    top_keys = np.full(0, -np.inf, dtype=np.float64)
    top_combos = np.zeros((0, k), dtype=np.uint8)
    top_masks = np.zeros(0, dtype=np.uint64)
    top_probs = np.zeros(0, dtype=np.float64)
    top_mults = np.zeros(0, dtype=np.float64)
    top_meta_sum = np.zeros(0, dtype=np.uint16)
    top_meta_ac = np.zeros(0, dtype=np.uint8)
    top_meta_odd = np.zeros(0, dtype=np.uint8)
    top_meta_lz = np.zeros(0, dtype=np.float32)

    for batch in pf.iter_batches(batch_size=chunk_size, columns=needed_cols):
        bd = {name: batch.column(name).to_numpy(zero_copy_only=False) for name in batch.schema.names}
        if use_filters:
            fres = flt.apply(bd, view, game, params=filter_params)
            mask = fres.mask
            pen = fres.penalty.astype(np.float64)
        else:
            mask = np.ones(batch.num_rows, dtype=bool)
            pen = np.ones(batch.num_rows, dtype=np.float64)

        if not np.any(mask):
            continue

        ev_w, hyp_w, c_mult = _score_chunk_components(
            bd, game, deconv_gamma, hyp_num_scores, lam_unif, tau_crowd, tau_hyp
        )
        ev_p = (ev_w[mask] * pen[mask]) / max(1e-300, z_ev)
        hyp_p = (hyp_w[mask] * pen[mask]) / max(1e-300, z_hyp)
        p_mix = np.maximum(1e-300, w_ev * ev_p + w_hyp * hyp_p + w_rand * p_unif_val)

        entropy_h += float(-np.sum(p_mix * np.log(p_mix)))

        u = rng.random(p_mix.size)
        g_keys = gumbel_top_k_keys(np.log(p_mix), u)

        # Keep top `pool_size` within chunk, then merge with global top `pool_size`
        k_keep = min(pool_size, g_keys.size)
        part_idx = np.argpartition(g_keys, -k_keep)[-k_keep:]

        nums_valid = np.column_stack([bd[f"n{i}"][mask] for i in range(1, k + 1)]).astype(np.uint8)
        cand_keys = g_keys[part_idx]
        cand_combos = nums_valid[part_idx]
        cand_masks = bd["bitmask_u64"][mask][part_idx]
        cand_probs = p_mix[part_idx]
        cand_mults = (c_mult[mask] / max(1e-9, mean_m_norm))[part_idx]
        cand_sum = bd["num_sum"][mask][part_idx]
        cand_ac = bd["ac_value"][mask][part_idx]
        cand_odd = bd["odd_count"][mask][part_idx]
        cand_lz = bd["lz_complexity_norm"][mask][part_idx]

        if top_keys.size == 0:
            top_keys, top_combos, top_masks = cand_keys, cand_combos, cand_masks
            top_probs, top_mults = cand_probs, cand_mults
            top_meta_sum, top_meta_ac, top_meta_odd, top_meta_lz = cand_sum, cand_ac, cand_odd, cand_lz
        else:
            m_keys = np.concatenate([top_keys, cand_keys])
            m_keep = min(pool_size, m_keys.size)
            keep = np.argpartition(m_keys, -m_keep)[-m_keep:]
            top_keys = m_keys[keep]
            top_combos = np.vstack([top_combos, cand_combos])[keep]
            top_masks = np.concatenate([top_masks, cand_masks])[keep]
            top_probs = np.concatenate([top_probs, cand_probs])[keep]
            top_mults = np.concatenate([top_mults, cand_mults])[keep]
            top_meta_sum = np.concatenate([top_meta_sum, cand_sum])[keep]
            top_meta_ac = np.concatenate([top_meta_ac, cand_ac])[keep]
            top_meta_odd = np.concatenate([top_meta_odd, cand_odd])[keep]
            top_meta_lz = np.concatenate([top_meta_lz, cand_lz])[keep]

    order = np.argsort(-top_keys)
    n_eff = float(math.exp(min(700.0, entropy_h)))
    collapse_warn = n_eff < 10_000.0

    waterfall_list = [
        {
            "filter_name": st["filter_name"],
            "mode": st["mode"],
            "individual_pass_pct": round(100.0 * st["ind_pass"] / max(1, total_scanned), 2),
            "cumulative_pass_pct": round(100.0 * st["cum_pass"] / max(1, total_scanned), 2),
            "remaining_combos": st["cum_pass"],
            "justification_tag": st["justification_tag"],
        }
        for st in filter_waterfall_agg.values()
    ]

    return {
        "game_id": game.game_id,
        "universe_size": total_scanned,
        "valid_space_size": n_valid,
        "valid_pass_pct": round(100.0 * n_valid / max(1, total_scanned), 2),
        "mixture_weights": {"w_ev": w_ev, "w_hyp": w_hyp, "w_rand": w_rand},
        "shannon_entropy_nats": round(entropy_h, 4),
        "effective_pool_size_n_eff": round(n_eff, 1),
        "concentration_collapse_warn": collapse_warn,
        "lam_unif": lam_unif,
        "waterfall": waterfall_list,
        "pool": {
            "combos": top_combos[order],
            "bitmasks": top_masks[order],
            "p_mix": top_probs[order],
            "crowd_mult": top_mults[order],
            "num_sum": top_meta_sum[order],
            "ac_value": top_meta_ac[order],
            "odd_count": top_meta_odd[order],
            "lz_norm": top_meta_lz[order],
        },
    }
