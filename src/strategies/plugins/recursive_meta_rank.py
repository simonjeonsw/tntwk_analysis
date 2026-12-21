"""Plugin Group C: Generalized K-Order Recursive Meta-Rank ("3x Twisted Rank") + Level-1 Slot Test (docs/05 §3, ADR-003)."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import chisquare, kendalltau

from src.core.canonical_models import (
    JustificationTag,
    MetaRankResult,
    PluginCategory,
    PluginSpec,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.rng_seed import make_rng, tie_break_key
from src.features.feature_cache import build_feature_cache
from src.strategies.base import BaseMetaRanker
from src.strategies.calibration import (
    calibrate_bernoulli_probabilities,
    normalize_scores,
)


class RecursiveMetaRankParams(BaseModel):
    base_windows: list[int | Literal["ALL"]] = Field(
        default_factory=lambda: [50, 100, 150, 200, 250]
    )
    recursion_depth: int = Field(default=3, ge=1, le=5)
    meta_windows: list[int] = Field(default_factory=lambda: [100, 100])
    slot_laplace_alpha: float = Field(default=10.0, ge=0.0)
    tie_breaker_policy: Literal["average_bucket", "recency_break", "random_seeded_break"] = "average_bucket"
    slot_scoring_direction: Literal["top_hit_slots", "contrarian_bottom_slots"] = "top_hit_slots"
    multi_window_aggregator: Literal["weighted_mean", "median_rank", "consensus_vote"] = "weighted_mean"
    window_weights: list[float] | None = None
    run_compressed_slot_test: bool = True
    slot_perm_iters: int = Field(default=200, ge=20, le=2000)
    random_seed: int = 2026122100
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


def _rank_descending_unbiased(
    values: np.ndarray,
    policy: str,
    step_idx: int,
    seed: int,
    recency_gaps: np.ndarray | None = None,
) -> np.ndarray:
    """Assign 0-based rank slots (0 = highest value) using strictly unbiased tie-breakers (NEVER ball index!).

    - "average_bucket": identical values map to the exact same canonical bucket slot id (0..N-1).
    - "recency_break": ties broken by shortest recency gap, then SHA-256 hash -> strict 1:1 bijection.
    - "random_seeded_break": ties broken by SHA-256 hash -> strict 1:1 bijection.
    """
    n = values.size
    if policy == "average_bucket":
        # Map each unique descending value to its mean rank slot (rounded to integer bucket 0..N-1)
        # Strict group equality guarantees tied items ALWAYS share the identical slot id!
        order = np.argsort(-values, kind="mergesort")
        sorted_v = values[order]
        slots = np.empty(n, dtype=np.int32)
        i = 0
        while i < n:
            j = i + 1
            while j < n and abs(float(sorted_v[j]) - float(sorted_v[i])) <= 1e-12:
                j += 1
            # Mean 0-based rank index for the tie group [i, j)
            bucket_slot = (i + j - 1) // 2
            slots[order[i:j]] = bucket_slot
            i = j
        return slots

    # Strict 1:1 bijection via deterministic unbiased hash (never ball magnitude!)
    hashes = np.array(
        [tie_break_key(seed, step_idx, idx) for idx in range(n)], dtype=np.uint64
    )
    if policy == "recency_break" and recency_gaps is not None:
        # Sort by (-values, +recency_gaps, +hashes)
        keys = [
            (-float(values[i]), int(recency_gaps[i]), int(hashes[i]))
            for i in range(n)
        ]
    else:
        keys = [(-float(values[i]), int(hashes[i])) for i in range(n)]
    order = sorted(range(n), key=lambda i: keys[i])
    slots = np.empty(n, dtype=np.int32)
    for rank_pos, item_idx in enumerate(order):
        slots[item_idx] = rank_pos
    return slots


def _compute_single_window_meta_rank(
    y_mat: np.ndarray,
    prefix: np.ndarray,
    window: int | str,
    k_depth: int,
    meta_windows: list[int],
    p0: float,
    alpha0: float,
    policy: str,
    seed: int,
    run_slot_test: bool,
    perm_iters: int,
) -> dict[str, Any]:
    """Execute strict nested < u K-order recursive meta-ranking for a single base window W."""
    t_len, n_pool = y_mat.shape
    w_base = t_len if window == "ALL" else int(window)
    eff_meta_w = [meta_windows[d] if d < len(meta_windows) else meta_windows[-1] for d in range(k_depth - 1)]
    burn_in = w_base + sum(eff_meta_w)

    if t_len < burn_in:
        return {"ready": False, "burn_in": burn_in}

    # Precompute recency gaps strictly before each step s (needed only if policy == "recency_break")
    gaps_before: np.ndarray | None = None
    if policy == "recency_break":
        gaps_before = np.zeros((t_len + 1, n_pool), dtype=np.int32)
        cur = np.full(n_pool, t_len, dtype=np.int32)
        for s in range(t_len):
            gaps_before[s] = cur
            cur = np.where(y_mat[s] == 1, 0, cur + 1)
        gaps_before[t_len] = cur

    # Level 1 maps phi_1[s] for s in [w_base .. t_len] (index s predicts draw s using < s; index t_len predicts target t!)
    # Notice: y_mat[u] is the realization of draw index u (0-based), predicted by phi[u] computed strictly from < u!
    phi_prev = np.full((t_len + 1, n_pool), -1, dtype=np.int32)
    start_s = w_base
    for s in range(start_s, t_len + 1):
        lo = 0 if window == "ALL" else (s - w_base)
        freq = (prefix[s] - prefix[lo]).astype(np.float64)
        g_vec = gaps_before[s] if gaps_before is not None else None
        phi_prev[s] = _rank_descending_unbiased(freq, policy, step_idx=s, seed=seed, recency_gaps=g_vec)

    # Save Level-1 map at target t and Level-1 Kendall tau stability
    lineage_maps: list[np.ndarray] = [phi_prev[t_len].copy()]
    kendall_by_level: dict[int, float] = {}
    if t_len - 1 >= start_s:
        tau1, _ = kendalltau(phi_prev[t_len - 1], phi_prev[t_len])
        kendall_by_level[1] = round(float(0.0 if np.isnan(tau1) else tau1), 4)

    # Companion ADR-003 Compressed Single-Stage Level-1 Slot Uniformity Test
    slot_chi2_p: float | None = None
    slot_perm_p: float | None = None
    if run_slot_test and t_len > start_s + 10:
        l1_hits = np.zeros(n_pool, dtype=np.float64)
        l1_exp = np.zeros(n_pool, dtype=np.float64)
        for u in range(start_s, t_len):
            slots_u = phi_prev[u]
            np.add.at(l1_exp, slots_u, 1.0)
            np.add.at(l1_hits, slots_u, y_mat[u])
        valid = l1_exp >= 5.0
        if int(np.sum(valid)) >= 2:
            obs_h = l1_hits[valid]
            exp_h = l1_exp[valid] * p0
            # Pearson Chi2 across Level-1 slots vs constant p0
            stat_real = float(np.sum(((obs_h - exp_h) ** 2) / np.maximum(1e-9, exp_h * (1.0 - p0))))
            from scipy.stats import chi2 as chi2_dist

            slot_chi2_p = float(chi2_dist.sf(stat_real, df=int(np.sum(valid)) - 1))

            # Permutation test: shuffle slot labels within each draw u
            rng = make_rng(seed, "slot_perm", str(window))
            exceed = 0
            for _ in range(perm_iters):
                ph = np.zeros(n_pool, dtype=np.float64)
                for u in range(start_s, t_len):
                    perm_slots = rng.permutation(phi_prev[u])
                    np.add.at(ph, perm_slots, y_mat[u])
                stat_p = float(np.sum(((ph[valid] - exp_h) ** 2) / np.maximum(1e-9, exp_h * (1.0 - p0))))
                if stat_p >= stat_real:
                    exceed += 1
            slot_perm_p = float((1 + exceed) / (1 + perm_iters))

    # Track terminal level slot hit rates for explainability
    slot_hit_rates_by_level: dict[int, np.ndarray] = {}

    # Recursive steps d = 2 .. K (strictly using phi_prev[u] computed from < u!)
    for d in range(2, k_depth + 1):
        w_meta = eff_meta_w[d - 2]
        next_start = start_s + w_meta
        phi_curr = np.full((t_len + 1, n_pool), -1, dtype=np.int32)

        # Prefix-accumulate per-slot hits & exposures for O(N) sliding window over u in [s - w_meta, s)
        slot_hits_pref = np.zeros((t_len + 1, n_pool), dtype=np.float64)
        slot_exp_pref = np.zeros((t_len + 1, n_pool), dtype=np.float64)
        for u in range(start_s, t_len):
            slot_hits_pref[u + 1] = slot_hits_pref[u]
            slot_exp_pref[u + 1] = slot_exp_pref[u]
            slots_u = phi_prev[u]
            np.add.at(slot_exp_pref[u + 1], slots_u, 1.0)
            np.add.at(slot_hits_pref[u + 1], slots_u, y_mat[u])

        last_slot_rates = np.full(n_pool, p0, dtype=np.float64)
        for s in range(next_start, t_len + 1):
            h_win = slot_hits_pref[s] - slot_hits_pref[s - w_meta]
            e_win = slot_exp_pref[s] - slot_exp_pref[s - w_meta]
            h_rate = (alpha0 * p0 + h_win) / (alpha0 + e_win)
            # Rank slots r_{d-1} descending by Laplace-smoothed hit rate -> pi^(d)_s
            pi_d = _rank_descending_unbiased(
                h_rate, policy, step_idx=s * 10 + d, seed=seed
            )
            # Composite map: n -> phi_prev[s, n] -> pi_d[phi_prev[s, n]]
            phi_curr[s] = pi_d[phi_prev[s]]
            if s == t_len:
                last_slot_rates = h_rate

        slot_hit_rates_by_level[d - 1] = last_slot_rates
        lineage_maps.append(phi_curr[t_len].copy())
        if t_len - 1 >= next_start:
            tau_d, _ = kendalltau(phi_curr[t_len - 1], phi_curr[t_len])
            kendall_by_level[d] = round(float(0.0 if np.isnan(tau_d) else tau_d), 4)

        phi_prev = phi_curr
        start_s = next_start

    terminal_ranks = phi_prev[t_len]  # 0 = best rank, N-1 = worst rank
    inv_rank_scores = 1.0 - (terminal_ranks.astype(np.float64) / max(1.0, float(n_pool - 1)))

    return {
        "ready": True,
        "burn_in": burn_in,
        "terminal_ranks": terminal_ranks,
        "inv_rank_scores": inv_rank_scores,
        "lineage_maps": lineage_maps,
        "slot_hit_rates_by_level": slot_hit_rates_by_level,
        "kendall_tau": kendall_by_level,
        "slot_chi2_p": slot_chi2_p,
        "slot_perm_p": slot_perm_p,
    }


class RecursiveMetaRankScorer(BaseMetaRanker):
    spec = PluginSpec(
        plugin_id="recursive_meta_rank_v1",
        display_name="K-Order Recursive Meta-Rank Scorer (3x Twist)",
        category=PluginCategory.META_RANKER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=150,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Multi-window K-order recursive meta-ranking with unbiased tie-breaking, strict <u alignment & Level-1 slot uniformity diagnostic.",
    )
    param_schema = RecursiveMetaRankParams

    def score_meta(
        self,
        view: HistoricalView,
        game: GameSpec,
        base_metric_fn: Callable[..., Any] | None = None,
        params: BaseModel | dict[str, Any] | None = None,
        zone: ZoneType = ZoneType.MAIN,
    ) -> MetaRankResult:
        cfg: RecursiveMetaRankParams = self.parse_params(params)  # type: ignore[assignment]
        cache = build_feature_cache(view, zone)
        n_pool = cache.n_pool
        p0 = cache.pick_count / n_pool

        per_window_results: dict[str, dict[str, Any]] = {}
        active_windows: list[str] = []
        active_weights: list[float] = []

        w_weights = cfg.window_weights
        if w_weights is None or len(w_weights) != len(cfg.base_windows):
            w_weights = [1.0 / len(cfg.base_windows)] * len(cfg.base_windows)

        for w, wt in zip(cfg.base_windows, w_weights):
            res_w = _compute_single_window_meta_rank(
                y_mat=cache.y_mat,
                prefix=cache.prefix_counts,
                window=w,
                k_depth=cfg.recursion_depth,
                meta_windows=cfg.meta_windows,
                p0=p0,
                alpha0=cfg.slot_laplace_alpha,
                policy=cfg.tie_breaker_policy,
                seed=cfg.random_seed,
                run_slot_test=cfg.run_compressed_slot_test,
                perm_iters=cfg.slot_perm_iters,
            )
            per_window_results[str(w)] = res_w
            if res_w["ready"]:
                active_windows.append(str(w))
                active_weights.append(wt)

        if not active_windows:
            min_burn = min(r["burn_in"] for r in per_window_results.values())
            u_p = {n: p0 for n in range(cache.min_num, cache.max_num + 1)}
            u_norm = {n: 0.5 for n in range(cache.min_num, cache.max_num + 1)}
            return MetaRankResult(
                plugin_id=self.spec.plugin_id,
                zone=zone,
                cutoff_draw_seq=view.cutoff_draw_seq,
                raw_scores=u_p,
                prob_vector=u_p,
                normalized_scores=u_norm,
                status=StatusFlag.BURN_IN_PENDING,
                justification_tag=self.spec.justification_tag,
                effective_burn_in_draw=min_burn + 1,
                diagnostics={"history": view.count, "min_burn_in_required": min_burn},
            )

        # Aggregate across all active windows
        score_mat = np.stack(
            [per_window_results[w]["inv_rank_scores"] for w in active_windows], axis=0
        )  # (W_active, N)
        w_arr = np.asarray(active_weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)

        if cfg.multi_window_aggregator == "median_rank":
            agg = np.median(score_mat, axis=0)
        elif cfg.multi_window_aggregator == "consensus_vote":
            # Fraction of windows placing number in top quartile
            agg = np.mean(score_mat >= 0.75, axis=0)
        else:
            agg = w_arr @ score_mat

        if cfg.slot_scoring_direction == "contrarian_bottom_slots":
            agg = 1.0 - agg

        raw_scores = {cache.min_num + i: float(agg[i]) for i in range(n_pool)}
        normed = normalize_scores(raw_scores, method="rank_percentile")
        probs = calibrate_bernoulli_probabilities(
            raw_scores, pick_count=cache.pick_count, beta_temp=cfg.beta_temp
        )

        # Representative window for lineage table & ADR-003 diagnostic (prefer 100 or first active)
        rep_w = "100" if "100" in active_windows else active_windows[0]
        rep = per_window_results[rep_w]
        lineage_table: dict[int, dict[str, Any]] = {}
        for i in range(n_pool):
            num = cache.min_num + i
            entry: dict[str, Any] = {
                f"L{lvl}": int(rep["lineage_maps"][lvl - 1][i]) + 1
                for lvl in range(1, cfg.recursion_depth + 1)
            }
            entry["consensus_score"] = round(float(agg[i]), 4)
            lineage_table[num] = entry

        return MetaRankResult(
            plugin_id=self.spec.plugin_id,
            zone=zone,
            cutoff_draw_seq=view.cutoff_draw_seq,
            raw_scores=raw_scores,
            prob_vector=probs,
            normalized_scores=normed,
            status=StatusFlag.OK,
            justification_tag=self.spec.justification_tag,
            lineage_table=lineage_table,
            kendall_tau_stability=rep["kendall_tau"],
            slot_uniformity_chi2_p=rep["slot_chi2_p"],
            slot_uniformity_perm_p=rep["slot_perm_p"],
            effective_burn_in_draw=int(rep["burn_in"]) + 1,
            diagnostics={
                "active_windows": active_windows,
                "representative_window": rep_w,
                "recursion_depth": cfg.recursion_depth,
                "tie_breaker_policy": cfg.tie_breaker_policy,
                "adr003_slot_verdict": (
                    "LEVEL1_NOISE_WARNING (p_perm > 0.05)"
                    if (rep["slot_perm_p"] is not None and rep["slot_perm_p"] > 0.05)
                    else "LEVEL1_SIGNIFICANT_SLOT_DIFF"
                ),
            },
        )
