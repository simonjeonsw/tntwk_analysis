"""Plugin E6 (DeltaSystemScorer) & Plugin Group F (10 Generalized Structural Filters + Starvation Guard) (docs/06 §2-3)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from src.core.canonical_models import (
    ComboScoreResult,
    FilterResult,
    JustificationTag,
    PluginCategory,
    PluginSpec,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.features.combo_features import ensure_combo_batch_dict, extract_numbers_matrix
from src.strategies.base import BaseCombinationScorer, BaseHardFilter


# ---------------------------------------------------------------------------
# Plugin E6: DeltaSystemScorer (delta_system_v1)
# ---------------------------------------------------------------------------
class DeltaSystemParams(BaseModel):
    laplace_alpha: float = Field(default=5.0, ge=0.1)


class DeltaSystemScorer(BaseCombinationScorer):
    spec = PluginSpec(
        plugin_id="delta_system_v1",
        display_name="Delta System Gap-Vector Scorer",
        category=PluginCategory.COMBO_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=30,
        justification_tag=JustificationTag.USER_PREFERENCE_FILTER,
        description="Scores combinations via Empirical-Bayes smoothed log-likelihood of gap multiset (n1, n2-n1, ..., nk-n_{k-1}).",
    )
    param_schema = DeltaSystemParams

    def score_batch(
        self,
        candidates: Any,
        view: HistoricalView,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> ComboScoreResult:
        cfg: DeltaSystemParams = self.parse_params(params)  # type: ignore[assignment]
        batch = ensure_combo_batch_dict(candidates, game)
        n_rows = len(batch["n1"])
        min_m, max_m, k = game.pool_bounds("main")
        max_gap = max_m - min_m + 1

        # Build strictly point-in-time historical delta distribution from HistoricalView
        counts = np.full(max_gap + 1, cfg.laplace_alpha, dtype=np.float64)
        for d in view.draws:
            nums = d.main_nums_sorted
            deltas = [nums[0]] + [nums[i] - nums[i - 1] for i in range(1, len(nums))]
            for dv in deltas:
                if 1 <= dv <= max_gap:
                    counts[dv] += 1.0
        probs = counts / counts.sum()
        log_p = np.log(np.maximum(1e-12, probs))

        # Vectorized score for candidate batch: delta_1 = n1, delta_2..6 = d1..d5
        cand_deltas = np.column_stack(
            [batch["n1"], batch["d1"], batch["d2"], batch["d3"], batch["d4"], batch["d5"]]
        ).astype(np.int32)
        cand_deltas = np.clip(cand_deltas, 1, max_gap)
        scores = log_p[cand_deltas].sum(axis=1).astype(np.float32)

        return ComboScoreResult(
            plugin_id=self.spec.plugin_id,
            cutoff_draw_seq=view.cutoff_draw_seq,
            scores=scores,
            status=StatusFlag.OK if n_rows > 0 else StatusFlag.BURN_IN_PENDING,
            justification_tag=self.spec.justification_tag,
            diagnostics={"draws_used": view.count},
        )


# ---------------------------------------------------------------------------
# Plugin Group F: 10 Generalized Low-Probability Structural Filters + Starvation Guard
# ---------------------------------------------------------------------------
def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Exact vectorized Hamming weight (popcount) on uint64 NumPy arrays."""
    x = arr.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def _bitmask_ap_max_len_for_step(bitmasks: np.ndarray, d: int) -> np.ndarray:
    """Exact longest AP length of step `d` in each uint64 bitmask (supports up to length 6)."""
    m = bitmasks.astype(np.uint64, copy=False)
    m2 = m & (m >> np.uint64(d))
    m3 = m2 & (m >> np.uint64(2 * d))
    m4 = m3 & (m >> np.uint64(3 * d))
    m5 = m4 & (m >> np.uint64(4 * d))
    m6 = m5 & (m >> np.uint64(5 * d))
    return (
        np.uint8(1)
        + (m2 > 0).astype(np.uint8)
        + (m3 > 0).astype(np.uint8)
        + (m4 > 0).astype(np.uint8)
        + (m5 > 0).astype(np.uint8)
        + (m6 > 0).astype(np.uint8)
    )


class StructuralFilterParams(BaseModel):
    mode: Literal["hard_exclude", "soft_penalty"] = "hard_exclude"
    soft_penalty_factor: float = Field(default=0.35, gt=0.0, le=1.0)
    # 1. Generalized AP filter: step d -> max allowed length (exclude if len >= threshold)
    enable_ap_filter: bool = True
    ap_step_exclude_thresholds: dict[int, int] = Field(
        default_factory=lambda: {1: 4, 2: 3, 3: 4, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4}
    )
    # 2. Consecutive run filter
    enable_consec_filter: bool = True
    max_consec_run_allowed: int = 3
    max_consec_pairs_allowed: int = 2
    # 3. AC value band
    enable_ac_filter: bool = True
    min_ac: int = 6
    max_ac: int = 10
    # 4. Sum band (None -> auto-scale from GameSpec mean ± 2.0 SD)
    enable_sum_filter: bool = True
    min_sum: int | None = None
    max_sum: int | None = None
    # 5. Parity / High-Low extreme exclude
    enable_parity_highlow_filter: bool = True
    excluded_odd_counts: list[int] = Field(default_factory=lambda: [0, 6])
    excluded_low_counts: list[int] = Field(default_factory=lambda: [0, 6])
    # 6. Decade / Section cap
    enable_decade_cap: bool = True
    max_per_decade: int = 3
    max_empty_decades: int = 3
    # 7. Same last digit cap
    enable_last_digit_cap: bool = True
    max_same_last_digit: int = 2
    # 8. Number theory caps (prime, mult3, mult5)
    enable_number_theory_caps: bool = True
    max_primes: int = 4
    max_mult5: int = 3
    # 9. Historical match exclude (>= m balls matching any past draw in HistoricalView)
    enable_historical_match_exclude: bool = True
    historical_match_exclude_min: int = 5
    # 10. Complexity / Entropy band
    enable_complexity_band: bool = True
    min_section_entropy: float = 1.0
    min_lz_norm: float = 0.45
    # Starvation safeguard (INV-09)
    min_survival_rate: float = 0.05
    min_remaining_combos: int = 50_000
    enforce_min_remaining_on_large_batch: int = 200_000
    auto_relax_to_soft: bool = False


class StructuralFilterSuite(BaseHardFilter):
    spec = PluginSpec(
        plugin_id="structural_filters_v1",
        display_name="Generalized 10-Rule Structural Filter Suite (with Waterfall & Starvation Guard)",
        category=PluginCategory.STRUCTURAL_FILTER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=0,
        justification_tag=JustificationTag.CROWD_AVOIDANCE_EV,
        description="10 vectorized structural filters (incl. generalized AP (d,k), LZ76/entropy & uint64 historical match) with starvation safeguard.",
    )
    param_schema = StructuralFilterParams

    def apply(
        self,
        candidates: Any,
        view: HistoricalView,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> FilterResult:
        cfg: StructuralFilterParams = self.parse_params(params)  # type: ignore[assignment]
        batch = ensure_combo_batch_dict(candidates, game)
        n_rows = len(batch["num_sum"])
        if n_rows == 0:
            return FilterResult(
                plugin_id=self.spec.plugin_id,
                mode=cfg.mode,
                mask=np.array([], dtype=bool),
                penalty=np.array([], dtype=np.float32),
                exact_space_pass_rate=1.0,
                justification_tag=self.spec.justification_tag,
            )

        min_m, max_m, k = game.pool_bounds("main")
        n_pool = max_m - min_m + 1
        mu_sum = k * (min_m + max_m) / 2.0
        sd_sum = math.sqrt(k * (n_pool - k) * (n_pool + 1) / 12.0)
        lo_sum = cfg.min_sum if cfg.min_sum is not None else int(round(mu_sum - 2.0 * sd_sum))
        hi_sum = cfg.max_sum if cfg.max_sum is not None else int(round(mu_sum + 2.0 * sd_sum))

        bitmasks = batch["bitmask_u64"].astype(np.uint64, copy=False)

        # Evaluate each active filter individually for the Waterfall Table
        individual_filters: list[tuple[str, np.ndarray, str]] = []

        if cfg.enable_ap_filter:
            ap_pass = np.ones(n_rows, dtype=bool)
            for step_d, excl_len in cfg.ap_step_exclude_thresholds.items():
                ap_len = _bitmask_ap_max_len_for_step(bitmasks, int(step_d))
                ap_pass &= ap_len < int(excl_len)
            individual_filters.append(("generalized_ap_filter", ap_pass, JustificationTag.CROWD_AVOIDANCE_EV.value))

        if cfg.enable_consec_filter:
            c_pass = (batch["max_consec_run"] <= cfg.max_consec_run_allowed) & (
                batch["consec_pair_count"] <= cfg.max_consec_pairs_allowed
            )
            individual_filters.append(("consecutive_run_filter", c_pass, JustificationTag.CROWD_AVOIDANCE_EV.value))

        if cfg.enable_ac_filter:
            ac_pass = (batch["ac_value"] >= cfg.min_ac) & (batch["ac_value"] <= cfg.max_ac)
            individual_filters.append(("ac_value_band", ac_pass, JustificationTag.USER_PREFERENCE_FILTER.value))

        if cfg.enable_sum_filter:
            s_pass = (batch["num_sum"] >= lo_sum) & (batch["num_sum"] <= hi_sum)
            individual_filters.append(("sum_band", s_pass, JustificationTag.USER_PREFERENCE_FILTER.value))

        if cfg.enable_parity_highlow_filter:
            p_pass = (~np.isin(batch["odd_count"], cfg.excluded_odd_counts)) & (
                ~np.isin(batch["low_count"], cfg.excluded_low_counts)
            )
            individual_filters.append(("parity_highlow_exclude", p_pass, JustificationTag.USER_PREFERENCE_FILTER.value))

        if cfg.enable_decade_cap:
            d_pass = (batch["max_decade_count"] <= cfg.max_per_decade) & (
                batch["empty_decade_count"] <= cfg.max_empty_decades
            )
            individual_filters.append(("decade_section_cap", d_pass, JustificationTag.USER_PREFERENCE_FILTER.value))

        if cfg.enable_last_digit_cap:
            ld_pass = batch["same_last_digit_max"] <= cfg.max_same_last_digit
            individual_filters.append(("same_last_digit_cap", ld_pass, JustificationTag.CROWD_AVOIDANCE_EV.value))

        if cfg.enable_number_theory_caps:
            nt_pass = (batch["prime_count"] <= cfg.max_primes) & (batch["mult5_count"] <= cfg.max_mult5)
            individual_filters.append(("number_theory_caps", nt_pass, JustificationTag.USER_PREFERENCE_FILTER.value))

        if cfg.enable_historical_match_exclude:
            hist_masks = view.to_bitmasks()
            h_pass = np.ones(n_rows, dtype=bool)
            if hist_masks.size > 0:
                excl_m = cfg.historical_match_exclude_min
                if excl_m >= k:
                    # Exact O(M log T) binary search on sorted uint64 masks
                    h_sorted = np.sort(hist_masks)
                    idx = np.searchsorted(h_sorted, bitmasks)
                    idx_safe = np.minimum(idx, h_sorted.size - 1)
                    hit_any = (idx < h_sorted.size) & (h_sorted[idx_safe] == bitmasks)
                    h_pass &= ~hit_any
                elif excl_m == k - 1:
                    # Exact O(M * k * log(T * k)) 5-subset uint64 lookup:
                    # Two k-subsets share >= k-1 elements iff they share at least one (k-1)-subset!
                    hist_sub_list: list[int] = []
                    for d_rec in view.draws:
                        hm = d_rec.main_bitmask_u64
                        for ball in d_rec.main_nums_sorted:
                            hist_sub_list.append(hm ^ (1 << (ball - 1)))
                    h_sub_sorted = np.unique(np.asarray(hist_sub_list, dtype=np.uint64))
                    hit_any = np.zeros(n_rows, dtype=bool)
                    for col_i in range(1, k + 1):
                        cand_sub = bitmasks ^ (
                            np.uint64(1) << (batch[f"n{col_i}"].astype(np.uint64) - np.uint64(1))
                        )
                        idx = np.searchsorted(h_sub_sorted, cand_sub)
                        idx_safe = np.minimum(idx, h_sub_sorted.size - 1)
                        hit_any |= (idx < h_sub_sorted.size) & (h_sub_sorted[idx_safe] == cand_sub)
                    h_pass &= ~hit_any
                else:
                    # General fallback for small excl_m <= k-2 using bounded 32-draw chunks
                    h_chunk = 32
                    for start in range(0, hist_masks.size, h_chunk):
                        sub = hist_masks[start : start + h_chunk]
                        inter = bitmasks[:, None] & sub[None, :]
                        hit_any = np.any(_popcount_u64(inter) >= excl_m, axis=1)
                        h_pass &= ~hit_any
            individual_filters.append(("historical_match_exclude", h_pass, JustificationTag.CROWD_AVOIDANCE_EV.value))

        if cfg.enable_complexity_band:
            ent_pass = (batch["section_shannon_entropy"] >= cfg.min_section_entropy) & (
                batch["lz_complexity_norm"] >= cfg.min_lz_norm
            )
            individual_filters.append(("complexity_entropy_band", ent_pass, JustificationTag.USER_PREFERENCE_FILTER.value))

        # Build Filter Waterfall Table
        cum_mask = np.ones(n_rows, dtype=bool)
        penalty = np.ones(n_rows, dtype=np.float32)
        waterfall: list[dict[str, Any]] = []

        for fname, fmask, jtag in individual_filters:
            ind_rate = float(np.mean(fmask))
            cum_mask &= fmask
            cum_rate = float(np.mean(cum_mask))
            rem_count = int(np.sum(cum_mask))
            penalty = np.where(fmask, penalty, penalty * np.float32(cfg.soft_penalty_factor))
            waterfall.append(
                {
                    "filter_name": fname,
                    "mode": cfg.mode,
                    "individual_pass_pct": round(ind_rate * 100.0, 2),
                    "cumulative_pass_pct": round(cum_rate * 100.0, 2),
                    "remaining_combos": rem_count,
                    "justification_tag": jtag,
                }
            )

        final_pass_rate = float(np.mean(cum_mask))
        final_remaining = int(np.sum(cum_mask))
        starved = (final_pass_rate < cfg.min_survival_rate) or (
            n_rows >= cfg.enforce_min_remaining_on_large_batch
            and final_remaining < cfg.min_remaining_combos
        )

        status = StatusFlag.STARVATION_WARN if starved else StatusFlag.OK
        relaxed_filters: list[str] = []

        # Optional auto-relaxation on starvation: demote harshest USER_PREFERENCE_FILTER to soft penalty
        if starved and cfg.mode == "hard_exclude" and cfg.auto_relax_to_soft and individual_filters:
            # Sort by harshness (lowest individual pass rate) preferring USER_PREFERENCE_FILTER first
            ranked_relax = sorted(
                range(len(individual_filters)),
                key=lambda idx: (
                    0 if individual_filters[idx][2] == JustificationTag.USER_PREFERENCE_FILTER.value else 1,
                    float(np.mean(individual_filters[idx][1])),
                ),
            )
            hard_indices = set(range(len(individual_filters)))
            for drop_idx in ranked_relax:
                hard_indices.remove(drop_idx)
                relaxed_filters.append(individual_filters[drop_idx][0])
                test_mask = np.ones(n_rows, dtype=bool)
                for keep_i in hard_indices:
                    test_mask &= individual_filters[keep_i][1]
                if float(np.mean(test_mask)) >= cfg.min_survival_rate:
                    cum_mask = test_mask
                    final_pass_rate = float(np.mean(cum_mask))
                    break

        out_mask = cum_mask if cfg.mode == "hard_exclude" else np.ones(n_rows, dtype=bool)
        return FilterResult(
            plugin_id=self.spec.plugin_id,
            mode=cfg.mode,
            mask=out_mask,
            penalty=penalty,
            exact_space_pass_rate=round(final_pass_rate, 6),
            reason_code="STARVATION_WARN" if starved else "OK",
            status=status,
            justification_tag=self.spec.justification_tag,
            diagnostics={
                "sum_band_used": [lo_sum, hi_sum],
                "waterfall": waterfall,
                "starvation_triggered": starved,
                "relaxed_to_soft": relaxed_filters,
            },
        )
