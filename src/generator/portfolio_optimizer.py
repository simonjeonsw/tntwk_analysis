"""Portfolio Diversity Optimizer & Generalized Combinatorial Covering Wheel L(v,k,t if m) (docs/07 §2, INV-08)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from src.core.canonical_models import JustificationTag, PortfolioResult, StatusFlag, Ticket
from src.core.game_spec import GameSpec
from src.core.rng_seed import make_rng
from src.truth_core.crowd_ev.split_payout_ev import jackpot_lift_ratio


def schoenheim_lower_bound(v: int, k: int, t: int) -> int:
    """Exact Schönheim lower bound L(v, k, t) for classical covering design C(v, k, t) (docs/07 §2.2).

    Verified bounds: L(7,4,3)=11, L(12,6,3)=14, L(10,6,4)=19, L(12,6,4)=36.
    """
    if t <= 0:
        return 1
    if t > k or k > v:
        raise ValueError(f"Invalid covering parameters: v={v}, k={k}, t={t}")
    bound = 1
    for j in range(t - 1, -1, -1):
        bound = math.ceil(((v - j) * bound) / (k - j))
    return int(bound)


def _pairwise_distance_matrices(
    tickets_main: list[tuple[int, ...]]
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[float]]]:
    b = len(tickets_main)
    overlap = [[0] * b for _ in range(b)]
    ticket_dist = [[0] * b for _ in range(b)]
    hamming = [[0] * b for _ in range(b)]
    jaccard = [[0.0] * b for _ in range(b)]
    sets = [set(t) for t in tickets_main]
    for i in range(b):
        k = len(sets[i])
        for j in range(b):
            s = len(sets[i] & sets[j])
            overlap[i][j] = s
            ticket_dist[i][j] = k - s
            hamming[i][j] = 2 * (k - s)
            jaccard[i][j] = round(s / max(1, 2 * k - s), 4)
    return overlap, ticket_dist, hamming, jaccard


def optimize_diversified_portfolio(
    sampler_result: dict[str, Any],
    budget_tickets: int,
    game: GameSpec,
    max_pairwise_overlap: int = 2,
    max_number_exposure_frac: float = 0.45,
    lambda_div: float = 1.5,
    zone2_probs: dict[int, float] | None = None,
    seed: int = 2026122100,
) -> PortfolioResult:
    """Select B diversified tickets via Greedy Max-Min + 2-opt Swap Local Search (VARIANCE_SHAPING_ONLY)."""
    pool = sampler_result["pool"]
    combos: np.ndarray = pool["combos"]
    masks: np.ndarray = pool["bitmasks"]
    p_mix: np.ndarray = pool["p_mix"]
    crowd_mult: np.ndarray = pool["crowd_mult"]
    lam_unif = float(sampler_result.get("lam_unif", 10.0))

    n_cand, k = combos.shape
    b = min(budget_tickets, n_cand)
    max_exp = max(1, math.ceil(max_number_exposure_frac * b))
    log_p = np.log(np.maximum(1e-300, p_mix))

    selected_idx: list[int] = []
    ball_counts: dict[int, int] = {}

    # Stage 1: Greedy constrained selection
    for step in range(b):
        best_i = -1
        best_obj = -1e18
        for idx in range(n_cand):
            if idx in selected_idx:
                continue
            c = combos[idx]
            # Check exposure cap (relax only on fallback if no candidate satisfies)
            if any(ball_counts.get(int(x), 0) >= max_exp for x in c):
                continue
            m_idx = int(masks[idx])
            ov_sq = 0
            violated = False
            for s_i in selected_idx:
                ov = (m_idx & int(masks[s_i])).bit_count()
                if ov > max_pairwise_overlap:
                    violated = True
                    break
                ov_sq += ov * ov
            if violated:
                continue
            obj = float(log_p[idx]) - lambda_div * float(ov_sq)
            if obj > best_obj:
                best_obj = obj
                best_i = idx

        # Relax overlap/exposure cleanly if strict constraints exhaust pool
        if best_i == -1:
            for idx in range(n_cand):
                if idx not in selected_idx:
                    m_idx = int(masks[idx])
                    ov_sq = sum(((m_idx & int(masks[s_i])).bit_count()) ** 2 for s_i in selected_idx)
                    obj = float(log_p[idx]) - lambda_div * float(ov_sq)
                    if obj > best_obj:
                        best_obj = obj
                        best_i = idx

        selected_idx.append(best_i)
        for x in combos[best_i]:
            ball_counts[int(x)] = ball_counts.get(int(x), 0) + 1

    # Stage 2: 2-opt Local Search improvement (bounded passes)
    def _portfolio_obj(indices: list[int]) -> float:
        tot = sum(float(log_p[i]) for i in indices)
        pen = 0.0
        for a_i in range(len(indices)):
            ma = int(masks[indices[a_i]])
            for b_i in range(a_i + 1, len(indices)):
                ov = (ma & int(masks[indices[b_i]])).bit_count()
                pen += ov * ov
        return tot - lambda_div * pen

    cur_obj = _portfolio_obj(selected_idx)
    scan_limit = min(n_cand, 250)
    for pos in range(b):
        for cand in range(scan_limit):
            if cand in selected_idx:
                continue
            trial = list(selected_idx)
            trial[pos] = cand
            # Respect max pairwise overlap
            ma = int(masks[cand])
            if any((ma & int(masks[trial[j]])).bit_count() > max_pairwise_overlap for j in range(b) if j != pos):
                continue
            t_obj = _portfolio_obj(trial)
            if t_obj > cur_obj + 1e-6:
                selected_idx = trial
                cur_obj = t_obj

    # Stratified Zone-2 assignment for dual-pool games (tw_superlotto638)
    rng = make_rng(seed, game.game_id, "zone2_assign")
    sec_picks: list[int | None] = [None] * b
    if game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool":
        min_s, max_s, _ = game.pool_bounds("secondary")
        s_vals = list(range(min_s, max_s + 1))
        if zone2_probs:
            p_arr = np.array([max(1e-6, zone2_probs.get(x, 1.0 / len(s_vals))) for x in s_vals])
            p_arr /= p_arr.sum()
        else:
            p_arr = np.full(len(s_vals), 1.0 / len(s_vals))
        if b >= len(s_vals):
            # Stratified balance: cover all 8 Zone-2 balls first, then sample remaining
            order_s = sorted(s_vals, key=lambda x: -p_arr[x - min_s])
            sec_list = list(order_s)
            extra = list(rng.choice(s_vals, size=b - len(s_vals), p=p_arr))
            sec_picks = [int(x) for x in (sec_list + extra)]
        else:
            sec_picks = [int(x) for x in rng.choice(s_vals, size=b, replace=False, p=p_arr)]

    tickets: list[Ticket] = []
    for t_i, idx in enumerate(selected_idx):
        main_t = tuple(int(x) for x in combos[idx])
        cm = float(crowd_mult[idx])
        lam_c = lam_unif * cm
        jp_lift = float(jackpot_lift_ratio(lam_c, lam_unif))
        tickets.append(
            Ticket(
                ticket_idx=t_i + 1,
                main=main_t,
                secondary=sec_picks[t_i],
                predicted_crowd_multiplier=round(cm, 4),
                predicted_lambda_co_winners=round(lam_c, 4),
                predicted_jackpot_lift_ratio=round(jp_lift, 4),
                relative_jackpot_share_lift_pct=round((jp_lift - 1.0) * 100.0, 2),
                hybrid_score=round(float(p_mix[idx]), 10),
                metadata={
                    "num_sum": int(pool["num_sum"][idx]),
                    "ac_value": int(pool["ac_value"][idx]),
                    "odd_count": int(pool["odd_count"][idx]),
                    "lz_norm": round(float(pool["lz_norm"][idx]), 4),
                },
            )
        )

    ov_m, td_m, hm_m, jc_m = _pairwise_distance_matrices([t.main for t in tickets])
    return PortfolioResult(
        tickets=tickets,
        effective_pool_size=sampler_result.get("effective_pool_size_n_eff"),
        overlap_matrix=ov_m,
        ticket_distance_matrix=td_m,
        binary_hamming_matrix=hm_m,
        jaccard_matrix=jc_m,
        expected_split_summary={
            "mean_crowd_multiplier": round(float(np.mean([t.predicted_crowd_multiplier or 1.0 for t in tickets])), 4),
            "mean_jackpot_lift_ratio": round(float(np.mean([t.predicted_jackpot_lift_ratio or 1.0 for t in tickets])), 4),
            "lam_unif": round(lam_unif, 4),
        },
        status=StatusFlag.OK,
        justification_tag=JustificationTag.VARIANCE_SHAPING_ONLY,
        diagnostics={"max_pairwise_overlap_target": max_pairwise_overlap, "exposure_cap": max_exp},
    )


def build_covering_wheel(
    candidate_numbers: list[int],
    k: int,
    t_guarantee: int,
    m_if: int | None = None,
    budget_tickets: int | None = None,
    seed: int = 2026122100,
    sa_iters: int = 400,
) -> dict[str, Any]:
    """Build & certify Generalized Combinatorial Covering Wheel L(v, k, t-if-m) using uint64 bitmasks.

    Explicitly stamped VARIANCE_SHAPING_ONLY (INV-08): does NOT increase expected value (EV).
    """
    cand_sorted = sorted(set(int(x) for x in candidate_numbers))
    v = len(cand_sorted)
    m_target = t_guarantee if m_if is None else int(m_if)
    if v < k or t_guarantee > m_target or m_target > v:
        raise ValueError(f"Invalid wheel params: v={v}, k={k}, t={t_guarantee}, m={m_target}")

    lower_bound = schoenheim_lower_bound(v, k, t_guarantee) if m_target == t_guarantee else None
    b_limit = budget_tickets if budget_tickets is not None else (lower_bound or math.comb(v, k))
    impossible_100 = (lower_bound is not None) and (b_limit < lower_bound)

    # Enumerate all C(v, k) candidate tickets & C(v, m) target subsets as uint64 bitmasks
    all_tickets = list(itertools.combinations(cand_sorted, k))
    ticket_masks = np.array(
        [sum(1 << (x - 1) for x in tk) for tk in all_tickets], dtype=np.uint64
    )
    all_subsets = list(itertools.combinations(cand_sorted, m_target))
    if len(all_subsets) > 500_000:
        raise ValueError(f"C({v},{m_target})={len(all_subsets)} exceeds exact verification limit (500,000).")
    subset_masks = np.array(
        [sum(1 << (x - 1) for x in sb) for sb in all_subsets], dtype=np.uint64
    )
    n_sub = subset_masks.size

    # Precompute bitmask coverage helper (popcount(ticket & subset) >= t_guarantee)
    def _popcount_vec(arr: np.ndarray) -> np.ndarray:
        x = arr.copy()
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)

    # Build boolean coverage matrix C[ticket_i, subset_j] when small enough (< 50M entries)
    n_tk = ticket_masks.size
    use_cov_mat = (n_tk * n_sub) <= 40_000_000
    cov_mat: np.ndarray | None = None
    if use_cov_mat:
        cov_mat = _popcount_vec(ticket_masks[:, None] & subset_masks[None, :]) >= t_guarantee

    # Stage 1: Greedy Set-Cover up to budget_tickets (or until 100% covered if budget not fixed)
    selected: list[int] = []
    covered = np.zeros(n_sub, dtype=bool)
    max_picks = min(b_limit, n_tk)

    for _ in range(max_picks):
        if np.all(covered):
            break
        uncov_idx = np.flatnonzero(~covered)
        if cov_mat is not None:
            gains = cov_mat[:, uncov_idx].sum(axis=1)
        else:
            sub_uncov = subset_masks[uncov_idx]
            gains = np.array(
                [int(np.sum(_popcount_vec(tm & sub_uncov) >= t_guarantee)) for tm in ticket_masks]
            )
        for s_i in selected:
            gains[s_i] = -1
        best_tk = int(np.argmax(gains))
        selected.append(best_tk)
        if cov_mat is not None:
            covered |= cov_mat[best_tk]
        else:
            covered |= _popcount_vec(ticket_masks[best_tk] & subset_masks) >= t_guarantee

    # Stage 2: Simulated Annealing / Swap refinement if uncovered subsets remain & cov_mat available
    if cov_mat is not None and not np.all(covered) and sa_iters > 0 and len(selected) > 0:
        rng = make_rng(seed, "wheel_sa", v, k, t_guarantee)
        cov_counts = cov_mat[selected].sum(axis=0).astype(np.int32)
        cur_uncov = int(np.sum(cov_counts == 0))
        sel_set = set(selected)
        for it in range(sa_iters):
            if cur_uncov == 0:
                break
            pos = int(rng.integers(0, len(selected)))
            old_tk = selected[pos]
            # Pick a random candidate that covers at least one currently uncovered subset
            uncov_s = np.flatnonzero(cov_counts == 0)
            target_s = int(uncov_s[int(rng.integers(0, uncov_s.size))])
            cands = np.flatnonzero(cov_mat[:, target_s])
            new_tk = int(cands[int(rng.integers(0, cands.size))])
            if new_tk in sel_set:
                continue
            trial_counts = cov_counts - cov_mat[old_tk].astype(np.int32) + cov_mat[new_tk].astype(np.int32)
            new_uncov = int(np.sum(trial_counts == 0))
            if new_uncov <= cur_uncov:
                sel_set.remove(old_tk)
                sel_set.add(new_tk)
                selected[pos] = new_tk
                cov_counts = trial_counts
                cur_uncov = new_uncov
        covered = cov_counts > 0

    # Exact verification certificate
    n_covered = int(np.sum(covered))
    cov_pct = 100.0 * n_covered / float(n_sub)
    wheel_tickets = [all_tickets[i] for i in selected]
    ov_m, td_m, hm_m, jc_m = _pairwise_distance_matrices(wheel_tickets)

    return {
        "wheel_spec": f"L(v={v}, k={k}, {t_guarantee}-if-{m_target})",
        "candidate_numbers": cand_sorted,
        "schoenheim_lower_bound": lower_bound,
        "budget_requested": budget_tickets,
        "tickets_generated": len(wheel_tickets),
        "budget_below_lower_bound_warn": impossible_100,
        "total_m_subsets": n_sub,
        "covered_m_subsets": n_covered,
        "coverage_pct": round(cov_pct, 4),
        "exact_100pct_guarantee": bool(n_covered == n_sub),
        "justification_tag": JustificationTag.VARIANCE_SHAPING_ONLY.value,
        "certificate_text": (
            f"Wheel: v={v}, k={k}, target={t_guarantee}-if-{m_target}, B={len(wheel_tickets)} tickets "
            f"-> {m_target}-subset coverage = {cov_pct:.2f}% ({n_covered}/{n_sub}) "
            f"| Note: VARIANCE_SHAPING_ONLY"
        ),
        "tickets": [list(t) for t in wheel_tickets],
        "overlap_matrix": ov_m,
    }


def build_wheel_portfolio(
    wheel_cert: dict[str, Any],
    game: GameSpec,
    lam_unif: float,
    effective_pool_size: float | None = None,
    deconv_gamma: dict[int, float] | None = None,
    fitted_glm_betas: dict[str, float] | None = None,
    mean_m_norm: float = 1.0,
    crowd_model_mode: str = "EMPIRICAL_NB2_GLM_DECONV",
    zone2_probs: dict[int, float] | None = None,
    seed: int = 2026122100,
) -> PortfolioResult:
    """Convert covering wheel ticket tuples into a full PortfolioResult with calibrated Crowd-EV metadata."""
    from src.features.grid_projector import get_official_slip_projection
    from src.truth_core.crowd_ev.poisson_crowd_model import evaluate_empirical_crowd_log_mult

    raw_tickets = [tuple(int(x) for x in tk) for tk in wheel_cert["tickets"]]
    b = len(raw_tickets)
    _, _, k = game.pool_bounds("main")
    proj = get_official_slip_projection(game, "main")
    b_lo, b_hi = game.cultural_crowd_priors.birthday_range
    lucky = set(game.cultural_crowd_priors.lucky_numbers)
    unlucky = set(game.cultural_crowd_priors.unlucky_numbers)

    # Build minimal batch_dict so wheel tickets use the EXACT same Crowd-EV evaluator!
    cols: dict[str, np.ndarray] = {f"n{i}": np.array([t[i - 1] for t in raw_tickets], dtype=np.uint8) for i in range(1, k + 1)}
    cols["num_sum"] = np.array([sum(t) for t in raw_tickets], dtype=np.uint16)
    cols["birthday_count_1_31"] = np.array([sum(1 for x in t if b_lo <= x <= b_hi) for t in raw_tickets], dtype=np.uint8)
    cols["lucky_count"] = np.array([sum(1 for x in t if x in lucky) for t in raw_tickets], dtype=np.uint8)
    cols["unlucky_count"] = np.array([sum(1 for x in t if x in unlucky) for t in raw_tickets], dtype=np.uint8)
    cols["consec_pair_count"] = np.array(
        [sum(1 for a, c in zip(t[:-1], t[1:]) if c - a == 1) for t in raw_tickets], dtype=np.uint8
    )
    cols["same_last_digit_max"] = np.array(
        [int(np.bincount([x % 10 for x in t], minlength=10).max()) for t in raw_tickets], dtype=np.uint8
    )
    max_cols = []
    for t in raw_tickets:
        rc = [proj.coords[x] for x in t]
        rm: dict[int, int] = {}
        cm: dict[int, int] = {}
        d1: dict[int, int] = {}
        d2: dict[int, int] = {}
        for r_i, c_i in rc:
            rm[r_i] = rm.get(r_i, 0) + 1
            cm[c_i] = cm.get(c_i, 0) + 1
            d1[r_i - c_i] = d1.get(r_i - c_i, 0) + 1
            d2[r_i + c_i] = d2.get(r_i + c_i, 0) + 1
        max_cols.append(max(max(rm.values()), max(cm.values()), max(d1.values()), max(d2.values())))
    cols["slip_max_collinear"] = np.array(max_cols, dtype=np.uint8)

    if crowd_model_mode in ("EMPIRICAL_NB2_GLM_DECONV", "EMPIRICAL_DECONV_ONLY"):
        log_m = evaluate_empirical_crowd_log_mult(cols, game, deconv_gamma, fitted_glm_betas)
        mults = np.exp(log_m) / max(1e-9, mean_m_norm)
    else:
        mults = np.ones(b, dtype=np.float64)

    rng = make_rng(seed, game.game_id, "wheel_zone2_assign")
    sec_picks: list[int | None] = [None] * b
    if game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool":
        min_s, max_s, _ = game.pool_bounds("secondary")
        s_vals = list(range(min_s, max_s + 1))
        if zone2_probs:
            p_arr = np.array([max(1e-6, zone2_probs.get(x, 1.0 / len(s_vals))) for x in s_vals])
            p_arr /= p_arr.sum()
        else:
            p_arr = np.full(len(s_vals), 1.0 / len(s_vals))
        sec_picks = [int(x) for x in rng.choice(s_vals, size=b, replace=(b > len(s_vals)), p=p_arr)]

    tickets: list[Ticket] = []
    for i, tk in enumerate(raw_tickets):
        cm_val = float(mults[i])
        lam_c = lam_unif * cm_val
        jp_lift = float(jackpot_lift_ratio(lam_c, lam_unif))
        diffs = {abs(a - c) for a, c in itertools.combinations(tk, 2)}
        ac_val = len(diffs) - (k - 1)
        tickets.append(
            Ticket(
                ticket_idx=i + 1,
                main=tk,
                secondary=sec_picks[i],
                predicted_crowd_multiplier=round(cm_val, 4),
                predicted_lambda_co_winners=round(lam_c, 4),
                predicted_jackpot_lift_ratio=round(jp_lift, 4),
                relative_jackpot_share_lift_pct=round((jp_lift - 1.0) * 100.0, 2),
                metadata={
                    "num_sum": int(sum(tk)),
                    "ac_value": int(ac_val),
                    "odd_count": int(sum(1 for x in tk if x % 2 == 1)),
                    "lz_norm": None,
                    "source": "COVERING_WHEEL_REPLACE_PORTFOLIO",
                },
            )
        )

    ov_m, td_m, hm_m, jc_m = _pairwise_distance_matrices(raw_tickets)
    return PortfolioResult(
        tickets=tickets,
        effective_pool_size=effective_pool_size,
        overlap_matrix=ov_m,
        ticket_distance_matrix=td_m,
        binary_hamming_matrix=hm_m,
        jaccard_matrix=jc_m,
        coverage_certificate=wheel_cert,
        expected_split_summary={
            "mean_crowd_multiplier": round(float(np.mean([t.predicted_crowd_multiplier or 1.0 for t in tickets])), 4),
            "mean_jackpot_lift_ratio": round(float(np.mean([t.predicted_jackpot_lift_ratio or 1.0 for t in tickets])), 4),
            "lam_unif": round(lam_unif, 4),
            "crowd_model_mode": crowd_model_mode,
        },
        status=StatusFlag.OK,
        justification_tag=JustificationTag.VARIANCE_SHAPING_ONLY,
        diagnostics={"wheel_mode": "replace_portfolio", "wheel_spec": wheel_cert["wheel_spec"]},
    )
