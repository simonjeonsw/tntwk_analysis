"""NIST SP 800-22 / Diehard-Adapted RNG Audit Battery with Lottery-Null Calibration (docs/03 §3.3, v1.2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import chi2 as chi2_dist, norm, poisson

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec
from src.core.rng_seed import make_rng
from src.truth_core.null_lab.multiple_testing import benjamini_hochberg_fdr
from src.truth_core.null_lab.placebo_generator import phipson_smyth_pvalue


def wald_wolfowitz_runs_test(binary_seq: np.ndarray) -> dict[str, Any]:
    """Wald-Wolfowitz runs test on a binary hit/miss sequence."""
    y = np.asarray(binary_seq, dtype=np.int8)
    n = y.size
    n1 = int(np.sum(y == 1))
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return {"runs": 1, "z": 0.0, "p_value": 1.0}
    runs = 1 + int(np.sum(y[1:] != y[:-1]))
    mu = 1.0 + (2.0 * n1 * n0) / n
    var = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / (float(n * n) * max(1.0, float(n - 1)))
    if var <= 0:
        return {"runs": runs, "z": 0.0, "p_value": 1.0}
    z = (runs - mu) / math.sqrt(var)
    p = float(2.0 * norm.sf(abs(z)))
    return {"runs": runs, "expected_runs": round(mu, 2), "z": round(z, 4), "p_value": p}


def serial_pair_uniformity_test(
    y_matrix: np.ndarray, pick_count: int
) -> dict[str, Any]:
    """Test uniformity across all C(N,2) pairs with BH FDR adjustment."""
    t_draws, n_pool = y_matrix.shape
    co_mat = y_matrix.T.astype(np.int32) @ y_matrix.astype(np.int32)
    tri_i, tri_j = np.triu_indices(n_pool, k=1)
    pair_counts = co_mat[tri_i, tri_j].astype(np.float64)

    p2 = (pick_count * (pick_count - 1)) / (n_pool * (n_pool - 1))
    mu2 = t_draws * p2
    sd2 = math.sqrt(t_draws * p2 * (1.0 - p2))
    z_vals = (pair_counts - mu2) / max(1e-9, sd2)
    p_vals = 2.0 * norm.sf(np.abs(z_vals))
    q_vals = benjamini_hochberg_fdr(p_vals)

    return {
        "n_pairs": int(pair_counts.size),
        "expected_cohits": round(mu2, 2),
        "observed_z_gt_2_count": int(np.sum(np.abs(z_vals) > 2.0)),
        "expected_z_gt_2_by_chance": round(0.04550026 * pair_counts.size, 1),
        "max_abs_z": round(float(np.max(np.abs(z_vals))), 4),
        "min_fdr_q": round(float(np.min(q_vals)), 4),
        "fdr_significant_pairs_005": int(np.sum(q_vals < 0.05)),
    }


def _unbiased_draw_sum_bits(draw_sums: np.ndarray, exact_mean_sum: float) -> np.ndarray:
    """Map draw sums around exact symmetric theoretical mean, dropping exact ties so P(bit=1) == 0.50!

    Eliminates BUG-05 where `draw_sums >= med_sum` produced 52-54% ones and p=0.0 false alarms.
    """
    non_tie = draw_sums[draw_sums != exact_mean_sum]
    return (non_tie > exact_mean_sum).astype(np.uint8)


def approximate_entropy_m2(bit_stream: np.ndarray, m: int = 2) -> dict[str, Any]:
    """NIST SP 800-22 Approximate Entropy (ApEn) test on a 1D binary stream."""
    bits = np.asarray(bit_stream, dtype=np.uint8)
    n = bits.size
    if n < 20:
        return {"stream_length": int(n), "m": m, "apen": 0.0, "chi2": 0.0, "p_value": 1.0}

    def _phi(block_len: int) -> float:
        ext = np.concatenate([bits, bits[: block_len - 1]])
        vals = np.zeros(n, dtype=np.int32)
        for b in range(block_len):
            vals = (vals << 1) | ext[b : b + n]
        counts = np.bincount(vals, minlength=1 << block_len)
        probs = counts[counts > 0] / float(n)
        return float(np.sum(probs * np.log(probs)))

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)
    apen = phi_m - phi_m1
    chi2_stat = 2.0 * n * (math.log(2.0) - apen)
    p_val = float(chi2_dist.sf(max(0.0, chi2_stat), df=1 << m))
    return {
        "stream_length": int(n),
        "bit1_frac": round(float(np.mean(bits)), 4),
        "m": m,
        "apen": round(apen, 6),
        "chi2": round(chi2_stat, 4),
        "p_value": round(p_val, 6),
    }


def nist_dft_spectral_test(series: np.ndarray, exact_mean: float | None = None) -> dict[str, Any]:
    """NIST SP 800-22 Discrete Fourier Transform (Amplitude) Spectral Test (docs/03 §3.3)."""
    x = np.asarray(series, dtype=np.float64)
    center = exact_mean if exact_mean is not None else float(np.median(x))
    x_non_tie = x[x != center]
    n = x_non_tie.size
    if n < 16:
        return {"pass_fraction": 0.95, "d_stat": 0.0, "p_value": 1.0}
    s = np.where(x_non_tie > center, 1.0, -1.0)
    fft_mag = np.abs(np.fft.rfft(s))[1 : (n // 2)]
    threshold = math.sqrt(n * math.log(1.0 / 0.05))
    n1 = int(np.sum(fft_mag < threshold))
    n_half = fft_mag.size
    n0 = 0.95 * n_half
    denom = math.sqrt(n * 0.95 * 0.05 / 4.0)
    d_stat = (n1 - n0) / max(1e-9, denom)
    p_val = float(math.erfc(abs(d_stat) / math.sqrt(2.0)))
    return {
        "n_freqs": int(n_half),
        "threshold_T": round(threshold, 4),
        "below_threshold_count": n1,
        "below_threshold_frac": round(n1 / max(1, n_half), 4),
        "d_stat": round(d_stat, 4),
        "p_value": round(p_val, 6),
    }


def _combo_lex_rank(combo_sorted: tuple[int, ...], min_num: int, max_num: int) -> int:
    """Exact 0-based combinatorial rank of sorted k-subset inside [0, C(N,k)-1]."""
    k = len(combo_sorted)
    n_total = max_num - min_num + 1
    rank = 0
    prev = 0
    for idx, val in enumerate(combo_sorted):
        v = val - min_num + 1
        for cand in range(prev + 1, v):
            rank += math.comb(n_total - cand, k - idx - 1)
        prev = v
    return rank


def birthday_spacings_test(game: GameSpec, draws: list[DrawRecord]) -> dict[str, Any]:
    """Marsaglia Diehard Birthday Spacings test on combinatorial ranks in [0, C(N,k)-1]."""
    regular = [d for d in draws if not d.is_special_event]
    m_draws = len(regular)
    if m_draws < 30:
        return {"collisions": 0, "lambda_expected": 0.0, "p_value_upper": 1.0}
    min_m, max_m, _ = game.pool_bounds("main")
    universe = game.main_combinations
    ranks = np.array(
        [_combo_lex_rank(d.main_nums_sorted, min_m, max_m) for d in regular],
        dtype=np.int64,
    )
    ranks.sort()
    spacings = np.diff(ranks)
    spacings.sort()
    collisions = int(np.sum(spacings[1:] == spacings[:-1]))
    lam = (float(m_draws) ** 3) / (4.0 * float(universe))
    p_upper = float(poisson.sf(collisions - 1, lam)) if collisions > 0 else 1.0
    return {
        "m_draws": m_draws,
        "universe_size": universe,
        "observed_spacing_collisions": collisions,
        "expected_lambda": round(lam, 4),
        "p_value_upper": round(p_upper, 6),
    }


def maurer_universal_test(bit_stream: np.ndarray, block_l: int = 6) -> dict[str, Any]:
    """Maurer's Universal Statistical Test on bit-encoded draw stream (block length L=6)."""
    bits = np.asarray(bit_stream, dtype=np.uint8)
    n_blocks = bits.size // block_l
    q_init = 10 * (1 << block_l)
    if n_blocks <= q_init + 20:
        return {"status": "INSUFFICIENT_BITS", "n_blocks": n_blocks, "p_value": None}

    trimmed = bits[: n_blocks * block_l].reshape(n_blocks, block_l)
    weights = 1 << np.arange(block_l - 1, -1, -1, dtype=np.int32)
    blocks = trimmed @ weights

    last_pos = np.zeros(1 << block_l, dtype=np.int32)
    for i in range(q_init):
        last_pos[blocks[i]] = i + 1

    k_test = n_blocks - q_init
    log_sum = 0.0
    for i in range(q_init, n_blocks):
        b = int(blocks[i])
        dist = (i + 1) - int(last_pos[b])
        log_sum += math.log2(max(1, dist))
        last_pos[b] = i + 1

    fn = log_sum / float(k_test)
    expected_fn = 5.2177052
    c_factor = 0.7 - 0.8 / block_l + (4.0 + 32.0 / block_l) * (k_test ** (-3.0 / block_l)) / 15.0
    sigma = c_factor * math.sqrt(2.954 / float(k_test))
    z = (fn - expected_fn) / max(1e-9, sigma)
    p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {
        "block_L": block_l,
        "Q_init": q_init,
        "K_test": k_test,
        "fn_stat": round(fn, 5),
        "expected_fn": expected_fn,
        "z_stat": round(z, 4),
        "p_value": round(p_val, 6),
    }


def _calibrate_against_lottery_null(
    game: GameSpec,
    t_draws: int,
    real_apen_chi2: float,
    real_dft_abs_d: float,
    real_maurer_abs_z: float | None,
    use_draw_order_parity: bool,
    b_calib: int = 200,
    master_seed: int = 2026122100,
) -> dict[str, float | None]:
    """Calibrate ApEn, DFT, and Maurer statistics against `b_calib` exact uniform lottery-null streams."""
    if b_calib <= 0 or t_draws < 20:
        return {"apen": None, "dft": None, "maurer": None}

    min_m, max_m, pick_m = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    exact_mean_sum = pick_m * (min_m + max_m) / 2.0
    rng = make_rng(master_seed, game.game_id, "nist_lottery_null_calib", t_draws, b_calib)

    apen_null = np.zeros(b_calib, dtype=np.float64)
    dft_null = np.zeros(b_calib, dtype=np.float64)
    maurer_null: list[float] = []

    for b in range(b_calib):
        # Fast exact uniform without-replacement draws (T, k) via argsort of uniform noise
        u = rng.random((t_draws, n_pool))
        picked_idx = np.argpartition(u, pick_m, axis=1)[:, :pick_m]
        nums = picked_idx + min_m
        if not use_draw_order_parity:
            nums.sort(axis=1)
        sums = nums.sum(axis=1).astype(np.float64)

        bits = _unbiased_draw_sum_bits(sums, exact_mean_sum)
        apen_null[b] = approximate_entropy_m2(bits, m=2)["chi2"]
        dft_null[b] = abs(nist_dft_spectral_test(sums, exact_mean=exact_mean_sum)["d_stat"])

        if real_maurer_abs_z is not None:
            p_bits = (nums.ravel() & 1).astype(np.uint8)
            m_res = maurer_universal_test(p_bits, block_l=6)
            if m_res.get("z_stat") is not None:
                maurer_null.append(abs(float(m_res["z_stat"])))

    return {
        "apen": round(phipson_smyth_pvalue(real_apen_chi2, apen_null, higher_is_better=True), 4),
        "dft": round(phipson_smyth_pvalue(real_dft_abs_d, dft_null, higher_is_better=True), 4),
        "maurer": (
            round(phipson_smyth_pvalue(real_maurer_abs_z, maurer_null, higher_is_better=True), 4)
            if (real_maurer_abs_z is not None and maurer_null)
            else None
        ),
    }


def run_nist_rng_battery(
    game: GameSpec,
    draws: list[DrawRecord],
    y_matrix: np.ndarray,
    b_calib: int = 200,
    master_seed: int = 2026122100,
) -> dict[str, Any]:
    """Run complete NIST/Diehard-adapted RNG audit battery with exact lottery-null calibration."""
    min_m, max_m, pick_m = game.pool_bounds("main")
    n_pool = max_m - min_m + 1
    exact_mean_sum = pick_m * (min_m + max_m) / 2.0

    # 1. Per-number Wald-Wolfowitz runs test + BH FDR
    runs_p = [wald_wolfowitz_runs_test(y_matrix[:, i])["p_value"] for i in range(n_pool)]
    runs_q = benjamini_hochberg_fdr(runs_p)

    # 2. Serial / Pair uniformity
    pair_res = serial_pair_uniformity_test(y_matrix, pick_m)

    # 3. Draw-sum series for DFT Spectral Test & unbiased (tie-dropped) IID bit stream for ApEn (BUG-05 fix!)
    regular = [d for d in draws if not d.is_special_event]
    draw_sums = np.array([sum(d.main_nums_sorted) for d in regular], dtype=np.float64)
    dft_res = nist_dft_spectral_test(draw_sums, exact_mean=exact_mean_sum)

    iid_draw_bits = _unbiased_draw_sum_bits(draw_sums, exact_mean_sum)
    apen_res = approximate_entropy_m2(iid_draw_bits, m=2)

    has_do = any(d.main_nums_draw_order is not None for d in regular)
    ball_parity_bits = np.array(
        [
            n & 1
            for d in regular
            for n in (d.main_nums_draw_order if d.main_nums_draw_order else d.main_nums_sorted)
        ],
        dtype=np.uint8,
    )
    maurer_res = maurer_universal_test(ball_parity_bits, block_l=6)

    # Exact lottery-null Monte Carlo calibration (P1-05)
    calib = _calibrate_against_lottery_null(
        game=game,
        t_draws=len(regular),
        real_apen_chi2=float(apen_res["chi2"]),
        real_dft_abs_d=abs(float(dft_res["d_stat"])),
        real_maurer_abs_z=abs(float(maurer_res["z_stat"])) if maurer_res.get("z_stat") is not None else None,
        use_draw_order_parity=has_do,
        b_calib=b_calib,
        master_seed=master_seed,
    )
    apen_res["calibrated_lottery_null_p"] = calib["apen"]
    apen_res["calib_streams_B"] = b_calib
    dft_res["calibrated_lottery_null_p"] = calib["dft"]
    dft_res["calib_streams_B"] = b_calib
    maurer_res["calibrated_lottery_null_p"] = calib["maurer"]
    maurer_res["calib_streams_B"] = b_calib

    bday_res = birthday_spacings_test(game, regular)

    return {
        "runs_test": {
            "n_balls": n_pool,
            "min_raw_p": round(float(np.min(runs_p)), 6),
            "min_fdr_q": round(float(np.min(runs_q)), 6),
            "fdr_sig_count_005": int(np.sum(runs_q < 0.05)),
        },
        "serial_pair_uniformity": pair_res,
        "dft_spectral_draw_sum": dft_res,
        "approximate_entropy_m2": apen_res,
        "maurer_universal": maurer_res,
        "birthday_spacings": bday_res,
    }
