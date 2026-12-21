"""Chunked Vectorized Exhaustive Combination Feature Store Builder (docs/02 §4, ADR-002, ADR-004).

Precomputes exact draw-independent static features across the entire combination universe:
- kr_lotto645:      8,145,060 rows -> data/exhaustive/kr_lotto645_main.parquet
- tw_biglotto649:  13,983,816 rows -> data/exhaustive/tw_biglotto649_main.parquet
- tw_superlotto638: 2,760,681 Zone-1 rows + 8-row Zone-2 Parquet (exact 22,085,448 coverage)
"""

from __future__ import annotations

import itertools
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.game_spec import GameSpec, load_all_game_specs
from src.features.grid_projector import get_official_slip_projection


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def _lz76_complexity_seq(seq: tuple[int, ...]) -> int:
    """Exact Lempel-Ziv (LZ76) parsing phrase count on a short integer sequence."""
    n = len(seq)
    if n == 0:
        return 0
    i = 0
    k = 1
    l = 1
    c = 1
    while True:
        if l + k > n:
            c += 1
            break
        if seq[i + k - 1] == seq[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            i += 1
            if i == l:
                c += 1
                l += k
                if l >= n:
                    break
                i = 0
                k = 1
            else:
                k = 1
    return c


def _build_delta_lz_lookup() -> dict[tuple[int, int, int, int, int], float]:
    """Precompute exact normalized LZ76 complexity for all 52 canonical 5-element equality patterns."""
    # Canonical pattern maps each position 0..4 to its first-occurrence label in 0..4
    patterns: set[tuple[int, int, int, int, int]] = set()

    def _gen(prefix: list[int], next_label: int) -> None:
        if len(prefix) == 5:
            patterns.add(tuple(prefix))  # type: ignore[arg-type]
            return
        for lbl in range(next_label):
            _gen(prefix + [lbl], next_label)
        _gen(prefix + [next_label], next_label + 1)

    _gen([], 0)
    max_c = _lz76_complexity_seq((0, 1, 2, 3, 4))
    return {p: float(_lz76_complexity_seq(p)) / float(max_c) for p in patterns}


_DELTA_LZ_MAP = _build_delta_lz_lookup()
# Pack canonical 5-tuple (each entry 0..4) into base-5 integer 0..3124 for O(1) vectorized lookup
_DELTA_LZ_LUT = np.zeros(5**5, dtype=np.float32)
for _pat, _val in _DELTA_LZ_MAP.items():
    _idx = (((_pat[0] * 5 + _pat[1]) * 5 + _pat[2]) * 5 + _pat[3]) * 5 + _pat[4]
    _DELTA_LZ_LUT[_idx] = _val


def _vectorized_delta_lz_norm(deltas: np.ndarray) -> np.ndarray:
    """Compute exact normalized LZ76 complexity of 5-delta sequence in vectorized NumPy."""
    # Canonicalize each delta column 0..4 into its first-seen label 0..4
    m = deltas.shape[0]
    d0 = deltas[:, 0]
    d1 = deltas[:, 1]
    d2 = deltas[:, 2]
    d3 = deltas[:, 3]
    d4 = deltas[:, 4]

    c0 = np.zeros(m, dtype=np.int32)
    nxt = np.ones(m, dtype=np.int32)

    eq10 = d1 == d0
    c1 = np.where(eq10, 0, nxt)
    nxt = nxt + (~eq10).astype(np.int32)

    eq20 = d2 == d0
    eq21 = d2 == d1
    c2 = np.where(eq20, 0, np.where(eq21, c1, nxt))
    nxt = nxt + (~(eq20 | eq21)).astype(np.int32)

    eq30 = d3 == d0
    eq31 = d3 == d1
    eq32 = d3 == d2
    c3 = np.where(eq30, 0, np.where(eq31, c1, np.where(eq32, c2, nxt)))
    nxt = nxt + (~(eq30 | eq31 | eq32)).astype(np.int32)

    eq40 = d4 == d0
    eq41 = d4 == d1
    eq42 = d4 == d2
    eq43 = d4 == d3
    c4 = np.where(
        eq40, 0, np.where(eq41, c1, np.where(eq42, c2, np.where(eq43, c3, nxt)))
    )

    code = (((c0 * 5 + c1) * 5 + c2) * 5 + c3) * 5 + c4
    return _DELTA_LZ_LUT[code]


def _vectorized_mst_length(combos: np.ndarray, dist_mat: np.ndarray) -> np.ndarray:
    """Exact Prim's MST Euclidean length for k=6 points in vectorized NumPy."""
    m, k = combos.shape
    # Extract pairwise distance tensor (M, k, k)
    d_sub = dist_mat[combos[:, :, None], combos[:, None, :]]  # float32 (M, 6, 6)
    in_tree = np.zeros((m, k), dtype=bool)
    in_tree[:, 0] = True
    min_dist = d_sub[:, 0, :].copy()
    min_dist[:, 0] = np.inf
    total = np.zeros(m, dtype=np.float32)
    row_idx = np.arange(m)
    for _ in range(k - 1):
        u = np.argmin(min_dist, axis=1)
        total += min_dist[row_idx, u]
        in_tree[row_idx, u] = True
        new_edges = d_sub[row_idx, u, :]
        min_dist = np.minimum(min_dist, new_edges)
        min_dist[in_tree] = np.inf
    return total


def _vectorized_convex_hull_area_k6(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Exact 2D Convex Hull Area for k=6 points using vectorized Gift Wrapping (Jarvis March).

    Since every combo has k=6 points, the convex hull has at most 6 edges. Starting from the
    leftmost-lowest vertex p0, each Jarvis step picks the next CCW vertex with maximum clockwise
    turn (minimum cross product, tie-breaking by farthest distance) across the entire chunk.
    """
    m, k = px.shape
    # Lexicographically smallest (x, y) starting vertex
    lex_key = px * 100.0 + py
    start = np.argmin(lex_key, axis=1)
    row_idx = np.arange(m)

    cur = start.copy()
    area2 = np.zeros(m, dtype=np.float32)
    finished = np.zeros(m, dtype=bool)

    for _ in range(k):
        cx = px[row_idx, cur]  # (M,)
        cy = py[row_idx, cur]  # (M,)
        # Pick initial candidate != cur
        cand = (cur + 1) % k
        for j in range(k):
            # Test if vertex j is strictly more clockwise than cand relative to cur
            # cross((cand - cur), (j - cur)) < 0 => j is further right (outer CW boundary)
            ax = px[row_idx, cand] - cx
            ay = py[row_idx, cand] - cy
            bx = px[:, j] - cx
            by = py[:, j] - cy
            cross = ax * by - ay * bx
            dist_a = ax * ax + ay * ay
            dist_b = bx * bx + by * by
            not_cur = j != cur
            better = not_cur & (
                (cand == cur)
                | (cross < -1e-6)
                | ((np.abs(cross) <= 1e-6) & (dist_b > dist_a))
            )
            cand = np.where(better, j, cand)

        nx = px[row_idx, cand]
        ny = py[row_idx, cand]
        # Accumulate signed shoelace term only while hull loop is not closed
        step_cross = cx * ny - cy * nx
        area2 += np.where(finished, 0.0, step_cross)
        cur = cand
        finished |= cur == start
        if np.all(finished):
            break

    return np.abs(area2) * np.float32(0.5)


def _shannon_entropy_from_counts(counts: np.ndarray, total: float) -> np.ndarray:
    """Compute Shannon entropy (bits) along axis=1 for integer count arrays."""
    probs = counts.astype(np.float32) / np.float32(total)
    safe_p = np.where(probs > 0, probs, np.float32(1.0))
    return -np.sum(np.where(probs > 0, probs * np.log2(safe_p), np.float32(0.0)), axis=1)


def _compute_chunk_table(
    combos: np.ndarray,
    start_id: int,
    game: GameSpec,
    precomp: dict[str, Any],
) -> pa.Table:
    m, k = combos.shape
    assert k == 6, f"Exhaustive feature schema expects k=6, got k={k}"

    combo_id = np.arange(start_id, start_id + m, dtype=np.uint32)
    c64 = combos.astype(np.uint64)
    bitmask = np.bitwise_or.reduce(np.uint64(1) << (c64 - np.uint64(1)), axis=1)

    # Arithmetic & Parity
    num_sum = combos.sum(axis=1, dtype=np.uint16)
    odd_count = (combos & 1).sum(axis=1, dtype=np.uint8)
    low_count = (combos <= precomp["midpoint"]).sum(axis=1, dtype=np.uint8)

    # AC value: distinct positive pairwise differences - (k - 1)
    pair_diffs = combos[:, precomp["pair_j"]] - combos[:, precomp["pair_i"]]  # (M, 15) uint8
    pair_diffs.sort(axis=1)
    distinct_diffs = 1 + (pair_diffs[:, 1:] != pair_diffs[:, :-1]).sum(axis=1, dtype=np.uint8)
    ac_value = (distinct_diffs - np.uint8(k - 1)).astype(np.uint8)

    prime_count = precomp["is_prime"][combos].sum(axis=1, dtype=np.uint8)
    mult3_count = (combos % 3 == 0).sum(axis=1, dtype=np.uint8)
    mult5_count = (combos % 5 == 0).sum(axis=1, dtype=np.uint8)
    mult7_count = (combos % 7 == 0).sum(axis=1, dtype=np.uint8)

    # Deltas & Bitmask AP structure (d = 1..10)
    deltas = np.diff(combos, axis=1).astype(np.uint8)  # (M, 5)
    consec_pair_count = (deltas == 1).sum(axis=1, dtype=np.uint8)

    max_ap_len_any_d = np.ones(m, dtype=np.uint8)
    ap_step_of_max = np.zeros(m, dtype=np.uint8)
    max_consec_run = np.ones(m, dtype=np.uint8)
    max_ap_len_d2 = np.ones(m, dtype=np.uint8)

    for d in range(1, 11):
        m2 = bitmask & (bitmask >> np.uint64(d))
        m3 = m2 & (bitmask >> np.uint64(2 * d))
        m4 = m3 & (bitmask >> np.uint64(3 * d))
        m5 = m4 & (bitmask >> np.uint64(4 * d))
        m6 = m5 & (bitmask >> np.uint64(5 * d))
        ap_len = (
            np.uint8(1)
            + (m2 > 0).astype(np.uint8)
            + (m3 > 0).astype(np.uint8)
            + (m4 > 0).astype(np.uint8)
            + (m5 > 0).astype(np.uint8)
            + (m6 > 0).astype(np.uint8)
        )
        if d == 1:
            max_consec_run = ap_len
        elif d == 2:
            max_ap_len_d2 = ap_len
        better = ap_len > max_ap_len_any_d
        max_ap_len_any_d = np.where(better, ap_len, max_ap_len_any_d)
        ap_step_of_max = np.where(better, np.uint8(d), ap_step_of_max)

    # Digit & Section Structure
    last_digits = (combos % 10).astype(np.uint8)
    last_digit_sum = last_digits.sum(axis=1, dtype=np.uint8)
    digit_root_sum = precomp["digit_root"][combos].sum(axis=1, dtype=np.uint8)

    ld_counts = np.zeros((m, 10), dtype=np.uint8)
    for col_i in range(k):
        ld_counts[np.arange(m), last_digits[:, col_i]] += 1
    same_last_digit_max = ld_counts.max(axis=1).astype(np.uint8)
    unique_last_digits = (ld_counts > 0).sum(axis=1, dtype=np.uint8)

    n_sec = precomp["n_sections"]
    sec_ids = precomp["section_id"][combos]
    sec_counts = np.zeros((m, n_sec), dtype=np.uint8)
    row_arange = np.arange(m)
    for col_i in range(k):
        sec_counts[row_arange, sec_ids[:, col_i]] += 1
    empty_decade_count = (sec_counts == 0).sum(axis=1, dtype=np.uint8)
    max_decade_count = sec_counts.max(axis=1).astype(np.uint8)

    # Information-Theoretic Complexity
    section_shannon_entropy = _shannon_entropy_from_counts(sec_counts, float(k))

    # Delta Shannon entropy: count frequency of each distinct delta in d1..d5
    # Sort deltas (M, 5) and compute run counts without allocating huge bincount array
    sd = np.sort(deltas, axis=1)
    # Count occurrences of each element at positions 0..4 via pairwise equality matrix (M, 5, 5)
    # Better: frequency of each of the 5 slots; divide by multiplicity so each unique value contributes once
    eq_mat = sd[:, :, None] == sd[:, None, :]  # (M, 5, 5)
    mult = eq_mat.sum(axis=2).astype(np.float32)  # (M, 5)
    p_slot = mult / np.float32(5.0)
    # Sum -(1/mult) * p_slot * log2(p_slot) = -(1/5) * sum(log2(mult/5))
    delta_shannon_entropy = (-np.mean(np.log2(p_slot), axis=1)).astype(np.float32)
    lz_complexity_norm = _vectorized_delta_lz_norm(deltas)

    # Official Slip 2D Geometry
    rows_arr = precomp["slip_row"][combos]  # int32 (M, 6)
    cols_arr = precomp["slip_col"][combos]  # int32 (M, 6)
    n_rows = precomp["slip_n_rows"]
    n_cols = precomp["slip_n_cols"]

    row_counts = np.zeros((m, n_rows), dtype=np.uint8)
    col_counts = np.zeros((m, n_cols), dtype=np.uint8)
    for col_i in range(k):
        row_counts[row_arange, rows_arr[:, col_i]] += 1
        col_counts[row_arange, cols_arr[:, col_i]] += 1
    slip_empty_rows = (row_counts == 0).sum(axis=1, dtype=np.uint8)
    slip_empty_cols = (col_counts == 0).sum(axis=1, dtype=np.uint8)
    slip_max_in_row = row_counts.max(axis=1).astype(np.uint8)
    slip_max_in_col = col_counts.max(axis=1).astype(np.uint8)

    # Diagonals: main diag (r - c + n_cols), anti diag (r + c)
    n_diag = n_rows + n_cols
    d_main = rows_arr - cols_arr + n_cols
    d_anti = rows_arr + cols_arr
    dm_counts = np.zeros((m, n_diag), dtype=np.uint8)
    da_counts = np.zeros((m, n_diag), dtype=np.uint8)
    for col_i in range(k):
        dm_counts[row_arange, d_main[:, col_i]] += 1
        da_counts[row_arange, d_anti[:, col_i]] += 1
    slip_max_collinear = np.maximum(
        np.maximum(slip_max_in_row, slip_max_in_col),
        np.maximum(dm_counts.max(axis=1), da_counts.max(axis=1)),
    ).astype(np.uint8)

    px = cols_arr.astype(np.float32)
    py = rows_arr.astype(np.float32)
    centroid_x = px.mean(axis=1, dtype=np.float32)
    centroid_y = py.mean(axis=1, dtype=np.float32)
    convex_hull_area = _vectorized_convex_hull_area_k6(px, py)
    mst_length = _vectorized_mst_length(combos, precomp["dist_mat"])
    perimeter_count = precomp["is_perimeter"][combos].sum(axis=1, dtype=np.uint8)

    # Cultural Crowd Priors & Symmetry
    b_lo, b_hi = game.cultural_crowd_priors.birthday_range
    m_lo, m_hi = game.cultural_crowd_priors.month_range
    birthday_count_1_31 = ((combos >= b_lo) & (combos <= b_hi)).sum(axis=1, dtype=np.uint8)
    month_count_1_12 = ((combos >= m_lo) & (combos <= m_hi)).sum(axis=1, dtype=np.uint8)
    lucky_count = precomp["is_lucky"][combos].sum(axis=1, dtype=np.uint8)
    unlucky_count = precomp["is_unlucky"][combos].sum(axis=1, dtype=np.uint8)

    # Horizontal slip symmetry check via bitmask reflection
    mirrored_bits = precomp["mirror_h_bit"][combos]
    mirrored_mask = np.bitwise_or.reduce(mirrored_bits, axis=1)
    is_symmetric_slip = (mirrored_mask == bitmask) & (mirrored_mask != 0)

    return pa.table(
        {
            "combo_id": combo_id,
            "bitmask_u64": bitmask,
            "n1": combos[:, 0],
            "n2": combos[:, 1],
            "n3": combos[:, 2],
            "n4": combos[:, 3],
            "n5": combos[:, 4],
            "n6": combos[:, 5],
            "num_sum": num_sum,
            "odd_count": odd_count,
            "low_count": low_count,
            "ac_value": ac_value,
            "prime_count": prime_count,
            "mult3_count": mult3_count,
            "mult5_count": mult5_count,
            "mult7_count": mult7_count,
            "d1": deltas[:, 0],
            "d2": deltas[:, 1],
            "d3": deltas[:, 2],
            "d4": deltas[:, 3],
            "d5": deltas[:, 4],
            "max_consec_run": max_consec_run,
            "consec_pair_count": consec_pair_count,
            "max_ap_len_d2": max_ap_len_d2,
            "max_ap_len_any_d": max_ap_len_any_d,
            "ap_step_of_max": ap_step_of_max,
            "same_last_digit_max": same_last_digit_max,
            "last_digit_sum": last_digit_sum,
            "unique_last_digits": unique_last_digits,
            "empty_decade_count": empty_decade_count,
            "max_decade_count": max_decade_count,
            "digit_root_sum": digit_root_sum,
            "section_shannon_entropy": section_shannon_entropy,
            "delta_shannon_entropy": delta_shannon_entropy,
            "lz_complexity_norm": lz_complexity_norm,
            "slip_empty_rows": slip_empty_rows,
            "slip_empty_cols": slip_empty_cols,
            "slip_max_in_row": slip_max_in_row,
            "slip_max_in_col": slip_max_in_col,
            "slip_max_collinear": slip_max_collinear,
            "centroid_x": centroid_x,
            "centroid_y": centroid_y,
            "convex_hull_area": convex_hull_area,
            "mst_length": mst_length,
            "perimeter_count": perimeter_count,
            "birthday_count_1_31": birthday_count_1_31,
            "month_count_1_12": month_count_1_12,
            "lucky_count": lucky_count,
            "unlucky_count": unlucky_count,
            "is_symmetric_slip": is_symmetric_slip,
        }
    )


def _prepare_game_precomp(game: GameSpec) -> dict[str, Any]:
    min_n, max_n, k = game.pool_bounds("main")
    proj = get_official_slip_projection(game, "main")

    slip_row = np.zeros(max_n + 1, dtype=np.int32)
    slip_col = np.zeros(max_n + 1, dtype=np.int32)
    is_perimeter = np.zeros(max_n + 1, dtype=np.uint8)
    mirror_h_bit = np.zeros(max_n + 1, dtype=np.uint64)

    for num, (r, c) in proj.coords.items():
        slip_row[num] = r
        slip_col[num] = c
        if r == 0 or r == proj.rows - 1 or c == 0 or c == proj.cols - 1:
            is_perimeter[num] = 1
        mc = proj.cols - 1 - c
        mirrored_num = proj.num_at.get((r, mc))
        if mirrored_num is not None:
            mirror_h_bit[num] = np.uint64(1) << np.uint64(mirrored_num - 1)
        else:
            mirror_h_bit[num] = np.uint64(0)

    # Pairwise Euclidean distance matrix (max_n+1, max_n+1)
    coords_xy = np.stack([slip_col, slip_row], axis=1).astype(np.float32)
    diff_xy = coords_xy[:, None, :] - coords_xy[None, :, :]
    dist_mat = np.sqrt((diff_xy * diff_xy).sum(axis=2)).astype(np.float32)

    is_prime = np.array([1 if _is_prime(n) else 0 for n in range(max_n + 1)], dtype=np.uint8)
    digit_root = np.array([(n // 10) + (n % 10) for n in range(max_n + 1)], dtype=np.uint8)

    bins = game.visual_and_spatial.section_bins
    section_id = np.zeros(max_n + 1, dtype=np.int32)
    for b_idx, (lo, hi) in enumerate(bins):
        for n in range(lo, min(hi, max_n) + 1):
            section_id[n] = b_idx

    lucky_set = set(game.cultural_crowd_priors.lucky_numbers)
    unlucky_set = set(game.cultural_crowd_priors.unlucky_numbers)
    is_lucky = np.array([1 if n in lucky_set else 0 for n in range(max_n + 1)], dtype=np.uint8)
    is_unlucky = np.array([1 if n in unlucky_set else 0 for n in range(max_n + 1)], dtype=np.uint8)

    pair_i, pair_j = np.triu_indices(k, k=1)

    return {
        "midpoint": (min_n + max_n) // 2,
        "slip_row": slip_row,
        "slip_col": slip_col,
        "slip_n_rows": proj.rows,
        "slip_n_cols": proj.cols,
        "is_perimeter": is_perimeter,
        "mirror_h_bit": mirror_h_bit,
        "dist_mat": dist_mat,
        "is_prime": is_prime,
        "digit_root": digit_root,
        "section_id": section_id,
        "n_sections": max(1, len(bins)),
        "is_lucky": is_lucky,
        "is_unlucky": is_unlucky,
        "pair_i": pair_i,
        "pair_j": pair_j,
    }


def build_exhaustive_for_game(
    game: GameSpec,
    output_dir: str | Path = "data/exhaustive",
    chunk_size: int = 500_000,
) -> dict[str, Any]:
    """Stream-build the complete ZSTD Parquet universe for a single GameSpec."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path = out_dir / f"{game.game_id}_main.parquet"

    min_n, max_n, k = game.pool_bounds("main")
    expected_rows = game.main_combinations
    precomp = _prepare_game_precomp(game)

    print(
        f"[exhaustive_builder] Building {game.game_id}: {expected_rows:,} main combos "
        f"(chunk_size={chunk_size:,}) -> {main_path}"
    )
    t0 = time.time()
    combo_iter = itertools.combinations(range(min_n, max_n + 1), k)

    writer: pq.ParquetWriter | None = None
    total_written = 0
    try:
        while True:
            raw_chunk = list(itertools.islice(combo_iter, chunk_size))
            if not raw_chunk:
                break
            arr = np.asarray(raw_chunk, dtype=np.uint8)
            tbl = _compute_chunk_table(arr, total_written, game, precomp)
            if writer is None:
                writer = pq.ParquetWriter(
                    main_path, tbl.schema, compression="zstd", compression_level=3
                )
            writer.write_table(tbl)
            total_written += len(raw_chunk)
            if total_written % 2_000_000 < chunk_size or total_written == expected_rows:
                elapsed = time.time() - t0
                print(
                    f"  [{game.game_id}] {total_written:,}/{expected_rows:,} "
                    f"({100.0 * total_written / expected_rows:.1f}%, {elapsed:.1f}s)"
                )
    finally:
        if writer is not None:
            writer.close()

    if total_written != expected_rows:
        raise RuntimeError(
            f"{game.game_id}: wrote {total_written} rows != expected {expected_rows}"
        )

    result: dict[str, Any] = {
        "game_id": game.game_id,
        "main_parquet": str(main_path),
        "main_rows": total_written,
        "main_size_mb": round(main_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # Factored independent Zone-2 table for dual-pool games (ADR-002)
    if game.pools.secondary.enabled and game.pools.secondary.mode == "independent_pool":
        s_min, s_max, _ = game.pool_bounds("secondary")
        sec_path = out_dir / f"{game.game_id}_secondary.parquet"
        s_nums = np.arange(s_min, s_max + 1, dtype=np.uint8)
        proj_s = get_official_slip_projection(game, "secondary")
        s_tbl = pa.table(
            {
                "sec_num": s_nums,
                "is_odd": (s_nums & 1).astype(np.uint8),
                "is_low": (s_nums <= (s_min + s_max) // 2).astype(np.uint8),
                "slip_row": np.array([proj_s.coords[int(x)][0] for x in s_nums], dtype=np.uint8),
                "slip_col": np.array([proj_s.coords[int(x)][1] for x in s_nums], dtype=np.uint8),
                "is_lucky": np.array(
                    [1 if int(x) in game.cultural_crowd_priors.lucky_numbers else 0 for x in s_nums],
                    dtype=np.uint8,
                ),
                "is_unlucky": np.array(
                    [1 if int(x) in game.cultural_crowd_priors.unlucky_numbers else 0 for x in s_nums],
                    dtype=np.uint8,
                ),
            }
        )
        pq.write_table(s_tbl, sec_path, compression="zstd")
        result["secondary_parquet"] = str(sec_path)
        result["secondary_rows"] = len(s_nums)
        result["exact_total_combinations"] = total_written * len(s_nums)

    return result


def build_all_exhaustive(
    games_filter: list[str] | None = None,
    chunk_size: int = 500_000,
) -> dict[str, Any]:
    specs = load_all_game_specs("configs/games")
    order = ["kr_lotto645", "tw_superlotto638", "tw_biglotto649"]
    if games_filter:
        order = [g for g in order if g in games_filter]
    results = {}
    for gid in order:
        results[gid] = build_exhaustive_for_game(specs[gid], chunk_size=chunk_size)
    return results


if __name__ == "__main__":
    import json

    summary = build_all_exhaustive()
    print(json.dumps(summary, indent=2))
