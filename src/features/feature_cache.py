"""Leak-proof Point-in-Time Vectorized FeatureCache over HistoricalView (Layer 3, INV-02)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.canonical_models import ZoneType
from src.core.historical_view import HistoricalView


@dataclass(frozen=True)
class PointInTimeFeatureCache:
    """Immutable precomputed arrays derived strictly from a HistoricalView(draw_seq < t)."""

    cutoff_draw_seq: int
    zone: ZoneType
    min_num: int
    max_num: int
    pick_count: int
    y_mat: np.ndarray            # (T, N) uint8 read-only
    prefix_counts: np.ndarray    # (T+1, N) int32 cumulative hits; window [a, b) = prefix[b] - prefix[a]
    bitmasks_u64: np.ndarray     # (T,) uint64 main draw bitmasks
    current_gaps: np.ndarray     # (N,) int32 draws since last hit (0 if hit at t-1, T if never hit)
    current_streaks: np.ndarray  # (N,) int32 consecutive hits ending at t-1

    @property
    def t_draws(self) -> int:
        return int(self.y_mat.shape[0])

    @property
    def n_pool(self) -> int:
        return int(self.y_mat.shape[1])

    def window_counts(self, window: int | str) -> np.ndarray:
        """Exact O(N) rolling hit counts over last `window` draws via prefix sums."""
        t = self.t_draws
        if t == 0:
            return np.zeros(self.n_pool, dtype=np.int32)
        if window == "ALL" or int(window) >= t:
            return self.prefix_counts[t].copy()
        w = max(1, int(window))
        return (self.prefix_counts[t] - self.prefix_counts[t - w]).copy()

    def ema_rates(self, half_life: float) -> np.ndarray:
        """Exponentially weighted appearance rate F_ema(n) / sum(weights)."""
        t = self.t_draws
        if t == 0:
            return np.full(self.n_pool, self.pick_count / self.n_pool, dtype=np.float64)
        ages = np.arange(t - 1, -1, -1, dtype=np.float64)
        weights = np.power(2.0, -ages / max(1e-6, float(half_life)))
        w_sum = float(np.sum(weights))
        return (weights @ self.y_mat.astype(np.float64)) / max(1e-12, w_sum)


def build_feature_cache(
    view: HistoricalView, zone: ZoneType = ZoneType.MAIN
) -> PointInTimeFeatureCache:
    """Build immutable PointInTimeFeatureCache strictly from HistoricalView."""
    min_n, max_n, pick_k = view.game_spec.pool_bounds(zone.value)
    y_mat = view.to_binary_matrix(zone)
    t_len, n_pool = y_mat.shape

    prefix = np.zeros((t_len + 1, n_pool), dtype=np.int32)
    if t_len > 0:
        np.cumsum(y_mat, axis=0, dtype=np.int32, out=prefix[1:])
    prefix.flags.writeable = False

    gaps = np.full(n_pool, t_len, dtype=np.int32)
    streaks = np.zeros(n_pool, dtype=np.int32)
    if t_len > 0:
        # Compute current gap and current consecutive streak backwards from t-1
        for col in range(n_pool):
            hits = np.flatnonzero(y_mat[:, col])
            if hits.size > 0:
                last_hit = int(hits[-1])
                gaps[col] = (t_len - 1) - last_hit
                if last_hit == t_len - 1:
                    s = 0
                    idx = t_len - 1
                    while idx >= 0 and y_mat[idx, col] == 1:
                        s += 1
                        idx -= 1
                    streaks[col] = s
    gaps.flags.writeable = False
    streaks.flags.writeable = False

    return PointInTimeFeatureCache(
        cutoff_draw_seq=view.cutoff_draw_seq,
        zone=zone,
        min_num=min_n,
        max_num=max_n,
        pick_count=pick_k,
        y_mat=y_mat,
        prefix_counts=prefix,
        bitmasks_u64=view.to_bitmasks(),
        current_gaps=gaps,
        current_streaks=streaks,
    )
