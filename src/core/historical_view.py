"""Strict read-only Point-in-Time HistoricalView (INV-02: Zero Look-Ahead)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import numpy as np

from src.core.canonical_models import DrawRecord, PrizeTierRecord, ZoneType
from src.core.game_spec import GameSpec


class HistoricalView:
    """Immutable point-in-time window exposing strictly `draw_seq < cutoff_draw_seq`.

    Any attempt to query, slice, or narrow to `draw_seq >= cutoff_draw_seq` raises
    `PermissionError` immediately, guaranteeing zero future data leakage (INV-02).
    """

    __slots__ = (
        "_game_spec",
        "_cutoff_draw_seq",
        "_draws",
        "_by_seq",
        "_prize_tiers",
        "_binary_cache",
        "_bitmask_cache",
    )

    def __init__(
        self,
        game_spec: GameSpec,
        draws: Iterable[DrawRecord],
        cutoff_draw_seq: int,
        prize_tiers: Optional[Iterable[PrizeTierRecord]] = None,
        include_special_events: bool = False,
    ) -> None:
        if cutoff_draw_seq < 1:
            raise ValueError(f"cutoff_draw_seq must be >= 1, got {cutoff_draw_seq}")

        self._game_spec = game_spec
        self._cutoff_draw_seq = int(cutoff_draw_seq)

        # Strictly materialize ONLY draws with draw_seq < cutoff_draw_seq.
        # Future records are discarded before storage so they cannot be accessed even by reflection.
        filtered = [
            d
            for d in draws
            if d.game_id == game_spec.game_id
            and d.draw_seq < self._cutoff_draw_seq
            and (include_special_events or not d.is_special_event)
        ]
        filtered.sort(key=lambda d: d.draw_seq)
        self._draws: tuple[DrawRecord, ...] = tuple(filtered)
        self._by_seq: dict[int, DrawRecord] = {d.draw_seq: d for d in self._draws}

        pt_map: dict[int, list[PrizeTierRecord]] = {}
        if prize_tiers is not None:
            for pt in prize_tiers:
                if pt.game_id == game_spec.game_id and pt.draw_seq < self._cutoff_draw_seq:
                    if pt.draw_seq in self._by_seq:
                        pt_map.setdefault(pt.draw_seq, []).append(pt)
        self._prize_tiers: dict[int, tuple[PrizeTierRecord, ...]] = {
            seq: tuple(sorted(rows, key=lambda r: r.tier_rank))
            for seq, rows in pt_map.items()
        }
        self._binary_cache: dict[ZoneType, np.ndarray] = {}
        self._bitmask_cache: Optional[np.ndarray] = None

    @property
    def game_id(self) -> str:
        return self._game_spec.game_id

    @property
    def game_spec(self) -> GameSpec:
        return self._game_spec

    @property
    def cutoff_draw_seq(self) -> int:
        return self._cutoff_draw_seq

    @property
    def draws(self) -> tuple[DrawRecord, ...]:
        return self._draws

    @property
    def count(self) -> int:
        return len(self._draws)

    @property
    def latest_draw_seq(self) -> Optional[int]:
        return self._draws[-1].draw_seq if self._draws else None

    def __len__(self) -> int:
        return len(self._draws)

    def _guard_seq(self, draw_seq: int) -> None:
        if draw_seq >= self._cutoff_draw_seq:
            raise PermissionError(
                f"INV-02 Look-Ahead Violation: attempted access to draw_seq={draw_seq} "
                f"at cutoff_draw_seq={self._cutoff_draw_seq} (game={self.game_id})."
            )

    def get_draw(self, draw_seq: int) -> DrawRecord:
        self._guard_seq(draw_seq)
        if draw_seq not in self._by_seq:
            raise KeyError(f"draw_seq={draw_seq} not present in HistoricalView(cutoff={self._cutoff_draw_seq})")
        return self._by_seq[draw_seq]

    def slice_draws(
        self, start_seq: Optional[int] = None, end_seq_inclusive: Optional[int] = None
    ) -> tuple[DrawRecord, ...]:
        """Return draws with start_seq <= draw_seq <= end_seq_inclusive, guarding against future access."""
        if end_seq_inclusive is not None:
            self._guard_seq(end_seq_inclusive)
        if start_seq is not None and start_seq >= self._cutoff_draw_seq:
            self._guard_seq(start_seq)
        lo = 1 if start_seq is None else start_seq
        hi = self._cutoff_draw_seq - 1 if end_seq_inclusive is None else end_seq_inclusive
        return tuple(d for d in self._draws if lo <= d.draw_seq <= hi)

    def recent_draws(self, window: int) -> tuple[DrawRecord, ...]:
        """Return the last `window` historical draws strictly before cutoff."""
        if window <= 0:
            return ()
        return self._draws[-window:]

    def prize_tiers_for(self, draw_seq: int) -> tuple[PrizeTierRecord, ...]:
        self._guard_seq(draw_seq)
        return self._prize_tiers.get(draw_seq, ())

    def all_prize_tiers(self) -> tuple[PrizeTierRecord, ...]:
        out: list[PrizeTierRecord] = []
        for d in self._draws:
            out.extend(self._prize_tiers.get(d.draw_seq, ()))
        return tuple(out)

    def as_of(self, earlier_cutoff: int) -> "HistoricalView":
        """Create a stricter sub-view at an earlier cutoff. Moving forward is forbidden."""
        if earlier_cutoff > self._cutoff_draw_seq:
            raise PermissionError(
                f"INV-02 Look-Ahead Violation: cannot advance HistoricalView cutoff "
                f"from {self._cutoff_draw_seq} to {earlier_cutoff}."
            )
        if earlier_cutoff == self._cutoff_draw_seq:
            return self
        return HistoricalView(
            game_spec=self._game_spec,
            draws=self._draws,
            cutoff_draw_seq=earlier_cutoff,
            prize_tiers=self.all_prize_tiers(),
            include_special_events=True,  # already filtered during parent init
        )

    def to_binary_matrix(self, zone: ZoneType = ZoneType.MAIN) -> np.ndarray:
        """Return read-only binary incidence matrix Y in {0,1}^{T x N} for the requested zone."""
        if zone in self._binary_cache:
            return self._binary_cache[zone]

        min_n, max_n, _ = self._game_spec.pool_bounds(zone.value)
        n_cols = max_n - min_n + 1
        mat = np.zeros((len(self._draws), n_cols), dtype=np.uint8)
        if zone == ZoneType.MAIN:
            for row_idx, d in enumerate(self._draws):
                for num in d.main_nums_sorted:
                    mat[row_idx, num - min_n] = 1
        elif zone == ZoneType.SECONDARY:
            for row_idx, d in enumerate(self._draws):
                if d.secondary_num is not None:
                    mat[row_idx, d.secondary_num - min_n] = 1
        else:
            raise ValueError(f"to_binary_matrix requires MAIN or SECONDARY, got {zone}")

        mat.flags.writeable = False
        self._binary_cache[zone] = mat
        return mat

    def to_bitmasks(self) -> np.ndarray:
        """Return read-only uint64 bitmask array of length T for main pool draws."""
        if self._bitmask_cache is not None:
            return self._bitmask_cache
        arr = np.fromiter(
            (d.main_bitmask_u64 for d in self._draws),
            dtype=np.uint64,
            count=len(self._draws),
        )
        arr.flags.writeable = False
        self._bitmask_cache = arr
        return arr
