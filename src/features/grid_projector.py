"""Parameterized 2D Multi-Grid Coordinate Projector (docs/01 §4 & docs/06 D1).

Shared by both Layer 1 (`exhaustive_builder.py`) and Layer 4 (`spatial_geometry.py`,
`temporal_overlay.py`) so coordinate systems never drift across layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.core.game_spec import GameSpec, SlipGridSpec


@dataclass(frozen=True)
class GridProjection:
    name: str
    rows: int
    cols: int
    coords: dict[int, tuple[int, int]]  # number -> (row, col), 0-indexed
    num_at: dict[tuple[int, int], int]  # (row, col) -> number

    def to_arrays(self, max_num: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (row_arr, col_arr) indexed by ball number `1..max_num` (index 0 unused)."""
        r = np.zeros(max_num + 1, dtype=np.float32)
        c = np.zeros(max_num + 1, dtype=np.float32)
        for num, (ri, ci) in self.coords.items():
            if num <= max_num:
                r[num] = float(ri)
                c[num] = float(ci)
        return r, c


def build_rect_grid(
    min_num: int,
    max_num: int,
    cols: int,
    fill_order: str = "row_major",
    rows: int | None = None,
    name: str = "rect",
) -> GridProjection:
    n_total = max_num - min_num + 1
    n_rows = rows if rows is not None else math.ceil(n_total / cols)
    coords: dict[int, tuple[int, int]] = {}
    num_at: dict[tuple[int, int], int] = {}
    for idx, num in enumerate(range(min_num, max_num + 1)):
        if fill_order == "col_major":
            r = idx % n_rows
            c = idx // n_rows
        else:
            r = idx // cols
            c = idx % cols
        coords[num] = (r, c)
        num_at[(r, c)] = num
    return GridProjection(name=name, rows=n_rows, cols=cols, coords=coords, num_at=num_at)


def build_ulam_spiral_grid(min_num: int, max_num: int, name: str = "spiral") -> GridProjection:
    """Map integers `min_num..max_num` outward on a counter-clockwise integer Ulam spiral."""
    n_total = max_num - min_num + 1
    side = math.ceil(math.sqrt(n_total))
    if side % 2 == 0:
        side += 1
    cx = side // 2
    cy = side // 2
    # Directions: right, up, left, down
    dirs = [(0, 1), (-1, 0), (0, -1), (1, 0)]
    r, c = cx, cy
    raw_coords: list[tuple[int, int]] = [(r, c)]
    step_len = 1
    d_idx = 0
    while len(raw_coords) < n_total:
        for _ in range(2):
            dr, dc = dirs[d_idx % 4]
            for _ in range(step_len):
                if len(raw_coords) >= n_total:
                    break
                r += dr
                c += dc
                raw_coords.append((r, c))
            d_idx += 1
        step_len += 1

    min_r = min(p[0] for p in raw_coords)
    min_c = min(p[1] for p in raw_coords)
    coords: dict[int, tuple[int, int]] = {}
    num_at: dict[tuple[int, int], int] = {}
    for idx, (ri, ci) in enumerate(raw_coords):
        num = min_num + idx
        nr, nc = ri - min_r, ci - min_c
        coords[num] = (nr, nc)
        num_at[(nr, nc)] = num
    max_r = max(p[0] for p in coords.values()) + 1
    max_c = max(p[1] for p in coords.values()) + 1
    return GridProjection(name=name, rows=max_r, cols=max_c, coords=coords, num_at=num_at)


def get_official_slip_projection(game: GameSpec, zone: str = "main") -> GridProjection:
    min_n, max_n, _ = game.pool_bounds(zone)
    if zone == "main":
        sg: SlipGridSpec = game.visual_and_spatial.official_slip_grids.main
    else:
        sg_opt = game.visual_and_spatial.official_slip_grids.secondary
        if sg_opt is None:
            raise ValueError(f"No secondary slip grid configured for {game.game_id}")
        sg = sg_opt
    return build_rect_grid(
        min_num=min_n,
        max_num=max_n,
        cols=sg.cols,
        rows=sg.rows,
        fill_order=sg.fill_order,
        name=f"official_slip_{zone}",
    )


def get_all_projections(game: GameSpec) -> dict[str, GridProjection]:
    min_n, max_n, _ = game.pool_bounds("main")
    projs: dict[str, GridProjection] = {
        "official_slip": get_official_slip_projection(game, "main")
    }
    for alt in game.visual_and_spatial.alternative_grids:
        if alt.layout == "ulam_spiral":
            projs[alt.name] = build_ulam_spiral_grid(min_n, max_n, name=alt.name)
        elif alt.cols is not None:
            projs[alt.name] = build_rect_grid(
                min_n, max_n, cols=alt.cols, name=alt.name
            )
    return projs
