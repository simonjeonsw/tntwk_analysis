"""Plugin D1: Multi-Grid 2D Geometry, D4 Motif Hash, Join-Count & Bonferroni Moran's I (docs/06 §1)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from src.core.canonical_models import (
    ComboScoreResult,
    JustificationTag,
    PluginCategory,
    PluginSpec,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.core.rng_seed import make_rng
from src.features.combo_features import ensure_combo_batch_dict
from src.features.grid_projector import GridProjection, get_all_projections
from src.strategies.base import BaseCombinationScorer
from src.truth_core.null_lab.multiple_testing import bonferroni_adjust


def d4_canonical_motif_hash(coords: list[tuple[int, int]]) -> str:
    """Compute D4 symmetry-invariant canonical bounding-box bitmap hash (4 rotations x 2 reflections)."""
    if not coords:
        return "EMPTY"
    pts = np.asarray(coords, dtype=np.int32)
    best: str | None = None
    for reflect in (1, -1):
        p = pts.copy()
        p[:, 1] *= reflect
        for _ in range(4):
            # 90-degree rotation: (r, c) -> (c, -r)
            p = np.column_stack([p[:, 1], -p[:, 0]])
            norm_r = p[:, 0] - p[:, 0].min()
            norm_c = p[:, 1] - p[:, 1].min()
            canon = sorted((int(r), int(c)) for r, c in zip(norm_r, norm_c))
            sig = ";".join(f"{r},{c}" for r, c in canon)
            if best is None or sig < best:
                best = sig
    return best or "EMPTY"


def _queen8_adjacency(proj: GridProjection, min_n: int, max_n: int) -> np.ndarray:
    """Build symmetric binary Queen-8 contiguity weight matrix W of shape (M, M)."""
    n_pool = max_n - min_n + 1
    w = np.zeros((n_pool, n_pool), dtype=np.float64)
    for num, (r, c) in proj.coords.items():
        if not (min_n <= num <= max_n):
            continue
        i = num - min_n
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nb = proj.num_at.get((r + dr, c + dc))
                if nb is not None and min_n <= nb <= max_n:
                    w[i, nb - min_n] = 1.0
    return w


def compute_morans_i_permutation(
    values: np.ndarray,
    w_mat: np.ndarray,
    seed: int = 2026122100,
    n_perms: int = 199,
) -> dict[str, Any]:
    """Exact Moran's I spatial autocorrelation with label-permutation p-value."""
    f = np.asarray(values, dtype=np.float64)
    m = f.size
    s0 = float(w_mat.sum())
    z = f - float(np.mean(f))
    denom = float(np.sum(z * z))
    if s0 <= 0.0 or denom <= 1e-12:
        return {"morans_i": 0.0, "expected_i": -1.0 / max(1, m - 1), "p_perm": 1.0}

    obs_i = (m / s0) * float(z @ w_mat @ z) / denom
    exp_i = -1.0 / max(1, m - 1)
    rng = make_rng(seed, "morans_i", m)
    exceed = 0
    for _ in range(n_perms):
        zp = rng.permutation(z)
        ip = (m / s0) * float(zp @ w_mat @ zp) / denom
        if abs(ip - exp_i) >= abs(obs_i - exp_i):
            exceed += 1
    p_perm = float((1 + exceed) / (1 + n_perms))
    return {
        "morans_i": round(obs_i, 5),
        "expected_i": round(exp_i, 5),
        "p_perm": round(p_perm, 5),
    }


def compute_join_count_bb(
    y_mat: np.ndarray, w_mat: np.ndarray, pick_count: int
) -> dict[str, Any]:
    """Mean observed Black-Black (BB) join-count across draws vs exact H0 expectation."""
    m = w_mat.shape[0]
    s0 = float(w_mat.sum())
    exp_bb = (s0 / 2.0) * (pick_count * (pick_count - 1)) / (m * (m - 1))
    if y_mat.shape[0] == 0:
        return {"mean_obs_bb": 0.0, "expected_bb": round(exp_bb, 4)}
    y_f = y_mat.astype(np.float64)
    # Per-draw BB = 0.5 * y^T W y
    bb_vals = 0.5 * np.sum((y_f @ w_mat) * y_f, axis=1)
    return {
        "mean_obs_bb": round(float(np.mean(bb_vals)), 4),
        "expected_bb": round(exp_bb, 4),
        "ratio": round(float(np.mean(bb_vals)) / max(1e-9, exp_bb), 4),
    }


class SpatialGeometryParams(BaseModel):
    moran_window: int = Field(default=100, ge=20)
    moran_perms: int = Field(default=199, ge=19, le=999)
    random_seed: int = 2026122100
    prefer_anti_crowd_spread: bool = True


class MultiGridGeometryScorer(BaseCombinationScorer):
    spec = PluginSpec(
        plugin_id="spatial_geometry_v1",
        display_name="Multi-Grid 2D Geometry & Spatial Autocorrelation Scorer",
        category=PluginCategory.COMBO_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=20,
        justification_tag=JustificationTag.CROWD_AVOIDANCE_EV,
        description="Multi-grid Convex Hull, MST, D4 motif hash & Bonferroni-corrected Moran's I / Join-Count.",
    )
    param_schema = SpatialGeometryParams

    def score_batch(
        self,
        candidates: Any,
        view: HistoricalView,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> ComboScoreResult:
        cfg: SpatialGeometryParams = self.parse_params(params)  # type: ignore[assignment]
        batch = ensure_combo_batch_dict(candidates, game)
        n_rows = len(batch["num_sum"])

        # Vectorized anti-crowd spatial score: penalize high collinearity, reward balanced MST & hull area
        collinear = batch["slip_max_collinear"].astype(np.float32)
        mst = batch["mst_length"].astype(np.float32)
        hull = batch["convex_hull_area"].astype(np.float32)
        sym = batch["is_symmetric_slip"].astype(np.float32)

        # Standardize within batch safely
        mst_z = (mst - float(np.mean(mst))) / max(1e-5, float(np.std(mst)))
        hull_z = (hull - float(np.mean(hull))) / max(1e-5, float(np.std(hull)))
        if cfg.prefer_anti_crowd_spread:
            scores = (-0.5 * collinear - 1.5 * sym + 0.25 * mst_z + 0.25 * hull_z).astype(np.float32)
        else:
            scores = (0.5 * collinear - 0.25 * mst_z).astype(np.float32)

        # Multi-grid spatial autocorrelation audit strictly on HistoricalView
        projs = get_all_projections(game)
        min_m, max_m, pick_m = game.pool_bounds("main")
        y_mat = view.to_binary_matrix(ZoneType.MAIN)
        recent_y = y_mat[-cfg.moran_window :] if y_mat.shape[0] > 0 else y_mat
        freq = recent_y.sum(axis=0).astype(np.float64) if recent_y.shape[0] > 0 else np.zeros(max_m - min_m + 1)

        proj_names = sorted(projs.keys())
        raw_p_list = []
        proj_diag: dict[str, Any] = {}
        for pname in proj_names:
            proj = projs[pname]
            w_mat = _queen8_adjacency(proj, min_m, max_m)
            mi = compute_morans_i_permutation(freq, w_mat, seed=cfg.random_seed, n_perms=cfg.moran_perms)
            jc = compute_join_count_bb(recent_y, w_mat, pick_m)
            raw_p_list.append(mi["p_perm"])
            proj_diag[pname] = {"morans_i": mi, "join_count_bb": jc}

        bonf_p = bonferroni_adjust(raw_p_list)
        for pname, bp in zip(proj_names, bonf_p):
            proj_diag[pname]["morans_i_bonferroni_p"] = round(float(bp), 5)

        # Latest draw centroid shift & D4 motif hash
        latest_motif = None
        centroid_shift = None
        if view.count >= 2:
            off_proj = projs["official_slip"]
            c_prev = [off_proj.coords[x] for x in view.draws[-2].main_nums_sorted]
            c_curr = [off_proj.coords[x] for x in view.draws[-1].main_nums_sorted]
            latest_motif = d4_canonical_motif_hash(c_curr)
            p_bar = np.mean(c_prev, axis=0)
            c_bar = np.mean(c_curr, axis=0)
            dv = c_bar - p_bar
            centroid_shift = {
                "dr": round(float(dv[0]), 3),
                "dc": round(float(dv[1]), 3),
                "dist": round(float(math.hypot(dv[0], dv[1])), 3),
                "angle_deg": round(float(math.degrees(math.atan2(dv[0], dv[1]))), 1),
            }

        return ComboScoreResult(
            plugin_id=self.spec.plugin_id,
            cutoff_draw_seq=view.cutoff_draw_seq,
            scores=scores,
            sub_metrics={"slip_max_collinear": collinear, "mst_length": mst, "convex_hull_area": hull},
            status=StatusFlag.OK if n_rows > 0 else StatusFlag.BURN_IN_PENDING,
            justification_tag=self.spec.justification_tag,
            diagnostics={
                "projections_audited": proj_diag,
                "latest_d4_motif": latest_motif,
                "latest_centroid_shift": centroid_shift,
            },
        )
