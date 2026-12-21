"""Plugin D2: K-Draw Temporal Overlay (4-State) & Boundary-Normalized 2D Potential Field (docs/06 §1)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import chi2_contingency

from src.core.canonical_models import (
    JustificationTag,
    NumberScoreResult,
    PluginCategory,
    PluginSpec,
    StatusFlag,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView
from src.features.feature_cache import build_feature_cache
from src.features.grid_projector import get_official_slip_projection
from src.strategies.base import BaseNumberScorer
from src.strategies.calibration import (
    build_number_score_result,
    build_uniform_status_result,
)

STATE_NAMES = ("overlap_core", "single_hit", "void_boundary", "deep_void")


class TemporalOverlayParams(BaseModel):
    overlay_window_k: int = Field(default=5, ge=2, le=30)
    neighborhood: Literal["queen8", "rook4"] = "queen8"
    potential_decay_lambda: float = Field(default=0.25, gt=0.0, le=2.0)
    potential_sigma_dist: float = Field(default=1.25, gt=0.1, le=10.0)
    potential_k_max: int = Field(default=15, ge=3, le=50)
    potential_mode: Literal["repulsion", "attraction", "contour_band"] = "repulsion"
    target_contour_quantile: float = Field(default=0.50, ge=0.0, le=1.0)
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class TemporalOverlayAndPotentialFieldScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="temporal_overlay_potential_v1",
        display_name="Temporal Overlay (Core/Halo/Void) & 2D Potential Field Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=30,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="4-state K-draw slip overlay classifier + boundary-normalized 2D Gaussian potential field.",
    )
    param_schema = TemporalOverlayParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: TemporalOverlayParams = self.parse_params(params)  # type: ignore[assignment]
        min_req = max(self.spec.min_history_required, cfg.overlay_window_k + 10)
        if view.count < min_req:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat
        t, n_pool = y.shape
        p0 = cache.pick_count / n_pool
        proj = get_official_slip_projection(game, zone.value)

        # Build neighbor lists & pairwise Gaussian spatial kernel K(n, m)
        coords = np.zeros((n_pool, 2), dtype=np.float64)
        adj = np.zeros((n_pool, n_pool), dtype=np.uint8)
        offsets = (
            [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if cfg.neighborhood == "rook4"
            else [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        )
        for i in range(n_pool):
            num = cache.min_num + i
            r, c = proj.coords[num]
            coords[i] = (float(r), float(c))
            for dr, dc in offsets:
                nb = proj.num_at.get((r + dr, c + dc))
                if nb is not None and cache.min_num <= nb <= cache.max_num:
                    adj[i, nb - cache.min_num] = 1

        diff = coords[:, None, :] - coords[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        kernel = np.exp(-dist2 / (2.0 * (cfg.potential_sigma_dist ** 2)))  # (N, N)

        # Evaluate 4-state overlay hit rates strictly point-in-time across s in [K..t-1]
        k_win = cfg.overlay_window_k
        state_exp = np.zeros(4, dtype=np.int64)
        state_hit = np.zeros(4, dtype=np.int64)
        for s in range(k_win, t):
            o_k = cache.prefix_counts[s] - cache.prefix_counts[s - k_win]  # strictly < s
            has_hit = (o_k >= 1).astype(np.uint8)
            nb_active = (adj @ has_hit) >= 1
            st_ids = np.where(
                o_k >= 2, 0,
                np.where(o_k == 1, 1, np.where(nb_active, 2, 3))
            )
            y_s = y[s]
            for st_i in range(4):
                mask = st_ids == st_i
                state_exp[st_i] += int(np.sum(mask))
                state_hit[st_i] += int(np.sum(y_s[mask]))

        ctab = [[int(state_hit[i]), int(state_exp[i] - state_hit[i])] for i in range(4) if state_exp[i] >= 5]
        overlay_chi2_p = float(chi2_contingency(ctab)[1]) if len(ctab) >= 2 else 1.0

        # Current 4-state map at cutoff t (using last K draws strictly < t)
        o_now = cache.window_counts(k_win)
        nb_now = (adj @ (o_now >= 1).astype(np.uint8)) >= 1
        cur_states = {
            cache.min_num + i: STATE_NAMES[
                0 if o_now[i] >= 2 else (1 if o_now[i] == 1 else (2 if nb_now[i] else 3))
            ]
            for i in range(n_pool)
        }

        # Boundary-normalized 2D Spatial Potential Field Phi_tilde(x_n) = Phi_t(x_n) / Phi_unif(x_n)
        k_pot = min(t, cfg.potential_k_max)
        ages = np.arange(k_pot - 1, -1, -1, dtype=np.float64)
        decays = np.exp(-cfg.potential_decay_lambda * ages)
        # Weighted recent indicator vector (N,)
        w_hits = decays @ y[t - k_pot : t].astype(np.float64)
        phi_raw = kernel @ w_hits
        phi_unif = p0 * float(np.sum(decays)) * kernel.sum(axis=1)
        phi_norm = phi_raw / np.maximum(1e-12, phi_unif)

        if cfg.potential_mode == "attraction":
            sig = phi_norm
        elif cfg.potential_mode == "contour_band":
            q_val = float(np.quantile(phi_norm, cfg.target_contour_quantile))
            sig = -np.abs(phi_norm - q_val)
        else:
            sig = -phi_norm

        raw = {cache.min_num + i: float(sig[i]) for i in range(n_pool)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "overlay_window_k": k_win,
                "overlay_chi2_p": round(overlay_chi2_p, 6),
                "overlay_state_rates": {
                    STATE_NAMES[i]: {
                        "exposures": int(state_exp[i]),
                        "hits": int(state_hit[i]),
                        "rate": round(state_hit[i] / max(1, state_exp[i]), 5),
                        "lift": round((state_hit[i] / max(1, state_exp[i])) / p0, 4),
                    }
                    for i in range(4)
                },
                "current_states": cur_states,
                "phi_norm_by_num": {cache.min_num + i: round(float(phi_norm[i]), 4) for i in range(n_pool)},
            },
        )
