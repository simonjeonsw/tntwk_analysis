"""Plugin E1: Co-Occurrence Network (PMI/Lift, FDR, PageRank, Anti-Affinity & Triplets) (docs/06 §2)."""

from __future__ import annotations

import math
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm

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
from src.strategies.base import BaseNumberScorer
from src.strategies.calibration import (
    build_number_score_result,
    build_uniform_status_result,
)
from src.truth_core.null_lab.multiple_testing import benjamini_hochberg_fdr


class CoOccurrenceParams(BaseModel):
    window: int | Literal["ALL"] = "ALL"
    pmi_smoothing: float = Field(default=5.0, ge=0.1)
    edge_weight_metric: Literal["pmi", "lift", "log_odds"] = "pmi"
    enable_triplets: bool = False
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class CoOccurrenceNetworkScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="cooccurrence_network_v1",
        display_name="Co-Occurrence Network & PMI Graph Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.MAIN,
        required_capabilities=(),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Pairwise PMI/Lift with BH FDR noise guardrail, PageRank centrality & anti-affinity edges.",
    )
    param_schema = CoOccurrenceParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: CoOccurrenceParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat
        if cfg.window != "ALL":
            y = y[-int(cfg.window) :]
        t, n_pool = y.shape
        k = cache.pick_count
        p2 = (k * (k - 1)) / (n_pool * (n_pool - 1))
        mu2 = t * p2
        sd2 = math.sqrt(t * p2 * (1.0 - p2))

        co_mat = (y.T.astype(np.int32) @ y.astype(np.int32)).astype(np.float64)
        tri_i, tri_j = np.triu_indices(n_pool, k=1)
        c_ij = co_mat[tri_i, tri_j]

        alpha = cfg.pmi_smoothing
        p_hat_ij = (c_ij + alpha) / (t + alpha / p2)
        lift_ij = p_hat_ij / p2
        pmi_ij = np.log(np.maximum(1e-12, lift_ij))

        z_ij = (c_ij - mu2) / max(1e-9, sd2)
        p_vals = 2.0 * norm.sf(np.abs(z_ij))
        q_vals = benjamini_hochberg_fdr(p_vals)

        # Build positive-PMI weighted graph & compute PageRank centrality
        g = nx.Graph()
        for idx in range(n_pool):
            g.add_node(cache.min_num + idx)

        for idx in range(c_ij.size):
            if pmi_ij[idx] > 0.0:
                u = cache.min_num + int(tri_i[idx])
                v = cache.min_num + int(tri_j[idx])
                w = float(pmi_ij[idx]) if cfg.edge_weight_metric == "pmi" else float(lift_ij[idx] - 1.0)
                if w > 0.0:
                    g.add_edge(u, v, weight=w)

        pr = nx.pagerank(g, weight="weight") if g.number_of_edges() > 0 else {
            cache.min_num + i: 1.0 / n_pool for i in range(n_pool)
        }

        # Top affinity & anti-affinity pairs
        top_pos_idx = np.argsort(-z_ij)[:5]
        top_neg_idx = np.argsort(z_ij)[:5]
        top_pairs = [
            {
                "pair": [cache.min_num + int(tri_i[idx]), cache.min_num + int(tri_j[idx])],
                "count": int(c_ij[idx]),
                "pmi": round(float(pmi_ij[idx]), 4),
                "z": round(float(z_ij[idx]), 3),
                "fdr_q": round(float(q_vals[idx]), 4),
            }
            for idx in top_pos_idx
        ]
        anti_pairs = [
            {
                "pair": [cache.min_num + int(tri_i[idx]), cache.min_num + int(tri_j[idx])],
                "count": int(c_ij[idx]),
                "pmi": round(float(pmi_ij[idx]), 4),
                "z": round(float(z_ij[idx]), 3),
                "fdr_q": round(float(q_vals[idx]), 4),
            }
            for idx in top_neg_idx
        ]

        raw = {n: float(pr.get(n, 1.0 / n_pool)) for n in range(cache.min_num, cache.max_num + 1)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "n_pairs": int(c_ij.size),
                "expected_false_z_gt_2_guardrail": round(0.04550026 * c_ij.size, 1),
                "observed_z_gt_2_count": int(np.sum(np.abs(z_ij) > 2.0)),
                "fdr_sig_pairs_005": int(np.sum(q_vals < 0.05)),
                "top_affinity_pairs": top_pairs,
                "top_anti_affinity_pairs": anti_pairs,
            },
        )
