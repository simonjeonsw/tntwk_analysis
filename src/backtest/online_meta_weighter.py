"""Online Hedge Bandit Meta-Weighter & Contrarian Inversion Engine (docs/06 §4 G4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class HedgeBanditMetaWeighter:
    """Exponentially Weighted Forecaster (Hedge) with weight floor/cap & contrarian shadow mirrors.

    Strictly updates weights AFTER observing draw t-1's Log-Loss ΔBits (zero look-ahead).
    """

    def __init__(
        self,
        plugin_ids: list[str],
        learning_rate_eta: float = 0.5,
        weight_floor: float = 0.01,
        weight_cap: float = 0.50,
        allow_contrarian_inversion: bool = False,
    ) -> None:
        self.base_plugin_ids = list(plugin_ids)
        self.allow_contrarian_inversion = allow_contrarian_inversion
        self.arm_ids = list(plugin_ids)
        if allow_contrarian_inversion:
            self.arm_ids.extend([f"inv_{pid}" for pid in plugin_ids])

        self.eta = float(learning_rate_eta)
        self.weight_floor = float(weight_floor)
        self.weight_cap = float(weight_cap)
        self._weights = np.full(len(self.arm_ids), 1.0 / max(1, len(self.arm_ids)), dtype=np.float64)
        self.history: list[dict[str, float]] = []

    @property
    def weights(self) -> dict[str, float]:
        return {arm: float(self._weights[i]) for i, arm in enumerate(self.arm_ids)}

    def blend_normalized_scores(
        self, plugin_norm_scores: dict[str, dict[int, float]]
    ) -> dict[int, float]:
        """Blend per-plugin normalized scores [0, 1] using current bandit weights."""
        if not plugin_norm_scores:
            return {}
        sample_keys = sorted(next(iter(plugin_norm_scores.values())).keys())
        blended = {n: 0.0 for n in sample_keys}
        w_used = 0.0
        for idx, arm in enumerate(self.arm_ids):
            w = float(self._weights[idx])
            if arm.startswith("inv_"):
                base_id = arm[4:]
                if base_id not in plugin_norm_scores:
                    continue
                scores = {n: 1.0 - v for n, v in plugin_norm_scores[base_id].items()}
            else:
                if arm not in plugin_norm_scores:
                    continue
                scores = plugin_norm_scores[arm]
            for n in sample_keys:
                blended[n] += w * float(scores[n])
            w_used += w
        if w_used > 0.0:
            for n in sample_keys:
                blended[n] /= w_used
        return blended

    def update(self, arm_delta_bits: dict[str, float]) -> dict[str, float]:
        """Multiplicative Hedge update: w_{t,j} proportional to w_{t-1,j} * exp(eta * delta_bits)."""
        gains = np.array([float(arm_delta_bits.get(arm, 0.0)) for arm in self.arm_ids], dtype=np.float64)
        # Shift for numerical stability
        scaled = self.eta * gains
        scaled -= np.max(scaled)
        raw_w = self._weights * np.exp(scaled)
        total = float(np.sum(raw_w))
        if total <= 0.0:
            raw_w = np.full_like(raw_w, 1.0 / len(raw_w))
        else:
            raw_w /= total

        # Project onto bounded simplex [floor, cap] via iterative clipping + renormalization
        eff_floor = min(self.weight_floor, 1.0 / max(1, len(raw_w)))
        eff_cap = max(self.weight_cap, 1.0 / max(1, len(raw_w)))
        for _ in range(10):
            raw_w = np.clip(raw_w, eff_floor, eff_cap)
            raw_w /= float(np.sum(raw_w))

        self._weights = raw_w
        snap = self.weights
        self.history.append(snap)
        return snap
