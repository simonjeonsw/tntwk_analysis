"""Plugin E4: Financial Technical Indicators on Appearance Density (EMA/MACD, RSI, Bollinger, FFT) (docs/06 §2)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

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


def _ema_series(y: np.ndarray, span: int) -> np.ndarray:
    """Vectorized EMA over axis=0 for (T, N) array."""
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(y, dtype=np.float64)
    out[0] = y[0]
    for i in range(1, y.shape[0]):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


class TechIndicatorParams(BaseModel):
    fast_span: int = Field(default=12, ge=3)
    slow_span: int = Field(default=36, ge=6)
    rsi_period: int = Field(default=14, ge=3)
    bollinger_window: int = Field(default=30, ge=10)
    mode: Literal["mean_revert", "trend_follow"] = "mean_revert"
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class TechnicalIndicatorScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="tech_indicators_v1",
        display_name="Appearance Density Technical Indicators (EMA/MACD/RSI/Bollinger/FFT)",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=50,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Financial oscillators (MACD, Wilder RSI, Bollinger Z, velocity/accel, FFT periodogram peak).",
    )
    param_schema = TechIndicatorParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: TechIndicatorParams = self.parse_params(params)  # type: ignore[assignment]
        min_req = max(self.spec.min_history_required, cfg.slow_span + 10)
        if view.count < min_req:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        cache = build_feature_cache(view, zone)
        y = cache.y_mat.astype(np.float64)
        t, n_pool = y.shape

        ema_fast = _ema_series(y, cfg.fast_span)
        ema_slow = _ema_series(y, cfg.slow_span)
        macd = ema_fast[-1] - ema_slow[-1]

        # Wilder RSI on smoothed density ema_fast
        deltas = np.diff(ema_fast[-cfg.rsi_period - 1 :], axis=0)
        gains = np.maximum(0.0, deltas).mean(axis=0)
        losses = np.maximum(0.0, -deltas).mean(axis=0)
        rs = gains / np.maximum(1e-9, losses)
        rsi = 100.0 - (100.0 / (1.0 + rs))

        # Bollinger Z on ema_fast
        bw = min(t, cfg.bollinger_window)
        win_d = ema_fast[-bw:]
        boll_z = (win_d[-1] - win_d.mean(axis=0)) / np.maximum(1e-9, win_d.std(axis=0))

        # Velocity & Acceleration (5-step difference)
        vel = ema_fast[-1] - ema_fast[-6]
        vel_prev = ema_fast[-6] - ema_fast[-11] if t >= 11 else np.zeros(n_pool)
        accel = vel - vel_prev

        # FFT Periodogram peak vs white-noise extreme-value threshold ln(T/2) (docs/06 E4)
        y_centered = y - y.mean(axis=0, keepdims=True)
        var_y = np.maximum(1e-9, y_centered.var(axis=0))
        fft_pow = (np.abs(np.fft.rfft(y_centered, axis=0))[1:] ** 2) / (t * var_y[None, :])
        peak_pow = np.max(fft_pow, axis=0) if fft_pow.shape[0] > 0 else np.zeros(n_pool)
        wn_thresh = math.log(max(2.0, t / 2.0))

        # Composite standardized signal
        macd_z = (macd - macd.mean()) / max(1e-9, macd.std())
        rsi_z = (rsi - 50.0) / 15.0
        comp = 0.4 * macd_z + 0.3 * rsi_z + 0.3 * boll_z
        sig = -comp if cfg.mode == "mean_revert" else comp

        raw = {cache.min_num + i: float(sig[i]) for i in range(n_pool)}
        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "mode": cfg.mode,
                "fft_white_noise_thresh": round(wn_thresh, 3),
                "fft_peaks_above_thresh_count": int(np.sum(peak_pow > wn_thresh)),
                "max_velocity": round(float(np.max(np.abs(vel))), 5),
                "max_accel": round(float(np.max(np.abs(accel))), 5),
            },
        )
