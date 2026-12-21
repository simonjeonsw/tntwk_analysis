"""3-Class Bayes Auto/Semi-Auto/Manual Elasticity & Rollover Sales Model (docs/04 §5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize

from src.core.canonical_models import StatusFlag
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView


def estimate_3class_latent_shares(
    auto_winners: np.ndarray,
    semi_winners: np.ndarray,
    manual_winners: np.ndarray,
    m_manual_per_draw: np.ndarray,
    rho_semi: float = 0.5,
) -> dict[str, Any]:
    """Estimate latent population shares (m_auto, m_semi, m_manual) via Bayes-corrected Multinomial MLE.

    Model (docs/04 §5.1):
        M_auto = 1.0
        M_semi(c) = 1.0 + rho_semi * (M_manual(c) - 1.0)
        P(class j | Win c_t) = m_j * M_j(c_t) / sum_l m_l * M_l(c_t)
    """
    a = np.asarray(auto_winners, dtype=np.float64)
    s = np.asarray(semi_winners, dtype=np.float64)
    m = np.asarray(manual_winners, dtype=np.float64)
    mm = np.maximum(1e-3, np.asarray(m_manual_per_draw, dtype=np.float64))
    ms = np.maximum(1e-3, 1.0 + rho_semi * (mm - 1.0))

    total_w = a + s + m
    valid = total_w > 0
    if int(np.sum(valid)) < 5:
        return {"status": StatusFlag.BURN_IN_PENDING.value}

    a, s, m, mm, ms = a[valid], s[valid], m[valid], mm[valid], ms[valid]
    has_semi = float(np.sum(s)) > 0

    def _softmax(u: np.ndarray) -> np.ndarray:
        e = np.exp(u - np.max(u))
        return e / np.sum(e)

    if has_semi:
        def _nll3(logits: np.ndarray) -> float:
            p = _softmax(np.array([0.0, logits[0], logits[1]]))
            denom = p[0] * 1.0 + p[1] * ms + p[2] * mm
            ll = (
                a * np.log(np.maximum(1e-12, p[0] / denom))
                + s * np.log(np.maximum(1e-12, (p[1] * ms) / denom))
                + m * np.log(np.maximum(1e-12, (p[2] * mm) / denom))
            )
            return -float(np.sum(ll))

        res = minimize(_nll3, np.array([-2.0, -0.5]), method="BFGS")
        shares = _softmax(np.array([0.0, res.x[0], res.x[1]]))
        m_auto, m_semi, m_manual = float(shares[0]), float(shares[1]), float(shares[2])
    else:
        def _nll2(logit_m: np.ndarray) -> float:
            p = _softmax(np.array([0.0, logit_m[0]]))
            denom = p[0] * 1.0 + p[1] * mm
            ll = a * np.log(np.maximum(1e-12, p[0] / denom)) + m * np.log(
                np.maximum(1e-12, (p[1] * mm) / denom)
            )
            return -float(np.sum(ll))

        res = minimize(_nll2, np.array([-0.5]), method="BFGS")
        shares = _softmax(np.array([0.0, res.x[0]]))
        m_auto, m_semi, m_manual = float(shares[0]), 0.0, float(shares[1])

    tot = float(np.sum(a + s + m))
    return {
        "status": StatusFlag.OK.value,
        "n_draws": int(a.size),
        "rho_semi": rho_semi,
        "raw_winner_shares": {
            "auto": round(float(np.sum(a)) / tot, 4),
            "semi_auto": round(float(np.sum(s)) / tot, 4),
            "manual": round(float(np.sum(m)) / tot, 4),
        },
        "bayes_corrected_population_shares": {
            "auto": round(m_auto, 4),
            "semi_auto": round(m_semi, 4),
            "manual": round(m_manual, 4),
        },
    }


def fit_auto_manual_and_rollover_audit(
    view: HistoricalView,
    game: GameSpec,
    deconv_gamma: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Run 3-class Bayes share decomposition & rollover sales elasticity on HistoricalView."""
    out: dict[str, Any] = {"game_id": game.game_id}

    if game.capabilities.has_auto_manual_split:
        auto_l, semi_l, man_l, mult_l = [], [], [], []
        for d in view.draws:
            if d.auto_winners_t1 is None or d.manual_winners_t1 is None:
                continue
            auto_l.append(d.auto_winners_t1)
            semi_l.append(d.semi_auto_winners_t1 or 0)
            man_l.append(d.manual_winners_t1)
            if deconv_gamma:
                log_m = sum(float(deconv_gamma.get(n, 0.0)) for n in d.main_nums_sorted)
                # Manual players carry full popularity bias; scale slightly above blended market gamma
                mult_l.append(math.exp(log_m * 2.0))
            else:
                mult_l.append(1.0)
        out["auto_manual_3class"] = estimate_3class_latent_shares(
            np.array(auto_l),
            np.array(semi_l),
            np.array(man_l),
            np.array(mult_l),
        )
    else:
        out["auto_manual_3class"] = {
            "status": StatusFlag.SKIPPED_CAPABILITY.value,
            "reason": f"{game.game_id} has_auto_manual_split=false",
        }

    # Rollover sales elasticity: ln(S_t) ~ c0 + eta * ln(J_t) + beta_roll * rollover_count + time_trend
    sales_rows = [
        d
        for d in view.draws
        if d.ticket_count_est is not None
        and d.ticket_count_est > 0
        and d.jackpot_pool_local is not None
        and d.jackpot_pool_local > 0
        and d.rollover_count is not None
    ]
    if len(sales_rows) >= 50:
        ln_s = np.log([float(d.ticket_count_est) for d in sales_rows])  # type: ignore[arg-type]
        ln_j = np.log([float(d.jackpot_pool_local) for d in sales_rows])  # type: ignore[arg-type]
        roll_c = np.array([float(d.rollover_count) for d in sales_rows])  # type: ignore[arg-type]
        t_norm = np.linspace(0.0, 1.0, len(sales_rows))
        x_mat = sm.add_constant(np.column_stack([ln_j, roll_c, t_norm]))
        ols = sm.OLS(ln_s, x_mat).fit()
        out["rollover_sales_elasticity"] = {
            "status": StatusFlag.OK.value,
            "n_draws": len(sales_rows),
            "r2": round(float(ols.rsquared), 4),
            "eta_jackpot_elasticity": round(float(ols.params[1]), 4),
            "eta_p_value": round(float(ols.pvalues[1]), 6),
            "beta_rollover_count": round(float(ols.params[2]), 4),
            "rollover_draws_count": int(np.sum(roll_c > 0)),
        }
    else:
        out["rollover_sales_elasticity"] = {
            "status": StatusFlag.DEGRADED_METADATA.value,
            "reason": f"Only {len(sales_rows)} draws with sales+jackpot+rollover metadata.",
        }

    return out
