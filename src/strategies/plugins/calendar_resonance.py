"""Plugin Group B: Exposure-Normalized Calendar & Lunar Resonance Scorer (docs/05 §2)."""

from __future__ import annotations

from datetime import date
from typing import Any

from korean_lunar_calendar import KoreanLunarCalendar
from pydantic import BaseModel, Field
from scipy.stats import binomtest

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
from src.strategies.base import BaseNumberScorer
from src.strategies.calibration import (
    build_number_score_result,
    build_uniform_status_result,
)

ALL_DATE_RULES = [
    "gregorian_month",
    "gregorian_day",
    "year_2digit",
    "month_plus_day",
    "abs_month_minus_day",
    "iso_week",
    "lunar_month",
    "lunar_day",
]

_LUNAR_CACHE: dict[date, tuple[int, int]] = {}


def _to_lunar_md(dt: date) -> tuple[int, int]:
    cached = _LUNAR_CACHE.get(dt)
    if cached is not None:
        return cached
    cal = KoreanLunarCalendar()
    cal.setSolarDate(dt.year, dt.month, dt.day)
    val = (int(cal.lunarMonth), int(cal.lunarDay))
    _LUNAR_CACHE[dt] = val
    return val


def triggered_numbers_for_date(
    dt: date,
    rule_name: str,
    min_num: int,
    max_num: int,
) -> set[int]:
    """Map draw_date to triggered candidate number set A_f(dt) strictly inside [min_num..max_num]."""
    cand: int | None = None
    if rule_name == "gregorian_month":
        cand = dt.month
    elif rule_name == "gregorian_day":
        cand = dt.day
    elif rule_name == "year_2digit":
        cand = dt.year % 100
    elif rule_name == "month_plus_day":
        cand = dt.month + dt.day
    elif rule_name == "abs_month_minus_day":
        cand = abs(dt.month - dt.day)
    elif rule_name == "iso_week":
        cand = dt.isocalendar().week
    elif rule_name == "lunar_month":
        cand = _to_lunar_md(dt)[0]
    elif rule_name == "lunar_day":
        cand = _to_lunar_md(dt)[1]

    if cand is not None and min_num <= cand <= max_num:
        return {cand}
    return set()


def is_date_match_count(combo: tuple[int, ...], draw_date: date) -> int:
    """Crowd-EV bridge helper: counts balls matching draw month, day, or 2-digit year."""
    targets = {draw_date.month, draw_date.day, draw_date.year % 100}
    return sum(1 for x in combo if x in targets)


class CalendarResonanceParams(BaseModel):
    enabled_date_rules: list[str] = Field(default_factory=lambda: list(ALL_DATE_RULES))
    min_exposures: int = Field(default=20, ge=1)
    target_draw_date: date | None = None
    crowd_bridge_export: bool = True
    beta_temp: float = Field(default=0.05, ge=0.0, le=2.0)


class CalendarResonanceScorer(BaseNumberScorer):
    spec = PluginSpec(
        plugin_id="calendar_resonance_v1",
        display_name="Exposure-Normalized Calendar & Lunar Resonance Scorer",
        category=PluginCategory.NUMBER_SCORER,
        target_zone=ZoneType.BOTH,
        required_capabilities=(),
        min_history_required=30,
        justification_tag=JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS,
        description="Exposure-normalized Gregorian/Lunar/Derived date resonance with Core 1 crowd bridge.",
    )
    param_schema = CalendarResonanceParams

    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        cfg: CalendarResonanceParams = self.parse_params(params)  # type: ignore[assignment]
        if view.count < self.spec.min_history_required:
            return build_uniform_status_result(
                self.spec.plugin_id, game, zone, view.cutoff_draw_seq,
                StatusFlag.BURN_IN_PENDING, self.spec.justification_tag,
            )

        min_n, max_n, pick_k = game.pool_bounds(zone.value)
        n_pool = max_n - min_n + 1
        p0 = pick_k / n_pool

        rule_stats: dict[str, dict[str, Any]] = {}
        # Strictly evaluate exposures & hits over HistoricalView (draw_seq < cutoff)
        for rule in cfg.enabled_date_rules:
            exposures = 0
            hits = 0
            for d in view.draws:
                trig = triggered_numbers_for_date(d.draw_date, rule, min_n, max_n)
                if not trig:
                    continue
                exposures += len(trig)
                drawn_set = (
                    set(d.main_nums_sorted)
                    if zone == ZoneType.MAIN
                    else ({d.secondary_num} if d.secondary_num is not None else set())
                )
                hits += len(trig & drawn_set)
            p_hat = (hits / exposures) if exposures > 0 else p0
            lift = p_hat / p0
            p_val = (
                float(binomtest(hits, exposures, p0).pvalue)
                if exposures >= cfg.min_exposures
                else 1.0
            )
            rule_stats[rule] = {
                "exposures": exposures,
                "hits": hits,
                "p_hat": round(p_hat, 5),
                "lift": round(lift, 4),
                "p_value": round(p_val, 5),
            }

        # Target date defaults strictly to next draw estimate (last_date + median step) if not supplied
        if cfg.target_draw_date is not None:
            target_dt = cfg.target_draw_date
        else:
            from datetime import timedelta

            last_dt = view.draws[-1].draw_date
            step_days = 7 if game.country_code == "KR" else 3
            target_dt = last_dt + timedelta(days=step_days)

        raw = {n: 0.0 for n in range(min_n, max_n + 1)}
        triggered_today: dict[str, list[int]] = {}
        for rule, st in rule_stats.items():
            trig = triggered_numbers_for_date(target_dt, rule, min_n, max_n)
            triggered_today[rule] = sorted(trig)
            if st["exposures"] >= cfg.min_exposures:
                delta_lift = st["lift"] - 1.0
                for n in trig:
                    raw[n] += delta_lift

        return build_number_score_result(
            self.spec.plugin_id, raw, game, zone, view.cutoff_draw_seq,
            self.spec.justification_tag, beta_temp=cfg.beta_temp,
            diagnostics={
                "target_date_used": target_dt.isoformat(),
                "rule_lift_table": rule_stats,
                "triggered_today": triggered_today,
            },
        )
