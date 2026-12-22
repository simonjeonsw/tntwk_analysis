"""Pydantic GameSpec schema and YAML loader (INV-01: Zero Hardcoded Game Rules)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class UnitPriceEntry(BaseModel):
    start_draw_seq: int = Field(ge=1)
    end_draw_seq: Optional[int] = Field(default=None, ge=1)
    unit_price: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_range(self) -> "UnitPriceEntry":
        if self.end_draw_seq is not None and self.end_draw_seq < self.start_draw_seq:
            raise ValueError(
                f"end_draw_seq ({self.end_draw_seq}) < start_draw_seq ({self.start_draw_seq})"
            )
        return self


class PoolSpec(BaseModel):
    min_num: int = Field(ge=1)
    max_num: int = Field(ge=1)
    pick_count: int = Field(ge=1)
    with_replacement: bool = False

    @property
    def pool_size(self) -> int:
        return self.max_num - self.min_num + 1

    @model_validator(mode="after")
    def _validate_bounds(self) -> "PoolSpec":
        if self.max_num < self.min_num:
            raise ValueError("max_num must be >= min_num")
        if not self.with_replacement and self.pick_count > self.pool_size:
            raise ValueError("pick_count cannot exceed pool_size without replacement")
        return self


class SecondaryPoolSpec(BaseModel):
    enabled: bool = False
    mode: Literal["none", "same_pool_bonus", "independent_pool"] = "none"
    min_num: Optional[int] = None
    max_num: Optional[int] = None
    pick_count: int = Field(default=0, ge=0)

    @property
    def pool_size(self) -> int:
        if not self.enabled or self.min_num is None or self.max_num is None:
            return 0
        return self.max_num - self.min_num + 1

    @model_validator(mode="after")
    def _validate_secondary(self) -> "SecondaryPoolSpec":
        if not self.enabled:
            if self.mode != "none":
                raise ValueError("Disabled secondary pool must have mode='none'")
            return self
        if self.mode == "none":
            raise ValueError("Enabled secondary pool cannot have mode='none'")
        if self.min_num is None or self.max_num is None or self.max_num < self.min_num:
            raise ValueError("Enabled secondary pool requires valid min_num <= max_num")
        if self.pick_count < 1:
            raise ValueError("Enabled secondary pool requires pick_count >= 1")
        return self


class PoolsConfig(BaseModel):
    main: PoolSpec
    secondary: SecondaryPoolSpec = Field(default_factory=SecondaryPoolSpec)


class CapabilitiesSpec(BaseModel):
    has_draw_order: bool = False
    has_multi_tier_winners: bool = False
    has_auto_manual_split: bool = False
    has_equipment_metadata: bool = False
    has_special_promo_events: bool = False


class SlipGridSpec(BaseModel):
    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    fill_order: Literal["row_major", "col_major"] = "row_major"


class OfficialSlipGridsSpec(BaseModel):
    main: SlipGridSpec
    secondary: Optional[SlipGridSpec] = None


class AltGridSpec(BaseModel):
    name: str
    cols: Optional[int] = Field(default=None, ge=1)
    layout: Optional[Literal["rect", "ulam_spiral"]] = "rect"


class ColorZoneSpec(BaseModel):
    range: tuple[int, int]
    color: str


class VisualAndSpatialSpec(BaseModel):
    official_slip_grids: OfficialSlipGridsSpec
    alternative_grids: list[AltGridSpec] = Field(default_factory=list)
    color_zones: list[ColorZoneSpec] = Field(default_factory=list)
    section_bins: list[tuple[int, int]] = Field(default_factory=list)


class CulturalCrowdPriorsSpec(BaseModel):
    birthday_range: tuple[int, int] = (1, 31)
    month_range: tuple[int, int] = (1, 12)
    lucky_numbers: list[int] = Field(default_factory=list)
    unlucky_numbers: list[int] = Field(default_factory=list)


class EraRegimeSpec(BaseModel):
    era_id: str
    start_date: str
    end_date: Optional[str] = None
    notes: Optional[str] = None


class PrizeTierRuleSpec(BaseModel):
    tier_rank: int = Field(ge=1)
    tier_label: str
    match_rule_code: str
    is_fixed_prize: bool
    fixed_prize_local: Optional[float] = None
    pari_mutuel_share_pct: Optional[float] = None


class DrawCutoffScheduleSpec(BaseModel):
    """Official sales cutoff timezone & local close time for pre-draw commit validation."""

    timezone: str = "UTC"
    utc_offset_hours: float = 0.0
    cutoff_hour: int = Field(default=20, ge=0, le=23)
    cutoff_minute: int = Field(default=0, ge=0, le=59)


class GameSpec(BaseModel):
    """Canonical GameSpec loaded strictly from configs/games/*.yaml."""

    game_id: str
    display_name: str
    country_code: str
    currency: str
    unit_price_schedule: list[UnitPriceEntry] = Field(min_length=1)
    theoretical_payout_ratio: float = Field(gt=0.0, le=1.0)
    pools: PoolsConfig
    total_combinations: int = Field(ge=1)
    capabilities: CapabilitiesSpec = Field(default_factory=CapabilitiesSpec)
    visual_and_spatial: VisualAndSpatialSpec
    cultural_crowd_priors: CulturalCrowdPriorsSpec = Field(
        default_factory=CulturalCrowdPriorsSpec
    )
    era_regimes: list[EraRegimeSpec] = Field(default_factory=list)
    prize_tiers: list[PrizeTierRuleSpec] = Field(default_factory=list)
    draw_weekdays: list[int] = Field(
        default_factory=list,
        description="ISO weekday numbers (0=Mon .. 6=Sun) for regular draws",
    )
    draw_cutoff_schedule: DrawCutoffScheduleSpec = Field(
        default_factory=DrawCutoffScheduleSpec
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def main_combinations(self) -> int:
        main = self.pools.main
        if main.with_replacement:
            return main.pool_size ** main.pick_count
        return math.comb(main.pool_size, main.pick_count)

    @property
    def secondary_combinations(self) -> int:
        sec = self.pools.secondary
        if sec.enabled and sec.mode == "independent_pool":
            return math.comb(sec.pool_size, sec.pick_count)
        return 1

    @model_validator(mode="after")
    def _validate_total_combinations(self) -> "GameSpec":
        expected = self.main_combinations * self.secondary_combinations
        if self.total_combinations != expected:
            raise ValueError(
                f"GameSpec '{self.game_id}': total_combinations={self.total_combinations} "
                f"does not match exact mathematical cardinality {expected} "
                f"(main={self.main_combinations} * sec={self.secondary_combinations})."
            )
        if self.pools.main.max_num > 64:
            raise ValueError(
                f"GameSpec '{self.game_id}': main.max_num={self.pools.main.max_num} exceeds uint64 bitmask bound (64)."
            )
        # Ensure contiguous non-overlapping price schedule starting at draw 1
        sorted_sched = sorted(self.unit_price_schedule, key=lambda e: e.start_draw_seq)
        if sorted_sched[0].start_draw_seq != 1:
            raise ValueError("unit_price_schedule must start at draw_seq 1")
        for idx in range(len(sorted_sched) - 1):
            cur = sorted_sched[idx]
            nxt = sorted_sched[idx + 1]
            if cur.end_draw_seq is None or cur.end_draw_seq + 1 != nxt.start_draw_seq:
                raise ValueError(
                    f"unit_price_schedule gap/overlap between {cur} and {nxt}"
                )
        return self

    def unit_price_for_draw(self, draw_seq: int) -> float:
        for entry in self.unit_price_schedule:
            if draw_seq >= entry.start_draw_seq and (
                entry.end_draw_seq is None or draw_seq <= entry.end_draw_seq
            ):
                return entry.unit_price
        raise KeyError(f"No unit price found for draw_seq={draw_seq} in {self.game_id}")

    def has_capability(self, cap_name: str) -> bool:
        if cap_name == "secondary_independent_pool":
            return self.pools.secondary.enabled and self.pools.secondary.mode == "independent_pool"
        if cap_name == "secondary_same_pool_bonus":
            return self.pools.secondary.enabled and self.pools.secondary.mode == "same_pool_bonus"
        if hasattr(self.capabilities, cap_name):
            return bool(getattr(self.capabilities, cap_name))
        raise ValueError(f"Unknown capability name: '{cap_name}'")

    def pool_bounds(self, zone: str = "main") -> tuple[int, int, int]:
        """Return (min_num, max_num, pick_count) for 'main' or 'secondary'."""
        if zone == "main":
            p = self.pools.main
            return (p.min_num, p.max_num, p.pick_count)
        if zone == "secondary":
            s = self.pools.secondary
            if not s.enabled or s.min_num is None or s.max_num is None:
                raise ValueError(f"Secondary pool not enabled for {self.game_id}")
            return (s.min_num, s.max_num, s.pick_count)
        raise ValueError(f"Unsupported zone '{zone}'")

    def next_draw_schedule(
        self, latest_official_draw_id: str, latest_draw_date: Any
    ) -> tuple[str, Any, Any]:
        """Compute exact next (official_draw_id, draw_date_est, draw_cutoff_utc) per GameSpec (BUG-01 fix)."""
        from datetime import date, datetime, timedelta, timezone

        if isinstance(latest_draw_date, str):
            last_dt = date.fromisoformat(latest_draw_date)
        else:
            last_dt = latest_draw_date

        # Next scheduled weekday strictly after latest_draw_date
        weekdays = set(self.draw_weekdays) if self.draw_weekdays else {5}
        next_dt = last_dt + timedelta(days=1)
        while next_dt.weekday() not in weekdays:
            next_dt += timedelta(days=1)

        # Compute exact next official_draw_id matching native format
        raw_id = str(latest_official_draw_id).strip()
        if self.country_code == "TW" and len(raw_id) >= 6 and raw_id.isdigit():
            # ROC format: YYYNNN (e.g. 115115 -> ROC 115, draw 115; resets to 001 on new Gregorian year)
            roc_next = next_dt.year - 1911
            roc_prev = int(raw_id[:3])
            seq_len = len(raw_id) - 3
            if roc_next > roc_prev:
                next_id = f"{roc_next:03d}{1:0{seq_len}d}"
            else:
                prev_num = int(raw_id[3:])
                next_id = f"{roc_prev:03d}{prev_num + 1:0{seq_len}d}"
        elif raw_id.isdigit():
            next_id = str(int(raw_id) + 1)
        else:
            next_id = f"{raw_id}_next"

        sched = self.draw_cutoff_schedule
        local_tz = timezone(timedelta(hours=sched.utc_offset_hours))
        cutoff_local = datetime(
            next_dt.year,
            next_dt.month,
            next_dt.day,
            sched.cutoff_hour,
            sched.cutoff_minute,
            0,
            tzinfo=local_tz,
        )
        cutoff_utc = cutoff_local.astimezone(timezone.utc)
        return next_id, next_dt, cutoff_utc


def load_game_spec(path: str | Path) -> GameSpec:
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return GameSpec.model_validate(raw)


def load_all_game_specs(config_dir: str | Path = "configs/games") -> dict[str, GameSpec]:
    root = Path(config_dir)
    specs: dict[str, GameSpec] = {}
    for yml in sorted(root.glob("*.yaml")):
        spec = load_game_spec(yml)
        specs[spec.game_id] = spec
    return specs
