"""Multi-Source Reconciliation, ROC-to-ISO Normalization & Era Tagging (docs/02 §2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec


def roc_to_gregorian_year(roc_year: int) -> int:
    """Convert Republic of China (ROC) year to Gregorian year (ROC + 1911)."""
    if roc_year < 80 or roc_year > 200:
        raise ValueError(f"Out-of-range ROC year: {roc_year}")
    return roc_year + 1911


def roc_to_iso_date(roc_year: int, month: int, day: int) -> date:
    """Convert ROC (year, month, day) to strict ISO Gregorian date."""
    return date(roc_to_gregorian_year(roc_year), month, day)


def assign_era_regime(draw_date: date, game_spec: GameSpec) -> str:
    """Assign canonical era_regime strictly from GameSpec.era_regimes (INV-01)."""
    for era in game_spec.era_regimes:
        start = date.fromisoformat(era.start_date)
        end = date.fromisoformat(era.end_date) if era.end_date else None
        if draw_date >= start and (end is None or draw_date <= end):
            return era.era_id
    return "UNCLASSIFIED_ERA"


@dataclass
class CrossSourceRecord:
    """Minimal normalized record from a secondary verification source."""

    draw_date: date
    main_nums_sorted: tuple[int, ...]
    secondary_num: int | None
    official_draw_id: str | None = None
    main_nums_draw_order: tuple[int, ...] | None = None


def reconcile_overlap(
    game_id: str,
    primary_records: list[DrawRecord],
    secondary_records: list[CrossSourceRecord],
    primary_source_name: str,
    secondary_source_name: str,
    min_overlap_draws: int = 200,
) -> dict[str, Any]:
    """Verify zero-tolerance agreement across overlapping draws (Gate G6)."""
    primary_by_date = {r.draw_date: r for r in primary_records if not r.is_special_event}
    secondary_by_date = {r.draw_date: r for r in secondary_records}

    overlap_dates = sorted(set(primary_by_date.keys()) & set(secondary_by_date.keys()))
    mismatches: list[dict[str, Any]] = []

    for dt in overlap_dates:
        p = primary_by_date[dt]
        s = secondary_by_date[dt]
        diffs: list[str] = []
        if p.main_nums_sorted != s.main_nums_sorted:
            diffs.append(f"main: primary={p.main_nums_sorted} vs secondary={s.main_nums_sorted}")
        if p.secondary_num != s.secondary_num:
            diffs.append(f"secondary: primary={p.secondary_num} vs secondary={s.secondary_num}")
        if (
            p.main_nums_draw_order is not None
            and s.main_nums_draw_order is not None
            and p.main_nums_draw_order != s.main_nums_draw_order
        ):
            diffs.append(
                f"draw_order: primary={p.main_nums_draw_order} vs secondary={s.main_nums_draw_order}"
            )
        if diffs:
            mismatches.append(
                {
                    "draw_date": dt.isoformat(),
                    "official_draw_id": p.official_draw_id,
                    "diffs": diffs,
                }
            )

    overlap_span_days = (
        (overlap_dates[-1] - overlap_dates[0]).days if len(overlap_dates) >= 2 else 0
    )
    overlap_span_years = round(overlap_span_days / 365.25, 2)
    passed = (len(overlap_dates) >= min_overlap_draws) and (len(mismatches) == 0)

    return {
        "game_id": game_id,
        "primary_source": primary_source_name,
        "secondary_source": secondary_source_name,
        "primary_total_draws": len(primary_by_date),
        "secondary_fetched_draws": len(secondary_by_date),
        "overlap_draw_count": len(overlap_dates),
        "overlap_start_date": overlap_dates[0].isoformat() if overlap_dates else None,
        "overlap_end_date": overlap_dates[-1].isoformat() if overlap_dates else None,
        "overlap_span_years": overlap_span_years,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:25],
        "gate_g6_pass": passed,
    }


def enrich_draw_order(
    records: list[DrawRecord],
    draw_order_by_id: dict[str, tuple[tuple[int, ...], int | None]],
) -> tuple[list[DrawRecord], dict[str, Any]]:
    """Attach draw order strictly when 100% set-equality against official sorted main holds."""
    enriched: list[DrawRecord] = []
    matched = 0
    missing = 0
    rejected_mismatches: list[dict[str, Any]] = []

    for rec in records:
        entry = draw_order_by_id.get(rec.official_draw_id)
        if entry is None:
            missing += 1
            enriched.append(rec)
            continue
        order_main, order_sec = entry
        set_ok = tuple(sorted(order_main)) == rec.main_nums_sorted
        sec_ok = (order_sec is None) or (order_sec == rec.secondary_num)
        if set_ok and sec_ok:
            matched += 1
            enriched.append(rec.model_copy(update={"main_nums_draw_order": tuple(order_main)}))
        else:
            rejected_mismatches.append(
                {
                    "official_draw_id": rec.official_draw_id,
                    "official_main": list(rec.main_nums_sorted),
                    "official_sec": rec.secondary_num,
                    "order_main": list(order_main),
                    "order_sec": order_sec,
                }
            )
            enriched.append(rec)

    stats = {
        "total_records": len(records),
        "draw_order_matched": matched,
        "draw_order_missing": missing,
        "draw_order_rejected_mismatch": len(rejected_mismatches),
        "fill_rate": round(matched / len(records), 4) if records else 0.0,
        "rejected_samples": rejected_mismatches[:10],
    }
    return enriched, stats
