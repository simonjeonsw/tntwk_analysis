"""Stage 1 Ingestion Runner: Populates lottery_master.db, Parquet mirrors, and reconciliation report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa

from src.core.game_spec import load_all_game_specs
from src.core.storage import StorageManager
from src.ingestion.adapters.kr_dhlottery import KrDhlotteryAdapter
from src.ingestion.adapters.tw_archive_backfill import TwArchiveBackfillAdapter
from src.ingestion.adapters.tw_official_api import TwOfficialTier1Adapter


def _export_game_parquets(storage: StorageManager, game_id: str) -> dict[str, str]:
    draws = storage.load_draws(game_id, include_special_events=True)
    draws_tbl = pa.table(
        {
            "game_id": [d.game_id for d in draws],
            "draw_seq": pa.array([d.draw_seq for d in draws], type=pa.int32()),
            "official_draw_id": [d.official_draw_id for d in draws],
            "draw_date": [d.draw_date for d in draws],
            "era_regime": [d.era_regime for d in draws],
            "main_nums_sorted": [list(d.main_nums_sorted) for d in draws],
            "main_nums_draw_order": [
                list(d.main_nums_draw_order) if d.main_nums_draw_order is not None else None
                for d in draws
            ],
            "secondary_num": pa.array(
                [d.secondary_num for d in draws], type=pa.uint8()
            ),
            "main_bitmask_u64": pa.array(
                [d.main_bitmask_u64 for d in draws], type=pa.uint64()
            ),
            "is_special_event": [d.is_special_event for d in draws],
            "total_sales_local": [d.total_sales_local for d in draws],
            "ticket_unit_price": [d.ticket_unit_price for d in draws],
            "ticket_count_est": [d.ticket_count_est for d in draws],
            "rollover_count": [d.rollover_count for d in draws],
            "jackpot_pool_local": [d.jackpot_pool_local for d in draws],
            "auto_winners_t1": [d.auto_winners_t1 for d in draws],
            "semi_auto_winners_t1": [d.semi_auto_winners_t1 for d in draws],
            "manual_winners_t1": [d.manual_winners_t1 for d in draws],
            "machine_id": [d.machine_id for d in draws],
            "ball_set_id": [d.ball_set_id for d in draws],
            "source_tier": [d.source_tier for d in draws],
        }
    )
    draws_pq = storage.write_parquet(
        draws_tbl, Path("data/processed") / f"{game_id}_draws.parquet"
    )
    out = {"draws_parquet": str(draws_pq)}

    tiers = storage.load_prize_tiers(game_id)
    if tiers:
        tiers_tbl = pa.table(
            {
                "game_id": [t.game_id for t in tiers],
                "draw_seq": pa.array([t.draw_seq for t in tiers], type=pa.int32()),
                "tier_rank": pa.array([t.tier_rank for t in tiers], type=pa.uint8()),
                "tier_label": [t.tier_label for t in tiers],
                "match_rule_code": [t.match_rule_code for t in tiers],
                "winner_count": pa.array([t.winner_count for t in tiers], type=pa.int64()),
                "prize_per_winner_local": [t.prize_per_winner_local for t in tiers],
                "total_tier_payout_local": [t.total_tier_payout_local for t in tiers],
                "is_fixed_prize": [t.is_fixed_prize for t in tiers],
            }
        )
        tiers_pq = storage.write_parquet(
            tiers_tbl, Path("data/processed") / f"{game_id}_prize_tiers.parquet"
        )
        out["prize_tiers_parquet"] = str(tiers_pq)
    return out


def run_stage1_ingestion(games_filter: list[str] | None = None) -> dict[str, Any]:
    specs = load_all_game_specs("configs/games")
    storage = StorageManager("data/processed/lottery_master.db")
    summary: dict[str, Any] = {}
    reconciliation_reports: dict[str, Any] = {}

    target_order = ["kr_lotto645", "tw_biglotto649", "tw_superlotto638"]
    if games_filter:
        target_order = [g for g in target_order if g in games_filter]

    for game_id in target_order:
        spec = specs[game_id]
        print(f"\n=== Ingesting {game_id} ({spec.display_name}) ===")
        if game_id == "kr_lotto645":
            adapter = KrDhlotteryAdapter(fetch_draw_order=True, draw_order_workers=10)
            bundle = adapter.ingest(spec)
        else:
            # Check optional local Tier-1 official CSV drop-in first
            tier1 = TwOfficialTier1Adapter()
            t1_bundle = tier1.ingest(spec)
            for a in t1_bundle.audit_entries:
                storage.log_ingestion_audit(**a)
            if t1_bundle.draws:
                bundle = t1_bundle
            else:
                adapter_tw = TwArchiveBackfillAdapter(verify_pages=20, verify_workers=8)
                bundle = adapter_tw.ingest(spec)

        storage.upsert_draws(bundle.draws)
        if bundle.prize_tiers:
            storage.upsert_prize_tiers(bundle.prize_tiers)
        for a in bundle.audit_entries:
            storage.log_ingestion_audit(**a)
        pq_paths = _export_game_parquets(storage, game_id)

        if bundle.reconciliation_report is not None:
            reconciliation_reports[game_id] = bundle.reconciliation_report
            print(
                f"  [reconcile] overlap={bundle.reconciliation_report['overlap_draw_count']} draws "
                f"({bundle.reconciliation_report['overlap_span_years']} yrs), "
                f"mismatches={bundle.reconciliation_report['mismatch_count']}"
            )

        order_count = sum(1 for d in bundle.draws if d.main_nums_draw_order is not None)
        summary[game_id] = {
            "draw_count": len(bundle.draws),
            "earliest_draw": f"{bundle.draws[0].official_draw_id} ({bundle.draws[0].draw_date})",
            "latest_draw": f"{bundle.draws[-1].official_draw_id} ({bundle.draws[-1].draw_date})",
            "draw_order_filled": order_count,
            "prize_tier_rows": len(bundle.prize_tiers),
            "parquets": pq_paths,
        }
        print(
            f"  [done] {len(bundle.draws)} draws, draw_order={order_count}/{len(bundle.draws)}, "
            f"prize_tiers={len(bundle.prize_tiers)}"
        )

    diff_report_path = Path("data/reports/reconciliation_diff_report.json")
    diff_report_path.parent.mkdir(parents=True, exist_ok=True)
    merged_reconcil: dict[str, Any] = {}
    if diff_report_path.exists():
        try:
            merged_reconcil = json.loads(diff_report_path.read_text(encoding="utf-8"))
        except Exception:
            merged_reconcil = {}
    merged_reconcil.update(reconciliation_reports)
    diff_report_path.write_text(
        json.dumps(merged_reconcil, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[stage1_ingest] Wrote {diff_report_path}")
    return summary


if __name__ == "__main__":
    run_stage1_ingestion()
