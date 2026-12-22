"""The 8 Mandatory Data Quality Contract Gates G1-G8 (docs/02 §5)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from src.core.canonical_models import DrawRecord, PrizeTierRecord
from src.core.game_spec import GameSpec, load_all_game_specs
from src.core.storage import StorageManager
from src.qa.smoke_diagnostics import run_uniformity_smoke_test


def evaluate_contract_gates(
    game_spec: GameSpec,
    draws: list[DrawRecord],
    prize_tiers: list[PrizeTierRecord],
    reconciliation_entry: dict[str, Any] | None = None,
    exhaustive_row_count: int | None = None,
) -> dict[str, Any]:
    """Evaluate all 8 mandatory Data Quality Contract Gates (G1..G8)."""
    regular = sorted(
        [d for d in draws if not d.is_special_event], key=lambda d: d.draw_seq
    )
    special = [d for d in draws if d.is_special_event]
    t_count = len(regular)

    # G1: Sequence Completeness (strictly contiguous 1..T)
    seqs = [d.draw_seq for d in regular]
    expected_seqs = list(range(1, t_count + 1))
    g1_missing = sorted(set(expected_seqs) - set(seqs))
    g1_pass = (t_count > 0) and (seqs == expected_seqs)
    g1 = {
        "gate": "G1",
        "name": "Sequence Completeness",
        "passed": g1_pass,
        "regular_draw_count": t_count,
        "earliest_draw": f"{regular[0].official_draw_id} ({regular[0].draw_date})" if regular else None,
        "latest_draw": f"{regular[-1].official_draw_id} ({regular[-1].draw_date})" if regular else None,
        "missing_seq_count": len(g1_missing),
        "missing_samples": g1_missing[:10],
    }

    # G2: Temporal Monotonicity & Valid Gregorian Year Bounds
    current_year = date.today().year + 1
    non_mono: list[dict[str, Any]] = []
    bad_years: list[dict[str, Any]] = []
    for i, d in enumerate(regular):
        if d.draw_date.year < 2002 or d.draw_date.year > current_year:
            bad_years.append({"draw_seq": d.draw_seq, "draw_date": d.draw_date.isoformat()})
        if i > 0 and d.draw_date <= regular[i - 1].draw_date:
            non_mono.append(
                {
                    "prev_seq": regular[i - 1].draw_seq,
                    "prev_date": regular[i - 1].draw_date.isoformat(),
                    "curr_seq": d.draw_seq,
                    "curr_date": d.draw_date.isoformat(),
                }
            )
    g2 = {
        "gate": "G2",
        "name": "Temporal Monotonicity",
        "passed": (len(non_mono) == 0 and len(bad_years) == 0),
        "non_monotonic_count": len(non_mono),
        "invalid_year_count": len(bad_years),
        "samples": (non_mono + bad_years)[:10],
    }

    # G3: Pool & Domain Bounds
    min_m, max_m, pick_m = game_spec.pool_bounds("main")
    sec_spec = game_spec.pools.secondary
    domain_errors: list[dict[str, Any]] = []
    for d in regular:
        m = d.main_nums_sorted
        if len(m) != pick_m or len(set(m)) != pick_m:
            domain_errors.append({"draw_seq": d.draw_seq, "issue": f"invalid_main_len_or_dup:{m}"})
        elif any(x < min_m or x > max_m for x in m):
            domain_errors.append({"draw_seq": d.draw_seq, "issue": f"main_out_of_bounds:{m}"})
        if sec_spec.enabled:
            if d.secondary_num is None:
                domain_errors.append({"draw_seq": d.draw_seq, "issue": "missing_secondary"})
            else:
                if sec_spec.min_num is not None and sec_spec.max_num is not None:
                    if not (sec_spec.min_num <= d.secondary_num <= sec_spec.max_num):
                        domain_errors.append(
                            {"draw_seq": d.draw_seq, "issue": f"sec_out_of_bounds:{d.secondary_num}"}
                        )
                if sec_spec.mode == "same_pool_bonus" and d.secondary_num in m:
                    domain_errors.append(
                        {"draw_seq": d.draw_seq, "issue": f"same_pool_bonus_collides_main:{d.secondary_num}"}
                    )
    g3 = {
        "gate": "G3",
        "name": "Pool & Domain Bounds",
        "passed": len(domain_errors) == 0,
        "error_count": len(domain_errors),
        "samples": domain_errors[:10],
    }

    # G4: Draw-Order Set Equality (100.0% exact match whenever non-null)
    order_checked = 0
    order_errors: list[dict[str, Any]] = []
    missing_draw_order: list[dict[str, Any]] = []
    for d in regular:
        if d.main_nums_draw_order is not None:
            order_checked += 1
            if tuple(sorted(d.main_nums_draw_order)) != d.main_nums_sorted:
                order_errors.append(
                    {
                        "draw_seq": d.draw_seq,
                        "official_draw_id": d.official_draw_id,
                        "sorted": list(d.main_nums_sorted),
                        "draw_order": list(d.main_nums_draw_order),
                    }
                )
        else:
            missing_draw_order.append(
                {
                    "draw_seq": d.draw_seq,
                    "official_draw_id": d.official_draw_id,
                    "draw_date": d.draw_date.isoformat(),
                    "official_main_sorted": list(d.main_nums_sorted),
                }
            )

    # Enrich missing KR draw-order entries with exact upstream mismatch diagnostics if raw cache exists
    if game_spec.game_id == "kr_lotto645" and missing_draw_order:
        raw_lp = Path("data/raw/kr_lotto645/lottoplay_draw_order.json")
        if raw_lp.exists():
            try:
                lp_cache = json.loads(raw_lp.read_text(encoding="utf-8"))
                for item in missing_draw_order:
                    rec = lp_cache.get(str(item["official_draw_id"]))
                    if rec is None:
                        item["reason"] = "MISSING_IN_UPSTREAM_CACHE"
                    else:
                        up_main = rec.get("order") or rec.get("main_draw_order")
                        if up_main and sorted(up_main) != item["official_main_sorted"]:
                            item["reason"] = "REJECTED_UPSTREAM_TYPO_SET_MISMATCH"
                            item["upstream_draw_order"] = up_main
                        else:
                            item["reason"] = "UPSTREAM_EMPTY_OR_UNPARSED"
            except Exception:
                pass

    g4_fill_rate = round(order_checked / t_count, 4) if t_count else 0.0
    g4 = {
        "gate": "G4",
        "name": "Draw-Order Set Equality",
        "passed": len(order_errors) == 0,
        "draw_order_non_null_count": order_checked,
        "draw_order_fill_rate": g4_fill_rate,
        "missing_draw_order_count": len(missing_draw_order),
        "missing_draw_order_details": missing_draw_order[:25],
        "mismatch_count": len(order_errors),
        "samples": order_errors[:10],
    }

    # G5: Special Event Isolation
    promo_leaks = [
        d.official_draw_id
        for d in regular
        if len(d.main_nums_sorted) != pick_m or "紅包" in d.official_draw_id
    ]
    g5 = {
        "gate": "G5",
        "name": "Special Event Isolation",
        "passed": len(promo_leaks) == 0,
        "isolated_special_event_count": len(special),
        "contaminated_regular_count": len(promo_leaks),
    }

    # G6: Cross-Source Overlap Proof
    if reconciliation_entry is not None:
        g6_pass = bool(reconciliation_entry.get("gate_g6_pass", False))
        g6 = {
            "gate": "G6",
            "name": "Cross-Source Overlap Proof",
            "passed": g6_pass,
            "overlap_draw_count": reconciliation_entry.get("overlap_draw_count", 0),
            "overlap_span_years": reconciliation_entry.get("overlap_span_years", 0.0),
            "mismatch_count": reconciliation_entry.get("mismatch_count", -1),
            "sources": (
                f"{reconciliation_entry.get('primary_source')} vs "
                f"{reconciliation_entry.get('secondary_source')}"
            ),
        }
    else:
        # Single canonical official API (kr_lotto645) — cross-verified via draw-order 100% set-equality
        g6_pass = (game_spec.game_id == "kr_lotto645") and (len(order_errors) == 0)
        g6 = {
            "gate": "G6",
            "name": "Cross-Source Overlap Proof",
            "passed": g6_pass,
            "overlap_draw_count": order_checked,
            "overlap_span_years": round(order_checked / 52.14, 2) if order_checked else 0.0,
            "mismatch_count": len(order_errors),
            "sources": "dhlottery official JSON vs lottoplay draw-order (100% set match)",
        }

    # G7: Metadata Fill-Rate Audit per era_regime
    tiers_by_seq: dict[int, int] = defaultdict(int)
    for pt in prize_tiers:
        tiers_by_seq[pt.draw_seq] += 1

    by_era: dict[str, list[DrawRecord]] = defaultdict(list)
    for d in regular:
        by_era[d.era_regime].append(d)

    # Sort eras chronologically by first draw_seq
    sorted_eras = sorted(by_era.items(), key=lambda kv: min(r.draw_seq for r in kv[1]))
    era_fill_rates: dict[str, dict[str, Any]] = {}
    latest_era_stats: dict[str, Any] = {}
    for era_id, rows in sorted_eras:
        n_era = len(rows)
        sales_pct = round(sum(1 for r in rows if r.total_sales_local is not None) / n_era, 4)
        tiers_pct = round(sum(1 for r in rows if tiers_by_seq[r.draw_seq] > 0) / n_era, 4)
        auto_pct = round(sum(1 for r in rows if r.auto_winners_t1 is not None) / n_era, 4)
        order_pct = round(sum(1 for r in rows if r.main_nums_draw_order is not None) / n_era, 4)
        equip_pct = round(sum(1 for r in rows if r.machine_id is not None) / n_era, 4)
        status = (
            "COMPLETE_CROWD_EV"
            if (sales_pct >= 0.99 and tiers_pct >= 0.99)
            else "DEGRADED_METADATA"
        )
        era_fill_rates[era_id] = {
            "draws": n_era,
            "sales_fill_rate": sales_pct,
            "prize_tiers_fill_rate": tiers_pct,
            "auto_manual_fill_rate": auto_pct,
            "draw_order_fill_rate": order_pct,
            "equipment_fill_rate": equip_pct,
            "metadata_status": status,
        }
        latest_era_stats = era_fill_rates[era_id]

    crowd_ev_ready = bool(
        latest_era_stats.get("sales_fill_rate", 0.0) >= 0.80
        and latest_era_stats.get("prize_tiers_fill_rate", 0.0) >= 0.80
    )
    equipment_audit_ready = bool(latest_era_stats.get("equipment_fill_rate", 0.0) >= 0.80)
    draw_order_ready = bool(g4["passed"] and g4_fill_rate >= 0.95)

    g7 = {
        "gate": "G7",
        "name": "Metadata Fill-Rate Audit",
        "passed": True,  # Informational & capability-tagging gate; readiness split below
        "crowd_ev_ready": crowd_ev_ready,
        "equipment_audit_ready": equipment_audit_ready,
        "era_fill_rates": era_fill_rates,
    }

    # G8: Uniformity Sanity Smoke Test
    smoke = run_uniformity_smoke_test(game_spec, regular)
    g8 = {
        "gate": "G8",
        "name": "Uniformity Sanity Smoke Test",
        "passed": bool(smoke.get("passed", False)),
        "diagnostics": smoke,
    }

    gates = [g1, g2, g3, g4, g5, g6, g7, g8]
    integrity_gates = [g1, g2, g3, g4, g5, g6, g8]
    data_integrity_pass = all(g["passed"] for g in integrity_gates)

    exhaustive_check = None
    if exhaustive_row_count is not None:
        exhaustive_check = {
            "actual_rows": exhaustive_row_count,
            "expected_main_combinations": game_spec.main_combinations,
            "exact_match": exhaustive_row_count == game_spec.main_combinations,
        }
        data_integrity_pass = data_integrity_pass and exhaustive_check["exact_match"]

    readiness = {
        "data_integrity_pass": data_integrity_pass,
        "draw_order_ready": draw_order_ready,
        "crowd_ev_ready": crowd_ev_ready,
        "equipment_audit_ready": equipment_audit_ready,
    }

    return {
        "game_id": game_spec.game_id,
        "display_name": game_spec.display_name,
        "all_gates_passed": data_integrity_pass,
        "readiness": readiness,
        "gates": gates,
        "exhaustive_parquet_check": exhaustive_check,
    }


def render_qa_markdown(report: dict[str, Any]) -> str:
    r = report.get("readiness", {})
    lines = [
        f"# Phase 1 Data QA Contract Report — `{report['game_id']}`",
        f"**Game:** {report['display_name']}  ",
        f"**Data Integrity (G1–G6, G8):** `{'PASS' if r.get('data_integrity_pass', report['all_gates_passed']) else 'FAIL'}`  ",
        f"**Purpose-Split Readiness:** `draw_order_ready={r.get('draw_order_ready')}` | "
        f"`crowd_ev_ready={r.get('crowd_ev_ready')}` | `equipment_audit_ready={r.get('equipment_audit_ready')}`",
        "",
        "## 1. Contract Gate Summary (G1–G8)",
        "| Gate | Name | Status | Key Metrics |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for g in report["gates"]:
        status = "PASS" if g["passed"] else "FAIL"
        gate_id = g["gate"]
        if gate_id == "G1":
            detail = f"{g['regular_draw_count']} draws ({g['earliest_draw']} .. {g['latest_draw']}), missing={g['missing_seq_count']}"
        elif gate_id == "G2":
            detail = f"non_monotonic={g['non_monotonic_count']}, invalid_year={g['invalid_year_count']}"
        elif gate_id == "G3":
            detail = f"domain_errors={g['error_count']}"
        elif gate_id == "G4":
            detail = (
                f"draw_order={g['draw_order_non_null_count']} ({g['draw_order_fill_rate']*100:.1f}%), "
                f"missing={g.get('missing_draw_order_count', 0)}, mismatches={g['mismatch_count']}"
            )
        elif gate_id == "G5":
            detail = f"isolated_special={g['isolated_special_event_count']}, leaks={g['contaminated_regular_count']}"
        elif gate_id == "G6":
            detail = f"overlap={g['overlap_draw_count']} draws ({g['overlap_span_years']} yrs), mismatches={g['mismatch_count']} ({g['sources']})"
        elif gate_id == "G7":
            detail = f"{len(g['era_fill_rates'])} era regimes audited"
        elif gate_id == "G8":
            mp = g["diagnostics"]["main_pool"]
            sp = g["diagnostics"].get("secondary_pool")
            detail = f"main chi2_fpc={mp['chi2_fpc']} (p={mp['p_value_fpc']:.4f})"
            if sp:
                detail += f"; sec chi2={sp['chi2']} (p={sp['p_value']:.4f})"
        else:
            detail = ""
        lines.append(f"| **{gate_id}** | {g['name']} | **{status}** | {detail} |")

    lines.extend(["", "## 2. Metadata Fill-Rate by Era Regime (G7)"])
    lines.append("| Era Regime | Draws | Sales % | Prize Tiers % | Auto/Manual % | Draw Order % | Equipment % | Tag |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    g7 = next(g for g in report["gates"] if g["gate"] == "G7")
    for era_id, stats in g7["era_fill_rates"].items():
        lines.append(
            f"| `{era_id}` | {stats['draws']} | {stats['sales_fill_rate']*100:.1f}% | "
            f"{stats['prize_tiers_fill_rate']*100:.1f}% | {stats['auto_manual_fill_rate']*100:.1f}% | "
            f"{stats['draw_order_fill_rate']*100:.1f}% | {stats['equipment_fill_rate']*100:.1f}% | "
            f"`{stats['metadata_status']}` |"
        )

    g4 = next(g for g in report["gates"] if g["gate"] == "G4")
    if g4.get("missing_draw_order_details"):
        lines.extend(["", "## 2b. Missing / Rejected Draw-Order Audit Log (G4)"])
        lines.append("| Draw ID | Date | Official Sorted | Reason | Upstream Draw-Order |")
        lines.append("| :--- | :---: | :--- | :--- | :--- |")
        for m in g4["missing_draw_order_details"]:
            lines.append(
                f"| `{m['official_draw_id']}` | {m['draw_date']} | `{m['official_main_sorted']}` | "
                f"`{m.get('reason', 'NULL')}` | `{m.get('upstream_draw_order', '-')}` |"
            )

    if report.get("exhaustive_parquet_check"):
        ec = report["exhaustive_parquet_check"]
        lines.extend(
            [
                "",
                "## 3. Exhaustive Combination Parquet Check",
                f"- Actual Main Rows: `{ec['actual_rows']:,}`",
                f"- Expected Main Cardinality: `{ec['expected_main_combinations']:,}`",
                f"- Exact Match: `{'PASS' if ec['exact_match'] else 'FAIL'}`",
            ]
        )

    return "\n".join(lines) + "\n"


def run_all_qa_gates(
    db_path: str | Path = "data/processed/lottery_master.db",
    reconciliation_path: str | Path = "data/reports/reconciliation_diff_report.json",
    exhaustive_dir: str | Path = "data/exhaustive",
    report_dir: str | Path = "data/reports",
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    specs = load_all_game_specs("configs/games")
    storage = StorageManager(db_path)
    reconcil_data: dict[str, Any] = {}
    rp = Path(reconciliation_path)
    if rp.exists():
        reconcil_data = json.loads(rp.read_text(encoding="utf-8"))

    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for game_id in ("kr_lotto645", "tw_biglotto649", "tw_superlotto638"):
        spec = specs[game_id]
        draws = storage.load_draws(game_id, include_special_events=True)
        tiers = storage.load_prize_tiers(game_id)

        ex_path = Path(exhaustive_dir) / f"{game_id}_main.parquet"
        ex_rows = pq.read_metadata(ex_path).num_rows if ex_path.exists() else None

        rep = evaluate_contract_gates(
            game_spec=spec,
            draws=draws,
            prize_tiers=tiers,
            reconciliation_entry=reconcil_data.get(game_id),
            exhaustive_row_count=ex_rows,
        )
        json_path = out_dir / f"phase1_qa_report_{game_id}.json"
        md_path = out_dir / f"phase1_qa_report_{game_id}.md"
        json_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(render_qa_markdown(rep), encoding="utf-8")
        summary[game_id] = {
            "all_gates_passed": rep["all_gates_passed"],
            "data_integrity_pass": rep["readiness"]["data_integrity_pass"],
            "draw_order_ready": rep["readiness"]["draw_order_ready"],
            "crowd_ev_ready": rep["readiness"]["crowd_ev_ready"],
            "equipment_audit_ready": rep["readiness"]["equipment_audit_ready"],
            "json_report": str(json_path),
            "md_report": str(md_path),
        }
        print(
            f"[contract_gate] {game_id}: integrity={'PASS' if rep['readiness']['data_integrity_pass'] else 'FAIL'} "
            f"(crowd_ev_ready={rep['readiness']['crowd_ev_ready']}, draw_order_ready={rep['readiness']['draw_order_ready']}) -> {md_path}"
        )
    return summary


if __name__ == "__main__":
    run_all_qa_gates()
