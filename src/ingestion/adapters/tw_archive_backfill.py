"""Taiwan Archive Full-History + Draw-Order Ingestion & Cross-Source Reconciliation.

Primary full-history + draw-order source:
- POST http://www.9800.com.tw/drop.asp (returns entire 20+ yr history + exact `落球序`)

Independent cross-verification source (Gate G6 zero-tolerance overlap proof):
- https://www.lotto-8.com/listltobig.asp (Big Lotto 6/49)
- https://www.lotto-8.com/listlto.asp    (Super Lotto 6/38)
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec
from src.ingestion.base_adapter import (
    BaseIngestionAdapter,
    IngestionBundle,
    build_http_session,
    save_raw_snapshot,
)
from src.ingestion.reconciler import (
    CrossSourceRecord,
    assign_era_regime,
    reconcile_overlap,
)


DROP_ASP_URL = "http://www.9800.com.tw/drop.asp"

GAME_9800_CONFIG: dict[str, dict[str, str]] = {
    "tw_biglotto649": {
        "drop_page": "http://www.9800.com.tw/lotto649/drop.html",
        "type": "1",
        "start_period": "093001",
        "end_period": "116999",
        "lotto8_url": "https://www.lotto-8.com/listltobigbbk.asp",
        "lotto8_list_url": "https://www.lotto-8.com/listltobig.asp",
    },
    "tw_superlotto638": {
        "drop_page": "http://www.9800.com.tw/lotto38/drop.html",
        "type": "2",
        "start_period": "097001",
        "end_period": "116999",
        "lotto8_url": "https://www.lotto-8.com/listlto.asp",
        "lotto8_list_url": "https://www.lotto-8.com/listlto.asp",
    },
}


def _parse_ball_expr(expr: str) -> tuple[tuple[int, ...], int] | None:
    """Parse '33 12 06 09 39 13 + 21' into ((33,12,6,9,39,13), 21)."""
    if "+" not in expr:
        return None
    left, right = expr.split("+", 1)
    mains = [int(x) for x in re.findall(r"\d+", left)]
    secs = [int(x) for x in re.findall(r"\d+", right)]
    if len(mains) != 6 or len(secs) != 1:
        return None
    return (tuple(mains), secs[0])


def _fetch_lotto8_page(url: str, page: int) -> list[CrossSourceRecord]:
    session = build_http_session(retries=3, backoff_factor=0.3)
    try:
        r = session.get(url, params={"indexpage": page, "orderby": "new"}, timeout=15)
        if not r.ok:
            return []
        txt = r.content.decode("utf-8", errors="replace")
        soup = BeautifulSoup(txt, "lxml")
        out: list[CrossSourceRecord] = []
        for tr in soup.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            # Format: '2026 12/18 (五)' | '04 , 08 , 26 , 40 , 48 , 49' | '01'
            m_dt = re.search(r"(\d{4})\s+(\d{1,2})/(\d{1,2})", cells[0])
            if not m_dt:
                continue
            dt = date(int(m_dt.group(1)), int(m_dt.group(2)), int(m_dt.group(3)))
            mains = [int(x) for x in re.findall(r"\d+", cells[1])]
            secs = [int(x) for x in re.findall(r"\d+", cells[2])]
            if len(mains) == 6 and len(secs) == 1:
                out.append(
                    CrossSourceRecord(
                        draw_date=dt,
                        main_nums_sorted=tuple(sorted(mains)),
                        secondary_num=secs[0],
                    )
                )
        return out
    except Exception:
        return []
    finally:
        session.close()


class TwArchiveBackfillAdapter(BaseIngestionAdapter):
    """Ingests complete Taiwan 6/49 & 6/38 history + exact draw order with 2-source verification."""

    source_name = "TW_9800_DROP_ORDER_VERIFIED"

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        verify_pages: int = 20,
        verify_workers: int = 8,
    ) -> None:
        super().__init__(raw_dir=raw_dir)
        self.verify_pages = verify_pages  # ~20 pages * ~23 draws/page = ~460 draws (~4+ yrs overlap)
        self.verify_workers = verify_workers

    def _fetch_cross_verification_records(self, game_id: str) -> tuple[list[CrossSourceRecord], str]:
        cfg = GAME_9800_CONFIG[game_id]
        url = cfg["lotto8_url"]
        all_recs: list[CrossSourceRecord] = []
        with ThreadPoolExecutor(max_workers=self.verify_workers) as pool:
            futs = [pool.submit(_fetch_lotto8_page, url, p) for p in range(1, self.verify_pages + 1)]
            for fut in as_completed(futs):
                all_recs.extend(fut.result())

        # Deduplicate by date
        by_date = {r.draw_date: r for r in all_recs}
        ordered = [by_date[k] for k in sorted(by_date)]
        snap_payload = [
            {
                "draw_date": r.draw_date.isoformat(),
                "main": list(r.main_nums_sorted),
                "secondary": r.secondary_num,
            }
            for r in ordered
        ]
        snap_path = self.raw_dir / game_id / "lotto8_cross_verify.json"
        sha = save_raw_snapshot(snap_path, json.dumps(snap_payload, indent=2).encode("utf-8"))
        return ordered, sha

    def ingest(self, game_spec: GameSpec) -> IngestionBundle:
        if game_spec.game_id not in GAME_9800_CONFIG:
            raise ValueError(f"Unsupported TW game_id: {game_spec.game_id}")
        cfg = GAME_9800_CONFIG[game_spec.game_id]

        # 1. Fetch full history + exact draw order from 9800.com.tw/drop.asp
        resp = self.session.post(
            DROP_ASP_URL,
            data={
                "p1": cfg["start_period"],
                "p2": cfg["end_period"],
                "l": "0",
                "type": cfg["type"],
            },
            headers={"Referer": cfg["drop_page"]},
            timeout=45,
        )
        resp.raise_for_status()
        snap_path = self.raw_dir / game_spec.game_id / "9800_drop_all.html"
        snap_sha = save_raw_snapshot(snap_path, resp.content)

        soup = BeautifulSoup(resp.content.decode("utf-8", errors="replace"), "lxml")
        parsed_rows: list[dict[str, Any]] = []
        for tbl in soup.find_all("table"):
            trs = tbl.find_all("tr")
            if len(trs) < 20:
                continue
            for tr in trs[1:]:
                cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                if len(cells) < 5:
                    continue
                period = cells[0].strip()
                dt_str = cells[1].strip()
                drop_expr = cells[3].strip()
                sorted_expr = cells[4].strip()
                if not re.match(r"^\d{6,9}$", period) or not re.match(r"^\d{4}-\d{2}-\d{2}$", dt_str):
                    continue
                drop_parsed = _parse_ball_expr(drop_expr)
                sorted_parsed = _parse_ball_expr(sorted_expr)
                if drop_parsed is None or sorted_parsed is None:
                    continue
                drop_main, drop_sec = drop_parsed
                sort_main, sort_sec = sorted_parsed
                # Gate G4 inline sanity: draw order set must equal sorted main & same secondary
                if tuple(sorted(drop_main)) != tuple(sorted(sort_main)) or drop_sec != sort_sec:
                    raise ValueError(
                        f"9800.com.tw row integrity error on {game_spec.game_id} period {period}: "
                        f"drop={drop_parsed} vs sorted={sorted_parsed}"
                    )
                parsed_rows.append(
                    {
                        "period": period,
                        "draw_date": date.fromisoformat(dt_str),
                        "main_sorted": tuple(sorted(sort_main)),
                        "main_draw_order": drop_main,
                        "secondary": sort_sec,
                    }
                )
            if parsed_rows:
                break

        if not parsed_rows:
            raise RuntimeError(f"No rows parsed from 9800.com.tw/drop.asp for {game_spec.game_id}")

        # Deduplicate by draw_date / period and sort chronologically
        dedup: dict[date, dict[str, Any]] = {}
        for r in parsed_rows:
            dedup[r["draw_date"]] = r
        ordered_rows = [dedup[k] for k in sorted(dedup)]

        draws: list[DrawRecord] = []
        for idx, row in enumerate(ordered_rows, start=1):
            unit_price = game_spec.unit_price_for_draw(idx)
            draws.append(
                DrawRecord(
                    game_id=game_spec.game_id,
                    draw_seq=idx,
                    official_draw_id=row["period"],
                    draw_date=row["draw_date"],
                    era_regime=assign_era_regime(row["draw_date"], game_spec),
                    main_nums_sorted=row["main_sorted"],
                    main_nums_draw_order=row["main_draw_order"],
                    secondary_num=row["secondary"],
                    is_special_event=False,
                    total_sales_local=None,
                    ticket_unit_price=unit_price,
                    ticket_count_est=None,
                    rollover_count=None,
                    jackpot_pool_local=None,
                    auto_winners_t1=None,
                    semi_auto_winners_t1=None,
                    manual_winners_t1=None,
                    machine_id=None,
                    ball_set_id=None,
                    source_tier="TIER2_ARCHIVE_VERIFIED",
                )
            )

        # 2. Cross-verify against independent source (lotto-8.com) for Gate G6
        verify_recs, verify_sha = self._fetch_cross_verification_records(game_spec.game_id)
        reconcil_report = reconcile_overlap(
            game_id=game_spec.game_id,
            primary_records=draws,
            secondary_records=verify_recs,
            primary_source_name="9800.com.tw/drop.asp",
            secondary_source_name="lotto-8.com",
            min_overlap_draws=200,
        )

        audits = [
            {
                "audit_id": f"{game_spec.game_id}_9800_drop_all",
                "game_id": game_spec.game_id,
                "source_name": self.source_name,
                "source_url": DROP_ASP_URL,
                "http_status": resp.status_code,
                "overlap_draw_count": reconcil_report["overlap_draw_count"],
                "overlap_mismatch_count": reconcil_report["mismatch_count"],
                "raw_snapshot_sha256": snap_sha,
                "notes": (
                    f"Ingested {len(draws)} draws ({draws[0].draw_date}..{draws[-1].draw_date}) "
                    f"with 100% draw-order. Cross-verify sha={verify_sha[:12]}."
                ),
            }
        ]

        return IngestionBundle(
            game_id=game_spec.game_id,
            draws=draws,
            prize_tiers=[],
            audit_entries=audits,
            reconciliation_report=reconcil_report,
        )
