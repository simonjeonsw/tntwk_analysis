"""Taiwan Official Tier-1 API & Local Official CSV/ZIP Drop-In Loader (docs/02 §1.2)."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.core.canonical_models import DrawRecord
from src.core.game_spec import GameSpec
from src.ingestion.base_adapter import BaseIngestionAdapter, IngestionBundle
from src.ingestion.reconciler import assign_era_regime


TW_API_ENDPOINTS = {
    "tw_biglotto649": "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/Lotto649Result",
    "tw_superlotto638": "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/SuperLotto638Result",
}


class TwOfficialTier1Adapter(BaseIngestionAdapter):
    """Checks local `data/raw/tw_official_zips/` drop-in CSV/ZIPs (or live Tier-1 API if unblocked).

    When official Taiwan Lottery API is geo-blocked (HTTP 403) and no local official ZIPs are present,
    cleanly returns an empty bundle with audit status so Tier-2 verified archives take over without silent errors.
    """

    source_name = "TW_OFFICIAL_TIER1"

    def __init__(self, raw_dir: str | Path = "data/raw") -> None:
        super().__init__(raw_dir=raw_dir)
        self.zip_drop_dir = self.raw_dir / "tw_official_zips"

    def has_local_official_files(self) -> bool:
        if not self.zip_drop_dir.exists():
            return False
        return any(self.zip_drop_dir.glob("*.zip")) or any(self.zip_drop_dir.glob("*.csv"))

    def _parse_official_csv_rows(
        self, text: str, game_spec: GameSpec
    ) -> list[DrawRecord]:
        reader = csv.DictReader(io.StringIO(text))
        draws: list[DrawRecord] = []
        kw = "大樂透" if game_spec.game_id == "tw_biglotto649" else "威力彩"
        for row in reader:
            game_col = row.get("遊戲名稱") or row.get("獎別") or ""
            if game_col and kw not in game_col:
                continue
            period = (row.get("期別") or row.get("期次") or "").strip()
            dt_str = (row.get("開獎日期") or "").strip()
            if not period or not dt_str:
                continue
            # Parse YYYY/MM/DD or YYYY-MM-DD or ROC YYY/MM/DD
            parts = dt_str.replace("-", "/").split("/")
            if len(parts) != 3:
                continue
            yr = int(parts[0])
            if yr < 1911:
                yr += 1911
            draw_dt = date(yr, int(parts[1]), int(parts[2]))

            nums = []
            for i in range(1, 7):
                val = row.get(f"獎號{i}") or row.get(f"第一區獎號{i}")
                if val and val.strip().isdigit():
                    nums.append(int(val.strip()))
            sec_raw = row.get("特別號") or row.get("第二區") or row.get("第二區獎號")
            sec = int(sec_raw.strip()) if sec_raw and sec_raw.strip().isdigit() else None
            if len(nums) != 6 or sec is None:
                continue
            sales_raw = (row.get("銷售總額") or row.get("銷售金額") or "").replace(",", "").strip()
            sales = float(sales_raw) if sales_raw.replace(".", "", 1).isdigit() else None

            draws.append(
                DrawRecord(
                    game_id=game_spec.game_id,
                    draw_seq=len(draws) + 1,
                    official_draw_id=period,
                    draw_date=draw_dt,
                    era_regime=assign_era_regime(draw_dt, game_spec),
                    main_nums_sorted=tuple(sorted(nums)),
                    main_nums_draw_order=None,
                    secondary_num=sec,
                    is_special_event=False,
                    total_sales_local=sales,
                    ticket_unit_price=game_spec.unit_price_for_draw(1),
                    ticket_count_est=(
                        sales / game_spec.unit_price_for_draw(1) if sales else None
                    ),
                    source_tier="TIER1_OFFICIAL_CSV",
                )
            )
        return draws

    def ingest(self, game_spec: GameSpec) -> IngestionBundle:
        draws: list[DrawRecord] = []
        audits: list[dict[str, Any]] = []

        if self.has_local_official_files():
            for path in sorted(self.zip_drop_dir.glob("*")):
                if path.suffix.lower() == ".zip":
                    with zipfile.ZipFile(path) as zf:
                        for name in zf.namelist():
                            if name.lower().endswith(".csv"):
                                raw = zf.read(name)
                                txt = raw.decode("utf-8-sig", errors="replace")
                                draws.extend(self._parse_official_csv_rows(txt, game_spec))
                elif path.suffix.lower() == ".csv":
                    txt = path.read_bytes().decode("utf-8-sig", errors="replace")
                    draws.extend(self._parse_official_csv_rows(txt, game_spec))
            # Deduplicate & sort
            by_date = {d.draw_date: d for d in draws}
            ordered = [by_date[k] for k in sorted(by_date)]
            draws = [d.model_copy(update={"draw_seq": i}) for i, d in enumerate(ordered, start=1)]
            audits.append(
                {
                    "audit_id": f"{game_spec.game_id}_tw_local_official_csv",
                    "game_id": game_spec.game_id,
                    "source_name": "TW_OFFICIAL_LOCAL_CSV",
                    "source_url": str(self.zip_drop_dir),
                    "http_status": 200,
                    "overlap_draw_count": len(draws),
                    "overlap_mismatch_count": 0,
                    "raw_snapshot_sha256": None,
                    "notes": f"Loaded {len(draws)} draws from local official CSV/ZIP drop-in.",
                }
            )
            return IngestionBundle(game_id=game_spec.game_id, draws=draws, audit_entries=audits)

        # Otherwise record honest Tier-1 probe status (geo-blocked in Stage 0)
        url = TW_API_ENDPOINTS.get(game_spec.game_id, "")
        status_code = None
        note = "No local official ZIPs in data/raw/tw_official_zips/."
        if url:
            try:
                r = self.session.get(
                    url,
                    params={"month": "2025-01", "endMonth": "2025-01", "pageNum": 1, "pageSize": 1},
                    timeout=10,
                )
                status_code = r.status_code
                note += f" Live Tier-1 API returned HTTP {r.status_code}."
            except Exception as exc:
                note += f" Live Tier-1 API error: {exc}"
        audits.append(
            {
                "audit_id": f"{game_spec.game_id}_tw_official_tier1_check",
                "game_id": game_spec.game_id,
                "source_name": self.source_name,
                "source_url": url,
                "http_status": status_code,
                "overlap_draw_count": 0,
                "overlap_mismatch_count": 0,
                "raw_snapshot_sha256": None,
                "notes": note,
            }
        )
        return IngestionBundle(game_id=game_spec.game_id, draws=[], audit_entries=audits)
