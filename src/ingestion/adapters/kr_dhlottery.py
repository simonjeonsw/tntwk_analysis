"""South Korea Lotto 6/45 Ingestion Adapter (Donghaeng Official Bulk JSON + LottoPlay Draw Order)."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.core.canonical_models import DrawRecord, PrizeTierRecord
from src.core.game_spec import GameSpec
from src.ingestion.base_adapter import (
    BaseIngestionAdapter,
    IngestionBundle,
    build_http_session,
    save_raw_snapshot,
)
from src.ingestion.reconciler import assign_era_regime, enrich_draw_order


KR_BULK_URL = "https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do"
LOTTOPLAY_URL = "https://www.lottoplay.co.kr/lottowin/number_list.php"

_THREAD_LOCAL = threading.local()
_UL_SEQ_RE = re.compile(
    r'<ul[^>]*class="[^"]*ft-draw-seq-list[^"]*"[^>]*>(.*?)</ul>', re.DOTALL | re.IGNORECASE
)
_CHIP_RE = re.compile(
    r'<li[^>]*class="[^"]*ft-seq-chip[^"]*"[^>]*>\s*([^<]+?)\s*</li>', re.IGNORECASE
)


def _get_thread_session():
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = build_http_session(retries=3, backoff_factor=0.3)
        _THREAD_LOCAL.session = sess
    return sess


def _fetch_single_lottoplay_order(
    draw_no: int,
) -> tuple[str, tuple[tuple[int, ...], int] | None, list[int] | None]:
    """Fetch ball drop order (+ optional rehearsal numbers) for one KR draw using fast regex."""
    session = _get_thread_session()
    try:
        resp = session.get(LOTTOPLAY_URL, params={"times": draw_no}, timeout=12)
        if not resp.ok:
            return (str(draw_no), None, None)
        html = resp.content.decode("utf-8", errors="replace")
        ul_blocks = _UL_SEQ_RE.findall(html)
        if not ul_blocks:
            return (str(draw_no), None, None)

        first_chips = [c.strip() for c in _CHIP_RE.findall(ul_blocks[0])]
        if len(first_chips) >= 7 and all(c.isdigit() for c in first_chips[:7]):
            nums = [int(c) for c in first_chips[:7]]
            order_tuple = (tuple(nums[:6]), nums[6])
        else:
            order_tuple = None

        rehearsal: list[int] | None = None
        if len(ul_blocks) >= 2:
            sec_chips = [c.strip() for c in _CHIP_RE.findall(ul_blocks[1])]
            if len(sec_chips) >= 7 and all(c.isdigit() for c in sec_chips[:7]):
                rehearsal = [int(c) for c in sec_chips[:7]]
        return (str(draw_no), order_tuple, rehearsal)
    except Exception:
        return (str(draw_no), None, None)


class KrDhlotteryAdapter(BaseIngestionAdapter):
    """Ingests complete KR Lotto 6/45 history (1..T) with 5 tiers, auto/manual, and draw order."""

    source_name = "KR_DHLOTTERY_OFFICIAL_JSON"

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        fetch_draw_order: bool = True,
        draw_order_workers: int = 10,
    ) -> None:
        super().__init__(raw_dir=raw_dir)
        self.fetch_draw_order = fetch_draw_order
        self.draw_order_workers = draw_order_workers

    def _load_or_fetch_draw_orders(
        self, game_id: str, draw_ids: list[int]
    ) -> tuple[dict[str, tuple[tuple[int, ...], int | None]], dict[str, tuple[int, ...]], str | None]:
        cache_path = self.raw_dir / game_id / "lottoplay_draw_order.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached: dict[str, Any] = {}
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                cached = {}

        missing_ids = [d for d in draw_ids if str(d) not in cached or cached[str(d)].get("order") is None]
        if missing_ids:
            print(
                f"[kr_dhlottery] Fetching KR ball drop order from lottoplay.co.kr "
                f"for {len(missing_ids)} draws ({self.draw_order_workers} workers)..."
            )
            t0 = time.time()
            done = 0
            with ThreadPoolExecutor(max_workers=self.draw_order_workers) as pool:
                futures = {pool.submit(_fetch_single_lottoplay_order, d): d for d in missing_ids}
                for fut in as_completed(futures):
                    d_str, order_res, rehearsal = fut.result()
                    if order_res is not None:
                        cached[d_str] = {
                            "order": list(order_res[0]),
                            "bonus": order_res[1],
                            "rehearsal": rehearsal,
                        }
                    else:
                        cached[d_str] = {"order": None, "bonus": None, "rehearsal": None}
                    done += 1
                    if done % 100 == 0 or done == len(missing_ids):
                        save_raw_snapshot(
                            cache_path,
                            json.dumps(cached, indent=2, sort_keys=True).encode("utf-8"),
                        )
                        print(
                            f"  [lottoplay] {done}/{len(missing_ids)} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
            raw_bytes = json.dumps(cached, indent=2, sort_keys=True).encode("utf-8")
            sha = save_raw_snapshot(cache_path, raw_bytes)
        else:
            sha = save_raw_snapshot(cache_path, cache_path.read_bytes())

        order_map: dict[str, tuple[tuple[int, ...], int | None]] = {}
        rehearsal_map: dict[str, tuple[int, ...]] = {}
        for k, v in cached.items():
            if isinstance(v, dict):
                if v.get("order"):
                    order_map[str(k)] = (tuple(int(x) for x in v["order"]), v.get("bonus"))
                if v.get("rehearsal"):
                    rehearsal_map[str(k)] = tuple(int(x) for x in v["rehearsal"])
        return order_map, rehearsal_map, sha

    def ingest(self, game_spec: GameSpec) -> IngestionBundle:
        resp = self.session.get(
            KR_BULK_URL,
            params={"srchLtEpsd": "all"},
            headers={"Referer": "https://www.dhlottery.co.kr/"},
            timeout=30,
        )
        resp.raise_for_status()
        snap_path = self.raw_dir / game_spec.game_id / "dhlottery_bulk_all.json"
        snap_sha = save_raw_snapshot(snap_path, resp.content)

        payload = resp.json()
        raw_list = payload.get("data", {}).get("list", [])
        if not raw_list:
            raise RuntimeError("Empty draw list returned from dhlottery bulk endpoint.")

        # Sort ascending by ltEpsd
        raw_list.sort(key=lambda r: int(r["ltEpsd"]))

        tier4_fixed_start = int(game_spec.metadata.get("tier4_fixed_50k_start_draw", 401))
        tier_meta_by_rank = {t.tier_rank: t for t in game_spec.prize_tiers}

        draws: list[DrawRecord] = []
        prize_tiers: list[PrizeTierRecord] = []
        consecutive_rollovers = 0

        for idx, row in enumerate(raw_list, start=1):
            lt_epsd = int(row["ltEpsd"])
            ymd = str(row["ltRflYmd"])
            draw_dt = datetime.strptime(ymd, "%Y%m%d").date()
            main_sorted = tuple(
                sorted(
                    [
                        int(row["tm1WnNo"]),
                        int(row["tm2WnNo"]),
                        int(row["tm3WnNo"]),
                        int(row["tm4WnNo"]),
                        int(row["tm5WnNo"]),
                        int(row["tm6WnNo"]),
                    ]
                )
            )
            bonus = int(row["bnsWnNo"])
            unit_price = game_spec.unit_price_for_draw(idx)
            total_sales = float(row["wholEpsdSumNtslAmt"]) if row.get("wholEpsdSumNtslAmt") else None
            ticket_est = (total_sales / unit_price) if total_sales is not None else None

            # Auto / Manual / Semi-Auto (verified mapping: winType1=auto, winType2=manual, winType3=semi_auto)
            wt1 = int(row.get("winType1") or 0)
            wt2 = int(row.get("winType2") or 0)
            wt3 = int(row.get("winType3") or 0)
            has_wt = (wt1 + wt2 + wt3) > 0
            rnk1_winners = int(row.get("rnk1WnNope") or 0)

            jackpot_pool = float(row["rnk1SumWnAmt"]) if row.get("rnk1SumWnAmt") else None
            if (jackpot_pool is None or jackpot_pool == 0.0) and rnk1_winners > 0 and row.get("rnk1WnAmt"):
                jackpot_pool = float(rnk1_winners) * float(row["rnk1WnAmt"])

            draws.append(
                DrawRecord(
                    game_id=game_spec.game_id,
                    draw_seq=idx,
                    official_draw_id=str(lt_epsd),
                    draw_date=draw_dt,
                    era_regime=assign_era_regime(draw_dt, game_spec),
                    main_nums_sorted=main_sorted,
                    main_nums_draw_order=None,
                    secondary_num=bonus,
                    is_special_event=False,
                    total_sales_local=total_sales,
                    ticket_unit_price=unit_price,
                    ticket_count_est=ticket_est,
                    rollover_count=consecutive_rollovers,
                    jackpot_pool_local=jackpot_pool,
                    auto_winners_t1=wt1 if has_wt else None,
                    semi_auto_winners_t1=wt3 if has_wt else None,
                    manual_winners_t1=wt2 if has_wt else None,
                    machine_id=None,
                    ball_set_id=None,
                    source_tier="TIER1_OFFICIAL_API",
                )
            )

            # Next draw rollover counter
            consecutive_rollovers = (consecutive_rollovers + 1) if rnk1_winners == 0 else 0

            # Normalized 5 prize tiers
            for rank in range(1, 6):
                tm = tier_meta_by_rank.get(rank)
                w_cnt = int(row.get(f"rnk{rank}WnNope") or 0)
                w_amt = float(row.get(f"rnk{rank}WnAmt") or 0.0)
                sum_amt = float(row.get(f"rnk{rank}SumWnAmt") or 0.0)
                if sum_amt == 0.0 and w_cnt > 0 and w_amt > 0.0:
                    sum_amt = w_cnt * w_amt
                # Empirically verified: Tier 4 was pari-mutuel for draws 1..400, fixed 50,000 KRW from draw 401
                if rank == 4:
                    is_fixed = lt_epsd >= tier4_fixed_start
                elif rank == 5:
                    is_fixed = True
                else:
                    is_fixed = False
                prize_tiers.append(
                    PrizeTierRecord(
                        game_id=game_spec.game_id,
                        draw_seq=idx,
                        tier_rank=rank,
                        tier_label=tm.tier_label if tm else f"{rank}등",
                        match_rule_code=tm.match_rule_code if tm else "",
                        winner_count=w_cnt,
                        prize_per_winner_local=w_amt,
                        total_tier_payout_local=sum_amt,
                        is_fixed_prize=is_fixed,
                    )
                )

        audits: list[dict[str, Any]] = [
            {
                "audit_id": f"{game_spec.game_id}_dhlottery_bulk",
                "game_id": game_spec.game_id,
                "source_name": self.source_name,
                "source_url": f"{KR_BULK_URL}?srchLtEpsd=all",
                "http_status": resp.status_code,
                "overlap_draw_count": len(draws),
                "overlap_mismatch_count": 0,
                "raw_snapshot_sha256": snap_sha,
                "notes": f"Ingested {len(draws)} draws and {len(prize_tiers)} prize tier rows.",
            }
        ]

        # Enrich with LottoPlay draw order + rehearsal draws (strictly validated against official main_nums_sorted)
        if self.fetch_draw_order and game_spec.capabilities.has_draw_order:
            order_map, rehearsal_map, lp_sha = self._load_or_fetch_draw_orders(
                game_spec.game_id, [int(d.official_draw_id) for d in draws]
            )
            draws, enrich_stats = enrich_draw_order(draws, order_map)
            rehearsal_attached = 0
            if rehearsal_map:
                enriched_reh: list[DrawRecord] = []
                for d in draws:
                    reh = rehearsal_map.get(str(d.official_draw_id))
                    if reh is not None:
                        rehearsal_attached += 1
                        enriched_reh.append(d.model_copy(update={"rehearsal_nums": reh}))
                    else:
                        enriched_reh.append(d)
                draws = enriched_reh
            enrich_stats["rehearsal_draws_attached"] = rehearsal_attached
            enrich_stats["missing_draw_order_ids"] = [
                d.official_draw_id for d in draws if d.main_nums_draw_order is None
            ]
            audits.append(
                {
                    "audit_id": f"{game_spec.game_id}_lottoplay_draw_order",
                    "game_id": game_spec.game_id,
                    "source_name": "KR_LOTTOPLAY_DRAW_ORDER",
                    "source_url": LOTTOPLAY_URL,
                    "http_status": 200,
                    "overlap_draw_count": enrich_stats["draw_order_matched"],
                    "overlap_mismatch_count": enrich_stats["draw_order_rejected_mismatch"],
                    "raw_snapshot_sha256": lp_sha,
                    "notes": json.dumps(enrich_stats, ensure_ascii=False),
                }
            )

        return IngestionBundle(
            game_id=game_spec.game_id,
            draws=draws,
            prize_tiers=prize_tiers,
            audit_entries=audits,
        )
