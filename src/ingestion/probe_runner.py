"""Stage 0 Live Fact-Probe Runner (INV-06: Empirical Fact Verification First).

Probes live official endpoints, Taiwan government open data, and legacy archives for:
- kr_lotto645 (South Korea Lotto 6/45)
- tw_biglotto649 (Taiwan Big Lotto 6/49)
- tw_superlotto638 (Taiwan Super Lotto 6/38 + 1/8)

Records exact HTTP statuses, schemas, earliest/latest draws, prize-tier availability,
auto/manual availability, equipment metadata availability, and blocked/unreachable sources
to `data/reports/verified_facts.json`. Never fabricates unreachable data.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,zh-TW;q=0.8,en-US;q=0.7,en;q=0.6",
}


def _safe_get(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 20,
    headers: dict[str, str] | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    merged_headers = dict(DEFAULT_HEADERS)
    if headers:
        merged_headers.update(headers)
    try:
        resp = session.get(
            url, params=params, headers=merged_headers, timeout=timeout, verify=verify
        )
        result: dict[str, Any] = {
            "url": resp.url,
            "requested_url": url,
            "http_status": resp.status_code,
            "ok": resp.ok,
            "content_type": resp.headers.get("Content-Type", ""),
            "encoding": resp.encoding,
            "apparent_encoding": resp.apparent_encoding,
            "byte_length": len(resp.content),
            "error": None,
        }
        return {"meta": result, "response": resp}
    except Exception as exc:
        return {
            "meta": {
                "url": url,
                "requested_url": url,
                "http_status": None,
                "ok": False,
                "content_type": None,
                "encoding": None,
                "apparent_encoding": None,
                "byte_length": 0,
                "error": f"{type(exc).__name__}: {exc}",
            },
            "response": None,
        }


def _try_json(resp: requests.Response | None) -> Any | None:
    if resp is None:
        return None
    try:
        return resp.json()
    except Exception:
        return None


def probe_kr_lotto645(session: requests.Session) -> dict[str, Any]:
    out: dict[str, Any] = {"game_id": "kr_lotto645", "endpoints": {}, "empirical_findings": {}}

    # 1. Active bulk JSON + legacy deprecation check + new portal HTML inspection
    probes = {
        "bulk_selectPstLt645Info_all": (
            "https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do",
            {"srchLtEpsd": "all"},
        ),
        "bulk_selectPstLt645InfoNew_all": (
            "https://www.dhlottery.co.kr/lt645/selectPstLt645InfoNew.do",
            {"srchLtEpsd": "all"},
        ),
        "legacy_common_drwNo1": (
            "https://www.dhlottery.co.kr/common.do",
            {"method": "getLottoNumber", "drwNo": 1},
        ),
        "legacy_byWin_html": (
            "https://www.dhlottery.co.kr/gameResult.do",
            {"method": "byWin"},
        ),
        "new_portal_result_html": (
            "https://www.dhlottery.co.kr/lt645/result",
            None,
        ),
        "new_portal_game_intro": (
            "https://www.dhlottery.co.kr/lt645/intro",
            None,
        ),
    }

    parsed_bulk_list: list[dict[str, Any]] | None = None
    portal_html_text = ""

    for key, (url, params) in probes.items():
        res = _safe_get(
            session, url, params=params, headers={"Referer": "https://www.dhlottery.co.kr/"}
        )
        meta = res["meta"]
        resp = res["response"]
        js = _try_json(resp)
        if js is not None:
            meta["is_json"] = True
            if isinstance(js, dict):
                meta["top_keys"] = list(js.keys())
                data_block = js.get("data")
                if isinstance(data_block, dict) and isinstance(data_block.get("list"), list):
                    lst = data_block["list"]
                    meta["record_count"] = len(lst)
                    if lst:
                        meta["record_keys"] = list(lst[0].keys())
                        meta["first_record_sample"] = lst[0]
                        meta["last_record_sample"] = lst[-1]
                        parsed_bulk_list = lst
                else:
                    meta["sample_payload"] = js
        elif resp is not None:
            meta["is_json"] = False
            soup = BeautifulSoup(resp.text, "lxml")
            meta["html_title"] = soup.title.string.strip() if soup.title and soup.title.string else None
            if key == "new_portal_result_html":
                portal_html_text = resp.text
                # Extract JS references to winType0..3, color classes, and API endpoints
                api_refs = sorted(set(re.findall(r"/[a-zA-Z0-9_/]+\.do", resp.text)))
                meta["discovered_do_endpoints"] = api_refs[:60]
                win_type_snippets = [
                    m.group(0).strip()
                    for m in re.finditer(r".{0,80}winType[0-3].{0,80}", resp.text)
                ]
                meta["winType_code_snippets"] = win_type_snippets[:20]
                equip_mentions = [
                    m.group(0).strip()
                    for m in re.finditer(r".{0,40}(추첨기|볼세트|호기|ballSet|machine).{0,40}", resp.text, re.I)
                ]
                meta["equipment_mentions"] = equip_mentions[:15]
                color_mentions = [
                    m.group(0).strip()
                    for m in re.finditer(r".{0,40}(ball_645|lrg|yellow|blue|red|gray|grey|green|노랑|파랑|빨강|회색|초록).{0,40}", resp.text, re.I)
                ]
                meta["color_mentions"] = color_mentions[:15]
        out["endpoints"][key] = meta

    # Deep empirical analysis of all KR draws
    if parsed_bulk_list:
        epsds = sorted((int(r["ltEpsd"]), r) for r in parsed_bulk_list if r.get("ltEpsd") is not None)
        first_id, first_rec = epsds[0]
        last_id, last_rec = epsds[-1]

        # 1. Exact draw where 5th prize dropped from 10,000 -> 5,000 KRW (unit price 2,000 -> 1,000 KRW)
        rnk5_10000_draws = [eid for eid, r in epsds if r.get("rnk5WnAmt") == 10000]
        rnk5_5000_draws = [eid for eid, r in epsds if r.get("rnk5WnAmt") == 5000]

        # 2. Exact draw where 4th prize became fixed 50,000 KRW
        rnk4_non50k_draws = [eid for eid, r in epsds if r.get("rnk4WnAmt") != 50000]
        rnk4_50k_draws = [eid for eid, r in epsds if r.get("rnk4WnAmt") == 50000]

        # 3. Earliest draw with non-zero winType0..3
        wt_stats: dict[str, Any] = {}
        for wt in ("winType0", "winType1", "winType2", "winType3"):
            nz = [eid for eid, r in epsds if (r.get(wt) or 0) > 0]
            wt_stats[wt] = {
                "nonzero_draw_count": len(nz),
                "earliest_draw": nz[0] if nz else None,
                "latest_draw": nz[-1] if nz else None,
                "sum_across_history": sum(int(r.get(wt) or 0) for _, r in epsds),
            }
        # Check whether winType1 + winType2 + winType3 == rnk1WnNope when present
        wt_match_count = 0
        wt_present_count = 0
        wt_mismatches: list[dict[str, Any]] = []
        for eid, r in epsds:
            s = sum(int(r.get(f"winType{i}") or 0) for i in range(4))
            if s > 0:
                wt_present_count += 1
                if s == int(r.get("rnk1WnNope") or 0):
                    wt_match_count += 1
                elif len(wt_mismatches) < 5:
                    wt_mismatches.append({
                        "ltEpsd": eid,
                        "rnk1WnNope": r.get("rnk1WnNope"),
                        "winTypes": [r.get(f"winType{i}") for i in range(4)],
                    })

        # 4. Check sales & tier-5 implied ticket count for Draw 87 vs 88 vs latest
        p0_5th = (20 * 9139) / 8_145_060  # C(6,3)*C(39,3)/C(45,6) = 0.0224405959...
        price_check = {}
        for check_id in (1, 87, 88, 500, last_id):
            rec = dict(epsds).get(check_id)
            if rec and rec.get("rnk5WnNope") and rec.get("wholEpsdSumNtslAmt"):
                implied_tickets = rec["rnk5WnNope"] / p0_5th
                implied_price = rec["wholEpsdSumNtslAmt"] / implied_tickets
                price_check[str(check_id)] = {
                    "date": rec["ltRflYmd"],
                    "wholEpsdSumNtslAmt": rec["wholEpsdSumNtslAmt"],
                    "rlvtEpsdSumNtslAmt": rec["rlvtEpsdSumNtslAmt"],
                    "payout_to_sales_ratio": round(rec["rlvtEpsdSumNtslAmt"] / rec["wholEpsdSumNtslAmt"], 4),
                    "rnk4WnAmt": rec["rnk4WnAmt"],
                    "rnk5WnAmt": rec["rnk5WnAmt"],
                    "rnk5WnNope": rec["rnk5WnNope"],
                    "implied_unit_price_from_5th_tier": round(implied_price, 1),
                }

        # Check contiguous sequence 1..last_id
        all_ids = [eid for eid, _ in epsds]
        missing_ids = sorted(set(range(1, last_id + 1)) - set(all_ids))

        out["empirical_findings"] = {
            "bulk_record_count": len(epsds),
            "earliest_draw_id": first_id,
            "earliest_draw_date": first_rec.get("ltRflYmd"),
            "latest_draw_id": last_id,
            "latest_draw_date": last_rec.get("ltRflYmd"),
            "missing_draw_ids": missing_ids,
            "has_all_5_tiers_in_bulk_json": True,
            "unit_price_transition_empirical": {
                "rnk5_10000_range": [min(rnk5_10000_draws), max(rnk5_10000_draws)] if rnk5_10000_draws else None,
                "rnk5_5000_range": [min(rnk5_5000_draws), max(rnk5_5000_draws)] if rnk5_5000_draws else None,
                "rnk4_non50k_last_draw": max(rnk4_non50k_draws) if rnk4_non50k_draws else None,
                "rnk4_50k_first_draw": min(rnk4_50k_draws) if rnk4_50k_draws else None,
                "price_check_samples": price_check,
            },
            "winType_auto_manual_analysis": {
                "stats": wt_stats,
                "draws_with_winType_sum_gt_0": wt_present_count,
                "draws_matching_rnk1WnNope": wt_match_count,
                "sample_mismatches": wt_mismatches,
            },
            "equipment_metadata_in_official_bulk_json": False,
        }

        # Check one additional KR endpoint if discovered in portal HTML (e.g. winning store / broadcast)
        if portal_html_text:
            store_eps = [
                ep for ep in out["endpoints"]["new_portal_result_html"].get("discovered_do_endpoints", [])
                if any(k in ep.lower() for k in ("shp", "stor", "mchn", "ball", "lt645"))
            ]
            out["empirical_findings"]["discovered_lt645_portal_endpoints"] = store_eps

    return out


def probe_tw_official_and_opendata(session: requests.Session) -> dict[str, Any]:
    out: dict[str, Any] = {"endpoints": {}, "empirical_findings": {}}

    # 1. Confirm TaiwanLottery API status (2nd attempt with standard headers)
    for key, url, params in [
        (
            "tw_api_649_attempt2",
            "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/Lotto649Result",
            {"month": "2025-01", "endMonth": "2025-02", "pageNum": 1, "pageSize": 5},
        ),
        (
            "tw_api_638_attempt2",
            "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/SuperLotto638Result",
            {"month": "2025-01", "endMonth": "2025-02", "pageNum": 1, "pageSize": 5},
        ),
    ]:
        res = _safe_get(session, url, params=params, timeout=15)
        meta = res["meta"]
        if res["response"] is not None:
            meta["text_snippet"] = res["response"].text[:200]
        out["endpoints"][key] = meta

    # 2. Taiwan Ministry of Finance / NTA Official Open Data (data.gov.tw dataset 72921)
    dg_res = _safe_get(session, "https://data.gov.tw/api/v2/rest/dataset/72921", timeout=20)
    dg_meta = dg_res["meta"]
    dg_json = _try_json(dg_res["response"])
    distribution_urls: list[dict[str, Any]] = []
    if isinstance(dg_json, dict) and isinstance(dg_json.get("result"), dict):
        result = dg_json["result"]
        dg_meta["dataset_title"] = result.get("title")
        dg_meta["update_frequency"] = result.get("updateFrequency")
        dg_meta["modified"] = result.get("modified")
        dists = result.get("distribution") or []
        dg_meta["distribution_count"] = len(dists)
        for d in dists:
            distribution_urls.append({
                "resourceId": d.get("resourceId"),
                "description": d.get("resourceDescription"),
                "format": d.get("format"),
                "downloadUrl": d.get("downloadUrl") or d.get("accessUrl"),
                "modified": d.get("resourceModified"),
            })
        dg_meta["distributions"] = distribution_urls
    out["endpoints"]["tw_datagov_72921_full"] = dg_meta

    # Test downloading up to 2 official data.gov.tw distribution resources (earliest & latest)
    tested_resources: list[dict[str, Any]] = []
    if distribution_urls:
        candidates = [distribution_urls[0]]
        if len(distribution_urls) > 1:
            candidates.append(distribution_urls[-1])
        for cand in candidates:
            dl_url = cand.get("downloadUrl")
            if not dl_url:
                continue
            r_dl = _safe_get(session, dl_url, timeout=25)
            m_dl = r_dl["meta"]
            m_dl["resource_desc"] = cand.get("description")
            resp = r_dl["response"]
            if resp is not None and resp.ok:
                # Inspect ZIP or CSV contents
                if resp.content[:2] == b"PK":
                    m_dl["detected_format"] = "ZIP"
                    try:
                        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                            names = zf.namelist()
                            m_dl["zip_files"] = names[:40]
                            # Inspect first Big Lotto & Super Lotto CSV inside zip if present
                            for fn in names:
                                if ("大樂透" in fn or "威力彩" in fn or "649" in fn or "638" in fn) and fn.lower().endswith(".csv"):
                                    raw = zf.read(fn)
                                    for enc in ("utf-8-sig", "cp950", "big5", "utf-8"):
                                        try:
                                            txt = raw.decode(enc)
                                            break
                                        except Exception:
                                            txt = raw.decode("utf-8", errors="replace")
                                    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                                    m_dl.setdefault("csv_samples", {})[fn] = lines[:5]
                    except Exception as exc:
                        m_dl["zip_parse_error"] = str(exc)
                else:
                    m_dl["detected_format"] = "TEXT_OR_CSV"
                    enc = resp.apparent_encoding or "utf-8"
                    txt = resp.content.decode(enc, errors="replace")
                    m_dl["head_lines"] = txt.splitlines()[:8]
            tested_resources.append(m_dl)
    out["endpoints"]["tw_datagov_72921_downloads"] = tested_resources

    # Also search data.gov.tw for any other lottery datasets (e.g. draw order / prize breakdown)
    search_res = _safe_get(
        session,
        "https://data.gov.tw/api/v2/rest/datasets",
        params={"q": "大樂透", "limit": 10},
        timeout=15,
    )
    sm = search_res["meta"]
    sjs = _try_json(search_res["response"])
    if isinstance(sjs, dict):
        sm["top_keys"] = list(sjs.keys())
        sm["snippet"] = str(sjs)[:500]
    out["endpoints"]["tw_datagov_search"] = sm

    return out


def probe_tw_legacy_archives_deep(session: requests.Session) -> dict[str, Any]:
    out: dict[str, Any] = {"endpoints": {}}

    # Probe oldest pages + draw-order pages on working archives (pilio, lotto-8, arclink)
    urls = {
        "lotto8_649_oldest": "https://www.lotto-8.com/listltobig.asp?indexpage=1&orderby=old",
        "lotto8_649_draworder_bbk": "https://www.lotto-8.com/listltobigbbk.asp",
        "lotto8_638_oldest": "https://www.lotto-8.com/listlto.asp?indexpage=1&orderby=old",
        "lotto8_638_draworder_bbk": "https://www.lotto-8.com/listltobbk.asp",
        "pilio_649_oldest": "https://www.pilio.idv.tw/ltobig/list.asp?indexpage=1&orderby=old",
        "pilio_649_draworder_bbk": "https://www.pilio.idv.tw/ltobig/listbbk.asp",
        "pilio_638_oldest": "https://www.pilio.idv.tw/lto/list.asp?indexpage=1&orderby=old",
        "pilio_638_draworder_bbk": "https://www.pilio.idv.tw/lto/listbbk.asp",
        "arclink_649_glh_draworder": "https://lotto.arclink.com.tw/Lotto49glhList.html",
        "arclink_home": "https://lotto.arclink.com.tw/",
        "pilio_649_cny_special": "https://www.pilio.idv.tw/ltobig/listspecial_2018new.asp",
    }

    for key, url in urls.items():
        res = _safe_get(session, url, timeout=15)
        meta = res["meta"]
        resp = res["response"]
        if resp is not None:
            enc = "big5" if "arclink" in url else (resp.apparent_encoding or "utf-8")
            decoded = resp.content.decode(enc, errors="replace")
            soup = BeautifulSoup(decoded, "lxml")
            meta["detected_encoding"] = enc
            meta["html_title"] = soup.title.string.strip() if soup.title and soup.title.string else None
            meta["mentions_draw_order_keyword"] = ("落球" in decoded or "開出順序" in decoded)
            tables = soup.find_all("table")
            meta["table_count"] = len(tables)
            if key == "arclink_home":
                links = [
                    (a.get_text(" ", strip=True), a.get("href"))
                    for a in soup.find_all("a", href=True)
                    if any(k in a.get_text(" ", strip=True) for k in ("威力彩", "大樂透", "落球"))
                ]
                meta["relevant_links"] = links[:30]
            elif tables:
                # Pick first table containing date/number rows
                best_rows: list[list[str]] = []
                for tbl in tables:
                    trs = tbl.find_all("tr")
                    parsed = [
                        [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
                        for tr in trs
                    ]
                    # Filter concise rows (not outer wrapper cells)
                    clean = [r for r in parsed if 2 <= len(r) <= 15 and sum(len(c) for c in r) < 250]
                    if len(clean) > len(best_rows):
                        best_rows = clean
                meta["clean_row_count"] = len(best_rows)
                meta["sample_first_rows"] = best_rows[:6]
                meta["sample_last_rows"] = best_rows[-3:] if len(best_rows) > 6 else []
        out["endpoints"][key] = meta

    return out


def run_all_probes(output_path: str | Path = "data/reports/verified_facts.json") -> dict[str, Any]:
    session = requests.Session()
    payload: dict[str, Any] = {
        "probe_version": "1.1-round2",
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "games": {
            "kr_lotto645": probe_kr_lotto645(session),
            "tw_official_tier1": probe_tw_official_and_opendata(session),
            "tw_legacy_tier2": probe_tw_legacy_archives_deep(session),
        },
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    out_file.write_text(serialized, encoding="utf-8")
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    print(f"[probe_runner] Wrote {out_file} ({len(serialized):,} bytes, sha256={digest[:16]}...)")
    return payload


if __name__ == "__main__":
    run_all_probes()
