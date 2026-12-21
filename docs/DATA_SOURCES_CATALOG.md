# DATA_SOURCES_CATALOG.md — Verified Empirical Data Sources Reference
**Purpose:** Canonical reference for all live-probed data sources across `kr_lotto645`, `tw_biglotto649`, and `tw_superlotto638`, including exact URLs, HTTP methods/parameters, encodings, extracted fields, and caveats. Future AI sessions should consult this catalog alongside `data/reports/verified_facts.json` and `data/reports/open_blockers.md`.

---

## 1. South Korea Lotto 6/45 (`kr_lotto645`)

### 1.1 Primary Official Bulk JSON (Donghaeng Lottery)
- **URL:** `https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do?srchLtEpsd=all`
- **Method / Format:** `GET` -> JSON (`UTF-8`, ~760 KB for 1,255 draws)
- **Coverage:** Draw `1` (`2002-12-07`) through latest (`1255`, `2026-12-19`) — `0` missing draws.
- **Fields Extracted:**
  - `ltEpsd`: Draw number (`1..T`)
  - `ltRflYmd`: Draw date (`YYYYMMDD`)
  - `tm1WnNo..tm6WnNo`, `bnsWnNo`: Sorted main numbers & bonus number
  - `rnk1WnNope..rnk5WnNope`, `rnk1WnAmt..rnk5WnAmt`, `rnk1SumWnAmt..rnk5SumWnAmt`: All 5 prize tiers (winners & payouts)
  - `wholEpsdSumNtslAmt`: Total sales (KRW); `rlvtEpsdSumNtslAmt`: Total prize pool (50% from Draw 88+)
  - `winType1` (`auto`), `winType2` (`manual`), `winType3` (`semi_auto`): 1st-tier winner split (from Draw 262+; 100% sum match against `rnk1WnNope`)
- **Deprecated Official Endpoints (Do Not Use):** `common.do?method=getLottoNumber`, `gameResult.do?method=byWin`, `selectPstLt645InfoNew.do?srchLtEpsd=all` (returns `fail.common.msg`).

### 1.2 Korea Draw Order & Rehearsal Draw Enrichment (LottoPlay)
- **URL:** `https://www.lottoplay.co.kr/lottowin/number_list.php?times={draw_no}`
- **Method / Format:** `GET` -> HTML (`UTF-8`, `ul.ft-draw-seq-list` -> `li.ft-seq-chip`)
- **Coverage:** Probed `times=1, 500, 1000, 1254, 1255` -> `HTTP 200` across entire history (`1..1255`).
- **Fields Extracted:**
  1. **First `ul.ft-draw-seq-list` (`공나온순서 / 추첨볼 배출순`):** Exact 7-ball drop order (`[pos1..pos6, bonus]`). Verified 100% set-equality on sampled draws `1, 500, 1000, 1254, 1255`.
  2. **Second `ul.ft-draw-seq-list` (`모의추첨번호 / 사전 리허설 추첨`):** Pre-broadcast rehearsal numbers (available on recent draws; earlier draws such as `1, 500` show `?`).
- **Ingestion Policy:** Enrich `main_nums_draw_order` strictly after verifying `sorted(pos1..pos6) == main_nums_sorted` (`G4`) and `pos7 == secondary_num` against the official Donghaeng JSON.

---

## 2. Taiwan Big Lotto 6/49 (`tw_biglotto649`) & Super Lotto 6/38 (`tw_superlotto638`)

### 2.1 Primary Full-History Draw-Order Archive (9800.com.tw / 樂透堂)
- **Endpoints (MUST use `http://`, NOT `https://`):**
  - Big Lotto page: `http://www.9800.com.tw/lotto649/drop.html`
  - Super Lotto page: `http://www.9800.com.tw/lotto38/drop.html`
  - **Bulk Query Endpoint:** `POST http://www.9800.com.tw/drop.asp` (`UTF-8`)
    - Big Lotto params: `{"p1": "093001", "p2": "115115", "l": "0", "type": "1"}` -> returns **2,509 draws** (`093001` / `2004-01-05` .. `115115` / `2026-12-18`) in a single response!
    - Super Lotto params: `{"p1": "097001", "p2": "115102", "l": "0", "type": "2"}` -> returns **1,974 draws** (`097001` / `2008-01-24` .. `115102` / `2026-12-21`) in a single response!
- **Fields Extracted:** `期次` (ROC Period ID), `開獎日期` (ISO Date), `週幾` (Weekday), **`落球序` (Exact 6-ball Draw Order + Special/Zone-2)**, `順序排序` (Sorted Main + Special/Zone-2).
- **Other Sub-pages on `9800.com.tw`:**
  - `trend.html`, `spiral.html`, `omission.html`, `drag.html`, `77.html`, `tail.html`, `space.html`, `sum.html`, etc. are derived analytics computed from draw numbers (recomputed natively & leak-free in Core 2).
  - `/lotto649/bbs_statistics.html` (`Big5`): Live forum user vote counts for the upcoming draw (not historical; optional future Crowd-EV signal).

### 2.2 Independent Cross-Verification Archives (`G6` Zero-Tolerance Diff)
1. **`www.lotto-8.com`** (`HTTP 200`, `UTF-8`):
   - Big Lotto: `https://www.lotto-8.com/listltobig.asp?indexpage={p}&orderby=old` (launch `2004/01/05` onward)
   - Super Lotto: `https://www.lotto-8.com/listlto.asp?indexpage={p}&orderby=old` (launch `2008/01/24` onward)
2. **`www.pilio.idv.tw`** (`HTTP 200`, `Big5`/`UTF-8`):
   - Big Lotto: `https://www.pilio.idv.tw/ltobig/listbbk.asp` (sequential count `2,509`)
   - Super Lotto: `https://www.pilio.idv.tw/lto/listbbk.asp` (sequential count `1,973+`)
   - Special CNY Promo isolation reference: `https://www.pilio.idv.tw/ltobig/listspecial_2018new.asp`
3. **`lotto.arclink.com.tw`** (`HTTP 200`, `Big5`):
   - Recent 20-draw ROC Period IDs (`Lotto49List.html`, `Lotto388List.html`).

### 2.3 Blocked / Unreachable Taiwan Tier-1 Sources (See `data/reports/open_blockers.md`)
- `api.taiwanlottery.com/TLCAPIWeB/Lottery/*` -> `HTTP 403 FORBIDDEN` (geo-block)
- `taiwanlottery.com/lotto/history/result_download` -> `HTTP 403 FORBIDDEN`
- `gaze.nta.gov.tw/dntmb/OpenData/csvDw?ntaCode=D423F` (`data.gov.tw` dataset `72921`) -> `ConnectTimeout`
- **Impact:** Taiwan `total_sales_local` and `draw_prize_tiers` (`has_multi_tier_winners`) remain `false` until official Tier-1 CSV ZIPs are manually supplied to `data/raw/tw_official_zips/`.
