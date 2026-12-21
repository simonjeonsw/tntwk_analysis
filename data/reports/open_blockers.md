# Open Blockers & Escalation Log (Stage 0 — 2026-12-21)

Per `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md` §4.3 (2-Attempt Escalation Rule) and `INV-06`, all unreachable/blocked endpoints encountered during Stage 0 live probes are documented honestly below without workarounds or fabricated data.

## 1. Taiwan Tier-1 Official API & Government OpenData Geo-Block / Timeout

| Endpoint | HTTP Status / Error | Observed Payload | Impact |
| :--- | :--- | :--- | :--- |
| `https://api.taiwanlottery.com/TLCAPIWeB/Lottery/Lotto649Result` | `HTTP 403` (2 attempts) | `FORBIDDEN` | Blocks direct automated fetch of TW Big Lotto Tier-1 draw order (`drawNumberAppear`), total sales, and 1st–8th tier winner counts. |
| `https://api.taiwanlottery.com/TLCAPIWeB/Lottery/SuperLotto638Result` | `HTTP 403` (2 attempts) | `FORBIDDEN` | Blocks direct automated fetch of TW Super Lotto Tier-1 draw order (`drawNumberAppear`), total sales, and 1st–10th tier winner counts. |
| `https://www.taiwanlottery.com/lotto/history/result_download` | `HTTP 403` | `FORBIDDEN` | Blocks automated download of annual official CSV ZIP archives. |
| `https://gaze.nta.gov.tw/dntmb/OpenData/csvDw?ntaCode=D423F` (referenced by `data.gov.tw` dataset `72921`) | `ConnectTimeout` (20s) | N/A | Blocks Ministry of Finance / NTA Open Data annual CSV index download from current network. |
| `https://www.9800.com.tw/649/drop.html` & `/lotto38/drop.html` (HTTPS) | `ReadTimeout` / `ConnectTimeout` (15s) | N/A | HTTPS port timed out; **HTTP (`http://www.9800.com.tw/lotto649/drop.html` & `POST http://www.9800.com.tw/drop.asp`) works cleanly (`200 OK`) and returns the full 2004–2026 draw-order history!** |
| `https://lotto.auzo.tw/biglotto/list.php` & `/superlotto/list.php` | `HTTP 403` (Cloudflare anti-bot) | `Just a moment...` | Anti-bot gated; skipped per policy. |

### Reachable Taiwan Alternatives Verified in Stage 0
- **`http://www.9800.com.tw/drop.asp`** (`HTTP 200`, UTF-8): Complete 20+ year **exact draw order (`落球序`)** + sorted numbers + ROC period ID + date (`2,509` Big Lotto draws `093001..115115`; `1,974` Super Lotto draws `097001..115102`), unlocking **`has_draw_order: true`** for both Taiwan games!
- **`www.lotto-8.com`** (`HTTP 200`, UTF-8): Complete regular draw history from launch (`2004-01-05` Big Lotto 6/49, `2008-01-24` Super Lotto 6/38) through `2026-12-18` / `2026-12-21` for cross-verification (`G6`).
- **`www.pilio.idv.tw`** (`HTTP 200`, Big5/UTF-8): Independent archive (`listbbk.asp`) enabling **zero-tolerance cross-verification (`G6`)**, with CNY special draws cleanly separated.
- **`lotto.arclink.com.tw`** (`HTTP 200`, Big5): Official ROC period IDs (`115115`, etc.) for recent draws.

### Resolution Options for Architect / User Decision Before Stage 1
1. **Option A (Full TW Tier-1 Unlock):** User downloads annual official Taiwan Lottery CSV ZIPs (via Taiwan IP / VPN from `taiwanlottery.com/lotto/history/result_download`) and places them into `data/raw/tw_official_zips/`. Stage 1 adapter will then ingest **exact draw order (`落球順序`), total sales, and multi-tier winner counts**, enabling `has_draw_order: true` and `has_multi_tier_winners: true` for both TW games.
2. **Option B (Proceed Immediately with Verified Tier-2 Cross-Verified History):** Ingest full 20+ year TW winning numbers + Zone-2 balls via `lotto-8.com` + `pilio.idv.tw` (verified `overlap_mismatch == 0`). Capability flags remain honestly `false` (`INV-09`), so KR runs 100% full-stack (including 5-tier Deconvolution & 3-class Auto/Manual Crowd-EV) while TW runs full Null Lab, RNG Audit, TW Zone-2 High-Power Audit, and all non-draw-order Core 2 plugins cleanly (`SKIPPED_CAPABILITY` on draw-order/multi-tier plugins until Tier-1 CSVs are added).

## 2. Korea Drawing Equipment Metadata (`machine_id`, `ball_set_id`)
- Official Donghaeng Lottery bulk API (`selectPstLt645Info.do?srchLtEpsd=all`) returns **100% of draws (1..1255), all 5 prize tiers, total sales, and 3-class Auto/Manual/Semi-Auto (`winType1..3`)**, but does **NOT** expose `machine_id` or `ball_set_id`.
- `has_equipment_metadata` is therefore set to `false` in `configs/games/kr_lotto645.yaml` until an external verified CSV (e.g. MBC broadcast equipment log) is provided.
