# 02_DATA_ENGINEERING_AND_CANONICAL_SCHEMA.md
**Document Role:** Complete Data Engineering Blueprint — Stage 0 Live Fact-Probe Protocol, 3-Game 20-Year Multi-Source Ingestion & Reconciliation, Canonical Relational/Parquet Schemas, Exhaustive Combination Feature Store (8.14M / 13.98M / 22.08M), and 8 Mandatory Data Quality Contract Gates.  
**Version:** v1.1 (Audited 2026-12-21)

---

## 1. STAGE 0: MANDATORY LIVE FACT-PROBE PROTOCOL (`INV-06`)

Before writing bulk ingestion parsers or finalizing `configs/games/*.yaml`, the execution agent MUST run `src/ingestion/probe_runner.py` to empirically verify all dynamic/historical facts and persist the ground-truth output to **`data/reports/verified_facts.json`**. Never assume undocumented fields or historical rules from memory.

### 1.1 South Korea Lotto 6/45 (`kr_lotto645`) Probe Checklist
1. **Active Official Endpoints:**
   - Probe `https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do?srchLtEpsd=all` (bulk JSON) and `selectPstLt645InfoNew.do` (confirm legacy `common.do?method=getLottoNumber` deprecation status).
   - Probe official HTML/JSON endpoints for **2nd–5th prize tier winner counts & payouts** (critical for Core 1 Popularity Deconvolution) and verify whether bulk JSON contains all 5 tiers or requires a secondary endpoint/table parser.
2. **Auto / Semi-Auto / Manual 1st-Prize Breakdown:**
   - Probe official winning-store / result detail endpoints to confirm exact availability, field names (`auto`, `semi_auto`, `manual`), and the **earliest draw number** from which auto/manual splits are publicly recorded.
3. **Drawing Equipment Metadata (Machine ID 1–3 & Ball Set ID 1–5):**
   - Probe official Donghaeng Lottery / MBC broadcast disclosure tables to determine whether `machine_id` and `ball_set_id` are machine-scrapeable, and record exact historical coverage (`start_draw..latest_draw`).
4. **Official Visual & Game Rules Verification:**
   - Confirm official ball color mappings (`1–10`: Yellow, `11–20`: Blue, `21–30`: Red, **`31–40`: Gray**, `41–45`: Green).
   - Confirm ticket unit price history (verify exact cutoff draw between KRW 2,000 and KRW 1,000 — commonly Draw 1–87 = KRW 2,000, Draw 88 onward = KRW 1,000 — **MUST be verified and stored as a draw-indexed pricing schedule** so ticket count estimation `S_t = total_sales / unit_price(t)` is historically accurate!).
   - Confirm statutory payout ratio (~50%), exact 4th/5th fixed prizes (50,000 / 5,000 KRW), and rollover cap rules.

### 1.2 Taiwan Big Lotto (`tw_biglotto649`) & Super Lotto (`tw_superlotto638`) Probe Checklist
1. **Exact Launch Dates, Official Draw IDs, Prize Rules & Price History:**
   - Empirically verify the exact first draw ID and Gregorian date for `tw_biglotto649` (e.g., `093001`, early Jan 2004 — `2004-01-05` vs `2004-01-03`) and `tw_superlotto638` (Jan 2008 — `2008-01-22`).
   - Verify exact prize-tier match rules (`頭獎` through `普獎`), fixed vs. pari-mutuel tier definitions, ticket unit prices (expected: Big Lotto TWD 50, Super Lotto TWD 100), statutory payout ratios (~55%), and confirm whether any rule/price changes occurred across Terms 2–5.
2. **Tier 1 Official API & Open Data Probes (2014–Present / Term 4–5):**
   - Probe `https://api.taiwanlottery.com/TLCAPIWeB/Lottery/Lotto649Result` and `SuperLotto638Result` — document exact query parameters (`month`, `endMonth`, `pageNum`, `pageSize`), response schema, draw-order field (`drawNumberSize` vs `drawNumberAppear`), total sales, jackpot rollover, and **all prize-tier winner counts**.
   - Probe `https://www.taiwanlottery.com/lotto/history/result_download` (annual official CSV zips) and `https://data.gov.tw/dataset/72921`.
3. **Tier 2 Legacy Historical Archive Probes (2004–2013 / Term 2–3):**
   - Probe historical archives that retain pre-2014 records AND draw-order sequences (`落球順序`):
     - `9800.com.tw` (`/649/drop.html`, `/lotto38/drop.html`)
     - `lotto.arclink.com.tw` (`/Lotto49List.html`, Super Lotto archive)
     - Fallback mirrors: `pilio.idv.tw`, `lotto-8.com`.
   - Record encoding (Big5/UTF-8), pagination, draw-order availability %, and prize-tier metadata availability per era.
4. **Special Promotional Event Isolation Rules:**
   - Identify exact identifiers/schemas for non-standard promotional draws (especially `春節大紅包` 9-number bonus events in `tw_biglotto649` and Dragon Boat/Mid-Autumn bonus promos) so they are isolated via `is_special_event = true` and NEVER contaminate regular 6+1 draws.

---

## 2. MULTI-SOURCE RECONCILIATION & NORMALIZATION ENGINE (`src/ingestion/reconciler.py`)

### 2.1 ROC-to-Gregorian Calendar Normalization (Taiwan)
- Taiwan draw IDs encode the Republic of China (ROC) year (e.g., `093001` -> ROC 93 -> `93 + 1911 = 2004`; `115114` -> ROC 115 -> `115 + 1911 = 2026`).
- All dates MUST be converted to strict ISO-8601 `YYYY-MM-DD` strings and validated against expected draw weekdays (KR: Saturday; TW Big Lotto: Tuesday/Friday + Lunar New Year daily specials; TW Super Lotto: Monday/Thursday).

### 2.2 Mandatory Overlap Reconciliation Protocol (Zero-Tolerance Diff)
When stitching Tier 2 legacy archives (`2004–2013`) with Tier 1 official sources (`2014–Present`):
1. Fetch a mandatory **minimum 2-year overlap window** (e.g., `2014-01-01` to `2016-12-31`, ~300+ draws per Taiwan game) from BOTH Tier 1 and Tier 2 sources.
2. Compare every overlapping draw on: `(official_draw_id, draw_date, main_nums_sorted, secondary_num, main_nums_draw_order [if present])`.
3. **Gate Rule:** Discrepancy count MUST equal **`0`**. If `diff > 0`, halt automatic stitching, emit `reconciliation_diff_report.json`, inspect parsing/timezone/special-event misalignment, resolve root cause, and re-verify before merging.
4. Priority precedence after verification: `Tier 1 (Official API/CSV)` ALWAYS overrides `Tier 2 (Legacy Archive)` on overlapping fields, while Tier 2 may enrich missing `draw_order` only if set-equality against Tier 1 `main_nums_sorted` is `100.0%`.

### 2.3 Ticket Count Normalization Schedule (`S_t`)
Because ticket sales (`total_sales_local`) depend on historical ticket unit prices:
$$S_t = \frac{\text{total\_sales\_local}_t}{\text{unit\_price}(\text{game\_id}, t)}$$
Store `unit_price_schedule` inside each `GameSpec` YAML so `ticket_count_est` ($S_t$) is exact across the entire 20+ year span.

---

## 3. CANONICAL DATABASE & STORAGE SCHEMA (`data/processed/lottery_master.db`)

Storage engine: **DuckDB** (preferred for native high-speed Parquet/SQL analytics) or **SQLite + Parquet mirror**, managed uniformly through `src/core/storage.py`.

### Table 1: `draws` (One Row per Draw Event)
| Column | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `game_id` | `VARCHAR` | PK part 1 (`kr_lotto645`, `tw_biglotto649`, `tw_superlotto638`) |
| `draw_seq` | `INTEGER` | PK part 2 — Strictly contiguous 1-based sequence for regular draws (`1..T`) |
| `official_draw_id` | `VARCHAR` | Native ID (e.g., `"1205"`, `"115000102"`, `"093001"`) |
| `draw_date` | `DATE` | Strict ISO-8601 `YYYY-MM-DD` |
| `era_regime` | `VARCHAR` | Verified operational era (e.g., `KR_Kookmin`, `KR_Nanum`, `KR_Donghaeng`, `TW_Term2..5`) |
| `main_nums_sorted` | `JSON / LIST<UTINYINT>` | Ascending sorted main numbers (length = `pick_count`) |
| `main_nums_draw_order` | `JSON / LIST<UTINYINT>` | Nullable — exact ball drop order `pos 1..k` (`落球順序`) |
| `secondary_num` | `UTINYINT` | Nullable — bonus ball (`kr_lotto645`, `tw_biglotto649`) or Zone-2 ball (`tw_superlotto638`) |
| `is_special_event` | `BOOLEAN` | `FALSE` for regular draws; `TRUE` for isolated promo events (excluded from `HistoricalView` by default) |
| `total_sales_local` | `DOUBLE` | Nullable — total draw sales in local currency |
| `ticket_unit_price` | `DOUBLE` | Price per game at draw `t` |
| `ticket_count_est` | `DOUBLE` | Derived `total_sales_local / ticket_unit_price` ($S_t$) |
| `rollover_count` | `INTEGER` | Nullable — consecutive jackpot carryovers entering draw `t` (`0` = fresh) |
| `jackpot_pool_local` | `DOUBLE` | Nullable — total 1st-tier prize pool |
| `auto_winners_t1` | `INTEGER` | Nullable — 1st-tier automatic ticket winners |
| `semi_auto_winners_t1` | `INTEGER` | Nullable — 1st-tier semi-auto ticket winners |
| `manual_winners_t1` | `INTEGER` | Nullable — 1st-tier manual ticket winners |
| `machine_id` | `VARCHAR` | Nullable — physical drawing machine ID (if publicly disclosed) |
| `ball_set_id` | `VARCHAR` | Nullable — physical ball set ID (if publicly disclosed) |
| `source_tier` | `VARCHAR` | Provenance (`TIER1_OFFICIAL_API`, `TIER1_OFFICIAL_CSV`, `TIER2_ARCHIVE_VERIFIED`) |
| `ingested_at` | `TIMESTAMP` | UTC ingestion timestamp |

### Table 2: `draw_numbers` (Long-Format Vectorized Table)
Indexed by `(game_id, zone_type, draw_seq, number)` for ultra-fast rolling window and panel regression queries:
- `game_id` (`VARCHAR`), `draw_seq` (`INTEGER`), `zone_type` (`'main' | 'secondary'`), `number` (`UTINYINT`), `draw_position` (`UTINYINT`, nullable `1..k` when draw order exists), `sorted_rank` (`UTINYINT`, `1..k`).

### Table 3: `draw_prize_tiers` (Normalized Multi-Tier Winners & Payouts — Core 1 Goldmine)
Decouples prize tier structures across Korea (5 tiers) and Taiwan (8–10 tiers) with zero hardcoded tier columns:
- `game_id` (`VARCHAR`), `draw_seq` (`INTEGER`), `tier_rank` (`UTINYINT`, `1` = Jackpot, `2` = 2nd, ..., `5` = KR 5th, ..., `N` = lowest tier), `tier_label` (`VARCHAR`, e.g., `"1등"`, `"5등"`, `"頭獎"`, `"普獎"`), `match_rule_code` (`VARCHAR`, e.g., `"6+0"`, `"5+1"`, `"3+0"`, `"Z1:1+Z2:1"`), `winner_count` (`BIGINT`), `prize_per_winner_local` (`DOUBLE`), `total_tier_payout_local` (`DOUBLE`), `is_fixed_prize` (`BOOLEAN`).

### Table 4: `ingestion_audit` & `verified_facts_log`
Stores immutable provenance logs: source URLs, HTTP status, overlap draw count, overlap mismatch count (`0` required), SHA-256 checksums of raw snapshots, and timestamped links to `verified_facts.json`.

---

## 4. EXHAUSTIVE COMBINATION FEATURE STORE (`data/exhaustive/`)

Instead of relying on noisy Monte Carlo approximations to estimate filter pass-through rates or search candidate spaces, precompute the **entire mathematical combination universe** per game into columnar ZSTD-compressed Parquet files (`src/ingestion/exhaustive_builder.py`).

### 4.1 Exact Space Cardinalities & Smart Factored Storage (`ADR-002`)
| Game ID | Main Pool Universe | Secondary Pool | Full Combination Space | Parquet Storage Strategy | Est. Disk Size (ZSTD) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `kr_lotto645` | $\binom{45}{6} = 8,145,060$ | Bonus (draw-time only) | $8,145,060$ | Single partitioned Parquet (`8.14M` rows) | ~180–280 MB |
| `tw_biglotto649` | $\binom{49}{6} = 13,983,816$ | Special (draw-time only) | $13,983,816$ | Single partitioned Parquet (`13.98M` rows) | ~300–450 MB |
| `tw_superlotto638` | $\binom{38}{6} = 2,760,681$ | Independent `1..8` | $22,085,448$ | **Factored:** Main Parquet (`2.76M` rows) $\times$ Zone-2 Table (`8` rows) | ~65–100 MB (8× savings, exact 22.08M math!) |

*Note on Factored Storage for `tw_superlotto638`:* Because Zone 1 (`1..38`) and Zone 2 (`1..8`) are statistically and structurally independent, storing the `2,760,681` Zone-1 combinations with full static features and scoring the `8` Zone-2 values separately preserves **100% exactness** across all `22,085,448` tickets while cutting RAM, build time, and disk footprint by `8x`.

### 4.2 Precomputed Static Combination Feature Columns (Chunked Builder, 500k–1M rows/chunk)
All features below are strictly **draw-independent (static)** properties of a $k$-number combination $c = (n_1 < n_2 < \dots < n_k)$:
- **Core Keys:** `combo_id` (`uint32`), `bitmask_u64` (`uint64` — exact representation for any $N \le 64$, ADR-004!), `n1..n6` (`uint8` each)
- **Arithmetic & Parity:** `num_sum` (`uint16`), `odd_count` (`uint8`), `low_count` (`uint8`, relative to `GameSpec` midpoint), `ac_value` (`uint8` = distinct pairwise positive diffs $-(k-1)$), `prime_count` (`uint8`), `mult3_count` (`uint8`), `mult5_count` (`uint8`), `mult7_count` (`uint8`)
- **Delta & Progression Structure:** `d1..d5` (`uint8`, adjacent gaps $n_{i+1}-n_i$), `max_consec_run` (`uint8`, longest $d=1$ run), `consec_pair_count` (`uint8`), `max_ap_len_d2` (`uint8`, catches `3,5,7` etc.), `max_ap_len_any_d` (`uint8`, max arithmetic progression length across $d \in [1..10]$), `ap_step_of_max` (`uint8`)
- **Digit & Section Structure:** `same_last_digit_max` (`uint8`), `last_digit_sum` (`uint8`), `unique_last_digits` (`uint8`), `empty_decade_count` (`uint8`), `max_decade_count` (`uint8`), `digit_root_sum` (`uint8`, 合數 sum)
- **Information-Theoretic Complexity:** `section_shannon_entropy` (`float32`), `delta_shannon_entropy` (`float32`), `lz_complexity_norm` (`float32`)
- **Official Slip 2D Geometry (from `GameSpec.visual_and_spatial.official_slip_grids`):** `slip_empty_rows` (`uint8`), `slip_empty_cols` (`uint8`), `slip_max_in_row` (`uint8`), `slip_max_in_col` (`uint8`), `slip_max_collinear` (`uint8`, straight/diagonal line count), `centroid_x` (`float32`), `centroid_y` (`float32`), `convex_hull_area` (`float32`), `mst_length` (`float32`), `perimeter_count` (`uint8`)
- **Cultural Crowd Priors (from `GameSpec.cultural_crowd_priors`):** `birthday_count_1_31` (`uint8`), `month_count_1_12` (`uint8`), `lucky_count` (`uint8`), `unlucky_count` (`uint8`), `is_symmetric_slip` (`bool`)

### 4.3 Analytical Payoff of the Exhaustive Table
1. **Zero-Approximation Theoretical Proportions:** Any structural filter (e.g., `AC >= 7 AND max_consec_run <= 2 AND max_ap_len_d2 < 3`) instantly reports its **exact theoretical fraction** of the universe in `< 0.2s` via DuckDB/Polars scan.
2. **Exact Importance Sampling:** Core 1 Anti-Crowd EV and Core 2 Hybrid generators score the full universe (or filtered subset) in vectorized batches and sample strictly proportional to target probability weights without greedy Top-N clustering bias.

---

## 5. THE 8 MANDATORY DATA QUALITY CONTRACT GATES (`src/qa/contract_gate.py`)

Every ingestion or incremental weekly update MUST pass all 8 gates and output `data/reports/phase1_qa_report_{game_id}.md` & `.json`.

| Gate # | Gate Name | Automated Pass Criterion | Failure Action |
| :--- | :--- | :--- | :--- |
| **G1** | **Sequence Completeness** | `draw_seq` strictly contiguous `1..T` with zero missing regular draws; all known historical spans matched against `verified_facts.json` | HALT & list missing `official_draw_id` ranges |
| **G2** | **Temporal Monotonicity** | `draw_date[t] > draw_date[t-1]` strictly for all regular draws; zero invalid ROC conversions (`year < 2002` or `year > current_year`) | HALT & emit offending rows |
| **G3** | **Pool & Domain Bounds** | `len(main) == pick_count`, all main numbers unique & within `[min_num, max_num]`; if `same_pool_bonus`, `secondary not in main`; if `independent_pool`, `secondary in [sec_min, sec_max]` | HALT immediately (P0 schema breach) |
| **G4** | **Draw-Order Set Equality** | For every row where `main_nums_draw_order IS NOT NULL`, `sorted(main_nums_draw_order) == main_nums_sorted` (`100.0%` exact match) | HALT & flag corrupted archive row |
| **G5** | **Special Event Isolation** | Zero promotional multi-ball draws (`len != pick_count` or promo ID pattern) marked `is_special_event = FALSE` | HALT & tighten isolation rule |
| **G6** | **Cross-Source Overlap Proof** | For multi-source stitched games (`tw_biglotto649`, `tw_superlotto638`), overlap window $\ge 2$ years verified with `mismatch_count == 0` | HALT & emit `reconciliation_diff_report.json` |
| **G7** | **Metadata Fill-Rate Audit** | Logs exact fill-rate (%) per `era_regime` for `total_sales_local`, `draw_prize_tiers (1..5+)`, `auto/manual_winners_t1`, `machine_id`, `ball_set_id`; tags incomplete eras `DEGRADED_METADATA` | WARN & auto-exclude incomplete eras from Crowd-EV training |
| **G8** | **Uniformity Sanity Smoke Test** | Runs basic global Chi-Square on `main` & `secondary` pools to catch catastrophic column-shift or off-by-one parsing bugs (e.g., `p < 1e-9` or `count(0) > 0`) | HALT if `p < 1e-9` or domain anomaly |
