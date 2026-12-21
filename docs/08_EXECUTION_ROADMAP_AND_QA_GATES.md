# 08_EXECUTION_ROADMAP_AND_QA_GATES.md
**Document Role:** End-to-End Execution Roadmap (Stage 0 through Stage 5), Strict Exit Criteria & QA Gates, Automated Contract Test Specifications, Performance & Memory Budgets, Anti-Detour Debugging Protocol, and Cross-Document Module Reconciliation.  
**Version:** v1.1 (Audited 2026-12-21 — Standalone living docs live in `docs/ADR_LOG.md` & `docs/PROJECT_STATE.yaml`)

---

## 0. CROSS-DOCUMENT MODULE RECONCILIATION (SSOT ALIGNMENT)

Where detailed specification docs (`03`–`07`) introduced fine-grained helper modules beyond initial high-level summaries, these canonical paths govern implementation:
- `src/truth_core/null_lab/power_validator.py` — Signal-Injection Power Test & `MDE_80%` calculator (`docs/03` §1.2).
- `src/strategies/calibration.py` — Score normalization (`minmax | rank_percentile | sigmoid_zscore`) & Brent-solved Bernoulli probability calibrator $\sum p_t(n) = k$ (`docs/05` §0).
- `DeltaSystemScorer` (`delta_system_v1`) — Placed inside `src/strategies/plugins/structural_filters.py` (`docs/06` §2 Plugin E6).
- `src/strategies/plugins/registry_inventory.py` — Exports registered plugin catalog & capabilities into `docs/PROJECT_STATE.yaml`.
- `configs/holdout_vault.yaml` & `data/ledger/holdout_access_log.jsonl` — Strictly locked OOS holdout vault metadata & immutable access log (`docs/03` §1.3).

---

## 1. STAGE 0–5 MASTER EXECUTION ROADMAP (DEPENDENCY & PARALLELISM MAP)

Each stage ends with a **HARD STOP** requiring explicit artifact review by the Architect AI (or user) before advancing. Parameterization across all 3 games (`kr_lotto645`, `tw_biglotto649`, `tw_superlotto638`) is enforced from Day 1.

```text
[Stage 0: Repo Kernel + Live Fact Probes (KR + TW)]
                     │
                     ▼  (Gate 0: verified_facts.json + GameSpecs validated)
[Stage 1: Multi-Source Ingestion + 8 QA Gates + Exhaustive Parquet]
   ├── Track 1A: KR Lotto 6/45 Full History (1st-5th Tiers, Auto/Manual, Equip)
   ├── Track 1B: TW Big Lotto 6/49 (Tier 1 + Tier 2 Overlap=0 + Draw Order)
   ├── Track 1C: TW Super Lotto 6/38 (Tier 1 + Tier 2 + Zone 2 + Draw Order)
   └── Track 1D: Exhaustive Combination Parquet (8.14M / 13.98M / 2.76M×8)
         *(Execute Track 1A + 1D(KR) first for speed,
           then complete 1B/1C/1D(TW) before Gate 1 sign-off)*
                     │
                     ▼  (Gate 1: All 8 Data QA Gates PASS across all 3 games)
[Stage 2: Core 1 — Truth Core (Null Lab, RNG Audit, Crowd-EV)]
   ├── Track 2A: Null Lab (Placebo, Power/MDE, FDR, Log-Loss, BF, tau2, Noise Tables)
   ├── Track 2B: RNG Audit (NIST, e-process, SPRT, CUSUM, Pettitt, Lag1-5, Equip, TW Z2/Order)
   └── Track 2C: Crowd-EV (Poisson/NB2, 4th/5th Deconv, 3-Class Auto/Manual, Split EV)
                     │
                     ▼  (Gate 2: Power Verified + Placebo=0 Lift + Deconv r>0.70 Check)
[Stage 3: Core 2 — All Analytical Plugins (Groups A–G) & Custom Drop-In SDK]
   ├── Track 3A: Part 1 Plugins (Lifecycle, Hazard, Record-Proximity, Calendar, K-Order Twist)
   ├── Track 3B: Part 2 Plugins (Spatial, Overlay/Potential, Graph, TW Suite, Bonus, Tech, Macro)
   └── Track 3C: Filters (AP (d,k), Entropy/LZ, Starvation) + Panel Gatekeeper + Orthogonality
                     │
                     ▼  (Gate 3: Zero Look-Ahead Mutation Tests 100% PASS on ALL Plugins)
[Stage 4: Generator, Wheeling, Commit Ledger, 5 Modes & Parallel Arena]
   ├── Track 4A: Mixture Sampler (Gumbel-Top-K) + Diversity + Covering Wheel L(v,k,t|m)
   ├── Track 4B: SHA-256 Commit-Reveal Ledger + 9-Section Explainability Reports
   └── Track 4C: Modes A–E + Counterfactual 4-Bot ROI + Locked Holdout Vault Guard
                     │
                     ▼  (Gate 4: End-to-End Dry Run + Full Arena Benchmark + First Real Commit)
[Stage 5: Continuous Operations, Interactive Dashboard & Iterative Research Loop]
   └── Weekly Watchdog + Automated Commit/Reveal + Optional Web UI + Web-Research RFC Plugins
```

### Stage-by-Stage Mandatory Exit Criteria

| Stage | Key Deliverables | Hard Exit Criteria (PASS Conditions) |
| :--- | :--- | :--- |
| **Stage 0** | Repo scaffold, `src/core/*`, `configs/games/*.yaml`, `probe_runner.py`, `data/reports/verified_facts.json` | 1) All 3 `GameSpec` YAMLs pass Pydantic validation (exact `total_combinations` verified). 2) Every API endpoint, launch date, unit price schedule, color code (`KR 31-40 = gray`), prize-tier match rule, auto/manual availability, equipment metadata availability, and TW Tier 1/2 archive accessibility empirically recorded in `verified_facts.json` — zero guessed facts. |
| **Stage 1** | `lottery_master.db`, per-game Parquets, `data/exhaustive/*.parquet`, `phase1_qa_report_{game}.md`, `reconciliation_diff_report.json` | 1) Gates `G1–G8` PASS for **all 3 games** (`TW` overlap window $\ge 2$ yrs with **0 discrepancies**). 2) `tw_biglotto649` promo events (`春節大紅包`) 100% isolated (`is_special_event = true`). 3) Exact Exhaustive Parquet row counts match math (`8,145,060` / `13,983,816` / `2,760,681`). 4) Metadata fill-rate table logged per `era_regime`. |
| **Stage 2** | `src/truth_core/*`, `stage2_truth_and_crowd_report_{game}.md` | 1) Placebo uniform dummy strategies yield $p_{\text{placebo}}$ uniform and $\Delta\text{Bits} \approx 0$. 2) Power Test detects injected `+15%` single-ball & TW Zone-2 bias; exact `MDE_80%` emitted. 3) Deconvolution Tier-4 vs Tier-5 $\hat{\gamma}_n$ correlation reported (+ causal draw-date sign verified). 4) Watchdog emits `GREEN/AMBER/RED` table + TW Zone-2 & Draw-Order p-values. |
| **Stage 3** | `src/strategies/*` (Groups A–G + `calibration.py` + `custom/_template_plugin.py`), `panel_gatekeeper.py`, `orthogonality_audit.py`, `stage3_plugin_benchmark.md` | 1) **100% Zero Look-Ahead Mutation PASS** on every registered plugin. 2) **3-Game Parity PASS:** Capability-gated plugins emit `SKIPPED_CAPABILITY` cleanly elsewhere. 3) `RecursiveMetaRankScorer` emits full `L3->L2->L1->n` trace, Level-1 Slot Chi2/Perm test, and Kendall's $\tau$ decay. 4) AP filter catches `(d=2, k=3)` (`3,5,7`) & `(d=1, k=4)` (`11,12,13,14`). 5) Spearman Matrix + VIF + PCA `r_eff` computed. |
| **Stage 4** | `src/generator/*`, `src/modes/mode_a..e.py`, `cli.py`, `configs/experiments/*.yaml`, `stage4_arena_report.md`, sample Explainability Reports | 1) Mixture Importance Sampler matches target moments and emits $N_{\text{eff}}$. 2) Covering Wheel certificate proves `100%` coverage when $B \ge L(v,k,t)$ and labels `VARIANCE_SHAPING_ONLY`. 3) SHA-256 Commit Ledger verifies from `GENESIS` and rejects tampered payloads. 4) 4-Bot Counterfactual ROI + Placebo Arena complete across all 3 games. 5) `holdout_vault_opened` remains `false` until authorized. |
| **Stage 5** | Weekly scheduler script, optional Streamlit/FastAPI UI, ongoing RFC plugins | Automated weekly incremental ingest -> QA G1–G8 -> Watchdog -> Reveal previous Commit -> New Commit runs cleanly with reproducible seeds. |

---

## 2. MANDATORY AUTOMATED TEST SUITE (`tests/`)

Every code merge or plugin addition MUST pass `pytest -q` with zero skipped invariant tests:

1. **`tests/test_invariants_zero_lookahead.py` (`INV-02`):** Evaluate EVERY registered plugin, `PanelGatekeeper`, `PopularityDeconvolution`, `RecordProximityAnalyzer`, and `RecursiveMetaRankScorer` at `t = 450`. Mutate ALL data for `draw_seq >= t`. Assert bit-identical equality (`atol=1e-12`) across `raw_scores`, `prob_vector`, `normalized_scores`, and `diagnostics`; assert direct slice access to `draw_seq >= t` raises `PermissionError` or `IndexError`.
2. **`tests/test_game_spec_parity.py` (`INV-01`, `INV-05`, `INV-09`):** Runs `(3 games × ALL registered plugins × 5 modes)` over synthetic 400-draw fixtures. Verifies TW638 allows `secondary_num` equal to a main number; `kr_lotto645` emits `SKIPPED_CAPABILITY` for `tw_draw_order_v1` and `tw_zone2_engine_v1`; `tw_superlotto638` emits `SKIPPED_CAPABILITY` for `bonus_spillover_v1`; temporary dummy plugin dropped into `src/strategies/custom/` auto-discovers via YAML without touching core files.
3. **`tests/test_null_lab_power.py` (`INV-03`, `INV-07`):** Deterministic seed replay equality; across 50 uniform placebo histories, mean $\Delta\text{Bits} \le 0$ and FDR false-positive rate controlled; injecting `+20%` KR ball spike or `+25%` TW638 Zone-2 spike reliably triggers `RED` e-process / Chi-Square detection.
4. **`tests/test_crowd_ev_math.py`:** `(1 - exp(-lam))/lam` matches 1M-trial Poisson Monte Carlo within `1e-3` (converging to `1.0` as `lam -> 0`); synthetic deconvolution recovery achieves `r(gamma_hat, gamma*) > 0.90`; 3-class Bayes manual-share estimator recovers known `m_manual = 0.35` accurately; Gumbel-Top-K matches Efraimidis-Spirakis exact full ordering.
5. **`tests/test_plugins_unit.py`:** Hand-verified toy assertions:
   - `generalized_ap_filter`: catches `[3,5,7,12,20,31]` (`d=2,k=3`), `[11,12,13,14,29,41]` (`d=1,k=4`), `[5,10,15,20,31,42]` (`d=5,k=4`), passes `[2,8,15,24,33,44]`.
   - `RecursiveMetaRankScorer`: exact hand-computed `L1 -> L2 -> L3 -> n` trace on `N=6, k=2` toy set under `average_bucket` & `recency_break`, confirming zero number-magnitude bias on ties.
   - `RecordProximityAnalyzer`: verifies episode-level first-entry deduplication & right-censoring exclusion.
   - `CalendarResonanceScorer`: verifies day `31` exposure counts ONLY 31-day months.
   - `BanLuGridRuleMiner`: verifies 1-based modular wrap boundary at `1` and `N`.
   - `CoveringWheel`: verifies exact `100%` coverage certificate on `L(7,4,3)=11`.
   - `CommitLedger`: passes clean chain and fails immediately when 1 digit or timestamp is tampered.

---

## 3. PERFORMANCE, MEMORY & COMPUTE BUDGETS

| Operation | Hardware Target (16GB RAM, 8 Cores) | Mandatory Optimization Strategy |
| :--- | :--- | :--- |
| **Exhaustive Parquet Build (KR 8.14M / TW649 13.98M / TW638 2.76M)** | `< 5 min` KR, `< 10 min` TW649, `< 2 min` TW638 | `500k–1M` row vectorized NumPy/Polars chunks; ZSTD level 3; NEVER materialize 14M Python tuples in RAM. |
| **Full-Universe Scoring & Gumbel-Top-K** | `< 8 sec` KR, `< 15 sec` TW649 per draw | Stream Parquet batches via DuckDB/PyArrow; `float32`; peak RAM `< 2.5 GB`. |
| **Single Plugin Walk-Forward (1,250–2,300 draws)** | `< 10 sec` per plugin | Precompute binary draw matrix `Y ∈ {0,1}^{T×N}` & prefix sums in `FeatureCache`; **`uint64` bitmasks**. |
| **Recursive Meta-Rank (`K=3`, 5 windows)** | `< 30 sec` per full history | Vectorized NumPy `argsort` / `bincount`. |
| **Null Lab Placebo Suite (`B=50` dev / `B=200` audit)** | `< 5 min` (`B=50`, 8 cores) | Embarrassingly parallel across `ProcessPoolExecutor` using read-only shared matrices. |
| **BanLu / Apriori Triplet Mining** | `< 60 sec` bounded | Explicit `max_lag` / `max_rules_scored` caps + `uint64` bitmask pruning. |

*Engineering Gold Nugget:* Since `max(45, 49, 38) <= 64`, **every main-pool lottery combination fits inside a SINGLE `uint64` integer bitmask**. Intersection (`popcount(a & b)`), historical match exclusion, carryover, neighbor shifts (`(mask << 1) | (mask >> 1)`), and wheel coverage execute **50–200× faster** than Python sets!

---

## 4. ANTI-DETOUR DEBUGGING & CHANGE-CONTROL PROTOCOL

1. **Never Patch Around Invariants:** Do NOT disable `HistoricalView`, hardcode `45`, loosen `G1–G8`, set `random_seed=None`, or silence exceptions with bare `try/except: pass`.
2. **Isolate & Reproduce First:** Write a minimal failing pytest case capturing the exact draw ID, game ID, or edge case before modifying source code.
3. **2-Attempt Escalation Rule:** If an external endpoint or archive blocks scraping or returns inconsistent schemas after 2 clean probe strategies (headers/encoding/official CSV fallback), **STOP** guessing, document exact HTTP status/sample payload in `data/reports/open_blockers.md`, and escalate to the Architect AI.
4. **Update Living Docs on Every Contract Change:** Append an ADR to `docs/ADR_LOG.md` AND update `docs/PROJECT_STATE.yaml`.

*(Standalone living files are included at `docs/ADR_LOG.md` and `docs/PROJECT_STATE.yaml`.)*
