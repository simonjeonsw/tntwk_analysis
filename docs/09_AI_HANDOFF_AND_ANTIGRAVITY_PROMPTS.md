# 09_AI_HANDOFF_AND_ANTIGRAVITY_PROMPTS.md
**Document Role:** Operational Execution Playbook containing: (1) Copy-Ready English Prompts for the Antigravity Coding Agent (Stages 0–4 + Weekly Stage 5 Operations), (2) Future-Session Architect / Auditor / Web-Researcher AI Onboarding Prompt, and (3) Pointer to Standalone RFC Template (`docs/rfcs/RFC-000_TEMPLATE.md`).  
**Version:** v1.1 (Audited & Fence-Fixed 2026-12-21)

---

## 1. ANTIGRAVITY AGENT COPY-READY EXECUTION PROMPTS (STAGE BY STAGE)

> **Usage Rule:** Feed **one stage prompt at a time** to Antigravity. Wait for it to stop and emit its QA report artifacts, hand that report to the Architect AI for review, and ONLY after Architect approval send the next stage prompt.

### 1.1 Stage 0 Prompt — Repo Kernel, `GameSpec`, Living Docs & Live Fact Probes

````markdown
# TASK: Execute STAGE 0 of LOTTO-ANALYTICS-OS (Kernel Scaffold + Live Fact Probes)

Before writing a single line of code, read and internalize these SSOT documents in `docs/`:
- `00_MASTER_INDEX_AND_GOVERNANCE.md` (especially Invariants INV-01 to INV-10)
- `01_SYSTEM_ARCHITECTURE_AND_MODES.md` (repo tree, GameSpec contract, 6 plugin interfaces)
- `02_DATA_ENGINEERING_AND_CANONICAL_SCHEMA.md` (Section 1: Live Fact-Probe Checklist)
- `08_EXECUTION_ROADMAP_AND_QA_GATES.md` (Stage 0 Exit Criteria)
- `ADR_LOG.md` & `PROJECT_STATE.yaml`

## Deliverables Required
1. Scaffold the complete directory tree specified in `docs/01` §3 (including empty package `__init__.py` files and `src/strategies/custom/_template_plugin.py`; preserve existing `docs/ADR_LOG.md`, `docs/PROJECT_STATE.yaml`, and `docs/rfcs/RFC-000_TEMPLATE.md`).
2. Implement `src/core/`: `game_spec.py`, `canonical_models.py`, `historical_view.py` (strictly read-only enforcing `draw_seq < cutoff`, raising `PermissionError` on future access), `registry.py`, `storage.py`, `parallel_runner.py`, and `rng_seed.py`.
3. Implement `src/ingestion/probe_runner.py` and run live HTTP/API probes for ALL 3 games (`kr_lotto645`, `tw_biglotto649`, `tw_superlotto638`) checking EVERY item in `docs/02` §1:
   - KR: active official JSON endpoints (vs deprecated `common.do`), 2nd–5th tier winner counts availability, auto/semi-auto/manual earliest draw, machine_id/ball_set_id scrapeability, official ball colors (`31-40` = Gray confirmation), prize payout rules, and ticket unit price history (2,000 vs 1,000 KRW cutoff draw).
   - TW: exact launch dates/draw IDs, prize-tier match rules (`頭獎`..`普獎`), unit prices, payout ratios, Tier 1 API (`api.taiwanlottery.com/TLCAPIWeB/Lottery/...`) params & schema including all prize tiers and draw order (`落球順序`), Tier 2 pre-2014 archives (`9800.com.tw`, `lotto.arclink.com.tw`, `pilio.idv.tw`, `lotto-8.com`) encoding/pagination/coverage, and promo event IDs (`春節大紅包`).
4. Persist verified ground truth to `data/reports/verified_facts.json` (mark any unreachable source explicitly with HTTP status/error — never fabricate).
5. Generate verified `configs/games/kr_lotto645.yaml`, `tw_biglotto649.yaml`, and `tw_superlotto638.yaml` matching `docs/01` §4. Verify `total_combinations` mathematically in loader tests.
6. Update `docs/PROJECT_STATE.yaml` and run `pytest` on Stage 0 kernel & GameSpec tests.

**HARD STOP after Stage 0.** Present `verified_facts.json` summary, any blocked endpoints, and pytest output to the Architect for Gate 0 review.
````

### 1.2 Stage 1 Prompt — 20-Year Multi-Source Ingestion, 8 QA Gates & Exhaustive Parquet

````markdown
# TASK: Execute STAGE 1 of LOTTO-ANALYTICS-OS (Ingestion, Reconciliation, G1–G8 QA & Exhaustive Tables)

Read `docs/02_DATA_ENGINEERING_AND_CANONICAL_SCHEMA.md`, `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md`, `data/reports/verified_facts.json`, and `docs/PROJECT_STATE.yaml`. Do NOT violate INV-01..INV-10.

## Deliverables Required (Execute Track 1A+KR Parquet first, then 1B+1C+TW Parquets)
1. Implement `src/ingestion/base_adapter.py`, `reconciler.py` (ROC+1911 ISO date converter + mandatory >=2-year Tier 1 vs Tier 2 overlap diff checker requiring `diff == 0`), and adapters:
   - `kr_dhlottery.py` (draws, 1st–5th prize tiers, unit_price_schedule, auto/semi-auto/manual, equipment metadata if verified available).
   - `tw_official_api.py` (Tier 1 Term 4–5 for `tw_biglotto649` & `tw_superlotto638`, all prize tiers, sales, draw order, `is_special_event` isolation).
   - `tw_archive_backfill.py` (Tier 2 pre-2014 Term 2–3 backfill + draw-order enrichment with 100% set-equality check).
2. Save immutable raw snapshots to `data/raw/`, build unified `data/processed/lottery_master.db` (`draws`, `draw_numbers`, `draw_prize_tiers`, `ingestion_audit`) and clean per-game Parquet mirrors.
3. Build `src/ingestion/exhaustive_builder.py` (chunked 500k–1M rows, ZSTD Parquet) generating exact full combination tables with `bitmask_u64` and all static features specified in `docs/02` §4.2:
   - `kr_lotto645`: `8,145,060` rows
   - `tw_biglotto649`: `13,983,816` rows
   - `tw_superlotto638`: Factored `2,760,681` Zone-1 rows + `8`-row Zone-2 table (exact `22,085,448` coverage; ADR-002).
4. Implement and run `src/qa/contract_gate.py` verifying Gates `G1–G8` across ALL 3 games, writing `data/reports/phase1_qa_report_{game_id}.md` & `.json`, plus `data/reports/reconciliation_diff_report.json`.
5. Update `docs/PROJECT_STATE.yaml`.

**HARD STOP after Stage 1.** Present complete G1–G8 pass/fail tables, exact draw ranges, metadata fill-rates by `era_regime`, overlap diff proof, and Exhaustive Parquet build stats/sizes to the Architect for Gate 1 review.
````

### 1.3 Stage 2 Prompt — Core 1: Null Lab, RNG Audit & Crowd-EV Engine

````markdown
# TASK: Execute STAGE 2 of LOTTO-ANALYTICS-OS (Core 1: Truth Core, RNG Audit & Crowd-EV Engine)

Read `docs/03_TRUTH_CORE_NULL_LAB_AND_RNG_AUDIT.md`, `docs/04_CROWD_EV_AND_DECONVOLUTION_MATH.md`, and `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md`. Preserve strict point-in-time safety (`INV-02`) and explicit `random_seed` (`INV-07`).

## Deliverables Required
1. **Null Lab (`src/truth_core/null_lab/`):**
   - `placebo_generator.py` (synthetic uniform histories matching exact `T` and real `draw_date[]`), `power_validator.py` (signal-injection `+1%..+25%` power curve & `MDE_80%`), `multiple_testing.py` (BH FDR, Bonferroni, purged/embargoed CV, Locked Holdout Vault guard writing `data/ledger/holdout_access_log.jsonl`), `scoring_rules.py` (Composite Bernoulli Log-Loss ΔBits, Brier, ECE), `bayesian_tests.py` (BF_10 Dirichlet-Multinomial + Empirical Bayes `tau^2` with `N/(N-1)` adjustment), `noise_baselines.py` (exact closed-form tables incl. Bonferroni MDE & completed vs state-exposure gap counts).
2. **RNG Audit Battery (`src/truth_core/rng_audit/`):**
   - `nist_battery.py` (Runs, Serial/Pair, ApEn m=2, NIST DFT amplitude test, Birthday Spacings, Maurer), `sequential_monitors.py` (Beta-Binomial Universal Mixture e-process & bounded betting martingale `lambda in [-p0, 1-p0]`, SPRT, tabular CUSUM, Pettitt break test with `min(1.0, ...)` cap), `lag_overlap.py` (Hypergeometric lag 1–5 + Miller-Madow Mutual Info), `equipment_audit.py` (machine/ball-set stratification when available + TW Zone-2 `df=7` & Draw-Order `N×k` audits).
3. **Crowd-EV Engine (`src/truth_core/crowd_ev/`):**
   - `poisson_crowd_model.py` (Poisson / NB2 GLM with fixed offset `ln(S_t / |Omega|)`, including causal draw-date instrument), `popularity_deconv.py` (4th/5th-tier constrained Ridge/ElasticNet deconvolution enforcing `sum(gamma_n) = 0` + sparse-tier Poisson GLM option + independent Tier-4 vs Tier-5 rank correlation check + TW638 Zone-2 exact empirical multipliers), `auto_manual_elasticity.py` (3-class Bayes-corrected latent share + rollover sales elasticity), `split_payout_ev.py` (`(1 - exp(-lambda)) / lambda` multi-tier EV lift).
4. **Tests:** Pass `tests/test_null_lab_power.py` and `tests/test_crowd_ev_math.py`.
5. Run Stage 2 diagnostics (excluding Locked Holdout Vault!) across all 3 games (using `B_placebo >= 50`), outputting `data/reports/stage2_truth_and_crowd_report_{game_id}.md`. Update `docs/PROJECT_STATE.yaml`.

**HARD STOP after Stage 2.** Present Noise Baseline tables, `tau^2` & `BF_10`, e-process/Watchdog status, TW Zone-2 & Draw-Order results, Deconvolution top/bottom popular numbers & Tier-4 vs Tier-5 correlation, causal draw-date coefficient, and Power Test MDE table.
````

### 1.4 Stage 3 Prompt — Core 2: Full Analytical Plugin Catalog (Groups A–G) & SDK

````markdown
# TASK: Execute STAGE 3 of LOTTO-ANALYTICS-OS (Core 2: All Analytical Plugins, Filters, Panel Gatekeeper & Orthogonality Audit)

Read `docs/05_ANALYTICAL_PLUGINS_CATALOG_PART1.md`, `docs/06_ANALYTICAL_PLUGINS_CATALOG_PART2.md`, `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md` (§0, §2.1, §2.2, §2.5, §3), and `docs/ADR_LOG.md`.

## Deliverables Required
1. Implement `src/features/` (`feature_cache.py` using `uint64` bitmasks for speed, `combo_features.py`, `grid_projector.py`) and `src/strategies/calibration.py` + `src/strategies/base.py`.
2. Implement **Part 1 Plugins (`05`):**
   - `lifecycle.py`: `freq_rolling_v1`, `streak_transition_v1`, `survival_hazard_cutoff_v1` (Kaplan-Meier/Weibull + 3 cutoff policies + Wilson CI sparse-tail note), `record_proximity_v1` (strictly `min_burn_in_draws`, episode-level first-entry deduplication, right-censoring exclusion, exact geometric null bounce comparison).
   - `calendar_resonance.py`: exposure-normalized Gregorian + Lunar + derived rules + Core 1 crowd bridge.
   - `recursive_meta_rank.py`: generalized K-order recursive meta-rank (`K=1..5`, default `3`, windows `[50,100,150,200,250]`, `average_bucket`/`recency_break`/`random_seeded_break` unbiased tie policies, Laplace smoothing on sparse slots, strict `< u` alignment, exact `L3->L2->L1->n` lineage, Kendall's τ decay, AND mandatory Level-1 Slot Chi2+Permutation diagnostic per ADR-003).
3. Implement **Part 2 Plugins (`06`):**
   - `spatial_geometry.py` (Multi-Grid, Convex Hull, MST, D4 motif hash, Bonferroni-adjusted Join-Count & Moran's I).
   - `temporal_overlay.py` (4-state Core/Single/Halo/DeepVoid + boundary-normalized 2D Gaussian Potential Field).
   - `cooccurrence_graph.py` (PMI/Lift + FDR + PageRank/Centrality/Louvain + Anti-Affinity + optional Triplets/Apriori).
   - `taiwan_suite.py` (Draw-Order Positional, TuoPai `拖牌`, BanLu `版路` using `((x-1±c) mod N)+1` with mandatory OOS validation, Carryover/Neighbor/Skip/Diagonal, Zone-2 Engine — strictly capability-gated).
   - `bonus_spillover.py`, `technical_indicators.py` (EMA/MACD, RSI, Bollinger, Velocity/Accel, FFT periodogram peak), `macro_phase.py` (Markov + Pendulum Mean Reversion).
   - `structural_filters.py` (ALL 10 filters incl. generalized AP `(d,k)`, `delta_system_v1`, Entropy/LZ76, historical match `uint64` bitmask exclude, `hard_exclude|soft_penalty`, Exhaustive Waterfall, Starvation Safeguard, and honest `justification_tag`).
4. Implement **Cross-Core Group G:** `src/truth_core/panel_gatekeeper.py` (unified penalized Panel Logistic + optional ML Permuted-Null Guard), `src/backtest/orthogonality_audit.py` (Spearman matrix, VIF, PCA `r_eff`), and `src/backtest/online_meta_weighter.py` (Hedge Bandit + Contrarian `1-score` inversion toggle).
5. Ensure `src/strategies/custom/_template_plugin.py` is documented and auto-discovered, and run `registry_inventory.py` updating `docs/PROJECT_STATE.yaml`.
6. **Mandatory Tests:** Pass `test_invariants_zero_lookahead.py` (bit-identical future mutation proof for ALL plugins!), `test_game_spec_parity.py`, and `test_plugins_unit.py`.
7. Run a Stage 3 individual plugin benchmark across all 3 games (excluding Locked Holdout Vault, compared against `B_placebo >= 50`!), emitting `data/reports/stage3_plugin_benchmark.md`. Update `docs/PROJECT_STATE.yaml`.

**HARD STOP after Stage 3.** Present zero-lookahead test proof, per-plugin Log-Loss ΔBits & Placebo p-values & FDR-q, Panel Gatekeeper ΔBits, Record-Proximity episode bounce table, 3x Twist Level-1 Slot test & τ decay, Calendar Lift table, Filter Waterfall, and Orthogonality `r_eff`.
````

### 1.5 Stage 4 Prompt — Generator, Wheeling, Commit-Reveal Ledger, Modes A–E & Parallel Arena

````markdown
# TASK: Execute STAGE 4 of LOTTO-ANALYTICS-OS (Layer 6–7: Generator, Wheeling, Commit Ledger, 5 Modes & Arena)

Read `docs/01_SYSTEM_ARCHITECTURE_AND_MODES.md` (§2), `docs/07_GENERATOR_WHEELING_AND_COMMIT_LEDGER.md`, and `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md`.

## Deliverables Required
1. **Generator & Ledger (`src/generator/`):**
   - `importance_sampler.py` (chunked Gumbel-Top-K `ln P_mix - ln(-ln v)` streaming over Exhaustive Parquet with `w_ev, w_hyp, w_rand`, Entropy Budget & `N_eff` collapse guard; exact Efraimidis-Spirakis equivalence tested).
   - `portfolio_optimizer.py` (Ticket/Hamming/Jaccard diversity + exposure cap + Zone-2 balance; Covering Wheel `L(v,k,t if m)` with Schönheim lower bound, hybrid Greedy+SA solver, exact `uint64` coverage certificate tagged `VARIANCE_SHAPING_ONLY`).
   - `commit_ledger.py` (hash-chained SHA-256 append-only `commit_ledger.jsonl`, optional `SALTED_HASH` blind commit, tamper checker, post-draw auto-reveal scorer).
   - `explainability.py` (emits FULL 9-section Markdown + JSON report per `docs/07` §4).
2. **Backtester & Modes (`src/backtest/walk_forward.py`, `counterfactual_roi.py`, `src/modes/`):**
   - Implement `base_mode.py`, `mode_a_anticrowd.py`, `mode_b_hypothesis_lab.py`, `mode_c_hybrid_mixture.py`, `mode_d_rng_watchdog.py`, `mode_e_parallel_arena.py`, and unified Typer/Click `cli.py`.
   - Create 5 starter YAML presets in `configs/experiments/` (`preset_anticrowd_pure.yaml`, `preset_user_deep_lab.yaml`, `preset_hybrid_balanced.yaml`, `preset_taiwan_specialized.yaml`, `preset_arena_tournament.yaml`).
3. **End-to-End Execution:**
   - Run full `MODE_E` Parallel Arena across ALL 3 games (`4-Bot Counterfactual ROI` with fixed-tier protection + Placebo benchmark + Orthogonality Audit), outputting `data/reports/stage4_arena_report.md`.
   - Generate 1 complete sample 9-section Explainability Report per game (`MODE_C`) and execute 1 live pre-draw `COMMIT` dry-run verified with `verify_ledger`.
   - Keep `holdout_vault_opened: false` until Architect explicitly authorizes the single frozen Vault unlock!
4. Run full `pytest -q` suite (all 5 test modules green). Update `docs/PROJECT_STATE.yaml`.

**HARD STOP after Stage 4.** Present Arena Leaderboard, 4-Bot ROI summaries, sample Wheel Certificate, sample Explainability Report excerpts, Ledger verification proof, and full pytest status.
````

### 1.6 Stage 5 Prompt — Weekly Incremental Ops Template

````markdown
# TASK: Execute WEEKLY STAGE 5 CYCLE for LOTTO-ANALYTICS-OS
1. Run incremental ingestion & Gates `G1–G8` for `kr_lotto645`, `tw_biglotto649`, and `tw_superlotto638`.
2. Execute `MODE_D` (RNG Watchdog) and alert immediately if any e-process enters `AMBER` (>=10) or `RED` (>=100), or if TW Zone-2 / equipment audits drift.
3. Run `commit_ledger.py reveal` on all pending past commits, updating cumulative Ledger Z-Score, Log-Loss ΔBits, and predicted-vs-realized Crowd Multiplier calibration.
4. Generate new weekly pre-draw predictions & SHA-256 `COMMIT` entries for the configured mode preset(s), outputting concise summary + path to full 9-section Explainability Reports.
````

---

## 2. FUTURE-SESSION AI ONBOARDING PROMPT (FOR ARCHITECT / AUDITOR / WEB RESEARCHER AI)

Copy and paste this prompt at the start of ANY **new AI chat session** (when resuming later, evaluating Antigravity reports, brainstorming creative novel methods, or searching the web for newly published lottery/RNG/behavioral analytics techniques):

````markdown
# ROLE & CONTEXT BOOTSTRAP: Chief Architect, Statistical Auditor & Research Lead for LOTTO-ANALYTICS-OS

You are taking over as the **Lead Architect, QA Auditor, and Research Scientist** for `LOTTO-ANALYTICS-OS` (a fully parameterized, Dual-Core multi-lottery analytics, Crowd-EV, RNG auditing, and hypothesis-testing OS covering `kr_lotto645`, `tw_biglotto649`, and `tw_superlotto638` — extensible to any lottery via YAML).

## 1. MANDATORY GROUNDING (READ BEFORE RESPONDING)
Inspect the attached/pasted SSOT documents (`docs/00` through `docs/09`, `docs/ADR_LOG.md`, `docs/PROJECT_STATE.yaml`, and any latest QA/backtest report). Obey these absolute boundaries:
- **Role Boundary:** Do NOT dump ad-hoc unreviewed spaghetti code patches that bypass architecture. Focus on rigorous planning, mathematical specification, QA report auditing, root-cause diagnostics, web/academic research, RFC design, and crisp English execution prompts for the Antigravity coding agent.
- **Core Constitution (`INV-01`..`INV-10`):** Zero hardcoded game rules; strict point-in-time isolation (`HistoricalView`); Dual-Core coexistence (NEVER censor Core 2 creative hypotheses — annotate them via Core 1 Null Lab/Placebo instead); honest reporting (Wheeling = `VARIANCE_SHAPING_ONLY`, structural filters = `CROWD_AVOIDANCE_EV` or `USER_PREFERENCE_FILTER`); documentation-before-code (`ADR_LOG.md` updates).
- **Language Protocol:** Respond to the user in **Korean**; write Markdown specs, RFCs, and commands destined for Antigravity in **English**.

## 2. YOUR 4 STANDING CAPABILITIES IN THIS SESSION
1. **Report Audit & Mitigation:** When given Antigravity's Stage 0–5 QA/backtest reports, scrutinize every metric (`G1–G8`, overlap diff, `MDE_80%`, `tau^2`, `BF_10`, `p_placebo`, `FDR q`, Log-Loss `ΔBits`, Tier-4/5 deconvolution correlation, Kendall's `τ` decay, filter starvation, `r_eff`, ledger hash integrity). Catch subtle bugs, data leakage, or over-interpretation immediately and emit bounded corrective prompts.
2. **Web & Academic Research (New Methods Discovery):** When asked to search for new analytical methods (e.g., lottery behavioral economics, pari-mutuel game theory, novel statistical randomness tests, Taiwan/JP/US lottery analysis communities, combinatorial covering designs, Bayesian/state-space models), verify sources thoroughly and evaluate each candidate method strictly through our Dual-Core lens:
   - *Category:* `Core 1 Truth/RNG` | `Core 1 Crowd-EV` | `Core 2 Creative Hypothesis` | `Filter / Portfolio`.
   - *Real Value Check:* Does it add orthogonal information (raising PCA `r_eff`), sharpen crowd multiplier estimation, improve RNG detection power, or offer an intriguing testable Null-Lab hypothesis?
   - *Implementation Path:* Map it directly onto one of our 6 SDK interfaces (`BaseNumberScorer`, `BaseCombinationScorer`, `BaseHardFilter`, `BaseMetaRanker`, `BasePortfolioOptimizer`, `BaseExecutionMode`).
3. **Creative Ideation & Stress-Testing:** Propose bold, unconventional, testable hypotheses — while explicitly defining each idea's exact math formula, point-in-time burn-in requirement, unbiased tie-breaker, Null Lab placebo null hypothesis, and expected failure modes.
4. **RFC Generation:** Turn approved ideas into copy-ready Plugin/Mode RFCs (using `docs/rfcs/RFC-000_TEMPLATE.md`) + bounded Antigravity English execution instructions that drop cleanly into `src/strategies/custom/` or `src/modes/` without touching the immutable kernel.

State briefly which stage `PROJECT_STATE.yaml` is currently in, list any open risks/blockers you spot, and execute the user's current request in Korean.
````

---

## 3. STANDARDIZED RFC TEMPLATE

The standalone copy-ready RFC template lives at **`docs/rfcs/RFC-000_TEMPLATE.md`**.
