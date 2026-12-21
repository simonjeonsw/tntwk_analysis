# 01_SYSTEM_ARCHITECTURE_AND_MODES.md
**Document Role:** Complete Dual-Core 7-Layer Architecture, Parallel Execution Engine, 5 Operating Modes, Repository Blueprint, `GameSpec` Parameterization Schema, and Standard Plugin SDK Contracts.  
**Version:** v1.1 (Audited 2026-12-21)

---

## 1. HIGH-LEVEL DUAL-CORE 7-LAYER ARCHITECTURE

The system is architected as a **Dual-Core, 7-Layer Parameterized Operating System** where data ingestion, truth verification, crowd-EV modeling, and hypothesis plugins run as isolated, composable, parallelizable DAG nodes over a shared canonical data plane.

```text
====================================================================================
LAYER 7: ORCHESTRATION, MODES & INTERFACES (CLI / YAML Runner / Future Web UI)
  [Mode A: Anti-Crowd EV]  [Mode B: Hypothesis Lab]  [Mode C: Hybrid Mixture]
  [Mode D: RNG Watchdog]   [Mode E: Parallel Arena]  [+ Custom Modes via SDK]
====================================================================================
LAYER 6: PORTFOLIO GENERATION, EXPLAINABILITY & COMMIT-REVEAL LEDGER
  - Mixture Importance Sampler (Efraimidis-Spirakis / Gumbel-Top-K Streaming)
  - Portfolio Diversity Optimizer (Ticket/Hamming/Jaccard) & Wheel L(v,k,t if m)
  - SHA-256 Pre-Draw Commit-Reveal Ledger & Post-Draw Auto-Scorer
  - Deep Reasoning Explainability Report Generator (9-Section Markdown + JSON)
====================================================================================
LAYER 5: PARALLEL EVALUATION, BACKTESTING & META-ADAPTATION ENGINE
  - Purged / Embargoed Walk-Forward Backtester (Strict Point-in-Time)
  - Parallel Multi-Strategy & Multi-Game DAG Runner (ProcessPool / Joblib)
  - Online Bandit Meta-Weighter & Contrarian Inversion Evaluator (1 - score)
  - Strategy Orthogonality Auditor (Spearman Matrix + VIF + PCA Effective Rank)
  - Counterfactual Real-Payout ROI Simulator (1st–5th+ Tier Split-Adjusted)
====================================================================================
LAYER 4: DUAL ANALYTICAL CORES (DECOUPLED & INTEROPERABLE)
  +-------------------------------------+  +-------------------------------------+
  | CORE 1: TRUTH & EV CORE             |  | CORE 2: HYPOTHESIS SANDBOX          |
  | - Null Lab (Placebo & Power Tests)  |  | - Plugin Registry (Auto-Discovery)  |
  | - FDR, Log-Loss, Bayes Factor, tau2 |  | - BaseNumberScorer (Groups A–E)     |
  | - RNG Audit (NIST/CUSUM/e-process)  |  | - BaseCombinationScorer             |
  | - Crowd-EV Engine (1st–5th+ Poisson |  | - BaseMetaRanker (K-Order Twist)    |
  |   + 4th/5th Deconvolution + Split)  |  | - BaseHardFilter / SoftPenalty      |
  | - Panel Logistic Gatekeeper Model   |  | - plugins/custom/ (User Drop-In)    |
  +-------------------------------------+  +-------------------------------------+
====================================================================================
LAYER 3: POINT-IN-TIME FEATURE & VIEW PLANE
  - Read-Only `HistoricalView(game_id, cutoff_draw_seq)` (Zero Look-Ahead Enforced)
  - Vectorized Rolling Feature Cache (`uint64` Bitmasks + Prefix Sums)
  - Exhaustive Combination Feature Store (8.14M KR / 13.98M TW649 / 2.76M×8 TW638)
====================================================================================
LAYER 2: DATA QUALITY CONTRACT GATE & LINEAGE AUDIT
  - 8 Mandatory Contract Validators (Completeness, Monotonicity, Domain, Order,
    Event Isolation, Cross-Source Overlap Diff=0, Metadata Fill, Chi2 Sanity)
====================================================================================
LAYER 1: MULTI-SOURCE INGESTION & GAME CONFIGURATION PLANE
  - `configs/games/*.yaml` (`GameSpec` Single Source of Truth)
  - Pluggable Adapters: KR Official API, TW Official API/CSV, TW Legacy Archives
  - Cross-Source Reconciliation & ROC-to-ISO Normalization Engine
  - Canonical Storage: `lottery_master.db` (DuckDB/SQLite) + `data/processed/*.parquet`
====================================================================================
```

---

## 2. FIVE PARALLEL OPERATING MODES (EXTENSIBLE MODE ARCHITECTURE)

Every user workflow executes through a clean **Mode Interface (`BaseExecutionMode`)**. Multiple modes can run **concurrently** across all 3 games via a single batch manifest, or independently via CLI flags.

| Mode ID | Mode Name | Primary Purpose | Core 1 Active | Core 2 Active | Primary Output Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`MODE_A`** | **Anti-Crowd EV Generator** | Practical play maximizing expected split-adjusted payout under fair-draw assumptions | Crowd-EV, Exhaustive Table, Split Formula | Optional User Filters | Weighted-sampled tickets + Expected split count ($\lambda$) & EV percentile |
| **`MODE_B`** | **Hypothesis Sandbox & Commit Lab** | Deep exploration of user ideas (3x twist, 2D overlay, record proximity, custom rules) with live Placebo comparison & pre-draw commit | Null Lab (Placebo Benchmark), Commit Ledger | All Selected Groups A–G & Custom Plugins | 9-Section Explainability Report + Placebo vs. Real Delta + SHA-256 Commit |
| **`MODE_C`** | **Hybrid Mixture Engine** | Blends Anti-Crowd EV + User Hypothesis Score + Uniform Entropy Budget via Mixture Importance Sampling | Crowd-EV + Null Lab Diagnostics | Selected Plugins + Diversity/Wheeling | Entropy-controlled diversified portfolio + Full Attribution Table |
| **`MODE_D`** | **RNG Watchdog & Regime Monitor** | Continuous scientific auditing of draw fairness, equipment stratification, and structural breaks every draw cycle | NIST/Diehard, e-process, SPRT, CUSUM, Pettitt, $\tau^2$, TW Zone-2 & Draw-Order | Disabled | Automated Watchdog Alert Report (`GREEN / AMBER / RED` anomaly status) |
| **`MODE_E`** | **Parallel Strategy Arena (Benchmark)** | Head-to-head parallel tournament comparing $M$ YAML strategy presets against Random Baseline, Crowd-Mimic Bot, and Placebo Data across 1–3 games | Full Null Lab + Counterfactual ROI + Orthogonality Audit | All Competing Strategy Presets | Leaderboard (Log-Loss bits, FDR-$q$, ROI Curve, Correlation Matrix) |

### Parallel Execution Architecture (DAG & Process Isolation)
1. **3-Axis Parallelism:**
   - **Axis 1 (Game Parallelism):** `kr_lotto645`, `tw_biglotto649`, and `tw_superlotto638` execute in isolated worker processes reading their own `GameSpec` and Parquet partitions.
   - **Axis 2 (Plugin Parallelism):** Within a single draw step `t`, all independent `BaseNumberScorer` and `BaseCombinationScorer` plugins receive the identical immutable `HistoricalView(t-1)` and compute scores concurrently.
   - **Axis 3 (Reality vs. Placebo Parallelism):** Every evaluation pipeline spawns parallel branches: `Real Historical Stream` alongside `N_placebo` synthetic uniform null streams (e.g., `50` dev / `200` formal audit) using deterministic derived seeds (`SHA256_int(master_seed, game_id, "placebo", stream_idx)`).
2. **Thread/Process Safety Contract:**
   - Plugins MUST be **pure/stateless** with respect to execution calls (`score(view, game, zone, params) -> PluginOutput`). Any caching (e.g., rolling frequency matrices or prefix sums) is managed exclusively by the immutable Layer 3 `FeatureCache`, never via mutable global variables inside plugins.

---

## 3. CANONICAL REPOSITORY & CODING STRUCTURE BLUEPRINT

```text
lottery_analytics_os/
├── README.md                               # Root quick-start pointer
├── docs/                                   # 10-File SSOT Documentation Pack + Living Logs
│   ├── 00_MASTER_INDEX_AND_GOVERNANCE.md
│   ├── 01_SYSTEM_ARCHITECTURE_AND_MODES.md
│   ├── 02_DATA_ENGINEERING_AND_CANONICAL_SCHEMA.md
│   ├── 03_TRUTH_CORE_NULL_LAB_AND_RNG_AUDIT.md
│   ├── 04_CROWD_EV_AND_DECONVOLUTION_MATH.md
│   ├── 05_ANALYTICAL_PLUGINS_CATALOG_PART1.md
│   ├── 06_ANALYTICAL_PLUGINS_CATALOG_PART2.md
│   ├── 07_GENERATOR_WHEELING_AND_COMMIT_LEDGER.md
│   ├── 08_EXECUTION_ROADMAP_AND_QA_GATES.md
│   ├── 09_AI_HANDOFF_AND_ANTIGRAVITY_PROMPTS.md
│   ├── ADR_LOG.md                          # Append-only Architecture Decision Records
│   ├── PROJECT_STATE.yaml                  # Machine-readable stage & gate tracker
│   └── rfcs/
│       └── RFC-000_TEMPLATE.md             # Standardized RFC template
│
├── configs/
│   ├── games/                              # GameSpec YAML (Zero Hardcoding)
│   │   ├── kr_lotto645.yaml
│   │   ├── tw_biglotto649.yaml
│   │   └── tw_superlotto638.yaml
│   ├── holdout_vault.yaml                  # Locked OOS Holdout Vault boundaries
│   ├── modes/                              # Default Mode Templates (mode_a..mode_e.yaml)
│   ├── experiments/                        # Composable Strategy Presets (YAML)
│   │   ├── preset_anticrowd_pure.yaml
│   │   ├── preset_user_deep_lab.yaml
│   │   ├── preset_hybrid_balanced.yaml
│   │   ├── preset_taiwan_specialized.yaml
│   │   └── preset_arena_tournament.yaml
│   └── plugins/                            # Per-plugin default hyperparameter schemas
│
├── src/
│   ├── core/                               # Immutable Kernel (NEVER contains game-specific logic)
│   │   ├── game_spec.py                    # Pydantic schema & loader for GameSpec YAML
│   │   ├── canonical_models.py             # DrawRecord, PluginOutput, Ticket, RunManifest
│   │   ├── historical_view.py              # Strict read-only Point-in-Time View (draw_seq < t)
│   │   ├── registry.py                     # Auto-discovery Plugin & Mode Registry
│   │   ├── storage.py                      # DuckDB/SQLite + Parquet I/O manager
│   │   ├── parallel_runner.py              # Deterministic ProcessPool / Joblib DAG executor
│   │   └── rng_seed.py                     # Hierarchical deterministic seed derivation
│   │
│   ├── ingestion/                          # Layer 1: Multi-Source Data Adapters
│   │   ├── base_adapter.py                 # Abstract BaseIngestionAdapter
│   │   ├── probe_runner.py                 # Live Fact-Probe utility -> verified_facts.json
│   │   ├── reconciler.py                   # Multi-tier overlap diff & ROC-date normalizer
│   │   ├── adapters/
│   │   │   ├── kr_dhlottery.py             # KR 6/45 draws, 1st–5th winners, auto/manual, equipment
│   │   │   ├── tw_official_api.py          # TW 6/49 & 6/38 Tier 1 official API & CSV
│   │   │   └── tw_archive_backfill.py      # TW Tier 2 pre-2014 & draw-order archive adapters
│   │   └── exhaustive_builder.py           # Chunked Exhaustive Combination Parquet builder
│   │
│   ├── qa/                                 # Layer 2: Data Quality Contract Gate
│   │   ├── contract_gate.py                # 8 Mandatory QA Gates & Audit Report Emitter
│   │   └── smoke_diagnostics.py            # Initial uniformity & column-shift detector
│   │
│   ├── features/                           # Layer 3: Vectorized Point-in-Time Feature Plane
│   │   ├── feature_cache.py                # Leak-proof precomputed rolling stats + uint64 bitmasks
│   │   ├── combo_features.py               # Vectorized combination feature extractor (for Parquet)
│   │   └── grid_projector.py               # Arbitrary 2D slip/column/spiral coordinate mapper
│   │
│   ├── truth_core/                         # Layer 4 (Core 1): Scientific Truth & Crowd-EV
│   │   ├── null_lab/
│   │   │   ├── placebo_generator.py        # Synthetic uniform & biased-injection streams
│   │   │   ├── power_validator.py          # Signal-injection power curve & MDE_80% calculator
│   │   │   ├── multiple_testing.py         # Benjamini-Hochberg FDR, Bonferroni, Purged CV, Vault
│   │   │   ├── scoring_rules.py            # Log-Loss (Bit Gain), Brier, ECE Calibration
│   │   │   ├── bayesian_tests.py           # Bayes Factor (Dirichlet-Multinomial), EB tau^2
│   │   │   └── noise_baselines.py          # Exact theoretical noise envelopes per GameSpec
│   │   ├── rng_audit/
│   │   │   ├── nist_battery.py             # Runs, Serial, ApEn, FFT, Birthday, Maurer
│   │   │   ├── sequential_monitors.py      # Anytime-valid e-process, SPRT, CUSUM, Pettitt
│   │   │   ├── lag_overlap.py              # Hypergeometric lag 1..5 & Mutual Info (Miller-Madow)
│   │   │   └── equipment_audit.py          # Machine/Ball-set stratified ANOVA & Chi-Square
│   │   ├── crowd_ev/
│   │   │   ├── poisson_crowd_model.py      # 1st–3rd Tier Poisson / NB2 GLM Regression
│   │   │   ├── popularity_deconv.py        # 4th/5th-Tier Number Deconvolution (Ridge/ElasticNet/GLM)
│   │   │   ├── auto_manual_elasticity.py   # 3-Class Bayes manual share & rollover offset
│   │   │   └── split_payout_ev.py          # (1 - exp(-lambda)) / lambda Expected Share Engine
│   │   └── panel_gatekeeper.py             # Unified Penalized Panel Logistic Screening Model
│   │
│   ├── strategies/                         # Layer 4 (Core 2): Pluggable Hypothesis Sandbox
│   │   ├── base.py                         # 6 Standard SDK Abstract Base Classes
│   │   ├── calibration.py                  # Common normalization + Brent Bernoulli prob calibrator
│   │   ├── plugins/
│   │   │   ├── registry_inventory.py       # Exports registered plugin inventory to PROJECT_STATE
│   │   │   ├── lifecycle.py                # Freq, Streaks, Survival Hazard, Cold Cutoff, Record Proximity
│   │   │   ├── calendar_resonance.py       # Gregorian/Lunar/Derived Date Resonance (Exposure-Adjusted)
│   │   │   ├── recursive_meta_rank.py      # K-Order Multi-Window Recursive Meta-Rank + Slot Test
│   │   │   ├── spatial_geometry.py         # Multi-Grid Convex Hull, MST, Centroid, Moran's I
│   │   │   ├── temporal_overlay.py         # K-Draw Overlay (Core/Halo/Void) & 2D Potential Field
│   │   │   ├── cooccurrence_graph.py       # Pair/Triplet PMI, Lift, PageRank, Apriori, Anti-Affinity
│   │   │   ├── taiwan_suite.py             # Draw-Order, TuoPai (拖牌), BanLu (版路), Zone-2 Engine
│   │   │   ├── bonus_spillover.py          # Bonus-to-Main Transition & Neighbor Gravity
│   │   │   ├── technical_indicators.py     # Number Density EMA/MACD, RSI, Bollinger, FFT
│   │   │   ├── macro_phase.py              # Draw-Level State-Space Markov & Mean Reversion
│   │   │   └── structural_filters.py       # AP (d,k), Delta System, AC, Sum, Entropy, LZ76
│   │   └── custom/                         # ZERO-FRICTION DROP-IN FOLDER for future user/AI ideas
│   │       └── _template_plugin.py         # Documented starter template
│   │
│   ├── backtest/                           # Layer 5: Evaluation & Meta-Adaptation
│   │   ├── walk_forward.py                 # Purged/Embargoed Walk-Forward Engine
│   │   ├── orthogonality_audit.py          # Inter-Plugin Spearman Matrix, VIF & PCA r_eff
│   │   ├── online_meta_weighter.py         # Hedge Bandit Weighter & Contrarian Inversion (1-score)
│   │   └── counterfactual_roi.py           # Real-Payout 4-Bot ROI Curve Simulator
│   │
│   ├── generator/                          # Layer 6: Sampling, Wheeling, Ledger & Explainability
│   │   ├── importance_sampler.py           # Mixture Distribution ES / Gumbel-Top-K Sampler
│   │   ├── portfolio_optimizer.py          # Diversity (Ticket/Hamming/Jaccard) & Wheel L(v,k,t|m)
│   │   ├── commit_ledger.py                # SHA-256 Pre-Draw Commit & Post-Draw Reveal Scorer
│   │   └── explainability.py               # 9-Section Deep Reasoning & Matrix Report Emitter
│   │
│   └── modes/                              # Layer 7: Pluggable Execution Modes & CLI
│       ├── base_mode.py                    # BaseExecutionMode Contract
│       ├── mode_a_anticrowd.py
│       ├── mode_b_hypothesis_lab.py
│       ├── mode_c_hybrid_mixture.py
│       ├── mode_d_rng_watchdog.py
│       ├── mode_e_parallel_arena.py
│       └── cli.py                          # Unified Typer/Click CLI Entrypoint
│
├── data/
│   ├── raw/                                # Immutable raw snapshots partitioned by game/source
│   ├── processed/                          # `lottery_master.db` + per-game draw Parquets
│   ├── exhaustive/                         # Precomputed full combination Parquets per game
│   ├── ledger/                             # Append-only SHA-256 Commit-Reveal & Vault access logs
│   └── reports/                            # verified_facts, QA gates, Arena & Prediction reports
│
└── tests/
    ├── test_invariants_zero_lookahead.py   # Mandatory Future-Mutation Contract Tests
    ├── test_game_spec_parity.py            # Proves all plugins work across KR645, TW649, TW638
    ├── test_null_lab_power.py              # Proves Placebo=0 lift & Biased-Injection detection
    ├── test_crowd_ev_math.py               # Verifies Deconvolution, Manual Bayes & Split formulas
    └── test_plugins_unit.py                # Deterministic toy unit tests per plugin
```

---

## 4. `GameSpec` PARAMETERIZATION CONTRACT (`configs/games/*.yaml`)

Every game is declared purely through this schema. Core engines inspect `capabilities` to enable, adapt, or cleanly skip capability-dependent plugins without throwing errors. *(All provisional values like launch dates, prices, payout ratios, and color mappings MUST be verified against `data/reports/verified_facts.json` in Stage 0.)*

```yaml
# Canonical GameSpec Schema Example (Instantiated separately for kr_lotto645, tw_biglotto649, tw_superlotto638)
game_id: "tw_superlotto638"                 # Unique key
display_name: "Taiwan Super Lotto (威力彩)"
country_code: "TW"
currency: "TWD"
unit_price_schedule:                        # Historical unit price schedule for exact S_t = Sales / Price
  - { start_draw_seq: 1, end_draw_seq: null, unit_price: 100 }
theoretical_payout_ratio: 0.55              # Provisional — verify in Stage 0 verified_facts.json

pools:
  main:
    min_num: 1
    max_num: 38
    pick_count: 6
    with_replacement: false
  secondary:
    enabled: true
    mode: "independent_pool"                # Enum: "none" | "same_pool_bonus" | "independent_pool"
    min_num: 1
    max_num: 8
    pick_count: 1                           # Note: if "independent_pool", secondary MAY equal a main number

total_combinations: 22085448                # C(38,6) * 8 = 2,760,681 * 8 (auto-validated by loader)

capabilities:
  has_draw_order: true                      # Activates Draw-Order Positional plugins automatically
  has_multi_tier_winners: true              # Activates 1st–5th+ Poisson & Deconvolution models
  has_auto_manual_split: false              # Set dynamically after Stage 0 fact probe
  has_equipment_metadata: false             # Machine ID / Ball-set ID availability (probed in Stage 0)
  has_special_promo_events: false           # e.g., true for tw_biglotto649 Lunar New Year 9-ball events

visual_and_spatial:
  official_slip_grids:
    main: { rows: 6, cols: 7, fill_order: "row_major" }
    secondary: { rows: 2, cols: 4, fill_order: "row_major" }
  alternative_grids:                        # Used by Multi-Grid Spatial Geometry & Moran's I
    - { name: "col5", cols: 5 }
    - { name: "col7", cols: 7 }
    - { name: "col10_lastdigit", cols: 10 }
    - { name: "spiral", layout: "ulam_spiral" }
  color_zones: []                           # Populated per verified official rule (e.g., KR: 31-40 = gray)
  section_bins:                             # Parameterized decade/zone partitions
    - [1, 10]
    - [11, 20]
    - [21, 30]
    - [31, 38]

cultural_crowd_priors:                      # Parameterized inputs for Core 1 Anti-Crowd EV regression
  birthday_range: [1, 31]
  month_range: [1, 12]
  lucky_numbers: [6, 8, 9, 18, 28, 38]
  unlucky_numbers: [4, 14, 24, 34]

era_regimes:                                # Populated & verified during Stage 0/1 ingestion
  - { era_id: "TW_Term3", start_date: "2008-01-22", end_date: "2013-12-31" }
  - { era_id: "TW_Term4", start_date: "2014-01-01", end_date: "2023-12-31" }
  - { era_id: "TW_Term5", start_date: "2024-01-01", end_date: null }
```

---

## 5. STANDARD PLUGIN & MODE SDK CONTRACTS (`src/strategies/base.py`)

To guarantee that any future analysis method (user-invented or discovered via web research in a future AI session) plugs in with **zero core code changes**, every plugin MUST declare metadata and implement one of the 6 canonical contracts:

### 5.1 Common Plugin Metadata Contract (`PluginSpec`)
- `plugin_id: str` — Globally unique snake_case identifier (e.g., `recursive_meta_rank_v1`).
- `category: Enum` — `TRUTH_AUDIT | CROWD_EV | NUMBER_SCORER | COMBO_SCORER | META_RANKER | STRUCTURAL_FILTER | PORTFOLIO_OPT`.
- `target_zone: Enum` — `MAIN | SECONDARY | BOTH`.
- `required_capabilities: list[str]` — e.g., `["has_draw_order"]` or `["has_multi_tier_winners"]`. If the active `GameSpec` lacks a required capability, the Registry marks the plugin `SKIPPED_CAPABILITY` cleanly.
- `min_history_required: int` — Explicit burn-in draw requirement (e.g., `W + W_meta1 + W_meta2` for K-order recursive rank).
- `param_schema: PydanticModel` — Strict typed hyperparameter schema with defaults and bounds.
- `justification_tag: Enum` — `STATISTICAL_SIGNAL_HYPOTHESIS | CROWD_AVOIDANCE_EV | VARIANCE_SHAPING_ONLY | USER_PREFERENCE_FILTER` (enforces `INV-08` intellectual honesty).

### 5.2 The 6 Functional Interfaces (Signature Contracts)

1. **`BaseNumberScorer`**
   - **Input:** `(view: HistoricalView, game: GameSpec, zone: ZoneType, params: BaseModel) -> NumberScoreResult`
   - **Output (`NumberScoreResult`):**
     - `raw_scores: dict[int, float]` (all numbers in `zone.min_num..zone.max_num`)
     - `prob_vector: dict[int, float]` (valid calibrated probability distribution summing to `pick_count` for Log-Loss evaluation)
     - `normalized_scores: dict[int, float]` (strictly in `[0.0, 1.0]` for ensemble blending)
     - `status: StatusFlag` (`OK | SKIPPED_CAPABILITY | BURN_IN_PENDING | DEGRADED_METADATA`)
     - `diagnostics: dict[str, Any]` (explainability trace: gaps, p-values, rank lineage, status flags)

2. **`BaseCombinationScorer`**
   - **Input:** `(candidates: np.ndarray | ParquetBatch, view: HistoricalView, game: GameSpec, params: BaseModel) -> ComboScoreResult`
   - **Design Note:** MUST support **vectorized batch evaluation** over millions of rows from the Exhaustive Combination Parquet table (using NumPy / Polars / DuckDB) rather than slow Python per-ticket loops.
   - **Output (`ComboScoreResult`):** `scores: np.ndarray[float32]`, `sub_metrics: dict[str, np.ndarray]`, `status: StatusFlag`, `diagnostics: dict`.

3. **`BaseHardFilter`**
   - **Input:** `(candidates: np.ndarray | ParquetBatch, view: HistoricalView, game: GameSpec, params: BaseModel) -> FilterResult`
   - **Modes Supported:** Every filter MUST support `mode: "hard_exclude" | "soft_penalty"` via YAML.
   - **Output (`FilterResult`):** `mask: np.ndarray[bool]` (or `penalty: np.ndarray[float32]`), `exact_space_pass_rate: float` (computed directly on the Exhaustive Table), `reason_code: str`, `justification_tag: Enum`.

4. **`BaseMetaRanker`**
   - **Input:** `(view: HistoricalView, game: GameSpec, base_metric_fn: Callable, params: BaseModel) -> MetaRankResult`
   - **Output (`MetaRankResult`):** Inherits `NumberScoreResult` plus `lineage_table` (`n -> L1 -> L2 -> ... -> LK`), `kendall_tau_stability: dict[int, float]`, `slot_uniformity_chi2_p: float`, `slot_uniformity_perm_p: float`, `effective_burn_in_draw: int`.

5. **`BasePortfolioOptimizer`**
   - **Input:** `(scored_pool: ParquetBatch, budget_tickets: int, game: GameSpec, params: BaseModel, seed: int) -> PortfolioResult`
   - **Output (`PortfolioResult`):** Selected ticket list, pairwise overlap/ticket-distance/binary-Hamming/Jaccard matrices, Wheeling coverage certificate (if covering mode active), expected split-payout summary, and explicit `justification_tag = VARIANCE_SHAPING_ONLY`.

6. **`BaseExecutionMode`**
   - **Input:** `(experiment_config: ExperimentManifest, games: list[GameSpec], storage: StorageManager) -> ModeRunArtifact`
   - **Output (`ModeRunArtifact`):** Structured JSON metrics, Markdown Explainability/QA report, optional SHA-256 Commit-Reveal ledger entry, and Placebo comparison summary.
