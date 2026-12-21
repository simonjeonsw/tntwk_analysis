# 00_MASTER_INDEX_AND_GOVERNANCE.md
**Project Codename:** `LOTTO-ANALYTICS-OS` (Parameterized Multi-Lottery Dual-Core Analytics, Crowd-EV & Hypothesis Sandbox OS)  
**Document Status:** Canonical Single Source of Truth (SSOT) — v1.1 (Audited 2026-12-21)  
**Target Games (Initial Scope):**
1. `kr_lotto645` — South Korea Lotto 6/45 (Single-Pool + Same-Pool Bonus)
2. `tw_biglotto649` — Taiwan Big Lotto / 大樂透 6/49 (Single-Pool + Same-Pool Special Bonus + Draw Order)
3. `tw_superlotto638` — Taiwan Super Lotto / 威力彩 6/38 + 1/8 (Dual Independent Pools + Draw Order)
4. *Extensible to any future lottery worldwide via YAML `GameSpec` without modifying core engine code.*

---

## 1. PROJECT PHILOSOPHY & DUAL-PURPOSE MISSION

This system is engineered around an explicit, intellectually honest dual premise:

1. **Mathematical Honesty (Truth & EV Core — Core 1):**
   - Fair physical lottery draws are independent, uniformly distributed random processes. No historical pattern increases the raw probability of a specific combination matching the draw unless a physical or procedural bias exists in the machine/ball-set.
   - Therefore, Core 1 strictly separates **empirical reality** from **pattern-matching illusion** using Placebo Null Pipelines, Power Tests, False Discovery Rate (FDR) control, Proper Scoring Rules (Log-Loss bit gain), Empirical Bayes variance estimation, and RNG Audit batteries.
   - The **only proven positive-relative-EV lever** under fair draws is **Anti-Crowd (Anti-Popularity) Split-Risk Minimization** derived from actual multi-tier winner counts (`1st` through `5th`+ tier winners + auto/semi-auto/manual ratios + sales volume).

2. **Unrestricted Parameterized Exploration (Hypothesis Sandbox — Core 2):**
   - The user explicitly desires a deep, modular research laboratory capable of implementing, combining, parameterizing, stress-testing, and inspecting a massive catalog of analytical methods — including official site statistics, Taiwan-specialized methodologies, mathematical/spatial/physics analogies, recursive meta-ranking ("3x twisted rank"), record-proximity dynamics, and future custom or web-discovered heuristics.
   - Core 2 NEVER censors or discards user hypotheses a priori. Instead, every hypothesis is implemented as a clean, first-class plugin and automatically benchmarked side-by-side against Core 1's Placebo Null Baseline so the user experiences both **maximum creative exploration** and **crystal-clear statistical transparency**.

---

## 2. NON-NEGOTIABLE SYSTEM INVARIANTS (DRIFT PREVENTION LAW)

Every AI agent (Antigravity Coding Agent, Future Architect AI, QA Auditor AI) MUST verify compliance with these **10 Invariants** before and after every change. Breaking any invariant is a **P0 Build Failure**:

| ID | Invariant Name | Hard Enforcement Rule |
| :--- | :--- | :--- |
| **INV-01** | **Zero Hardcoded Game Rules** | Number ranges (`45`, `49`, `38`, `8`), pick counts (`6`), bonus pool semantics, slip grid dimensions, currency, unit price history, and cultural lucky/unlucky numbers MUST NEVER be hardcoded in Python logic. Everything flows from `configs/games/*.yaml` (`GameSpec`). |
| **INV-02** | **Strict Point-in-Time Isolation** | Any feature, statistic, max-gap record, meta-rank, or regression weight computed for draw `t` MUST consume ONLY `HistoricalView(draw_seq < t)`. Verified via automated Future-Mutation Unit Tests (mutating `draw_seq >= t` must yield bit-identical output for `t`). |
| **INV-03** | **Dual-Core Separation & Coexistence** | Core 1 (Null Lab, RNG Audit, Crowd-EV) and Core 2 (Hypothesis Sandbox Plugins) MUST remain decoupled yet interoperable via shared interfaces and the Exhaustive Combination Table. Never delete Core 2 plugins because Null Lab shows zero lift; always annotate them with Null Lab metrics instead. |
| **INV-04** | **Parallel & Mode-Based Execution** | All analytical plugins, games, and execution modes (`MODE_A` through `MODE_E`) MUST execute independently or in parallel via declarative YAML experiment manifests without cross-contaminating global state. |
| **INV-05** | **Plug-and-Play Extensibility** | Adding a new lottery game requires ONLY adding 1 YAML + 1 Ingestion Adapter. Adding a new analysis method requires ONLY dropping 1 plugin file into `src/strategies/plugins/` (or `custom/`) + registering its parameters in YAML. Adding a new execution mode requires ONLY implementing `BaseExecutionMode`. |
| **INV-06** | **Empirical Fact Verification First** | Never assume undocumented API fields, exact historical launch dates, prize-tier match rules, machine/ball-set availability, or ball color mappings from memory. Stage 0 MUST run live probes and record verified ground truth in `data/reports/verified_facts.json`. |
| **INV-07** | **Deterministic Reproducibility** | Every stochastic run (Placebo generation, Importance Sampling, Monte Carlo baseline, Portfolio optimization) MUST accept an explicit `random_seed` logged in the run manifest and Commit-Reveal ledger. |
| **INV-08** | **Honest Probabilistic Reporting** | Never label Wheeling as an EV-increasing mechanism (it shapes variance/hit-tier distribution only). Never claim structural filters (e.g., excluding consecutive runs) raise raw hit probability; classify them explicitly as `CROWD_AVOIDANCE_EV` or `USER_PREFERENCE_FILTER` constraints. |
| **INV-09** | **No Silent Degradation** | Filter starvation, missing metadata eras, ROC-date parse warnings, or capability mismatches (e.g., draw-order plugin invoked on `kr_lotto645`) MUST emit explicit structured status flags (`SKIPPED_CAPABILITY`, `DEGRADED_METADATA`, `STARVATION_WARN`, `BURN_IN_PENDING`), never silent zeros. |
| **INV-10** | **Documentation-Before-Code Governance** | Any architectural shift, new mode, schema change, or bugfix that alters contracts MUST update the corresponding `docs/0X_*.md` file AND append an entry to `docs/ADR_LOG.md` before or alongside code edits. |

---

## 3. CANONICAL DOCUMENTATION MAP (THE 10-FILE SSOT + LIVING DOCS)

| File Path | Domain & Responsibility | Primary Consumers |
| :--- | :--- | :--- |
| `docs/00_MASTER_INDEX_AND_GOVERNANCE.md` | Project Constitution, 10 Invariants, Anti-Drift Protocol, AI Role Boundaries, Document Map | All Humans & AI Sessions |
| `docs/01_SYSTEM_ARCHITECTURE_AND_MODES.md` | Dual-Core 7-Layer Blueprint, 5 Execution Modes, Parallel DAG Engine, Directory Tree, `GameSpec` & Plugin SDK Contracts | Architect AI, Antigravity |
| `docs/02_DATA_ENGINEERING_AND_CANONICAL_SCHEMA.md` | 3-Game 20-Year Multi-Source Ingestion, Live Fact-Probe Checklist, DuckDB/SQLite & Exhaustive Combination Parquet Schema, 8 QA Gates | Data Engineer / Antigravity |
| `docs/03_TRUTH_CORE_NULL_LAB_AND_RNG_AUDIT.md` | Placebo Pipeline, Signal-Injection Power Test, FDR, Log-Loss, Bayes Factor, Empirical Bayes $\tau^2$, e-process/SPRT/CUSUM/Pettitt, NIST RNG, Noise Baselines | Quant / Statistician AI, Antigravity |
| `docs/04_CROWD_EV_AND_DECONVOLUTION_MATH.md` | 1st–5th+ Tier Poisson/NB2 Regression, 4th/5th-Tier Number Popularity Deconvolution (Ridge/ElasticNet/GLM), 3-Class Auto/Manual Elasticity, Split-Payout Formula, Counterfactual ROI | Quant / EV Modeler, Antigravity |
| `docs/05_ANALYTICAL_PLUGINS_CATALOG_PART1.md` | Probability Calibration, Core Lifecycle, Survival Hazard, Cold Cutoff, Record-Proximity Bounce, Calendar Resonance, Generalized K-Order Recursive Meta-Rank ("3x Twist") | Strategy Architect, Antigravity |
| `docs/06_ANALYTICAL_PLUGINS_CATALOG_PART2.md` | 2D Multi-Grid Geometry, Temporal Overlay, Spatial Potential Field, Co-Occurrence Graph, Taiwan Suite, Bonus Spillover, Financial Indicators, Macro Markov, Delta, Generalized `(d,k)` AP & Entropy Filters, Panel Logistic & Orthogonality Audit | Strategy Architect, Antigravity |
| `docs/07_GENERATOR_WHEELING_AND_COMMIT_LEDGER.md` | Mixture Importance Sampling (ES/Gumbel-Top-K), Diversity (Ticket/Hamming/Jaccard) Optimizer, Covering Wheel $L(v,k,t\text{-if-}m)$, SHA-256 Commit-Reveal Ledger, 9-Section Explainability Report Schema | Application Engineer, Antigravity |
| `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md` | Stage 0–5 Phased Delivery Plan, Exit Criteria, Zero-Lookahead Mutation Tests, Performance Budgets, Anti-Detour Debugging Protocol | QA Auditor AI, Antigravity |
| `docs/09_AI_HANDOFF_AND_ANTIGRAVITY_PROMPTS.md` | Copy-Ready Stage Prompts for Antigravity, Future-Session Architect/Researcher AI Onboarding Prompt | User, Next-Session AI, Antigravity |
| `docs/ADR_LOG.md` | Append-Only Architecture Decision Records (`ADR-001`..`ADR-005`) | All Humans & AI Sessions |
| `docs/PROJECT_STATE.yaml` | Machine-Readable Stage, Gate & Ledger Checkpoint | Automation, AI Sessions |
| `docs/rfcs/RFC-000_TEMPLATE.md` | Standardized RFC Template for New Plugins, Modes, or Games | Future Sessions, User |

---

## 4. ANTI-DRIFT & ANTI-DETOUR PROTOCOL (FOR DEBUGGING & MULTI-SESSION WORK)

When an error occurs during coding or a new AI session starts:
1. **Mandatory Context Reload:** Any new AI session or coding agent MUST read `docs/00_MASTER_INDEX_AND_GOVERNANCE.md`, `docs/01_SYSTEM_ARCHITECTURE_AND_MODES.md`, `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md`, `docs/PROJECT_STATE.yaml`, and `docs/ADR_LOG.md` (plus the specific `0X` doc for the active stage) BEFORE proposing edits.
2. **Scope Fence During Bugfixing:** When fixing a bug in Module X, do NOT refactor interfaces in `src/core/`, bypass `HistoricalView`, hardcode a game-specific workaround, or weaken a QA test. Fix root causes inside the bounded module; if an architectural contract truly needs revision, write an ADR first.
3. **State Checkpoint File (`docs/PROJECT_STATE.yaml`):** Tracks `active_stage` (0..5), `completed_gates` (list of verified QA reports), `verified_facts_path`, `holdout_vault_opened`, `open_issues`, `active_experiments`, `registered_plugins_count`, and `last_commit_ledger_hash`.
4. **Role & Language Separation Rule:**
   - **Architect / Auditor / Researcher AI (Gemini / Next-Session AI):** Designs, audits QA reports, evaluates statistical rigor, researches new web/academic methods, writes RFCs & English Execution Specs. Does NOT directly write throwaway unreviewed patches.
   - **Execution / Engineering Agent (Antigravity):** Implements code strictly per `docs/01`–`docs/08`, runs automated tests & QA gates, generates structured audit artifacts, and reports back without altering system invariants.
   - **Language Protocol:** Respond to the user in **Korean**; write Markdown specs, RFCs, code, and commands destined for Antigravity in **English**.
