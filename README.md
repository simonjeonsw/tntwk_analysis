# LOTTO-ANALYTICS-OS — Dual-Core Multi-Lottery Analytics OS (v1.2 Hardened)

**Project Codename:** `LOTTO-ANALYTICS-OS` (Parameterized Multi-Lottery Dual-Core Analytics, Crowd-EV & Hypothesis Sandbox OS)  
**Target Games:** `kr_lotto645` (KR 6/45), `tw_biglotto649` (TW 6/49), `tw_superlotto638` (TW 6/38 + 1/8)  
**Version / Date:** v1.2 (2026-12-22 — Hardening Sprint: Fail-Closed Ledger, OOT Crowd-EV Wiring, Pool-Level e-process & Calibrated Null Lab)

## Installation & Quick CLI Usage

```powershell
# 1. Create virtual environment & install core + dev dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Run full automated regression test suite
.\.venv\Scripts\python.exe -m pytest -q

# 3. Run Stage 1 Ingestion & Purpose-Split QA Gates (G1-G8)
.\.venv\Scripts\python.exe -m src.ingestion.run_stage1_ingest
.\.venv\Scripts\python.exe -m src.qa.contract_gate

# 4. Run Core 1 Truth & Crowd-EV Audit (Stage 2) and Core 2 Benchmark (Stage 3)
.\.venv\Scripts\python.exe -m src.truth_core.run_stage2_audit
.\.venv\Scripts\python.exe -m src.backtest.run_stage3_benchmark --mode formal

# 5. Run Operational CLI Modes (A-E), Watchdog, Ledger Verification & Stage 5 Weekly Cycle
.\.venv\Scripts\python.exe -m src.modes.cli watchdog
.\.venv\Scripts\python.exe -m src.modes.cli run-preset configs/experiments/preset_hybrid_balanced.yaml --commit
.\.venv\Scripts\python.exe -m src.modes.cli verify-ledger
.\.venv\Scripts\python.exe -m src.modes.cli weekly-cycle --preset configs/experiments/preset_hybrid_balanced.yaml

# 6. Build AI Source & Audit Handoff Bundle (.txt)
.\.venv\Scripts\python.exe scripts/build_bundle.py
```

## Documentation & SSOT Quick Start

1. Unzip this package directly into your repository root (or copy `docs/` into `lottery_analytics_os/docs/`).
2. Read `docs/00_MASTER_INDEX_AND_GOVERNANCE.md` and `docs/PROJECT_STATE.yaml`.
3. Copy **Stage 0 Prompt** from `docs/09_AI_HANDOFF_AND_ANTIGRAVITY_PROMPTS.md` (§1.1) into your **Antigravity coding agent**.
4. After each stage's `HARD STOP`, hand the generated QA/report artifacts back to your **Architect AI** (use the Onboarding Prompt in `docs/09` §2 when starting a new session) before authorizing the next stage.

## Package Inventory (14 Standalone Files)

| Path | Description |
| :--- | :--- |
| `README.md` | Quick-start guide, inventory & v1.1 audit changelog |
| `docs/00_MASTER_INDEX_AND_GOVERNANCE.md` | Project Constitution, 10 Invariants (`INV-01..INV-10`), Drift Prevention & Role Boundaries |
| `docs/01_SYSTEM_ARCHITECTURE_AND_MODES.md` | Dual-Core 7-Layer Blueprint, 5 Parallel Modes, Repo Tree, `GameSpec` & 6 SDK Contracts |
| `docs/02_DATA_ENGINEERING_AND_CANONICAL_SCHEMA.md` | Stage 0 Live Fact Probes, Multi-Source Reconciliation, DB & Exhaustive Parquet Schemas, 8 QA Gates |
| `docs/03_TRUTH_CORE_NULL_LAB_AND_RNG_AUDIT.md` | Null Lab (Placebo, Power/MDE, FDR, Log-Loss, BF, $\tau^2$), e-process/SPRT/CUSUM/Pettitt, NIST RNG, Verified Noise Tables |
| `docs/04_CROWD_EV_AND_DECONVOLUTION_MATH.md` | Split-Payout Formula, Poisson/NB2 GLM, 4th/5th-Tier Deconvolution, 3-Class Auto/Manual Bayes Model, Counterfactual ROI |
| `docs/05_ANALYTICAL_PLUGINS_CATALOG_PART1.md` | Probability Calibration, Lifecycle/Hazard/Cold Cutoff, Record-Proximity Bounce, Calendar Resonance, K-Order Recursive Meta-Rank |
| `docs/06_ANALYTICAL_PLUGINS_CATALOG_PART2.md` | 2D Multi-Grid Geometry, Temporal Overlay & Potential Field, Graph/PMI, Taiwan Suite, Bonus, Tech Indicators, Macro Markov, Delta, AP `(d,k)` & Entropy Filters, Panel Gatekeeper, Orthogonality, Bandit |
| `docs/07_GENERATOR_WHEELING_AND_COMMIT_LEDGER.md` | Mixture Importance Sampling (ES/Gumbel-Top-K), Diversity & Covering Wheel $L(v,k,t\text{-if-}m)$, SHA-256 Commit Ledger, 9-Section Report |
| `docs/08_EXECUTION_ROADMAP_AND_QA_GATES.md` | Stage 0–5 Roadmap, Exit Criteria, Automated Contract Tests, Budgets, Anti-Detour Protocol |
| `docs/09_AI_HANDOFF_AND_ANTIGRAVITY_PROMPTS.md` | Copy-Ready Stage 0–5 Antigravity Prompts + Future-Session AI Onboarding Prompt |
| `docs/ADR_LOG.md` | Standalone Append-Only Architecture Decision Records (`ADR-001` to `ADR-005`) |
| `docs/PROJECT_STATE.yaml` | Standalone Machine-Readable Stage & Gate Checkpoint |
| `docs/rfcs/RFC-000_TEMPLATE.md` | Standalone RFC Template for Adding New Plugins, Modes, or Lottery Games |

## v1.1 Comprehensive Audit Changelog (Fixes & Improvements Over Draft v1.0)
1. **Markdown Code Fence Repairs:** Resolved all broken/prematurely-closed nested fences across `01`, `05`, `07`, `08`, and `09`. Outer fences enclosing Markdown prompts in `docs/09` now strictly use 4 backticks, and standalone YAML/Markdown files (`ADR_LOG.md`, `PROJECT_STATE.yaml`, `RFC-000_TEMPLATE.md`) were separated out cleanly.
2. **Efraimidis-Spirakis / Gumbel-Top-K Fix (`docs/07` §1.3):** Corrected typo `ln(-ln v_c) / 1` to the exact Efraimidis-Spirakis log-key `ln(v_c) / P_mix(c)` and exact algebraically identical Gumbel-Top-K log-space key `ln P_mix(c) - ln(-ln v_c)` (verified identical full ranking in Python).
3. **Anytime-Valid e-process Non-Negativity Fix (`docs/03` §3.1):** Added the mandatory non-negativity domain `lambda in [-p0, 1 - p0]` to the bounded betting martingale and added the exact closed-form **Beta-Binomial Universal Mixture e-process** as default.
4. **Numerically Verified Noise Baselines (`docs/03` §4.2):** Fixed `tw_superlotto638` Zone-2 expected max gap (`~45.0` single / `~60.6` overall, correcting draft `~43.2` / `~58.8`), fixed TW Z1 rolling-100 display rounding (`8–23`), added **Bonferroni-adjusted single-ball MDE (80% power)** across all games, and explicitly distinguished completed `gap >= 30` episodes (`102.5` in KR) vs. pooled draw-number state exposures (`~769`, SE `±1.23%p`; exact bin `g=30` SE `±3.40%p`).
5. **Bayes Factor & Empirical Bayes Precision (`docs/03` §2.2–2.3):** Added finite-population negative-correlation factor `(N-k)/(N-1)` caveat for `BF_10` (exact for `k=1` Zone 2) and verified `V_null = p0(1-p0)/T * N/(N-1)` via simulation (`5.905e-4` vs `5.909e-4`).
6. **Pettitt & FFT Formula Clarifications (`docs/03` §3.2–3.3, `docs/06` E4):** Added explicit `U_{t,T}` definition and `min(1.0, ...)` cap on Pettitt p-value; separated NIST DFT amplitude threshold `sqrt(T * ln(1/0.05))` from normalized periodogram power peak threshold `~ln(T/2)`.
7. **Deconvolution & 3-Class Manual Share Upgrades (`docs/04` §4–5):** Added sparse-tier L2 Poisson GLM option, verified exact KR 3rd/4th/5th-tier log-noise SDs (`1.866% / 0.271% / 0.067%` at `100M` tickets), upgraded Auto/Manual model to the exact 3-class simplex `(auto, semi_auto, manual)`, and explicitly protected fixed-prize tiers from pari-mutuel `+1` winner dilution in Counterfactual ROI.
8. **Episode Deduplication & Strict `< u` Meta-Rank Alignment (`docs/05` A4, C1):** Enforced episode-level first-entry deduplication and right-censoring exclusion in `RecordProximityAnalyzer`; enforced strict `< u` historical mapping and Laplace smoothing (`alpha_0`) on sparse tie buckets in `RecursiveMetaRankScorer`.
9. **Modular Arithmetic, Distance & Wheel Corrections (`docs/06` E2.3, `docs/07` §2):** Fixed unambiguous 1-based `BanLu` wrap formula `((x - 1 ± c) mod N) + 1`; explicitly separated `ticket_distance = k - s` vs. `binary_hamming_distance = 2(k - s)`; verified exact Schönheim bounds (`L(7,4,3)=11, L(12,6,3)=14, L(10,6,4)=19, L(12,6,4)=36`) and corrected the illustrative wheel example label.
10. **RFC Heading Fix & Cross-Document Reconciliation (`docs/08` §0, `docs/09` §3):** Fixed `<Title / Game Mode New Plugin of>` typo -> `<Title of New Plugin / Mode / Game>`, reconciled helper paths (`power_validator.py`, `calibration.py`, `DeltaSystemScorer`, `holdout_vault.yaml`, `registry_inventory.py`), and verified every internal `docs/0X` reference.
