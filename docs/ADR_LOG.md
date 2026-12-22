# ADR_LOG.md — Architecture Decision Records
(Append-only. Never delete prior ADRs; mark superseded ones with `Status: Superseded by ADR-XXX`.)

## ADR-001: Dual-Core Architecture (Truth & EV Core + Hypothesis Sandbox)
- **Date:** 2026-12-21 | **Status:** Accepted
- **Context:** Strict statistical critics warn against 40+ plugin overfitting, while user wants rich creative exploration (3x meta-rank, 2D overlay, record proximity, custom ideas).
- **Decision:** Decouple Core 1 (Null Lab, RNG Audit, Crowd-EV, Panel Gatekeeper) and Core 2 (unrestricted plugin sandbox), forcing every Core 2 experiment to report Placebo Null comparisons alongside results.
- **Consequences:** Preserves maximum analytical breadth while eliminating silent overfitting and false EV claims.

## ADR-002: Factored Storage for Dual-Pool `tw_superlotto638`
- **Date:** 2026-12-21 | **Status:** Accepted
- **Context:** Full cross-product `C(38,6) * 8 = 22,085,448` rows wastes 8x RAM/disk despite independent pools.
- **Decision:** Store `2,760,681` Zone-1 rows in Parquet and score `8` Zone-2 values independently, multiplying probabilities exactly at sampling time.

## ADR-003: Single-Stage Compressed Slot Test Alongside K-Order Recursive Meta-Rank
- **Date:** 2026-12-21 | **Status:** Accepted
- **Context:** Pure random Level-1 rank slots all have `p = k/N`; Level 2/3 re-ranking risks amplifying noise.
- **Decision:** Retain full user-requested K-order recursive rank (`K=1..5`) while mandating unbiased tie-breaking (`average_bucket` / `recency_break` / `random_seeded_break`), strict `< u` alignment, Laplace smoothing, and a companion Level-1 Chi2 + Permutation slot-uniformity diagnostic.

## ADR-004: Gumbel-Top-K Exact Weighted Sampling & `uint64` Bitmask Vectorization
- **Date:** 2026-12-21 | **Status:** Accepted
- **Context:** Naive Efraimidis-Spirakis `ln(v_c) / P_mix(c)` risks numerical instability with tiny probabilities (`~1e-8`); Python set ops bottleneck Exhaustive scans and Wheel verification.
- **Decision:** Use algebraically equivalent Gumbel-Top-K (`ln P_mix(c) - ln(-ln v_c)`) for streaming weighted-without-replacement sampling, and encode every main combination (`N <= 64`) in a single `uint64` bitmask inside the Exhaustive Parquet and FeatureCache.

## ADR-005: Locked Holdout Vault & Beta-Binomial Universal e-process
- **Date:** 2026-12-21 | **Status:** Accepted
- **Context:** Repeated tuning across 30+ plugins leaks test performance, and naive betting martingales violate non-negativity outside `[-p0, 1-p0]`.
- **Decision:** Lock final `H_lock` draws (`200` KR / `300` TW) in `configs/holdout_vault.yaml` with append-only access logging, and default continuous weekly RNG monitoring to the exact closed-form Beta-Binomial mixture e-process.

## ADR-006: v1.2 Hardening — Pool-Level e-process, Strict OOT Crowd-EV Wiring, Fail-Closed Ledger & Purpose-Split QA Gates
- **Date:** 2026-12-22 | **Status:** Accepted
- **Context:** Two independent architectural & statistical audits of the v1.1 baseline surfaced 8 code bugs (`BUG-01..08`) and critical statistical/operational calibration gaps: synthetic Taiwan sales fallbacks (`P0-01`), under-sampled/uncalibrated Power Gate (`P0-02`), unadjusted pool multiplicity & sticky historical e-process alarms (`P0-03`, `BUG-06`), low-resolution Placebo FDR (`P0-04`, `BUG-07`), ApEn discrete median-tie bias (`BUG-05`), in-sample `sum_deconv_gamma` leakage into Tier-1 GLM (`BUG-02`), disconnected Crowd GLM with hardcoded cultural priors contradicting KR empirical deconvolution (`BUG-03`), broken auto-reveal draw ID format (`BUG-01`), and wheel/ComboScorer dispatch defects (`BUG-04`).
- **Decision:**
  1. **Fail-Closed Ledger & Exact Draw Schedule:** Compute exact next official draw IDs (`"1256"`, ROC `YYYNNN` rollover) and exact UTC sales cutoffs from `GameSpec.draw_cutoff_schedule`; refuse post-draw commits, duplicate reveals, draw-ID mismatches, and tampered ledgers with non-zero exit codes, recording real `git rev-parse HEAD`, DB/Parquet manifest SHA-256, and runtime env hash.
  2. **Zero Synthetic Sales Leakage & Purpose-Split QA:** Block synthetic `total_combinations * 2.5` sales fallbacks in production `MODE_A`, `MODE_C`, and `MODE_E` (emitting `CROWD_EV_UNAVAILABLE_DEGRADED_METADATA` or auto-zeroing `w_ev=0.0` in `MODE_C`); split QA readiness into `data_integrity_pass`, `draw_order_ready`, `crowd_ev_ready`, and `equipment_audit_ready`.
  3. **Strict Out-of-Time Crowd-EV Wiring:** Compute expanding-window `< t` deconvolved `gamma_n` before fitting Tier-1 NB2 GLM, validate deconvolution strictly Out-of-Time (75/25 chronological split + bootstrap SEs), and feed the unified calibrated NB2+Deconv model directly into `importance_sampler.py` and `counterfactual_roi.py` with zero hardcoded cultural magic numbers.
  4. **Pool-Level Multiplicity-Adjusted Watchdog & Calibrated RNG Audit:** Evaluate Watchdog alerts via the exact Global Pool Mixture e-process $\bar{E}_t = \frac{1}{N}\sum_{n=1}^N E_t^{(n)}$ (preserving $\mathbb{E}_{H_0}[\bar{E}_\tau]\le 1$) and Bonferroni single-ball thresholds, tracking `current_e`, `historical_supremum_e`, and a rolling recent-era e-process; fix ApEn discrete ties using exact symmetric mean $\mu_S$ with `B=200` lottery-null calibration; enforce formal `n_trials=1000` Power Gate (`POWERED_FOR_15PCT` iff Bonferroni power >= 0.80 at +15% realized marginal lift); and add `B=1000` + parallel End-to-End Placebo with global 3-game BH-FDR.
- **Consequences:** Eliminates all silent operational bugs, synthetic EV contamination, target leakage, and false statistical alarms while preserving the Locked Holdout Vault (`holdout_vault_opened: false`).
