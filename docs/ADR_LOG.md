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
