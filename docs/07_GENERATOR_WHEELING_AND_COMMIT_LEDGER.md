# 07_GENERATOR_WHEELING_AND_COMMIT_LEDGER.md
**Document Role:** Complete Specification for Layer 6 Portfolio Generation & Integrity — Mixture Distribution Importance Sampling (Efraimidis-Spirakis / Gumbel-Top-K), Portfolio Diversity Optimization (Ticket/Hamming/Jaccard), Combinatorial Covering Wheeling $L(v, k, t\text{-if-}m)$, Tamper-Evident SHA-256 Pre-Draw Commit-Reveal Ledger, and 9-Section Deep Reasoning Explainability Report Schema.  
**Version:** v1.1 (Audited 2026-12-21)

---

## 1. MIXTURE DISTRIBUTION IMPORTANCE SAMPLER (`src/generator/importance_sampler.py`)

### 1.1 Why Greedy "Top-N Tickets" Is Flawed
1. **Cluster Collapse:** Top 5 highest-scoring tickets almost always differ by only 1 ball — creating extreme correlated bust risk across a ticket budget.
2. **Algorithmic Herd Risk:** If multiple users run similar Anti-Crowd heuristics and pick deterministic Top-1, they recreate a brand-new crowd collision on that exact ticket!

### 1.2 Exact Entropy-Controlled Mixture Distribution Over the Exhaustive Table
Score every valid combination $c \in \Omega_{\text{valid}}$ (after optional `hard_exclude` filters and `soft_penalty` multipliers $s_{\text{filt}}(c) \in (0, 1]$) across three orthogonal, YAML-weighted components:
1. **Core 1 Anti-Crowd EV Component ($p_{\text{ev}}$):** $p_{\text{ev}}(c) \propto \big(\text{JackpotLift}(c, t)\big)^{\tau_{\text{crowd}}} \cdot s_{\text{filt}}(c)$
2. **Core 2 User Hypothesis Component ($p_{\text{hyp}}$):** Aggregate active scorers into normalized $U_t(c) \in [0, 1]$ -> $p_{\text{hyp}}(c) \propto \exp\!\big(\tau_{\text{hyp}} \cdot U_t(c)\big) \cdot s_{\text{filt}}(c)$
3. **Uniform Entropy Anchor ($p_{\text{unif}}$):** $p_{\text{unif}}(c) = \frac{1}{|\Omega_{\text{valid}}|}$

$$P_{\text{mix}}(c, t) = w_{\text{ev}} \cdot p_{\text{ev}}(c) + w_{\text{hyp}} \cdot p_{\text{hyp}}(c) + w_{\text{rand}} \cdot p_{\text{unif}}(c), \qquad w_{\text{ev}} + w_{\text{hyp}} + w_{\text{rand}} = 1$$

*(Mode mapping: `MODE_A` sets `w_hyp=0`; `MODE_B` sets `w_ev=0`; `MODE_C` blends all three! For `tw_superlotto638`, Zone 1 streams over `2.76M` main Parquet rows and Zone 2 computes an exact independent 8-way mixture $p_{Z2}(b)$.)*

### 1.3 Entropy Budget, Effective Pool Size & Exact Weighted Streaming Sampling
Compute exact Shannon Entropy and **Effective Ticket Pool Size ($N_{\text{eff}}$)**:
$$H(P_{\text{mix}}) = -\sum_{c \in \Omega_{\text{valid}}} P_{\text{mix}}(c)\ln P_{\text{mix}}(c), \qquad N_{\text{eff}} = \exp\!\big(H(P_{\text{mix}})\big)$$
Emit `CONCENTRATION_COLLAPSE_WARN` if temperature collapses $N_{\text{eff}} < 10,000$ tickets.

**Exact Chunked Weighted Sampling Without Replacement (Single $O(|\Omega|)$ Pass, Bounded RAM — `ADR-004`):**
Stream Parquet chunks (`500k–1M` rows/chunk), draw deterministic seeded uniform $v_c \sim \text{Uniform}(0, 1)$ (clamped away from exact `0.0` / `1.0`), and retain the top $C_{\text{pool}}$ rows (e.g., `5,000` tickets) using either algebraically identical key:
- **Efraimidis-Spirakis Log-Key:** $\ln K_c = \frac{\ln v_c}{P_{\text{mix}}(c)}$ (always $< 0$; select largest / closest to `0`).
- **Gumbel-Top-K Key (Numerically Preferred in Log-Space):**
  $$G_c = \ln P_{\text{mix}}(c) - \ln(-\ln v_c) = -\ln\!\left(-\ln K_c\right)$$
Because $x \mapsto -\ln(-x)$ is strictly increasing on $(-\infty, 0)$, sorting by $G_c$ descending produces the **exact identical** weighted-without-replacement Plackett-Luce ordering as Efraimidis-Spirakis without ever dividing by tiny probabilities $P_{\text{mix}}(c) \approx 10^{-8}$! *(Verified in Python unit checks.)*

---

## 2. PORTFOLIO DIVERSITY & COMBINATORIAL COVERING WHEELING (`src/generator/portfolio_optimizer.py`)

**Mandatory `INV-08` Label:** Both diversification and wheeling carry `justification_tag = VARIANCE_SHAPING_ONLY`. They **DO NOT increase expected value (EV) or total expected prize sum**; they strictly reshape **variance and hit-tier distribution**.

### 2.1 Mode 1 — Diversified Portfolio Selection (Overlap / Hamming / Jaccard)
For two $k$-number tickets $c_i, c_j$ sharing overlap $s = |c_i \cap c_j|$:
- `ticket_distance` (ball swaps needed) $= k - s$
- `binary_hamming_distance` (flipped bits in binary mask) $= 2(k - s)$
- `jaccard_similarity` $J(c_i, c_j) = \frac{s}{|c_i \cup c_j|} = \frac{s}{2k - s}$

Constraints: `max_pairwise_overlap <= o_max` (default `2` for $B \le 10$), `J <= J_max`, per-number exposure cap $\le \lceil \rho_{\max} \cdot B \rceil$ (default `0.45`, prevents busting the entire budget on 1 ball), and stratified Zone-2 balance (`tw_superlotto638`, $B \ge 8$).  
**Solver:** Multi-start Greedy Max-Min + 2-opt Swap Local Search maximizing $\sum_{i=1}^B \ln P_{\text{mix}}(c_i) - \lambda_{\text{div}} \sum_{i<j} \text{overlap}(c_i, c_j)^2$.

### 2.2 Mode 2 — Generalized Combinatorial Covering Wheel $L(v, k, t\text{-if-}m)$
From a candidate subset $V \subset \{n_{\min}..n_{\max}\}$ of size $v$ (e.g., `10..18`, selected via ensemble rank or user manual lock-ins), construct $B$ tickets $\mathcal{T} = \{T_1, \dots, T_B\} \subset \binom{V}{k}$ such that for EVERY $m$-subset $S \in \binom{V}{m}$, at least one ticket $T_i$ satisfies $|T_i \cap S| \ge t$. *(Classical covering design $C(v, k, t)$ is the special case $m = t$.)*

- **Schönheim Theoretical Lower Bound (for $m = t$):**
  $$L(v, k, t) = \left\lceil \frac{v}{k} \left\lceil \frac{v-1}{k-1} \cdots \left\lceil \frac{v-t+1}{k-t+1} \right\rceil \cdots \right\rceil \right\rceil$$
  *(Exact verified bounds: $L(7,4,3)=11$, $L(12,6,3)=14$, $L(10,6,4)=19$, $L(12,6,4)=36$. Warn immediately whenever requested budget $B < L(v, k, t)$, making `100%` guarantee mathematically impossible, and optimize maximum coverage % instead!)*
- **Hybrid Set-Cover Solver:**
  1. Stage 1: Greedy Set-Cover picking the ticket covering the maximum count of uncovered $m$-subsets (tie-breaking by highest $P_{\text{mix}}(T)$).
  2. Stage 2: Simulated Annealing / Swap Refinement minimizing uncovered $m$-subsets; once `100%` coverage is achieved (if $B$ permits), maximize $\sum_{T \in \mathcal{T}} \text{JackpotLift}(T)$ while maintaining `100%` guarantee.
- **Exact Coverage Verification Certificate:** Enumerate all $\binom{v}{m}$ subsets using `uint64` bitmask popcount (exact up to `500,000` subsets; Monte Carlo fallback only above that), explicitly stamped `VARIANCE_SHAPING_ONLY`. *(Illustrative format: `Wheel: v=12, k=6, target=3-if-3, B=14 tickets -> 3-subset coverage = XX.XX% (covered/220) | Note: VARIANCE_SHAPING_ONLY`.)*

---

## 3. CRYPTOGRAPHIC SHA-256 PRE-DRAW COMMIT-REVEAL LEDGER (`src/generator/commit_ledger.py`)

Append-only, hash-chained pre-draw prediction log (`data/ledger/commit_ledger.jsonl`) eliminating hindsight bias forever.

```json
{
  "ledger_version": "1.1",
  "entry_id": "20261226_kr_lotto645_mode_c_001",
  "entry_type": "COMMIT",
  "prev_entry_hash": "a3f9c100000000000000000000000000000000000000000000000000000009be",
  "commit_timestamp_utc": "2026-12-26T08:15:00Z",
  "draw_cutoff_utc": "2026-12-26T11:00:00Z",
  "is_strictly_pre_draw": true,
  "game_id": "kr_lotto645",
  "target_official_draw_id": "1256",
  "mode_id": "MODE_C",
  "git_commit_sha": "7d81f2a...",
  "experiment_config_sha256": "e41b90...",
  "data_snapshot_sha256": "b912c0...",
  "master_random_seed": 2026122601,
  "privacy_mode": "PLAINTEXT",
  "payload_salt_sha256": null,
  "prediction_payload_sha256": "9c2e44...",
  "predicted_prob_vector_sha256": "11ab7f...",
  "tickets": [
    {
      "ticket_idx": 1,
      "main": [3, 14, 22, 34, 39, 44],
      "secondary": null,
      "predicted_crowd_multiplier": 0.34,
      "predicted_lambda_co_winners": 4.42,
      "predicted_jackpot_lift_ratio": 1.384,
      "predicted_ev_lift_pct": 38.4
    }
  ],
  "entry_hash": "sha256(canonical_json(entry_without_entry_hash))"
}
```
- **Canonical Serialization:** `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")`.
- **Optional Blind Commit (`SALTED_HASH`):** For public sharing before draws, commits `SHA256(salt + canonical_tickets)` pre-draw and reveals `(salt, tickets)` in the post-draw `REVEAL` entry.
- **Chain Integrity Checker (`verify_ledger`):** Re-hashes every record from Genesis (`prev_entry_hash = "GENESIS"`) to tip and asserts `commit_timestamp_utc < draw_cutoff_utc` (`is_strictly_pre_draw == true`) before allowing scoring.
- **Automated Post-Draw Reveal (`REVEAL_SCORE`):** Logs exact match count per ticket, prize tier won, real split-adjusted payout (adding `+1` to real winner count ONLY on pari-mutuel tiers!), **predicted vs. realized Crowd Multiplier** (calibrating Core 1 Crowd-EV), **Log-Loss $\Delta\text{Bits}$** vs. uniform $p_0$, and cumulative **Ledger Z-Score vs. `10,000` paired random portfolios**.

---

## 4. DEEP REASONING EXPLAINABILITY REPORT SCHEMA (`src/generator/explainability.py`)

Every generation run (`MODE_A`, `MODE_B`, `MODE_C`) outputs BOTH JSON (`prediction_report_{game}_{draw}_{mode}.json`) AND Markdown (`prediction_report_{game}_{draw}_{mode}.md`) containing **9 mandatory sections**:

1. **Header, Provenance & Honest Baseline Banner:** Game, target draw ID, draw date, mode, run seed, config hash, commit entry hash, active `era_regime`, latest verified RNG Watchdog status (`GREEN/AMBER/RED`), and exact **Theoretical Noise Baseline Table** (`docs/03` §4.2).
2. **Executive Portfolio Table (All $B$ Tickets):** `# | Main Balls | Secondary | Sum | AC | Odd:Even | Crowd Mult (M) | Expected λ | Jackpot EV Lift | Universe Crowd Percentile | Hybrid Score | Entropy/LZ`.
3. **Portfolio Diversity & Wheeling Certificate:** $N_{\text{eff}}$, pairwise overlap / ticket-distance / binary-Hamming / Jaccard matrices, single-number exposure histogram, and exact Wheel Coverage Table (`VARIANCE_SHAPING_ONLY`).
4. **Per-Number Multi-Plugin Attribution Matrix:** Rows = selected unique numbers; columns = every active plugin's normalized score `[0..1]`, calibrated probability $p_t(n)$, **Core 1 Deconvolved Popularity $\hat{\gamma}_n$**, and **Null Lab $p_{\text{placebo}}$ flag** (`SIGNAL_FDR` vs `NOISE_INDISTINGUISHABLE`).
5. **Recursive Meta-Rank Lineage Trace ("3x Twist" Audit):** Exact chain across all configured windows (`W=50, 100, 150, 200, 250`): `n -> L1 Rank (Freq) -> L2 Rank (L1 Slot Hit%) -> L3 Rank (L2 Slot Hit%) | Consensus Score | Level-1 Slot Chi2/Perm p-val | Kendall's τ decay`.
6. **Absence Lifecycle, Hazard & Record-Proximity Panel:** `Current Gap | Mean Gap (Emp vs Geom) | Delay Ratio | Historical Max Gap (so far) | Record Proximity % | Episode Bounce Rate vs Geom Null | Cold Cutoff Status | Weibull κ`.
7. **2D Slip Matrix Temporal Overlay Visualization (ASCII Grid + JSON Matrix):** Official slip grid encoding `C` (Overlap Core), `S` (Single Hit), `H` (Void Boundary Halo), `V` (Deep Void), picked ticket markers `[n]`, excess potential $\tilde{\Phi}_t$, centroid shift vector, and Bonferroni Moran's I p-value.
8. **Structural Filter Waterfall & Justification Tag Audit:** `Filter Name | Mode | Individual Pass % | Cumulative Pass % | Remaining Combos | Starvation Warning | justification_tag`.
9. **Reality Check & Scientific Summary Footer:** Out-of-sample Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Uniform, $p_{\text{placebo}}$, Panel Gatekeeper verdict, **Estimated Absolute EV per Ticket** (honest reminder of statutory ~50%/55% payout ratio vs. rollover break-even), and Commit Ledger hash link.
