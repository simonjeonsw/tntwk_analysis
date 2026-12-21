# 05_ANALYTICAL_PLUGINS_CATALOG_PART1.md
**Document Role:** Full Mathematical & Parameter Specification for **Core 2 (Hypothesis Sandbox) Analytical Plugins — Part 1**: Common Probability Calibration Layer, Group A (Frequency, Consecutive Streaks, Survival Hazard, Cold Cutoff, Record-Proximity Bounce), Group B (Exposure-Normalized Calendar & Lunar Resonance), and Group C (Multi-Window Generalized $K$-Order Recursive Meta-Ranking / "3x Twisted Rank" + Compressed Level-1 Slot Uniformity Test).  
**Version:** v1.1 (Audited 2026-12-21)

---

## 0. COMMON SCORE NORMALIZATION & PROBABILITY CALIBRATION LAYER (`src/strategies/calibration.py`)

Every `BaseNumberScorer` and `BaseMetaRanker` plugin computes an unscaled raw signal $s_t(n)$ for each number $n \in \{n_{\min} \dots n_{\max}\}$ in target zone (`main` or `secondary`) strictly using `HistoricalView(draw_seq < t)`. Standardized dual transform:

1. **Ensemble Score (`normalized_scores` $\in [0, 1]$):**
   Configurable via `norm_method: "minmax" | "rank_percentile" | "sigmoid_zscore"` (default: `rank_percentile` for outlier robustness).
2. **Calibrated Marginal Probability Vector (`prob_vector`, $\sum_{n=1}^N p_t(n) = k$):**
   Let $z_t(n)$ be the cross-sectional z-score of $s_t(n)$ across the $N$ numbers at draw $t$, and let $\beta_{\text{temp}} \ge 0$ be a shrinkage/temperature hyperparameter (`0` collapses to exact uniform $p_0 = k/N$):
   $$\tilde{p}_t(n) = \text{clip}\!\Big(\sigma\!\big(\text{logit}(p_0) + \beta_{\text{temp}} \cdot z_t(n) + \delta_t\big),\; \epsilon,\; 1-\epsilon\Big)$$
   where $\sigma(x) = \frac{1}{1+e^{-x}}$, $\epsilon = 10^{-6}$, and the unique scalar shift $\delta_t \in \mathbb{R}$ is solved via 1D Brent/bisection root-finding so that $\sum_{n=1}^{N} \tilde{p}_t(n) = k$. (For $k=1$ single-pick pools like TW Zone 2, this reduces to exact softmax with $\sum p = 1$.)

---

## 1. PLUGIN GROUP A: CORE FREQUENCY, STREAKS & ABSENCE LIFECYCLE (`src/strategies/plugins/lifecycle.py`)

### Plugin A1: `FrequencyAndRollingWindowScorer`
- **Plugin ID:** `freq_rolling_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS` | **Capabilities:** `[]`
- **YAML Parameters:**
  - `windows`: `list[int | "ALL"]` — default `[10, 30, 50, 100, 150, 200, 250, 500, "ALL"]`
  - `window_weights`: `list[float]` — optional weighted blend across windows
  - `ema_half_lives`: `list[int]` — default `[15, 50, 150]` ($F^{\text{ema}}_t(n) = \sum_{s < t} y_s(n) \cdot 2^{-(t-1-s)/h}$)
  - `direction`: `"hot" | "cold" | "bell_mid"` (`bell_mid` favors numbers closest to theoretical expectation $\mu_W = W p_0$)
- **Exact Formulas:** $c_{t,W}(n) = \sum_{s=t-W}^{t-1} y_s(n)$; exact Binomial Z-score $z_{t,W}(n) = \frac{c_{t,W}(n) - W p_0}{\sqrt{W p_0 (1-p_0)}}$.
- **Diagnostics Emitted:** Per-window raw hit count, Binomial z-score, Empirical Bayes shrunk rate $\hat{p}_n^{\text{EB}}$ (from Core 1), and Noise Baseline flag (`WITHIN_2SD_NOISE` vs `OUTSIDE_2SD`).

### Plugin A2: `ConsecutiveStreakTransitionScorer`
- **Plugin ID:** `streak_transition_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS` | **Capabilities:** `[]`
- **YAML Parameters:** `max_tracked_streak: 5` (buckets $s \ge 5$ together to preserve sample size), `laplace_prior_strength: 10.0`, `mode: "empirical_continuation" | "fade_long_streak" | "ride_hot_streak"`.
- **Exact Point-in-Time Mechanics:**
  Track each number's current consecutive appearance streak $s_{t-1}(n) \in \{0, 1, 2, \dots\}$ (`0` = absent in $t-1$; `1` = hit in $t-1$ only; `2` = hit in $t-2$ and $t-1$). From strictly past draws `1..t-1`, count exposures $E(s)$ and next-draw hits $H(s)$:
  $$\hat{P}(\text{Hit}_t \mid \text{Streak}_{t-1} = s) = \frac{H(s) + \alpha_0 p_0}{E(s) + \alpha_0}$$
  Emit current streak length, historical max consecutive hit streak per number, and exact lift $\hat{P}(s) / p_0$.

### Plugin A3: `SurvivalHazardAndColdCutoffScorer`
- **Plugin ID:** `survival_hazard_cutoff_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS` | **Capabilities:** `[]`
- **Answers User Questions:** *"On average how many draws must pass before reappearance?"* AND *"Above how many absent draws can a number be safely ignored (Cold Cutoff)?"*
- **YAML Parameters:** `pooling_scope: "global_pool" | "per_number_shrunk"`, `hazard_estimator: "empirical_smoothed" | "kaplan_meier" | "weibull"`, `policy_mode: "hazard_empirical" | "dead_zone_exclude" | "mean_reversion_boost"`, `cold_cutoff_type: "fixed_gap" | "empirical_quantile"`, `cold_cutoff_value: 30` (or `0.95 / 0.99`), `min_exposure_for_reliable_bin: 30`.
- **Exact Formulas:**
  1. **Current Absence Gap:** $g_{t-1}(n) \in \{0, 1, 2, \dots\}$ (`0` if hit at draw $t-1$).
  2. **Per-Number & Global Gap Summary:** Point-in-time `mean_gap`, `median_gap`, `iqr_gap`, and `delay_ratio` $= g_{t-1}(n) / \text{mean\_gap}(n)$ vs. geometric baseline $\mu_{\text{geom}} = \frac{1-p_0}{p_0}$.
  3. **Empirical Hazard Function & Wilson 95% CI:**
     $$\hat{h}(g) = \frac{\sum_{s < t} \sum_{n=1}^{N} \mathbb{I}(g_{s-1}(n) = g \;\wedge\; y_s(n) = 1)}{\sum_{s < t} \sum_{n=1}^{N} \mathbb{I}(g_{s-1}(n) = g)}$$
     Test departure from memoryless geometric hazard $h_0(g) \equiv p_0$ via Log-Rank / Chi-Square across gap strata (`0..4`, `5..10`, `11..20`, `21..29`, `30+`).
     - *Mandatory Transparency Note:* Always print exact bin exposure count AND Wilson 95% CI width (for KR 6/45 at $T=1,250$, pooled `g >= 30` has `~769` draw-number state exposures -> SE `±1.23%p`, whereas exact single bin `g = 30` has `~102.5` exposures -> SE `±3.40%p`!).
  4. **Weibull Parametric Shape Test ($\kappa$):** Fit discrete Weibull survival $S(g) = \exp\!\big(-(\frac{g+1}{\eta})^\kappa\big)$ via MLE on completed + right-censored ongoing gaps ($\kappa = 1$: memoryless; $\kappa > 1$: increasing hazard / overdue bounce; $\kappa < 1$: decreasing hazard / dead-zone cold cutoff).
  5. **Policy Execution:** `dead_zone_exclude` (sets score `0.0` / soft flag if $g > \theta_{\text{cutoff}}$); `mean_reversion_boost` (monotone in geometric tail quantile $1 - (1-p_0)^{g+1}$); `hazard_empirical` (Empirical-Bayes smoothed $\hat{h}(g_{t-1}(n))$).

### Plugin A4: `RecordProximityBounceScorer` (`RecordProximityAnalyzer`)
- **Plugin ID:** `record_proximity_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS` | **Capabilities:** `[]`
- **Answers User Question:** *"When a number approaches its own historical maximum absence gap, should we pick it before it breaks its all-time record?"*
- **YAML Parameters:** `min_burn_in_draws: 200`, `proximity_bands: [[0.70, 0.85], [0.85, 1.00], [1.00, 99.0]]`, `record_reference: "per_number_max" | "global_max" | "hybrid"`, `scoring_mode: "bounce_boost" | "empirical_band_rate" | "contrarian_fade"`.
- **Strict Point-in-Time Mechanics (`INV-02`):**
  - Let $M_{t-1}(n) = \max \{ \text{completed absence gaps of } n \text{ strictly before draw } t \}$ (if $t \le \text{min\_burn\_in\_draws}$, emit `BURN_IN_PENDING` and uniform score).
  - **Record Proximity Ratio:** $R_t(n) = g_{t-1}(n) / M_{t-1}(n)$.
  - **Episode-Level First-Entry Deduplication (Anti-Bias Rule):** When aggregating historical bounce vs. record-break rates for a band $[a, b)$, count **each continuous absence episode EXACTLY ONCE upon its first entry** into $[a, b)$ — never once per draw spent lingering inside the band! Exclude unresolved right-censored ongoing episodes at cutoff `t-1` (report their count separately).
  - **Exact Geometric Null Benchmark:** Entering at gap $g_0$ with $d = M_{t-1}(n) - g_0 + 1$ draws remaining until exceeding $M_{t-1}(n)$:
    $$P_{\text{null}}(\text{Bounce on or before } M_{t-1}) = 1 - (1 - p_0)^{d}$$
  - Compare Observed Bounce Rate vs. Mean Exact Null Benchmark (paired z-test + Placebo comparison) in reports.

---

## 2. PLUGIN GROUP B: EXPOSURE-NORMALIZED CALENDAR & LUNAR RESONANCE (`src/strategies/plugins/calendar_resonance.py`)

### Plugin B1: `CalendarResonanceScorer`
- **Plugin ID:** `calendar_resonance_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS` *(Dual-tagged `CROWD_AVOIDANCE_EV` causal instrument for Core 1)*
- **YAML Parameters:**
  - `enabled_date_rules`: subset of `["gregorian_month", "gregorian_day", "year_2digit", "month_plus_day", "abs_month_minus_day", "iso_week", "lunar_month", "lunar_day"]` (lunar via deterministic `korean_lunar_calendar` / `lunardate` library)
  - `min_exposures: 20`
  - `crowd_bridge_export: true`
- **Exact Exposure-Normalized Math:** Because `1..12` match every month, `1..28` match ~12 times/yr, `31` matches only 7 months/yr, and `32..49` never match `day`, raw counts are invalid. For rule $f$ mapping `draw_date[s]` to triggered set $A_f(s) \subseteq \{n_{\min}..n_{\max}\}$:
  $$E_f = \sum_{s=1}^{t-1} |A_f(s)|, \qquad H_f = \sum_{s=1}^{t-1} \sum_{n \in A_f(s)} y_s(n), \qquad \hat{p}_f = \frac{H_f}{E_f}, \qquad \text{Lift}_f = \frac{\hat{p}_f}{p_0}$$
  Test with exact two-sided Binomial test vs. $p_0$. Report both global rule lift AND per-number exposure-normalized rate (e.g., *"When draw day is 19, how often does 19 appear?"*). Export `is_date_match(c_t, draw_date[t])` directly to Core 1 `poisson_crowd_model.py` as a causal crowd-clustering instrument.

---

## 3. PLUGIN GROUP C: MULTI-WINDOW GENERALIZED $K$-ORDER RECURSIVE META-RANKING ("3x TWISTED RANK") (`src/strategies/plugins/recursive_meta_rank.py`)

### Plugin C1: `RecursiveMetaRankScorer` (`BaseMetaRanker`)
- **Plugin ID:** `recursive_meta_rank_v1` | **Category:** `META_RANKER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS` | **Capabilities:** `[]`
- **Design Achievement:** Implements the user's exact **"3x Twisted Rank" (다중 구간 빈도 → 1차 등수 → 2차 등수 → 3차 등수)** concept generalized to **arbitrary depth $K \in \{1..5\}$** and **extensible window arrays**, embedding unbiased tie-breaking, strict nested `< u` point-in-time alignment, Laplace smoothing for sparse buckets, and the companion **Compressed Level-1 Slot Uniformity Test (`ADR-003`)**.

#### 3.1 Parameters (YAML)
```yaml
recursive_meta_rank_v1:
  base_windows: [50, 100, 150, 200, 250]   # Extensible to any list including "ALL"
  recursion_depth: 3                        # K = 1, 2, 3, 4, or 5 (Default 3 = "3x Twist")
  meta_windows: [100, 100]                  # Length = K - 1: [W_meta1, W_meta2, ...]
  slot_laplace_alpha: 10.0                  # Beta smoothing toward p0 for sparse tie-bucket slots
  tie_breaker_policy: "average_bucket"      # "average_bucket" | "recency_break" | "random_seeded_break"
  slot_scoring_direction: "top_hit_slots"   # "top_hit_slots" | "contrarian_bottom_slots"
  multi_window_aggregator: "weighted_mean"  # "weighted_mean" | "median_rank" | "consensus_vote"
  window_weights: [0.20, 0.25, 0.20, 0.20, 0.15]
  run_compressed_slot_test: true            # Mandatory Chi2 + 1,000-perm test on Level-1 slots
```

#### 3.2 Exact Generalized Recursive Mathematical Algorithm (Zero Look-Ahead Guaranteed)
- **Cascaded Burn-In Constraint (`INV-02`):**
  $$t_{\text{burn-in}}(W, K) = W + \sum_{d=1}^{K-1} W_{\text{meta}, d} + 1$$
  *(Example: for $W=100, K=3, W_{\text{meta}}=[100, 100]$, burn-in is `301` draws — leaving `~949` leak-free evaluation draws in KR 6/45 and `~1,999` in TW 6/49.)*

- **Step 0 — Base Frequency State at Draw $s$:** $F^{(0)}_W(s, n) = \sum_{u=s-W}^{s-1} y_u(n)$.

- **Step 1 — Level-1 Ranking (`Number -> Rank Slot r_1`):** Sort $F^{(0)}_W(s, \cdot)$ descending via an unbiased `tie_breaker_policy` (**NEVER** break ties by ascending ball number `n`, which couples slot rank to number magnitude and fabricates fake signals!):
  1. **`average_bucket` (Default & Cleanest):** Numbers tied at identical frequency share a deterministic bucket rank; track **exposure-normalized Laplace-smoothed hit rate** per bucket slot so unequal bucket sizes never distort rankings.
  2. **`recency_break`:** Breaks ties by shortest `current_gap` (most recent appearance ranks higher); residual exact ties broken by deterministic hash `SHA256(seed, s, n)` -> strict 1:1 bijection.
  3. **`random_seeded_break`:** Breaks all frequency ties via deterministic `SHA256(seed, s, n)`.

- **Step $d$ ($d = 2, \dots, K$) — Recursive Meta-Slot Tracking & Re-Ranking (Strict `< u` Alignment!):**
  **CRITICAL ANTI-LEAKAGE RULE:** When accumulating past draw $u \in [s - W_{\text{meta}, d-1},\; s - 1]$, each composite map $\Phi^{(d-1)}_u(n) = \pi^{(d-1)}_u \circ \dots \circ \pi^{(1)}_u(n)$ MUST have been computed strictly from history **`< u`** (NEVER `< s`!):
  $$H^{(d-1)}(s, r_{d-1}) = \frac{\alpha_0 p_0 + \sum_{u=s-W_{\text{meta}, d-1}}^{s-1} \sum_{n: \Phi^{(d-1)}_u(n) = r_{d-1}} y_u(n)}{\alpha_0 + \sum_{u=s-W_{\text{meta}, d-1}}^{s-1} \sum_{n: \Phi^{(d-1)}_u(n) = r_{d-1}} 1}$$
  Sort slots $r_{d-1}$ descending by $H^{(d-1)}(s, r_{d-1})$ (using the same unbiased tie-breaker) to produce Level-$d$ map $\pi^{(d)}_s(r_{d-1}) = r_d$.

- **Final Inverse Mapping at Target Draw $t$ (`L_K -> ... -> L_2 -> L_1 -> Actual Number n`):**
  $$n \xrightarrow{\pi^{(1)}_t} r_1 \xrightarrow{\pi^{(2)}_t} r_2 \xrightarrow{\pi^{(3)}_t} r_3 \dots \xrightarrow{\pi^{(K)}_t} r_K$$
  Assign raw meta-score from terminal Level-$K$ empirical performance (or inverse rank $1 - \frac{r_K - 1}{N - 1}$), then aggregate across all `base_windows` via `multi_window_aggregator` for the **Multi-Window Consensus Meta-Rank Score**.

#### 3.3 Mandatory Companion Diagnostics
1. **Compressed Single-Stage Slot Uniformity Test (`ADR-003`):** Tests $H_0: \text{HitRate}(r_1) = p_0 = k/N$ across all Level-1 slots $r_1$ via **Omnibus Chi-Square** and **1,000-Iteration Permutation Test**. Prints explicit verdict: *"If Level-1 slot hit rates do not significantly differ from $k/N$ ($p_{\text{perm}} > 0.05$), Level-2 and Level-3 re-rankings operate on sampling noise."*
2. **Inter-Level Rank Turnover (Kendall's $\tau$ Decay):** Reports draw-to-draw $\tau(\pi^{(d)}_{t-1}, \pi^{(d)}_t)$ for $d = 1..K$ to quantify noise amplification.
3. **Full Explainability Lineage Table:** Example: `Number 17 | W=100: Freq=15 -> L1=Rank #6 -> L2=Rank #3 (L1#6 hit 18.0%) -> L3=Rank #1 (L2#3 hit 21.0%) | Multi-Window Consensus: 0.91 | Placebo p=0.44`.
