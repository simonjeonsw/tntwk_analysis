# 06_ANALYTICAL_PLUGINS_CATALOG_PART2.md
**Document Role:** Full Mathematical & Parameter Specification for **Core 2 (Hypothesis Sandbox) Analytical Plugins — Part 2** and Cross-Core Integration Engines: Group D (2D Multi-Grid Geometry, Spatial Autocorrelation, Temporal Overlay & Potential Field), Group E (Co-Occurrence Network, Taiwan Suite, Bonus Spillover, Financial Technical Indicators, Macro Phase Markov, Delta System), Group F (Generalized `(d,k)` AP, Entropy/LZ76 Complexity & Structural Filters with Starvation Guard), and Group G (Unified Panel Logistic Gatekeeper, ML Permutation-Null Guard, Strategy Orthogonality Audit, and Online Bandit Meta-Weighter).  
**Version:** v1.1 (Audited 2026-12-21)

---

## 1. PLUGIN GROUP D: 1D/2D SPATIAL GEOMETRY, AUTOCORRELATION & TEMPORAL OVERLAY

### Plugin D1: `MultiGridGeometryScorer` (`src/strategies/plugins/spatial_geometry.py`)
- **Plugin ID:** `spatial_geometry_v1` | **Category:** `COMBO_SCORER` | **Justification Tag:** `CROWD_AVOIDANCE_EV` *(dual-annotated as `STATISTICAL_SIGNAL_HYPOTHESIS` when evaluated in Null Lab)*
- **Design Note:** Physical balls do not know their printed slip coordinates; 2D geometry serves primarily as a **human marking-habit probe** (Core 1 Crowd-EV) and secondarily as a testable spatial-artifact hypothesis (Core 2).
- **Parameterized Grid Projections (`src/features/grid_projector.py`):**
  1. `official_slip`: Native slip layout (KR `7x7`, TW649 `7x7`, TW638 `6x7` main + `2x4` Z2).
  2. `col_width_k`: Rectangular grids of width $c \in \{5, 6, 7, 9, 10\}$ (`col10` aligns identical last digits / `同尾` vertically).
  3. `ulam_spiral`: Numbers `1..N` mapped outward in a counter-clockwise integer spiral (radial vs. edge clustering).
- **Single-Draw Geometric Metrics:** Empty rows/cols, max density in row/col/diagonal (`max_collinear`), centroid $\bar{\mathbf{x}}_t = (\frac{1}{k}\sum c_i, \frac{1}{k}\sum r_i)$ & inter-draw shift vector $\Delta \bar{\mathbf{x}}_t = \bar{\mathbf{x}}_t - \bar{\mathbf{x}}_{t-1}$ (distance + compass angle), Convex Hull Area $A_{\text{hull}}(c)$ (Andrew's monotone chain; `0` if collinear), Minimum Spanning Tree (MST) Euclidean length $L_{\text{MST}}(c)$, and **D4 Symmetry-Invariant Canonical Shape Motif Hash** (lexicographically smallest bitmap across 4 rotations × 2 reflections: `L-cluster`, `2x2 block`, `T-triad`, `diagonal-3`).
- **Spatial Autocorrelation Tests (Bonferroni-Corrected Across $G$ Projections, $\alpha_{\text{adj}} = \alpha / G$):**
  1. **Binary Join-Count (BB / BW / WW):** Queen-8 contiguity adjacency $W = [w_{ij}]$ over $M$ valid cells ($S_0 = \sum_{i,j} w_{ij}$):
     $$\text{BB} = \frac{1}{2}\sum_{i,j} w_{ij} x_i x_j, \qquad \text{BW} = \frac{1}{2}\sum_{i,j} w_{ij} (x_i - x_j)^2, \qquad \mathbb{E}_{H_0}[\text{BB}] = \frac{S_0}{2} \cdot \frac{k(k-1)}{M(M-1)}$$
  2. **Moran's I (Cumulative / Rolling Frequency Heatmaps):**
     $$I = \frac{M}{S_0} \cdot \frac{\sum_{i,j} w_{ij}(f_i - \bar{f})(f_j - \bar{f})}{\sum_i (f_i - \bar{f})^2}, \qquad \mathbb{E}_{H_0}[I] = -\frac{1}{M - 1}$$
     Evaluated via 999-iteration spatial label permutation test per projection, Bonferroni-adjusted across all $G$ projections.

### Plugin D2: `TemporalOverlayAndPotentialFieldScorer` (`src/strategies/plugins/temporal_overlay.py`)
- **Plugin ID:** `temporal_overlay_potential_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS`
- **YAML Parameters:** `grid_name: "official_slip"`, `overlay_windows: [3, 5, 10, 15]`, `neighborhood: "queen8" | "rook4"`, `potential_decay_lambda: 0.25`, `potential_sigma_dist: 1.25`, `potential_mode: "repulsion" | "attraction" | "contour_band"`, `target_contour_quantile: 0.50`.
- **K-Draw Temporal Overlay 4-State Topological Classifier:** Stack draws $[t-K..t-1]$ -> $O_K(r,c) = \sum_{s=t-K}^{t-1} y_s(\text{num}(r,c))$:
  1. **`overlap_core`:** $O_K(r,c) \ge 2$
  2. **`single_hit`:** $O_K(r,c) = 1$
  3. **`void_boundary` (Halo):** $O_K(r,c) = 0$ AND $\ge 1$ valid neighbor has $O_K \ge 1$
  4. **`deep_void` (Empty Island):** $O_K(r,c) = 0$ AND all valid neighbors have $O_K = 0$
  Track strictly point-in-time exposure-normalized hit rate $\hat{p}(\text{state})$ vs. $p_0 = k/N$ via Chi-Square.
- **Boundary-Normalized 2D Spatial Potential Field:**
  $$\Phi_t(\mathbf{x}_n) = \sum_{s=t-K_{\max}}^{t-1} e^{-\lambda (t-1-s)} \sum_{j \in c_s} \exp\!\left(-\frac{\|\mathbf{x}_n - \mathbf{x}_j\|_2^2}{2\sigma^2}\right)$$
  $$\Phi_{\text{unif}}(\mathbf{x}_n) = p_0 \sum_{s=t-K_{\max}}^{t-1} e^{-\lambda (t-1-s)} \sum_{m=1}^{N} \exp\!\left(-\frac{\|\mathbf{x}_n - \mathbf{x}_m\|_2^2}{2\sigma^2}\right), \qquad \tilde{\Phi}_t(\mathbf{x}_n) = \frac{\Phi_t(\mathbf{x}_n)}{\Phi_{\text{unif}}(\mathbf{x}_n)}$$
  *(Dividing by $\Phi_{\text{unif}}$ removes corner/border edge bias!)* Modes: `repulsion` ($-\tilde{\Phi}$), `attraction` ($+\tilde{\Phi}$), `contour_band` ($-|\tilde{\Phi} - q_{\text{target}}|$).

---

## 2. PLUGIN GROUP E: GRAPH NETWORKS, TAIWAN SPECIALIZED SUITE, TECHNICAL INDICATORS & MACRO MARKOV

### Plugin E1: `CoOccurrenceNetworkScorer` (`src/strategies/plugins/cooccurrence_graph.py`)
- **Plugin ID:** `cooccurrence_network_v1` | **Category:** `COMBO_SCORER` (also emits `NUMBER_SCORER` node-centrality vector) | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS`
- **YAML Parameters:** `window: int | "ALL"`, `min_pair_support: int`, `pmi_smoothing: float`, `enable_triplets: bool`, `enable_apriori: bool`, `edge_weight_metric: "pmi" | "lift" | "log_odds"`.
- **Exact Formulas:** Smoothed pair probability $\hat{p}_{ij} = \frac{c_{ij} + \alpha}{T + \alpha / p_2}$ ($p_2 = \frac{k(k-1)}{N(N-1)}$); $\text{Lift}_{ij} = \hat{p}_{ij} / p_2$; $\text{PMI}_{ij} = \ln(\text{Lift}_{ij})$; Binomial $z_{ij} = \frac{c_{ij} - T p_2}{\sqrt{T p_2(1-p_2)}}$ with **Benjamini-Hochberg FDR $q$-values** across all $\binom{N}{2}$ pairs.
- **Mandatory Noise Baseline Guardrail:** Report banner MUST state expected chance $|z|>2$ pairs (~45 KR, ~54 TW649, ~32 TW638 Z1).
- **Graph & Apriori Analytics:** Positive-PMI weighted graph PageRank, Eigenvector/Closeness Centrality, Louvain clusters, Anti-Affinity repulsion pairs ($c_{ij} \ll T p_2$), and optional 3-itemsets (`triplets`) / `A, B -> C` rules reporting `(Support, Confidence, Lift, FDR-q)`.

### Plugin E2: `TaiwanPatternSuite` (`src/strategies/plugins/taiwan_suite.py`)
Modular bundle of 5 sub-plugins, **strictly capability-gated via `GameSpec.capabilities` (`INV-09`)**:
1. **`DrawOrderPositionalScorer` (`tw_draw_order_v1`):** Requires `has_draw_order == true` (`SKIPPED_CAPABILITY` on `kr_lotto645`). Drop-order slots `pos 1..k` (`頭球`–`尾球`), per-position lag-1 delta $\Delta_p = n_{t,p} - n_{t-1,p}$, and global $N \times k$ Chi-Square contingency test (`p_value`, Cramér's $V$, FDR cell residuals).
2. **`TuoPaiCoTriggerScorer` (`tuopai_cotrigger_v1` — `拖牌`):** Works on all 3 games (+ positional-trigger mode when `has_draw_order == true`). Smoothed lagged conditional probability for $\ell \in \{1, 2, 3\}$:
   $$\hat{P}(B_t \mid A_{t-\ell}) = \frac{c(A_{t-\ell}, B_t) + \alpha p_0}{c(A_{t-\ell}) + \alpha}, \qquad \text{Lift}_{A \to B}^{(\ell)} = \frac{\hat{P}(B_t \mid A_{t-\ell})}{p_0}$$
   Optional 2-ball co-trigger `(A1, A2)_{t-1} -> B_t` guarded by `min_trigger_count >= 15`.
3. **`BanLuGridRuleMiner` (`banlu_miner_v1` — `版路`):** Unambiguous 1-based modular arithmetic scan (guaranteed inside `[1..N]`):
   $$n^*_t = \Big(\big(x_{t-\ell_1, p_1} - 1 \pm c_1\big) \bmod N\Big) + 1$$
   (plus optional 2-term modular sums). **Mandatory Anti-Data-Mining Safeguard:** Every rule MUST be validated out-of-sample *after* discovery, reporting FDR-$q$ and Placebo max-streak comparison.
4. **`CarryoverNeighborDiagonalScorer` (`taiwan_carry_diag_v1` — `重號/隣號/隔期/斜連號`):** Tracks `carryover_lag1` ($n \in c_{t-1}$), `neighbor_lag1` ($n \pm 1 \in c_{t-1}$), `skip_carryover_lag2` ($n \in c_{t-2} \setminus c_{t-1}$), and `diagonal_streak` (ascending $(n-2 \in c_{t-2} \wedge n-1 \in c_{t-1})$ or descending $(n+2 \in c_{t-2} \wedge n+1 \in c_{t-1})$, parameterized depth `diag_len >= 2`), weighted by empirical continuation rate vs. $p_0$.
5. **`Zone2DedicatedEngine` (`tw_zone2_engine_v1`):** Requires `secondary.mode == "independent_pool"` (`tw_superlotto638` only). Dedicated rolling frequency, absence gap, Weibull hazard, 8×8 lag-1 Markov matrix, and high-power `df=7` uniformity audit on Zone 2 (`1..8`).

### Plugin E3: `BonusSpilloverScorer` (`src/strategies/plugins/bonus_spillover.py`)
- **Plugin ID:** `bonus_spillover_v1` | **Category:** `NUMBER_SCORER` | **Requires:** `secondary.mode == "same_pool_bonus"` (Active on `kr_lotto645` & `tw_biglotto649`; `SKIPPED_CAPABILITY` on `tw_superlotto638`).
- Measures bonus-to-main promotion rate `P(n in Main_t | n == Bonus_{t-l})` and bonus `±1` neighbor gravity for lags $\ell \in \{1..5\}$ via exact Binomial test vs. $p_0 = k/N$.

### Plugin E4: `TechnicalIndicatorScorer` (`src/strategies/plugins/technical_indicators.py`)
- **Plugin ID:** `tech_indicators_v1` | **Category:** `NUMBER_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS`
- Applies financial time-series indicators to smoothed appearance density $d_s(n) = \text{EMA}_w(y(n))$:
  1. **EMA Crossover / MACD:** $\text{MACD}_t(n) = \text{EMA}_{\text{fast}}(n) - \text{EMA}_{\text{slow}}(n)$ (defaults `fast=12, slow=36`).
  2. **Wilder RSI (`14`):** Flags overbought hot / oversold cold numbers (`"mean_revert" | "trend_follow"`).
  3. **Bollinger Band %B / Z-score:** Position relative to $W$-period mean $\pm m \sigma$.
  4. **Velocity & Acceleration:** $\Delta d_t = d_t - d_{t-5}$ and $\Delta^2 d_t$.
  5. **FFT Periodicity Peak:** Compares normalized periodogram power peak $\max_f |FFT(y-\bar{y})|^2 / (T \sigma^2)$ against the white-noise extreme-value threshold $\approx \ln(T/2)$ *(distinct from the NIST DFT amplitude threshold $\sqrt{T \ln(1/0.05)}$ in `docs/03` §3.3)*.

### Plugin E5: `MacroPhaseMarkovScorer` (`src/strategies/plugins/macro_phase.py`)
- **Plugin ID:** `macro_phase_markov_v1` | **Category:** `COMBO_SCORER` | **Justification Tag:** `STATISTICAL_SIGNAL_HYPOTHESIS`
- State vector $\mathbf{s}_t = (\text{sum\_bin}, \text{ac\_bin}, \text{odd\_bin}, \text{centroid\_quadrant}, \text{carryover\_bin})$. Fits Dirichlet-smoothed 1st/2nd-order Markov transition probabilities AND **Pendulum Mean-Reversion Vector** favoring combinations pulling recent $m \in \{3, 5, 10\}$ excursion back toward theoretical equilibrium $\boldsymbol{\mu}_0$ (`"reversion" | "persistence" | "markov_mle"`).

### Plugin E6: `DeltaSystemScorer` (`delta_system_v1` inside `src/strategies/plugins/structural_filters.py`)
- **Category:** `COMBO_SCORER` | **Justification Tag:** `USER_PREFERENCE_FILTER`
- Converts sorted combo $(n_1 < \dots < n_k)$ into gap vector $(\Delta_1 = n_1,\; \Delta_2 = n_2 - n_1, \dots, \Delta_k = n_k - n_{k-1})$ and scores Empirical-Bayes smoothed log-likelihood of the delta multiset against exact universe delta frequencies (from Exhaustive Parquet).

---

## 3. PLUGIN GROUP F: GENERALIZED LOW-PROBABILITY STRUCTURAL FILTERS (`src/strategies/plugins/structural_filters.py`)

**Mandatory Intellectual Honesty Contract (`INV-08`):** Every filter carries `justification_tag = CROWD_AVOIDANCE_EV` or `USER_PREFERENCE_FILTER` (NOT hit-probability boost!). All filters support `mode: "hard_exclude" | "soft_penalty"`.

| Filter Key | Parameterized Rule | Example Caught Pattern | Theoretical Fraction Source |
| :--- | :--- | :--- | :--- |
| **`generalized_ap_filter`** | Excludes any arithmetic progression of step $d \in [d_{\min}..d_{\max}]$ (`1..10`) & length $k \ge \theta_k(d)$ | `(d=1,k=3)`: `11,12,13`; `(d=1,k=4)`: `4,5,6,7`; **`(d=2,k=3)`: `3,5,7`**; `(d=5,k=4)`: `5,10,15,20` | Exact scan on Exhaustive Parquet |
| **`consecutive_run_filter`** | Max `d=1` run length (`max_consec_run`) & max `consec_pair_count` | `1,2,3,4,5,6` or `1,2,10,11,20,21` | Exact column scan |
| **`ac_value_band`** | `min_ac <= ac_value <= max_ac` (`AC = distinct pairwise positive diffs - (k - 1)`, range `0..10` for `k=6`) | Uniform progressions (`AC=0`) / overly simple combos | Exact column scan |
| **`sum_band`** | `min_sum <= num_sum <= max_sum` (auto-scaled via `"auto_quantile"`) | Extreme low (`1..6`) or extreme high (`40..45`) sums | Exact column scan |
| **`parity_highlow_exclude`** | Excluded `(odd:even)` & `(low:high)` ratios | `6:0`, `0:6` extremes | Exact column scan |
| **`decade_section_cap`** | Max balls per `GameSpec.section_bins` & max empty bins | `11,12,14,17,18,19` | Exact column scan |
| **`same_last_digit_cap`** | `same_last_digit_max <= cap` & `last_digit_sum` band | `3, 13, 23, 33` | Exact column scan |
| **`number_theory_caps`** | Bounds on `prime`, `mult3`, `mult5`, `square`, `fibonacci`, `digit_root_sum` (`合數`) | All-prime or all-multiple-of-5 | Exact / vectorized scan |
| **`historical_match_exclude`** | Excludes candidates matching $\ge m_{\text{excl}}$ (`5` or `6`) balls with any past draw strictly in `HistoricalView(draw_seq < t)` | Repeating exact past 1st-prize winners | `uint64` bitmask popcount |
| **`complexity_entropy_band`** | Bounds on `section_shannon_entropy`, `delta_shannon_entropy`, normalized **Lempel-Ziv (LZ76) Complexity** | Continuous information-theoretic catch-all for repetitive structures | Exact column scan |

**Mandatory Filter Starvation Safeguard (`INV-09`):**
1. Log a **Filter Waterfall Table** (`Filter Name | Mode | Individual Pass % | Cumulative Pass % | Remaining Combos`) via Exhaustive Parquet scan.
2. If cumulative survival drops below `min_survival_rate` (`0.05` = 5%) OR `min_remaining_combos` (`50,000`), emit `STARVATION_WARN` and (if `auto_relax_to_soft: true`) demote the harshest lowest-EV-justification filter from `hard_exclude` to `soft_penalty`.

---

## 4. GROUP G: CROSS-CORE SCREENING, ORTHOGONALITY, ML GUARD & META-ADAPTATION

### G1. Unified Panel Logistic Gatekeeper (`src/truth_core/panel_gatekeeper.py`)
Single high-power omnibus screening test over the stacked panel `(draw t, number n)` (`~56,250` rows KR 6/45, `~112,700` TW 6/49, `~74,100` TW 6/38 Z1):
$$\text{logit}\big(P(y_{t,n} = 1)\big) = \alpha_t + \mathbf{f}_{t-1, n}^\top \boldsymbol{\theta}$$
Ingests normalized scalar features from all active Part 1 & Part 2 `BaseNumberScorer` plugins (`rolling_z`, `gap`, `delay_ratio`, `record_proximity`, `calendar_match`, `tuopai_lift`, `overlay_state_onehot`, `potential_field`, `ema_cross`, `rsi`, `bonus_spillover`, `meta_rank_l1..l3`, `deconv_gamma`). Draw intercept $\alpha_t$ is calibrated so $\sum_{n=1}^N \hat{p}_{t,n} = k$. Fit ElasticNet/L2 strictly inside purged/embargoed expanding folds; compare out-of-sample Log-Loss $\Delta\text{Bits}$ directly against `B_placebo` synthetic runs.

### G2. Optional ML Diagnostic Plugin with Permuted-Null Importance Guard
Tree/boosting (LightGBM/CatBoost) or shallow neural probes MUST run $R = 50$ shuffled-target fits (`y` randomly permuted within draws) and compute **Adjusted Importance** $= I_{\text{real}}(f) - Q_{95}(I_{\text{permuted}}(f))$. Any feature failing to exceed $Q_{95}$ of permuted noise is stamped `NOISE_IMPORTANCE`.

### G3. Strategy Orthogonality & Multicollinearity Auditor (`src/backtest/orthogonality_audit.py`)
Computes $P \times P$ cross-plugin **Spearman Rank Correlation Matrix**, per-plugin **Variance Inflation Factor (VIF)**, and **PCA Effective Rank (Participation Ratio)**:
$$r_{\text{eff}} = \frac{\left(\sum_{i=1}^P \lambda_i\right)^2}{\sum_{i=1}^P \lambda_i^2}$$
*(Example: 20 correlated plugins yielding $r_{\text{eff}} = 4.2$ provide only ~4 independent viewpoints repeated ~5× each!)* Flags any pair with $|r| > 0.70$ as `COLLINEAR_REDUNDANCY_WARN` and supports optional **Inverse-Correlation / Equal-Cluster Weighting**.

### G4. Online Bandit Meta-Weighter & Contrarian Inversion (`src/backtest/online_meta_weighter.py`)
Strictly inside Walk-Forward backtesting (`MODE_E`), optionally evolve plugin ensemble weights using **Hedge / Exponentially Weighted Forecaster**:
$$w_{t, j} \propto w_{t-1, j} \cdot \exp\!\Big(\eta \cdot \Delta\text{Bits}_{t-1, j}\Big)$$
with explicit `weight_floor`, `weight_cap`, and **`allow_contrarian_inversion: bool`** (registers shadow mirror plugin `inv_{plugin_id}` scoring `1.0 - normalized_score` for transparent Placebo comparison).
