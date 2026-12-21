# 03_TRUTH_CORE_NULL_LAB_AND_RNG_AUDIT.md
**Document Role:** Complete Mathematical & Engineering Specification for **Core 1 (Truth Core)** — Null Lab (Placebo Pipeline, Signal-Injection Power Test, Multiple Testing Control, Proper Scoring Rules, Bayesian Model Comparison, Empirical Bayes $\tau^2$), Sequential Anytime-Valid Monitoring (e-process, SPRT, CUSUM, Pettitt), RNG Audit Battery (NIST/Diehard, Lag Overlaps, Mutual Info, Equipment & Taiwan High-Power Audits), and Numerically Verified Multi-Game Noise Baseline Reference Tables.  
**Version:** v1.1 (Audited & Numerically Verified 2026-12-21)

---

## 1. NULL LAB: ANTI-OVERFITTING & SCIENTIFIC VALIDATION ENGINE (`src/truth_core/null_lab/`)

Core 1 exists to answer one ruthless question for every strategy, plugin, and hyperparameter preset in Core 2:
> *"Does this pattern reflect a genuine non-random signal, or does the exact same pipeline hallucinate the exact same apparent lift on pure synthetic random data?"*

### 1.1 Placebo Pipeline (`placebo_generator.py`)
- **Mechanism:** Given any `GameSpec` and real history of length $T$, generate $B_{\text{placebo}}$ (default `50` for fast iteration, `200` for formal audit) completely independent **Synthetic Uniform Null Histories** matching exact game rules:
  - Exact same draw count $T$ and exact same calendar dates `draw_date[1..T]` (crucial so `CalendarResonanceScorer` runs identically on Placebo!).
  - Uniform sampling without replacement from `[min_num..max_num]` (plus independent uniform `1..8` for `tw_superlotto638` Zone 2, and uniform random permutation for `main_nums_draw_order` when `has_draw_order == true`).
  - Deterministic seed hierarchy: `seed_b = SHA256_int(master_seed, game_id, "placebo", b)`.
- **Parallel Evaluation Rule:** Every Core 2 strategy or tournament preset is executed identically on the **1 Real Stream** and all **$B_{\text{placebo}}$ Synthetic Streams**.
- **Phipson-Smyth Placebo Empirical p-value:** For any higher-is-better metric $M$ (e.g., Walk-Forward Log-Loss $\Delta\text{Bits}$, strategy return; negate $M$ for lower-is-better metrics like Brier score):
  $$p_{\text{placebo}} = \frac{1 + \sum_{b=1}^{B_{\text{placebo}}} \mathbb{I}\!\left(M_{\text{placebo}}^{(b)} \ge M_{\text{real}}\right)}{1 + B_{\text{placebo}}}$$
  If a complex plugin (e.g., 3x Recursive Meta-Rank) appears to gain +5% on Real data *and* also appears to gain +5% on Placebo data, $p_{\text{placebo}} \approx 0.50$ immediately exposes **look-ahead leakage or selection overfitting**.

### 1.2 Signal-Injection Power Test (`power_validator.py`)
To verify that Null Lab is not "blind" and to measure the **Minimum Detectable Effect (MDE)** at 80% statistical power ($\alpha = 0.05$) for each game's real sample size $T$:
- Inject controlled synthetic anomalies of relative magnitude $\delta \in \{+1\%, +3\%, +5\%, +8\%, +15\%, +25\%\}$ into synthetic histories of length $T$:
  1. **Single-Ball Weight Bias:** One number $n^*$ has sampling weight $(1 + \delta)$ relative to others.
  2. **Zone-2 Bias (`tw_superlotto638`):** One Zone-2 ball (`1..8`) has probability $p^* = \frac{1}{8}(1 + \delta)$ (remaining 7 balls scaled uniformly to sum to $1 - p^*$).
  3. **Positional Draw-Order Bias (`tw_biglotto649`, `tw_superlotto638`):** Ball $n^*$ has elevated drop probability at `draw_position == 1`.
  4. **Lag-1 Carryover Bias:** Prior draw numbers receive relative weight $(1 + \delta)$ on draw $t$.
- **Output:** Power Curve table `Detection_Rate(test, game, T, delta)` and exact `MDE_80%`. If a test cannot detect even a 10% injected bias at sample size $T$, Core 1 explicitly flags that test as `UNDERPOWERED_AT_CURRENT_T`.

### 1.3 Multiple-Testing Control, Purged CV & Locked Holdout Vault (`multiple_testing.py`)
1. **Benjamini-Hochberg FDR ($q$-value):**
   Whenever $m$ hypotheses are evaluated across plugins, rolling windows (`50, 100, 150, 200, 250`), recursion depths, or thresholds, sort raw p-values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$ and compute adjusted $q$-values:
   $$q_{(i)} = \min_{j \ge i} \left( \min\!\left(1,\; \frac{m \cdot p_{(j)}}{j}\right) \right)$$
   A discovery is flagged statistically notable ONLY if $q < \alpha_{\text{FDR}}$ (default `0.05`).
2. **Bonferroni Correction for Structured Families:** Used for tightly grouped parallel tests (e.g., $G=5$ alternative 2D grid projections in Moran's I: $\alpha_{\text{adj}} = \alpha / G$).
3. **Purged & Embargoed Walk-Forward Split:** Because features use rolling windows up to $W_{\max}$ (e.g., `250` draws) and meta-rankers use cascaded windows ($W + W_{\text{meta1}} + W_{\text{meta2}}$), train/validation fold boundaries MUST enforce an embargo gap $E \ge W_{\max}$ when comparing tuned hyperparameters across folds.
4. **Strictly Locked Holdout Vault (`ADR-005`):** Reserve the final $H_{\text{lock}}$ draws (default `200` draws for KR 6/45, `300` for TW games) in a **Read-Locked Holdout Vault** (`configs/holdout_vault.yaml`). All exploratory tuning happens strictly on `1..(T - H_lock)`. The Vault is opened **at most ONCE per frozen strategy version**, with every Vault access permanently logged in `data/ledger/holdout_access_log.jsonl` to prevent repeated peeking.

---

## 2. PROPER SCORING RULES & BAYESIAN TRUTH METRICS

### 2.1 Composite Bernoulli Log-Loss & Information Bit Gain (`scoring_rules.py`)
Counting "how many of my Top 6 picks hit" has massive discrete variance. All `BaseNumberScorer` plugins MUST emit a calibrated marginal probability vector $\mathbf{p}_t = (p_t(1), \dots, p_t(N))$ satisfying $\sum_{n=1}^{N} p_t(n) = k$ and $p_t(n) \in [\epsilon, 1-\epsilon]$ ($\epsilon = 10^{-6}$), evaluated via **Composite Bernoulli Pseudo-Log-Likelihood** against binary draw vector $y_t(n) \in \{0, 1\}$:

$$\text{LL}_t(\mathbf{p}_t) = \sum_{n=1}^{N} \Big[ y_t(n)\ln p_t(n) + (1 - y_t(n))\ln(1 - p_t(n)) \Big]$$

The uniform baseline assigns $p_0 = k/N$ to every number, yielding constant $\text{LL}_0 = k\ln(k/N) + (N-k)\ln(1 - k/N)$.  
**Information Bit Gain per Draw ($\Delta \text{Bits}_t$):**
$$\Delta \text{Bits}_t = \frac{\text{LL}_t(\mathbf{p}_t) - \text{LL}_0}{\ln 2}$$
- $\Delta \text{Bits} = 0.000$: Zero information gained over uniform randomness.
- $\Delta \text{Bits} < 0$: Model is actively worse than uniform (overconfident noise).
- $\Delta \text{Bits} > 0$ with significant paired bootstrap / Diebold-Mariano 95% CI above 0 AND $p_{\text{placebo}} < 0.05$: Genuine predictive information.
- Secondary proper scoring rules: **Brier Score** $\text{BS}_t = \frac{1}{N}\sum_{n=1}^{N}(p_t(n) - y_t(n))^2$ and 10-bin Calibration Reliability Error (ECE).

### 2.2 Bayesian Model Comparison (`bayesian_tests.py`)
Compare $H_0$ (**Uniform IID:** $\theta_n = 1/N$) vs. $H_1$ (**Biased Symmetric Dirichlet-Multinomial:** $\boldsymbol{\theta} \sim \text{Dirichlet}(\alpha, \dots, \alpha)$) over observed total draw counts $\mathbf{c} = (c_1, \dots, c_N)$ with total selections $M = \sum_{n=1}^N c_n = T \cdot k$:

$$\text{BF}_{10}(\alpha) = N^{M} \cdot \frac{\Gamma(N\alpha)}{\Gamma(M + N\alpha)} \prod_{n=1}^{N} \frac{\Gamma(c_n + \alpha)}{\Gamma(\alpha)}$$

- **Exactness & Finite-Population Note:** Exact for single-pick independent pools (`tw_superlotto638` Zone 2, $k=1$). For $k$-without-replacement main pools ($k=6$), it acts as a composite pseudo-Bayes-Factor; within-draw negative correlation slightly reduces sampling variance by $\frac{N-k}{N-1}$ (e.g., `39/44 = 0.886` for KR 6/45), so calibrate borderline values against `B_placebo` synthetic runs.
- Evaluate across a grid of concentration priors $\alpha \in \{1, 10, 50, 200\}$ (weak to subtle bias) and report $\log_{10}(\text{BF}_{10})$. Small/noisy datasets naturally favor $H_0$ ($\text{BF}_{10} < 1$), preventing false bias alarms.

### 2.3 Empirical Bayes Shrinkage & True Variance Component $\hat{\tau}^2$ (`bayesian_tests.py`)
Given observed appearance rates $\hat{p}_n = c_n / T$ (each with marginal variance $v_0 = \frac{p_0(1-p_0)}{T}$):
- Observed cross-number variance: $S^2 = \frac{1}{N-1}\sum_{n=1}^N (\hat{p}_n - p_0)^2$.
- Exact expected value of $S^2$ under pure without-replacement uniform draws:
  $$V_{\text{null}} = \mathbb{E}_{H_0}[S^2] = \frac{p_0(1-p_0)}{T} \cdot \frac{N}{N-1}$$
  *(Verified via Monte Carlo: KR 6/45, $T=200$, simulated mean $S^2 = 5.905\times 10^{-4}$ vs. exact $V_{\text{null}} = 5.909\times 10^{-4}$, vs. unadjusted $5.778\times 10^{-4}$.)*
- **Estimated True Between-Number Variance Component ($\hat{\tau}^2$):** $\hat{\tau}^2 = \max\!\left(0,\; S^2 - V_{\text{null}}\right)$.
- **Empirical Bayes Shrunk Estimate:**
  $$\hat{p}_n^{\text{EB}} = p_0 + \left(\frac{\hat{\tau}^2}{\hat{\tau}^2 + V_{\text{null}}}\right)(\hat{p}_n - p_0)$$
- **Diagnostic Verdict:** When $\hat{\tau}^2 = 0$, the shrinkage factor is `0.000`, proving that observed differences between the "hottest" and "coldest" numbers are statistically indistinguishable from pure sampling variance.

---

## 3. SEQUENTIAL ANYTIME-VALID MONITORING & RNG AUDIT BATTERY (`src/truth_core/rng_audit/`)

Powers **`MODE_D` (RNG Watchdog)** every week without falling victim to peeking/p-hacking.

### 3.1 Anytime-Valid e-processes / Test Martingales (`sequential_monitors.py`)
Unlike p-values (which break under continuous weekly peeking), an **e-process** $\{E_t\}_{t \ge 1}$ satisfies $\mathbb{E}_{H_0}[E_\tau] \le 1$ at **any data-dependent stopping time $\tau$** (Ville's Inequality: $P_{H_0}(\sup_t E_t \ge 1/\alpha) \le \alpha$).

Two strictly non-negative exact constructions are implemented:
1. **Bounded Betting Martingale** (STRICT non-negativity domain: $\lambda \in [-p_0,\; 1 - p_0]$):
   $$E_t^{(n)} = \int_{-p_0}^{1-p_0} \prod_{s=1}^{t} \left(1 + \lambda \cdot \frac{y_s(n) - p_0}{p_0(1-p_0)}\right) d\pi(\lambda)$$
   *(Default betting support: discrete uniform grid within `[-0.5*p0, +0.5*p0]` so every single factor stays strictly $> 0.5$.)*
2. **Closed-Form Beta-Binomial Universal Mixture e-process (Default per `ADR-005`):**
   Let $c_t(n) = \sum_{s=1}^t y_s(n)$ and symmetric Beta prior $\text{Beta}(a, b)$ centered at $p_0$ ($a = \kappa p_0,\; b = \kappa(1 - p_0)$, default $\kappa = 20$):
   $$E_t^{(n)} = \frac{B(a + c_t(n),\; b + t - c_t(n)) / B(a, b)}{p_0^{c_t(n)} (1 - p_0)^{t - c_t(n)}}$$
   Strictly positive, exact martingale under $H_0$, zero grid-tuning fragility!

- **Watchdog Alert Thresholds (Valid Forever):**
  - `GREEN`: $\max_n E_t^{(n)} < 10$
  - `AMBER`: $10 \le \max_n E_t^{(n)} < 100$ (investigate equipment / era)
  - `RED`: $\max_n E_t^{(n)} \ge 100$ (Type-I error $\le 1\%$ across infinite weekly checks!)

### 3.2 SPRT, Tabular CUSUM & Pettitt Structural Change-Point Detection
1. **SPRT:** Tracks cumulative log-likelihood ratio $\Lambda_t = \sum_{s=1}^t \ln \frac{P(y_s \mid p_1)}{P(y_s \mid p_0)}$ against preset target bias $p_1 = p_0(1 \pm \delta)$ with Wald bounds $A = \ln\frac{1-\beta}{\alpha}$, $B = \ln\frac{\beta}{1-\alpha}$.
2. **Tabular CUSUM (Regime Drift Detector):** For each number $n$ and macro metric (draw sum, mean):
   $$C_t^+ = \max\!\big(0,\; C_{t-1}^+ + (z_t - k_{\text{slack}})\big), \qquad C_t^- = \max\!\big(0,\; C_{t-1}^- + (-z_t - k_{\text{slack}})\big)$$
   Flags undocumented physical changes (ball set replacement, machine recalibration).
3. **Pettitt Non-Parametric Change-Point Test (1979):**
   $$U_{t,T} = \sum_{i=1}^{t} \sum_{j=t+1}^{T} \text{sgn}(x_i - x_j), \qquad K_T = \max_{1 \le t < T} |U_{t,T}|, \qquad p \approx \min\!\left(1.0,\; 2\exp\!\left(\frac{-6 K_T^2}{T^3 + T^2}\right)\right)$$
   Cross-references detected shift draw $t^*$ against documented `era_regimes`.

### 3.3 NIST SP 800-22 / Diehard-Adapted RNG Audit Battery (`nist_battery.py`)
1. **Per-Number & Pooled Wald-Wolfowitz Runs Test:** Tests independence of hit/miss sequences.
2. **Serial & Pair Uniformity ($\chi^2$ + Monte Carlo Exact):** Tests uniformity of all $\binom{N}{2}$ pairs and consecutive 2-draw transitions.
3. **Approximate Entropy (ApEn, $m=2$):** Quantifies pattern regularity across bit/number streams.
4. **NIST DFT Spectral Test (Amplitude):** Flags anomaly if fraction of positive-frequency magnitudes $|S_j|$ below threshold $\sqrt{T \ln(1/0.05)} \approx \sqrt{2.9957\,T}$ deviates significantly from `95%`.
5. **Birthday Spacings Test (Marsaglia Diehard):** Maps sorted draw combination IDs onto $[0, \binom{N}{k}-1]$ and tests whether sorted inter-draw spacings follow a Poisson collision distribution.
6. **Maurer's Universal Statistical Test:** Tests compressibility of the concatenated bit-encoded draw history.

### 3.4 Lag 1–5 Hypergeometric Overlap & Miller-Madow Mutual Information (`lag_overlap.py`)
1. **Exact Lag-$L$ Overlap ($L \in \{1, 2, 3, 4, 5\}$):**
   $$P(X = x) = \frac{\binom{k}{x}\binom{N-k}{k-x}}{\binom{N}{k}}$$
   Evaluated via Chi-Square goodness-of-fit against exact expectations.
2. **Miller-Madow Bias-Corrected Mutual Information:**
   $$\hat{I}_{\text{MM}}(X_t; X_{t-L}) = \hat{I}_{\text{MLE}}(X_t; X_{t-L}) - \frac{\hat{m}_{XY} - \hat{m}_X - \hat{m}_Y + 1}{2(T - L)}$$
   Applied to discretized macro states (sum decile, odd-count, centroid quadrant, Zone-2 ball) benchmarked against permutation nulls.

### 3.5 High-Power Physical Audits (Equipment Stratification & Taiwan Zone-2 / Draw-Order)
1. **Equipment-Stratified Audit (`equipment_audit.py`):** When `has_equipment_metadata == true`, stratify draws by `machine_id` (1–3) and `ball_set_id` (1–5) and run Chi-Square homogeneity + Two-Way ANOVA on draw mean/variance to isolate hardware anomalies.
2. **Taiwan Zone-2 High-Power Audit (`tw_superlotto638`, `1..8`):** With only $N=8$ outcomes ($df=7$ vs $df=44$ in KR 6/45), omnibus Chi-Square and Bonferroni-adjusted single-ball MDE (`±21.4% rel` vs KR `±29.6% rel`) make Zone 2 the highest-sensitivity physical RNG probe in the system.
3. **Taiwan Draw-Order Positional Audit (`tw_biglotto649`, `tw_superlotto638`):** Tests the $N \times k$ contingency table `(number × drop_position 1..k)` for positional bias (e.g., ball weight/paint imbalance causing heavier balls to drop earlier or later).

---

## 4. EXACT THEORETICAL NOISE BASELINE REFERENCE TABLES (`noise_baselines.py`)

**Mandatory Report Header Rule:** Every Phase 2+ analytical or backtest report auto-computes and displays this exact Noise Baseline Banner for the active `GameSpec` and exact sample size $T$.

### 4.1 Closed-Form Reference Formulas (Parameterized for any $N, k, T$)
- Single-number hits: $p_1 = k/N$, $\mu_1 = T p_1$, $\sigma_1 = \sqrt{T p_1(1-p_1)}$.
- Pairwise co-hits ($P = \binom{N}{2}$): $p_2 = \frac{k(k-1)}{N(N-1)}$, $\mu_2 = T p_2$, $\sigma_2 = \sqrt{T p_2(1-p_2)}$, expected false $|z|>2$ pairs $\approx 0.0455 \cdot P$.
- Triplet co-hits ($R = \binom{N}{3}$): $p_3 = \frac{k(k-1)(k-2)}{N(N-1)(N-2)}$, $\mu_3 = T p_3$, $\sigma_3 = \sqrt{T p_3(1-p_3)}$.
- Mean absence gap (failures before next hit): $\mu_{\text{gap}} = \frac{1-p_1}{p_1}$.
- Expected longest absence gap ($M = T p_1$, $q = 1-p_1$, $\gamma \approx 0.5772$):
  $$\mathbb{E}[G_{\max,\text{single}}] \approx \frac{\ln(T p_1) + \gamma}{-\ln(1-p_1)} - 0.5, \qquad \mathbb{E}[G_{\max,\text{all }N}] \approx \frac{\ln(N T p_1) + \gamma}{-\ln(1-p_1)} - 0.5$$
- Expected count of **completed gap episodes** $\ge g$ across all $N$ numbers: $T k (1-p_1)^g$.
- Expected total draw-number **state exposures** sitting at gap $\ge g$ (pooled): $\frac{T k (1-p_1)^g}{p_1} = T N (1-p_1)^g$.

### 4.2 Numerically Verified Reference Table (Illustrative 2026 Horizons)

| Noise Baseline Metric (Pure Random Null) | KR Lotto 6/45<br>($N=45, k=6, T=1250$) | TW Big Lotto 6/49<br>($N=49, k=6, T=2300$) | TW Super Lotto Z1<br>($N=38, k=6, T=1950$) | TW Super Lotto Z2<br>($N=8, k=1, T=1950$) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Combinations** | `8,145,060` | `13,983,816` | `2,760,681` (×8 = `22.09M`) | `8` |
| **Single-Number Total Hits ($\mu \pm 2\sigma$)** | `166.7 ± 24.0` (`143–191`) | `281.6 ± 31.4` (`250–313`) | `307.9 ± 32.2` (`276–340`) | `243.8 ± 29.2` (`215–273`) |
| **Rolling 100-Draw Hits ($\mu \pm 2\sigma$)** | `13.3 ± 6.8` (`7–20`) | `12.2 ± 6.6` (`6–19`) | `15.8 ± 7.3` (`8–23`) | `12.5 ± 6.6` (`6–19`) |
| **Pairs Count & Expected Co-hits ($\mu \pm \sigma$)** | `990` pairs (`18.9 ± 4.3`) | `1,176` pairs (`29.3 ± 5.4`) | `703` pairs (`41.6 ± 6.4`) | N/A |
| **False-Positive $|z|>2$ Pairs by Chance** | **~45 pairs** | **~54 pairs** | **~32 pairs** | N/A |
| **Triplets Count & Expected Co-hits ($\mu$)** | `14,190` (`1.76`) | `18,424` (`2.50`) | `8,436` (`4.62`) | N/A |
| **Lag-1 Overlap Exact PMF (0 / 1 / 2 / 3+)** | `40.06% / 42.41% / 15.15% / 2.38%` | `43.60% / 41.30% / 13.24% / 1.86%` | `32.82% / 43.77% / 19.54% / 3.87%` | `87.50% / 12.50%` |
| **Mean Absence Gap ($\mu_{\text{gap}}$)** | `6.50` draws | `7.17` draws | `5.33` draws | `7.00` draws |
| **E[Max Gap per Number] / E[Max Overall]** | `~39.3` / `~65.9` draws | `~47.1` / `~76.9` draws | `~36.2` / `~57.4` draws | `~45.0` / `~60.6` draws |
| **Completed Gaps $\ge 30$ (Pooled State Exp.)** | `~102.5` (`~769` draws, SE `±1.23%p`; exact `g=30` SE `±3.40%p`) | `~274.2` (`~2,239` draws) | `~67.5` (`~428` draws) | `~35.5` (`~284` draws) |
| **Unadjusted Single-Ball MDE (80% Power)** | `±2.69%p` (`20.2%` rel.) | `±1.91%p` (`15.6%` rel.) | `±2.31%p` (`14.6%` rel.) | `±2.10%p` (`16.8%` rel.) |
| **Bonferroni Single-Ball MDE ($\alpha=0.05/N$)** | `±3.94%p` (`29.6%` rel.) | `±2.82%p` (`23.0%` rel.) | `±3.35%p` (`21.2%` rel.) | **`±2.68%p` (`21.4%` rel.)** |
