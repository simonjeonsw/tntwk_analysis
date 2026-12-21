# 04_CROWD_EV_AND_DECONVOLUTION_MATH.md
**Document Role:** Complete Mathematical & Modeling Specification for **Core 1 (Crowd-EV Engine)** — Multi-Tier Poisson/Negative-Binomial Popularity Regression, 4th/5th-Tier Individual-Number Popularity Deconvolution (Ridge/ElasticNet/Poisson GLM), 3-Class Auto/Semi-Auto/Manual Elasticity, Rollover Offset Dynamics, Exact Split-Payout EV Formula, and Counterfactual Real-Payout ROI Simulation.  
**Version:** v1.1 (Audited 2026-12-21)

---

## 1. THEORETICAL PREMISE & INTELLECTUAL HONESTY STATEMENT (`INV-08`)

1. **Why Winner Counts Are a Goldmine:**
   - Because each physical winning combination $c_t$ is an **unbiased random probe** drawn from the universe $\Omega$, the observed number of human winners $W_{t,r}$ across prize tiers $r \in \{1, 2, 3, 4, 5, \dots\}$ is an **unbiased empirical measurement of the human crowd's ticket-selection distribution** $q(c, t)$ at draw $t$.
2. **What Improves — and What Does NOT:**
   - Selecting unpopular combinations (`low crowd multiplier` $M(c, t) \ll 1$) does **NOT** change the raw probability of winning ($1 / |\Omega|$).
   - It strictly increases the **expected share of pari-mutuel prize pools conditioned on winning** by minimizing jackpot/2nd/3rd-tier split risk.
   - **Honest Limit Disclosure:** Because statutory lottery payout ratios are ~50% (KR) to ~55% (TW), Anti-Crowd EV optimization typically raises expected return per unit spent from e.g. `~0.50` toward `~0.60–0.85` on regular draws (exact gain depends on $S_t$ and crowd dispersion) — **still negative absolute EV** except during extreme multi-rollover jackpots where accumulated carryovers push net pool return above `1.00`. Every `MODE_A` / `MODE_C` report MUST display both **Relative EV Lift vs. Uniform (%)** and **Estimated Absolute EV per Ticket**.

---

## 2. EXACT SPLIT-PAYOUT EXPECTED SHARE FORMULA (`split_payout_ev.py`)

Let $|\Omega|$ be the total combination cardinality (`8,145,060` for KR 6/45, `13,983,816` for TW 6/49, `22,085,448` for TW 6/38), and let $S_t = \text{total\_sales\_local}_t / \text{unit\_price}(\text{game}, t)$ be the total number of tickets sold in draw $t$.

### 2.1 Crowd Multiplier & Expected Co-Winners ($\lambda$)
Define the **Crowd Popularity Multiplier** $M(c, t) > 0$ of combination $c$ relative to a uniform random ticket ($M \equiv 1.0$):
$$q(c, t) = \frac{M(c, t)}{|\Omega|}, \qquad \sum_{c \in \Omega} q(c, t) = 1$$

The expected number of **other** players holding the exact same combination $c$ in draw $t$ is:
$$\lambda(c, t) = (S_t - 1) \cdot q(c, t) \approx \frac{S_t}{|\Omega|} \cdot M(c, t) = \lambda_{\text{unif}, t} \cdot M(c, t)$$

*(Worked example for KR 6/45 at 110 billion KRW sales: $S_t = 1.1 \times 10^8$, so $\lambda_{\text{unif}, t} \approx 13.50$ co-winners on an average combo, whereas an unpopular combo with $M = 0.25$ has $\lambda \approx 3.38$ and a popular birthday/line combo with $M = 3.0$ has $\lambda \approx 40.5$.)*

### 2.2 Exact Expected Share Under Poisson Splitting
Assuming the count of competing co-winners follows $K_{\text{other}} \sim \text{Poisson}(\lambda)$:
$$\mathbb{E}\!\left[\frac{1}{1 + K_{\text{other}}}\right] = \sum_{k=0}^{\infty} \frac{1}{1+k} \frac{\lambda^k e^{-\lambda}}{k!} = \frac{e^{-\lambda}}{\lambda} \sum_{k=0}^{\infty} \frac{\lambda^{k+1}}{(k+1)!} = \frac{1 - e^{-\lambda}}{\lambda}$$
(with continuous limit $\lim_{\lambda \to 0^+} \frac{1 - e^{-\lambda}}{\lambda} = 1.0$).

### 2.3 Multi-Tier Expected Value & Relative EV Lift
For a game with pari-mutuel tiers $\mathcal{R}_{\text{pm}}$ (e.g., KR Tiers 1, 2, 3) and fixed-prize tiers $\mathcal{R}_{\text{fix}}$ (e.g., KR Tiers 4, 5):
$$\text{EV}(c, t) = \sum_{r \in \mathcal{R}_{\text{pm}}} P(\text{Tier } r) \cdot \text{Pool}_{t, r} \cdot \frac{1 - e^{-\lambda_r(c, t)}}{\lambda_r(c, t)} + \sum_{r \in \mathcal{R}_{\text{fix}}} P(\text{Tier } r) \cdot \text{FixedPrize}_r$$

- **Neighbor-Tier $\lambda_r(c, t)$ Approximation:** For partial-match pari-mutuel tiers (e.g., KR Tier 3 = `5+0`: $\binom{6}{5}=6$ matching subsets; KR Tier 2 = `5+1`: 6 subsets $\times$ $(N-k)$ bonus choices), approximate $\lambda_r(c, t)$ by summing $\frac{S_t}{|\Omega|} \cdot \hat{M}_{\text{sub}}(s, t)$ over matching ticket neighborhoods using individual deconvolved weights $\hat{\gamma}_n$ (exact enumeration over neighbors when small; factorized approximation otherwise).

**Relative Jackpot Payout Lift vs. Uniform Ticket:**
$$\text{JackpotLift}(c, t) = \frac{(1 - e^{-\lambda(c, t)}) / \lambda(c, t)}{(1 - e^{-\lambda_{\text{unif}, t}}) / \lambda_{\text{unif}, t}}$$

---

## 3. MULTI-TIER POISSON / NEGATIVE-BINOMIAL CROWD REGRESSION (`poisson_crowd_model.py`)

### 3.1 Model Specification (Tier 1, 2, 3 Pari-Mutuel Counts)
Because human picking exhibits unobserved draw-specific clustering (e.g., viral lucky numbers, news events), raw Poisson residuals often show overdispersion ($\text{Var}(W_{t,1}) > \mathbb{E}[W_{t,1}]$). Support both **Poisson GLM** and **Negative Binomial (NB2) GLM** (auto-selecting NB2 whenever Cameron-Trivedi dispersion test $p < 0.05$):

$$W_{t,1} \sim \text{NB2}(\mu_t, \alpha_{\text{disp}}), \qquad \ln(\mu_t) = \underbrace{\ln\!\left(\frac{S_t}{|\Omega|}\right)}_{\text{Fixed Offset (Coeff = 1)}} + \beta_0 + \mathbf{x}_{\text{crowd}}(c_t, t)^\top \boldsymbol{\beta}$$

Predicted **Combo-Level Crowd Multiplier** for any candidate combination $c \in \Omega$:
$$\hat{M}_{\text{combo}}(c, t) = \exp\!\left(\hat{\beta}_0 + \mathbf{x}_{\text{crowd}}(c, t)^\top \hat{\boldsymbol{\beta}}\right)$$
*(Normalized over the Exhaustive Combination Table so that $\frac{1}{|\Omega|}\sum_{c \in \Omega} \hat{M}(c, t) = 1.0$.)*

### 3.2 Parameterized Crowd Feature Vector $\mathbf{x}_{\text{crowd}}(c, t)$
All features derive dynamically from `GameSpec` and the Exhaustive Combination Parquet (Zero Hardcoding):
1. **Calendar & Birthday Clustering:**
   - `birthday_count`: Count of numbers in `[1..31]`, plus non-linear indicator `all_birthday` (`count == 6`).
   - `month_count`: Count of numbers in `[1..12]`.
   - **Causal Draw-Date Instrument (`draw_date_match_count`):** Count of numbers in $c_t$ equal to draw date's `month`, `day`, or `year_2digit`. Because the draw date is exogenous and balls do not know the date, a positive $\hat{\beta}_{\text{date}} > 0$ is direct **causal proof** that players pick today's date numbers!
2. **Visual & Slip-Marking Habit Features (`official_slip_grids`):**
   - `slip_max_collinear`: Max numbers lying on a single row, column, or 45-degree diagonal.
   - `slip_empty_rows`, `slip_empty_cols`, `is_symmetric_slip`, `perimeter_count`.
   - `convex_hull_area` & `mst_length` (players either cluster tightly or spread artificially evenly across the slip).
3. **Arithmetic & Structural Human Bias Features:**
   - `max_consec_run` ($d=1$ runs: 3+, 4+, 5+ consecutive), `consec_pair_count`.
   - `max_ap_len_any_d` (e.g., `3,5,7` or `5,10,15,20,25,30`).
   - `same_last_digit_max` (e.g., `7, 17, 27, 37`), `mult5_count`, `mult7_count`, `num_sum` (linear + quadratic spline to capture extreme low/high avoidance).
4. **Cultural Priors (`GameSpec.cultural_crowd_priors`):**
   - `lucky_count` (e.g., TW: `6, 8, 9, 18, 28, 38`; KR: `7, 17, 27, 37`).
   - `unlucky_count` (KR/TW: `4, 14, 24, 34, 44`).
5. **Recent-History Chasing (Gambler's Fallacy vs. Hot-Hand Chasing):**
   - `carryover_from_prev1_count`: Do players re-bet last week's winning numbers or avoid them?
   - `top5_hot_recent50_count` & `top5_cold_recent50_count`: Quantifies whether the crowd chases published "hot numbers" or "overdue numbers" on official lottery statistics pages!
6. **Deconvolved Number Popularity Sum (Plug-in from Section 4):**
   - `sum_deconv_gamma`: $\sum_{n \in c} \hat{\gamma}_n$ (computed strictly point-in-time from `draw_seq < t` to prevent target leakage!).

---

## 4. 4TH & 5TH TIER INDIVIDUAL-NUMBER POPULARITY DECONVOLUTION (`popularity_deconv.py`)

Tier 1 (`1st` prize) has only `0..30` winners per draw — too sparse to estimate individual popularity for all $N=45$ or $49$ numbers reliably. Lower tiers record huge winner counts every single draw. *(Verified KR 6/45 baseline at $S_t = 10^8$ tickets: **5th tier `3+0`** averages `2,244,060` winners/draw -> log-noise SD = **`0.0668%`**; **4th tier `4+0`** averages `136,463` winners/draw -> log-noise SD = **`0.2707%`**; **3rd tier `5+0`** averages `2,873` winners/draw -> log-noise SD = **`1.8657%`**.)*

### 4.1 Exact Deconvolution Formulation (Main Pool: $N=45, 49, 38$)
For any lower tier $r$ with exact theoretical probability $p_{0, r}$ (e.g., KR 5th tier: $m=3$, $p_{0,5} = \frac{\binom{6}{3}\binom{39}{3}}{\binom{45}{6}} = 0.0224406$):
1. **Log Excess Winner Ratio:**
   $$z_{t, r} = \ln\!\left(\frac{W_{t, r}}{S_t \cdot p_{0, r}}\right)$$
2. **Binary Draw Incidence Matrix:** $\mathbf{X} \in \{0, 1\}^{T \times N}$ ($X_{t,n} = \mathbb{I}(n \in c_t)$), plus structural control vector $\mathbf{u}_t$ (`consec_pair_count`, `same_last_digit_max`, `draw_date_match_count`).
3. **Constrained Ridge / ElasticNet Deconvolution** (strictly point-in-time on `1..t-1`):
   $$\min_{\alpha, \boldsymbol{\gamma}, \boldsymbol{\delta}} \sum_{s=1}^{t-1} w_s \left( z_{s, r} - \alpha - \sum_{n=1}^{N} \gamma_n X_{s, n} - \mathbf{u}_s^\top \boldsymbol{\delta} \right)^2 + \lambda_2 \|\boldsymbol{\gamma}\|_2^2 + \lambda_1 \|\boldsymbol{\gamma}\|_1 \quad \text{s.t. } \sum_{n=1}^{N} \gamma_n = 0$$
   - **Why $\sum_{n=1}^N \gamma_n = 0$ is mandatory:** Every row of $\mathbf{X}$ sums strictly to $k$ ($\sum_n X_{s,n} = k$), making $\mathbf{X}$ rank-deficient with respect to intercept $\alpha$. Centering $\sum \gamma_n = 0$ uniquely identifies every individual number's relative log-popularity $\hat{\gamma}_n$.
   - **Recency Decay Weights:** $w_s = \exp(-\kappa (t - 1 - s))$ captures slow secular drift in public number preferences over 20 years.
   - **Sparse-Tier Poisson GLM Option:** For sparser tiers (e.g., KR Tier 3 or low-sales TW early eras where $W_{t,r}$ can be small), fit an exact L2-penalized Poisson GLM with fixed offset $\ln(S_t p_{0,r})$ instead of log-ratio OLS.
   - **Cross-Tier Replication Check:** Compute Spearman rank correlation $\rho(\hat{\boldsymbol{\gamma}}_{\text{Tier 4}},\; \hat{\boldsymbol{\gamma}}_{\text{Tier 5}})$ independently; genuine crowd preference exhibits strong agreement ($\rho > 0.70$).

### 4.2 High-Precision Zone-2 Deconvolution (`tw_superlotto638`)
Verify exact Zone-2-dependent lower-tier match rules in Stage 0 `verified_facts.json` (illustrative: `普獎` Z1:1+Z2:1, `玖獎` Z1:3+Z2:1, `捌獎` Z1:2+Z2:1). Grouping normalized excess lower-tier winner ratios $z_{t, r}$ directly by drawn Zone-2 ball $b_t \in \{1..8\}$ yields **direct, ultra-high-precision empirical crowd popularity multipliers $\hat{M}_{Z2}(1) \dots \hat{M}_{Z2}(8)$** with tight bootstrap CIs — instantly revealing overcrowded Zone-2 balls vs. neglected ones.

### 4.3 Combined Unified Crowd Multiplier
Blend combo-level and deconvolved individual-number multipliers via out-of-sample cross-validated stacking on Tier-1/Tier-2 validation log-likelihood:
$$\ln \hat{M}_{\text{total}}(c, t) = \theta_1 \ln \hat{M}_{\text{combo}}(c, t) + \theta_2 \sum_{n \in c} \hat{\gamma}_n + \ln \hat{M}_{\text{sec}}(b, t) - \ln Z_t$$
where $Z_t$ re-normalizes $\frac{1}{|\Omega|}\sum_{c \in \Omega} \hat{M}_{\text{total}}(c, t) = 1.0$ directly across the Exhaustive Combination Parquet table.

---

## 5. AUTO / SEMI-AUTO / MANUAL ELASTICITY & ROLLOVER OFFSET (`auto_manual_elasticity.py`)

### 5.1 3-Class Market Share Decomposition (With Bayes Selection Bias Correction)
Total ticket sales partition across the simplex $(m^{\text{auto}}_t,\; m^{\text{semi}}_t,\; m^{\text{manual}}_t)$ summing to `1.0`, with $M_{\text{auto}} \equiv 1$, human-biased $M_{\text{manual}}(c)$, and partially biased $M_{\text{semi}}(c) \approx 1 + \rho_{\text{semi}}(M_{\text{manual}}(c) - 1)$ ($\rho_{\text{semi}} \in [0, 1]$):
$$M_{\text{market}}(c, t) = m^{\text{auto}}_t + m^{\text{semi}}_t M_{\text{semi}}(c) + m^{\text{manual}}_t M_{\text{manual}}(c)$$

- **Crucial Bayes Selection Bias Correction:** Observing a high manual winner share on a single birthday draw does NOT automatically mean population manual share spiked — if $M_{\text{manual}}(c_t) = 3.0$, manual winners are mechanically overrepresented by Bayes' theorem:
  $$P(\text{class } j \mid \text{Win } c_t) = \frac{m^j_t M_j(c_t)}{M_{\text{market}}(c_t, t)}$$
  Estimate rolling latent shares $(\hat{m}^{\text{auto}}_t, \hat{m}^{\text{semi}}_t, \hat{m}^{\text{manual}}_t)$ via Multinomial MLE conditioned on $\hat{M}_j(c_t)$. (If semi-auto is unavailable in a game/era, collapse cleanly to the 2-class Auto/Manual model.)
- **Operational Impact:** When manual share $\hat{m}^{\text{manual}}_t$ rises (holidays, jackpot fever), the spread between popular and unpopular combinations widens, amplifying Anti-Crowd payoff.

### 5.2 Rollover Sales Surge vs. Jackpot Growth Offset
When a jackpot rolls over ($R_t \ge 1$), pool $J_t$ grows while attracting extra sales $S_t$ that simultaneously raise $\lambda(c, t)$:
$$\ln S_t = c_0 + \eta_{\text{roll}} \ln J_t + \text{seasonality}_t + \epsilon_t$$
Track the exact net EV curve $\text{EV}(c, t)$ across `(rollover_count, J_t, S_t, M(c, t))` to detect rare **"Positive-EV Rollover Windows"** ($\text{EV}(c, t) > \text{unit\_price}$) — particularly relevant in `tw_superlotto638` during massive multi-week rollovers.

---

## 6. COUNTERFACTUAL REAL-PAYOUT ROI SIMULATOR (`counterfactual_roi.py`)

Evaluates economic performance using **exact historical draw payouts and real pari-mutuel dilution**:
- **Pari-Mutuel Tiers:** $\text{Payout}_{\text{adj}} = \frac{\text{TotalTierPool}_{t, r}}{W_{t, r} + 1}$ (adds your virtual winning ticket to the actual winner count!).
- **Fixed-Prize Tiers (e.g., KR 4th = 50,000 KRW, 5th = 5,000 KRW):** Keep exact `FixedPrize_r` (do NOT divide fixed prizes by `W_{t,r}+1`).
- **4 Competing Bots Replayed Across Identical Test Span (Fixed Weekly Budget $B$):**
  1. **`BOT_CROWD_MIMIC`:** Samples proportional to $M_{\text{total}}(c, t)^2$ (typical birthday/line picker).
  2. **`BOT_UNIFORM_RANDOM`:** Pure uniform random (Auto Quick-Pick).
  3. **`BOT_ANTICROWD_EV`:** Samples proportional to $\text{JackpotLift}(c, t)^\tau$ (`MODE_A`).
  4. **`BOT_USER_HYBRID`:** Active Core 2 / Hybrid YAML experiment preset (`MODE_B` or `MODE_C`).
- **Outputs:** Cumulative net balance curve, realized ROI %, empirical Tier 1–5+ hit table, AND a `100,000`-draw semi-synthetic bootstrap over real $W_{t,r}$ models so Tier 1/2 EV lift is measured with low variance despite Tier-1 rarity.
