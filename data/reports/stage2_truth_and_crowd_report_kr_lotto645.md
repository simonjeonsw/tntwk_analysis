# Stage 2 Core 1 Truth & Crowd-EV Report — `kr_lotto645` (v1.2 Hardened)
**Game:** South Korea Lotto 6/45 (로또 6/45)  
**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..1055` (excluded final `200` draws in Locked Holdout Vault)  
**Master Seed:** `2026122100` | **Placebo Streams:** `B=200`

## 1. Exact Theoretical Noise Baseline Banner (Pure Random Null)
| Metric | Exact Null Value |
| :--- | :--- |
| Single-Number Total Hits ($\mu \pm 2\sigma$) | `140.7 ± 22.0` (`119–163`) |
| Expected False $|z|>2$ Pairs by Chance | `~45.0` of `990` pairs |
| Mean Gap / E[Max Gap Single] / E[Max Gap All] | `6.5` / `38.1` / `64.7` |
| Completed Gaps $\ge 30$ (Pooled State Exposures) | `86.5` (`648.7`, SE `±1.33%p`) |
| Single-Ball MDE (80% Power): Unadj / Bonferroni | `±22.0%` / `±32.2%` rel. |

## 2. Bayesian Uniformity, Empirical Bayes $\hat{\tau}^2$ & Placebo Audit
- **Empirical Bayes $\hat{\tau}^2$:** `0.00000000` (observed $S^2=8.453620e-05$ vs $V_{\text{null}}=1.120207e-04$, shrinkage=`0.0`) -> **`ZERO_TRUE_VARIANCE_PURE_NOISE`**
- **Dirichlet-Multinomial $\log_{10}(\text{BF}_{10})$:** `alpha_1: -42.4371 (H0_UNIFORM)`, `alpha_10: -19.9993 (H0_UNIFORM)`, `alpha_50: -8.0361 (H0_UNIFORM)`, `alpha_200: -2.4348 (H0_UNIFORM)`
- **Placebo Max-Ball Chi2 p-value (`B=200`):** `0.8905`

## 3. Multiplicity-Adjusted Sequential Watchdog & Lottery-Null Calibrated NIST Battery
- **Pool-Level Alert Status (Multiplicity-Adjusted):** **`GREEN`** (Historical Pool Status: `GREEN`)
  - Global Pool Mixture $\bar{E}_T$ (current): `0.2845` | Historical Sup $\sup \bar{E}_t$: `1.4739` (at draw `38`) | Recent-200 $\bar{E}$: `0.4252` (sup `1.0527`)
  - Bonferroni Max-Ball Thresholds: AMBER `>= 450.0`, RED `>= 4500.0` | Current Max Ball: `#9` (`E=3.8074`) | Historical Max Ball: `#28` (`E=29.6952`)
  - Unadjusted Single-Ball Candidates (`E>=10`, NOT pool alerts): current=`[]`, hist_sup=`[9, 22, 28, 37, 40]`
- **Draw-Sum CUSUM Alarm:** `False` (max $C^+=4.0918$, $C^-=4.4441$)
- **Draw-Sum Pettitt Change-Point:** `K_T=10824.0` at draw `812` (`p=1.0`)
- **NIST Runs Test:** min FDR-$q$ = `0.521571` (sig=0)
- **Serial/Pair Uniformity:** observed $|z|>2$ = `55` (expected `45.0`), min FDR-$q$ = `0.7951`
- **NIST DFT Spectral (Draw Sum):** below-threshold=`95.0%` (raw `p=1.0`, **lottery-null calibrated `p=1.0`**)
- **ApEn (m=2, tie-unbiased `bit1_frac=0.4933`):** raw `p=0.587208`, **lottery-null calibrated `p=0.6169`**
- **Maurer Universal:** raw `p=0.046304`, **calibrated `p=0.0697`** | **Birthday Spacings:** collisions=`31` (exp `36.0415`, `p=0.821143`)

## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)
- **Draw-Order Positional ($N \times k$):** status=`OK`, draws=`1053`, $\chi^2=229.6141$ (df=`220`, `p=0.314371`), Cramér's $V=0.08526$, min cell FDR-$q=0.7555$
- **Independent Zone-2 Audit:** status=`SKIPPED_CAPABILITY` (kr_lotto645 secondary.mode=same_pool_bonus)
- **Equipment Stratification:** status=`SKIPPED_CAPABILITY` (kr_lotto645 has_equipment_metadata=false)

## 5. Signal-Injection Power Test (`MDE_80%`, `n_trials=1000`)
- Mode=`single_ball` (target_num=`1`), Gate 2 Status=**`UNDERPOWERED_FOR_15PCT`**, Bonferroni Power @+15%=`0.091`, Empirical Unadj MDE80=`0.25`, Bonferroni MDE80=`0.35`
| Realized Marginal Lift $\delta_p$ | Sampling Weight Ratio | Unadj Power (95% CI) | Bonferroni Power (95% CI) | Omnibus $\chi^2$ Power |
| :---: | :---: | :---: | :---: | :---: |
| `+5.0%` | `1.0546x` | `8.3%` `[0.0675, 0.1017]` | `0.7%` `[0.0034, 0.0144]` | `4.8%` |
| `+10.0%` | `1.1098x` | `25.9%` `[0.2328, 0.287]` | `3.3%` `[0.0236, 0.046]` | `6.8%` |
| `+15.0%` | `1.1654x` | `46.7%` `[0.4363, 0.498]` | `9.1%` `[0.0747, 0.1104]` | `11.9%` |
| `+25.0%` | `1.2783x` | `89.2%` `[0.8712, 0.9098]` | `44.9%` `[0.4184, 0.48]` | `29.9%` |
| `+35.0%` | `1.3932x` | `98.9%` `[0.9804, 0.9938]` | `83.8%` `[0.8139, 0.8595]` | `57.4%` |

## 6. Core 1 Crowd-EV, Out-of-Time Deconvolution & Leak-Free NB2 GLM
- **Cross-Tier Internal Consistency (Disjoint Tier 4 vs Tier 5):** Spearman $\rho = 0.9941$ (`p=4.45e-43`)
- **In-Sample Fit:** Tier 5 Weighted $R^2=0.5656$ (`n=1055`) | Tier 4 Weighted $R^2=0.4021$
- **Out-of-Time Validation (75% Train -> 25% Future Dev, split seq=792):**
  - Tier 5 OOT (`n_test=264`): de-meaned $R^2=0.39$ (raw $R^2=0.3755$), Pearson $r=0.7597$ (`p=7.042088384110648e-51`), Spearman $\rho=0.7533$, Bootstrap median SE(`gamma`)=`0.003457`
  - Tier 4 OOT (`n_test=264`): de-meaned $R^2=0.2645$ (raw $R^2=0.2516$), Pearson $r=0.6636$ (`p=7.061299819878916e-35`)
- **Top 5 Most Popular Numbers (Tier 5 $\hat{\gamma}_n$, exp mult):** `#11 (+0.0275, 1.028x)`, `#7 (+0.0255, 1.026x)`, `#9 (+0.0235, 1.024x)`, `#12 (+0.0219, 1.022x)`, `#17 (+0.0214, 1.022x)`
- **Top 5 Most Unpopular / Anti-Crowd Numbers (Tier 5):** `#29 (-0.0345, 0.966x)`, `#36 (-0.0288, 0.972x)`, `#43 (-0.0266, 0.974x)`, `#45 (-0.0248, 0.976x)`, `#44 (-0.0204, 0.980x)`
- **Tier-1 Crowd Regression (Leak-Free `STRICT_EXPANDING_WINDOW_LT_T(refit_step=50)`):** Family=`NB2` (`n=905`, Cameron-Trivedi $\alpha=0.05993$, `p=2.2e-05`), Deviance Pseudo-$R^2$=`0.0655`
- **Causal Draw-Date Instrument (`draw_date_match_count`):** $\hat{\beta}=-0.01176$ (`p=0.65119`, mult=`0.9883x`)
- **Birthday Count Beta:** `{'beta': -0.03565, 'se': 0.03038, 'p_value': 0.240538, 'mult_per_unit': 0.965}`
- **Strictly Out-of-Time Deconvolved Gamma Sum Beta:** `{'beta': 1.01391, 'se': 0.40068, 'p_value': 0.01139, 'mult_per_unit': 2.7564}`
- **3-Class Bayes Population Shares:** `{'auto': 0.6664, 'semi_auto': 0.0233, 'manual': 0.3103}` (raw winner shares: `{'auto': 0.6649, 'semi_auto': 0.0233, 'manual': 0.3118}`, `n=791` draws)
- **Rollover Sales Elasticity:** $\hat{\eta}_{\text{jackpot}}=0.7329$ (`p=0.0`, $R^2=0.8386$)
