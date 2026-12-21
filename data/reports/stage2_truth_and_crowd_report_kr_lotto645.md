# Stage 2 Core 1 Truth & Crowd-EV Report — `kr_lotto645`
**Game:** South Korea Lotto 6/45 (로또 6/45)  
**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..1055` (excluded final `200` draws in Locked Holdout Vault)  
**Master Seed:** `2026122100` | **Placebo Streams:** `B=50`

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
- **Placebo Max-Ball Chi2 p-value (`B=50`):** `0.9216`

## 3. Sequential Watchdog (e-process, CUSUM, Pettitt) & NIST RNG Battery
- **Main Pool Beta-Binomial e-process Watchdog:** **`AMBER`** (max $E_t=29.6952$ on ball `28`; AMBER=[9, 22, 28, 37, 40], RED=[])
- **Draw-Sum CUSUM Alarm:** `False` (max $C^+=4.0918$, $C^-=4.4441$)
- **Draw-Sum Pettitt Change-Point:** `K_T=10824.0` at draw `812` (`p=1.0`)
- **NIST Runs Test:** min FDR-$q$ = `0.521571` (sig=0)
- **Serial/Pair Uniformity:** observed $|z|>2$ = `55` (expected `45.0`), min FDR-$q$ = `0.7951`
- **NIST DFT Spectral (Draw Sum):** below-threshold=`95.6%` (`p=0.351165`)
- **ApEn (m=2):** `p=5.4e-05` | **Maurer Universal:** `p=0.255147` | **Birthday Spacings:** collisions=`31` (exp `36.0415`, `p=0.821143`)

## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)
- **Draw-Order Positional ($N \times k$):** status=`OK`, draws=`1053`, $\chi^2=229.6141$ (df=`220`, `p=0.314371`), Cramér's $V=0.08526$, min cell FDR-$q=0.7555$
- **Independent Zone-2 Audit:** status=`SKIPPED_CAPABILITY` (kr_lotto645 secondary.mode=same_pool_bonus)
- **Equipment Stratification:** status=`SKIPPED_CAPABILITY` (kr_lotto645 has_equipment_metadata=false)

## 5. Signal-Injection Power Test (`MDE_80%`)
- Mode=`single_ball`, Empirical Unadj MDE80=`0.25`, Bonferroni MDE80=`None`
| Injected Bias $\delta$ | Unadj Power | Bonferroni Power | Omnibus $\chi^2$ Power |
| :---: | :---: | :---: | :---: |
| `+5%` | `5.0%` | `0.0%` | `15.0%` |
| `+10%` | `15.0%` | `0.0%` | `0.0%` |
| `+15%` | `55.0%` | `10.0%` | `10.0%` |
| `+25%` | `85.0%` | `50.0%` | `35.0%` |

## 6. Core 1 Crowd-EV, Deconvolution & Auto/Manual Elasticity
- **Cross-Tier Replication (Tier 4 vs Tier 5):** Spearman $\rho = 0.9941$ (`p=4.45e-43`) -> Strong Replication (`>0.70`): **`True`**
- **Tier 5 Weighted $R^2$:** `0.5656` (`n=1055` draws) | **Tier 4 Weighted $R^2$:** `0.4021`
- **Top 5 Most Popular Numbers (Tier 5 $\hat{\gamma}_n$, exp mult):** `#11 (+0.0275, 1.028x)`, `#7 (+0.0255, 1.026x)`, `#9 (+0.0235, 1.024x)`, `#12 (+0.0219, 1.022x)`, `#17 (+0.0214, 1.022x)`
- **Top 5 Most Unpopular / Anti-Crowd Numbers (Tier 5):** `#29 (-0.0345, 0.966x)`, `#36 (-0.0288, 0.972x)`, `#43 (-0.0266, 0.974x)`, `#45 (-0.0248, 0.976x)`, `#44 (-0.0204, 0.980x)`
- **Tier-1 Crowd Regression:** Family=`NB2` (Cameron-Trivedi $\alpha=0.05719$, `p=2.1e-05`), Deviance Pseudo-$R^2$=`0.0658`
- **Causal Draw-Date Instrument (`draw_date_match_count`):** $\hat{\beta}=0.00668$ (`p=0.786379`, mult=`1.0067x` per date-number match)
- **Birthday Count Beta:** `{'beta': -0.0361, 'se': 0.02862, 'p_value': 0.207277, 'mult_per_unit': 0.9645}`
- **Deconvolved Gamma Sum Beta:** `{'beta': 1.91139, 'se': 0.56041, 'p_value': 0.000648, 'mult_per_unit': 6.7625}`
- **3-Class Bayes Population Shares:** `{'auto': 0.6664, 'semi_auto': 0.0233, 'manual': 0.3103}` (raw winner shares: `{'auto': 0.6649, 'semi_auto': 0.0233, 'manual': 0.3118}`, `n=791` draws)
- **Rollover Sales Elasticity:** $\hat{\eta}_{\text{jackpot}}=0.7329$ (`p=0.0`, $R^2=0.8386$)
