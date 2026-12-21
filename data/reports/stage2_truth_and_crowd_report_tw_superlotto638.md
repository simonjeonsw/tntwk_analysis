# Stage 2 Core 1 Truth & Crowd-EV Report — `tw_superlotto638`
**Game:** Taiwan Super Lotto (威力彩 6/38 + 1/8)  
**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..1674` (excluded final `300` draws in Locked Holdout Vault)  
**Master Seed:** `2026122100` | **Placebo Streams:** `B=50`

## 1. Exact Theoretical Noise Baseline Banner (Pure Random Null)
| Metric | Exact Null Value |
| :--- | :--- |
| Single-Number Total Hits ($\mu \pm 2\sigma$) | `264.3 ± 29.8` (`234–294`) |
| Expected False $|z|>2$ Pairs by Chance | `~32.0` of `703` pairs |
| Mean Gap / E[Max Gap Single] / E[Max Gap All] | `5.33` / `35.3` / `56.5` |
| Completed Gaps $\ge 30$ (Pooled State Exposures) | `57.9` (`366.9`, SE `±1.9%p`) |
| Single-Ball MDE (80% Power): Unadj / Bonferroni | `±15.8%` / `±22.9%` rel. |

## 2. Bayesian Uniformity, Empirical Bayes $\hat{\tau}^2$ & Placebo Audit
- **Empirical Bayes $\hat{\tau}^2$:** `0.00000968` (observed $S^2=9.125990e-05$ vs $V_{\text{null}}=8.157563e-05$, shrinkage=`0.106117`) -> **`NONZERO_TAU2 (shrinkage=0.106)`**
- **Dirichlet-Multinomial $\log_{10}(\text{BF}_{10})$:** `alpha_1: -38.3461 (H0_UNIFORM)`, `alpha_10: -19.1747 (H0_UNIFORM)`, `alpha_50: -8.2007 (H0_UNIFORM)`, `alpha_200: -2.3217 (H0_UNIFORM)`
- **Placebo Max-Ball Chi2 p-value (`B=50`):** `0.3137`

## 3. Sequential Watchdog (e-process, CUSUM, Pettitt) & NIST RNG Battery
- **Main Pool Beta-Binomial e-process Watchdog:** **`AMBER`** (max $E_t=35.4141$ on ball `9`; AMBER=[9, 12, 24], RED=[])
- **Draw-Sum CUSUM Alarm:** `True` (max $C^+=7.2098$, $C^-=5.9908$)
- **Draw-Sum Pettitt Change-Point:** `K_T=24906.0` at draw `902` (`p=0.905036`)
- **NIST Runs Test:** min FDR-$q$ = `0.168741` (sig=0)
- **Serial/Pair Uniformity:** observed $|z|>2$ = `37` (expected `32.0`), min FDR-$q$ = `0.2119`
- **NIST DFT Spectral (Draw Sum):** below-threshold=`94.4%` (`p=0.243495`)
- **ApEn (m=2):** `p=0.0` | **Maurer Universal:** `p=0.183166` | **Birthday Spacings:** collisions=`344` (exp `424.8055`, `p=0.999977`)

## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)
- **Draw-Order Positional ($N \times k$):** status=`OK`, draws=`1674`, $\chi^2=165.2493$ (df=`185`, `p=0.848684`), Cramér's $V=0.05736$, min cell FDR-$q=0.9937$
- **Independent Zone-2 Audit:** status=`OK`, $\chi^2=5.3692$ (df=`7`, `p=0.615007`), 8×8 Markov `p=0.876907`, Watchdog=`AMBER` (max $E=24.547$)
- **Equipment Stratification:** status=`SKIPPED_CAPABILITY` (tw_superlotto638 has_equipment_metadata=false)

## 5. Signal-Injection Power Test (`MDE_80%`)
- Mode=`zone2_bias`, Empirical Unadj MDE80=`0.25`, Bonferroni MDE80=`0.25`
| Injected Bias $\delta$ | Unadj Power | Bonferroni Power | Omnibus $\chi^2$ Power |
| :---: | :---: | :---: | :---: |
| `+5%` | `20.0%` | `10.0%` | `10.0%` |
| `+10%` | `25.0%` | `5.0%` | `15.0%` |
| `+15%` | `50.0%` | `30.0%` | `35.0%` |
| `+25%` | `95.0%` | `90.0%` | `70.0%` |

## 6. Core 1 Crowd-EV, Deconvolution & Auto/Manual Elasticity
- **Deconvolution:** `SKIPPED_CAPABILITY` (tw_superlotto638 has_multi_tier_winners=false (TW Tier-1 API 403 geo-blocked))
- **Tier-1 Crowd Regression:** `SKIPPED_CAPABILITY` (tw_superlotto638 has_multi_tier_winners=false)
- **3-Class Auto/Manual Share:** `SKIPPED_CAPABILITY` (tw_superlotto638 has_auto_manual_split=false)
