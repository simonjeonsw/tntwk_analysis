# Stage 2 Core 1 Truth & Crowd-EV Report — `tw_biglotto649`
**Game:** Taiwan Big Lotto (大樂透 6/49)  
**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..2209` (excluded final `300` draws in Locked Holdout Vault)  
**Master Seed:** `2026122100` | **Placebo Streams:** `B=50`

## 1. Exact Theoretical Noise Baseline Banner (Pure Random Null)
| Metric | Exact Null Value |
| :--- | :--- |
| Single-Number Total Hits ($\mu \pm 2\sigma$) | `270.5 ± 30.8` (`240–301`) |
| Expected False $|z|>2$ Pairs by Chance | `~53.5` of `1176` pairs |
| Mean Gap / E[Max Gap Single] / E[Max Gap All] | `7.17` / `46.8` / `76.6` |
| Completed Gaps $\ge 30$ (Pooled State Exposures) | `263.3` (`2150.6`, SE `±0.71%p`) |
| Single-Ball MDE (80% Power): Unadj / Bonferroni | `±16.0%` / `±23.5%` rel. |

## 2. Bayesian Uniformity, Empirical Bayes $\hat{\tau}^2$ & Placebo Audit
- **Empirical Bayes $\hat{\tau}^2$:** `0.00000000` (observed $S^2=4.896258e-05$ vs $V_{\text{null}}=4.965771e-05$, shrinkage=`0.0`) -> **`ZERO_TRUE_VARIANCE_PURE_NOISE`**
- **Dirichlet-Multinomial $\log_{10}(\text{BF}_{10})$:** `alpha_1: -50.9398 (H0_UNIFORM)`, `alpha_10: -26.0285 (H0_UNIFORM)`, `alpha_50: -11.6142 (H0_UNIFORM)`, `alpha_200: -3.6252 (H0_UNIFORM)`
- **Placebo Max-Ball Chi2 p-value (`B=50`):** `0.5098`

## 3. Sequential Watchdog (e-process, CUSUM, Pettitt) & NIST RNG Battery
- **Main Pool Beta-Binomial e-process Watchdog:** **`AMBER`** (max $E_t=17.3404$ on ball `35`; AMBER=[17, 35], RED=[])
- **Draw-Sum CUSUM Alarm:** `True` (max $C^+=7.6454$, $C^-=5.8569$)
- **Draw-Sum Pettitt Change-Point:** `K_T=42000.0` at draw `369` (`p=0.749538`)
- **NIST Runs Test:** min FDR-$q$ = `0.243872` (sig=0)
- **Serial/Pair Uniformity:** observed $|z|>2$ = `44` (expected `53.5`), min FDR-$q$ = `0.5287`
- **NIST DFT Spectral (Draw Sum):** below-threshold=`94.6%` (`p=0.343664`)
- **ApEn (m=2):** `p=0.0` | **Maurer Universal:** `p=0.578082` | **Birthday Spacings:** collisions=`173` (exp `192.7088`, `p=0.929239`)

## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)
- **Draw-Order Positional ($N \times k$):** status=`OK`, draws=`2209`, $\chi^2=270.657$ (df=`240`, `p=0.084734`), Cramér's $V=0.06391$, min cell FDR-$q=0.3916$
- **Independent Zone-2 Audit:** status=`SKIPPED_CAPABILITY` (tw_biglotto649 secondary.mode=same_pool_bonus)
- **Equipment Stratification:** status=`SKIPPED_CAPABILITY` (tw_biglotto649 has_equipment_metadata=false)

## 5. Signal-Injection Power Test (`MDE_80%`)
- Mode=`single_ball`, Empirical Unadj MDE80=`0.25`, Bonferroni MDE80=`0.25`
| Injected Bias $\delta$ | Unadj Power | Bonferroni Power | Omnibus $\chi^2$ Power |
| :---: | :---: | :---: | :---: |
| `+5%` | `20.0%` | `0.0%` | `15.0%` |
| `+10%` | `35.0%` | `10.0%` | `10.0%` |
| `+15%` | `75.0%` | `30.0%` | `15.0%` |
| `+25%` | `100.0%` | `85.0%` | `45.0%` |

## 6. Core 1 Crowd-EV, Deconvolution & Auto/Manual Elasticity
- **Deconvolution:** `SKIPPED_CAPABILITY` (tw_biglotto649 has_multi_tier_winners=false (TW Tier-1 API 403 geo-blocked))
- **Tier-1 Crowd Regression:** `SKIPPED_CAPABILITY` (tw_biglotto649 has_multi_tier_winners=false)
- **3-Class Auto/Manual Share:** `SKIPPED_CAPABILITY` (tw_biglotto649 has_auto_manual_split=false)
