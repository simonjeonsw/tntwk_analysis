# Stage 2 Core 1 Truth & Crowd-EV Report — `tw_biglotto649` (v1.2 Hardened)
**Game:** Taiwan Big Lotto (大樂透 6/49)  
**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..2210` (excluded final `300` draws in Locked Holdout Vault)  
**Master Seed:** `2026122100` | **Placebo Streams:** `B=200`

## 1. Exact Theoretical Noise Baseline Banner (Pure Random Null)
| Metric | Exact Null Value |
| :--- | :--- |
| Single-Number Total Hits ($\mu \pm 2\sigma$) | `270.6 ± 30.8` (`240–301`) |
| Expected False $|z|>2$ Pairs by Chance | `~53.5` of `1176` pairs |
| Mean Gap / E[Max Gap Single] / E[Max Gap All] | `7.17` / `46.8` / `76.6` |
| Completed Gaps $\ge 30$ (Pooled State Exposures) | `263.5` (`2151.6`, SE `±0.71%p`) |
| Single-Ball MDE (80% Power): Unadj / Bonferroni | `±16.0%` / `±23.5%` rel. |

## 2. Bayesian Uniformity, Empirical Bayes $\hat{\tau}^2$ & Placebo Audit
- **Empirical Bayes $\hat{\tau}^2$:** `0.00000000` (observed $S^2=4.877064e-05$ vs $V_{\text{null}}=4.963524e-05$, shrinkage=`0.0`) -> **`ZERO_TRUE_VARIANCE_PURE_NOISE`**
- **Dirichlet-Multinomial $\log_{10}(\text{BF}_{10})$:** `alpha_1: -50.9768 (H0_UNIFORM)`, `alpha_10: -26.0642 (H0_UNIFORM)`, `alpha_50: -11.6449 (H0_UNIFORM)`, `alpha_200: -3.6454 (H0_UNIFORM)`
- **Placebo Max-Ball Chi2 p-value (`B=200`):** `0.5174`

## 3. Multiplicity-Adjusted Sequential Watchdog & Lottery-Null Calibrated NIST Battery
- **Pool-Level Alert Status (Multiplicity-Adjusted):** **`GREEN`** (Historical Pool Status: `GREEN`)
  - Global Pool Mixture $\bar{E}_T$ (current): `0.1865` | Historical Sup $\sup \bar{E}_t$: `1.1953` (at draw `68`) | Recent-200 $\bar{E}$: `0.8953` (sup `1.9046`)
  - Bonferroni Max-Ball Thresholds: AMBER `>= 490.0`, RED `>= 4900.0` | Current Max Ball: `#24` (`E=0.9651`) | Historical Max Ball: `#35` (`E=17.3404`)
  - Unadjusted Single-Ball Candidates (`E>=10`, NOT pool alerts): current=`[]`, hist_sup=`[17, 35]`
- **Draw-Sum CUSUM Alarm:** `True` (max $C^+=7.6454$, $C^-=5.8569$)
- **Draw-Sum Pettitt Change-Point:** `K_T=42092.0` at draw `369` (`p=0.747317`)
- **NIST Runs Test:** min FDR-$q$ = `0.241327` (sig=0)
- **Serial/Pair Uniformity:** observed $|z|>2$ = `43` (expected `53.5`), min FDR-$q$ = `0.5341`
- **NIST DFT Spectral (Draw Sum):** below-threshold=`95.2%` (raw `p=0.753494`, **lottery-null calibrated `p=0.7363`**)
- **ApEn (m=2, tie-unbiased `bit1_frac=0.5046`):** raw `p=0.606243`, **lottery-null calibrated `p=0.6219`**
- **Maurer Universal:** raw `p=0.808387`, **calibrated `p=0.8458`** | **Birthday Spacings:** collisions=`173` (exp `192.9706`, `p=0.931712`)

## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)
- **Draw-Order Positional ($N \times k$):** status=`OK`, draws=`2209`, $\chi^2=271.5276$ (df=`240`, `p=0.079187`), Cramér's $V=0.06401$, min cell FDR-$q=0.3916$
- **Independent Zone-2 Audit:** status=`SKIPPED_CAPABILITY` (tw_biglotto649 secondary.mode=same_pool_bonus)
- **Equipment Stratification:** status=`SKIPPED_CAPABILITY` (tw_biglotto649 has_equipment_metadata=false)

## 5. Signal-Injection Power Test (`MDE_80%`, `n_trials=1000`)
- Mode=`single_ball` (target_num=`1`), Gate 2 Status=**`UNDERPOWERED_FOR_15PCT`**, Bonferroni Power @+15%=`0.233`, Empirical Unadj MDE80=`0.25`, Bonferroni MDE80=`0.25`
| Realized Marginal Lift $\delta_p$ | Sampling Weight Ratio | Unadj Power (95% CI) | Bonferroni Power (95% CI) | Omnibus $\chi^2$ Power |
| :---: | :---: | :---: | :---: | :---: |
| `+5.0%` | `1.0542x` | `15.5%` `[0.1339, 0.1787]` | `0.9%` `[0.0047, 0.017]` | `6.8%` |
| `+10.0%` | `1.1089x` | `39.9%` `[0.3691, 0.4297]` | `6.1%` `[0.0478, 0.0776]` | `8.4%` |
| `+15.0%` | `1.1640x` | `72.3%` `[0.6944, 0.7498]` | `23.3%` `[0.2079, 0.2602]` | `18.4%` |
| `+25.0%` | `1.2756x` | `98.4%` `[0.9742, 0.9901]` | `83.1%` `[0.8065, 0.853]` | `53.4%` |
| `+35.0%` | `1.3891x` | `100.0%` `[0.9962, 1.0]` | `99.7%` `[0.9912, 0.999]` | `91.5%` |

## 6. Core 1 Crowd-EV, Out-of-Time Deconvolution & Leak-Free NB2 GLM
- **Deconvolution:** `SKIPPED_CAPABILITY` (tw_biglotto649 has_multi_tier_winners=false (TW Tier-1 API 403 geo-blocked))
- **Tier-1 Crowd Regression:** `SKIPPED_CAPABILITY` (tw_biglotto649 has_multi_tier_winners=false)
- **3-Class Auto/Manual Share:** `SKIPPED_CAPABILITY` (tw_biglotto649 has_auto_manual_split=false)
