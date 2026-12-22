# Stage 2 Core 1 Truth & Crowd-EV Report — `tw_superlotto638` (v1.2 Hardened)
**Game:** Taiwan Super Lotto (威力彩 6/38 + 1/8)  
**Evaluated Span (Holdout Vault Locked!):** `draw_seq 1..1674` (excluded final `300` draws in Locked Holdout Vault)  
**Master Seed:** `2026122100` | **Placebo Streams:** `B=200`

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
- **Placebo Max-Ball Chi2 p-value (`B=200`):** `0.3383`

## 3. Multiplicity-Adjusted Sequential Watchdog & Lottery-Null Calibrated NIST Battery
- **Pool-Level Alert Status (Multiplicity-Adjusted):** **`GREEN`** (Historical Pool Status: `GREEN`)
  - Global Pool Mixture $\bar{E}_T$ (current): `0.5597` | Historical Sup $\sup \bar{E}_t$: `2.0141` (at draw `173`) | Recent-200 $\bar{E}$: `1.7816` (sup `3.5736`)
  - Bonferroni Max-Ball Thresholds: AMBER `>= 380.0`, RED `>= 3800.0` | Current Max Ball: `#9` (`E=13.7244`) | Historical Max Ball: `#9` (`E=35.4141`)
  - Unadjusted Single-Ball Candidates (`E>=10`, NOT pool alerts): current=`[9]`, hist_sup=`[9, 12, 24]`
- **Draw-Sum CUSUM Alarm:** `True` (max $C^+=7.2098$, $C^-=5.9908$)
- **Draw-Sum Pettitt Change-Point:** `K_T=24906.0` at draw `902` (`p=0.905036`)
- **NIST Runs Test:** min FDR-$q$ = `0.168741` (sig=0)
- **Serial/Pair Uniformity:** observed $|z|>2$ = `37` (expected `32.0`), min FDR-$q$ = `0.2119`
- **NIST DFT Spectral (Draw Sum):** below-threshold=`94.2%` (raw `p=0.118708`, **lottery-null calibrated `p=0.1542`**)
- **ApEn (m=2, tie-unbiased `bit1_frac=0.4912`):** raw `p=0.859167`, **lottery-null calibrated `p=0.8806`**
- **Maurer Universal:** raw `p=0.04943`, **calibrated `p=0.0896`** | **Birthday Spacings:** collisions=`344` (exp `424.8055`, `p=0.999977`)

## 4. High-Power Physical Audits (Draw Order, Zone-2 & Equipment)
- **Draw-Order Positional ($N \times k$):** status=`OK`, draws=`1674`, $\chi^2=165.2493$ (df=`185`, `p=0.848684`), Cramér's $V=0.05736$, min cell FDR-$q=0.9937$
- **Independent Zone-2 Audit:** status=`OK`, $\chi^2=5.3692$ (df=`7`, `p=0.615007`), 8×8 Markov `p=0.876907`, Pool Watchdog=`GREEN` (poolMixE=0.172)
- **Equipment Stratification:** status=`SKIPPED_CAPABILITY` (tw_superlotto638 has_equipment_metadata=false)

## 5. Signal-Injection Power Test (`MDE_80%`, `n_trials=1000`)
- Mode=`zone2_bias` (target_num=`1`), Gate 2 Status=**`UNDERPOWERED_FOR_15PCT`**, Bonferroni Power @+15%=`0.331`, Empirical Unadj MDE80=`0.25`, Bonferroni MDE80=`0.25`
| Realized Marginal Lift $\delta_p$ | Sampling Weight Ratio | Unadj Power (95% CI) | Bonferroni Power (95% CI) | Omnibus $\chi^2$ Power |
| :---: | :---: | :---: | :---: | :---: |
| `+5.0%` | `1.0576x` | `11.1%` `[0.093, 0.132]` | `2.1%` `[0.0138, 0.0319]` | `7.4%` |
| `+10.0%` | `1.1159x` | `32.7%` `[0.2986, 0.3567]` | `13.3%` `[0.1134, 0.1555]` | `16.5%` |
| `+15.0%` | `1.1752x` | `59.6%` `[0.5653, 0.626]` | `33.1%` `[0.3025, 0.3608]` | `34.2%` |
| `+25.0%` | `1.2963x` | `95.2%` `[0.9369, 0.9636]` | `83.5%` `[0.8107, 0.8567]` | `78.7%` |
| `+35.0%` | `1.4211x` | `99.9%` `[0.9944, 0.9998]` | `98.9%` `[0.9804, 0.9938]` | `98.3%` |

## 6. Core 1 Crowd-EV, Out-of-Time Deconvolution & Leak-Free NB2 GLM
- **Deconvolution:** `SKIPPED_CAPABILITY` (tw_superlotto638 has_multi_tier_winners=false (TW Tier-1 API 403 geo-blocked))
- **Tier-1 Crowd Regression:** `SKIPPED_CAPABILITY` (tw_superlotto638 has_multi_tier_winners=false)
- **3-Class Auto/Manual Share:** `SKIPPED_CAPABILITY` (tw_superlotto638 has_auto_manual_split=false)
