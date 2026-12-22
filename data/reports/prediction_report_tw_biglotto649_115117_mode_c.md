# 9-Section Explainability Report — `tw_biglotto649` (MODE_C)

## 1. Header, Provenance & Honest Baseline Banner
- **Game:** Taiwan Big Lotto (大樂透 6/49) (`tw_biglotto649`) | **Target Draw:** `115117`
- **Mode:** `MODE_C` | **Master Seed:** `2026122100` | **Config SHA-256:** `3fbf9ff43ec8d39d...`
- **Crowd-EV Model Mode:** `DISABLED_W_EV_ZERO` | **Mixture Weights:** `{'w_ev': 0.0, 'w_hyp': 0.6, 'w_rand': 0.4}`
- **Commit Ledger Hash:** `3558312acbd8e02b575a94fa71d89fa64b32f2783dba05b84b43a1e80317d95d` | **RNG Watchdog:** **`GREEN`**
- **Exact Null Noise Baseline:** Single-ball hits `307.3` ± 2σ, Mean Gap `7.17`, Bonferroni MDE80 `±22.0%`
> [!WARNING]
> CROWD_EV_UNAVAILABLE_DEGRADED_METADATA: tw_biglotto649 lacks empirical sales/multi-tier winner data. Automatically set w_ev=0.0 and renormalized (w_hyp=0.60, w_rand=0.40).

## 2. Executive Portfolio Table
| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Rel. Jackpot Share Lift | LZ Norm |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `01 02 15 16 22 23` | `-` | `79` | `5` | `3` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 2 | `01 02 25 29 35 43` | `-` | `135` | `10` | `5` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 3 | `15 16 22 25 29 35` | `-` | `142` | `6` | `4` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 4 | `01 15 16 23 25 43` | `-` | `123` | `10` | `5` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 5 | `02 22 23 29 35 43` | `-` | `154` | `7` | `4` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |

## 3. Portfolio Diversity & Wheeling Certificate
- **Effective Ticket Pool Size ($N_{\text{eff}}$):** `9,922,819.3` (Collapse Guard `<10,000`: `False`)
- **Justification Tag (`INV-08`):** **`VARIANCE_SHAPING_ONLY`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*
- **Pairwise Overlap Matrix:** `[[6, 2, 3, 4, 3], [2, 6, 3, 3, 4], [3, 3, 6, 3, 3], [4, 3, 3, 6, 2], [3, 4, 3, 2, 6]]`
- **Pairwise Ticket-Distance / Binary-Hamming:** `dist=[[0, 4, 3, 2, 3], [4, 0, 3, 3, 2], [3, 3, 0, 3, 3], [2, 3, 3, 0, 4], [3, 2, 3, 4, 0]]`, `hamming=[[0, 8, 6, 4, 6], [8, 0, 6, 6, 4], [6, 6, 0, 6, 6], [4, 6, 6, 0, 8], [6, 4, 6, 8, 0]]`
- **Covering Wheel Certificate:** `Wheel: v=10, k=6, target=3-if-3, B=5 tickets -> 3-subset coverage = 71.67% (86/120) | Note: VARIANCE_SHAPING_ONLY`

## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)
| Ball | Deconv $\hat{\gamma}_n$ | `freq_rolling_v1` | `survival_hazard_cutoff_v1` | `record_proximity_v1` | `temporal_overlay_potential_v1` | `cooccurrence_network_v1` | `recursive_meta_rank_v1` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **01** | `N/A` | 0.21 | 0.89 | 0.79 | 0.79 | 0.90 | 0.56 |
| **02** | `N/A` | 0.65 | 0.89 | 0.69 | 0.71 | 0.96 | 0.23 |
| **15** | `N/A` | 0.94 | 0.02 | 0.83 | 0.85 | 0.98 | 0.61 |
| **16** | `N/A` | 0.56 | 0.89 | 0.58 | 0.81 | 0.71 | 0.21 |
| **22** | `N/A` | 0.31 | 0.97 | 0.92 | 0.94 | 0.75 | 0.54 |
| **23** | `N/A` | 0.77 | 0.76 | 0.71 | 0.83 | 0.92 | 0.29 |
| **25** | `N/A` | 1.00 | 0.81 | 0.38 | 0.33 | 0.62 | 1.00 |
| **29** | `N/A` | 0.44 | 1.00 | 0.81 | 0.96 | 0.38 | 0.65 |
| **35** | `N/A` | 0.92 | 0.57 | 0.54 | 0.12 | 0.81 | 0.88 |
| **43** | `N/A` | 0.35 | 0.02 | 0.76 | 1.00 | 0.77 | 0.75 |

## 5. Recursive Meta-Rank Lineage Trace ("3x Twist" Audit)
- **Kendall's $\tau$ Stability:** `{1: 0.9756, 2: 0.1178, 3: 0.0552}` | **ADR-003 Level-1 Slot Test:** Chi2 `p=0.29196151693328204`, Perm `p=0.1568627450980392`
  - Ball `01`: `L1=#36 -> L2=#33 -> L3=#4` (Consensus `0.4875`)
  - Ball `02`: `L1=#36 -> L2=#33 -> L3=#4` (Consensus `0.3625`)
  - Ball `15`: `L1=#11 -> L2=#46 -> L3=#35` (Consensus `0.4958`)
  - Ball `16`: `L1=#11 -> L2=#46 -> L3=#35` (Consensus `0.3583`)
  - Ball `22`: `L1=#36 -> L2=#33 -> L3=#4` (Consensus `0.4708`)
  - Ball `23`: `L1=#11 -> L2=#46 -> L3=#35` (Consensus `0.375`)
  - Ball `25`: `L1=#2 -> L2=#44 -> L3=#3` (Consensus `0.725`)
  - Ball `29`: `L1=#11 -> L2=#46 -> L3=#35` (Consensus `0.5083`)

## 6. Absence Lifecycle, Hazard & Record-Proximity Panel
- **Empirical Mean Gap vs Geometric:** `7.146` vs `7.167` | **Weibull $\kappa$:** `1.0015`
- **Hazard Strata Chi2 p-value:** `0.450055` | **Cold Cutoff Threshold:** `30.0`

## 7. 2D Slip Matrix Temporal Overlay Visualization
- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p=0.961477`
```text
[01H] [02H]  03S   04S   05H   06S   07S
 08C   09H   10S   11H   12S   13S   14H
[15H] [16H]  17S   18H   19H   20H   21S
[22H] [23H]  24H  [25S]  26S   27H   28C
[29H]  30S   31S   32S   33S   34H  [35H]
 36H   37H   38H   39S   40C   41H   42H
[43H]  44S   45C   46H   47S   48C   49C
```

## 8. Structural Filter Waterfall & Justification Tag Audit
| Filter | Mode | Individual Pass % | Cumulative Pass % | Remaining | Tag |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `generalized_ap_filter` | `hard_exclude` | `93.59%` | `93.59%` | `13,087,983` | `CROWD_AVOIDANCE_EV` |
| `consecutive_run_filter` | `hard_exclude` | `99.02%` | `92.98%` | `13,001,512` | `CROWD_AVOIDANCE_EV` |
| `ac_value_band` | `hard_exclude` | `96.26%` | `90.41%` | `12,642,556` | `USER_PREFERENCE_FILTER` |
| `sum_band` | `hard_exclude` | `95.97%` | `87.43%` | `12,226,246` | `USER_PREFERENCE_FILTER` |
| `parity_highlow_exclude` | `hard_exclude` | `95.57%` | `85.59%` | `11,968,546` | `USER_PREFERENCE_FILTER` |
| `decade_section_cap` | `hard_exclude` | `94.52%` | `82.83%` | `11,582,309` | `USER_PREFERENCE_FILTER` |
| `same_last_digit_cap` | `hard_exclude` | `90.78%` | `75.16%` | `10,510,269` | `CROWD_AVOIDANCE_EV` |
| `number_theory_caps` | `hard_exclude` | `98.49%` | `74.47%` | `10,413,308` | `USER_PREFERENCE_FILTER` |
| `historical_match_exclude` | `hard_exclude` | `95.45%` | `71.08%` | `9,939,188` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `hard_exclude` | `98.47%` | `71.08%` | `9,939,188` | `USER_PREFERENCE_FILTER` |

## 9. Reality Check & Scientific Summary Footer (`INV-08`)
- **Statutory Payout Ratio:** `56%` (Regular-draw absolute EV remains negative; Anti-Crowd minimizes split-risk and maximizes conditional payout share.)
- **Estimated Relative Jackpot Lift:** `1.0x` vs Uniform Quick-Pick
- **Honest Reality Summary:** Core 1 Null Lab confirms historical draws are consistent with uniform randomness; Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds.
- **Commit Entry Hash:** `3558312acbd8e02b575a94fa71d89fa64b32f2783dba05b84b43a1e80317d95d`
