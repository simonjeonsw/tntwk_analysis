# 9-Section Explainability Report — `tw_superlotto638` (MODE_C)

## 1. Header, Provenance & Honest Baseline Banner
- **Game:** Taiwan Super Lotto (威力彩 6/38 + 1/8) (`tw_superlotto638`) | **Target Draw:** `115103`
- **Mode:** `MODE_C` | **Master Seed:** `2026122100` | **Config SHA-256:** `3fbf9ff43ec8d39d...`
- **Crowd-EV Model Mode:** `DISABLED_W_EV_ZERO` | **Mixture Weights:** `{'w_ev': 0.0, 'w_hyp': 0.6, 'w_rand': 0.4}`
- **Commit Ledger Hash:** `7a037053b12027f6e1cf6b54856d778e9945ba1e9f0bd4e78adab3e0b69bdcf8` | **RNG Watchdog:** **`GREEN`**
- **Exact Null Noise Baseline:** Single-ball hits `311.7` ± 2σ, Mean Gap `5.33`, Bonferroni MDE80 `±21.1%`
> [!WARNING]
> CROWD_EV_UNAVAILABLE_DEGRADED_METADATA: tw_superlotto638 lacks empirical sales/multi-tier winner data. Automatically set w_ev=0.0 and renormalized (w_hyp=0.60, w_rand=0.40).

## 2. Executive Portfolio Table
| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Rel. Jackpot Share Lift | LZ Norm |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `04 11 15 19 24 25` | `02` | `98` | `9` | `4` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 2 | `04 11 26 35 36 38` | `04` | `150` | `10` | `2` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 3 | `15 19 24 26 35 36` | `06` | `155` | `8` | `3` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 4 | `04 15 19 25 26 38` | `07` | `127` | `9` | `3` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |
| 5 | `11 24 25 35 36 38` | `01` | `169` | `6` | `3` | `1.0` | `1.0` | `1.0x (+0.0%)` | `None` |

## 3. Portfolio Diversity & Wheeling Certificate
- **Effective Ticket Pool Size ($N_{\text{eff}}$):** `1,639,995.3` (Collapse Guard `<10,000`: `False`)
- **Justification Tag (`INV-08`):** **`VARIANCE_SHAPING_ONLY`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*
- **Pairwise Overlap Matrix:** `[[6, 2, 3, 4, 3], [2, 6, 3, 3, 4], [3, 3, 6, 3, 3], [4, 3, 3, 6, 2], [3, 4, 3, 2, 6]]`
- **Pairwise Ticket-Distance / Binary-Hamming:** `dist=[[0, 4, 3, 2, 3], [4, 0, 3, 3, 2], [3, 3, 0, 3, 3], [2, 3, 3, 0, 4], [3, 2, 3, 4, 0]]`, `hamming=[[0, 8, 6, 4, 6], [8, 0, 6, 6, 4], [6, 6, 0, 6, 6], [4, 6, 6, 0, 8], [6, 4, 6, 8, 0]]`
- **Covering Wheel Certificate:** `Wheel: v=10, k=6, target=3-if-3, B=5 tickets -> 3-subset coverage = 71.67% (86/120) | Note: VARIANCE_SHAPING_ONLY`

## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)
| Ball | Deconv $\hat{\gamma}_n$ | `freq_rolling_v1` | `survival_hazard_cutoff_v1` | `record_proximity_v1` | `temporal_overlay_potential_v1` | `cooccurrence_network_v1` | `recursive_meta_rank_v1` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **04** | `N/A` | 0.24 | 0.92 | 0.95 | 0.86 | 0.86 | 0.89 |
| **11** | `N/A` | 0.27 | 1.00 | 1.00 | 0.78 | 0.49 | 0.68 |
| **15** | `N/A` | 0.54 | 0.85 | 0.46 | 0.16 | 0.81 | 0.65 |
| **19** | `N/A` | 0.59 | 0.85 | 0.57 | 0.54 | 0.73 | 0.97 |
| **24** | `N/A` | 0.62 | 0.70 | 0.32 | 0.22 | 1.00 | 0.58 |
| **25** | `N/A` | 0.95 | 0.85 | 0.54 | 0.35 | 0.68 | 0.62 |
| **26** | `N/A` | 0.70 | 0.61 | 0.86 | 0.81 | 0.78 | 0.26 |
| **35** | `N/A` | 0.78 | 0.03 | 0.73 | 1.00 | 0.38 | 0.81 |
| **36** | `N/A` | 0.43 | 0.61 | 0.78 | 0.70 | 0.46 | 0.73 |
| **38** | `N/A` | 0.92 | 0.70 | 0.39 | 0.00 | 0.97 | 0.86 |

## 5. Recursive Meta-Rank Lineage Trace ("3x Twist" Audit)
- **Kendall's $\tau$ Stability:** `{1: 0.9618, 2: 0.483, 3: 0.2255}` | **ADR-003 Level-1 Slot Test:** Chi2 `p=0.44161050906492155`, Perm `p=0.39215686274509803`
  - Ball `04`: `L1=#27 -> L2=#33 -> L3=#11` (Consensus `0.6216`)
  - Ball `11`: `L1=#27 -> L2=#33 -> L3=#11` (Consensus `0.573`)
  - Ball `15`: `L1=#22 -> L2=#28 -> L3=#4` (Consensus `0.5676`)
  - Ball `19`: `L1=#9 -> L2=#18 -> L3=#16` (Consensus `0.6649`)
  - Ball `24`: `L1=#18 -> L2=#8 -> L3=#34` (Consensus `0.5459`)
  - Ball `25`: `L1=#6 -> L2=#31 -> L3=#5` (Consensus `0.5568`)
  - Ball `26`: `L1=#13 -> L2=#9 -> L3=#36` (Consensus `0.4324`)
  - Ball `35`: `L1=#3 -> L2=#13 -> L3=#27` (Consensus `0.6054`)

## 6. Absence Lifecycle, Hazard & Record-Proximity Panel
- **Empirical Mean Gap vs Geometric:** `5.316` vs `5.333` | **Weibull $\kappa$:** `1.0028`
- **Hazard Strata Chi2 p-value:** `0.263828` | **Cold Cutoff Threshold:** `30.0`

## 7. 2D Slip Matrix Temporal Overlay Visualization
- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p=0.887025`
```text
 01H   02S   03S  [04H]  05C   06H   07S
 08S   09C   10H  [11H]  12S   13S   14S
[15C]  16H   17S   18C  [19S]  20C   21H
 22S   23H  [24S] [25C] [26H]  27H   28S
 29S   30S   31S   32S   33H   34S  [35H]
[36H]  37H  [38S]   .     .     .     .
```

## 8. Structural Filter Waterfall & Justification Tag Audit
| Filter | Mode | Individual Pass % | Cumulative Pass % | Remaining | Tag |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `generalized_ap_filter` | `hard_exclude` | `89.3%` | `89.3%` | `2,465,371` | `CROWD_AVOIDANCE_EV` |
| `consecutive_run_filter` | `hard_exclude` | `97.93%` | `88.04%` | `2,430,589` | `CROWD_AVOIDANCE_EV` |
| `ac_value_band` | `hard_exclude` | `92.81%` | `83.68%` | `2,310,170` | `USER_PREFERENCE_FILTER` |
| `sum_band` | `hard_exclude` | `95.9%` | `81.23%` | `2,242,370` | `USER_PREFERENCE_FILTER` |
| `parity_highlow_exclude` | `hard_exclude` | `96.09%` | `80.2%` | `2,214,188` | `USER_PREFERENCE_FILTER` |
| `decade_section_cap` | `hard_exclude` | `89.42%` | `75.03%` | `2,071,282` | `USER_PREFERENCE_FILTER` |
| `same_last_digit_cap` | `hard_exclude` | `92.45%` | `69.08%` | `1,907,143` | `CROWD_AVOIDANCE_EV` |
| `number_theory_caps` | `hard_exclude` | `98.61%` | `68.43%` | `1,889,119` | `USER_PREFERENCE_FILTER` |
| `historical_match_exclude` | `hard_exclude` | `87.12%` | `59.54%` | `1,643,675` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `hard_exclude` | `96.07%` | `59.54%` | `1,643,675` | `USER_PREFERENCE_FILTER` |

## 9. Reality Check & Scientific Summary Footer (`INV-08`)
- **Statutory Payout Ratio:** `55%` (Regular-draw absolute EV remains negative; Anti-Crowd minimizes split-risk and maximizes conditional payout share.)
- **Estimated Relative Jackpot Lift:** `1.0x` vs Uniform Quick-Pick
- **Honest Reality Summary:** Core 1 Null Lab confirms historical draws are consistent with uniform randomness; Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds.
- **Commit Entry Hash:** `7a037053b12027f6e1cf6b54856d778e9945ba1e9f0bd4e78adab3e0b69bdcf8`
