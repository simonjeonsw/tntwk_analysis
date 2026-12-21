# 9-Section Explainability Report — `tw_superlotto638` (MODE_C)

## 1. Header, Provenance & Honest Baseline Banner
- **Game:** Taiwan Super Lotto (威力彩 6/38 + 1/8) (`tw_superlotto638`) | **Target Draw:** `next_after_115102`
- **Mode:** `MODE_C` | **Master Seed:** `2026122100` | **Config SHA-256:** `2cc3e6acf7ea7d30...`
- **Commit Ledger Hash:** `89fcf56f58a1964b37619ab158683fe5c48505273c84c2c2136e8486be5319f9` | **RNG Watchdog:** **`AMBER`**
- **Exact Null Noise Baseline:** Single-ball hits `311.7` ± 2σ, Mean Gap `5.33`, Bonferroni MDE80 `±21.1%`

## 2. Executive Portfolio Table
| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Jackpot Lift | LZ Norm |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `01 04 11 24 36 38` | `03` | `114` | `10` | `2` | `0.7147` | `1.7868` | `1.269x (+26.9%)` | `1.0` |
| 2 | `12 14 25 27 32 35` | `05` | `145` | `8` | `3` | `0.7219` | `1.8048` | `1.2608x (+26.1%)` | `1.0` |
| 3 | `03 18 22 29 34 37` | `07` | `143` | `8` | `3` | `0.7589` | `1.8973` | `1.2202x (+22.0%)` | `1.0` |
| 4 | `13 16 20 23 26 31` | `01` | `129` | `6` | `3` | `0.8996` | `2.2489` | `1.0833x (+8.3%)` | `0.8` |
| 5 | `02 06 09 28 30 33` | `06` | `108` | `8` | `2` | `1.1209` | `2.8023` | `0.9129x (-8.7%)` | `1.0` |

## 3. Portfolio Diversity & Wheeling Certificate
- **Effective Ticket Pool Size ($N_{\text{eff}}$):** `1,634,620.2` (Collapse Guard `<10,000`: `False`)
- **Justification Tag (`INV-08`):** **`VARIANCE_SHAPING_ONLY`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*
- **Pairwise Overlap Matrix:** `[[6, 0, 0, 0, 0], [0, 6, 0, 0, 0], [0, 0, 6, 0, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 6]]`
- **Pairwise Ticket-Distance / Binary-Hamming:** `dist=[[0, 6, 6, 6, 6], [6, 0, 6, 6, 6], [6, 6, 0, 6, 6], [6, 6, 6, 0, 6], [6, 6, 6, 6, 0]]`, `hamming=[[0, 12, 12, 12, 12], [12, 0, 12, 12, 12], [12, 12, 0, 12, 12], [12, 12, 12, 0, 12], [12, 12, 12, 12, 0]]`
- **Covering Wheel Certificate:** `Wheel: v=10, k=6, target=3-if-3, B=6 tickets -> 3-subset coverage = 80.83% (97/120) | Note: VARIANCE_SHAPING_ONLY`

## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)
| Ball | Deconv $\hat{\gamma}_n$ | `freq_rolling_v1` | `survival_hazard_cutoff_v1` | `record_proximity_v1` | `temporal_overlay_potential_v1` | `cooccurrence_network_v1` | `recursive_meta_rank_v1` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **01** | `N/A` | 0.35 | 0.03 | 0.89 | 0.30 | 0.76 | 1.00 |
| **02** | `N/A` | 0.41 | 0.50 | 0.26 | 0.51 | 0.14 | 0.76 |
| **03** | `N/A` | 0.65 | 0.11 | 0.62 | 0.84 | 0.95 | 0.95 |
| **04** | `N/A` | 0.24 | 0.92 | 0.95 | 0.86 | 0.86 | 0.89 |
| **06** | `N/A` | 0.57 | 0.96 | 0.97 | 0.46 | 0.59 | 0.05 |
| **09** | `N/A` | 0.89 | 0.34 | 0.07 | 0.43 | 0.00 | 0.26 |
| **11** | `N/A` | 0.27 | 1.00 | 1.00 | 0.78 | 0.49 | 0.68 |
| **12** | `N/A` | 0.19 | 0.70 | 0.43 | 0.57 | 0.32 | 0.53 |
| **13** | `N/A` | 0.08 | 0.34 | 0.07 | 0.14 | 0.19 | 0.22 |
| **14** | `N/A` | 0.97 | 0.50 | 0.30 | 0.05 | 0.92 | 0.15 |
| **16** | `N/A` | 0.22 | 0.16 | 0.76 | 0.49 | 0.65 | 0.19 |
| **18** | `N/A` | 0.73 | 0.34 | 0.07 | 0.62 | 0.11 | 0.84 |
| **20** | `N/A` | 0.30 | 0.34 | 0.07 | 0.59 | 0.35 | 0.08 |
| **22** | `N/A` | 0.32 | 0.50 | 0.19 | 0.19 | 0.62 | 0.35 |
| **23** | `N/A` | 0.46 | 0.22 | 0.68 | 0.32 | 0.41 | 0.41 |
| **24** | `N/A` | 0.62 | 0.70 | 0.32 | 0.22 | 1.00 | 0.58 |
| **25** | `N/A` | 0.95 | 0.85 | 0.54 | 0.35 | 0.68 | 0.62 |
| **26** | `N/A` | 0.70 | 0.61 | 0.86 | 0.81 | 0.78 | 0.26 |

## 5. Recursive Meta-Rank Lineage Trace ("3x Twist" Audit)
- **Kendall's $\tau$ Stability:** `{1: 0.9618, 2: 0.483, 3: 0.2255}` | **ADR-003 Level-1 Slot Test:** Chi2 `p=0.44161050906492155`, Perm `p=0.39215686274509803`
  - Ball `01`: `L1=#27 -> L2=#33 -> L3=#11` (Consensus `0.7027`)
  - Ball `02`: `L1=#22 -> L2=#28 -> L3=#4` (Consensus `0.5946`)
  - Ball `03`: `L1=#27 -> L2=#33 -> L3=#11` (Consensus `0.6378`)
  - Ball `04`: `L1=#27 -> L2=#33 -> L3=#11` (Consensus `0.6216`)
  - Ball `06`: `L1=#13 -> L2=#9 -> L3=#36` (Consensus `0.3189`)
  - Ball `09`: `L1=#3 -> L2=#13 -> L3=#27` (Consensus `0.4324`)
  - Ball `11`: `L1=#27 -> L2=#33 -> L3=#11` (Consensus `0.573`)
  - Ball `12`: `L1=#35 -> L2=#23 -> L3=#33` (Consensus `0.5189`)

## 6. Absence Lifecycle, Hazard & Record-Proximity Panel
- **Empirical Mean Gap vs Geometric:** `5.316` vs `5.333` | **Weibull $\kappa$:** `1.0028`
- **Hazard Strata Chi2 p-value:** `0.263828` | **Cold Cutoff Threshold:** `30.0`

## 7. 2D Slip Matrix Temporal Overlay Visualization
- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p=0.887025`
```text
[01H] [02S] [03S] [04H]  05C  [06H]  07S
 08S  [09C]  10H  [11H] [12S] [13S] [14S]
 15C  [16H]  17S  [18C]  19S  [20C]  21H
[22S] [23H] [24S] [25C] [26H] [27H] [28S]
[29S] [30S] [31S] [32S] [33H] [34S] [35H]
[36H] [37H] [38S]   .     .     .     .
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
- **Estimated Relative Jackpot Lift:** `1.1492x` vs Uniform Quick-Pick
- **Honest Reality Summary:** Core 1 Null Lab confirms historical draws are consistent with uniform randomness; Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds.
- **Commit Entry Hash:** `89fcf56f58a1964b37619ab158683fe5c48505273c84c2c2136e8486be5319f9`
