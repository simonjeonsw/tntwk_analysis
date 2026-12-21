# 9-Section Explainability Report — `tw_biglotto649` (MODE_C)

## 1. Header, Provenance & Honest Baseline Banner
- **Game:** Taiwan Big Lotto (大樂透 6/49) (`tw_biglotto649`) | **Target Draw:** `next_after_115115`
- **Mode:** `MODE_C` | **Master Seed:** `2026122100` | **Config SHA-256:** `2cc3e6acf7ea7d30...`
- **Commit Ledger Hash:** `d301cd4dfd1c0eb142ed331ec31b39ae0551e9a165117f034f22db864cd36aff` | **RNG Watchdog:** **`AMBER`**
- **Exact Null Noise Baseline:** Single-ball hits `307.2` ± 2σ, Mean Gap `7.17`, Bonferroni MDE80 `±22.1%`

## 2. Executive Portfolio Table
| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Jackpot Lift | LZ Norm |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `02 14 34 37 43 49` | `-` | `179` | `7` | `3` | `0.65` | `1.625` | `1.346x (+34.6%)` | `1.0` |
| 2 | `15 24 30 41 44 47` | `-` | `201` | `7` | `3` | `0.7042` | `1.7604` | `1.2811x (+28.1%)` | `1.0` |
| 3 | `05 11 16 22 36 39` | `-` | `129` | `7` | `3` | `0.8601` | `2.1501` | `1.1192x (+11.9%)` | `1.0` |
| 4 | `03 07 13 32 35 46` | `-` | `136` | `10` | `4` | `0.7939` | `1.9848` | `1.1837x (+18.4%)` | `1.0` |
| 5 | `12 21 23 29 40 45` | `-` | `170` | `8` | `4` | `0.8601` | `2.1501` | `1.1192x (+11.9%)` | `1.0` |

## 3. Portfolio Diversity & Wheeling Certificate
- **Effective Ticket Pool Size ($N_{\text{eff}}$):** `9,892,314.3` (Collapse Guard `<10,000`: `False`)
- **Justification Tag (`INV-08`):** **`VARIANCE_SHAPING_ONLY`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*
- **Pairwise Overlap Matrix:** `[[6, 0, 0, 0, 0], [0, 6, 0, 0, 0], [0, 0, 6, 0, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 6]]`
- **Pairwise Ticket-Distance / Binary-Hamming:** `dist=[[0, 6, 6, 6, 6], [6, 0, 6, 6, 6], [6, 6, 0, 6, 6], [6, 6, 6, 0, 6], [6, 6, 6, 6, 0]]`, `hamming=[[0, 12, 12, 12, 12], [12, 0, 12, 12, 12], [12, 12, 0, 12, 12], [12, 12, 12, 0, 12], [12, 12, 12, 12, 0]]`
- **Covering Wheel Certificate:** `Wheel: v=10, k=6, target=3-if-3, B=6 tickets -> 3-subset coverage = 80.83% (97/120) | Note: VARIANCE_SHAPING_ONLY`

## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)
| Ball | Deconv $\hat{\gamma}_n$ | `freq_rolling_v1` | `survival_hazard_cutoff_v1` | `record_proximity_v1` | `temporal_overlay_potential_v1` | `cooccurrence_network_v1` | `recursive_meta_rank_v1` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **02** | `N/A` | 0.65 | 0.72 | 0.62 | 0.54 | 0.96 | 0.67 |
| **03** | `N/A` | 0.46 | 0.34 | 0.12 | 0.52 | 0.31 | 0.64 |
| **05** | `N/A` | 0.31 | 0.43 | 0.94 | 0.65 | 0.56 | 0.21 |
| **07** | `N/A` | 0.23 | 0.80 | 0.33 | 0.79 | 0.67 | 0.12 |
| **11** | `N/A` | 0.88 | 0.19 | 0.57 | 0.67 | 0.94 | 0.64 |
| **12** | `N/A` | 0.83 | 0.80 | 0.38 | 0.58 | 0.33 | 0.17 |
| **13** | `N/A` | 0.75 | 0.80 | 0.31 | 0.60 | 0.46 | 0.42 |
| **14** | `N/A` | 0.69 | 0.88 | 0.72 | 0.56 | 0.15 | 0.10 |
| **15** | `N/A` | 0.96 | 0.88 | 0.77 | 0.81 | 0.98 | 0.25 |
| **16** | `N/A` | 0.58 | 0.72 | 0.52 | 0.88 | 0.71 | 0.38 |
| **21** | `N/A` | 0.27 | 0.25 | 0.29 | 0.33 | 0.65 | 0.94 |
| **22** | `N/A` | 0.33 | 0.97 | 0.88 | 0.96 | 0.75 | 0.47 |
| **23** | `N/A` | 0.81 | 0.07 | 0.65 | 0.92 | 0.92 | 0.92 |
| **24** | `N/A` | 0.44 | 0.07 | 0.67 | 0.69 | 0.04 | 0.08 |
| **29** | `N/A` | 0.48 | 0.15 | 0.75 | 1.00 | 0.35 | 0.98 |
| **30** | `N/A` | 0.12 | 0.93 | 0.79 | 0.90 | 0.88 | 0.54 |
| **32** | `N/A` | 0.67 | 0.34 | 0.15 | 0.23 | 0.58 | 0.51 |
| **34** | `N/A` | 0.19 | 0.97 | 0.96 | 0.21 | 0.27 | 0.73 |

## 5. Recursive Meta-Rank Lineage Trace ("3x Twist" Audit)
- **Kendall's $\tau$ Stability:** `{1: 0.9638, 2: 0.4433, 3: 0.4545}` | **ADR-003 Level-1 Slot Test:** Chi2 `p=0.31719919136053926`, Perm `p=0.23529411764705882`
  - Ball `02`: `L1=#37 -> L2=#33 -> L3=#4` (Consensus `0.6`)
  - Ball `03`: `L1=#31 -> L2=#26 -> L3=#11` (Consensus `0.5875`)
  - Ball `05`: `L1=#37 -> L2=#33 -> L3=#4` (Consensus `0.4542`)
  - Ball `07`: `L1=#43 -> L2=#34 -> L3=#35` (Consensus `0.4083`)
  - Ball `11`: `L1=#12 -> L2=#11 -> L3=#5` (Consensus `0.5875`)
  - Ball `12`: `L1=#1 -> L2=#13 -> L3=#23` (Consensus `0.425`)
  - Ball `13`: `L1=#20 -> L2=#14 -> L3=#28` (Consensus `0.5167`)
  - Ball `14`: `L1=#16 -> L2=#6 -> L3=#41` (Consensus `0.3875`)

## 6. Absence Lifecycle, Hazard & Record-Proximity Panel
- **Empirical Mean Gap vs Geometric:** `7.144` vs `7.167` | **Weibull $\kappa$:** `1.0013`
- **Hazard Strata Chi2 p-value:** `0.479386` | **Cold Cutoff Threshold:** `30.0`

## 7. 2D Slip Matrix Temporal Overlay Visualization
- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p=0.94846`
```text
 01H  [02H] [03S]  04S  [05H]  06H  [07S]
 08C   09H   10H  [11H] [12S] [13C] [14H]
[15H] [16H]  17H   18S   19H   20H  [21S]
[22V] [23H] [24H]  25S   26S   27S   28C
[29V] [30H]  31S  [32S]  33H  [34H] [35S]
[36H] [37H]  38H  [39S] [40C] [41H]  42S
[43H] [44S] [45C] [46H] [47S]  48C  [49C]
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
| `historical_match_exclude` | `hard_exclude` | `95.45%` | `71.08%` | `9,939,437` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `hard_exclude` | `98.47%` | `71.08%` | `9,939,437` | `USER_PREFERENCE_FILTER` |

## 9. Reality Check & Scientific Summary Footer (`INV-08`)
- **Statutory Payout Ratio:** `56%` (Regular-draw absolute EV remains negative; Anti-Crowd minimizes split-risk and maximizes conditional payout share.)
- **Estimated Relative Jackpot Lift:** `1.2098x` vs Uniform Quick-Pick
- **Honest Reality Summary:** Core 1 Null Lab confirms historical draws are consistent with uniform randomness; Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds.
- **Commit Entry Hash:** `d301cd4dfd1c0eb142ed331ec31b39ae0551e9a165117f034f22db864cd36aff`
