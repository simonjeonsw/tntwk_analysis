# 9-Section Explainability Report — `kr_lotto645` (MODE_C)

## 1. Header, Provenance & Honest Baseline Banner
- **Game:** South Korea Lotto 6/45 (로또 6/45) (`kr_lotto645`) | **Target Draw:** `next_after_1255`
- **Mode:** `MODE_C` | **Master Seed:** `2026122100` | **Config SHA-256:** `2cc3e6acf7ea7d30...`
- **Commit Ledger Hash:** `9130ee98316e09cbca1c336c9a24870a4404964c2ca3815f191e930e376e91ae` | **RNG Watchdog:** **`AMBER`**
- **Exact Null Noise Baseline:** Single-ball hits `167.3` ± 2σ, Mean Gap `6.5`, Bonferroni MDE80 `±29.5%`

## 2. Executive Portfolio Table
| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Jackpot Lift | LZ Norm |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `04 23 36 38 43 45` | `-` | `189` | `8` | `3` | `0.5881` | `8.5742` | `1.7001x (+70.0%)` | `1.0` |
| 2 | `13 22 31 34 42 44` | `-` | `186` | `9` | `2` | `0.626` | `9.1269` | `1.5973x (+59.7%)` | `0.8` |
| 3 | `01 14 16 20 35 39` | `-` | `125` | `6` | `3` | `0.7547` | `11.0034` | `1.325x (+32.5%)` | `1.0` |
| 4 | `02 06 10 21 24 41` | `-` | `104` | `9` | `2` | `0.8744` | `12.748` | `1.1437x (+14.4%)` | `0.8` |
| 5 | `03 08 12 15 29 37` | `-` | `104` | `10` | `4` | `1.1115` | `16.2052` | `0.8997x (-10.0%)` | `1.0` |

## 3. Portfolio Diversity & Wheeling Certificate
- **Effective Ticket Pool Size ($N_{\text{eff}}$):** `5,635,001.2` (Collapse Guard `<10,000`: `False`)
- **Justification Tag (`INV-08`):** **`VARIANCE_SHAPING_ONLY`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*
- **Pairwise Overlap Matrix:** `[[6, 0, 0, 0, 0], [0, 6, 0, 0, 0], [0, 0, 6, 0, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 6]]`
- **Pairwise Ticket-Distance / Binary-Hamming:** `dist=[[0, 6, 6, 6, 6], [6, 0, 6, 6, 6], [6, 6, 0, 6, 6], [6, 6, 6, 0, 6], [6, 6, 6, 6, 0]]`, `hamming=[[0, 12, 12, 12, 12], [12, 0, 12, 12, 12], [12, 12, 0, 12, 12], [12, 12, 12, 0, 12], [12, 12, 12, 12, 0]]`
- **Covering Wheel Certificate:** `Wheel: v=10, k=6, target=3-if-3, B=6 tickets -> 3-subset coverage = 80.83% (97/120) | Note: VARIANCE_SHAPING_ONLY`

## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)
| Ball | Deconv $\hat{\gamma}_n$ | `freq_rolling_v1` | `survival_hazard_cutoff_v1` | `record_proximity_v1` | `temporal_overlay_potential_v1` | `cooccurrence_network_v1` | `recursive_meta_rank_v1` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **01** | `+0.0029` | 0.43 | 0.36 | 0.61 | 1.00 | 0.77 | 0.41 |
| **02** | `+0.0075` | 0.07 | 0.82 | 0.59 | 0.98 | 0.18 | 0.93 |
| **03** | `+0.0204` | 0.61 | 0.00 | 1.00 | 0.95 | 0.73 | 0.05 |
| **04** | `+0.0189` | 0.20 | 0.67 | 0.06 | 0.91 | 0.25 | 0.48 |
| **06** | `+0.0109` | 0.73 | 0.22 | 0.30 | 0.86 | 0.66 | 0.51 |
| **08** | `+0.0070` | 0.09 | 0.45 | 0.82 | 0.93 | 0.34 | 0.58 |
| **10** | `+0.0170` | 0.05 | 0.07 | 0.80 | 0.89 | 0.43 | 0.86 |
| **12** | `+0.0235` | 0.68 | 0.22 | 0.34 | 0.75 | 0.95 | 0.25 |
| **13** | `+0.0044` | 0.95 | 0.58 | 0.85 | 0.73 | 0.91 | 0.00 |
| **14** | `-0.0101` | 0.55 | 0.67 | 0.06 | 0.64 | 0.70 | 0.36 |
| **15** | `-0.0136` | 0.64 | 0.05 | 0.93 | 0.45 | 0.50 | 0.58 |
| **16** | `-0.0036` | 1.00 | 0.67 | 0.06 | 0.18 | 0.82 | 0.19 |
| **20** | `+0.0022` | 0.48 | 0.22 | 0.45 | 0.70 | 0.59 | 0.82 |
| **21** | `-0.0117` | 0.32 | 0.45 | 0.75 | 0.61 | 0.61 | 0.19 |
| **22** | `-0.0142` | 0.41 | 0.45 | 0.68 | 0.32 | 0.07 | 0.73 |
| **23** | `-0.0073` | 0.75 | 0.67 | 0.06 | 0.00 | 0.09 | 0.23 |
| **24** | `+0.0054` | 0.82 | 0.94 | 0.18 | 0.05 | 0.52 | 0.34 |
| **29** | `-0.0312` | 0.25 | 0.52 | 0.57 | 0.48 | 0.14 | 0.69 |

## 5. Recursive Meta-Rank Lineage Trace ("3x Twist" Audit)
- **Kendall's $\tau$ Stability:** `{1: 0.9636, 2: 0.0817, 3: -0.0235}` | **ADR-003 Level-1 Slot Test:** Chi2 `p=0.37338478681758724`, Perm `p=0.17647058823529413`
  - Ball `01`: `L1=#21 -> L2=#1 -> L3=#18` (Consensus `0.5`)
  - Ball `02`: `L1=#36 -> L2=#30 -> L3=#2` (Consensus `0.7045`)
  - Ball `03`: `L1=#15 -> L2=#21 -> L3=#1` (Consensus `0.3273`)
  - Ball `04`: `L1=#29 -> L2=#36 -> L3=#13` (Consensus `0.5227`)
  - Ball `06`: `L1=#21 -> L2=#1 -> L3=#18` (Consensus `0.5273`)
  - Ball `08`: `L1=#29 -> L2=#36 -> L3=#13` (Consensus `0.5455`)
  - Ball `10`: `L1=#45 -> L2=#23 -> L3=#10` (Consensus `0.6273`)
  - Ball `12`: `L1=#21 -> L2=#1 -> L3=#18` (Consensus `0.4545`)

## 6. Absence Lifecycle, Hazard & Record-Proximity Panel
- **Empirical Mean Gap vs Geometric:** `6.458` vs `6.5` | **Weibull $\kappa$:** `0.9874`
- **Hazard Strata Chi2 p-value:** `0.886468` | **Cold Cutoff Threshold:** `30.0`

## 7. 2D Slip Matrix Temporal Overlay Visualization
- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p=0.982072`
```text
[01H] [02H] [03H] [04S]  05H  [06S]  07H
[08H]  09S  [10H]  11H  [12S] [13H] [14C]
[15H] [16C]  17H   18S   19C  [20S] [21H]
[22H] [23C] [24S]  25H   26H   27H   28S
[29S]  30H  [31S]  32S   33C  [34H] [35H]
[36S] [37H] [38H] [39S]  40S  [41C] [42H]
[43S] [44S] [45C]   .     .     .     .
```

## 8. Structural Filter Waterfall & Justification Tag Audit
| Filter | Mode | Individual Pass % | Cumulative Pass % | Remaining | Tag |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `generalized_ap_filter` | `hard_exclude` | `92.37%` | `92.37%` | `7,523,715` | `CROWD_AVOIDANCE_EV` |
| `consecutive_run_filter` | `hard_exclude` | `98.74%` | `91.59%` | `7,459,666` | `CROWD_AVOIDANCE_EV` |
| `ac_value_band` | `hard_exclude` | `95.35%` | `88.52%` | `7,209,690` | `USER_PREFERENCE_FILTER` |
| `sum_band` | `hard_exclude` | `95.88%` | `85.64%` | `6,975,392` | `USER_PREFERENCE_FILTER` |
| `parity_highlow_exclude` | `hard_exclude` | `95.72%` | `84.06%` | `6,846,425` | `USER_PREFERENCE_FILTER` |
| `decade_section_cap` | `hard_exclude` | `93.37%` | `80.58%` | `6,563,379` | `USER_PREFERENCE_FILTER` |
| `same_last_digit_cap` | `hard_exclude` | `91.05%` | `73.23%` | `5,964,306` | `CROWD_AVOIDANCE_EV` |
| `number_theory_caps` | `hard_exclude` | `98.17%` | `72.41%` | `5,897,615` | `USER_PREFERENCE_FILTER` |
| `historical_match_exclude` | `hard_exclude` | `96.44%` | `69.83%` | `5,687,933` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `hard_exclude` | `98.02%` | `69.83%` | `5,687,933` | `USER_PREFERENCE_FILTER` |

## 9. Reality Check & Scientific Summary Footer (`INV-08`)
- **Statutory Payout Ratio:** `50%` (Regular-draw absolute EV remains negative; Anti-Crowd minimizes split-risk and maximizes conditional payout share.)
- **Estimated Relative Jackpot Lift:** `1.3332x` vs Uniform Quick-Pick
- **Honest Reality Summary:** Core 1 Null Lab confirms historical draws are consistent with uniform randomness; Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds.
- **Commit Entry Hash:** `9130ee98316e09cbca1c336c9a24870a4404964c2ca3815f191e930e376e91ae`
