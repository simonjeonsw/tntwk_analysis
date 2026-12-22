# 9-Section Explainability Report — `kr_lotto645` (MODE_C)

## 1. Header, Provenance & Honest Baseline Banner
- **Game:** South Korea Lotto 6/45 (로또 6/45) (`kr_lotto645`) | **Target Draw:** `1256`
- **Mode:** `MODE_C` | **Master Seed:** `2026122100` | **Config SHA-256:** `3fbf9ff43ec8d39d...`
- **Crowd-EV Model Mode:** `EMPIRICAL_NB2_GLM_DECONV` | **Mixture Weights:** `{'w_ev': 0.5, 'w_hyp': 0.3, 'w_rand': 0.2}`
- **Commit Ledger Hash:** `816869f44b361a531effc8f8cba6a85b83addf7ea868a6fef640fdcd25bdde4d` | **RNG Watchdog:** **`GREEN`**
- **Exact Null Noise Baseline:** Single-ball hits `167.3` ± 2σ, Mean Gap `6.5`, Bonferroni MDE80 `±29.5%`

## 2. Executive Portfolio Table
| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Rel. Jackpot Share Lift | LZ Norm |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `13 14 15 29 34 35` | `-` | `140` | `6` | `4` | `0.8356` | `12.1824` | `1.1968x (+19.7%)` | `None` |
| 2 | `13 14 36 37 41 42` | `-` | `183` | `5` | `3` | `0.8672` | `12.6438` | `1.1531x (+15.3%)` | `None` |
| 3 | `15 29 34 36 37 41` | `-` | `192` | `8` | `4` | `0.8962` | `13.0661` | `1.1159x (+11.6%)` | `None` |
| 4 | `13 15 29 35 36 42` | `-` | `170` | `8` | `4` | `0.8641` | `12.5991` | `1.1572x (+15.7%)` | `None` |
| 5 | `14 34 35 37 41 42` | `-` | `203` | `8` | `3` | `0.9826` | `14.3262` | `1.0177x (+1.8%)` | `None` |

## 3. Portfolio Diversity & Wheeling Certificate
- **Effective Ticket Pool Size ($N_{\text{eff}}$):** `5,679,422.2` (Collapse Guard `<10,000`: `False`)
- **Justification Tag (`INV-08`):** **`VARIANCE_SHAPING_ONLY`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*
- **Pairwise Overlap Matrix:** `[[6, 2, 3, 4, 3], [2, 6, 3, 3, 4], [3, 3, 6, 3, 3], [4, 3, 3, 6, 2], [3, 4, 3, 2, 6]]`
- **Pairwise Ticket-Distance / Binary-Hamming:** `dist=[[0, 4, 3, 2, 3], [4, 0, 3, 3, 2], [3, 3, 0, 3, 3], [2, 3, 3, 0, 4], [3, 2, 3, 4, 0]]`, `hamming=[[0, 8, 6, 4, 6], [8, 0, 6, 6, 4], [6, 6, 0, 6, 6], [4, 6, 6, 0, 8], [6, 4, 6, 8, 0]]`
- **Covering Wheel Certificate:** `Wheel: v=10, k=6, target=3-if-3, B=5 tickets -> 3-subset coverage = 71.67% (86/120) | Note: VARIANCE_SHAPING_ONLY`

## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)
| Ball | Deconv $\hat{\gamma}_n$ | `freq_rolling_v1` | `survival_hazard_cutoff_v1` | `record_proximity_v1` | `temporal_overlay_potential_v1` | `cooccurrence_network_v1` | `recursive_meta_rank_v1` |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **13** | `+0.0044` | 0.95 | 0.58 | 0.85 | 0.73 | 0.91 | 0.00 |
| **14** | `-0.0101` | 0.55 | 0.67 | 0.06 | 0.64 | 0.70 | 0.36 |
| **15** | `-0.0136` | 0.64 | 0.05 | 0.93 | 0.45 | 0.50 | 0.58 |
| **29** | `-0.0312` | 0.25 | 0.52 | 0.57 | 0.48 | 0.14 | 0.69 |
| **34** | `-0.0038` | 0.77 | 0.82 | 0.64 | 0.39 | 1.00 | 0.89 |
| **35** | `-0.0126` | 0.45 | 0.82 | 0.73 | 0.57 | 0.23 | 0.98 |
| **36** | `-0.0276` | 0.57 | 0.94 | 0.23 | 0.52 | 0.39 | 0.69 |
| **37** | `-0.0077` | 0.36 | 0.41 | 0.91 | 0.41 | 0.57 | 0.30 |
| **41** | `-0.0202` | 0.27 | 0.94 | 0.25 | 0.14 | 0.02 | 1.00 |
| **42** | `-0.0165` | 0.66 | 0.31 | 0.70 | 0.43 | 0.20 | 0.65 |

## 5. Recursive Meta-Rank Lineage Trace ("3x Twist" Audit)
- **Kendall's $\tau$ Stability:** `{1: 0.9636, 2: 0.0817, 3: -0.0235}` | **ADR-003 Level-1 Slot Test:** Chi2 `p=0.37338478681758724`, Perm `p=0.17647058823529413`
  - Ball `13`: `L1=#6 -> L2=#35 -> L3=#44` (Consensus `0.2909`)
  - Ball `14`: `L1=#42 -> L2=#6 -> L3=#28` (Consensus `0.4909`)
  - Ball `15`: `L1=#15 -> L2=#21 -> L3=#1` (Consensus `0.5455`)
  - Ball `29`: `L1=#21 -> L2=#1 -> L3=#18` (Consensus `0.5773`)
  - Ball `34`: `L1=#36 -> L2=#30 -> L3=#2` (Consensus `0.6455`)
  - Ball `35`: `L1=#36 -> L2=#30 -> L3=#2` (Consensus `0.7318`)
  - Ball `36`: `L1=#21 -> L2=#1 -> L3=#18` (Consensus `0.5773`)
  - Ball `37`: `L1=#29 -> L2=#36 -> L3=#13` (Consensus `0.4773`)

## 6. Absence Lifecycle, Hazard & Record-Proximity Panel
- **Empirical Mean Gap vs Geometric:** `6.458` vs `6.5` | **Weibull $\kappa$:** `0.9874`
- **Hazard Strata Chi2 p-value:** `0.886468` | **Cold Cutoff Threshold:** `30.0`

## 7. 2D Slip Matrix Temporal Overlay Visualization
- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p=0.982072`
```text
 01H   02H   03H   04S   05H   06S   07H
 08H   09S   10H   11H   12S  [13H] [14C]
[15H]  16C   17H   18S   19C   20S   21H
 22H   23C   24S   25H   26H   27H   28S
[29S]  30H   31S   32S   33C  [34H] [35H]
[36S] [37H]  38H   39S   40S  [41C] [42H]
 43S   44S   45C    .     .     .     .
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
- **Estimated Relative Jackpot Lift:** `1.1281x` vs Uniform Quick-Pick
- **Honest Reality Summary:** Core 1 Null Lab confirms historical draws are consistent with uniform randomness; Anti-Crowd EV improves conditional payout share upon winning without altering raw hit odds.
- **Commit Entry Hash:** `816869f44b361a531effc8f8cba6a85b83addf7ea868a6fef640fdcd25bdde4d`
