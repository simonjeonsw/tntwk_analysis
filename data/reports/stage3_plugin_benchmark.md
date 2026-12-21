# Stage 3 Core 2 Plugin Benchmark & Orthogonality Report (All 3 Games)
**Holdout Vault Status:** Strictly Locked (`holdout_vault_opened: false` — evaluated on Dev spans only)

## Game: `kr_lotto645` (South Korea Lotto 6/45 (로또 6/45))
- Dev Span: `1..1055` | Walk-Forward Window: `60` draws | Placebo Streams: `B=50`

### 1. Per-Plugin Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Placebo
| Plugin ID | Status | Mean $\Delta\text{Bits}$ | 95% CI | $p_{\text{placebo}}$ | FDR-$q$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `freq_rolling_v1` | `OK` | `-0.017082` | `[-0.05097, +0.01741]` | `0.6863` | `0.7813` |
| `streak_transition_v1` | `OK` | `-0.014216` | `[-0.05176, +0.02105]` | `0.7059` | `0.7813` |
| `survival_hazard_cutoff_v1` | `OK` | `-0.015964` | `[-0.05732, +0.02492]` | `0.6863` | `0.7813` |
| `record_proximity_v1` | `OK` | `+0.012262` | `[-0.02273, +0.04349]` | `0.0980` | `0.6860` |
| `calendar_resonance_v1` | `OK` | `-0.026098` | `[-0.06433, +0.01396]` | `0.7843` | `0.7843` |
| `temporal_overlay_potential_v1` | `OK` | `-0.006022` | `[-0.04734, +0.02804]` | `0.3137` | `0.7320` |
| `cooccurrence_network_v1` | `OK` | `-0.010658` | `[-0.04775, +0.02896]` | `0.4314` | `0.7813` |
| `tw_draw_order_v1` | `OK` | `+0.007058` | `[-0.03097, +0.04688]` | `0.1961` | `0.6864` |
| `tuopai_cotrigger_v1` | `OK` | `-0.002610` | `[-0.04341, +0.03977]` | `0.2941` | `0.7320` |
| `banlu_miner_v1` | `OK` | `-0.029367` | `[-0.06138, +0.00767]` | `0.7255` | `0.7813` |
| `taiwan_carry_diag_v1` | `OK` | `-0.014840` | `[-0.05764, +0.01794]` | `0.6471` | `0.7813` |
| `bonus_spillover_v1` | `OK` | `-0.021332` | `[-0.06767, +0.01983]` | `0.5294` | `0.7813` |
| `tech_indicators_v1` | `OK` | `+0.005568` | `[-0.02854, +0.03275]` | `0.1765` | `0.6864` |
| `recursive_meta_rank_v1` | `OK` | `+0.037159` | `[-0.00154, +0.07253]` | `0.0196` | `0.2744` |

### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard
- **Purged OOS Mean $\Delta\text{Bits}$:** `-0.020528` (95% CI `[-0.043803, 0.003226]`, `n=585` draws) -> **`NO_PREDICTIVE_LIFT_VS_UNIFORM`**
- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `['current_gap']` (remaining stamped `NOISE_IMPORTANCE`)

### 3. Recursive Meta-Rank ("3x Twist") & ADR-003 Level-1 Slot Diagnostic
- **Kendall's $\tau$ Stability by Level:** `{'1': 0.975, '2': 0.187, '3': 0.1336}`
- **Level-1 Slot Uniformity:** Chi2 `p=0.7404866694161212`, Perm `p=0.6291390728476821` -> **`LEVEL1_NOISE_WARNING (p_perm > 0.05)`**

### 4. Record-Proximity Episode Bounce Audit (Deduplicated, Right-Censored Excluded)
| Band | Resolved Ep. | Right-Censored | Obs Bounce | Geom Null | $z$ | $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.70,0.85)` | `194` | `0` | `67.0%` | `72.3%` | `-1.67` | `0.0951` |
| `[0.85,1.00)` | `106` | `0` | `39.6%` | `48.1%` | `-1.77` | `0.0769` |
| `[1.00,99.00)` | `73` | `0` | `9.6%` | `13.0%` | `-0.86` | `0.3891` |

### 5. Calendar & Lunar Exposure-Normalized Lift
| Rule | Exposures | Hits | Lift | $p$ |
| :--- | :---: | :---: | :---: | :---: |
| `gregorian_month` | `1055` | `148` | `1.052x` | `0.4970` |
| `gregorian_day` | `1055` | `137` | `0.974x` | `0.7858` |
| `year_2digit` | `1055` | `155` | `1.102x` | `0.2046` |
| `month_plus_day` | `1055` | `142` | `1.010x` | `0.8920` |
| `abs_month_minus_day` | `1021` | `141` | `1.036x` | `0.6453` |
| `iso_week` | `907` | `141` | `1.166x` | `0.0566` |
| `lunar_month` | `1055` | `146` | `1.038x` | `0.6184` |
| `lunar_day` | `1055` | `130` | `0.924x` | `0.3649` |

### 6. Strategy Orthogonality & Exact Exhaustive Filter Waterfall
- **PCA Effective Rank ($r_{\text{eff}}$):** **`8.739`** out of `14` active plugins (redundancy ratio `1.602x`, collinear `|r|>0.70` warnings: `2`)
- **Exhaustive Universe Filter Survival:** `5,720,466` / `8,145,060` (**`70.23%`**)
| Filter | Individual Pass % | Cumulative Pass % | Remaining Combos | Tag |
| :--- | :---: | :---: | :---: | :--- |
| `generalized_ap_filter` | `92.37%` | `92.37%` | `7,523,715` | `CROWD_AVOIDANCE_EV` |
| `consecutive_run_filter` | `98.74%` | `91.59%` | `7,459,666` | `CROWD_AVOIDANCE_EV` |
| `ac_value_band` | `95.35%` | `88.52%` | `7,209,690` | `USER_PREFERENCE_FILTER` |
| `sum_band` | `95.88%` | `85.64%` | `6,975,392` | `USER_PREFERENCE_FILTER` |
| `parity_highlow_exclude` | `95.72%` | `84.06%` | `6,846,425` | `USER_PREFERENCE_FILTER` |
| `decade_section_cap` | `93.37%` | `80.58%` | `6,563,379` | `USER_PREFERENCE_FILTER` |
| `same_last_digit_cap` | `91.05%` | `73.23%` | `5,964,306` | `CROWD_AVOIDANCE_EV` |
| `number_theory_caps` | `98.17%` | `72.41%` | `5,897,615` | `USER_PREFERENCE_FILTER` |
| `historical_match_exclude` | `97.0%` | `70.23%` | `5,720,466` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `98.02%` | `70.23%` | `5,720,466` | `USER_PREFERENCE_FILTER` |

## Game: `tw_biglotto649` (Taiwan Big Lotto (大樂透 6/49))
- Dev Span: `1..2209` | Walk-Forward Window: `60` draws | Placebo Streams: `B=50`

### 1. Per-Plugin Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Placebo
| Plugin ID | Status | Mean $\Delta\text{Bits}$ | 95% CI | $p_{\text{placebo}}$ | FDR-$q$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `freq_rolling_v1` | `OK` | `-0.009388` | `[-0.04767, +0.03854]` | `0.4118` | `1.0000` |
| `streak_transition_v1` | `OK` | `-0.013290` | `[-0.05690, +0.03665]` | `0.5686` | `1.0000` |
| `survival_hazard_cutoff_v1` | `OK` | `-0.029022` | `[-0.06991, +0.01353]` | `0.8039` | `1.0000` |
| `record_proximity_v1` | `OK` | `-0.041057` | `[-0.08462, -0.00122]` | `1.0000` | `1.0000` |
| `calendar_resonance_v1` | `OK` | `-0.020652` | `[-0.05723, +0.01449]` | `0.7059` | `1.0000` |
| `temporal_overlay_potential_v1` | `OK` | `-0.006130` | `[-0.04268, +0.02077]` | `0.4706` | `1.0000` |
| `cooccurrence_network_v1` | `OK` | `-0.039583` | `[-0.07660, -0.00605]` | `0.9804` | `1.0000` |
| `tw_draw_order_v1` | `OK` | `+0.007664` | `[-0.02818, +0.05099]` | `0.2745` | `1.0000` |
| `tuopai_cotrigger_v1` | `OK` | `-0.033035` | `[-0.07163, +0.00774]` | `0.9020` | `1.0000` |
| `banlu_miner_v1` | `OK` | `-0.016347` | `[-0.05376, +0.03203]` | `0.6078` | `1.0000` |
| `taiwan_carry_diag_v1` | `OK` | `-0.024465` | `[-0.06134, +0.01763]` | `0.5882` | `1.0000` |
| `bonus_spillover_v1` | `OK` | `-0.043033` | `[-0.07698, -0.00035]` | `0.9216` | `1.0000` |
| `tech_indicators_v1` | `OK` | `-0.050807` | `[-0.09736, -0.01463]` | `0.9804` | `1.0000` |
| `recursive_meta_rank_v1` | `OK` | `-0.023805` | `[-0.05914, +0.01843]` | `0.8235` | `1.0000` |

### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard
- **Purged OOS Mean $\Delta\text{Bits}$:** `-0.003344` (95% CI `[-0.009973, 0.002081]`, `n=1335` draws) -> **`NO_PREDICTIVE_LIFT_VS_UNIFORM`**
- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `[]` (remaining stamped `NOISE_IMPORTANCE`)

### 3. Recursive Meta-Rank ("3x Twist") & ADR-003 Level-1 Slot Diagnostic
- **Kendall's $\tau$ Stability by Level:** `{'1': 0.9507, '2': 0.5524, '3': -0.0113}`
- **Level-1 Slot Uniformity:** Chi2 `p=0.5407691457567446`, Perm `p=0.37748344370860926` -> **`LEVEL1_NOISE_WARNING (p_perm > 0.05)`**

### 4. Record-Proximity Episode Bounce Audit (Deduplicated, Right-Censored Excluded)
| Band | Resolved Ep. | Right-Censored | Obs Bounce | Geom Null | $z$ | $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.70,0.85)` | `386` | `1` | `73.1%` | `71.3%` | `+0.79` | `0.4299` |
| `[0.85,1.00)` | `197` | `1` | `47.2%` | `47.2%` | `-0.01` | `0.9917` |
| `[1.00,99.00)` | `122` | `0` | `13.9%` | `12.1%` | `+0.61` | `0.5448` |

### 5. Calendar & Lunar Exposure-Normalized Lift
| Rule | Exposures | Hits | Lift | $p$ |
| :--- | :---: | :---: | :---: | :---: |
| `gregorian_month` | `2209` | `294` | `1.087x` | `0.1272` |
| `gregorian_day` | `2209` | `293` | `1.083x` | `0.1442` |
| `year_2digit` | `2209` | `263` | `0.972x` | `0.6496` |
| `month_plus_day` | `2209` | `269` | `0.995x` | `0.9483` |
| `abs_month_minus_day` | `2130` | `269` | `1.031x` | `0.5743` |
| `iso_week` | `2081` | `256` | `1.005x` | `0.9201` |
| `lunar_month` | `2209` | `252` | `0.932x` | `0.2426` |
| `lunar_day` | `2209` | `260` | `0.961x` | `0.5163` |

### 6. Strategy Orthogonality & Exact Exhaustive Filter Waterfall
- **PCA Effective Rank ($r_{\text{eff}}$):** **`10.277`** out of `14` active plugins (redundancy ratio `1.362x`, collinear `|r|>0.70` warnings: `2`)
- **Exhaustive Universe Filter Survival:** `9,994,869` / `13,983,816` (**`71.47%`**)
| Filter | Individual Pass % | Cumulative Pass % | Remaining Combos | Tag |
| :--- | :---: | :---: | :---: | :--- |
| `generalized_ap_filter` | `93.59%` | `93.59%` | `13,087,983` | `CROWD_AVOIDANCE_EV` |
| `consecutive_run_filter` | `99.02%` | `92.98%` | `13,001,512` | `CROWD_AVOIDANCE_EV` |
| `ac_value_band` | `96.26%` | `90.41%` | `12,642,556` | `USER_PREFERENCE_FILTER` |
| `sum_band` | `95.97%` | `87.43%` | `12,226,246` | `USER_PREFERENCE_FILTER` |
| `parity_highlow_exclude` | `95.57%` | `85.59%` | `11,968,546` | `USER_PREFERENCE_FILTER` |
| `decade_section_cap` | `94.52%` | `82.83%` | `11,582,309` | `USER_PREFERENCE_FILTER` |
| `same_last_digit_cap` | `90.78%` | `75.16%` | `10,510,269` | `CROWD_AVOIDANCE_EV` |
| `number_theory_caps` | `98.49%` | `74.47%` | `10,413,308` | `USER_PREFERENCE_FILTER` |
| `historical_match_exclude` | `95.99%` | `71.47%` | `9,994,869` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `98.47%` | `71.47%` | `9,994,869` | `USER_PREFERENCE_FILTER` |

## Game: `tw_superlotto638` (Taiwan Super Lotto (威力彩 6/38 + 1/8))
- Dev Span: `1..1674` | Walk-Forward Window: `60` draws | Placebo Streams: `B=50`

### 1. Per-Plugin Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Placebo
| Plugin ID | Status | Mean $\Delta\text{Bits}$ | 95% CI | $p_{\text{placebo}}$ | FDR-$q$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `freq_rolling_v1` | `OK` | `-0.003089` | `[-0.05424, +0.04508]` | `0.4314` | `0.5562` |
| `streak_transition_v1` | `OK` | `+0.004825` | `[-0.02654, +0.05088]` | `0.1961` | `0.5416` |
| `survival_hazard_cutoff_v1` | `OK` | `+0.004322` | `[-0.03678, +0.04494]` | `0.2745` | `0.5416` |
| `record_proximity_v1` | `OK` | `-0.007358` | `[-0.04838, +0.04092]` | `0.4510` | `0.5562` |
| `calendar_resonance_v1` | `OK` | `+0.020184` | `[-0.02670, +0.06450]` | `0.0196` | `0.2548` |
| `temporal_overlay_potential_v1` | `OK` | `+0.003369` | `[-0.02805, +0.04130]` | `0.2941` | `0.5416` |
| `cooccurrence_network_v1` | `OK` | `-0.002416` | `[-0.04917, +0.03991]` | `0.2941` | `0.5416` |
| `tw_draw_order_v1` | `OK` | `+0.004193` | `[-0.02597, +0.04657]` | `0.3333` | `0.5416` |
| `tuopai_cotrigger_v1` | `OK` | `-0.011870` | `[-0.06096, +0.03116]` | `0.4706` | `0.5562` |
| `banlu_miner_v1` | `OK` | `+0.007020` | `[-0.03536, +0.04583]` | `0.2157` | `0.5416` |
| `taiwan_carry_diag_v1` | `OK` | `-0.023712` | `[-0.05615, +0.01755]` | `0.7255` | `0.7255` |
| `bonus_spillover_v1` | `SKIPPED_CAPABILITY` | — | — | — | — |
| `tech_indicators_v1` | `OK` | `-0.016302` | `[-0.05376, +0.03128]` | `0.5686` | `0.6160` |
| `recursive_meta_rank_v1` | `OK` | `+0.014445` | `[-0.02337, +0.04749]` | `0.1765` | `0.5416` |

### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard
- **Purged OOS Mean $\Delta\text{Bits}$:** `-0.007365` (95% CI `[-0.014439, -0.000831]`, `n=987` draws) -> **`NO_PREDICTIVE_LIFT_VS_UNIFORM`**
- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `[]` (remaining stamped `NOISE_IMPORTANCE`)

### 3. Recursive Meta-Rank ("3x Twist") & ADR-003 Level-1 Slot Diagnostic
- **Kendall's $\tau$ Stability by Level:** `{'1': 0.9461, '2': 0.4191, '3': 0.2527}`
- **Level-1 Slot Uniformity:** Chi2 `p=0.19020942557021836`, Perm `p=0.1390728476821192` -> **`LEVEL1_NOISE_WARNING (p_perm > 0.05)`**

### 4. Record-Proximity Episode Bounce Audit (Deduplicated, Right-Censored Excluded)
| Band | Resolved Ep. | Right-Censored | Obs Bounce | Geom Null | $z$ | $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.70,0.85)` | `278` | `0` | `74.8%` | `73.7%` | `+0.42` | `0.6773` |
| `[0.85,1.00)` | `142` | `0` | `50.0%` | `49.5%` | `+0.12` | `0.9008` |
| `[1.00,99.00)` | `89` | `0` | `18.0%` | `15.4%` | `+0.67` | `0.5058` |

### 5. Calendar & Lunar Exposure-Normalized Lift
| Rule | Exposures | Hits | Lift | $p$ |
| :--- | :---: | :---: | :---: | :---: |
| `gregorian_month` | `1674` | `282` | `1.067x` | `0.2407` |
| `gregorian_day` | `1674` | `256` | `0.969x` | `0.5919` |
| `year_2digit` | `1674` | `279` | `1.056x` | `0.3310` |
| `month_plus_day` | `1614` | `287` | `1.126x` | `0.0314` |
| `abs_month_minus_day` | `1617` | `245` | `0.960x` | `0.4954` |
| `iso_week` | `1220` | `197` | `1.023x` | `0.7239` |
| `lunar_month` | `1674` | `259` | `0.980x` | `0.7629` |
| `lunar_day` | `1674` | `271` | `1.025x` | `0.6391` |

### 6. Strategy Orthogonality & Exact Exhaustive Filter Waterfall
- **PCA Effective Rank ($r_{\text{eff}}$):** **`8.562`** out of `13` active plugins (redundancy ratio `1.518x`, collinear `|r|>0.70` warnings: `2`)
- **Exhaustive Universe Filter Survival:** `1,679,721` / `2,760,681` (**`60.84%`**)
| Filter | Individual Pass % | Cumulative Pass % | Remaining Combos | Tag |
| :--- | :---: | :---: | :---: | :--- |
| `generalized_ap_filter` | `89.3%` | `89.3%` | `2,465,371` | `CROWD_AVOIDANCE_EV` |
| `consecutive_run_filter` | `97.93%` | `88.04%` | `2,430,589` | `CROWD_AVOIDANCE_EV` |
| `ac_value_band` | `92.81%` | `83.68%` | `2,310,170` | `USER_PREFERENCE_FILTER` |
| `sum_band` | `95.9%` | `81.23%` | `2,242,370` | `USER_PREFERENCE_FILTER` |
| `parity_highlow_exclude` | `96.09%` | `80.2%` | `2,214,188` | `USER_PREFERENCE_FILTER` |
| `decade_section_cap` | `89.42%` | `75.03%` | `2,071,282` | `USER_PREFERENCE_FILTER` |
| `same_last_digit_cap` | `92.45%` | `69.08%` | `1,907,143` | `CROWD_AVOIDANCE_EV` |
| `number_theory_caps` | `98.61%` | `68.43%` | `1,889,119` | `USER_PREFERENCE_FILTER` |
| `historical_match_exclude` | `88.97%` | `60.84%` | `1,679,721` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `96.07%` | `60.84%` | `1,679,721` | `USER_PREFERENCE_FILTER` |
