# Stage 3 Core 2 Plugin Benchmark & Orthogonality Report (All 3 Games, v1.2)
**Holdout Vault Status:** Strictly Locked (`holdout_vault_opened: false` — evaluated on Dev spans only)

## Game: `kr_lotto645` (South Korea Lotto 6/45 (로또 6/45))
- Dev Span: `1..1055` | Walk-Forward Window: `60` draws | Target-Rand Placebo: `B=1000` | End-to-End Placebo: `B_e2e=10`

### 1. Per-Plugin Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Placebo (Per-Game & Global 3-Game FDR)
| Plugin ID | Status | Mean $\Delta\text{Bits}$ | 95% CI | $p_{\text{plac}}$ | $p_{\text{E2E}}$ | Game FDR-$q$ | Global FDR-$q$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `freq_rolling_v1` | `OK` | `-0.017082` | `[-0.05097, +0.01741]` | `0.6224` | `0.8182` | `0.7852` | `0.9371` |
| `streak_transition_v1` | `OK` | `-0.014216` | `[-0.05176, +0.02105]` | `0.5744` | `0.4545` | `0.7852` | `0.9371` |
| `survival_hazard_cutoff_v1` | `OK` | `-0.015964` | `[-0.05732, +0.02492]` | `0.6414` | `0.5455` | `0.7852` | `0.9371` |
| `record_proximity_v1` | `OK` | `+0.012262` | `[-0.02273, +0.04349]` | `0.1419` | `0.3636` | `0.7852` | `0.9371` |
| `calendar_resonance_v1` | `OK` | `-0.026098` | `[-0.06433, +0.01396]` | `0.7662` | `0.6364` | `0.7852` | `0.9371` |
| `temporal_overlay_potential_v1` | `OK` | `-0.006022` | `[-0.04734, +0.02804]` | `0.4306` | `0.7273` | `0.7852` | `0.9371` |
| `cooccurrence_network_v1` | `OK` | `-0.010658` | `[-0.04775, +0.02896]` | `0.5005` | `0.6364` | `0.7852` | `0.9371` |
| `tw_draw_order_v1` | `OK` | `+0.007058` | `[-0.03097, +0.04688]` | `0.2058` | `0.3636` | `0.7852` | `0.9371` |
| `tuopai_cotrigger_v1` | `OK` | `-0.002610` | `[-0.04341, +0.03977]` | `0.3726` | `0.6364` | `0.7852` | `0.9371` |
| `banlu_miner_v1` | `OK` | `-0.029367` | `[-0.06138, +0.00767]` | `0.7852` | `0.7273` | `0.7852` | `0.9371` |
| `taiwan_carry_diag_v1` | `OK` | `-0.014840` | `[-0.05764, +0.01794]` | `0.6294` | `0.4545` | `0.7852` | `0.9371` |
| `bonus_spillover_v1` | `OK` | `-0.021332` | `[-0.06767, +0.01983]` | `0.7313` | `0.5455` | `0.7852` | `0.9371` |
| `tech_indicators_v1` | `OK` | `+0.005568` | `[-0.02854, +0.03275]` | `0.2338` | `0.5455` | `0.7852` | `0.9371` |
| `recursive_meta_rank_v1` | `OK` | `+0.037159` | `[-0.00154, +0.07253]` | `0.0210` | — | `0.2940` | `0.8610` |

### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard
- **Purged OOS Mean $\Delta\text{Bits}$:** `-0.020528` (95% CI `[-0.043803, 0.003226]`, `n=585` draws) -> **`NO_PREDICTIVE_LIFT_VS_UNIFORM`**
- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `['current_gap']` (remaining stamped `NOISE_IMPORTANCE`)

### 3. Recursive Meta-Rank ("3x Twist") & ADR-003 Level-1 Slot Diagnostic
- **Kendall's $\tau$ Stability by Level:** `{1: 0.975, 2: 0.187, 3: 0.1336}`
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
- Dev Span: `1..2210` | Walk-Forward Window: `60` draws | Target-Rand Placebo: `B=1000` | End-to-End Placebo: `B_e2e=10`

### 1. Per-Plugin Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Placebo (Per-Game & Global 3-Game FDR)
| Plugin ID | Status | Mean $\Delta\text{Bits}$ | 95% CI | $p_{\text{plac}}$ | $p_{\text{E2E}}$ | Game FDR-$q$ | Global FDR-$q$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `freq_rolling_v1` | `OK` | `-0.011149` | `[-0.05752, +0.02943]` | `0.5265` | `0.5455` | `0.9371` | `0.9371` |
| `streak_transition_v1` | `OK` | `-0.019517` | `[-0.05458, +0.02682]` | `0.6593` | `0.7273` | `0.9371` | `0.9371` |
| `survival_hazard_cutoff_v1` | `OK` | `-0.029480` | `[-0.07177, +0.01201]` | `0.8072` | `0.5455` | `0.9371` | `0.9371` |
| `record_proximity_v1` | `OK` | `-0.038074` | `[-0.06901, -0.00537]` | `0.9011` | `0.8182` | `0.9371` | `0.9371` |
| `calendar_resonance_v1` | `OK` | `-0.021873` | `[-0.06061, +0.02075]` | `0.7173` | `0.8182` | `0.9371` | `0.9371` |
| `temporal_overlay_potential_v1` | `OK` | `-0.005157` | `[-0.03496, +0.03211]` | `0.3896` | `0.3636` | `0.9371` | `0.9371` |
| `cooccurrence_network_v1` | `OK` | `-0.041923` | `[-0.07662, -0.00215]` | `0.9251` | `0.9091` | `0.9371` | `0.9371` |
| `tw_draw_order_v1` | `OK` | `-0.000782` | `[-0.04627, +0.03779]` | `0.3427` | `0.3636` | `0.9371` | `0.9371` |
| `tuopai_cotrigger_v1` | `OK` | `-0.038541` | `[-0.07865, +0.00396]` | `0.8931` | `0.8182` | `0.9371` | `0.9371` |
| `banlu_miner_v1` | `OK` | `-0.016244` | `[-0.05611, +0.02489]` | `0.5994` | `0.3636` | `0.9371` | `0.9371` |
| `taiwan_carry_diag_v1` | `OK` | `-0.030432` | `[-0.06180, +0.01085]` | `0.8432` | `0.6364` | `0.9371` | `0.9371` |
| `bonus_spillover_v1` | `OK` | `-0.036935` | `[-0.07395, -0.00099]` | `0.8991` | `0.7273` | `0.9371` | `0.9371` |
| `tech_indicators_v1` | `OK` | `-0.042609` | `[-0.07927, -0.00745]` | `0.9371` | `0.6364` | `0.9371` | `0.9371` |
| `recursive_meta_rank_v1` | `OK` | `-0.022205` | `[-0.05822, +0.00934]` | `0.7273` | — | `0.9371` | `0.9371` |

### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard
- **Purged OOS Mean $\Delta\text{Bits}$:** `-0.003328` (95% CI `[-0.009887, 0.002105]`, `n=1335` draws) -> **`NO_PREDICTIVE_LIFT_VS_UNIFORM`**
- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `['current_streak', 'calendar_day_match']` (remaining stamped `NOISE_IMPORTANCE`)

### 3. Recursive Meta-Rank ("3x Twist") & ADR-003 Level-1 Slot Diagnostic
- **Kendall's $\tau$ Stability by Level:** `{1: 0.9621, 2: 0.297, 3: -0.0984}`
- **Level-1 Slot Uniformity:** Chi2 `p=0.540043447693479`, Perm `p=0.4370860927152318` -> **`LEVEL1_NOISE_WARNING (p_perm > 0.05)`**

### 4. Record-Proximity Episode Bounce Audit (Deduplicated, Right-Censored Excluded)
| Band | Resolved Ep. | Right-Censored | Obs Bounce | Geom Null | $z$ | $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.70,0.85)` | `386` | `1` | `73.1%` | `71.3%` | `+0.79` | `0.4299` |
| `[0.85,1.00)` | `197` | `1` | `47.2%` | `47.2%` | `-0.01` | `0.9917` |
| `[1.00,99.00)` | `122` | `0` | `13.9%` | `12.1%` | `+0.61` | `0.5448` |

### 5. Calendar & Lunar Exposure-Normalized Lift
| Rule | Exposures | Hits | Lift | $p$ |
| :--- | :---: | :---: | :---: | :---: |
| `gregorian_month` | `2210` | `294` | `1.086x` | `0.1354` |
| `gregorian_day` | `2210` | `293` | `1.083x` | `0.1533` |
| `year_2digit` | `2210` | `263` | `0.972x` | `0.6496` |
| `month_plus_day` | `2210` | `269` | `0.994x` | `0.9483` |
| `abs_month_minus_day` | `2131` | `269` | `1.031x` | `0.5970` |
| `iso_week` | `2082` | `256` | `1.004x` | `0.9467` |
| `lunar_month` | `2210` | `252` | `0.931x` | `0.2427` |
| `lunar_day` | `2210` | `261` | `0.965x` | `0.5592` |

### 6. Strategy Orthogonality & Exact Exhaustive Filter Waterfall
- **PCA Effective Rank ($r_{\text{eff}}$):** **`10.271`** out of `14` active plugins (redundancy ratio `1.363x`, collinear `|r|>0.70` warnings: `2`)
- **Exhaustive Universe Filter Survival:** `9,994,618` / `13,983,816` (**`71.47%`**)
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
| `historical_match_exclude` | `95.99%` | `71.47%` | `9,994,618` | `CROWD_AVOIDANCE_EV` |
| `complexity_entropy_band` | `98.47%` | `71.47%` | `9,994,618` | `USER_PREFERENCE_FILTER` |

## Game: `tw_superlotto638` (Taiwan Super Lotto (威力彩 6/38 + 1/8))
- Dev Span: `1..1674` | Walk-Forward Window: `60` draws | Target-Rand Placebo: `B=1000` | End-to-End Placebo: `B_e2e=10`

### 1. Per-Plugin Walk-Forward Log-Loss $\Delta\text{Bits}$ vs. Placebo (Per-Game & Global 3-Game FDR)
| Plugin ID | Status | Mean $\Delta\text{Bits}$ | 95% CI | $p_{\text{plac}}$ | $p_{\text{E2E}}$ | Game FDR-$q$ | Global FDR-$q$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `freq_rolling_v1` | `OK` | `-0.003089` | `[-0.05424, +0.04508]` | `0.3886` | `0.3636` | `0.5613` | `0.9371` |
| `streak_transition_v1` | `OK` | `+0.004825` | `[-0.02654, +0.05088]` | `0.2577` | `0.5455` | `0.5343` | `0.9371` |
| `survival_hazard_cutoff_v1` | `OK` | `+0.004322` | `[-0.03678, +0.04494]` | `0.2877` | `0.5455` | `0.5343` | `0.9371` |
| `record_proximity_v1` | `OK` | `-0.007358` | `[-0.04838, +0.04092]` | `0.4665` | `0.3636` | `0.6065` | `0.9371` |
| `calendar_resonance_v1` | `OK` | `+0.020184` | `[-0.02670, +0.06450]` | `0.0699` | `0.3636` | `0.5343` | `0.9371` |
| `temporal_overlay_potential_v1` | `OK` | `+0.003369` | `[-0.02805, +0.04130]` | `0.2877` | `0.2727` | `0.5343` | `0.9371` |
| `cooccurrence_network_v1` | `OK` | `-0.002416` | `[-0.04917, +0.03991]` | `0.3836` | `0.5455` | `0.5613` | `0.9371` |
| `tw_draw_order_v1` | `OK` | `+0.004193` | `[-0.02597, +0.04657]` | `0.2557` | `0.3636` | `0.5343` | `0.9371` |
| `tuopai_cotrigger_v1` | `OK` | `-0.011870` | `[-0.06096, +0.03116]` | `0.5574` | `0.5455` | `0.6587` | `0.9371` |
| `banlu_miner_v1` | `OK` | `+0.007020` | `[-0.03536, +0.04583]` | `0.2028` | `0.1818` | `0.5343` | `0.9371` |
| `taiwan_carry_diag_v1` | `OK` | `-0.023712` | `[-0.05615, +0.01755]` | `0.7592` | `0.8182` | `0.7592` | `0.9371` |
| `bonus_spillover_v1` | `SKIPPED_CAPABILITY` | — | — | — | — | — | — |
| `tech_indicators_v1` | `OK` | `-0.016302` | `[-0.05376, +0.03128]` | `0.6444` | `0.7273` | `0.6981` | `0.9371` |
| `recursive_meta_rank_v1` | `OK` | `+0.014445` | `[-0.02337, +0.04749]` | `0.1369` | — | `0.5343` | `0.9371` |

### 2. Unified Panel Logistic Gatekeeper & ML Permuted-Null Guard
- **Purged OOS Mean $\Delta\text{Bits}$:** `-0.007365` (95% CI `[-0.014439, -0.000831]`, `n=987` draws) -> **`NO_PREDICTIVE_LIFT_VS_UNIFORM`**
- **ML Permuted-Null Guard (`R=15`):** Features above Q95 noise = `[]` (remaining stamped `NOISE_IMPORTANCE`)

### 3. Recursive Meta-Rank ("3x Twist") & ADR-003 Level-1 Slot Diagnostic
- **Kendall's $\tau$ Stability by Level:** `{1: 0.9461, 2: 0.4191, 3: 0.2527}`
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
