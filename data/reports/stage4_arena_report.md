# Stage 4 Parallel Strategy Arena & 4-Bot Counterfactual ROI Report
**Holdout Vault Status:** Strictly Locked (`holdout_vault_opened: false`)

## Game: `kr_lotto645` (South Korea Lotto 6/45 (로또 6/45))
- Dev Span: `1..1055` | Walk-Forward Window: `40` draws

### 1. Competing Strategy Preset Leaderboard (Log-Loss $\Delta\text{Bits}$ vs Uniform)
| Preset | Active Plugins | Mean $\Delta\text{Bits}$ | 95% CI | Mean Brier |
| :--- | :---: | :---: | :---: | :---: |
| `preset_lifecycle_focus` | `3` | `+0.010982` | `[-0.03965, +0.06887]` | `0.115514` |
| `preset_spatial_and_graph` | `2` | `-0.026144` | `[-0.08034, +0.02364]` | `0.115650` |
| `preset_3x_twist_meta` | `1` | `+0.001874` | `[-0.05689, +0.05282]` | `0.115549` |
| `preset_taiwan_specialized` | `3` | `-0.015231` | `[-0.06739, +0.04081]` | `0.115610` |
| `preset_hybrid_all` | `5` | `-0.003511` | `[-0.05040, +0.04557]` | `0.115567` |

### 2. 4-Bot Counterfactual Historical Replay & 100k Semi-Synthetic Split-EV
- Budget: `5` tickets/draw | Median Sales: `104,741,216` tickets (`λ_unif=12.8595`)
| Bot | Rel. Crowd Mult ($M$) | Expected $\lambda$ | 100k MC Jackpot Share | Expected Return/Unit | Expected ROI % | Realized Replay ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BOT_CROWD_MIMIC`** | `1.238x` | `15.92` | `0.0627` | `0.4537` | `-54.63%` | `-62.50%` |
| **`BOT_UNIFORM_RANDOM`** | `1.000x` | `12.86` | `0.0777` | `0.4999` | `-50.01%` | `-95.00%` |
| **`BOT_ANTICROWD_EV`** | `0.789x` | `10.15` | `0.0986` | `0.5642` | `-43.58%` | `-57.50%` |
| **`BOT_USER_HYBRID`** | `0.888x` | `11.42` | `0.0877` | `0.5305` | `-46.95%` | `-67.50%` |

## Game: `tw_biglotto649` (Taiwan Big Lotto (大樂透 6/49))
- Dev Span: `1..2209` | Walk-Forward Window: `40` draws

### 1. Competing Strategy Preset Leaderboard (Log-Loss $\Delta\text{Bits}$ vs Uniform)
| Preset | Active Plugins | Mean $\Delta\text{Bits}$ | 95% CI | Mean Brier |
| :--- | :---: | :---: | :---: | :---: |
| `preset_lifecycle_focus` | `3` | `-0.055917` | `[-0.09630, -0.01361]` | `0.107627` |
| `preset_spatial_and_graph` | `2` | `-0.010734` | `[-0.05570, +0.03025]` | `0.107490` |
| `preset_3x_twist_meta` | `1` | `+0.002113` | `[-0.04423, +0.04506]` | `0.107451` |
| `preset_taiwan_specialized` | `3` | `-0.019157` | `[-0.06760, +0.03439]` | `0.107514` |
| `preset_hybrid_all` | `5` | `-0.038196` | `[-0.08209, +0.00120]` | `0.107573` |

### 2. 4-Bot Counterfactual Historical Replay & 100k Semi-Synthetic Split-EV
- Budget: `5` tickets/draw | Median Sales: `34,959,540` tickets (`λ_unif=2.5`)
| Bot | Rel. Crowd Mult ($M$) | Expected $\lambda$ | 100k MC Jackpot Share | Expected Return/Unit | Expected ROI % | Realized Replay ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BOT_CROWD_MIMIC`** | `1.131x` | `2.83` | `0.3319` | `0.5225` | `-47.75%` | `-80.00%` |
| **`BOT_UNIFORM_RANDOM`** | `1.000x` | `2.50` | `0.3665` | `0.5416` | `-45.84%` | `-88.00%` |
| **`BOT_ANTICROWD_EV`** | `0.921x` | `2.30` | `0.3912` | `0.5551` | `-44.49%` | `-52.00%` |
| **`BOT_USER_HYBRID`** | `0.947x` | `2.37` | `0.3828` | `0.5506` | `-44.94%` | `-46.00%` |

## Game: `tw_superlotto638` (Taiwan Super Lotto (威力彩 6/38 + 1/8))
- Dev Span: `1..1674` | Walk-Forward Window: `40` draws

### 1. Competing Strategy Preset Leaderboard (Log-Loss $\Delta\text{Bits}$ vs Uniform)
| Preset | Active Plugins | Mean $\Delta\text{Bits}$ | 95% CI | Mean Brier |
| :--- | :---: | :---: | :---: | :---: |
| `preset_lifecycle_focus` | `3` | `+0.014660` | `[-0.03943, +0.06540]` | `0.132891` |
| `preset_spatial_and_graph` | `2` | `-0.001244` | `[-0.03464, +0.03570]` | `0.132974` |
| `preset_3x_twist_meta` | `1` | `-0.042099` | `[-0.09353, +0.00458]` | `0.133166` |
| `preset_taiwan_specialized` | `3` | `-0.034230` | `[-0.08328, +0.01345]` | `0.133129` |
| `preset_hybrid_all` | `5` | `+0.013032` | `[-0.03051, +0.06194]` | `0.132901` |

### 2. 4-Bot Counterfactual Historical Replay & 100k Semi-Synthetic Split-EV
- Budget: `5` tickets/draw | Median Sales: `55,213,620` tickets (`λ_unif=2.5`)
| Bot | Rel. Crowd Mult ($M$) | Expected $\lambda$ | 100k MC Jackpot Share | Expected Return/Unit | Expected ROI % | Realized Replay ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BOT_CROWD_MIMIC`** | `1.079x` | `2.70` | `0.3465` | `0.5096` | `-49.04%` | `-80.50%` |
| **`BOT_UNIFORM_RANDOM`** | `1.000x` | `2.50` | `0.3662` | `0.5244` | `-47.56%` | `-76.00%` |
| **`BOT_ANTICROWD_EV`** | `0.917x` | `2.29` | `0.3903` | `0.5427` | `-45.73%` | `-87.50%` |
| **`BOT_USER_HYBRID`** | `0.954x` | `2.39` | `0.3817` | `0.5362` | `-46.38%` | `-82.00%` |
