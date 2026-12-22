# Stage 4 Parallel Strategy Arena & 4-Bot Counterfactual ROI Report (v1.2)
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

### 2. 4-Bot Counterfactual Historical Replay & Tier-1 Jackpot Split Scenario (100k MC)
- **Data Basis:** `EMPIRICAL_SALES_AND_PRIZES` | **Crowd Model:** `EMPIRICAL_NB2_GLM_DECONV`
- **Budget:** `5` tickets/draw | Median Sales: `104,741,216` tickets (`λ_unif=12.8595`)
| Bot | Rel. Crowd Mult ($M$) | Expected $\lambda$ | 100k MC Jackpot Share | Rel. Jackpot Share Lift | Abs. Expected ROI % | Realized Replay ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BOT_CROWD_MIMIC`** | `1.054x` | `13.56` | `0.0737` | `-5.16%` | `-51.26%` | `-65.00%` |
| **`BOT_UNIFORM_RANDOM`** | `1.000x` | `12.86` | `0.0777` | `+0.00%` | `-50.01%` | `-95.00%` |
| **`BOT_ANTICROWD_EV`** | `0.934x` | `12.02` | `0.0833` | `+7.01%` | `-48.29%` | `-85.00%` |
| **`BOT_USER_HYBRID`** | `0.953x` | `12.25` | `0.0817` | `+4.98%` | `-48.78%` | `-92.50%` |

## Game: `tw_biglotto649` (Taiwan Big Lotto (大樂透 6/49))
- Dev Span: `1..2210` | Walk-Forward Window: `40` draws

### 1. Competing Strategy Preset Leaderboard (Log-Loss $\Delta\text{Bits}$ vs Uniform)
| Preset | Active Plugins | Mean $\Delta\text{Bits}$ | 95% CI | Mean Brier |
| :--- | :---: | :---: | :---: | :---: |
| `preset_lifecycle_focus` | `3` | `-0.063719` | `[-0.10506, -0.01593]` | `0.107651` |
| `preset_spatial_and_graph` | `2` | `-0.015809` | `[-0.05490, +0.03502]` | `0.107505` |
| `preset_3x_twist_meta` | `1` | `-0.006496` | `[-0.04976, +0.04394]` | `0.107477` |
| `preset_taiwan_specialized` | `3` | `-0.024964` | `[-0.07912, +0.02940]` | `0.107532` |
| `preset_hybrid_all` | `5` | `-0.046128` | `[-0.08583, +0.00032]` | `0.107597` |

### 2. 4-Bot Counterfactual Historical Replay & Tier-1 Jackpot Split Scenario (100k MC)
> [!WARNING]
> **`CROWD_EV_UNAVAILABLE_DEGRADED_METADATA`** — tw_biglotto649 lacks empirical sales/multi-tier winner data (sales fill-rate=0%). Synthetic sales fallback blocked per v1.2 P0-01.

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

### 2. 4-Bot Counterfactual Historical Replay & Tier-1 Jackpot Split Scenario (100k MC)
> [!WARNING]
> **`CROWD_EV_UNAVAILABLE_DEGRADED_METADATA`** — tw_superlotto638 lacks empirical sales/multi-tier winner data (sales fill-rate=0%). Synthetic sales fallback blocked per v1.2 P0-01.
