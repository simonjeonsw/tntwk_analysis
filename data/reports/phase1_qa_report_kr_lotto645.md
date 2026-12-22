# Phase 1 Data QA Contract Report — `kr_lotto645`
**Game:** South Korea Lotto 6/45 (로또 6/45)  
**Data Integrity (G1–G6, G8):** `PASS`  
**Purpose-Split Readiness:** `draw_order_ready=True` | `crowd_ev_ready=True` | `equipment_audit_ready=False`

## 1. Contract Gate Summary (G1–G8)
| Gate | Name | Status | Key Metrics |
| :--- | :--- | :---: | :--- |
| **G1** | Sequence Completeness | **PASS** | 1255 draws (1 (2002-12-07) .. 1255 (2026-12-19)), missing=0 |
| **G2** | Temporal Monotonicity | **PASS** | non_monotonic=0, invalid_year=0 |
| **G3** | Pool & Domain Bounds | **PASS** | domain_errors=0 |
| **G4** | Draw-Order Set Equality | **PASS** | draw_order=1253 (99.8%), missing=2, mismatches=0 |
| **G5** | Special Event Isolation | **PASS** | isolated_special=0, leaks=0 |
| **G6** | Cross-Source Overlap Proof | **PASS** | overlap=1253 draws (24.03 yrs), mismatches=0 (dhlottery official JSON vs lottoplay draw-order (100% set match)) |
| **G7** | Metadata Fill-Rate Audit | **PASS** | 4 era regimes audited |
| **G8** | Uniformity Sanity Smoke Test | **PASS** | main chi2_fpc=32.8348 (p=0.8918); sec chi2=38.239 (p=0.7161) |

## 2. Metadata Fill-Rate by Era Regime (G7)
| Era Regime | Draws | Sales % | Prize Tiers % | Auto/Manual % | Draw Order % | Equipment % | Tag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KR_Kookmin_2000KRW` | 87 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% | `COMPLETE_CROWD_EV` |
| `KR_Kookmin_1000KRW` | 174 | 100.0% | 100.0% | 0.0% | 98.9% | 0.0% | `COMPLETE_CROWD_EV` |
| `KR_Nanum_Term2_3` | 574 | 100.0% | 100.0% | 99.5% | 100.0% | 0.0% | `COMPLETE_CROWD_EV` |
| `KR_Donghaeng_Term4_5` | 420 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | `COMPLETE_CROWD_EV` |

## 2b. Missing / Rejected Draw-Order Audit Log (G4)
| Draw ID | Date | Official Sorted | Reason | Upstream Draw-Order |
| :--- | :---: | :--- | :--- | :--- |
| `136` | 2005-07-09 | `[2, 16, 30, 36, 41, 42]` | `REJECTED_UPSTREAM_TYPO_SET_MISMATCH` | `[2, 41, 16, 36, 40, 42]` |
| `179` | 2006-05-06 | `[5, 9, 17, 25, 39, 43]` | `REJECTED_UPSTREAM_TYPO_SET_MISMATCH` | `[43, 9, 5, 39, 35, 17]` |

## 3. Exhaustive Combination Parquet Check
- Actual Main Rows: `8,145,060`
- Expected Main Cardinality: `8,145,060`
- Exact Match: `PASS`
