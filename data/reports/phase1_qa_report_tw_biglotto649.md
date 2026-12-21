# Phase 1 Data QA Contract Report — `tw_biglotto649`
**Game:** Taiwan Big Lotto (大樂透 6/49)  
**Overall Status:** `PASS`

## 1. Contract Gate Summary (G1–G8)
| Gate | Name | Status | Key Metrics |
| :--- | :--- | :---: | :--- |
| **G1** | Sequence Completeness | **PASS** | 2509 draws (093001 (2004-01-05) .. 115115 (2026-12-18)), missing=0 |
| **G2** | Temporal Monotonicity | **PASS** | non_monotonic=0, invalid_year=0 |
| **G3** | Pool & Domain Bounds | **PASS** | domain_errors=0 |
| **G4** | Draw-Order Set Equality | **PASS** | draw_order=2509 (100.0%), mismatches=0 |
| **G5** | Special Event Isolation | **PASS** | isolated_special=0, leaks=0 |
| **G6** | Cross-Source Overlap Proof | **PASS** | overlap=460 draws (3.9 yrs), mismatches=0 (9800.com.tw/drop.asp vs lotto-8.com) |
| **G7** | Metadata Fill-Rate Audit | **PASS** | 4 era regimes audited |
| **G8** | Uniformity Sanity Smoke Test | **PASS** | main chi2_fpc=40.8708 (p=0.7575); sec chi2=69.3687 (p=0.0234) |

## 2. Metadata Fill-Rate by Era Regime (G7)
| Era Regime | Draws | Sales % | Prize Tiers % | Auto/Manual % | Draw Order % | Equipment % | Tag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TW_Term2_TaipeiBank` | 312 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |
| `TW_Term3_TaiCai` | 734 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |
| `TW_Term4_TaiCai` | 1112 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |
| `TW_Term5_TaiCai` | 351 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |

## 3. Exhaustive Combination Parquet Check
- Actual Main Rows: `13,983,816`
- Expected Main Cardinality: `13,983,816`
- Exact Match: `PASS`
