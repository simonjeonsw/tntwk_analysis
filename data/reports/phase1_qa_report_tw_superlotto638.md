# Phase 1 Data QA Contract Report — `tw_superlotto638`
**Game:** Taiwan Super Lotto (威力彩 6/38 + 1/8)  
**Data Integrity (G1–G6, G8):** `PASS`  
**Purpose-Split Readiness:** `draw_order_ready=True` | `crowd_ev_ready=False` | `equipment_audit_ready=False`

## 1. Contract Gate Summary (G1–G8)
| Gate | Name | Status | Key Metrics |
| :--- | :--- | :---: | :--- |
| **G1** | Sequence Completeness | **PASS** | 1974 draws (097001 (2008-01-24) .. 115102 (2026-12-21)), missing=0 |
| **G2** | Temporal Monotonicity | **PASS** | non_monotonic=0, invalid_year=0 |
| **G3** | Pool & Domain Bounds | **PASS** | domain_errors=0 |
| **G4** | Draw-Order Set Equality | **PASS** | draw_order=1974 (100.0%), missing=0, mismatches=0 |
| **G5** | Special Event Isolation | **PASS** | isolated_special=0, leaks=0 |
| **G6** | Cross-Source Overlap Proof | **PASS** | overlap=917 draws (18.91 yrs), mismatches=0 (9800.com.tw/drop.asp vs lotto-8.com (multi-era 2004-2026)) |
| **G7** | Metadata Fill-Rate Audit | **PASS** | 3 era regimes audited |
| **G8** | Uniformity Sanity Smoke Test | **PASS** | main chi2_fpc=38.9154 (p=0.3835); sec chi2=8.5653 (p=0.2854) |

## 2. Metadata Fill-Rate by Era Regime (G7)
| Era Regime | Draws | Sales % | Prize Tiers % | Auto/Manual % | Draw Order % | Equipment % | Tag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TW_Term3_TaiCai` | 620 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |
| `TW_Term4_TaiCai` | 1043 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |
| `TW_Term5_TaiCai` | 311 | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | `DEGRADED_METADATA` |

## 3. Exhaustive Combination Parquet Check
- Actual Main Rows: `2,760,681`
- Expected Main Cardinality: `2,760,681`
- Exact Match: `PASS`
