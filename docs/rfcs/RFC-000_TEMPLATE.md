# RFC-XXX: <Title of New Plugin / Mode / Game>
- **Status:** Draft | Approved | Implemented | Rejected
- **Target Core:** Core 1 (Truth/RNG) | Core 1 (Crowd-EV) | Core 2 (Hypothesis Sandbox) | Generator/Mode
- **SDK Interface:** BaseNumberScorer | BaseCombinationScorer | BaseHardFilter | BaseMetaRanker | BasePortfolioOptimizer | BaseExecutionMode | GameSpec+Adapter
- **Justification Tag (`INV-08`):** STATISTICAL_SIGNAL_HYPOTHESIS | CROWD_AVOIDANCE_EV | VARIANCE_SHAPING_ONLY | USER_PREFERENCE_FILTER
- **Target File Path:** e.g., `src/strategies/custom/<plugin_slug>.py`
- **Required Capabilities:** `[]` | `["has_draw_order"]` | `["has_multi_tier_winners"]` | ...

## 1. Hypothesis / Motivation & Source Reference
(Explain user idea or cite web/academic paper discovered. Clarify whether it targets physical bias, crowd splitting, variance shaping, or exploratory curiosity.)

## 2. Exact Mathematical Definition & Parameters (YAML Schema)
- Exact formulas, input features, normalization/calibration step, edge-case handling, and unbiased tie-breaking policy.
- Externalized YAML parameter schema with defaults, types, and valid ranges.

## 3. Point-in-Time Safety & Burn-In Contract (`INV-02`)
- Minimum required `draw_seq` before first valid score (`min_history_required`).
- Explicit confirmation that zero future fields are referenced.

## 4. Null Hypothesis, Power & Orthogonality Check
- Theoretical expectation under pure random uniform draws.
- Expected correlation with existing plugins (does it add orthogonal signal / raise PCA `r_eff`?).
- Multiple-testing family (how FDR / Bonferroni applies).

## 5. Acceptance Tests & Antigravity Implementation Checklist
- Unit test fixtures (toy hand-calculated proof).
- Zero Look-Ahead future-mutation pass.
- 3-game parity pass (verify `SKIPPED_CAPABILITY` if capability-restricted).
- Stage benchmark delta vs. `B_placebo >= 50` logged.
- Update `docs/PROJECT_STATE.yaml` and `docs/ADR_LOG.md` (if contract changed).
