"""Canonical immutable data models and SDK result schemas for LOTTO-ANALYTICS-OS."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ZoneType(str, Enum):
    MAIN = "main"
    SECONDARY = "secondary"
    BOTH = "both"


class PluginCategory(str, Enum):
    TRUTH_AUDIT = "TRUTH_AUDIT"
    CROWD_EV = "CROWD_EV"
    NUMBER_SCORER = "NUMBER_SCORER"
    COMBO_SCORER = "COMBO_SCORER"
    META_RANKER = "META_RANKER"
    STRUCTURAL_FILTER = "STRUCTURAL_FILTER"
    PORTFOLIO_OPT = "PORTFOLIO_OPT"


class JustificationTag(str, Enum):
    STATISTICAL_SIGNAL_HYPOTHESIS = "STATISTICAL_SIGNAL_HYPOTHESIS"
    CROWD_AVOIDANCE_EV = "CROWD_AVOIDANCE_EV"
    VARIANCE_SHAPING_ONLY = "VARIANCE_SHAPING_ONLY"
    USER_PREFERENCE_FILTER = "USER_PREFERENCE_FILTER"


class StatusFlag(str, Enum):
    OK = "OK"
    SKIPPED_CAPABILITY = "SKIPPED_CAPABILITY"
    BURN_IN_PENDING = "BURN_IN_PENDING"
    DEGRADED_METADATA = "DEGRADED_METADATA"
    CROWD_EV_UNAVAILABLE_DEGRADED_METADATA = "CROWD_EV_UNAVAILABLE_DEGRADED_METADATA"
    MODEL_FIT_FAILED = "MODEL_FIT_FAILED"
    STARVATION_WARN = "STARVATION_WARN"


class DrawRecord(BaseModel):
    """Canonical single-draw record matching `draws` table in docs/02 §3."""

    model_config = ConfigDict(frozen=True)

    game_id: str
    draw_seq: int = Field(ge=1)
    official_draw_id: str
    draw_date: date
    era_regime: str = "UNKNOWN"
    main_nums_sorted: tuple[int, ...]
    main_nums_draw_order: Optional[tuple[int, ...]] = None
    rehearsal_nums: Optional[tuple[int, ...]] = None
    secondary_num: Optional[int] = None
    is_special_event: bool = False
    total_sales_local: Optional[float] = None
    ticket_unit_price: Optional[float] = None
    ticket_count_est: Optional[float] = None
    rollover_count: Optional[int] = None
    jackpot_pool_local: Optional[float] = None
    auto_winners_t1: Optional[int] = None
    semi_auto_winners_t1: Optional[int] = None
    manual_winners_t1: Optional[int] = None
    machine_id: Optional[str] = None
    ball_set_id: Optional[str] = None
    source_tier: str = "TIER1_OFFICIAL_API"
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def main_bitmask_u64(self) -> int:
        mask = 0
        for n in self.main_nums_sorted:
            mask |= 1 << (n - 1)
        return mask


class PrizeTierRecord(BaseModel):
    """Canonical normalized prize tier row matching `draw_prize_tiers` in docs/02 §3."""

    model_config = ConfigDict(frozen=True)

    game_id: str
    draw_seq: int = Field(ge=1)
    tier_rank: int = Field(ge=1)
    tier_label: str
    match_rule_code: str
    winner_count: Optional[int] = None
    prize_per_winner_local: Optional[float] = None
    total_tier_payout_local: Optional[float] = None
    is_fixed_prize: bool = False


class PluginSpec(BaseModel):
    """Metadata contract required by every registered plugin (docs/01 §5.1)."""

    model_config = ConfigDict(frozen=True)

    plugin_id: str
    display_name: str
    category: PluginCategory
    target_zone: ZoneType = ZoneType.MAIN
    required_capabilities: tuple[str, ...] = ()
    min_history_required: int = Field(default=1, ge=0)
    justification_tag: JustificationTag
    description: str = ""
    version: str = "1.0.0"


class NumberScoreResult(BaseModel):
    """Standard output from BaseNumberScorer."""

    plugin_id: str
    zone: ZoneType
    cutoff_draw_seq: int
    raw_scores: dict[int, float] = Field(default_factory=dict)
    prob_vector: dict[int, float] = Field(default_factory=dict)
    normalized_scores: dict[int, float] = Field(default_factory=dict)
    status: StatusFlag = StatusFlag.OK
    justification_tag: JustificationTag = JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class MetaRankResult(NumberScoreResult):
    """Extended output from BaseMetaRanker (K-Order Recursive Meta-Rank)."""

    lineage_table: dict[int, dict[str, Any]] = Field(default_factory=dict)
    kendall_tau_stability: dict[int, float] = Field(default_factory=dict)
    slot_uniformity_chi2_p: Optional[float] = None
    slot_uniformity_perm_p: Optional[float] = None
    effective_burn_in_draw: int = 0


class ComboScoreResult(BaseModel):
    """Standard output from BaseCombinationScorer (vectorized arrays stored as Any)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    plugin_id: str
    cutoff_draw_seq: int
    scores: Any  # np.ndarray[float32]
    sub_metrics: dict[str, Any] = Field(default_factory=dict)
    status: StatusFlag = StatusFlag.OK
    justification_tag: JustificationTag = JustificationTag.STATISTICAL_SIGNAL_HYPOTHESIS
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class FilterResult(BaseModel):
    """Standard output from BaseHardFilter."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    plugin_id: str
    mode: str = "hard_exclude"
    mask: Any = None  # np.ndarray[bool]
    penalty: Any = None  # np.ndarray[float32]
    exact_space_pass_rate: float = 1.0
    reason_code: str = ""
    status: StatusFlag = StatusFlag.OK
    justification_tag: JustificationTag = JustificationTag.USER_PREFERENCE_FILTER
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class Ticket(BaseModel):
    """Single generated or committed lottery ticket."""

    ticket_idx: int = Field(ge=1)
    main: tuple[int, ...]
    secondary: Optional[int] = None
    predicted_crowd_multiplier: Optional[float] = None
    predicted_lambda_co_winners: Optional[float] = None
    predicted_jackpot_lift_ratio: Optional[float] = None
    relative_jackpot_share_lift_pct: Optional[float] = None
    absolute_expected_roi_pct: Optional[float] = None
    hybrid_score: Optional[float] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PortfolioResult(BaseModel):
    """Standard output from BasePortfolioOptimizer."""

    tickets: list[Ticket] = Field(default_factory=list)
    effective_pool_size: Optional[float] = None
    overlap_matrix: list[list[int]] = Field(default_factory=list)
    ticket_distance_matrix: list[list[int]] = Field(default_factory=list)
    binary_hamming_matrix: list[list[int]] = Field(default_factory=list)
    jaccard_matrix: list[list[float]] = Field(default_factory=list)
    coverage_certificate: Optional[dict[str, Any]] = None
    expected_split_summary: dict[str, Any] = Field(default_factory=dict)
    status: StatusFlag = StatusFlag.OK
    justification_tag: JustificationTag = JustificationTag.VARIANCE_SHAPING_ONLY
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ExperimentManifest(BaseModel):
    """Declarative YAML experiment specification."""

    experiment_id: str
    mode_id: str
    games: list[str]
    master_seed: int
    active_plugins: list[str] = Field(default_factory=list)
    plugin_weights: dict[str, float] = Field(default_factory=dict)
    plugin_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    filters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    mixture_weights: dict[str, float] = Field(
        default_factory=lambda: {"w_ev": 0.5, "w_hyp": 0.3, "w_rand": 0.2}
    )
    budget_tickets: int = Field(default=5, ge=1)
    placebo_runs: int = Field(default=50, ge=0)
    allow_holdout_vault: bool = False
    allow_synthetic_ev_simulation: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """Immutable provenance record logged with every run."""

    run_id: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    mode_id: str
    game_id: str
    master_seed: int
    config_sha256: str
    data_snapshot_sha256: Optional[str] = None
    git_commit_sha: Optional[str] = None
    env_hash: Optional[str] = None


class ModeRunArtifact(BaseModel):
    """Standard output from BaseExecutionMode."""

    manifest: RunManifest
    metrics: dict[str, Any] = Field(default_factory=dict)
    report_markdown_path: Optional[str] = None
    report_json_path: Optional[str] = None
    commit_entry_hash: Optional[str] = None
    placebo_summary: dict[str, Any] = Field(default_factory=dict)
    status: StatusFlag = StatusFlag.OK
