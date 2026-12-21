"""MODE_B: Hypothesis Sandbox & Commit Lab (docs/01 §2, w_ev=0)."""

from __future__ import annotations

from src.core.canonical_models import ExperimentManifest, ModeRunArtifact
from src.core.game_spec import GameSpec
from src.core.registry import register_mode
from src.core.storage import StorageManager
from src.modes.base_mode import BaseExecutionMode
from src.modes.mode_a_anticrowd import _execute_generation_pipeline


@register_mode
class ModeBHypothesisLab(BaseExecutionMode):
    mode_id = "MODE_B"
    display_name = "Hypothesis Sandbox & Commit Lab"
    description = "Explores Core 2 creative hypotheses (3x twist, 2D overlay, record proximity) with transparent Null Lab context."

    def run(
        self,
        experiment_config: ExperimentManifest,
        games: list[GameSpec],
        storage: StorageManager,
    ) -> list[ModeRunArtifact]:
        mw = experiment_config.mixture_weights
        return _execute_generation_pipeline(
            mode_id=self.mode_id,
            experiment_config=experiment_config,
            games=games,
            storage=storage,
            w_ev=0.0,
            w_hyp=float(mw.get("w_hyp", 0.75)),
            w_rand=float(mw.get("w_rand", 0.25)),
            default_plugins=[
                "freq_rolling_v1",
                "survival_hazard_cutoff_v1",
                "record_proximity_v1",
                "temporal_overlay_potential_v1",
                "recursive_meta_rank_v1",
                "taiwan_carry_diag_v1",
                "tw_zone2_engine_v1",
            ],
        )
