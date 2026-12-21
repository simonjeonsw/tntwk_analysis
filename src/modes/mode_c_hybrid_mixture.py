"""MODE_C: Hybrid Mixture Engine (docs/01 §2, blends Core 1 Anti-Crowd EV + Core 2 Hypotheses + Uniform Entropy)."""

from __future__ import annotations

from src.core.canonical_models import ExperimentManifest, ModeRunArtifact
from src.core.game_spec import GameSpec
from src.core.registry import register_mode
from src.core.storage import StorageManager
from src.modes.base_mode import BaseExecutionMode
from src.modes.mode_a_anticrowd import _execute_generation_pipeline


@register_mode
class ModeCHybridMixture(BaseExecutionMode):
    mode_id = "MODE_C"
    display_name = "Hybrid Mixture Engine"
    description = "Blends Anti-Crowd EV + Core 2 Hypothesis Score + Uniform Entropy Anchor via Gumbel-Top-K."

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
            w_ev=float(mw.get("w_ev", 0.50)),
            w_hyp=float(mw.get("w_hyp", 0.30)),
            w_rand=float(mw.get("w_rand", 0.20)),
            default_plugins=[
                "freq_rolling_v1",
                "survival_hazard_cutoff_v1",
                "record_proximity_v1",
                "temporal_overlay_potential_v1",
                "cooccurrence_network_v1",
                "recursive_meta_rank_v1",
                "tw_draw_order_v1",
                "tw_zone2_engine_v1",
            ],
        )
