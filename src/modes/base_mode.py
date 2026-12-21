"""Abstract BaseExecutionMode contract (docs/01 §5.2 interface #6)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.canonical_models import ExperimentManifest, ModeRunArtifact
from src.core.game_spec import GameSpec
from src.core.storage import StorageManager


class BaseExecutionMode(ABC):
    """Every operating mode (MODE_A..MODE_E and future custom modes) implements this contract."""

    mode_id: str
    display_name: str
    description: str = ""

    @abstractmethod
    def run(
        self,
        experiment_config: ExperimentManifest,
        games: list[GameSpec],
        storage: StorageManager,
    ) -> list[ModeRunArtifact]:
        raise NotImplementedError
