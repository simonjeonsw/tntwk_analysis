"""Standard Plugin SDK Abstract Base Classes (docs/01 §5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from pydantic import BaseModel

from src.core.canonical_models import (
    ComboScoreResult,
    FilterResult,
    MetaRankResult,
    NumberScoreResult,
    PluginSpec,
    PortfolioResult,
    ZoneType,
)
from src.core.game_spec import GameSpec
from src.core.historical_view import HistoricalView


class EmptyParams(BaseModel):
    """Default empty parameter schema for plugins requiring no hyperparameters."""


class BasePlugin(ABC):
    """Common base class for all Core 2 analytical plugins."""

    spec: PluginSpec
    param_schema: type[BaseModel] = EmptyParams

    def parse_params(self, raw_params: dict[str, Any] | BaseModel | None = None) -> BaseModel:
        if raw_params is None:
            return self.param_schema()
        if isinstance(raw_params, self.param_schema):
            return raw_params
        if isinstance(raw_params, BaseModel):
            return self.param_schema.model_validate(raw_params.model_dump())
        return self.param_schema.model_validate(raw_params)

    def missing_capabilities(self, game: GameSpec) -> list[str]:
        missing: list[str] = []
        for cap in self.spec.required_capabilities:
            if not game.has_capability(cap):
                missing.append(cap)
        return missing


class BaseNumberScorer(BasePlugin):
    """Scores individual numbers in MAIN or SECONDARY zone strictly from HistoricalView."""

    @abstractmethod
    def score(
        self,
        view: HistoricalView,
        game: GameSpec,
        zone: ZoneType = ZoneType.MAIN,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> NumberScoreResult:
        raise NotImplementedError


class BaseCombinationScorer(BasePlugin):
    """Vectorized batch scorer over candidate combinations or Exhaustive Parquet chunks."""

    @abstractmethod
    def score_batch(
        self,
        candidates: Any,
        view: HistoricalView,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> ComboScoreResult:
        raise NotImplementedError


class BaseHardFilter(BasePlugin):
    """Structural filter supporting both 'hard_exclude' and 'soft_penalty' modes."""

    @abstractmethod
    def apply(
        self,
        candidates: Any,
        view: HistoricalView,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> FilterResult:
        raise NotImplementedError


class BaseMetaRanker(BasePlugin):
    """Generalized K-order recursive meta-ranker."""

    @abstractmethod
    def score_meta(
        self,
        view: HistoricalView,
        game: GameSpec,
        base_metric_fn: Callable[..., Any] | None = None,
        params: BaseModel | dict[str, Any] | None = None,
    ) -> MetaRankResult:
        raise NotImplementedError


class BasePortfolioOptimizer(BasePlugin):
    """Portfolio diversity optimizer or combinatorial covering wheel solver."""

    @abstractmethod
    def optimize(
        self,
        scored_pool: Any,
        budget_tickets: int,
        game: GameSpec,
        params: BaseModel | dict[str, Any] | None = None,
        seed: int = 0,
    ) -> PortfolioResult:
        raise NotImplementedError
