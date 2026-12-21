"""Multiple-Testing Control (BH FDR, Bonferroni), Purged CV & Locked Holdout Vault (docs/03 §1.3, ADR-005)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def benjamini_hochberg_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = np.minimum(1.0, p_sorted * m / ranks)
    # Enforce monotonicity from right to left
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = q_sorted
    return q_out


def bonferroni_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    return np.minimum(1.0, p * max(1, p.size))


def purged_embargoed_splits(
    total_draws: int,
    n_splits: int = 4,
    embargo_draws: int = 250,
    min_train_draws: int = 300,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Generate expanding-window Purged/Embargoed (train_range, val_range) 1-based draw_seq tuples."""
    if total_draws <= min_train_draws + embargo_draws + 20:
        return []
    usable = total_draws - min_train_draws - embargo_draws
    step = max(20, usable // max(1, n_splits))
    splits: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for i in range(n_splits):
        train_end = min_train_draws + i * step
        val_start = train_end + embargo_draws + 1
        val_end = min(total_draws, val_start + step - 1)
        if val_start <= total_draws and val_end >= val_start:
            splits.append(((1, train_end), (val_start, val_end)))
    return splits


class HoldoutVaultGuard:
    """Enforces the Locked Out-of-Sample Holdout Vault boundary (ADR-005 & docs/03 §1.3)."""

    def __init__(
        self,
        vault_config_path: str | Path = "configs/holdout_vault.yaml",
    ) -> None:
        self.vault_config_path = Path(vault_config_path)
        self._cfg = yaml.safe_load(self.vault_config_path.read_text(encoding="utf-8"))
        self.access_log_path = Path(
            self._cfg.get("access_log_path", "data/ledger/holdout_access_log.jsonl")
        )

    def holdout_size(self, game_id: str) -> int:
        return int(self._cfg["games"][game_id]["holdout_draws_count"])

    def dev_cutoff_draw_seq(self, game_id: str, total_draws: int) -> int:
        """Return max draw_seq permitted during exploratory/dev tuning (strictly excludes Vault)."""
        h_lock = self.holdout_size(game_id)
        if total_draws <= h_lock:
            raise ValueError(
                f"Total draws ({total_draws}) <= locked holdout size ({h_lock}) for {game_id}."
            )
        return total_draws - h_lock

    def assert_dev_only(
        self, game_id: str, requested_max_seq: int, total_draws: int
    ) -> None:
        dev_max = self.dev_cutoff_draw_seq(game_id, total_draws)
        if requested_max_seq > dev_max and bool(self._cfg.get("locked", True)):
            raise PermissionError(
                f"ADR-005 Holdout Vault Guard: requested draw_seq={requested_max_seq} "
                f"enters locked holdout region ({dev_max + 1}..{total_draws}) for {game_id}. "
                f"Set explicit authorized unlock to evaluate frozen model once."
            )

    def log_vault_access(
        self, game_id: str, strategy_version: str, authorized_by: str, draw_range: tuple[int, int]
    ) -> dict[str, Any]:
        self.access_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "game_id": game_id,
            "strategy_version": strategy_version,
            "authorized_by": authorized_by,
            "draw_range": list(draw_range),
        }
        with self.access_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry
