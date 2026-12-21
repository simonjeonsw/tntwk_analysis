"""Vectorized combination feature extraction helper (supports NumPy & PyArrow RecordBatches)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

from src.core.game_spec import GameSpec
from src.ingestion.exhaustive_builder import _compute_chunk_table, _prepare_game_precomp


def ensure_combo_batch_dict(
    candidates: Any, game: GameSpec
) -> dict[str, np.ndarray]:
    """Normalize either a PyArrow Table/RecordBatch or a NumPy (M, k) array into a column dict.

    If `candidates` is already an Exhaustive Parquet RecordBatch/Table, reuses precomputed
    columns with zero recomputation; if a raw (M, k) NumPy array is passed, computes all
    canonical static columns on-the-fly using the single-source-of-truth builder.
    """
    if isinstance(candidates, dict):
        return {k: np.asarray(v) for k, v in candidates.items()}

    if isinstance(candidates, (pa.RecordBatch, pa.Table)):
        out: dict[str, np.ndarray] = {}
        for name in candidates.schema.names:
            col = candidates.column(name)
            out[name] = col.to_numpy(zero_copy_only=False)
        return out

    arr = np.asarray(candidates, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    arr_sorted = np.sort(arr, axis=1)
    precomp = _prepare_game_precomp(game)
    tbl = _compute_chunk_table(arr_sorted, 0, game, precomp)
    return {name: tbl.column(name).to_numpy(zero_copy_only=False) for name in tbl.schema.names}


def extract_numbers_matrix(batch: dict[str, np.ndarray], pick_count: int = 6) -> np.ndarray:
    """Extract (M, k) uint8 matrix from normalized batch dict."""
    cols = [batch[f"n{i}"] for i in range(1, pick_count + 1)]
    return np.column_stack(cols).astype(np.uint8)
