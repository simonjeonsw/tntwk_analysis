"""Hierarchical deterministic RNG seed derivation (INV-07)."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def derive_seed_bytes(master_seed: int, *parts: Any) -> bytes:
    """Derive a deterministic SHA-256 digest from master_seed and arbitrary scope parts."""
    if master_seed is None:
        raise ValueError("INV-07 violation: master_seed must be an explicit integer, never None.")
    hasher = hashlib.sha256()
    hasher.update(str(int(master_seed)).encode("utf-8"))
    for part in parts:
        hasher.update(b"|")
        hasher.update(str(part).encode("utf-8"))
    return hasher.digest()


def derive_seed_u64(master_seed: int, *parts: Any) -> int:
    """Derive a deterministic unsigned 64-bit integer seed."""
    digest = derive_seed_bytes(master_seed, *parts)
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def derive_seed_u32(master_seed: int, *parts: Any) -> int:
    """Derive a deterministic unsigned 32-bit integer seed (compatible with legacy RNGs)."""
    digest = derive_seed_bytes(master_seed, *parts)
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def make_rng(master_seed: int, *parts: Any) -> np.random.Generator:
    """Create a deterministic NumPy Generator (PCG64) for a specific scope."""
    seed = derive_seed_u64(master_seed, *parts)
    return np.random.Generator(np.random.PCG64(seed))


def tie_break_key(seed: int, draw_seq: int, identifier: Any) -> int:
    """Deterministic unbiased tie-breaker integer derived via SHA-256 (never ball magnitude)."""
    return derive_seed_u64(seed, "tie_break", draw_seq, identifier)
