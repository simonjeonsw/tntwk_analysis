"""Deterministic Parallel Execution Runner (docs/01 §2, INV-04, INV-07)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, TypeVar

from src.core.rng_seed import derive_seed_u64

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class SeededTask:
    task_id: str
    payload: Any
    seed: int


def _run_seeded_task(args: tuple[Callable[[Any, int], R], SeededTask]) -> tuple[str, R]:
    fn, task = args
    return (task.task_id, fn(task.payload, task.seed))


class ParallelRunner:
    """Deterministic parallel fan-out preserving input ordering and isolated per-task seeds."""

    def __init__(
        self,
        max_workers: int = 4,
        backend: str = "process",
    ) -> None:
        if backend not in ("process", "thread", "sequential"):
            raise ValueError(f"Unsupported backend '{backend}'")
        self.max_workers = max(1, int(max_workers))
        self.backend = backend

    def map_seeded(
        self,
        fn: Callable[[T, int], R],
        items: Iterable[tuple[str, T]],
        master_seed: int,
        scope: str = "parallel",
    ) -> dict[str, R]:
        tasks = [
            SeededTask(
                task_id=task_id,
                payload=payload,
                seed=derive_seed_u64(master_seed, scope, task_id),
            )
            for task_id, payload in items
        ]
        if not tasks:
            return {}

        if self.backend == "sequential" or self.max_workers == 1 or len(tasks) == 1:
            return {t.task_id: fn(t.payload, t.seed) for t in tasks}

        if self.backend == "thread":
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                results = list(pool.map(_run_seeded_task, [(fn, t) for t in tasks]))
            return dict(results)

        with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
            results = list(pool.map(_run_seeded_task, [(fn, t) for t in tasks]))
        return dict(results)
