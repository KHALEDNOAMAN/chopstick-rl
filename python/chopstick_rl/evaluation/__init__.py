"""Evaluation, baselines and cross-algorithm metrics."""

from __future__ import annotations

from typing import Any

from chopstick_rl.evaluation.baselines import PIDBaseline
from chopstick_rl.evaluation.metrics import load_episodes, success_by_step, summarize

__all__ = [
    "PIDBaseline",
    "compare_runs",
    "load_episodes",
    "run_pid_baseline",
    "success_by_step",
    "summarize",
]


def __getattr__(name: str) -> Any:
    """Load the comparison CLI lazily so ``python -m`` does not double-import it."""
    if name in {"compare_runs", "run_pid_baseline"}:
        from chopstick_rl.evaluation import compare

        return getattr(compare, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
