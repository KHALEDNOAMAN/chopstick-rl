"""Matplotlib comparison figures generated from experiment CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from chopstick_rl.evaluation.metrics import success_by_step


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_reward_curves(episodes: pd.DataFrame, output: str | Path) -> Path:
    """Average episode reward versus cumulative real environment steps."""
    figure, axis = plt.subplots(figsize=(9, 5))
    if not episodes.empty:
        for algorithm, group in episodes.groupby("algorithm"):
            group = group.sort_values("episode")
            steps = group["steps"].cumsum().to_numpy()
            axis.plot(steps, group["episode_reward"].to_numpy(), label=algorithm, alpha=0.8)
    axis.set_xlabel("Real environment steps")
    axis.set_ylabel("Episode reward")
    axis.set_title("Reward vs. real environment steps")
    axis.grid(alpha=0.3)
    axis.legend()
    return _save(figure, Path(output) / "reward_vs_steps.png")


def plot_success_rates(episodes: pd.DataFrame, output: str | Path, window: int = 10) -> Path:
    """Rolling catch success rate, with all seeds aggregated."""
    figure, axis = plt.subplots(figsize=(9, 5))
    data = success_by_step(episodes, window=window)
    if not data.empty:
        for algorithm, group in data.groupby("algorithm"):
            axis.plot(group["cumulative_steps"], group["rolling_success"], label=algorithm, alpha=0.8)
    axis.set_xlabel("Real environment steps")
    axis.set_ylabel(f"Success rate ({window}-episode rolling)")
    axis.set_title("Catch success rate")
    axis.set_ylim(-0.05, 1.05)
    axis.grid(alpha=0.3)
    axis.legend()
    return _save(figure, Path(output) / "success_vs_steps.png")


def plot_catch_accuracy(episodes: pd.DataFrame, output: str | Path) -> Path:
    """Position error and relative velocity at termination by algorithm."""
    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=(11, 4))
    if not episodes.empty and "position_error" in episodes.columns:
        episodes.boxplot(column="position_error", by="algorithm", ax=axis_a)
    else:
        axis_a.text(0.5, 0.5, "no position_error column", ha="center", va="center")
    if not episodes.empty and "relative_velocity" in episodes.columns:
        episodes.boxplot(column="relative_velocity", by="algorithm", ax=axis_b)
    else:
        axis_b.text(0.5, 0.5, "no relative_velocity column", ha="center", va="center")
    axis_a.set_title("Position error")
    axis_b.set_title("Relative velocity")
    axis_a.set_xlabel("")
    axis_b.set_xlabel("")
    figure.suptitle("")
    return _save(figure, Path(output) / "catch_accuracy.png")


def plot_summary(summary: pd.DataFrame, output: str | Path) -> Path:
    """Mean reward and success rate with variability across seeds."""
    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=(11, 4))
    if not summary.empty:
        algorithms = summary["algorithm"]
        axis_a.bar(algorithms, summary["mean_reward"], yerr=summary["std_reward"].fillna(0))
        axis_b.bar(algorithms, summary["success_rate"])
    axis_a.set_ylabel("Mean episode reward")
    axis_b.set_ylabel("Success rate")
    axis_a.tick_params(axis="x", rotation=45)
    axis_b.tick_params(axis="x", rotation=45)
    axis_a.grid(alpha=0.3, axis="y")
    axis_b.grid(alpha=0.3, axis="y")
    return _save(figure, Path(output) / "algorithm_summary.png")
