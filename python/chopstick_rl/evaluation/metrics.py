"""Metrics and aggregation for cross-algorithm comparison."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_episodes(paths: list[str | Path]) -> pd.DataFrame:
    """Concatenate episode CSVs from run directories or CSV files."""
    frames: list[pd.DataFrame] = []
    for path in paths:
        source = Path(path)
        csv_path = source if source.is_file() else source / "episodes.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"no episodes.csv in run: {source}")
        frames.append(pd.read_csv(csv_path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """Compute per-algorithm summary statistics across all seeds."""
    if episodes.empty:
        return pd.DataFrame()
    grouped = episodes.groupby("algorithm")
    summary = grouped.agg(
        episodes=("episode", "count"),
        seeds=("seed", "nunique"),
        mean_reward=("episode_reward", "mean"),
        std_reward=("episode_reward", "std"),
        success_rate=("catch_success", "mean"),
        std_success_rate=("catch_success", "std"),
        mean_steps=("steps", "mean"),
    )
    summary["total_steps"] = grouped["steps"].sum()
    if "model_steps" in episodes.columns:
        summary["total_model_steps"] = grouped["model_steps"].sum()
    if "search_steps" in episodes.columns:
        summary["total_search_steps"] = grouped["search_steps"].sum()
    if "fuel_used" in episodes.columns:
        summary["mean_fuel_used"] = grouped["fuel_used"].mean()
    if "position_error" in episodes.columns:
        summary["mean_position_error"] = grouped["position_error"].mean()
    if "relative_velocity" in episodes.columns:
        summary["mean_relative_velocity"] = grouped["relative_velocity"].mean()
    return summary.reset_index()


def success_by_step(episodes: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Rolling success rate per algorithm ordered by cumulative steps."""
    if episodes.empty:
        return pd.DataFrame()
    data = episodes.copy()
    data["cumulative_steps"] = data.groupby("algorithm")["steps"].cumsum()
    data["rolling_success"] = data.groupby("algorithm")["catch_success"].transform(
        lambda values: values.rolling(window, min_periods=1).mean()
    )
    return data
