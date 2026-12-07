"""Tests for metrics, plots, the PID baseline and the training CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from chopstick_rl.evaluation.baselines import PIDBaseline
from chopstick_rl.evaluation.metrics import summarize
from chopstick_rl.visualization.plots import plot_reward_curves, plot_success_rates, plot_summary

ROOT = Path(__file__).resolve().parents[3]


def sample_episodes() -> pd.DataFrame:
    """Synthetic episode data for two algorithms."""
    rows = []
    for algorithm, rewards in (("ppo", [1.0, 2.0, 3.0]), ("dqn", [0.0, 1.0, 2.0])):
        for episode, reward in enumerate(rewards):
            rows.append(
                {
                    "algorithm": algorithm,
                    "seed": 42,
                    "episode": episode,
                    "episode_reward": reward,
                    "catch_success": float(reward > 0.0),
                    "steps": 10,
                    "position_error": 1.0,
                    "relative_velocity": 2.0,
                }
            )
    return pd.DataFrame(rows)


def test_summary_statistics() -> None:
    """Summary aggregates reward, success and step counts per algorithm."""
    summary = summarize(sample_episodes()).set_index("algorithm")
    assert summary.loc["ppo", "mean_reward"] == 2.0
    assert summary.loc["dqn", "success_rate"] == pytest.approx(2 / 3)
    assert summary.loc["ppo", "total_steps"] == 30


def test_plots_are_written(tmp_path: Path) -> None:
    """Each figure is saved as a non-empty PNG."""
    episodes = sample_episodes()
    paths = [
        plot_reward_curves(episodes, tmp_path),
        plot_success_rates(episodes, tmp_path),
        plot_summary(summarize(episodes), tmp_path),
    ]
    for path in paths:
        assert path.is_file() and path.stat().st_size > 1000


def test_pid_baseline_act() -> None:
    """PID emits eight bounded controls."""
    observation = np.array([0.18, 5.0, 0.0, 0, -0.01, 0, *([0.0] * 30)], dtype=np.float32)
    action = PIDBaseline().act(observation)
    assert action.shape == (8,)
    assert 0.0 <= action[0] <= 1.0
    assert np.all(action[1:] >= -1.0) and np.all(action[1:] <= 1.0)


def test_training_cli_smoke(tmp_path: Path) -> None:
    """The shared CLI runs one mock episode and writes a summary."""
    from chopstick_rl.training.train import main

    config = yaml.safe_load((ROOT / "python" / "configs" / "ppo.yaml").read_text(encoding="utf-8"))
    config["algorithm"]["max_steps"] = 5
    config["algorithm"]["minibatch_size"] = 4
    config_path = tmp_path / "ppo_short.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "run"
    assert main(
        [
            "--algorithm",
            "ppo",
            "--config",
            str(config_path),
            "--episodes",
            "1",
            "--use-mock",
            "--output-dir",
            str(output),
        ]
    ) == 0
    assert (output / "episodes.csv").is_file()
    assert (output / "summary.json").is_file()
    assert (output / "checkpoints" / "latest.pt").is_file()
