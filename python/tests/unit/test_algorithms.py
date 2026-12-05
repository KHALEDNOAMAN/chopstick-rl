"""Smoke tests proving every algorithm can collect, update and checkpoint."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from chopstick_rl.algorithms.alphazero import AlphaZeroAgent
from chopstick_rl.algorithms.dqn import DQNAgent
from chopstick_rl.algorithms.grpo import GRPOAgent
from chopstick_rl.algorithms.pets import PETSAgent
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.algorithms.reinforce import REINFORCEAgent
from chopstick_rl.algorithms.trpo import TRPOAgent
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge

SHORT: dict[str, Any] = {"max_steps": 6, "hidden_sizes": (16, 16)}

AGENTS: list[tuple[type, dict[str, Any], str]] = [
    (DQNAgent, {**SHORT, "buffer_size": 32, "batch_size": 4}, "discrete"),
    (REINFORCEAgent, {**SHORT, "normalize_returns": False}, "continuous"),
    (GRPOAgent, {**SHORT, "group_size": 2, "epochs": 1}, "continuous"),
    (
        TRPOAgent,
        {**SHORT, "cg_iterations": 3, "line_search_steps": 2, "value_epochs": 1},
        "continuous",
    ),
    (PPOAgent, {**SHORT, "epochs": 1, "minibatch_size": 4}, "continuous"),
    (
        PETSAgent,
        {
            **SHORT,
            "ensemble_size": 2,
            "horizon": 2,
            "cem_samples": 4,
            "cem_elites": 2,
            "cem_iterations": 1,
            "model_warmup_steps": 2,
            "model_train_interval": 2,
            "model_epochs": 1,
            "model_batch_size": 4,
        },
        "continuous",
    ),
    (
        AlphaZeroAgent,
        {
            **SHORT,
            "mcts_simulations": 2,
            "mcts_depth": 2,
            "model_warmup_steps": 1,
            "train_epochs": 1,
            "model_train_epochs": 1,
        },
        "discrete",
    ),
]


@pytest.mark.parametrize(("agent_class", "config", "mode"), AGENTS)
def test_agent_runs_one_episode(agent_class, config, mode, tmp_path) -> None:
    """Each learner completes an episode and returns finite statistics."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": mode}},
        use_unity=False,
        bridge=MockUnityBridge(max_steps=6),
    )
    agent = agent_class(observation_dim=33, config=config)
    stats = agent.run_episode(env, seed=7)
    assert np.isfinite(stats["episode_reward"])
    assert stats["steps"] > 0
    assert isinstance(stats["catch_success"], bool)
    assert np.isfinite(stats.get("loss", 0.0))

    checkpoint = tmp_path / f"{agent.name}.pt"
    agent.save(checkpoint)
    agent.load(checkpoint)
    assert agent.total_steps == stats["steps"]
    env.close()


def test_agent_names_are_distinct() -> None:
    """The seven implementations remain separate modules."""
    names = [agent_class(observation_dim=33, config=config).name for agent_class, config, _ in AGENTS]
    assert len(set(names)) == 7
