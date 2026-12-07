"""Minimal custom agent using only the public CHOPSTICK API.

This is deliberately a random policy: it demonstrates the integration contract,
not a baseline result. Replace ``select_action`` and ``train`` with your own
algorithm.

From the repository root:

    python/.venv/Scripts/python.exe python/examples/custom_agent.py
"""

from __future__ import annotations

from typing import Any

import chopstick
import numpy as np


class RandomAgent:
    """A tiny external agent that never imports CHOPSTICK internals."""

    def __init__(
        self,
        observation_space: Any,
        action_space: Any,
        seed: int = 0,
    ) -> None:
        self.observation_space = observation_space
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def select_action(self, observation: np.ndarray) -> Any:
        """Return one action for the current observation."""
        del observation
        if hasattr(self.action_space, "n"):
            return int(self.rng.integers(self.action_space.n))
        return self.action_space.sample()

    def train(self, env: Any, total_timesteps: int = 200, seed: int = 0) -> dict[str, float]:
        """Collect interactions and return aggregate diagnostics."""
        observation, _ = env.reset(seed=seed)
        episode_reward = 0.0
        catch_success = 0.0
        steps = 0
        for _ in range(total_timesteps):
            observation, reward, terminated, truncated, info = env.step(
                self.select_action(observation)
            )
            episode_reward += reward
            steps += 1
            if terminated or truncated:
                catch_success = float(info.get("catch_success", False))
                break
        return {
            "steps": float(steps),
            "episode_reward": episode_reward,
            "catch_success": catch_success,
        }


def main() -> int:
    """Train the random agent for a short mock episode and print the result."""
    env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    try:
        agent = RandomAgent(env.observation_space, env.action_space, seed=7)
        result = agent.train(env, total_timesteps=200, seed=7)
        print(result)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
