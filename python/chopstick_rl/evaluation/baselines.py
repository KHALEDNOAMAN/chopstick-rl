"""Non-RL PID baseline for the same shared environment."""

from __future__ import annotations

from typing import Any

import numpy as np


class PIDBaseline:
    """Simple altitude/alignment controller; a reference, not an RL algorithm."""

    name = "pid"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Map normalized observations to the eight control channels."""
        altitude_error = float(observation[1] - observation[15])
        vertical_speed = float(observation[4])
        lateral_x = float(observation[17])
        lateral_z = float(observation[19])
        angular_x = float(observation[10])
        angular_z = float(observation[12])

        throttle = 0.5 - 0.08 * altitude_error - 0.6 * vertical_speed
        gimbal_z = float(np.clip(-4.0 * lateral_x, -1.0, 1.0))
        gimbal_x = float(np.clip(4.0 * lateral_z, -1.0, 1.0))
        return np.array(
            [
                np.clip(throttle, 0.0, 1.0),
                gimbal_x,
                gimbal_z,
                np.clip(-2.0 * angular_x, -1.0, 1.0),
                np.clip(-2.0 * angular_z, -1.0, 1.0),
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = False) -> dict[str, Any]:
        """Run one deterministic PID episode."""
        observation, info = env.reset(seed=seed)
        rewards: list[float] = []
        for _ in range(int(self.config.get("max_steps", 2000))):
            observation, reward, terminated, truncated, info = env.step(self.act(observation))
            rewards.append(float(reward))
            if terminated or truncated:
                break
        return {
            "episode_reward": float(sum(rewards)),
            "steps": len(rewards),
            "catch_success": bool(info.get("catch_success", False)),
            "termination_reason": str(info.get("termination_reason", "")),
        }
