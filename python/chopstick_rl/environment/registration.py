"""Gymnasium registration for the public CHOPSTICK environment IDs."""

from __future__ import annotations

import gymnasium as gym

ENV_ID = "SuperHeavyCatch-v0"
ENTRY_POINT = "chopstick_rl.environment.chopstick_env:ChopstickEnv"


def register_environments() -> None:
    """Register CHOPSTICK ids once, without overwriting another package.

    Importing :mod:`chopstick` or :mod:`chopstick_rl` calls this automatically,
    so ``gymnasium.make("SuperHeavyCatch-v0")`` works after either import.
    """
    if ENV_ID in gym.envs.registry:
        return
    gym.register(
        id=ENV_ID,
        entry_point=ENTRY_POINT,
        # Unity owns episode termination and truncation; no Gymnasium TimeLimit.
        max_episode_steps=None,
        disable_env_checker=False,
    )
