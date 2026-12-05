"""Gymnasium-style wrapper around Unity (or the local mock bridge)."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.environment.unity_bridge import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    BridgeConfig,
    UnityBridge,
)

DISCRETE_ACTIONS = 3**ACTION_SIZE


def decode_discrete_action(index: int) -> np.ndarray:
    """Decode a 729-action grid into the six physical control values."""
    if not 0 <= index < DISCRETE_ACTIONS:
        raise ValueError(f"discrete action must be in [0, {DISCRETE_ACTIONS})")
    digits = []
    remaining = int(index)
    for _ in range(ACTION_SIZE):
        digits.append(remaining % 3)
        remaining //= 3
    throttle = [0.0, 0.5, 1.0][digits[0]]
    axes = [-1.0, 0.0, 1.0]
    return np.array([throttle, *(axes[d] for d in digits[1:])], dtype=np.float32)


class ChopstickEnv(gym.Env):
    """One episode of the shared booster-catching task."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        use_unity: bool = True,
        bridge: Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config or {}
        environment = self.config.get("environment", {})
        self.control_mode = environment.get("control_mode", "continuous")

        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )
        if self.control_mode == "discrete":
            self.action_space = gym.spaces.Discrete(DISCRETE_ACTIONS)
        elif self.control_mode == "continuous":
            self.action_space = gym.spaces.Box(
                low=np.array([0.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            raise ValueError(f"unknown control mode: {self.control_mode}")

        if bridge is not None:
            self.bridge = bridge
        elif use_unity:
            self.bridge = UnityBridge(
                BridgeConfig(
                    host=environment.get("unity_host", "127.0.0.1"),
                    port=int(environment.get("unity_port", 55001)),
                )
            )
        else:
            self.bridge = MockUnityBridge()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode with a reproducible seed."""
        super().reset(seed=seed)
        chosen_seed = seed if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        response = self.bridge.reset(chosen_seed)
        self._validate(response)
        return self._observation(response), dict(response["info"])

    def step(
        self, action: np.ndarray | list[float] | int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one action and return the Gymnasium 5-tuple."""
        if isinstance(self.action_space, gym.spaces.Discrete):
            physical = decode_discrete_action(int(action))
        else:
            physical = np.asarray(action, dtype=np.float32).reshape(-1)
            if physical.shape != (ACTION_SIZE,):
                raise ValueError(f"action must have shape ({ACTION_SIZE},)")
        response = self.bridge.step([float(value) for value in physical])
        self._validate(response)
        return (
            self._observation(response),
            float(response["reward"]),
            bool(response["terminated"]),
            bool(response["truncated"]),
            dict(response["info"]),
        )

    def close(self) -> None:
        """Close the underlying bridge if it owns a socket."""
        if hasattr(self.bridge, "close"):
            self.bridge.close()

    @staticmethod
    def _observation(response: dict[str, Any]) -> np.ndarray:
        return np.asarray(response["observation"], dtype=np.float32)

    @staticmethod
    def _validate(response: dict[str, Any]) -> None:
        if "observation" not in response or len(response["observation"]) != OBSERVATION_SIZE:
            raise RuntimeError("bridge returned an invalid observation")
