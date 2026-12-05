"""Common agent interface used by the training CLI."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

import numpy as np
import torch


class BaseAgent(abc.ABC):
    """Every algorithm exposes the same three operations to the trainer."""

    name = "base"

    def __init__(
        self,
        observation_dim: int,
        config: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        self.observation_dim = int(observation_dim)
        self.config = config or {}
        self.device = torch.device(device)
        self.total_steps = 0
        self.episodes = 0

    @abc.abstractmethod
    def act(self, observation: np.ndarray, deterministic: bool = False) -> Any:
        """Select an action for one observation."""

    @abc.abstractmethod
    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect one episode (or group) and perform all algorithm updates."""

    @abc.abstractmethod
    def networks_state(self) -> dict[str, Any]:
        """Return serializable network state."""

    @abc.abstractmethod
    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore network state."""

    def save(self, path: str | Path) -> None:
        """Write a checkpoint."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": self.name,
                "networks": self.networks_state(),
                "total_steps": self.total_steps,
                "episodes": self.episodes,
            },
            destination,
        )

    def load(self, path: str | Path) -> None:
        """Read a checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.load_networks_state(checkpoint["networks"])
        self.total_steps = int(checkpoint.get("total_steps", 0))
        self.episodes = int(checkpoint.get("episodes", 0))
