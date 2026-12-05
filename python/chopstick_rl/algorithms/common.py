"""Buffers and numerical helpers shared by the algorithm modules."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class Transition:
    """A single environment transition."""

    observation: np.ndarray
    action: np.ndarray | int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool
    info: dict[str, Any]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def discount_returns(rewards: list[float], gamma: float) -> np.ndarray:
    """Monte Carlo discounted returns for a complete trajectory."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for index in reversed(range(len(rewards))):
        running = rewards[index] + gamma * running
        returns[index] = running
    return returns


class ReplayBuffer:
    """Uniform experience replay for off-policy algorithms."""

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.items: list[Transition] = []
        self.cursor = 0

    def add(self, transition: Transition) -> None:
        """Append a transition, overwriting the oldest when full."""
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.cursor] = transition
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, batch_size: int) -> list[Transition]:
        """Sample without replacement when possible."""
        count = min(batch_size, len(self.items))
        indices = np.random.choice(len(self.items), size=count, replace=False)
        return [self.items[int(index)] for index in indices]

    def __len__(self) -> int:
        return len(self.items)


class RolloutBuffer:
    """On-policy trajectory storage with Generalized Advantage Estimation."""

    def __init__(self) -> None:
        self.observations: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probabilities: list[float] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.dones: list[bool] = []
        self.advantages = np.zeros(0, dtype=np.float32)
        self.returns = np.zeros(0, dtype=np.float32)

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        log_probability: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        """Store one on-policy step."""
        self.observations.append(np.asarray(observation, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.log_probabilities.append(float(log_probability))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))

    def clear(self) -> None:
        """Discard stored data."""
        self.observations.clear()
        self.actions.clear()
        self.log_probabilities.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.advantages = np.zeros(0, dtype=np.float32)
        self.returns = np.zeros(0, dtype=np.float32)

    def compute_gae(self, last_value: float, gamma: float, lam: float) -> None:
        """Compute GAE advantages and value targets in place."""
        length = len(self.rewards)
        self.advantages = np.zeros(length, dtype=np.float32)
        self.returns = np.zeros(length, dtype=np.float32)
        gae = 0.0
        next_value = float(last_value)
        for index in reversed(range(length)):
            delta = (
                self.rewards[index]
                + gamma * next_value * (1.0 - self.dones[index])
                - self.values[index]
            )
            gae = delta + gamma * lam * (1.0 - self.dones[index]) * gae
            self.advantages[index] = gae
            self.returns[index] = gae + self.values[index]
            next_value = self.values[index]

    def tensors(self) -> dict[str, torch.Tensor]:
        """Convert stored data to batched tensors."""
        return {
            "observations": torch.as_tensor(np.stack(self.observations), dtype=torch.float32),
            "actions": torch.as_tensor(np.stack(self.actions), dtype=torch.float32),
            "log_probabilities": torch.as_tensor(self.log_probabilities, dtype=torch.float32),
            "advantages": torch.as_tensor(self.advantages, dtype=torch.float32),
            "returns": torch.as_tensor(self.returns, dtype=torch.float32),
            "values": torch.as_tensor(self.values, dtype=torch.float32),
        }


def as_tensor(observation: np.ndarray) -> torch.Tensor:
    """Convert an observation to a batched float tensor."""
    return torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
