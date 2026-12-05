"""Shared neural network modules (PyTorch primitives only)."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """A simple feed-forward network with configurable hidden layers."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), activation()])
            previous = size
        layers.append(nn.Linear(previous, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the network output."""
        return self.network(x)


class QNetwork(MLP):
    """Action-value network for discrete control."""

    def __init__(self, observation_dim: int, action_count: int, hidden_sizes=(128, 128)) -> None:
        super().__init__(observation_dim, action_count, hidden_sizes)


class ValueNetwork(MLP):
    """State-value network for actor-critic methods."""

    def __init__(self, observation_dim: int, hidden_sizes=(128, 128)) -> None:
        super().__init__(observation_dim, 1, hidden_sizes)
