"""Squashed Gaussian policy shared by the continuous-control algorithms."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal, TanhTransform, TransformedDistribution

from chopstick_rl.networks.mlp import MLP

ACTION_DIM = 6


def scale_action(raw: torch.Tensor) -> torch.Tensor:
    """Map raw [-1, 1] outputs to the environment's action ranges."""
    scaled = raw.clone()
    scaled[..., 0] = (raw[..., 0] + 1.0) / 2.0
    return scaled


def unscale_action(action: torch.Tensor) -> torch.Tensor:
    """Map environment actions back to raw [-1, 1]."""
    raw = action.clone()
    raw[..., 0] = 2.0 * action[..., 0] - 1.0
    return raw


class SquashedGaussianPolicy(nn.Module):
    """Gaussian policy in raw action space, squashed by tanh, then scaled."""

    def __init__(
        self,
        observation_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.mean_net = MLP(observation_dim, ACTION_DIM, hidden_sizes)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), log_std_init))

    def distribution(self, observation: torch.Tensor) -> TransformedDistribution:
        """Return the raw-action distribution for a batch of observations."""
        mean = self.mean_net(observation)
        std = self.log_std.exp().expand_as(mean)
        base = Normal(mean, std)
        return TransformedDistribution(base, [TanhTransform(cache_size=1)])

    def sample(
        self, observation: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (environment action, log probability of that action)."""
        distribution = self.distribution(observation)
        if deterministic:
            raw = torch.tanh(self.mean_net(observation))
            log_prob = torch.zeros(observation.shape[0], device=observation.device)
        else:
            raw = distribution.rsample()
            log_prob = distribution.log_prob(raw).sum(dim=-1)
        # The throttle dimension is compressed by 1/2 when scaled to [0, 1].
        log_prob = log_prob - math.log(0.5)
        return scale_action(raw), log_prob

    def log_prob(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Log probability of an environment action under this policy."""
        raw = unscale_action(action)
        distribution = self.distribution(observation)
        return distribution.log_prob(raw).sum(dim=-1) - math.log(0.5)

    def entropy(self, observation: torch.Tensor) -> torch.Tensor:
        """Approximate entropy via sampled raw actions."""
        distribution = self.distribution(observation)
        raw = distribution.rsample()
        return -distribution.log_prob(raw).sum(dim=-1).mean()
