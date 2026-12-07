"""PPO: clipped surrogate objective, GAE, value loss and entropy bonus."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import RolloutBuffer
from chopstick_rl.networks.continuous_policy import SquashedGaussianPolicy
from chopstick_rl.networks.mlp import ValueNetwork

DEFAULTS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_epsilon": 0.2,
    "value_coefficient": 0.5,
    "entropy_coefficient": 0.01,
    "epochs": 4,
    "minibatch_size": 64,
    "hidden_sizes": (128, 128),
    "max_steps": 2000,
}


class PPOAgent(BaseAgent):
    """Standard actor-critic PPO over continuous controls."""

    name = "ppo"
    action_space_type = "continuous"

    def __init__(
        self,
        observation_dim: int,
        config: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__(observation_dim, config, device)
        settings = dict(DEFAULTS)
        settings.update(self.config)
        self.config = settings
        self.policy = SquashedGaussianPolicy(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.value_network = ValueNetwork(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value_network.parameters()),
            lr=float(settings["learning_rate"]),
        )
        self.buffer = RolloutBuffer()
        self.last_loss = 0.0

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sample an action and cache its value estimate."""
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.policy.sample(tensor, deterministic=deterministic)
            self._last_value = float(self.value_network(tensor).item())
        return action.squeeze(0).cpu().numpy()

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect one trajectory and run multiple optimization epochs."""
        self.buffer.clear()
        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        for _ in range(int(self.config["max_steps"])):
            action = self.act(observation, deterministic=not explore)
            tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            action_tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                log_probability = float(self.policy.log_prob(tensor, action_tensor).item())
            next_observation, reward, terminated, truncated, info = env.step(action)
            self.buffer.add(
                observation,
                action,
                log_probability,
                float(reward),
                self._last_value,
                bool(terminated),
            )
            observation = next_observation
            self.total_steps += 1
            if terminated or truncated:
                break

        # Terminals have zero value. On truncation, bootstrap from the value of
        # the actual final observation, not from the observation before the step.
        last_value = 0.0
        if truncated and not terminated and self.buffer.rewards:
            final_tensor = torch.as_tensor(
                observation, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            with torch.no_grad():
                last_value = float(self.value_network(final_tensor).item())
        if self.buffer.rewards:
            self.buffer.compute_gae(
                last_value,
                float(self.config["gamma"]),
                float(self.config["gae_lambda"]),
            )
            self.update()
        self.episodes += 1
        return {
            "episode_reward": float(sum(self.buffer.rewards)),
            "steps": len(self.buffer.rewards),
            "model_steps": 0,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def update(self) -> float:
        """Clipped surrogate optimization over minibatches."""
        data = self.buffer.tensors()
        observations = data["observations"].to(self.device)
        actions = data["actions"].to(self.device)
        old_log_probabilities = data["log_probabilities"].to(self.device)
        advantages = data["advantages"].to(self.device)
        returns = data["returns"].to(self.device)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        minibatch = max(1, int(self.config["minibatch_size"]))
        for _ in range(int(self.config["epochs"])):
            for start in range(0, observations.shape[0], minibatch):
                stop = start + minibatch
                obs_batch = observations[start:stop]
                act_batch = actions[start:stop]
                old_batch = old_log_probabilities[start:stop]
                adv_batch = advantages[start:stop]
                ret_batch = returns[start:stop]

                log_probabilities = self.policy.log_prob(obs_batch, act_batch)
                ratio = torch.exp(log_probabilities - old_batch)
                clip = float(self.config["clip_epsilon"])
                surrogate = torch.min(
                    ratio * adv_batch,
                    torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_batch,
                ).mean()
                values = self.value_network(obs_batch).squeeze(-1)
                value_loss = torch.nn.functional.mse_loss(values, ret_batch)
                entropy = self.policy.entropy(obs_batch)
                loss = (
                    -surrogate
                    + float(self.config["value_coefficient"]) * value_loss
                    - float(self.config["entropy_coefficient"]) * entropy
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
                self.optimizer.step()
                self.last_loss = float(loss.item())
        return self.last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        return {
            "policy": self.policy.state_dict(),
            "value_network": self.value_network.state_dict(),
        }

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        self.policy.load_state_dict(state["policy"])
        self.value_network.load_state_dict(state["value_network"])
