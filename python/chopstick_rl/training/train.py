"""Common training/evaluation entry point for all seven algorithms.

Example:
    python -m chopstick_rl.training.train --algorithm ppo --config configs/ppo.yaml
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from chopstick_rl.algorithms.alphazero import AlphaZeroAgent
from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import set_seed
from chopstick_rl.algorithms.dqn import DQNAgent
from chopstick_rl.algorithms.grpo import GRPOAgent
from chopstick_rl.algorithms.pets import PETSAgent
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.algorithms.reinforce import REINFORCEAgent
from chopstick_rl.algorithms.trpo import TRPOAgent
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.environment.unity_bridge import OBSERVATION_SIZE

AGENTS: dict[str, type[BaseAgent]] = {
    "dqn": DQNAgent,
    "reinforce": REINFORCEAgent,
    "grpo": GRPOAgent,
    "trpo": TRPOAgent,
    "ppo": PPOAgent,
    "pets": PETSAgent,
    "alphazero": AlphaZeroAgent,
}
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(path: str | Path) -> dict[str, Any]:
    """Layer an algorithm config over the shared base config."""
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))
    override = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def make_agent(name: str, observation_dim: int, config: dict[str, Any], device: str) -> BaseAgent:
    """Instantiate the requested algorithm."""
    if name not in AGENTS:
        raise ValueError(f"unknown algorithm: {name}; choose from {sorted(AGENTS)}")
    selected = torch.device(device)
    if selected.type == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("--device xpu requested but torch.xpu.is_available() is False")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return AGENTS[name](observation_dim, config.get("algorithm", {}), device=device)


def make_env(config: dict[str, Any], use_mock: bool) -> ChopstickEnv:
    """Create the shared environment (mock only for smoke runs)."""
    if use_mock:
        bridge = MockUnityBridge(seed=int(config["experiment"].get("seed", 42)))
        return ChopstickEnv(config=config, use_unity=False, bridge=bridge)
    return ChopstickEnv(config=config, use_unity=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a training or evaluation run and write its artifacts."""
    set_seed(int(args.seed))
    config = load_config(args.config)
    config["experiment"]["seed"] = int(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    env = make_env(config, args.use_mock)
    agent = make_agent(args.algorithm, OBSERVATION_SIZE, config, args.device)
    if args.resume:
        agent.load(output / "checkpoints" / "latest.pt")

    writer = SummaryWriter(log_dir=str(output / "tensorboard"))
    rows: list[dict[str, Any]] = []
    episodes = int(args.episodes if args.episodes is not None else config["experiment"]["episodes"])
    for episode in range(episodes):
        stats = agent.run_episode(
            env,
            seed=int(args.seed) + episode,
            explore=not args.eval,
        )
        row = {
            "episode": episode,
            "algorithm": args.algorithm,
            "seed": int(args.seed),
            **stats,
        }
        rows.append(row)
        writer.add_scalar("episode/reward", stats["episode_reward"], agent.total_steps)
        writer.add_scalar("episode/success", float(stats["catch_success"]), agent.total_steps)
        writer.add_scalar("episode/loss", float(stats.get("loss", 0.0)), agent.total_steps)
        if (episode + 1) % int(config["experiment"]["checkpoint_every_episodes"]) == 0:
            agent.save(output / "checkpoints" / "latest.pt")
        print(
            f"[{args.algorithm}] episode {episode + 1}/{episodes} "
            f"reward={stats['episode_reward']:.3f} success={stats['catch_success']}",
            flush=True,
        )

    agent.save(output / "checkpoints" / "latest.pt")
    pd.DataFrame(rows).to_csv(output / "episodes.csv", index=False)
    summary = {
        "algorithm": args.algorithm,
        "seed": int(args.seed),
        "episodes": episodes,
        "total_steps": agent.total_steps,
        "mean_reward": float(pd.DataFrame(rows)["episode_reward"].mean()),
        "success_rate": float(pd.DataFrame(rows)["catch_success"].mean()),
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "mock": bool(args.use_mock),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    writer.close()
    env.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Define the shared CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, choices=sorted(AGENTS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--output-dir", default="experiments/results/run")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="use the local mock bridge for smoke tests (never for reported results)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
