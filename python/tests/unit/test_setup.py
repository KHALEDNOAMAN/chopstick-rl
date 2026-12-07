"""Unit checks for the Phase 1 project foundation."""

from __future__ import annotations

import json
from pathlib import Path

import chopstick
import chopstick_rl

ROOT = Path(__file__).resolve().parents[3]


def test_package_imports() -> None:
    """Both the public facade and the implementation package import."""
    assert chopstick_rl.__doc__ is not None
    assert "CHOPSTICK" in chopstick_rl.__doc__
    assert chopstick.__version__
    assert chopstick.ENV_ID == "SuperHeavyCatch-v0"


def test_algorithm_packages_exist() -> None:
    """All seven algorithm modules are reserved and importable."""
    for name in (
        "dqn",
        "reinforce",
        "grpo",
        "trpo",
        "ppo",
        "pets",
        "alphazero",
    ):
        module = __import__(f"chopstick_rl.algorithms.{name}", fromlist=[name])
        assert module.__doc__


def test_unity_manifest_is_valid_json() -> None:
    """The Unity package manifest can be parsed."""
    manifest = ROOT / "unity" / "Chopstick" / "Packages" / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert "com.unity.modules.physics" in data["dependencies"]


def test_discrete_action_mapping() -> None:
    """The 6561-action grid decodes into the documented eight controls."""
    from chopstick_rl.environment.chopstick_env import (
        DISCRETE_ACTIONS,
        decode_discrete_action,
    )

    first = decode_discrete_action(0)
    last = decode_discrete_action(DISCRETE_ACTIONS - 1)
    assert DISCRETE_ACTIONS == 6561
    assert first.tolist() == [0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    assert last.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_core_numerical_stack_imports() -> None:
    """Core dependencies are available in the isolated environment."""
    import gymnasium
    import numpy
    import torch

    assert numpy.ndarray is not None
    assert torch.Tensor is not None
    assert gymnasium.Env is not None
