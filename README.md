# CHOPSTICK

**Teaching rockets how to come home.**

CHOPSTICK is a research project that simulates a SpaceX Super Heavy-class booster
returning to a Mechazilla-style launch tower, and uses that single shared
environment to implement, train, evaluate and compare seven reinforcement
learning algorithms.

> **Status: all seven phases implemented.** C# physics, control, catching and a
> UDP bridge; a tested Gymnasium environment; seven independent PyTorch
> algorithms; and a common training/experiment CLI with plots and a PID baseline.
> The Unity Editor is not installed here, so C# is uncompiled and **no real
> Unity training results are claimed**. All executed tests use the local mock.
> See [Project status](#project-status).

## Goals

- A detailed 3D booster and catch tower, modelled in Blender and rendered in Unity 6.
- A physically simulated, configurable rocket dynamics model in C# / Unity PhysX.
- A Gymnasium-style Python environment with a documented observation, action and
  reward contract, shared by every algorithm.
- **Independent PyTorch implementations** of DQN, REINFORCE, GRPO, TRPO, PPO,
  PETS and AlphaZero-inspired MCTS — not wrappers around Stable-Baselines3,
  CleanRL or the ML-Agents trainers.
- Reproducible, multi-seed experiments with a PID baseline and honest accounting
  of real environment steps versus model/search steps.

## Repository layout

```
chopstick-rl/
├── unity/Chopstick/          Unity 6 project skeleton (Assets/, Packages/, ProjectSettings/)
├── blender/                  Blender source files: rocket/, tower/, environment/
├── python/
│   ├── chopstick_rl/         Python package
│   │   ├── environment/      Gymnasium env + Unity bridge          (Phase 5)
│   │   ├── algorithms/       dqn, reinforce, grpo, trpo, ppo, pets, alphazero (Phase 6)
│   │   ├── networks/         shared PyTorch modules                (Phase 6)
│   │   ├── training/         common train CLI                      (Phase 6)
│   │   ├── evaluation/       comparison and metrics                (Phase 7)
│   │   ├── utilities/        seeding, config, logging
│   │   └── visualization/    TensorBoard / Matplotlib reporting    (Phase 7)
│   ├── configs/              YAML hyperparameters
│   └── tests/                unit + Unity communication integration tests
├── experiments/              configurations/ and results/
├── docs/                     ARCHITECTURE, PHYSICS, RL_ALGORITHMS, ENVIRONMENT, EXPERIMENTS
├── scripts/                  developer utilities
└── pyproject.toml (in python/)
```

## Prerequisites

| Tool | Required version | Notes |
|---|---|---|
| Unity Editor | 6000.3.29f1 (Unity 6.3 LTS) targeted | **Not installed** in this session; install via Unity Hub |
| Blender | 4.x or newer recommended | **Not installed**; needed from Phase 2 |
| Python | 3.10.12 (project-local, managed by uv) | System Python is left untouched |
| uv | >= 0.4 | Already installed in this session |

ML-Agents 4.x officially supports Python 3.10.1-3.10.12. We provision Python
3.10.12 through uv rather than changing the system interpreter. The Python
bridge does **not** depend on `mlagents-envs`, because that package pins
`numpy<1.24` and conflicts with the PyTorch 2.8 / numpy 2.x algorithm stack.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#unity--python-bridge).

## Quick start

PowerShell (current session):

```powershell
# Install uv once (user site, does not change the system interpreter)
python -m pip install --user uv

# Provision the project interpreter and install locked dependencies
& "$env:APPDATA\Python\Python313\Scripts\uv.exe" python install 3.10.12
& "$env:APPDATA\Python\Python313\Scripts\uv.exe" sync --project python

# Verify the foundation
& python\.venv\Scripts\python.exe scripts\verify_setup.py
& python\.venv\Scripts\python.exe -m pytest python\tests -q
& python\.venv\Scripts\python.exe scripts\check_csharp_syntax.py
```

Fish shell (Fedora / Linux equivalent):

```fish
uv python install 3.10.12
uv sync --project python
python/.venv/bin/python scripts/verify_setup.py
python/.venv/bin/python -m pytest python/tests -q
```

Rebuild and verify the Phase 2 assets:

```powershell
& python\.venv\Scripts\python.exe scripts\build_assets.py `
  --blender "$env:TEMP\chopstick-tools\blender-4.5.17-windows-x64\blender.exe"
& python\.venv\Scripts\python.exe scripts\verify_assets.py
```

```fish
python/.venv/bin/python scripts/build_assets.py --blender /path/to/blender
python/.venv/bin/python scripts/verify_assets.py
```

In Unity 6, open `unity/Chopstick`, then run **Chopstick > 1. Setup Materials**
and **Chopstick > 2. Build Training Scene / Build Visualization Scene**.

Train an algorithm (from `python/`, with the project environment active):

```bash
python -m chopstick_rl.training.train --algorithm ppo --config configs/ppo.yaml
```

Add `--use-mock` for a smoke run without Unity, `--eval` for deterministic
evaluation, `--resume` to continue from a checkpoint, and `--seed` for repeats.

## Project status

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation, tooling, docs | **Complete** |
| 2 | Blender rocket / tower / environment models | **Complete** (Unity import unverified) |
| 3 | Rigid-body physics, engine, gimbal, RCS, manual control | **Implemented** (Unity verification pending) |
| 4 | Catching arms, hardpoints, catch validation | **Implemented** (Unity verification pending) |
| 5 | Python environment + Unity bridge | **Implemented** (Unity round-trip unverified) |
| 6 | Seven independent RL algorithms | **Implemented** (mock-validated) |
| 7 | Experiments, comparison, visualization | **Implemented** (no results claimed) |

Nothing in `algorithms/` is implemented yet; the directories exist only as
reserved module boundaries. No assets or training results have been fabricated.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [3D assets and modelling pipeline](docs/ASSETS.md)
- [Physics model and assumptions](docs/PHYSICS.md)
- [RL algorithms: mathematical foundations](docs/RL_ALGORITHMS.md)
- [Environment contract](docs/ENVIRONMENT.md)
- [Experiments and comparison methodology](docs/EXPERIMENTS.md)

## Development rules

We keep physics and RL independent, pin hyperparameters in YAML, use type hints,
test what exists, and never present unverified results as working. Physics is an
approximation inspired by a Super Heavy-class booster, **not** a reproduction of
SpaceX's proprietary flight model.
