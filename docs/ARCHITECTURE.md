# Architecture

## Design principles

1. **One environment, seven learners.** The Unity simulation owns physics and the
   catch rules. Every Python algorithm talks to the same observation/action
   contract; no algorithm gets a private environment.
2. **Physics is independent of RL.** C# never imports learning code, and Python
   never reimplements the dynamics. The only shared artifact is the numeric
   observation/action schema.
3. **Independent algorithm implementations.** Each algorithm under
   `python/chopstick_rl/algorithms/` owns its own loss, optimizer loop and
   buffer code using PyTorch primitives. No Stable-Baselines3, CleanRL or
   ML-Agents trainer imports.
4. **Configuration over hardcoding.** Hyperparameters and environment settings
   come from YAML.
5. **Two scenes, one logic.** `Training.unity` and `Visualization.unity` use the
   same C# physics and catching assemblies; only rendering/cameras differ.

## Top-level structure

| Path | Responsibility |
|---|---|
| `unity/Chopstick/Assets/Scripts/Physics/` | Rigidbody dynamics, engine, gimbal, RCS, fuel, wind |
| `unity/Chopstick/Assets/Scripts/Control/` | Control interface, manual keyboard controller |
| `unity/Chopstick/Assets/Scripts/Environment/` | Episode lifecycle, resets, disturbances, scene config |
| `unity/Chopstick/Assets/Scripts/Catching/` | Arm mechanism, hardpoint alignment, catch validation |
| `unity/Chopstick/Assets/Scripts/Communication/` | UDP bridge, message schema, episode reporting |
| `unity/Chopstick/Assets/Models/{Rocket,Mechazilla,Environment}/` | Imported Blender assets |
| `blender/{rocket,tower,environment}/` | Editable Blender source files |
| `python/chopstick_rl/environment/` | `ChopstickEnv` (Gymnasium API) and bridge client |
| `python/chopstick_rl/algorithms/` | Seven independent PyTorch learners |
| `python/chopstick_rl/networks/` | Shared MLP / distribution helpers |
| `python/chopstick_rl/training/` | `train.py` CLI, checkpointing, seeding |
| `python/chopstick_rl/evaluation/` | Metrics, seeds, PID baseline, comparison tables |
| `python/chopstick_rl/visualization/` | TensorBoard writers and Matplotlib figures |
| `experiments/` | Configurations and immutable run outputs |

## Data flow

```
Python trainer
  -> ChopstickEnv.step(action)                 [gymnasium-style]
  -> BridgeClient serializes action            [JSON over UDP]
  -> Unity ChopstickBridge receives command
  -> RocketController applies throttle/gimbal/RCS
  -> PhysX steps fixed DeltaTime (e.g. 1/100 s)
  -> CatchValidator evaluates hardpoints + velocity + orientation
  -> Unity serializes observation/reward/terminated/info
  -> BridgeClient returns (obs, reward, terminated, truncated, info)
```

Episodes are reset from Python (`reset()` -> deterministic seed + initial state)
or by Unity when `MaxStep` is reached. The bridge must support both paths and
tag every message with `episode_id` and `step_index` so late or duplicate
packets can be discarded.

## Unity / Python bridge

The bridge is intentionally **not** built on `mlagents-envs`:

- `mlagents-envs` pins `numpy<1.24`, which is incompatible with the
  `torch==2.8.0` / `numpy==2.x` stack used for independent algorithm code.
- Our observation and action spaces are fixed and numeric; we do not need the
  ML-Agents trainer, curriculum, or side-channel machinery.
- A small owned protocol keeps the seven algorithms on exactly the same
  contract and avoids silently inheriting someone else's PPO implementation.

Protocol sketch (to be finalized in Phase 5, not implemented in Phase 1):

- Transport: UDP on `127.0.0.1:55001` (configurable port per worker).
- Request: `{episode_id, step_index, action, reset, seed}`.
- Response: `{episode_id, step_index, observation, reward, terminated, truncated, info}`.
- Observations are float arrays normalized by documented constants; `info` carries
  catch diagnostics and component rewards.
- Timeouts and checksums are required; a dropped packet must fail loudly, never
  silently produce a zero reward.

If the team later chooses to use the ML-Agents C# package, it can be added to
`Packages/manifest.json`, but the Python learning stack stays independent.

## Determinism and reproducibility

- Each run records: git-less source snapshot (project version + config hash),
  seed, Unity version, Python version, package versions, and start time.
- Reset seeds flow from Python into Unity's disturbance RNG; physics uses a
  fixed timestep so the same seed reproduces the same initial conditions.
- Multiple parallel Unity workers use distinct ports; results are aggregated by
  seed, never by picking the best run.

## Sample accounting

The trainer records three counters separately:

| Counter | Meaning |
|---|---|
| `real_env_steps` | Actual Unity `step()` calls |
| `model_sim_steps` | PETS imagined rollouts inside the learned dynamics model |
| `search_sim_steps` | AlphaZero MCTS simulations (and GRPO group rollouts) |

Sample-efficiency plots always label which counter they use. See
[EXPERIMENTS.md](EXPERIMENTS.md).

## Currently implemented vs reserved

Implemented in Phase 1: directory structure, dependency lock, config skeleton,
verification script, documentation, package metadata.

Implemented in Phase 2: procedural Blender sources and generated FBX/PNG assets
(see [ASSETS.md](ASSETS.md)), plus Unity Editor scripts that create materials and
assemble both scenes.

Implemented in Phase 3: configurable C# rigid-body dynamics, engine/gimbal/RCS,
fuel and wind, a manual keyboard controller, and a Python reference model used
for executable equation tests.

Implemented in Phase 4: scripted catch arms, hardpoint/tip alignment checks,
catch validation with dwell and safety limits, collision-based unsafe-contact
reporting, and a Python reference validator with tests.

Implemented in Phase 5: the 33-float observation builder, shared reward
calculator, UDP/JSON bridge on the Unity side, and the Python `ChopstickEnv`,
`UnityBridge` client and local mock server. Integration tests exercise real UDP
round trips against the mock server.

Implemented in Phase 6: DQN, REINFORCE, GRPO, TRPO, PPO, PETS and
AlphaZero-inspired MCTS as separate PyTorch modules behind a common agent
interface. Each has a smoke test using the mock environment.

Implemented in Phase 7: `training/train.py`, seven YAML configs, episode CSV/
TensorBoard logging, checkpoints, PID baseline, metrics and Matplotlib figures.

The C# project compiles cleanly in Unity 6000.3.29f1, both scenes build, and a
live play-mode UDP round-trip passes. **No real Unity training results are
reported yet**; algorithm smoke tests still use the mock environment.

All Phase 1-7 module boundaries now contain implementations: Python algorithms,
environment, networks, training, evaluation, visualization, Unity scripts and
the Blender asset pipeline.
