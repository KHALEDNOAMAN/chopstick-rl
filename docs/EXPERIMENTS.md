# Experiments and comparison methodology

Implemented in Phases 6-7: the CLI, configs, logging, checkpoints, PID baseline,
metrics and plotting functions all exist and are exercised with the local mock.
**No real Unity results exist yet and none are claimed here.** Run multi-seed
experiments against Unity before using these plots for comparisons.

## Common training interface

Target command-line contract (one entry point for all seven algorithms):

```bash
python -m chopstick_rl.training.train \
  --algorithm ppo \
  --config configs/ppo.yaml \
  --seed 1 \
  --output-dir ../../experiments/results/ppo_seed1
```

Supported flags: `--algorithm`, `--config`, `--seed`, `--episodes`,
`--max-steps`, `--checkpoint-every`, `--resume`, `--eval`, `--eval-deterministic`,
`--device`, `--log-dir`. Hyperparameters live in YAML, never hardcoded in the
algorithm modules.

## Configuration layering

`configs/base.yaml` holds shared environment, physics, logging and seeding
settings. Each algorithm config overrides only what it needs and is recorded
with the run. A run directory must contain:

```
experiments/results/<algorithm>_seed<N>/
├── config.yaml              # fully resolved configuration
├── run_metadata.json        # versions, seed, hardware, start time, config hash
├── checkpoints/
├── tensorboard/
├── episodes.csv
└── summary.json
```

## Metrics

| Metric | Source | Purpose |
|---|---|---|
| Catch success rate | `info["catch_success"]` | Primary task performance |
| Average episode return | env reward | Overall learning |
| Sample efficiency | step counters | Learning speed |
| Training time | wall clock | Computational cost |
| Fuel consumption | `info["fuel_used"]` | Control efficiency |
| Position error | `info["position_error"]` | Alignment accuracy |
| Catch relative velocity | `info["relative_velocity"]` | Safety |
| Generalization score | held-out seeds/wind | Robustness |

## Sample accounting (mandatory)

Three counters are logged separately and never merged:

| Counter | Increment when |
|---|---|
| `real_env_steps` | A command is sent to Unity and a response is received |
| `model_sim_steps` | PETS imagined a transition inside its learned model |
| `search_sim_steps` | AlphaZero MCTS simulated a transition; GRPO group rollouts are additionally tagged |

Sample-efficiency figures must state which counter they use. A PETS result with
10k real steps and 10M model steps is *not* directly comparable to PPO at 10k
real steps; both curves are plotted with real steps on the x-axis and compute
cost shown separately.

## Plots and reports

Generated with Matplotlib/Pandas and logged to TensorBoard:

1. Reward vs. training steps (x = `real_env_steps`).
2. Success rate vs. training steps, with confidence bands over seeds.
3. Fuel consumption comparison at equal success level.
4. Catch accuracy: position error and relative velocity distributions.
5. Convergence: steps to reach a target success threshold.
6. Generalization: performance on unseen wind/initial-altitude settings.

Every figure includes all random seeds and the PID baseline. No figure may show
only the best run.

## Baselines

- **PID controller** (non-RL): tuned on the same environment, same seed set.
  It is a reference for control performance and sample cost, not an RL algorithm.
- Optionally, a random-policy reference to detect a trivially solvable setup.

## Statistical protocol

- At least 3 seeds per algorithm for comparisons; 5 preferred for final results.
- Report mean ± standard deviation (or min/max bands) across seeds.
- Identical seed sets across algorithms, identical initial-state distribution.
- Hold out a fixed set of evaluation seeds never used during training.
- Report hardware (CPU/GPU model) and wall-clock duration for every run.

## Evaluation mode

`--eval` loads a checkpoint, runs deterministic actions where applicable
(greedy DQN, zero-noise Gaussian policies, no root Dirichlet noise in MCTS),
and writes an evaluation summary to `summary.json`. Training and evaluation
settings are never mixed in the same metric table.

## Validity checks before publishing a comparison

1. Unity bridge integration tests pass.
2. Seeded resets reproduce initial observations.
3. Reward components sum to the returned reward.
4. Catches satisfy every `CatchValidator` condition.
5. Step counters are consistent with the logged number of `step()` calls.
6. All algorithms were trained on the same environment version.
