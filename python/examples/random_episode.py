"""Run one random-policy episode through the public CHOPSTICK API.

From the repository root:

    python/.venv/Scripts/python.exe python/examples/random_episode.py
    python/.venv/Scripts/python.exe python/examples/random_episode.py --unity

The default ``--no-unity`` path uses the in-process reference mock. Pass
``--unity`` only while the Unity Training scene is in Play Mode.
"""

from __future__ import annotations

import argparse

import chopstick


def main() -> int:
    """Run episodes and print the public step diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--unity",
        action="store_true",
        help="use the Unity bridge instead of the in-process mock",
    )
    args = parser.parse_args()

    env = chopstick.make("SuperHeavyCatch-v0", use_unity=args.unity)
    try:
        for episode in range(args.episodes):
            seed = args.seed + episode
            observation, info = env.reset(seed=seed)
            total_reward = 0.0
            steps = 0
            while True:
                action = env.action_space.sample()
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1
                if terminated or truncated:
                    break
            print(
                f"episode={episode} seed={seed} steps={steps} "
                f"reward={total_reward:.3f} "
                f"reason={info.get('termination_reason', '')!r} "
                f"observation_shape={observation.shape}"
            )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
