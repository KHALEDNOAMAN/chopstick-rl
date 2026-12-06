#!/usr/bin/env python3
"""Check that a Python machine can reach a running Unity bridge.

Usage:
    python/.venv/Scripts/python.exe scripts/check_bridge.py \
        --host 192.168.1.25 --port 55001

With no --host, values from python/configs/base.yaml are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from chopstick_rl.environment.unity_bridge import BridgeConfig, BridgeTimeoutError, UnityBridge

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Send one reset request and report the response."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "python" / "configs" / "base.yaml").read_text(encoding="utf-8"))
    environment = config.get("environment", {})
    host = args.host or environment.get("unity_host", "127.0.0.1")
    port = args.port or int(environment.get("unity_port", 55001))

    try:
        with UnityBridge(BridgeConfig(host=host, port=port, timeout_seconds=args.timeout)) as bridge:
            response = bridge.reset(seed=args.seed)
    except BridgeTimeoutError as exc:
        print(f"FAILED: {exc}")
        print("Check: Unity is in Play Mode, Training.unity is open, and UDP 55001 is allowed.")
        return 1

    print(f"OK: {host}:{port} responded")
    print(f"  episode_id={response['episode_id']} step_index={response['step_index']}")
    print(f"  observation_length={len(response['observation'])} reward={response['reward']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
