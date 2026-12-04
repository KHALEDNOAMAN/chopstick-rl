#!/usr/bin/env python3
"""Rebuild every CHOPSTICK asset from source and verify the results.

Usage:
    python/.venv/Scripts/python.exe scripts/build_assets.py [--blender PATH]

Blender is located via --blender, CHOPSTICK_BLENDER, a local chopstick-tools
cache, or PATH. This script reads/writes only inside the repository.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = Path(sys.executable)
BLENDER_SCRIPTS = (
    ROOT / "blender" / "rocket" / "build_rocket.py",
    ROOT / "blender" / "tower" / "build_tower.py",
    ROOT / "blender" / "environment" / "build_environment.py",
)


def run(command: list[str]) -> None:
    """Run a subprocess and fail on non-zero exit."""
    print(f"[build] {' '.join(command)}", flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main() -> int:
    """Generate textures and models, then verify everything."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", help="path to a Blender executable")
    args = parser.parse_args()

    run([str(VENV_PYTHON), str(ROOT / "blender" / "textures" / "generate_textures.py")])

    from verify_assets import find_blender  # type: ignore[import-not-found]

    blender = find_blender(args.blender)
    if blender is None:
        print("[build] Blender not found; pass --blender or set CHOPSTICK_BLENDER")
        return 1

    for script in BLENDER_SCRIPTS:
        run([str(blender), "--background", "--python", str(script)])

    verify = [str(VENV_PYTHON), str(ROOT / "scripts" / "verify_assets.py"), "--blender", str(blender)]
    run(verify)
    print("[build] asset pipeline complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
