#!/usr/bin/env python3
"""Lightweight preflight check for the project's C# files.

This is NOT a compiler. It strips comments and string literals, then checks
balanced braces/parentheses/brackets and reports file sizes. Use it to catch
gross editing mistakes when the Unity Editor is unavailable.

    python/.venv/Scripts/python.exe scripts/check_csharp_syntax.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

PAIRS = (("{", "}"), ("(", ")"), ("[", "]"))


def strip_noise(source: str) -> str:
    """Remove comments and string literals so delimiters can be counted."""
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    source = re.sub(r"//.*", "", source)
    source = re.sub(r'@?"([^"\\]|\\.)*"', '""', source)
    return source


def main() -> int:
    """Check every .cs file under the given path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="unity/Chopstick/Assets/Scripts")
    args = parser.parse_args()

    root = Path(args.path)
    files = sorted(root.rglob("*.cs"))
    if not files:
        print(f"No C# files found under {root}")
        return 1

    failures = 0
    for path in files:
        cleaned = strip_noise(path.read_text(encoding="utf-8"))
        balanced = True
        for opening, closing in PAIRS:
            if cleaned.count(opening) != cleaned.count(closing):
                print(
                    f"UNBALANCED {path}: {opening}={cleaned.count(opening)} "
                    f"{closing}={cleaned.count(closing)}"
                )
                failures += 1
                balanced = False
        if balanced:
            print(f"OK {path} ({len(cleaned.splitlines())} lines)")
    print(f"Checked {len(files)} C# files; {failures} structural problems")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
