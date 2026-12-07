"""CHOPSTICK reinforcement learning package.

The public, beginner-facing API lives in :mod:`chopstick`.  This module is the
implementation package used by the reference algorithms, training CLI and
tests.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from chopstick_rl.environment.registration import ENV_ID, register_environments

try:
    __version__ = version("chopstick-rl")
except PackageNotFoundError:  # source checkout without an installed distribution
    __version__ = "0.1.0"

register_environments()

__all__ = ["ENV_ID", "__version__", "register_environments"]
