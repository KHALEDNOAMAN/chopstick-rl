"""Integration tests for the Unity <-> Python bridge.

The bridge is implemented in Phase 5, after the C# environment logic exists.
These tests are explicitly skipped until then rather than replaced by fakes.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="Unity bridge is scheduled for Phase 5; no implementation exists yet")
def test_reset_round_trip() -> None:
    """reset() returns a normalized observation from Unity."""
    raise NotImplementedError


@pytest.mark.skip(reason="Unity bridge is scheduled for Phase 5; no implementation exists yet")
def test_step_action_round_trip() -> None:
    """step(action) returns observation, reward, termination flags and info."""
    raise NotImplementedError
