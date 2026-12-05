"""Tests proving a catch cannot be declared from tower contact alone."""

from __future__ import annotations

from chopstick_rl.utilities.reference_catch import CatchCriteria, CatchMeasurement, evaluate_catch


def valid_measurement() -> CatchMeasurement:
    """A measurement that satisfies every criterion."""
    return CatchMeasurement(
        tip_distance=0.4,
        vertical_error=0.2,
        horizontal_error=0.3,
        tilt_degrees=2.0,
        relative_velocity=1.5,
        angular_velocity_degrees=4.0,
        both_arms_engaged=True,
        unsafe_contact=False,
        dwell_seconds=0.2,
    )


def test_valid_catch_succeeds() -> None:
    """All conditions satisfied means success."""
    success, reason = evaluate_catch(valid_measurement(), CatchCriteria())
    assert success and reason == "catch_validated"


def test_tower_contact_is_not_a_catch() -> None:
    """Unsafe contact and poor alignment never count as a catch."""
    measurement = valid_measurement()
    measurement.unsafe_contact = True
    assert evaluate_catch(measurement, CatchCriteria()) == (False, "unsafe_contact")

    measurement.unsafe_contact = False
    measurement.tip_distance = 9.0
    assert evaluate_catch(measurement, CatchCriteria()) == (False, "misaligned")


def test_safety_and_dwell_conditions() -> None:
    """Velocity, spin, arm engagement and dwell are all enforced."""
    for attribute, value, expected in (
        ("relative_velocity", 9.0, "unsafe_velocity"),
        ("angular_velocity_degrees", 30.0, "unsafe_spin"),
        ("both_arms_engaged", False, "arms_not_engaged"),
        ("dwell_seconds", 0.01, "insufficient_dwell"),
        ("tilt_degrees", 20.0, "bad_orientation"),
    ):
        measurement = valid_measurement()
        setattr(measurement, attribute, value)
        assert evaluate_catch(measurement, CatchCriteria()) == (False, expected)
