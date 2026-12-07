"""Tests for the Phase 3 reference dynamics (equations shared with C#)."""

from __future__ import annotations

import numpy as np
from chopstick_rl.utilities.reference_dynamics import (
    Control,
    PhysicsConfig,
    RocketState,
    atmospheric_density,
    fuel_flow,
    quat_multiply,
    rotate_vector,
    simulate,
    step,
    thrust_direction,
    wind_at,
)


def no_drag_config() -> PhysicsConfig:
    """Config that isolates gravity and thrust for analytic checks."""
    return PhysicsConfig(drag_coefficient_area=0.0, sea_level_density=0.0)


def test_free_fall_matches_gravity() -> None:
    """With no thrust or drag, position follows gravity within integrator error."""
    config = no_drag_config()
    state = simulate(RocketState(), Control(), config, dt=0.01, steps=100)
    analytic = -0.5 * 9.81 * 1.0**2
    assert abs(state.position[1] - analytic) < 0.06
    assert abs(state.velocity[1] + 9.81) < 1e-9


def test_hover_throttle_holds_altitude() -> None:
    """Throttle equal to weight/thrust holds altitude approximately."""
    config = no_drag_config()
    hover = (config.dry_mass + config.propellant_mass) * -config.gravity[1] / config.max_thrust
    initial = RocketState(position=np.array([0.0, 100.0, 0.0]))
    state = simulate(initial, Control(throttle=hover), config, dt=0.01, steps=100)
    assert abs(state.position[1] - 100.0) < 0.1


def test_fuel_flow_matches_isp_equation() -> None:
    """Propellant consumption follows thrust / (Isp * g0)."""
    config = PhysicsConfig()
    expected = config.max_thrust / (config.specific_impulse * config.standard_gravity)
    assert np.isclose(fuel_flow(config.max_thrust, config), expected)
    state = step(RocketState(), Control(throttle=1.0), config, dt=1.0)
    assert np.isclose(config.propellant_mass - state.fuel, expected)


def test_drag_opposes_velocity() -> None:
    """Quadratic drag reduces speed and points opposite the airflow."""
    config = PhysicsConfig()
    state = RocketState(velocity=np.array([10.0, 0.0, 0.0]))
    next_state = step(state, Control(), config, dt=0.01)
    assert next_state.velocity[0] < 10.0
    assert atmospheric_density(0.0, config) > atmospheric_density(8500.0, config)


def test_thrust_direction_and_gimbal_signs() -> None:
    """Zero gimbal points down; positive gimbal tilts toward +X and +Z."""
    assert np.allclose(thrust_direction(0.0, 0.0), [0.0, 1.0, 0.0])
    assert thrust_direction(7.0, 0.0)[0] > 0.0
    assert thrust_direction(0.0, 7.0)[2] > 0.0
    assert np.allclose(thrust_direction(200.0, 0.0), thrust_direction(90.0, 0.0))


def test_rcs_axes_follow_body_convention() -> None:
    """Pitch acts about X, yaw about Z and roll about the long axis Y."""
    config = PhysicsConfig(drag_coefficient_area=0.0, sea_level_density=0.0)
    pitch = step(RocketState(), Control(rcs_pitch=1.0), config, dt=0.1)
    yaw = step(RocketState(), Control(rcs_yaw=1.0), config, dt=0.1)
    roll = step(RocketState(), Control(rcs_roll=1.0), config, dt=0.1)
    assert pitch.angular_velocity[0] > 0.0
    assert np.allclose(pitch.angular_velocity[1:], 0.0)
    assert yaw.angular_velocity[2] > 0.0
    assert np.allclose(yaw.angular_velocity[:2], 0.0)
    assert roll.angular_velocity[1] > 0.0
    assert np.allclose([roll.angular_velocity[0], roll.angular_velocity[2]], 0.0)


def test_grid_fins_produce_pitch_and_yaw_torque() -> None:
    """Fin deflections create X/Z torque scaled by dynamic pressure."""
    config = PhysicsConfig()
    state = RocketState(velocity=np.array([50.0, 0.0, 0.0]))
    pitch = step(state, Control(fin_pitch=1.0), config, dt=0.01)
    yaw = step(state, Control(fin_yaw=1.0), config, dt=0.01)
    assert pitch.angular_velocity[0] > 0.0
    assert np.allclose([pitch.angular_velocity[1], pitch.angular_velocity[2]], 0.0)
    assert yaw.angular_velocity[2] > 0.0
    assert np.allclose([yaw.angular_velocity[0], yaw.angular_velocity[1]], 0.0)
    still = step(RocketState(), Control(fin_pitch=1.0), config, dt=0.01)
    assert np.allclose(still.angular_velocity, 0.0)


def test_grid_fins_add_drag() -> None:
    """A deflected grid fin increases the deceleration at the same state."""
    config = PhysicsConfig()
    state = RocketState(velocity=np.array([80.0, 0.0, 0.0]))
    neutral = step(state, Control(), config, dt=0.01)
    deflected = step(state, Control(fin_pitch=1.0, fin_yaw=1.0), config, dt=0.01)
    assert deflected.velocity[0] < neutral.velocity[0] < 80.0


def test_quaternion_rotation_and_wind_determinism() -> None:
    """Quaternion helpers rotate correctly and wind is reproducible by seed."""
    half = np.sqrt(0.5)
    rotation = np.array([0.0, 0.0, half, half])
    assert np.allclose(rotate_vector(rotation, np.array([1.0, 0.0, 0.0])), [0.0, 1.0, 0.0])
    assert np.allclose(quat_multiply(rotation, rotation), np.array([0.0, 0.0, 1.0, 0.0]))
    config = PhysicsConfig()
    assert np.allclose(wind_at(3.0, config, 42), wind_at(3.0, config, 42))
