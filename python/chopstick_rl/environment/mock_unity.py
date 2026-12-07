"""Local stand-in for Unity used by tests and algorithm smoke runs.

It uses the reference dynamics and catch rules from utilities/, so integration
tests can exercise the real bridge and Gymnasium wrapper without the Editor.
It is NOT a replacement for the Unity simulation in reported results.
"""

from __future__ import annotations

import json
import socket
import threading
from typing import Any

import numpy as np

from chopstick_rl.environment.unity_bridge import ACTION_SIZE
from chopstick_rl.utilities.reference_catch import (
    CatchCriteria,
    CatchMeasurement,
    evaluate_catch,
)
from chopstick_rl.utilities.reference_dynamics import (
    Control,
    PhysicsConfig,
    RocketState,
)
from chopstick_rl.utilities.reference_dynamics import (
    step as dynamics_step,
)

DT = 0.01
TARGET = np.array([18.0, 74.0, 0.0])


def _observation(
    state: RocketState, arms_closed: bool, control: Control | None = None
) -> list[float]:
    """Build the same 36-float vector as ObservationBuilder.cs."""
    position = state.position / 100.0
    velocity = state.velocity / 100.0
    angular = state.angular_velocity / 5.0
    relative = (state.position - TARGET) / 100.0
    # Matches CatchValidator.GetArmState(): the positive arm angle is +1 when
    # open and the negative arm angle is -1 when open.
    arms = [0.0, 0.0, 1.0, 1.0] if arms_closed else [1.0, -1.0, 0.0, 0.0]
    control = control or Control()
    density = 1.225 * float(np.exp(-max(0.0, state.position[1]) / 8500.0))
    dynamic_pressure = 0.5 * density * float(np.dot(state.velocity, state.velocity))
    return [float(value) for value in [
        *position,
        *velocity,
        *state.quaternion,
        *angular,
        state.fuel / 350_000.0,
        *(TARGET / 100.0),
        *relative,
        *velocity,
        0.0, 0.0, 0.0, 1.0,
        *arms[:3],
        0.0, 0.0, 0.0,
        control.fin_pitch,
        control.fin_yaw,
        dynamic_pressure / 10000.0,
    ]]


class MockUnityBridge:
    """In-process implementation of the bridge request/response contract."""

    def __init__(self, seed: int = 42, max_steps: int = 2000) -> None:
        self.physics = PhysicsConfig()
        self.criteria = CatchCriteria()
        self.max_steps = max_steps
        self.episode_id = -1
        self.step_index = 0
        self.steps = 0
        self.previous_distance = 0.0
        self.previous_fuel = 0.0
        self.terminal_applied = False
        self.episode_reward = 0.0
        self.terminal_reward = 0.0
        self.state = RocketState(position=np.array([18.0, 500.0, 0.0]))
        self._apply_reset(seed)  # brings episode_id to 0 before the first request

    def reset(self, seed: int) -> dict[str, Any]:
        """Start a deterministic episode."""
        return self.exchange(reset=True, seed=seed, action=[0.0] * ACTION_SIZE)

    def _apply_reset(self, seed: int) -> None:
        self.episode_id += 1
        self.step_index = 0
        self.steps = 0
        self.terminal_applied = False
        self.episode_reward = 0.0
        self.terminal_reward = 0.0
        rng = np.random.default_rng(seed)
        self.state = RocketState(
            position=np.array([18.0, 500.0, 0.0]) + rng.normal(0, 0.1, 3)
        )
        self.previous_distance = float(np.linalg.norm(self.state.position - TARGET))
        self.previous_fuel = self.state.fuel

    def step(self, action: list[float]) -> dict[str, Any]:
        """Advance the mock dynamics by one step."""
        return self.exchange(reset=False, seed=0, action=action)

    def exchange(
        self, *, reset: bool, seed: int, action: list[float]
    ) -> dict[str, Any]:
        """Same signature as UnityBridge.exchange."""
        control = Control()
        if reset:
            self._apply_reset(seed)
            pin = self.state.position + np.array([0.0, 66.0, 0.0])
            return {
                "episode_id": self.episode_id,
                "step_index": 0,
                "observation": _observation(self.state, False, control),
                "reward": 0.0,
                "terminated": False,
                "truncated": False,
                "info": {
                    "observation_version": 2,
                    "catch_success": False,
                    "position_error": float(np.linalg.norm(pin - TARGET)),
                    "relative_velocity": float(np.linalg.norm(self.state.velocity)),
                    "orientation_error": 0.0,
                    "fuel_used": 0.0,
                    "termination_reason": "",
                    "reward_progress": 0.0,
                    "reward_alignment": 0.0,
                    "reward_orientation": 0.0,
                    "reward_velocity": 0.0,
                    "reward_angular": 0.0,
                    "reward_fuel": 0.0,
                    "reward_time": 0.0,
                    "reward_terminal": 0.0,
                    "episode_reward": 0.0,
                },
            }

        control = Control(*[float(value) for value in action])
        self.state = dynamics_step(self.state, control, self.physics, DT, self.steps * DT)
        self.steps += 1
        self.step_index += 1

        pin = self.state.position + np.array([0.0, 66.0, 0.0])
        distance = float(np.linalg.norm(pin - TARGET))
        horizontal = float(np.linalg.norm(pin[:2] - TARGET[:2]))
        tilt = float(np.degrees(np.arccos(np.clip(self.state.quaternion[3], -1.0, 1.0))) * 2.0)
        arms_closed = distance < 12.0
        measurement = CatchMeasurement(
            tip_distance=distance,
            vertical_error=abs(float(pin[1] - TARGET[1])),
            horizontal_error=horizontal,
            tilt_degrees=tilt,
            relative_velocity=float(np.linalg.norm(self.state.velocity)),
            angular_velocity_degrees=float(
                np.degrees(np.linalg.norm(self.state.angular_velocity))
            ),
            both_arms_engaged=arms_closed,
            unsafe_contact=False,
            dwell_seconds=0.2 if arms_closed else 0.0,
        )
        caught, reason = evaluate_catch(measurement, self.criteria)

        fuel_delta = max(0.0, self.previous_fuel - self.state.fuel)
        progress = 10.0 * (self.previous_distance - distance) / 100.0
        horizontal = -2.0 * float(np.linalg.norm(self.state.position[0::2] - TARGET[0::2])) / 100.0
        orientation = -2.0 * (1.0 - float(np.cos(np.deg2rad(tilt))))
        velocity_reward = -1.0 * float(np.linalg.norm(self.state.velocity)) / 100.0
        angular_reward = -0.5 * float(np.linalg.norm(self.state.angular_velocity)) / 5.0
        fuel_reward = -0.0001 * fuel_delta
        time_penalty = -0.01
        step_reward = (
            progress
            + horizontal
            + orientation
            + velocity_reward
            + angular_reward
            + fuel_reward
            + time_penalty
        )
        self.previous_distance = distance
        self.previous_fuel = self.state.fuel

        crashed = bool(self.state.position[1] < 0.0)
        terminated = caught or crashed
        truncated = self.steps >= self.max_steps
        self.terminal_reward = 0.0
        if (terminated or truncated) and not self.terminal_applied:
            self.terminal_reward = 1000.0 if caught else -200.0 if crashed else -50.0
            step_reward += self.terminal_reward
            reason = "catch_validated" if caught else "crash" if crashed else "timeout"
            self.terminal_applied = True
        elif caught:
            reason = "catch_validated"
        self.episode_reward += step_reward

        return {
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "observation": _observation(self.state, arms_closed, control),
            "reward": float(step_reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "info": {
                "observation_version": 2,
                "catch_success": bool(caught),
                "position_error": distance,
                "relative_velocity": measurement.relative_velocity,
                "orientation_error": tilt,
                "fuel_used": 350_000.0 - self.state.fuel,
                "termination_reason": reason if terminated or truncated else "",
                "reward_progress": float(progress),
                "reward_alignment": float(horizontal),
                "reward_orientation": float(orientation),
                "reward_velocity": float(velocity_reward),
                "reward_angular": float(angular_reward),
                "reward_fuel": float(fuel_reward),
                "reward_time": float(time_penalty),
                "reward_terminal": float(self.terminal_reward),
                "episode_reward": float(self.episode_reward),
            },
        }


class MockUnityServer:
    """UDP server that speaks the bridge protocol using MockUnityBridge."""

    def __init__(self, port: int, bridge: MockUnityBridge | None = None) -> None:
        self.port = port
        self.bridge = bridge or MockUnityBridge()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.settimeout(0.2)
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        """Begin serving requests."""
        self.running.set()
        self.thread.start()

    def _serve(self) -> None:
        while self.running.is_set():
            try:
                raw, address = self.socket.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                request = json.loads(raw.decode("utf-8"))
                response = self.bridge.exchange(
                    reset=bool(request["reset"]),
                    seed=int(request["seed"]),
                    action=[float(value) for value in request["action"]],
                )
            except (KeyError, ValueError, TypeError) as exc:
                response = {"error": str(exc)}
            self.socket.sendto(
                json.dumps(response, separators=(",", ":")).encode("utf-8"), address
            )

    def stop(self) -> None:
        """Stop serving and close the socket."""
        self.running.clear()
        self.socket.close()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def free_port() -> int:
    """Ask the OS for an available UDP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])
