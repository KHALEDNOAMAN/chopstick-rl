# Physics model: assumptions and equations

This document specifies the **intended** physics model. None of it is implemented
yet (Phase 3). It is written down before implementation so that the C# code and
the RL reward can be checked against an explicit contract.

> **Scope statement.** This is an *approximation inspired by* a Super Heavy-class
> booster. It is not a reproduction of SpaceX's proprietary flight model, and no
> claim of physical fidelity beyond the stated assumptions is made.

## Coordinate frame

- Unity world: right-handed, `+Y` up. Tower base at origin.
- Booster local axis: thrust along local `+Y`; engine nozzle one metre below the
  origin; catch hardpoints near the top.
- State: position $\mathbf{p}$, velocity $\mathbf{v}$, orientation quaternion $q$,
  angular velocity $\boldsymbol{\omega}$, propellant mass $m_p$.

## Translational dynamics

Total mass $m = m_{\text{dry}} + m_p$. Forces:

$$
m\dot{\mathbf{v}} = \mathbf{T} + \mathbf{D} + m\mathbf{g} + \mathbf{W}
$$

- Gravity: $\mathbf{g} = (0, g, 0)$ with configurable $g$ (default $-9.81\ \mathrm{m/s^2}$).
- Thrust: $\mathbf{T} = \tau\,T_{\max}\,R(q)\,\mathbf{e}_{\text{gimbal}}$, where
  $\tau \in [0,1]$, $T_{\max}$ is configurable, and $\mathbf{e}_{\text{gimbal}}$
  is the thrust direction after gimbal rotation in the body frame.
- Drag: $\mathbf{D} = -\tfrac12 \rho(h)\,C_d A\,\lVert\mathbf{v}_{\text{rel}}\rVert\,\mathbf{v}_{\text{rel}}$,
  with $\mathbf{v}_{\text{rel}} = \mathbf{v} - \mathbf{v}_{\text{wind}}$.
- Wind: $\mathbf{v}_{\text{wind}}$ is a configurable steady component plus
  bounded random gusts (seedable). It affects drag, not attitude directly.

Atmospheric density approximation (simple exponential, not a standard atmosphere):

$$
\rho(h) = \rho_0 \exp(-h / H), \qquad H \approx 8500\ \mathrm{m}
$$

## Rotational dynamics

$$
\mathbf{I}\dot{\boldsymbol{\omega}} =
\boldsymbol{\tau}_{\text{gimbal}} + \boldsymbol{\tau}_{\text{RCS}}
- \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega})
$$

- $\boldsymbol{\tau}_{\text{gimbal}} = \mathbf{r}_{\text{engine}} \times \mathbf{T}$:
  thrust offset from the centre of mass produces pitch/yaw torque.
- $\boldsymbol{\tau}_{\text{RCS}}$: three independent torques from pitch, yaw and
  roll control inputs in $[-1,1]$, each limited by a configurable maximum.
- $\mathbf{I}$ is a configurable diagonal inertia tensor; fuel consumption may
  update it (documented if enabled).

The gyroscopic term $-\boldsymbol{\omega}\times(\mathbf{I}\boldsymbol{\omega})$
is included; Unity PhysX handles the integration, so this equation documents
 intent rather than being hand-integrated in C#.

## Engine model

| Parameter | Symbol | Default (to be tuned) |
|---|---|---|
| Max thrust | $T_{\max}$ | $\approx 2\times$ weight at full propellant |
| Throttle range | $\tau$ | $[0,1]$ |
| Throttle slew rate | $\dot\tau_{\max}$ | configurable |
| Ignition delay | $t_{\text{ign}}$ | configurable, >0 |
| Shutdown delay | $t_{\text{off}}$ | configurable |
| Gimbal range | $\delta_x,\delta_z$ | $\pm$ configurable degrees |
| Gimbal slew rate | $\dot\delta_{\max}$ | configurable |
| Specific impulse | $I_{sp}$ | configurable, altitude-corrected if enabled |

Fuel flow:

$$
\dot m_p = -\frac{\tau\,T_{\max}}{I_{sp} g_0}, \qquad g_0 = 9.80665\ \mathrm{m/s^2}
$$

The engine cannot thrust with $m_p = 0$. Throttle and gimbal commands are
rate-limited so that a policy cannot issue physically impossible instant jumps.

## Control interface (documented here, implemented in Phase 3/5)

Six continuous actions:

| Index | Action | Range |
|---|---|---|
| 0 | throttle | $[0,1]$ |
| 1 | gimbal X | $[-1,1]$ |
| 2 | gimbal Z | $[-1,1]$ |
| 3 | RCS pitch | $[-1,1]$ |
| 4 | RCS yaw | $[-1,1]$ |
| 5 | RCS roll | $[-1,1]$ |

Manual keyboard control uses the same interface, so a human can verify the
simulation and perform a catch before any RL agent exists.

## Deliberate simplifications

- No aerothermal heating, structural bending, slosh, or engine-out dynamics.
- No real gas dynamics; drag uses a quadratic model with constant $C_dA$.
- Wind is spatially uniform over the vehicle.
- The booster is a single rigid body; catch hardpoints are collision points,
  not a flexible mechanism.
- Fuel mass is a scalar; no centre-of-mass shift beyond any explicitly enabled
  inertia update.
- Physics runs at a fixed timestep to keep episode semantics deterministic.

Every simplification added or removed during implementation must be recorded
here in the same table.

## Phase 3 implementation mapping

| C# file | Responsibility |
|---|---|
| `Scripts/Physics/RocketPhysicsConfig.cs` | ScriptableObject holding every parameter above; editor-menu created at `Assets/Configs/RocketPhysicsConfig.asset` |
| `Scripts/Physics/RocketPhysics.cs` | FixedUpdate integration of gravity, quadratic drag, thrust, gimbal torque, RCS torque, fuel burn and mass update |
| `Scripts/Control/RocketControl.cs` | Six-channel command struct, shared with the future RL bridge |
| `Scripts/Control/IControlSource.cs` | Interface implemented by manual control and later by the bridge |
| `Scripts/Control/ManualKeyboardController.cs` | Keyboard mapping onto the same six channels |
| `Scripts/Environment/WindEnvironment.cs` | Seedable Perlin gusts on top of a steady wind |
| `Scripts/Environment/ChopstickSimulation.cs` | Attaches Rigidbody/collider/physics to the imported rocket, owns wind and routes commands |
| `Scripts/Editor/ChopstickPhysicsSetup.cs` | Creates the config asset and adds the simulation to an open scene |

Thrust direction in body coordinates is
$(\sin\delta_x,\ \cos\delta_x\cos\delta_z,\ \sin\delta_z)$ with gimbal angles in
degrees. Positive gimbal X tilts thrust toward body +X, positive Z toward +Z.
Thrust is applied with `AddForceAtPosition` one metre below the rocket origin,
so gimbal X produces roll torque about -Z and gimbal Z produces pitch torque
about -X; RCS torque is added directly in body axes (pitch about X, yaw about Y,
roll about Z). Variable gravity is applied manually (`useGravity = false`) so the
config value is authoritative. The fixed timestep is 0.01 s (100 Hz).

Python verification uses `chopstick_rl/utilities/reference_dynamics.py`, which
mirrors these equations with instantaneous actuation and explicit Euler. It is a
**test reference only**; Unity remains the authoritative simulation.

Manual keys: W/S throttle, A/D gimbal X, Q/E gimbal Z, I/K RCS pitch,
J/L RCS yaw, U/O RCS roll.

## Validation plan (Phase 3/4)

1. Free-fall test: position matches $\tfrac12 g t^2$ within tolerance.
2. Hover test: throttle commanded to balance weight holds altitude within tolerance.
3. Gimbal test: a positive gimbal X produces the documented pitch direction.
4. Fuel test: propellant decreases at the predicted rate and thrust cuts off at empty.
5. Wind test: a fixed wind produces a repeatable drift for a given seed.
6. Manual catch: a human can complete a successful catch using keyboard control.

Tests 1-5 are automated C#/Python checks; test 6 is a manual acceptance test.

**Status:** the Python reference tests for free fall, hover, fuel flow, drag,
gimbal signs and quaternion rotation are implemented and passing. The C# project
compiles cleanly in Unity 6000.3.29f1, both scenes build, and a live play-mode
smoke test confirms gravity descent, stable fuel accounting and the UDP bridge
reset/step contract. Tests 1-6 have not yet been run as a formal Unity test
suite, so no Unity-trained results are claimed.
