# Unity project: Chopstick

This directory is the Unity 6 project skeleton for CHOPSTICK.

## Status

The Unity Editor is **not installed** in the environment where Phase 1 was
executed. The skeleton contains the folder layout, a package manifest and a
declared target editor version, but it has not been opened or compiled by Unity.
No scenes, scripts, models or materials exist yet — those are Phase 2-4 work.

## Target editor

- Unity **6000.3.29f1** (Unity 6.3 LTS), declared in `ProjectSettings/ProjectVersion.txt`.
- Install through Unity Hub, then use **Add > Add project from disk** and select
  this directory. Unity will generate the remaining `ProjectSettings` assets and
  `.meta` files on first open.

## Package manifest

`Packages/manifest.json` lists only built-in Unity modules needed for physics,
particle systems and testing. ML-Agents is intentionally not included: the
Python learning stack uses a custom UDP bridge (see `docs/ARCHITECTURE.md`).

## Intended asset layout

```
Assets/
├── Models/{Rocket,Mechazilla,Environment}/   # Blender imports (Phase 2)
├── Materials/  Textures/  Animations/  Particles/
├── Scripts/
│   ├── Physics/       # rigidbody, engine, gimbal, RCS, fuel, wind
│   ├── Control/       # abstract control interface + keyboard controller
│   ├── Environment/   # episode lifecycle, disturbances
│   ├── Catching/      # arms, hardpoints, catch validation
│   └── Communication/ # UDP bridge
└── Scenes/
    ├── Training.unity
    └── Visualization.unity
```

Do not add primitive-only placeholder models and call them finished assets.
Real modelling begins in Phase 2 with Blender source files under `blender/`.
