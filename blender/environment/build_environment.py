"""Build the launch facility around the tower.

Run with:
    blender --background --python blender/environment/build_environment.py

Produces:
    blender/environment/launch_site.blend
    unity/Chopstick/Assets/Models/Environment/LaunchSite.fbx

The skybox texture is generated separately by blender/textures/generate_textures.py
and is applied in Unity, not baked into this FBX.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy

from common import (
    UNITY_MODELS,
    box,
    clear_scene,
    cylinder,
    export_fbx,
    material,
    save_blend,
)


def build_ground(concrete, dirt) -> None:
    """Large ground plane and the octagonal launch pad slab."""
    box("Env_Ground", (900.0, 900.0, 1.0), (0, 0, -1.5), dirt)
    cylinder("Env_LaunchPad", 46.0, 2.0, (0, 0, 0.0), concrete, 8)

    for index in range(8):
        angle = 2.0 * math.pi * index / 8
        x = 42.0 * math.cos(angle)
        y = 42.0 * math.sin(angle)
        box(
            f"Env_PadBollard_{index:02d}",
            (1.2, 1.2, 2.2),
            (x, y, 2.1),
            concrete,
            (0.0, 0.0, angle),
        )

    # Flame trench cut-out suggestion: dark recessed channel beneath the pad.
    box("Env_FlameTrench", (10.0, 60.0, 1.6), (0, 0, 0.9), dirt)


def build_service_structures(steel, concrete, panel) -> None:
    """Winch building, water tower and propellant piping runs."""
    box("Env_WinchBuilding", (18.0, 12.0, 9.0), (-48.0, 16.0, 4.5), concrete)
    box("Env_WinchRoof", (19.0, 13.0, 0.5), (-48.0, 16.0, 9.25), steel)
    for index in range(6):
        box(
            f"Env_Window_{index:02d}",
            (2.0, 0.15, 1.4),
            (-54.0 + index * 2.6, 10.0, 5.5),
            panel,
        )

    for index in range(4):
        angle = 2.0 * math.pi * index / 4 + math.pi / 4
        x = 33.0 * math.cos(angle)
        y = 33.0 * math.sin(angle)
        cylinder(
            f"Env_WaterTankLeg_{index:02d}",
            0.45,
            16.0,
            (x + 60.0, y + 40.0, 8.0),
            steel,
            10,
        )
    cylinder("Env_WaterTank", 7.0, 9.0, (60.0, 40.0, 20.5), concrete, 24)

    for index in range(5):
        box(
            f"Env_PipeRun_{index:02d}",
            (0.7, 34.0, 0.7),
            (-34.0 + index * 2.2, -30.0, 0.9),
            steel,
        )


def build_catch_target_marker(steel) -> None:
    """Visual reference ring marking the nominal catch centre on the pad."""
    for index in range(24):
        angle = 2.0 * math.pi * index / 24
        x = 18.0 + 4.6 * math.cos(angle)
        y = 4.6 * math.sin(angle)
        box(
            f"Env_TargetMarker_{index:02d}",
            (0.9, 0.25, 0.08),
            (x, y, 1.1),
            steel,
            (0.0, 0.0, angle),
        )


def main() -> None:
    """Build, save and export the launch environment."""
    clear_scene()
    concrete = material("M_Concrete", (0.44, 0.44, 0.42), 0.0, 0.85)
    dirt = material("M_GroundDirt", (0.24, 0.23, 0.20), 0.0, 0.95)
    steel = material("M_FacilitySteel", (0.40, 0.43, 0.46), 0.85, 0.48)
    panel = material("M_DarkPanel", (0.10, 0.12, 0.14), 0.25, 0.40)

    build_ground(concrete, dirt)
    build_service_structures(steel, concrete, panel)
    build_catch_target_marker(steel)

    source = Path(__file__).parent / "launch_site.blend"
    destination = UNITY_MODELS / "Environment" / "LaunchSite.fbx"
    save_blend(source)
    export_fbx(destination)
    print(f"[environment] source: {source}")
    print(f"[environment] export: {destination}")
    print(f"[environment] objects: {len(bpy.data.objects)}")


if __name__ == "__main__":
    main()
