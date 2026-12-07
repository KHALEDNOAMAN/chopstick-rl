"""Build the Super Heavy-inspired booster.

Run with:
    blender --background --python blender/rocket/build_rocket.py

Produces:
    blender/rocket/super_heavy.blend          (editable source)
    unity/Chopstick/Assets/Models/Rocket/SuperHeavy.fbx

Geometry is parametric in metres. Moving parts (grid fins, catch pins) are
separate named objects so Unity can animate/attach to them individually.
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
    empty,
    export_fbx,
    lathe,
    material,
    rotate_xy,
    save_blend,
)

BODY_RADIUS = 4.5
BODY_HEIGHT = 60.0
INTERSTAGE_TOP = 68.0
CATCH_PIN_HEIGHT = 66.0
GRID_FIN_BASE = 58.5
GRID_FIN_TOP = 63.5


def rotated_box(name: str, size, local_center, angle, mat, pivot=None):
    """Place a box at a (radial, tangential) offset, optionally under a pivot."""
    x, y = rotate_xy((local_center[0], local_center[1]), angle)
    location = (x, y, local_center[2])
    if pivot is not None:
        location = (
            x - pivot.location.x,
            y - pivot.location.y,
            local_center[2] - pivot.location.z,
        )
    return box(name, size, location, mat, (0.0, 0.0, angle), parent=pivot)


def build_body(steel, steel_dark, tile) -> None:
    """Barrel, interstage, ring seams, stringers and engine skirt."""
    cylinder("Rocket_Barrel", BODY_RADIUS, BODY_HEIGHT, (0, 0, BODY_HEIGHT / 2), steel, 64)
    cylinder(
        "Rocket_Interstage",
        BODY_RADIUS,
        INTERSTAGE_TOP - BODY_HEIGHT,
        (0, 0, (BODY_HEIGHT + INTERSTAGE_TOP) / 2),
        steel_dark,
        64,
    )
    cylinder("Rocket_TopCap", 4.35, 1.0, (0, 0, INTERSTAGE_TOP + 0.5), steel, 64)

    for index in range(20):
        height = 2.8 + index * 3.2
        if height > INTERSTAGE_TOP - 1.0:
            break
        cylinder(
            f"Rocket_Ring_{index:02d}",
            BODY_RADIUS + 0.035,
            0.09,
            (0, 0, height),
            steel,
            64,
        )

    for index in range(24):
        angle = 2.0 * math.pi * index / 24
        x, y = rotate_xy((BODY_RADIUS + 0.04, 0.0), angle)
        box(
            f"Rocket_Stringer_{index:02d}",
            (0.10, 0.18, 66.0),
            (x, y, 33.0),
            steel,
            (0.0, 0.0, angle),
        )

    cylinder("Rocket_EngineSkirt", BODY_RADIUS + 0.02, 2.6, (0, 0, 1.3), steel_dark, 64)
    cylinder("Rocket_EnginePlate", BODY_RADIUS - 0.2, 0.25, (0, 0, 0.02), tile, 64)


def build_grid_fins(steel, steel_dark) -> None:
    """Four lattice grid fins with individual hinge pivots for animation."""
    for fin_index in range(4):
        angle = fin_index * math.pi / 2.0
        prefix = f"Rocket_GridFin_{fin_index}"
        radial_mid = 6.5
        height_mid = (GRID_FIN_BASE + GRID_FIN_TOP) / 2.0
        hinge_x, hinge_y = rotate_xy((4.7, 0.0), angle)
        pivot = empty(
            f"{prefix}_Pivot",
            (hinge_x, hinge_y, GRID_FIN_BASE + 0.5),
        )

        for side in (-1, 1):
            rotated_box(
                f"{prefix}_RailOuter_{side}",
                (4.0, 0.22, 0.24),
                (radial_mid, side * 2.0, GRID_FIN_BASE),
                angle,
                steel,
                pivot,
            )
            rotated_box(
                f"{prefix}_RailTop_{side}",
                (4.0, 0.22, 0.24),
                (radial_mid, side * 2.0, GRID_FIN_TOP),
                angle,
                steel,
                pivot,
            )
            rotated_box(
                f"{prefix}_RailVertical_{side}",
                (0.24, 0.22, 5.0),
                (4.5 if side < 0 else 8.5, 0.0, height_mid),
                angle,
                steel,
                pivot,
            )

        for bar in range(4):
            radial = 5.3 + bar * 0.8
            rotated_box(
                f"{prefix}_CellV_{bar}",
                (0.08, 0.16, 5.0),
                (radial, 0.0, height_mid),
                angle,
                steel_dark,
                pivot,
            )
        for bar in range(4):
            height = 59.5 + bar * 1.0
            rotated_box(
                f"{prefix}_CellH_{bar}",
                (4.0, 0.16, 0.08),
                (radial_mid, 0.0, height),
                angle,
                steel_dark,
                pivot,
            )

        cylinder(
            f"{prefix}_Hinge",
            0.32,
            0.9,
            (0.0, 0.0, 0.0),
            steel_dark,
            16,
            (math.pi / 2.0, 0.0, angle),
            parent=pivot,
        )


def build_catch_hardpoints(steel, steel_dark) -> None:
    """Two radial catch pins on opposite sides, at the validator height."""
    for side, label in ((-1, "NegY"), (1, "PosY")):
        y = side * 5.3
        box(
            f"Rocket_CatchPinMount_{label}",
            (1.4, 1.2, 1.4),
            (0, side * 4.65, CATCH_PIN_HEIGHT),
            steel_dark,
        )
        cylinder(
            f"Rocket_CatchPin_{label}",
            0.36,
            1.9,
            (0, y, CATCH_PIN_HEIGHT),
            steel,
            24,
            (math.pi / 2.0, 0.0, 0.0),
        )
        cylinder(
            f"Rocket_CatchFlange_{label}",
            0.58,
            0.26,
            (0, side * 6.25, CATCH_PIN_HEIGHT),
            steel,
            24,
            (math.pi / 2.0, 0.0, 0.0),
        )


def build_rcs(steel_dark) -> None:
    """Eight reaction-control thruster pods near the top of the booster."""
    for index in range(8):
        angle = 2.0 * math.pi * index / 8
        x, y = rotate_xy((4.65, 0.0), angle)
        cylinder(
            f"Rocket_RCS_{index:02d}",
            0.16,
            0.55,
            (x, y, 69.0),
            steel_dark,
            12,
            (0.0, math.pi / 2.0, angle),
        )


def build_engines(engine_metal, steel_dark) -> None:
    """33 individually modelled bell nozzles: 3 centre + 10 + 20 rings."""
    positions = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    for radius, count, offset in ((1.65, 10, 0.0), (3.25, 20, math.pi / 10)):
        for index in range(count):
            angle = 2.0 * math.pi * index / count + offset
            positions.append((radius * math.cos(angle), radius * math.sin(angle)))

    profile = [
        (0.28, 0.0),
        (0.30, -0.18),
        (0.37, -0.55),
        (0.51, -1.15),
        (0.67, -1.80),
    ]
    for index, (x, y) in enumerate(positions):
        lathe(
            f"Rocket_Engine_{index:02d}",
            profile,
            engine_metal,
            (x, y, 0.10),
            segments=20,
        )
        cylinder(
            f"Rocket_GimbalRing_{index:02d}",
            0.40,
            0.20,
            (x, y, 0.20),
            steel_dark,
            12,
        )
    print(f"[rocket] engine count: {len(positions)}")


def main() -> None:
    """Build, save and export the booster."""
    clear_scene()
    steel = material("M_SteelStainless", (0.62, 0.66, 0.70), 0.95, 0.32)
    steel_dark = material("M_SteelDark", (0.26, 0.28, 0.31), 0.90, 0.45)
    engine_metal = material("M_EngineMetal", (0.15, 0.16, 0.17), 0.85, 0.55)
    tile = material("M_HeatShieldTile", (0.06, 0.065, 0.07), 0.10, 0.85)

    build_body(steel, steel_dark, tile)
    build_grid_fins(steel, steel_dark)
    build_catch_hardpoints(steel, steel_dark)
    build_rcs(steel_dark)
    build_engines(engine_metal, steel_dark)

    source = Path(__file__).parent / "super_heavy.blend"
    destination = UNITY_MODELS / "Rocket" / "SuperHeavy.fbx"
    save_blend(source)
    export_fbx(destination)
    print(f"[rocket] source: {source}")
    print(f"[rocket] export: {destination}")
    print(f"[rocket] objects: {len(bpy.data.objects)}")


if __name__ == "__main__":
    main()
