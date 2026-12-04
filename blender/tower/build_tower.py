"""Build the Mechazilla-inspired catch tower and its two articulated arms.

Run with:
    blender --background --python blender/tower/build_tower.py

Produces:
    blender/tower/mechazilla.blend
    unity/Chopstick/Assets/Models/Mechazilla/Mechazilla.fbx

The arms are separate meshes parented to named pivot empties
(ChopstickArm_PosY_Pivot / ChopstickArm_NegY_Pivot) so Unity can rotate them.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy
from mathutils import Vector

from common import (
    UNITY_MODELS,
    beam,
    box,
    clear_scene,
    cylinder,
    empty,
    export_fbx,
    material,
    save_blend,
)

TOWER_HEIGHT = 146.0
COLUMN_OFFSET = 6.0
CATCH_HEIGHT = 74.0
LEVEL_SPACING = 12.0


def build_framework(steel, steel_dark) -> None:
    """Four columns, horizontal rings, X bracing and service decks."""
    for x in (-COLUMN_OFFSET, COLUMN_OFFSET):
        for y in (-COLUMN_OFFSET, COLUMN_OFFSET):
            box(
                f"Tower_Column_{x:+.0f}_{y:+.0f}",
                (1.3, 1.3, TOWER_HEIGHT),
                (x, y, TOWER_HEIGHT / 2),
                steel,
            )

    level = 0.0
    index = 0
    while level < TOWER_HEIGHT:
        for y in (-COLUMN_OFFSET, COLUMN_OFFSET):
            box(
                f"Tower_RingX_{index:02d}_{y:+.0f}",
                (2 * COLUMN_OFFSET, 0.55, 0.55),
                (0, y, level),
                steel,
            )
        for x in (-COLUMN_OFFSET, COLUMN_OFFSET):
            box(
                f"Tower_RingY_{index:02d}_{x:+.0f}",
                (0.55, 2 * COLUMN_OFFSET, 0.55),
                (x, 0, level),
                steel,
            )

        if level + LEVEL_SPACING <= TOWER_HEIGHT:
            for y in (-COLUMN_OFFSET, COLUMN_OFFSET):
                beam(
                    f"Tower_BraceX_{index:02d}_{y:+.0f}_A",
                    (-COLUMN_OFFSET, y, level),
                    (COLUMN_OFFSET, y, level + LEVEL_SPACING),
                    0.20,
                    steel_dark,
                )
                beam(
                    f"Tower_BraceX_{index:02d}_{y:+.0f}_B",
                    (COLUMN_OFFSET, y, level),
                    (-COLUMN_OFFSET, y, level + LEVEL_SPACING),
                    0.20,
                    steel_dark,
                )
            for x in (-COLUMN_OFFSET, COLUMN_OFFSET):
                beam(
                    f"Tower_BraceY_{index:02d}_{x:+.0f}_A",
                    (x, -COLUMN_OFFSET, level),
                    (x, COLUMN_OFFSET, level + LEVEL_SPACING),
                    0.20,
                    steel_dark,
                )
                beam(
                    f"Tower_BraceY_{index:02d}_{x:+.0f}_B",
                    (x, COLUMN_OFFSET, level),
                    (x, -COLUMN_OFFSET, level + LEVEL_SPACING),
                    0.20,
                    steel_dark,
                )
        level += LEVEL_SPACING
        index += 1

    for deck_index, height in enumerate((24.0, 48.0, 72.0, 96.0, 120.0)):
        box(
            f"Tower_Deck_{deck_index:02d}",
            (13.0, 13.0, 0.35),
            (0, 0, height),
            steel_dark,
        )
        for side in (-1, 1):
            box(
                f"Tower_DeckRail_{deck_index:02d}_X{side}",
                (13.0, 0.12, 1.1),
                (0, side * 6.4, height + 0.7),
                steel,
            )
            box(
                f"Tower_DeckRail_{deck_index:02d}_Y{side}",
                (0.12, 13.0, 1.1),
                (side * 6.4, 0, height + 0.7),
                steel,
            )

    box("Tower_Crown", (14.5, 14.5, 2.0), (0, 0, TOWER_HEIGHT + 1.0), steel)


def build_elevator(steel, steel_dark) -> None:
    """External elevator shaft and access ladder."""
    box(
        "Tower_ElevatorShaft",
        (2.8, 2.8, TOWER_HEIGHT),
        (8.2, 0, TOWER_HEIGHT / 2),
        steel_dark,
    )
    for index in range(48):
        box(
            f"Tower_LadderRung_{index:02d}",
            (1.4, 0.10, 0.10),
            (9.7, 0, 2.0 + index * 3.0),
            steel,
        )


def local_beam(name, start, end, radius, mat, pivot, segments=8):
    """Create a strut in a pivot's local coordinate space."""
    a = Vector(start)
    b = Vector(end)
    direction = b - a
    obj = cylinder(
        name,
        radius,
        direction.length,
        tuple((a + b) / 2.0),
        mat,
        segments,
        parent=pivot,
    )
    obj.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    return obj


def build_arm(side: int, steel, steel_dark, pad) -> None:
    """One chopstick arm, pivoting about Z at the tower face."""
    label = "PosY" if side > 0 else "NegY"
    pivot = empty(f"ChopstickArm_{label}_Pivot", (0.0, side * 7.0, CATCH_HEIGHT))
    tip_y = -side * 2.5

    box(
        f"Chopstick_Arm_{label}_MainBeam",
        (18.0, 0.9, 0.85),
        (9.0, tip_y / 2.0, 0.0),
        steel,
        parent=pivot,
    )
    box(
        f"Chopstick_Arm_{label}_UpperSpine",
        (18.0, 0.28, 0.5),
        (9.0, tip_y / 2.0, 0.62),
        steel_dark,
        parent=pivot,
    )
    box(
        f"Chopstick_Arm_{label}_BraceRoot",
        (3.0, 1.5, 1.4),
        (1.5, 0.0, 0.0),
        steel_dark,
        parent=pivot,
    )
    cylinder(
        f"Chopstick_Arm_{label}_PivotPin",
        1.0,
        2.0,
        (0.0, 0.0, 0.0),
        steel_dark,
        24,
        parent=pivot,
    )

    # C-shaped catching horn that wraps the booster's catch pin.
    box(
        f"Chopstick_Arm_{label}_HornBack",
        (0.35, 1.4, 2.0),
        (18.0, tip_y, 0.0),
        steel,
        parent=pivot,
    )
    for vertical in (-1, 1):
        box(
            f"Chopstick_Arm_{label}_HornJaw_{vertical}",
            (1.8, 1.4, 0.28),
            (17.2, tip_y, vertical * 0.9),
            steel,
            parent=pivot,
        )
        box(
            f"Chopstick_Arm_{label}_ContactPad_{vertical}",
            (1.5, 1.2, 0.12),
            (17.2, tip_y, vertical * 0.70),
            pad,
            parent=pivot,
        )

    local_beam(
        f"Chopstick_Arm_{label}_Actuator",
        (1.0, -side * 1.8, -1.6),
        (7.5, tip_y * 0.4, -0.2),
        0.28,
        steel_dark,
        pivot,
    )
    local_beam(
        f"Chopstick_Arm_{label}_ActuatorRod",
        (7.5, tip_y * 0.4, -0.2),
        (10.0, tip_y * 0.5, 0.0),
        0.14,
        steel,
        pivot,
    )
    print(f"[tower] built arm {label} with pivot at y={side * 7.0}")


def main() -> None:
    """Build, save and export the tower."""
    clear_scene()
    steel = material("M_TowerSteel", (0.48, 0.52, 0.56), 0.92, 0.40)
    steel_dark = material("M_TowerSteelDark", (0.22, 0.24, 0.27), 0.88, 0.52)
    pad = material("M_ContactPad", (0.08, 0.08, 0.085), 0.05, 0.90)

    build_framework(steel, steel_dark)
    build_elevator(steel, steel_dark)
    build_arm(1, steel, steel_dark, pad)
    build_arm(-1, steel, steel_dark, pad)

    source = Path(__file__).parent / "mechazilla.blend"
    destination = UNITY_MODELS / "Mechazilla" / "Mechazilla.fbx"
    save_blend(source)
    export_fbx(destination)
    print(f"[tower] source: {source}")
    print(f"[tower] export: {destination}")
    print(f"[tower] objects: {len(bpy.data.objects)}")


if __name__ == "__main__":
    main()
