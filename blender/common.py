"""Shared helpers for the procedural CHOPSTICK Blender asset pipeline.

Units: 1 Blender unit = 1 metre, Z-up. Exports use the Unity FBX convention
(axis_forward='-Z', axis_up='Y').

Every model script is idempotent: it clears the scene, rebuilds the model from
parameters, saves the .blend source and exports an FBX to the Unity project.
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
UNITY_MODELS = ROOT / "unity" / "Chopstick" / "Assets" / "Models"


def clear_scene() -> None:
    """Remove every object from the current scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in list(bpy.data.collections):
        if collection.name != "Collection":
            bpy.data.collections.remove(collection)


def material(
    name: str,
    base_color: tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
) -> bpy.types.Material:
    """Create a Principled BSDF material with physical parameters."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def mesh_object(
    name: str,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]],
    mat: bpy.types.Material,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a mesh object from explicit vertices and faces."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    obj.location = location
    if parent is not None:
        obj.parent = parent
    return obj


def box(
    name: str,
    size: tuple[float, float, float],
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a box with dimensions (x, y, z) centred at location."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    obj.location = location
    obj.rotation_euler = rotation
    if parent is not None:
        obj.parent = parent
    return obj


def cylinder(
    name: str,
    radius: float,
    depth: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    segments: int = 24,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a cylinder oriented along local Z."""
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=segments, radius=radius, depth=depth, location=(0.0, 0.0, 0.0)
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    obj.location = location
    obj.rotation_euler = rotation
    if parent is not None:
        obj.parent = parent
    return obj


def lathe(
    name: str,
    profile: list[tuple[float, float]],
    mat: bpy.types.Material,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = 24,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Revolve a (radius, z) profile around the Z axis."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for radius, height in profile:
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), height))
    for ring in range(len(profile) - 1):
        for index in range(segments):
            nxt = (index + 1) % segments
            a = ring * segments + index
            b = ring * segments + nxt
            c = (ring + 1) * segments + nxt
            d = (ring + 1) * segments + index
            faces.append((a, b, c, d))
    faces.append(tuple(reversed(range(segments))))
    faces.append(tuple((len(profile) - 1) * segments + i for i in range(segments)))
    return mesh_object(name, vertices, faces, mat, location=location, parent=parent)


def beam(
    name: str,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    segments: int = 8,
) -> bpy.types.Object:
    """Create a cylindrical strut between two world-space points."""
    a = Vector(start)
    b = Vector(end)
    midpoint = (a + b) / 2.0
    direction = b - a
    obj = cylinder(name, radius, direction.length, tuple(midpoint), mat, segments)
    obj.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    return obj


def empty(name: str, location: tuple[float, float, float]) -> bpy.types.Object:
    """Create an empty used as a pivot/anchor for articulated geometry."""
    obj = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.empty_display_type = "ARROWS"
    obj.empty_display_size = 1.5
    return obj


def export_fbx(destination: Path) -> None:
    """Export the whole scene to a Unity-compatible FBX."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.fbx(
        filepath=str(destination),
        use_selection=False,
        object_types={"EMPTY", "MESH"},
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_UNITS",
        global_scale=1.0,
        axis_forward="-Z",
        axis_up="Y",
        bake_space_transform=False,
        add_leaf_bones=False,
        use_mesh_modifiers=True,
        mesh_smooth_type="FACE",
        use_custom_props=False,
        path_mode="COPY",
        embed_textures=False,
    )


def save_blend(destination: Path) -> None:
    """Save the editable Blender source file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination))


def rotate_xy(point: tuple[float, float], angle: float) -> tuple[float, float]:
    """Rotate a 2D point around the origin by angle radians."""
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    x, y = point
    return (x * cos_a - y * sin_a, x * sin_a + y * cos_a)
