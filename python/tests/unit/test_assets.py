"""Verify the generated Phase 2 asset files exist and are readable."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "unity" / "Chopstick" / "Assets" / "Models"
TEXTURES = ROOT / "unity" / "Chopstick" / "Assets" / "Textures"


@pytest.mark.parametrize(
    ("relative", "minimum_bytes"),
    [
        ("Rocket/SuperHeavy.fbx", 100_000),
        ("Mechazilla/Mechazilla.fbx", 100_000),
        ("Environment/LaunchSite.fbx", 50_000),
    ],
)
def test_fbx_export_exists(relative: str, minimum_bytes: int) -> None:
    """Each generated FBX is present and non-trivial in size."""
    path = MODELS / relative
    assert path.is_file(), f"missing generated model: {relative}"
    assert path.stat().st_size >= minimum_bytes


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("steel_albedo.png", (1024, 1024)),
        ("steel_normal.png", (1024, 1024)),
        ("steel_roughness.png", (1024, 1024)),
        ("engine_metal_albedo.png", (512, 512)),
        ("concrete_albedo.png", (1024, 1024)),
        ("concrete_normal.png", (1024, 1024)),
        ("concrete_roughness.png", (1024, 1024)),
        ("sky_equirect.png", (2048, 1024)),
    ],
)
def test_texture_exists(name: str, size: tuple[int, int]) -> None:
    """Each generated texture is a valid PNG of the expected dimensions."""
    path = TEXTURES / name
    assert path.is_file(), f"missing generated texture: {name}"
    with Image.open(path) as image:
        assert image.size == size
