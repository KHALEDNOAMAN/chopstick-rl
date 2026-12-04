"""Generate procedural PBR textures and an equirectangular sky for CHOPSTICK.

Run with the project environment:
    python/.venv/Scripts/python.exe blender/textures/generate_textures.py

All textures are generated from seeded noise; no third-party assets or licensing
obligations are involved. Outputs are written to unity/Chopstick/Assets/Textures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "unity" / "Chopstick" / "Assets" / "Textures"
SEED = 42


def save_rgb(name: str, array: np.ndarray) -> Path:
    """Save a float [0,1] HxWx3 array as an 8-bit PNG."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    data = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(data, mode="RGB").save(path)
    return path


def save_gray(name: str, array: np.ndarray) -> Path:
    """Save a float [0,1] HxW array as an 8-bit greyscale PNG."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    data = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(data, mode="L").save(path)
    return path


def normal_from_height(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert a height field to a tangent-space normal map."""
    dy, dx = np.gradient(height)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(nx)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack((nx / length, ny / length, nz / length), axis=-1) * 0.5 + 0.5


def value_noise(rng: np.random.Generator, size: tuple[int, int], cells: tuple[int, int]) -> np.ndarray:
    """Smooth value noise built by bicubic upsampling of a coarse grid."""
    coarse = rng.random((cells[1], cells[0])).astype(np.float32)
    image = Image.fromarray((coarse * 255).astype(np.uint8), mode="L")
    image = image.resize((size[1], size[0]), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def generate_steel(rng: np.random.Generator, size: int = 1024) -> list[Path]:
    """Brushed stainless steel with panel seams and matching normal/roughness."""
    rows = rng.random((size, 1)).astype(np.float32)
    rows = np.repeat(rows, size, axis=1)
    fine = rng.random((size, size)).astype(np.float32)
    brushed = rows * 0.55 + fine * 0.45

    seam = np.ones((size, size), dtype=np.float32)
    for x in range(0, size, 128):
        seam[:, x : x + 3] *= 0.82
    for y in range(0, size, 256):
        seam[y : y + 2, :] *= 0.90

    tint = np.array([0.66, 0.70, 0.73], dtype=np.float32)
    variation = (brushed - 0.5)[:, :, None] * 0.13 * tint[None, None, :]
    albedo = tint[None, None, :] + variation * seam[:, :, None]

    height = brushed * 0.65 + value_noise(rng, (size, size), (64, 64)) * 0.35
    normal = normal_from_height(height, strength=1.8)
    roughness = np.clip(0.24 + (brushed - 0.5) * 0.16 + fine * 0.10, 0.12, 0.60)

    return [
        save_rgb("steel_albedo.png", albedo),
        save_rgb("steel_normal.png", normal),
        save_gray("steel_roughness.png", roughness),
    ]


def generate_engine_metal(rng: np.random.Generator, size: int = 512) -> list[Path]:
    """Soot-streaked dark engine metal."""
    streaks = value_noise(rng, (size, size), (8, 64))
    base = np.array([0.17, 0.18, 0.19], dtype=np.float32)
    albedo = base[None, None, :] * (0.65 + streaks[:, :, None] * 0.7)
    return [save_rgb("engine_metal_albedo.png", albedo)]


def generate_concrete(rng: np.random.Generator, size: int = 1024) -> list[Path]:
    """Mottled concrete with a matching normal map."""
    coarse = value_noise(rng, (size, size), (32, 32))
    fine = rng.random((size, size)).astype(np.float32)
    height = coarse * 0.7 + fine * 0.3
    tint = np.array([0.46, 0.46, 0.44], dtype=np.float32)
    albedo = tint[None, None, :] * (0.80 + height[:, :, None] * 0.30)
    roughness = np.clip(0.78 + (fine - 0.5) * 0.16, 0.6, 1.0)
    return [
        save_rgb("concrete_albedo.png", albedo),
        save_rgb("concrete_normal.png", normal_from_height(height, strength=1.2)),
        save_gray("concrete_roughness.png", roughness),
    ]


def generate_sky(rng: np.random.Generator, width: int = 2048, height: int = 1024) -> Path:
    """Equirectangular sky: gradient, horizon haze and fractal clouds."""
    v = np.linspace(0.0, 1.0, height, dtype=np.float32)
    top = np.array([0.12, 0.30, 0.58], dtype=np.float32)
    mid = np.array([0.42, 0.62, 0.82], dtype=np.float32)
    horizon = np.array([0.82, 0.86, 0.88], dtype=np.float32)

    sky = np.zeros((height, width, 3), dtype=np.float32)
    upper = v < 0.5
    blend_upper = ((v[upper] / 0.5) ** 0.8)[:, None, None]
    sky[upper] = top[None, None, :] * (1 - blend_upper) + mid[None, None, :] * blend_upper
    lower = ~upper
    blend_lower = (((v[lower] - 0.5) / 0.5) ** 0.7)[:, None, None]
    sky[lower] = mid[None, None, :] * (1 - blend_lower) + horizon[None, None, :] * blend_lower

    cloud = np.zeros((height, width), dtype=np.float32)
    for cells, weight in (((8, 16), 0.50), ((16, 32), 0.28), ((32, 64), 0.14), ((64, 128), 0.08)):
        cloud += value_noise(rng, (height, width), cells) * weight
    band = np.clip((v - 0.08) / 0.42, 0.0, 1.0) * np.clip((0.62 - v) / 0.22, 0.0, 1.0)
    mask = np.clip((cloud - 0.47) * 7.0, 0.0, 1.0) * band[:, None]
    white = np.array([0.96, 0.97, 0.99], dtype=np.float32)
    sky = sky * (1.0 - mask[:, :, None]) + white[None, None, :] * mask[:, :, None]

    # Below the horizon, fade to a neutral ground haze for skybox seams.
    ground = np.array([0.32, 0.33, 0.32], dtype=np.float32)
    fade = np.clip((v - 0.60) / 0.12, 0.0, 1.0)[:, None, None]
    sky = sky * (1.0 - fade) + ground[None, None, :] * fade
    return save_rgb("sky_equirect.png", sky)


def main() -> None:
    """Generate every texture and print the output paths."""
    rng = np.random.default_rng(SEED)
    written: list[Path] = []
    written += generate_steel(rng)
    written += generate_engine_metal(rng)
    written += generate_concrete(rng)
    written.append(generate_sky(rng))
    for path in written:
        print(f"[textures] {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    print(f"[textures] total: {len(written)} files")


if __name__ == "__main__":
    main()
