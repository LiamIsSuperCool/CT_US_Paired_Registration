"""
Checks for src/ctus/markova/ct_cache.py (build step 4a).

  1. the Gaussian equals an explicit hand-built kernel (same boundary rule and truncation)
  2. with the filter off and 1.25 mm input, resampling returns the input (< 1e-4 HU)
  3. a world-coordinate ramp on an anisotropic grid lands on the right 1.25 mm voxels (<= 0.5 HU)
  4. int16 rounding changes values by at most 0.5 HU
  5. frequency: a 0.1 cycles/mm pattern keeps 0.86 +- 0.05 of its amplitude; a 0.6 cycles/mm
     pattern (above the 0.4 cycles/mm limit of the 1.25 mm grid) keeps <= 0.12
  6. values below -1024 HU are clamped before filtering (no dark halo next to padding)
  7. the output grid matches geometry.ct_grid on a real CT header

Run from the project root:
    .venv/bin/python tests/test_ct_cache.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import ct_cache as c
from ctus.markova import geometry as g


def output_shape(shape, spacing):
    return np.floor((np.array(shape) - 1) * np.array(spacing) / 1.25).astype(int) + 1


def test_gaussian_matches_hand_built_kernel():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=200).astype(np.float64)
    sigma = 0.87 / 0.7
    radius = int(c.TRUNCATE * sigma + 0.5)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(signal, radius, mode="edge")                 # scipy "nearest" = repeat the edge
    by_hand = np.convolve(padded, kernel, mode="valid")
    scipy = ndimage.gaussian_filter1d(signal, sigma, mode="nearest", truncate=c.TRUNCATE)
    assert np.abs(by_hand - scipy).max() < 1e-12


def test_identity_without_filter():
    rng = np.random.default_rng(1)
    volume = rng.uniform(-1000, 1000, (30, 31, 32)).astype(np.float32)
    out = c.resample_to_grid(volume, (1.25, 1.25, 1.25), volume.shape, sigma_mm=0.0)
    assert np.abs(out - volume).max() < 1e-4


def test_world_ramp_on_anisotropic_grid():
    spacing = (0.7, 0.8, 0.9)
    shape = (160, 150, 140)
    index = np.ogrid[: shape[0], : shape[1], : shape[2]]
    world = [index[a] * spacing[a] for a in range(3)]                    # mm from voxel 0
    ramp = (2.0 * world[0] - 1.5 * world[1] + 1.0 * world[2] - 200).astype(np.float32)
    out = c.resample_to_grid(np.broadcast_to(ramp, shape), spacing, output_shape(shape, spacing))
    o = np.ogrid[: out.shape[0], : out.shape[1], : out.shape[2]]
    expected = 2.0 * o[0] * 1.25 - 1.5 * o[1] * 1.25 + 1.0 * o[2] * 1.25 - 200
    interior = (slice(5, -5),) * 3                                        # away from the edge rule
    assert np.abs(out - expected)[interior].max() <= 0.5
    rounded = np.round(out).astype(np.int16)
    assert np.abs(rounded - out).max() <= 0.5


def gain(frequency, spacing=0.7, phase=0.0):
    shape = (400, 8, 8)
    x = np.arange(shape[0]) * spacing
    pattern = 100 * np.sin(2 * np.pi * (frequency * x + phase))
    volume = np.broadcast_to(pattern[:, None, None], shape).astype(np.float32)
    out = c.resample_to_grid(volume, (spacing, 1.25, 1.25), output_shape(shape, (spacing, 1.25, 1.25)))
    line = out[20:-20, 4, 4].astype(np.float64)
    positions = (np.arange(out.shape[0]) * 1.25)[20:-20]
    design = np.column_stack([np.sin(2 * np.pi * frequency * positions), np.cos(2 * np.pi * frequency * positions),
                              np.ones_like(positions)])
    coefficients = np.linalg.lstsq(design, line, rcond=None)[0]
    return np.hypot(*coefficients[:2]) / 100, (line.max() - line.min()) / 200


def test_frequency_response():
    for spacing in (0.6, 0.7, 0.8, 0.9):
        low, _ = gain(0.1, spacing)
        assert abs(low - 0.86) <= 0.05, f"spacing {spacing}: gain {low:.3f} at 0.1 cycles/mm"
        for phase in (0.0, 0.25, 0.5):
            _, high = gain(0.6, spacing, phase)
            assert high <= 0.12, f"spacing {spacing}: {high:.3f} of a 0.6 cycles/mm pattern remains"


def test_padding_is_clamped_first():
    volume = np.full((60, 8, 8), 40.0, np.float32)
    volume[:30] = -3024                                                   # padding far below air
    out = c.resample_to_grid(volume, (0.7, 1.25, 1.25), output_shape(volume.shape, (0.7, 1.25, 1.25)))
    assert out.min() >= c.AIR_HU - 1e-3


def test_grid_matches_geometry_on_real_header():
    import nibabel as nib
    image = nib.load(g.ct_image_path("701R"))
    affine, shape = g.ct_grid("701R")
    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    assert np.array_equal(shape, output_shape(image.shape, spacing))
    # the last output voxel lies inside the original extent
    last = g.apply(affine, [shape - 1])[0]
    original = g.apply(np.linalg.inv(image.affine), [last])[0]
    assert np.all(original <= np.array(image.shape) - 1 + 1e-6) and np.all(original >= -1e-6)


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} CT cache checks passed.")
