"""
Phantom checks for src/ctus/markova/frames.py (build step 2).

  1. pixel grid: every pixel samples the world point the manifest says (<= 0.05 mm), the middle
     of the four central pixels is the plane centre, planes are 5 mm apart along +elevation
  2. Liam's extract_us_slice gives the same pixel positions and values (filter switched off)
  3. support: the largest region is kept, holes are filled, separate overlay blobs are dropped
  4. anti-aliasing: measured response within +-0.03 of exp(-2 pi^2 sigma^2 f^2), 0.05-0.4 cycles/mm
  5. aliasing: patterns above the 0.4 cycles/mm output limit leave <= 0.12 of their amplitude
  6. masks are never read when building a sweep (real kidney 701R)

Run from the project root:
    .venv/bin/python tests/test_frames.py
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import frames as f

# Same axis signs as a real TRUSTED US header, plus a nonzero origin
SPACING = 0.3
AFFINE = np.array([[-SPACING, 0, 0, 40.0], [0, -SPACING, 0, -15.0], [0, 0, SPACING, 7.0], [0, 0, 0, 1]])


def phantom(shape, value_of_world):
    """Volume whose voxel values are a function of world coordinates [x, y, z]; support = everything."""
    index = np.ogrid[: shape[0], : shape[1], : shape[2]]
    world = [AFFINE[axis, axis] * index[axis] + AFFINE[axis, 3] for axis in range(3)]   # diagonal affine
    data = np.broadcast_to(value_of_world(world), shape).astype(np.float32)
    coarse_shape = tuple(-(-s // f.SUPPORT_STRIDE) for s in shape)
    return f.UltrasoundVolume(data, AFFINE, support_coarse=np.ones(coarse_shape, bool))


def centre_of(volume, voxel):
    return AFFINE[:3, :3] @ np.asarray(voxel, float) + AFFINE[:3, 3]


def test_pixel_grid_and_plane_order():
    shape = (300, 300, 200)
    sweep_volume = phantom(shape, lambda w: np.ones(1))
    sweep = f.sweep_geometry(sweep_volume, size=64)
    assert np.allclose(sweep["elevation"], [0, 0, 1]) and np.allclose(sweep["depth"], [0, -1, 0])
    centres = [m[:3, :3] @ [31.5, 31.5, 0] + m[:3, 3] for m in sweep["pixel_to_world"]]
    steps = np.diff(centres, axis=0)
    assert np.allclose(steps, [0, 0, 5.0]), "planes must be 5 mm apart along +elevation, in order"
    assert np.allclose(centres[5], sweep["centre_world"]), "plane 6 must contain the sweep centre"

    # Each pixel must sample the world point its pixel->world matrix gives (x, y, z separately)
    for axis in range(3):
        volume = phantom(shape, lambda w: w[axis] + 1000.0)
        for matrix in sweep["pixel_to_world"][::5]:
            image, valid = f.render_frame(volume, matrix, size=64)
            expected = f.pixel_world_coordinates(matrix, 64)[..., axis] + 1000.0
            assert valid.all()
            assert np.abs(image - expected).max() <= 0.05, f"axis {axis}: {np.abs(image - expected).max():.3f} mm"
            middle = image[31:33, 31:33].mean() - 1000.0
            plane_centre = (matrix[:3, :3] @ [31.5, 31.5, 0] + matrix[:3, 3])[axis]
            assert abs(middle - plane_centre) <= 0.05


def test_same_as_liams_sampler_without_filter():
    from ctus.slice_generator import extract_us_slice
    shape = (300, 300, 40)
    rng = np.random.default_rng(0)
    data = rng.uniform(1, 255, shape).astype(np.float32)
    volume = f.UltrasoundVolume(data, AFFINE, support_coarse=np.ones((75, 75, 10), bool))
    centre = centre_of(volume, [150.3, 140.7, 20.4])
    matrix = f.pixel_to_world_matrix(centre, [-1, 0, 0], [0, -1, 0], size=64, pixel_mm=1.25)
    ours, _ = f.render_frame(volume, matrix, size=64, sigma_mm=0.0)
    plane = matrix.copy()
    plane[:3, 0] /= 1.25
    plane[:3, 1] /= 1.25
    plane[:3, 3] = centre
    liam = extract_us_slice(nib.Nifti1Image(data, AFFINE), nib.Nifti1Image(np.ones(shape, np.uint8), AFFINE),
                            plane, output_shape=(64, 64), pixel_spacing_mm=1.25)
    assert np.allclose(liam["pixel_to_world"], matrix)
    assert np.abs(liam["image"] - ours).max() < 1e-3


def test_support_keeps_main_region_fills_holes_drops_overlay():
    data = np.zeros((200, 200, 40), np.uint8)
    data[20:160, 20:160, 4:36] = 100            # the fan
    data[80:90, 80:90, 4:36] = 0                # dark tissue inside the fan (a hole)
    data[180:196, 180:196, :] = 200             # overlay blob, separate
    volume = f.UltrasoundVolume(data, AFFINE)
    middle = volume.support_slice(20)
    assert middle[85, 85], "hole inside the fan must be support"
    assert not middle[188, 188], "separate overlay blob must not be support"
    assert middle[25, 25] and not middle[10, 10]


def amplitude(signal, frequency, positions):
    """Least-squares amplitude of a sinusoid of known frequency."""
    design = np.column_stack([np.sin(2 * np.pi * frequency * positions),
                              np.cos(2 * np.pi * frequency * positions), np.ones_like(positions)])
    coefficients = np.linalg.lstsq(design, signal, rcond=None)[0]
    return np.hypot(coefficients[0], coefficients[1])


def test_anti_alias_response_matches_gaussian():
    shape = (400, 400, 8)
    sigma = f.ANTI_ALIAS_SIGMA_MM
    for axis, direction in ((0, [-1, 0, 0]), (1, [0, -1, 0])):
        for frequency in (0.05, 0.1, 0.2, 0.3, 0.4):
            volume = phantom(shape, lambda w: 100 + 50 * np.sin(2 * np.pi * frequency * w[axis]))
            # 0.3 mm output pixels placed exactly on voxels: measures the filter, not the resampling
            centre = centre_of(volume, [199.5, 199.5, 4])
            other = [0, -1, 0] if axis == 0 else [-1, 0, 0]
            matrix = f.pixel_to_world_matrix(centre, direction, other, size=200, pixel_mm=SPACING)
            image, valid = f.render_frame(volume, matrix, size=200)
            # the pattern runs along the frame columns in both cases, so read one row
            line = image[100, :]
            positions = f.pixel_world_coordinates(matrix, 200)[100, :, axis]
            measured = amplitude(line, frequency, positions) / 50
            expected = np.exp(-2 * np.pi ** 2 * sigma ** 2 * frequency ** 2)
            assert abs(measured - expected) <= 0.03, f"axis {axis}, {frequency}/mm: {measured:.3f} vs {expected:.3f}"


def test_no_aliasing_above_output_limit():
    shape = (500, 500, 8)
    for axis, direction in ((0, [-1, 0, 0]), (1, [0, -1, 0])):
        for frequency in (0.5, 0.6, 0.75):
            for phase in (0.0, 0.25, 0.5, 0.75):
                volume = phantom(shape, lambda w: 100 + 50 * np.sin(2 * np.pi * (frequency * w[axis] + phase)))
                centre = centre_of(volume, [250.3, 249.6, 4])
                other = [0, -1, 0] if axis == 0 else [-1, 0, 0]
                matrix = f.pixel_to_world_matrix(centre, direction, other, size=96, pixel_mm=f.PIXEL_MM)
                image, _ = f.render_frame(volume, matrix, size=96)
                left_over = (image.max() - image.min()) / 2 / 50
                assert left_over <= 0.12, f"axis {axis}, {frequency}/mm, phase {phase}: {left_over:.3f} remains"


def test_masks_never_read_when_building_a_sweep():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_frames
    from ctus.markova import geometry as g

    def forbidden(kidney):
        raise AssertionError(f"a mask of {kidney} was requested while building frames")

    original = g.us_mask_path, g.ct_mask_path
    g.us_mask_path = g.ct_mask_path = forbidden
    try:
        first = build_frames.build_kidney("701R")
        second = build_frames.build_kidney("701R")
    finally:
        g.us_mask_path, g.ct_mask_path = original
    assert np.array_equal(first["images"], second["images"]) and np.array_equal(first["valid"], second["valid"])
    assert first["valid"][5].mean() > 0.3, "the central frame should be mostly inside the fan"


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} frame checks passed.")
