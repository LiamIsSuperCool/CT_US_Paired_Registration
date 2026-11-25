"""
Checks for src/ctus/markova/networks.py (build step 4b).

  1. lattice: a coordinate ramp sent through the real downsampling layers (set to averaging,
     blocks bypassed) gives 8n + 3.5 on every axis, in 2D and 3D, for odd and even sizes
  2. negative control: 3x3 stride-2 padded downsampling does NOT give 8n + 3.5
  3. output shape: shape // 8 per axis (US 128 x 128 -> 16 x 16; CT 307 x 301 x 243 -> 38 x 37 x 30),
     equal to the cell count used by geometry.snap_to_ct_cells
  4. crop vs whole: for a crop origin that is a multiple of 8, crop cell (i, j, k) is whole cell
     (i, j, k) + origin / 8 (lattice only)
  5. flat cell ids of the encoder output (C order) equal np.ravel_multi_index
  6. intensity normalisation: US standardised on valid pixels with invalid = 0; CT window [0, 1]
  7. the full model runs and gives finite descriptors

Run from the project root:
    .venv/bin/python tests/test_networks.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import geometry as g
from ctus.markova import networks as n


def averaging(module):
    """Make a downsampling conv output the mean of channel 0 over its window, in every output channel."""
    with torch.no_grad():
        module.weight.zero_()
        module.bias.zero_()
        window = np.prod(module.weight.shape[2:])
        module.weight[:, 0] = 1.0 / window


def lattice_through(downsamplers, ramp):
    """Blocks are bypassed, so channel 0 is repeated to the width each downsampler expects."""
    x = ramp[:, :1]
    for down in downsamplers:
        conv = down.conv if hasattr(down, "conv") else down
        averaging(conv)
        x = conv(x[:, :1].expand(1, conv.in_channels, *x.shape[2:]))
    return x[0, 0]


def ramp_along(shape, axis, dims):
    """(1, C, *shape) tensor whose value is the input index along `axis` (channel 0)."""
    index = torch.arange(shape[axis], dtype=torch.float64)
    view = [1] * dims
    view[axis] = shape[axis]
    ramp = index.view(view).expand(*shape).contiguous()
    return ramp[None, None].expand(1, n.WIDTHS[0], *shape).double()


def test_lattice_centres():
    for dims, shapes in ((2, [(128, 128), (61, 70)]), (3, [(48, 40, 33), (41, 56, 64)])):
        encoder = n.Encoder(dims).double()
        for shape in shapes:
            for axis in range(dims):
                out = lattice_through(encoder.downsamplers, ramp_along(shape, axis, dims))
                cells = np.array(shape) // 8
                assert tuple(out.shape) == tuple(cells)
                expected = torch.arange(cells[axis], dtype=torch.float64) * 8 + 3.5
                view = [1] * dims
                view[axis] = cells[axis]
                assert torch.allclose(out, expected.view(view).expand_as(out)), f"{dims}D {shape} axis {axis}"


def test_padded_stride2_fails():
    wrong = [nn.Conv2d(1, 1, 3, stride=2, padding=1).double() for _ in range(3)]
    shape = (128, 128)
    ramp = ramp_along(shape, 0, 2)[:, :1]
    out = lattice_through(wrong, ramp)
    interior = out[2:-2, 2:-2]
    expected = (torch.arange(out.shape[0], dtype=torch.float64) * 8 + 3.5)[2:-2, None]
    assert not torch.allclose(interior, expected.expand_as(interior)), "the negative control should fail"


def test_output_shapes_match_cell_counts():
    torch.manual_seed(0)
    model = n.DescriptorModel()
    with torch.no_grad():
        assert tuple(model.us(torch.zeros(1, 1, 128, 128)).shape) == (1, 32, 16, 16)
        shape = np.array([307, 301, 243])
        out = model.ct(torch.zeros(1, 1, *shape))
    assert tuple(out.shape[2:]) == tuple(shape // 8)
    affine = np.diag([1.25, 1.25, 1.25, 1.0])
    # the last cell that snap_to_ct_cells accepts is the last encoder cell
    last_centre = g.apply(affine, [(shape // 8 - 1) * 8 + 3.5])
    beyond = g.apply(affine, [(shape // 8) * 8 + 3.5])
    assert g.snap_to_ct_cells(last_centre, affine, shape)[2][0]
    assert not g.snap_to_ct_cells(beyond, affine, shape)[2][0], "the dropped edge strip must not be a cell"


def test_crop_cells_map_to_whole_cells():
    encoder = n.Encoder(3).double()
    shape, origin, crop = (80, 72, 64), np.array([16, 8, 24]), (40, 48, 32)
    for axis in range(3):
        whole = lattice_through(encoder.downsamplers, ramp_along(shape, axis, 3))
        part = ramp_along(shape, axis, 3)[..., origin[0]:origin[0] + crop[0], origin[1]:origin[1] + crop[1],
                                          origin[2]:origin[2] + crop[2]]
        cropped = lattice_through(encoder.downsamplers, part.contiguous())
        o = origin // 8
        c = np.array(crop) // 8
        assert torch.allclose(cropped, whole[o[0]:o[0] + c[0], o[1]:o[1] + c[1], o[2]:o[2] + c[2]])


def test_flat_ids_are_c_order():
    cells = (5, 4, 3)
    descriptors = torch.arange(np.prod(cells)).view(1, 1, *cells)
    flat = descriptors.flatten(2)[0, 0]
    for i, j, k in [(0, 0, 0), (4, 3, 2), (2, 1, 0)]:
        assert flat[np.ravel_multi_index((i, j, k), cells)] == descriptors[0, 0, i, j, k]


def test_intensity_normalisation():
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 255, (128, 128)).astype(np.float32)
    valid = np.zeros((128, 128), bool)
    valid[20:100, 30:110] = True
    out = n.normalise_us(image, valid)
    assert abs(out[valid].mean()) < 1e-4 and abs(out[valid].std() - 1) < 1e-3 and (out[~valid] == 0).all()
    ct = n.normalise_ct(np.array([-1024, -200, 50, 300, 2000]))
    assert np.allclose(ct, [0, 0, 0.5, 1, 1])


def test_model_runs():
    torch.manual_seed(1)
    model = n.DescriptorModel()
    with torch.no_grad():
        us = model.us(torch.randn(1, 1, 128, 128))
        ct = model.ct(torch.randn(1, 1, 64, 64, 64))
    assert torch.isfinite(us).all() and torch.isfinite(ct).all()
    assert float(model.alpha.detach()) == 1.0


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} network checks passed.")
