"""
Checks for the wide network (networks.ContextEncoder / WideDescriptorModel). CPU only, small volumes.

  1. shapes: descriptors on the same 1/8 grid as the plain network (US 128 x 128 -> 16 x 16;
     CT with odd and even cell counts -> shape // 8), finite values
  2. view of one CT descriptor: exactly 172 voxels along an axis (the plain network: 68), measured
     from the gradient of one descriptor with respect to the input
  3. crop = whole CT: with origins on multiples of 16 and 11 cells dropped at crop faces inside
     the CT, the descriptors of a crop equal those of the whole volume (also when the crop is cut
     at the far CT face and when an axis is shorter than the crop)
  4. negative controls: the old band of 4 cells is NOT enough, and an origin on a multiple of 8
     that is not a multiple of 16 breaks the equality (so both new rules are needed)
  5. the sampler with the wide settings: 288^3 crops, origins on multiples of 16, 11 cells dropped
     at inner faces, and the default sampler is unchanged
  6. distractor crops of the wide recipe carry at least 16 sink rows; default = old rule
  7. parameter counts (printed)

Run from the project root:
    .venv/bin/python tests/test_wide_network.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import networks as n
from ctus.markova import sampler as s

torch.set_num_threads(4)
TEST_CROP = 200                    # voxels; small stand-in for the 288 of real training
TOLERANCE = 1e-4                   # descriptors are O(1); float32 convolutions differ by ~1e-6


def wide_ct(seed=0):
    torch.manual_seed(seed)
    return n.ContextEncoder(3, deep_widths=n.WIDE_CT_DEEP_WIDTHS, normalise=False).eval()


def test_shapes():
    torch.manual_seed(0)
    model = n.WideDescriptorModel().eval()
    with torch.inference_mode():
        us = model.us(torch.randn(1, 1, 128, 128))
        assert us.shape == (1, 32, 16, 16) and torch.isfinite(us).all()
        for shape in [(64, 72, 80), (75, 61, 90), (40, 100, 57)]:           # 8/9/10, 9/7/11, 5/12/7 cells
            ct = model.ct(torch.rand(1, 1, *shape))
            assert ct.shape == (1, 32, *[size // 8 for size in shape]) and torch.isfinite(ct).all()


def view_along_axis(encoder, length, cell):
    """Number of input voxels along axis 0 that descriptor `cell` (far from the faces) depends on."""
    volume = torch.rand(1, 1, length, 24, 24, requires_grad=True)
    encoder(volume)[0, :, cell, 1, 1].sum().backward()
    touched = np.flatnonzero(volume.grad[0, 0].abs().sum(dim=(1, 2)).numpy() > 0)
    return touched.min(), touched.max()


def test_view_is_172_voxels():
    torch.manual_seed(0)
    plain = n.Encoder(3, normalise=False)
    low, high = view_along_axis(plain, 240, 15)
    assert (low, high) == (8 * 15 - 30, 8 * 15 + 37), "the plain network sees 68 voxels"
    wide = wide_ct()
    spans = []
    for cell in (14, 15):                                                 # even and odd cells differ
        low, high = view_along_axis(wide, 240, cell)
        spans.append(high - low + 1)
        # never further than 7 cells + 30 voxels from the cell: the reason for the 11-cell band
        assert low >= 8 * (cell - 7) - 30 and high <= 8 * (cell + 7) + 37
        assert 8 * cell - low <= n.WIDE_BAND_CELLS * 8 and high - (8 * cell + 7) <= n.WIDE_BAND_CELLS * 8
    print(f"        view of one CT descriptor: {spans[0]} voxels = {spans[0] * 1.25:.0f} mm (plain: 68 voxels = 85 mm)")
    assert spans == [172, 172]


def crop_against_whole(encoder, volume, whole, origin, band_cells):
    """Largest descriptor difference between a crop and the whole volume over the crop's kept cells."""
    origin, shape = np.array(origin), np.array(volume.shape)
    crop = volume[origin[0]:origin[0] + TEST_CROP, origin[1]:origin[1] + TEST_CROP, origin[2]:origin[2] + TEST_CROP]
    with torch.inference_mode():
        descriptors = encoder(crop[None, None])[0]
    low, high = s.kept_cells(origin, shape, TEST_CROP, band_cells)
    assert np.all(high > low), "the test crop must keep some cells"
    local = low - origin // 8
    size = high - low
    mine = descriptors[:, local[0]:local[0] + size[0], local[1]:local[1] + size[1], local[2]:local[2] + size[2]]
    theirs = whole[:, low[0]:high[0], low[1]:high[1], low[2]:high[2]]
    return float((mine - theirs).abs().max()), int(np.prod(size))


def test_crop_equals_whole_volume():
    encoder = wide_ct()
    torch.manual_seed(1)
    # 30 x 25 x 16 cells with leftover voxels; the last axis is shorter than the crop
    volume = torch.rand(240, 205, 131)
    with torch.inference_mode():
        whole = encoder(volume[None, None])[0]
    highest = s.highest_origin(volume.shape, TEST_CROP, n.WIDE_ORIGIN_STEP)
    assert list(highest) == [48, 16, 0]
    worst = 0.0
    for origin in [(0, 0, 0), (16, 0, 0), (32, 16, 0), (48, 16, 0), (16, 16, 0)]:
        difference, cells = crop_against_whole(encoder, volume, whole, origin, n.WIDE_BAND_CELLS)
        worst = max(worst, difference)
        assert difference < TOLERANCE, f"crop at {origin} differs from the whole volume by {difference}"
    print(f"        crop vs whole volume, 11-cell band, origins on multiples of 16: largest difference {worst:.1e}")

    # negative controls
    too_thin, _ = crop_against_whole(encoder, volume, whole, (16, 0, 0), s.BAND_CELLS)
    off_grid, _ = crop_against_whole(encoder, volume, whole, (24, 0, 0), n.WIDE_BAND_CELLS)
    print(f"        negative controls: old 4-cell band {too_thin:.1e}, origin 24 (not a multiple of 16) {off_grid:.1e}")
    # with fresh random weights far voxels have little weight, so the gaps are small, but they are
    # more than a thousand times the 1e-7 of an exact match
    assert too_thin > 1e-4 and off_grid > 1e-4 and min(too_thin, off_grid) > 1000 * worst


def test_sampler_with_wide_settings():
    kidneys = ["701R", "418L", "735R"]                                     # 735: CT shorter than 224 in z
    wide = s.TrainingSampler(kidneys, seed=5, crop=n.WIDE_CROP, band_cells=n.WIDE_BAND_CELLS,
                             origin_step=n.WIDE_ORIGIN_STEP)
    plain, same = s.TrainingSampler(kidneys, seed=5), s.TrainingSampler(kidneys, seed=5, crop=224, band_cells=4, origin_step=8)
    kept = []
    for step in range(8):
        example = wide(step)
        volume_shape = np.array(np.load(s.ct_cache.CACHE / f"{example['kidney'][:3]}.npy", mmap_mode="r").shape)
        origin = example["origin"]
        assert np.all(origin % 16 == 0) and np.all(origin >= 0)
        assert example["ct"].shape == tuple(np.minimum(origin + 288, volume_shape) - origin)
        low, high = example["cell_low"], example["cell_low"] + example["crop_cells"]
        end = origin + np.array(example["ct"].shape)
        assert np.all(np.where(origin > 0, low == origin // 8 + 11, low == 0))
        assert np.all(np.where(end < volume_shape, high == end // 8 - 11, high == volume_shape // 8))
        assert example["weights"].shape == (example["in_fan"].sum(), np.prod(example["crop_cells"]))
        kept.append(example["crop_cells"])
        a, b = plain(step), same(step)
        assert a["ct"].shape == b["ct"].shape and np.array_equal(a["origin"], b["origin"])
        assert np.array_equal(a["weights"], b["weights"]) and np.all(np.array(a["ct"].shape) <= 224)
    print(f"        kept cells per axis in 8 wide crops: min {np.min(kept)}, median {np.median(kept):.0f}, max {np.max(kept)}")


def test_distractors_need_sink_rows():
    """Stricter distractor rule of the wide recipe: no matched row AND at least 16 sink rows.
    418's CT is long (513 voxels in z), so such crops exist; 735's is short (206), so none does
    and every request falls back to a positive, which is counted."""
    settings = {"crop": n.WIDE_CROP, "band_cells": n.WIDE_BAND_CELLS, "origin_step": n.WIDE_ORIGIN_STEP}
    strict = s.TrainingSampler(["418L", "735R"], seed=0, distractor_min_sink_rows=n.WIDE_DISTRACTOR_MIN_SINK_ROWS,
                               **settings)
    for seed in range(3):
        example = strict.example("418L", 5, "distractor", np.random.default_rng(seed), augment=False)
        assert example["kind"] == "distractor"
        assert not example["matched"].any() and example["sink"].sum() >= n.WIDE_DISTRACTOR_MIN_SINK_ROWS
        assert np.all(example["weights"] == 0)
    assert strict.fallbacks == 0
    for seed in range(2):
        example = strict.example("735R", 5, "distractor", np.random.default_rng(seed), augment=False)
        assert example["kind"] == "positive" and example["matched"].any()
    assert strict.fallbacks == 2
    # the cheap row status used for the search agrees with the full targets
    from ctus.markova import loss as L
    points = np.random.default_rng(0).uniform(-40, 330, (300, 3))
    _, matched, sink = L.soft_targets(points, [11, 0, 11], [14, 30, 14], [288, 240, 288])
    quick_matched, quick_sink = L.row_status(points, [11, 0, 11], [14, 30, 14], [288, 240, 288])
    assert np.array_equal(matched, quick_matched) and np.array_equal(sink, quick_sink) and sink.any() and matched.any()
    # default 0 = the old rule, the same stream as before
    old, same = s.TrainingSampler(["701R", "418L"], seed=2), s.TrainingSampler(["701R", "418L"], seed=2, distractor_min_sink_rows=0)
    for step in range(6):
        a, b = old(step), same(step)
        assert a["kind"] == b["kind"] and np.array_equal(a["origin"], b["origin"]) and np.array_equal(a["us"], b["us"])


def test_parameter_counts():
    count = lambda module: sum(q.numel() for q in module.parameters())
    plain, wide = n.DescriptorModel(), n.WideDescriptorModel()
    print(f"        parameters: plain US {count(plain.us):,} + CT {count(plain.ct):,} = {count(plain):,}; "
          f"wide US {count(wide.us):,} + CT {count(wide.ct):,} = {count(wide):,}")
    assert count(wide) > count(plain)


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} wide-network checks passed.")
