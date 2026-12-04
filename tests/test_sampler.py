"""
Checks for src/ctus/markova/sampler.py (build step 4e). Needs the frames, the CT cache and the
kidney masks (scripts/build_frames.py, build_ct_cache.py, build_training_targets.py).

  1. replay: the same (seed, step) gives the same kidney, plane, crop and targets
  2. crops are 224^3 (or the whole axis when shorter), inside the CT, origins on multiples of 8;
     kept cells drop 4 cells only at faces inside the CT
  3. positives contain matched rows; distractors contain none; every in-fan row is matched,
     sink or ignored, and the weights sit only on matched rows
  4. the positive / distractor mix over 200 steps is near 75 / 25
  5. planted matches: perfect descriptors -> frozen match rule -> RANSAC recover the frame pose
     within 10 deg / 10 mm (the whole chain the trained model will use)
  6. PolyCrop only removes fan pixels, removes some on average, and the masked pixels are zero;
     augment=False gives the plain frame (evaluation)
  7. flip: mirrored image, same crop, every US cell still on the same CT point, pose differs by
     exactly 180 degrees about the beam axis
  8. flip and the sharp target are off by default (old runs replay); when on they do what they say
  9. frames_dir: the default is the fixed sweep (planes 0-10, old runs replay); with
     s.VARIED_FRAMES the planes come from Data/frames_varied (scripts/build_frames_varied.py),
     with the image, masks and ground-truth pose of that file

Run from the project root:
    .venv/bin/python tests/test_sampler.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import geometry as g
from ctus.markova import matching
from ctus.markova import pose as p
from ctus.markova import sampler as s

KIDNEYS = ["701R", "418L", "263R", "915L", "735R"]   # 735: CT shorter than 224 in z


def test_replay_is_identical():
    first, second = s.TrainingSampler(KIDNEYS, seed=3), s.TrainingSampler(KIDNEYS, seed=3)
    for step in (0, 7, 123):
        a, b = first(step), second(step)
        assert (a["kidney"], a["plane"], a["kind"]) == (b["kidney"], b["plane"], b["kind"])
        assert np.array_equal(a["origin"], b["origin"]) and np.array_equal(a["weights"], b["weights"])
        assert np.array_equal(a["ct"], b["ct"]) and np.array_equal(a["us"], b["us"])


def test_crops_positives_distractors_and_mix():
    sampler = s.TrainingSampler(KIDNEYS, seed=5)
    kinds = []
    for step in range(200):
        example = sampler(step)
        volume_shape = np.load(g.PROJECT_ROOT / "Data" / "ct_1.25mm" / f"{example['kidney'][:3]}.npy",
                               mmap_mode="r").shape
        origin = example["origin"]
        shape = np.array(volume_shape)
        assert example["ct"].shape == tuple(np.minimum(origin + 224, shape) - origin)
        assert np.all(origin <= s.highest_origin(shape)) and np.all(np.minimum(s.highest_origin(shape) + 224, shape) == shape)
        assert np.all(origin % 8 == 0) and np.all(origin >= 0) and np.all(origin + example["ct"].shape <= shape)
        low, high = s.kept_cells(origin, shape)
        assert np.array_equal(high - low, example["crop_cells"])
        assert np.all(np.where(origin > 0, low == origin // 8 + 4, low == 0))
        assert len(example["matched"]) == example["in_fan"].sum() == len(example["weights"])
        assert not (example["matched"] & example["sink"]).any()
        assert np.all(example["weights"][~example["matched"]] == 0)
        if example["kind"] == "positive" and example["in_fan"].any():
            assert example["matched"].any()
        if example["kind"] == "distractor":
            assert not example["matched"].any()
        kinds.append(example["kind"])
    share = kinds.count("positive") / len(kinds)
    print(f"        positives {share:.0%}, distractor fallbacks {sampler.fallbacks}")
    assert 0.65 <= share <= 0.85


def test_planted_matches_recover_the_pose():
    sampler = s.TrainingSampler(KIDNEYS, seed=0)
    for kidney in KIDNEYS:
        example = sampler.example(kidney, 5, "positive", np.random.default_rng(1), jitter_mm=0.0, augment=False)
        weights, matched = example["weights"], example["matched"]
        rows = np.flatnonzero(example["in_fan"])[matched]
        nearest = weights[matched].argmax(axis=1)                  # the correct CT cell per row
        cells = weights.shape[1]
        # perfect descriptors: CT cell j = one-hot(j); US row i = 10 x one-hot(its correct cell)
        ct = torch.eye(cells)
        us = torch.zeros(256, cells)
        us[torch.as_tensor(rows), torch.as_tensor(nearest)] = 10.0
        best, accepted, _ = matching.match(us[rows], ct, torch.tensor(1.0))
        assert accepted.all() and torch.equal(best, torch.as_tensor(nearest))
        # CT cell centres in world coordinates, then RANSAC on frame coordinates
        grid = np.stack(np.unravel_index(best.numpy(), example["crop_cells"]), axis=1)
        centres = g.apply(example["ct_affine"], (grid + example["cell_low"]) * 8 + 3.5)
        source = s.us_cell_frame_coordinates()[rows]
        result = p.ransac_pose(source, centres, np.random.default_rng(0))
        assert result["success"], result["reason"]
        estimate = p.as_matrix(result["rotation"], result["translation"])
        angle, distance = p.pose_error(estimate, example["frame_to_ct"], source.mean(axis=0))
        print(f"        {kidney}: {len(rows)} planted matches -> {angle:.2f} deg, {distance:.2f} mm")
        assert p.success(angle, distance)


def test_polycrop_and_noise():
    frames = np.load(s.FRAMES / "701R.npz")
    valid = frames["valid"][5]
    kept = []
    for seed in range(50):
        cropped = s.polycrop(valid, np.random.default_rng(seed))
        assert not (cropped & ~valid).any()
        kept.append(cropped.sum() / valid.sum())
    print(f"        PolyCrop keeps {np.mean(kept):.0%} of the fan on average (min {min(kept):.0%})")
    assert 0.3 < np.mean(kept) < 0.95
    sampler = s.TrainingSampler(["701R"], seed=0)
    example = sampler.example("701R", 5, "positive", np.random.default_rng(3))
    assert np.all(example["us"][~example["valid"]] == 0)
    plain = sampler.example("701R", 5, "positive", np.random.default_rng(3), augment=False)
    from ctus.markova import networks as n
    assert np.array_equal(plain["valid"], valid)
    assert np.array_equal(plain["us"], n.normalise_us(frames["images"][5], valid))


def test_flip_is_a_half_turn_about_the_beam():
    """Mirroring the columns must leave every US cell on the same physical CT point."""
    sampler = s.TrainingSampler(["701R"], seed=0)
    for plane in (2, 5, 8):
        plain = sampler.example("701R", plane, "positive", np.random.default_rng(1), jitter_mm=0.0, augment=False)
        flipped = sampler.example("701R", plane, "positive", np.random.default_rng(1), jitter_mm=0.0, augment=False,
                                  flip=True)
        assert flipped["flip"] and not plain["flip"]
        # image and fan mask are mirrored left-right
        assert np.array_equal(flipped["us"], plain["us"][:, ::-1]) and np.array_equal(flipped["valid"], plain["valid"][:, ::-1])
        # cell (row, column) of the plain frame is cell (row, 15 - column) of the flipped frame
        mirror = np.arange(256).reshape(16, 16)[:, ::-1].ravel()
        assert np.array_equal(flipped["in_fan"], plain["in_fan"][mirror])
        assert np.array_equal(flipped["eligible"], plain["eligible"][mirror])
        # ... and it sits on the same CT point
        cells = s.us_cell_frame_coordinates()
        assert np.allclose(g.apply(flipped["frame_to_ct"], cells), g.apply(plain["frame_to_ct"], cells[mirror]), atol=1e-9)
        # same crop, and the same targets row for row (rows are the in-fan cells, in order)
        assert np.array_equal(flipped["origin"], plain["origin"]) and np.array_equal(flipped["ct"], plain["ct"])
        full = np.full(256, -1)
        full[plain["in_fan"]] = np.arange(plain["in_fan"].sum())
        order = full[mirror][flipped["in_fan"]]                     # plain row of each flipped row
        assert np.array_equal(flipped["weights"], plain["weights"][order])
        assert np.array_equal(flipped["matched"], plain["matched"][order])
        assert np.array_equal(flipped["sink"], plain["sink"][order])
        # the two poses differ by a proper rotation of exactly 180 degrees about the frame's depth axis
        relative = np.linalg.inv(plain["frame_to_ct"]) @ flipped["frame_to_ct"]
        assert np.allclose(relative, s.FLIP_ABOUT_BEAM) and np.isclose(np.linalg.det(relative[:3, :3]), 1.0)
        angle, shift = p.pose_error(flipped["frame_to_ct"], plain["frame_to_ct"], np.zeros(3))
        assert np.isclose(angle, 180.0) and shift < 1e-9
        assert np.allclose(relative[:3, :3] @ [0, 1, 0], [0, 1, 0])           # the beam axis stays


def test_options_off_by_default_and_sharp_target():
    """Default sampler = the old stream; flip_share and the sharp target only act when asked for."""
    old, same = s.TrainingSampler(KIDNEYS, seed=3), s.TrainingSampler(KIDNEYS, seed=3, flip_share=0.0)
    new = s.TrainingSampler(KIDNEYS, seed=3, flip_share=0.5, beta=2.0, cutoff_cells=2)
    flips = 0
    for step in range(12):
        a, b, c = old(step), same(step), new(step)
        assert not a["flip"] and np.array_equal(a["us"], b["us"]) and np.array_equal(a["weights"], b["weights"])
        flips += c["flip"]
        if c["matched"].any():
            rows = c["weights"][c["matched"]]
            assert np.all((rows > 0).sum(axis=1) <= 33)             # at most the 33 cells within 2 cells
            assert np.allclose(rows.max(axis=1), 1.0)
            assert np.all(c["weights"][~c["matched"]] == 0)
    assert 0 < flips < 12


def test_varied_frames_option():
    """Default = fixed sweep, unchanged; frames_dir=s.VARIED_FRAMES draws from the varied planes."""
    kidneys = ["701R", "418L"]
    old, same = s.TrainingSampler(kidneys, seed=3), s.TrainingSampler(kidneys, seed=3, frames_dir=s.FRAMES)
    varied = s.TrainingSampler(kidneys, seed=3, frames_dir=s.VARIED_FRAMES)
    planes = []
    for step in range(12):
        a, b, c = old(step), same(step), varied(step)
        assert 0 <= a["plane"] < 11 and a["plane"] == b["plane"] and np.array_equal(a["us"], b["us"])
        assert c["kidney"] == a["kidney"]
        planes.append(c["plane"])
        stored = np.load(s.VARIED_FRAMES / f"{c['kidney']}.npz")
        assert 0 <= c["plane"] < len(stored["images"])
        # the ground-truth pose is the reference transform times the stored frame geometry
        expected = g.reference_transform(c["kidney"]) @ s.frame_to_us(stored["pixel_to_world"][c["plane"]])
        assert np.allclose(c["frame_to_ct"], expected)
        # without augmentation the example is the stored frame (same fan, same picture after normalising)
        plain = varied.example(c["kidney"], c["plane"], "positive", np.random.default_rng(0), augment=False)
        assert np.array_equal(plain["valid"], stored["valid"][c["plane"]])
        assert np.array_equal(plain["us"], s.n.normalise_us(stored["images"][c["plane"]], stored["valid"][c["plane"]]))
    assert max(planes) >= 11, "the varied sampler never left the first 11 planes"


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} sampler checks passed.")
