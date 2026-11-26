"""
Checks for src/ctus/markova/pose.py (build step 3).

  1. batched Kabsch equals Liam's rigid fit and never returns a reflection
  2. random triples have three distinct indices
  3. exact planar matches (one frame) recover a planted pose to numerical precision
  4. 60% outliers: the planted pose is still recovered
  5. degenerate inputs fail explicitly: collinear matches, too few matches, all outliers
  6. duplicated CT targets count once
  7. pose_error measures a known rotation and shift

Run from the project root:
    .venv/bin/python tests/test_pose.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import pose as p
from ctus.registration import estimate_landmark_transform


def random_pose(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return p.as_matrix(q, rng.uniform(-300, 300, 3))


def frame_points(rng, count):
    """Points on a frame (z = 0), like descriptor-cell centres of a 16 x 16 grid at 10 mm."""
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16)), -1).reshape(-1, 2) * 10.0 - 75
    chosen = grid[rng.choice(len(grid), count, replace=False)]
    return np.column_stack([chosen, np.zeros(count)])


def apply(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def test_kabsch_matches_liam_and_no_reflection():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(20, 3)) * 30
    target = apply(random_pose(rng), source) + rng.normal(size=(20, 3))
    rotation, translation = p.kabsch(source, target)
    liam = estimate_landmark_transform(source, target, model="rigid", landmark_indices=None)
    assert np.allclose(p.as_matrix(rotation, translation), liam, atol=1e-9)
    mirrored = source * [1, 1, -1]
    rotation, _ = p.kabsch(source, mirrored)
    assert np.isclose(np.linalg.det(rotation), 1)


def test_random_triples_are_distinct():
    triples = p._random_triples(7, 50_000, np.random.default_rng(1))
    assert (triples[:, 0] != triples[:, 1]).all() and (triples[:, 1] != triples[:, 2]).all()
    assert (triples[:, 0] != triples[:, 2]).all() and triples.min() >= 0 and triples.max() <= 6


def test_exact_planar_matches_recover_pose():
    rng = np.random.default_rng(2)
    for _ in range(5):
        truth = random_pose(rng)
        source = frame_points(rng, 120)
        result = p.ransac_pose(source, apply(truth, source), rng)
        assert result["success"] and result["inliers"].all()
        assert np.allclose(p.as_matrix(result["rotation"], result["translation"]), truth, atol=1e-6)


def test_outliers_are_rejected():
    rng = np.random.default_rng(3)
    truth = random_pose(rng)
    source = frame_points(rng, 120)
    target = apply(truth, source)
    wrong = rng.choice(120, 72, replace=False)                    # 60% outliers
    target[wrong] += rng.uniform(30, 150, (72, 3)) * rng.choice([-1, 1], (72, 3))
    result = p.ransac_pose(source, target, rng)
    assert result["success"]
    angle, distance = p.pose_error(p.as_matrix(result["rotation"], result["translation"]), truth, [0, 0, 0])
    assert angle < 1e-6 and distance < 1e-6
    assert not result["inliers"][wrong].any()


def test_degenerate_inputs_fail():
    rng = np.random.default_rng(4)
    truth = random_pose(rng)
    line = np.column_stack([np.arange(30) * 5.0, np.zeros(30), np.zeros(30)])
    assert not p.ransac_pose(line, apply(truth, line), rng)["success"]
    few = frame_points(rng, 5)
    assert not p.ransac_pose(few, apply(truth, few), rng)["success"]
    source = frame_points(rng, 60)
    nonsense = rng.uniform(-300, 300, (60, 3))
    result = p.ransac_pose(source, nonsense, rng)
    assert not result["success"], "pure noise must not give a pose"


def test_duplicate_targets_count_once():
    rng = np.random.default_rng(5)
    truth = random_pose(rng)
    source = frame_points(rng, 4)
    target = apply(truth, source)
    # 4 genuine matches + the same 4 CT cells matched again from 4 other frames: still only 4 cells
    source2 = np.vstack([source, source + [0, 0, 1e-3]])
    target2 = np.vstack([target, target])
    ids = np.concatenate([np.arange(4), np.arange(4)])
    assert not p.ransac_pose(source2, target2, rng, target_ids=ids)["success"]


def test_multi_frame_matches_recover_central_pose():
    """Matches from 5 parallel tracked frames, moved into central-frame coordinates, give the
    central frame's pose; with a planted 60% outlier share the pose is still exact."""
    rng = np.random.default_rng(6)
    us_from_central = random_pose(rng)                       # tracking of the central frame
    ct_from_us = random_pose(rng)                            # the unknown registration
    sources, targets = [], []
    for offset in (-10, -5, 0, 5, 10):                       # frames 5 mm apart along elevation
        us_from_frame = us_from_central @ p.as_matrix(np.eye(3), [0, 0, offset])
        points = frame_points(rng, 30)
        sources.append(p.to_central_frame(points, us_from_frame, us_from_central))
        targets.append(apply(ct_from_us @ us_from_frame, points))
    source, target = np.vstack(sources), np.vstack(targets)
    wrong = rng.choice(len(source), int(0.6 * len(source)), replace=False)
    target[wrong] += rng.uniform(30, 150, (len(wrong), 3)) * rng.choice([-1, 1], (len(wrong), 3))
    result = p.ransac_pose(source, target, rng)
    assert result["success"]
    angle, distance = p.pose_error(p.as_matrix(result["rotation"], result["translation"]),
                                   ct_from_us @ us_from_central, [0, 0, 0])
    assert angle < 1e-6 and distance < 1e-6


def test_paper_metrics():
    """Failures count as > 50 / > 50 and never as < 25 / < 25; statistics over found poses only."""
    m = p.paper_metrics([10, 30, 60, np.nan], [5, 10, 5, np.nan])
    assert m["cases"] == 4 and m["poses_found"] == 3
    assert m["under_25"] == 0.25 and m["over_50"] == 0.5
    assert m["rotation"].startswith("33.3 +- ") and m["rotation"].endswith("(30.0)")


def test_pose_error_known_values():
    angle = np.radians(12)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    estimated = p.as_matrix(rotation, [3, 4, 0])
    degrees, distance = p.pose_error(estimated, np.eye(4), [0, 0, 0])
    assert np.isclose(degrees, 12) and np.isclose(distance, 5)
    assert p.success(9.9, 9.9) and not p.success(10.1, 1) and not p.success(1, 10.1)


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} pose checks passed.")
