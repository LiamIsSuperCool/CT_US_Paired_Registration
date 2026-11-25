"""
Phantom checks for src/ctus/markova/geometry.py: known transforms must be recovered exactly.

Run from the project root (plain Python, or pytest if installed):
    .venv/bin/python tests/test_geometry.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import geometry as g


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def rigid(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def test_voxel_world_round_trip_with_anisotropic_oblique_affine():
    rng = np.random.default_rng(0)
    affine = rigid(random_rotation(rng), [12.5, -40.0, 600.0]) @ np.diag([0.75, 0.75, 1.2, 1.0])
    affine[:3, :3] = affine[:3, :3] @ np.diag([-1, 1, 1])          # a flipped axis, as in real headers
    voxels = rng.uniform(0, 500, size=(100, 3))
    assert np.allclose(g.world_to_voxel(affine, g.voxel_to_world(affine, voxels)), voxels)
    # voxel (1, 0, 0) is one column of the affine away from voxel (0, 0, 0)
    step = g.voxel_to_world(affine, [[1, 0, 0]]) - g.voxel_to_world(affine, [[0, 0, 0]])
    assert np.isclose(np.linalg.norm(step), 0.75)


def test_rigid_fit_recovers_known_transform_and_is_explicit():
    rng = np.random.default_rng(1)
    truth = rigid(random_rotation(rng), rng.uniform(-300, 300, 3))
    us = rng.uniform(-60, 60, size=(7, 3))
    ct = g.apply(truth, us)
    fitted = g.fit_rigid(us, ct)                      # uses only the 6 surface landmarks
    assert np.allclose(fitted, truth, atol=1e-8)
    assert np.allclose(g.scale_of(fitted), 1)
    # the pelvis (not used in the fit) is mapped correctly too
    assert np.allclose(g.apply(fitted, us[[g.PELVIS]]), ct[[g.PELVIS]])


def test_similarity_fit_recovers_scale():
    rng = np.random.default_rng(2)
    truth = rigid(random_rotation(rng), [5, 6, 7]) @ np.diag([1.1, 1.1, 1.1, 1.0])
    us = rng.uniform(-60, 60, size=(7, 3))
    fitted = g.fit_similarity(us, g.apply(truth, us))
    assert np.allclose(g.scale_of(fitted), 1.1)


def test_rotation_angle():
    angle = np.radians(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    assert np.isclose(g.rotation_angle_degrees(rotation), 30)


def test_icp_recovers_small_offset():
    rng = np.random.default_rng(3)
    fixed = rng.normal(size=(2000, 3)) * [50, 30, 20]                # an ellipsoid-like cloud
    small = rigid(np.eye(3), [3.0, -2.0, 1.0])                       # 3.7 mm off
    moving = g.apply(np.linalg.inv(small), fixed)
    found = g.rigid_icp(moving, fixed, np.eye(4))
    assert np.abs(g.apply(found, moving) - fixed).max() < 0.5


def test_snapping_to_ct_cells():
    affine = np.diag([-1.25, -1.25, 1.25, 1.0])
    affine[:3, 3] = [100, 50, -20]
    shape = np.array([80, 80, 40])
    # the centre of cell (2, 3, 1) is voxel (19.5, 27.5, 11.5)
    centre = g.apply(affine, [[19.5, 27.5, 11.5]])
    nudged = centre + [[4.9, -4.9, 4.9]]                              # still inside that cell
    snapped, ids, inside = g.snap_to_ct_cells(nudged, affine, shape)
    assert inside.all() and np.allclose(snapped, centre)
    assert np.linalg.norm(snapped - nudged) < np.sqrt(3) * 5          # at most half a cell diagonal
    # a half-cell phase moves the centres by 4 voxels = 5 mm
    shifted, _, _ = g.snap_to_ct_cells(centre, affine, shape, phase=(4, 4, 4))
    assert np.isclose(np.linalg.norm(shifted - centre), np.sqrt(3) * 5)
    outside = g.apply(affine, [[-3.0, 5, 5]])
    assert not g.snap_to_ct_cells(outside, affine, shape)[2][0]


def test_folds_match_readme_counts():
    folds = g.read_folds()
    assert [len(folds[f]) for f in range(1, 6)] == [12, 10, 13, 12, 12]
    assert len(set(g.all_kidneys())) == 59


if __name__ == "__main__":
    tests = [(name, test) for name, test in sorted(globals().items()) if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} geometry checks passed.")
