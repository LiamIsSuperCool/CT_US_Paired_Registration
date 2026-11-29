"""CPU-only tests for organ-agnostic top-k correspondence pose recovery."""
import numpy as np
import pytest

from ctus.evaluation.geometry_topk import grouped_topk_ransac


def synthetic_problem(n=80, k=5, seed=41):
    rng = np.random.default_rng(seed)
    source = np.column_stack((rng.uniform(-65, 65, (n, 2)), np.zeros(n)))
    theta = 0.29
    rotation = np.array([
        [np.cos(theta), 0., np.sin(theta)],
        [0., 1., 0.],
        [-np.sin(theta), 0., np.cos(theta)],
    ])
    translation = np.array([120., -25., 210.])
    correct = source @ rotation.T + translation + rng.normal(0., 0.3, (n, 3))
    candidate_ct = rng.uniform(-200, 300, (n, k, 3))
    candidate_ct[:, 1] = correct  # Correct anatomy appears at rank 2, not rank 1.
    candidate_ids = np.arange(n * k, dtype=np.int64).reshape(n, k)
    log_scores = np.tile(np.arange(k, dtype=np.float64) * -1., (n, 1))
    return source, candidate_ct, candidate_ids, log_scores, rotation, translation


def test_recovers_correct_pose_even_when_top1_is_wrong():
    source, ct, ids, scores, rotation, translation = synthetic_problem()
    result = grouped_topk_ransac(source, ct, ids, scores, seed=17, iterations=160)
    assert result["success"], result["reason"]
    assert result["inliers"] >= 75
    assert np.linalg.norm(result["pose"][:3, 3] - translation) < 1.0
    assert np.allclose(result["pose"][:3, :3], rotation, atol=0.015)
    assert np.all(result["candidate_ranks"] == 1)
    assert np.linalg.det(result["pose"][:3, :3]) > 0.9999


def test_consensus_disallows_multiple_us_points_from_same_ct_descriptor():
    source, ct, ids, scores, _, _ = synthetic_problem(n=40, seed=43)
    # Simulate many US descriptors all pointing at the same CT descriptor.
    # This should never count as 40 independent inliers.
    ct[:, 0] = np.array([120., -25., 210.])
    ids[:, 0] = 123456
    result = grouped_topk_ransac(source, ct, ids, scores, seed=17, iterations=200)
    assert result["success"]
    assert result["inliers"] >= 35
    unique_inlier_ct = ids[np.arange(len(source)), result["candidate_ranks"]][result["inlier_mask"]]
    assert len(np.unique(unique_inlier_ct)) == result["inliers"]


def test_repeatable_with_fixed_seed():
    source, ct, ids, scores, _, _ = synthetic_problem(seed=50)
    a = grouped_topk_ransac(source, ct, ids, scores, seed=8, iterations=130)
    b = grouped_topk_ransac(source, ct, ids, scores, seed=8, iterations=130)
    assert a["success"] and b["success"]
    np.testing.assert_allclose(a["pose"], b["pose"], atol=0, rtol=0)
    np.testing.assert_array_equal(a["candidate_ranks"], b["candidate_ranks"])


def test_returns_failure_for_uninformative_candidate_geometry():
    source = np.column_stack((np.arange(20) * 8., np.arange(20) * 5., np.zeros(20)))
    # All target descriptors share a single CT location, no rigid fit possible.
    ct = np.zeros((20, 5, 3))
    ids = np.zeros((20, 5), dtype=np.int64)
    scores = np.zeros((20, 5))
    result = grouped_topk_ransac(source, ct, ids, scores, iterations=50)
    assert not result["success"]
    assert result["pose"] is None


def test_rejects_mismatched_inputs():
    source, ct, ids, scores, _, _ = synthetic_problem()
    with pytest.raises(ValueError, match="must agree"):
        grouped_topk_ransac(source, ct, ids[:, :-1], scores)
    with pytest.raises(ValueError, match="Invalid geometric"):
        grouped_topk_ransac(source, ct, ids, scores, iterations=0)
