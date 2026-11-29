"""Run from repository root: python -m pytest src/ctus/tests/test_diagnostic_geometry.py -q"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctus.evaluation.diagnostic_geometry import (
    apply_affine, retrieval_diagnostics, oracle_pose_diagnostics,
)
from ctus.models.markova.markova_run_utils import rigid_ransac, rotation_error_degrees


def test_topk_recall_uses_reference_not_rank_order():
    source = np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]])
    transform = np.eye(4)
    transform[:3, 3] = [100, 200, 300]
    truth = apply_affine(transform, source)
    candidates = np.tile(truth[:, None, :] + np.array([50., 0., 0.]), (1, 10, 1))
    candidates[0, 1, :] = truth[0]
    candidates[1, 5, :] = truth[1]
    # The third US cell is marked outside the original source image and excluded.
    result = retrieval_diagnostics(source, candidates, transform, np.zeros(3),
                                    np.array([True, True, False]))
    assert result["n_eligible"] == 2
    assert result["hits_top1_10mm"] == 0
    assert result["hits_top5_10mm"] == 1
    assert result["hits_top10_10mm"] == 2
    assert result["recall_top10_10mm"] == 1


def test_unreachable_reference_is_not_counted_as_false_match():
    source = np.zeros((1, 3))
    candidates = np.zeros((1, 10, 3))
    result = retrieval_diagnostics(source, candidates, np.eye(4),
                                    np.array([30.]), np.array([True]))
    assert result["n_eligible"] == 0
    assert result["recall_top1_10mm"] is None


def test_oracle_recovers_reference_with_snapped_grid():
    x, y = np.meshgrid(np.linspace(-55, 55, 12), np.linspace(-55, 55, 12))
    source = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    theta = 0.2
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = [45., 22., 300.]
    exact = apply_affine(transform, source)
    # Simulate native CT descriptor-grid quantization <5 mm.
    rounded = np.round(exact / 6) * 6
    distances = np.linalg.norm(rounded - exact, axis=1)
    result = oracle_pose_diagnostics(source, rounded, distances, np.ones(len(source), bool),
                                     transform, rigid_ransac, rotation_error_degrees)
    assert result["oracle_success"], result
    assert result["oracle_rotation_error_deg"] < 5
    assert result["oracle_center_error_mm"] < 10


def test_retrieval_shape_validation():
    with pytest.raises(ValueError, match="Not enough"):
        retrieval_diagnostics(np.zeros((3, 3)), np.zeros((3, 4, 3)), np.eye(4),
                              np.zeros(3), np.ones(3, bool))
