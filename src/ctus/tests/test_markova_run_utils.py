"""Small CPU checks of essential training/inference geometry and RANSAC."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.models.markova.markova_spatial_loss import MarkovaSpatialCorrespondenceLoss
from ctus.models.markova.markova_run_utils import (
    rigid_ransac, rotation_error_degrees, train_batch,
    us_descriptor_metric_points,
)


def test_ransac_recovers_rigid_pose_with_outliers():
    rng = np.random.default_rng(19)
    source = np.column_stack((rng.uniform(-55, 55, (70, 2)), np.zeros(70)))
    theta = 0.17
    rotation = np.array([[np.cos(theta), 0, np.sin(theta)],
                         [0, 1, 0],
                         [-np.sin(theta), 0, np.cos(theta)]])
    translation = np.array([100., -25., 230.])
    target = source @ rotation.T + translation + rng.normal(0, 0.3, (70, 3))
    target[:12] = rng.uniform(-200, 200, (12, 3))
    answer = rigid_ransac(source, target, iterations=800, seed=13)
    assert answer["success"]
    assert answer["inliers"] >= 55
    expected = np.eye(4)
    expected[:3, :3] = rotation
    expected[:3, 3] = translation
    assert rotation_error_degrees(answer["pose"], expected) < 1
    assert np.linalg.norm(answer["pose"][:3, 3] - translation) < 1


def test_us_metric_grid_centres():
    source = us_descriptor_metric_points((32, 32), (256, 256), 0.75)
    assert source.shape == (1024, 3)
    assert np.allclose(source[0], [-93, -93, 0])
    assert np.allclose(source[-1], [93, 93, 0])


class TinyUS(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 32, 1)

    def forward(self, x):
        return F.avg_pool2d(self.conv(x), 8)


class TinyCT(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 32, 1)

    def forward(self, x):
        return F.avg_pool3d(self.conv(x), 8)


def test_training_step_updates_models():
    us, ct, matcher = TinyUS(), TinyCT(), MarkovaDualSoftmaxMatcher()
    optimizer = torch.optim.AdamW(
        list(us.parameters()) + list(ct.parameters()) + list(matcher.parameters()),
        lr=1e-3,
    )
    valid_ct = torch.ones((1, 4, 4), dtype=torch.bool)
    valid_ct[:, 0] = False
    valid_us = torch.ones((1, 4, 4), dtype=torch.bool)
    valid_us[:, -1, -1] = False

    batch = {
        "inputs": {"us": torch.randn(1, 1, 32, 32),
                   "ct": torch.randn(1, 1, 32, 32, 32)},
        "targets": {"valid_us_cells": valid_us,
                    "valid_correspondences": valid_ct & valid_us,
                    "ct_patch_voxels_ijk": torch.rand(1, 4, 4, 3) * 30},
        "metadata": {"ct_spacing_ijk_mm": torch.tensor([[0.75, 0.75, 1.2]])},
    }
    old = us.conv.weight.detach().clone()
    result = train_batch(batch, us, ct, matcher,
                         MarkovaSpatialCorrespondenceLoss(beta=0.25),
                         torch.device("cpu"), optimizer=optimizer)
    assert np.isfinite(result["loss"])
    assert result["matched"] == 11
    assert result["valid_us"] == 15
    assert not torch.equal(old, us.conv.weight.detach())
