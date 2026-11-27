"""Unit checks for training-only two-patch supervision; no TRUSTED files needed."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ctus.data.paired_dataset import MultiPatchRegistrationDataset
from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.models.markova.markova_spatial_loss import (
    MarkovaSpatialCorrespondenceLoss, multi_patch_spatial_target_weights,
)
from ctus.models.markova.markova_run_utils import train_batch, unique_ct_centres


def test_greedy_patch_selection_adds_new_coverage():
    grid = {
        "patch_shape": (16, 16, 16),
        "patches": [
            {"start_voxel": (0, 0, 0)},
            {"start_voxel": (8, 0, 0)},
            {"start_voxel": (16, 0, 0)},
        ],
    }
    points = np.array([[1, 1, 1], [6, 1, 1], [18, 1, 1], [23, 1, 1]])
    second, initial, additional = MultiPatchRegistrationDataset._select_secondary_patch(
        points, np.ones(4, dtype=bool), (0, 0, 0), grid,
    )
    assert second["start_voxel"] == (8, 0, 0)
    assert initial == 2
    assert additional == 2


def test_union_world_coordinates_and_sink():
    targets = torch.tensor([[[3.5, 3.5, 3.5], [35.5, 3.5, 3.5], [100., 0., 0.]]])
    centres = torch.tensor([[3.5, 3.5, 3.5], [35.5, 3.5, 3.5]])
    valid = torch.tensor([[True, True, False]])
    weights = multi_patch_spatial_target_weights(
        targets, valid, centres, beta=0.25,
        ct_spacing_ijk_mm=torch.ones(1, 3),
    )
    assert weights.shape == (1, 4, 3)
    torch.testing.assert_close(weights[0, 0, 0], torch.tensor(1.0))
    torch.testing.assert_close(weights[0, 1, 1], torch.tensor(1.0))
    assert weights[0, 2].tolist() == [0.0, 0.0, 1.0]
    assert weights[0, 0, 2] == 0


def test_deduplicates_overlapping_locations():
    centres = torch.tensor([[3.5, 3.5, 3.5], [11.5, 3.5, 3.5],
                            [11.5, 3.5, 3.5], [19.5, 3.5, 3.5]])
    assert unique_ct_centres(centres).tolist() == [0, 1, 3]


class _TinyUS(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 1)

    def forward(self, image):
        return F.avg_pool2d(self.conv(image), 8)


class _TinyCT(nn.Module):
    output_stride = 8

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 4, 1)

    def forward(self, image):
        return F.avg_pool3d(self.conv(image), 8)


def test_two_patch_training_step_has_gradients():
    torch.manual_seed(91)
    us_encoder, ct_encoder, matcher = _TinyUS(), _TinyCT(), MarkovaDualSoftmaxMatcher()
    params = list(us_encoder.parameters()) + list(ct_encoder.parameters()) + list(matcher.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    targets = torch.zeros(1, 4, 4, 3)
    targets[..., :] = torch.tensor([3.5, 3.5, 3.5])
    targets[:, 2:, :, :] = torch.tensor([35.5, 3.5, 3.5])
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    valid[:, 0, 0] = False
    batch = {
        "inputs": {
            "us": torch.randn(1, 1, 32, 32),
            "ct": torch.randn(1, 2, 1, 32, 32, 32),
        },
        "targets": {
            "valid_us_cells": torch.ones(1, 4, 4, dtype=torch.bool),
            "valid_correspondences": valid,
            "ct_volume_voxels_ijk": targets,
        },
        "metadata": {
            "ct_patch_starts_ijk": torch.tensor([[[0, 0, 0], [24, 0, 0]]]),
            "ct_spacing_ijk_mm": torch.tensor([[1., 1., 1.]]),
            "sample_path": ["synthetic.npz"],
        },
    }
    before = ct_encoder.conv.weight.detach().clone()
    result = train_batch(
        batch, us_encoder, ct_encoder, matcher,
        MarkovaSpatialCorrespondenceLoss(beta=0.25, distance_unit="mm"),
        torch.device("cpu"), optimizer=optimizer, max_us_cells=8,
    )
    assert np.isfinite(result["loss"])
    assert result["valid_us"] == 16
    assert result["matched"] > 0
    assert not torch.equal(before, ct_encoder.conv.weight.detach())
    assert us_encoder.conv.weight.grad is not None
    assert ct_encoder.conv.weight.grad is not None
    assert matcher.sink_score.grad is not None
