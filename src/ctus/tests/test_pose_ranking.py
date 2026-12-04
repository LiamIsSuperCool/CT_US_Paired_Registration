"""Experiment 8: real-world geometry, rigid poses, ranking and gradient checks."""

import numpy as np
import pytest
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ctus.models.markova.markova_pose_ranking import (
    descriptor_uv_to_metric, make_candidate_poses, pose_ranking_loss,
    pose_to_ct_voxels,
)
from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.models.markova.markova_spatial_loss import MarkovaSpatialCorrespondenceLoss
from ctus.models.markova.markova_run_utils import train_batch


def test_poses_are_proper_rigid_transforms_and_never_reflections():
    reference = torch.eye(4, dtype=torch.float64)
    poses = make_candidate_poses(reference, count=12)
    assert poses.shape == (12, 4, 4)
    for pose in poses:
        torch.testing.assert_close(pose[:3, :3].T @ pose[:3, :3], torch.eye(3, dtype=torch.float64))
        assert torch.det(pose[:3, :3]).item() == pytest.approx(1, abs=1e-10)
    mirror = reference.clone()
    mirror[0, 0] = -1.0
    with pytest.raises(ValueError, match="reflection forbidden"):
        make_candidate_poses(mirror)


def test_pixel_metric_and_world_to_ct_voxel_geometry():
    uv = torch.tensor([[3.5, 3.5], [27.5, 27.5]], dtype=torch.float64)
    mm = descriptor_uv_to_metric(uv, (32, 32), 0.75)
    torch.testing.assert_close(mm, torch.tensor([[-9., -9., 0.], [9., 9., 0.]], dtype=torch.float64))
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, 3] = torch.tensor([100., 40., 60.], dtype=torch.float64)
    affine = torch.diag(torch.tensor([0.5, 0.5, 2., 1.], dtype=torch.float64))
    voxel = pose_to_ct_voxels(mm, pose, affine)
    torch.testing.assert_close(voxel, torch.tensor([[182., 62., 30.], [218., 98., 30.]], dtype=torch.float64))


def _toy_pose_case():
    # 4x4 US cells at z=15.5 mm, reference CT centres separated by 8 mm.
    u, v = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="xy")
    uv = torch.stack((u.reshape(-1) * 8 + 3.5, v.reshape(-1) * 8 + 3.5), -1).float()
    reference = torch.eye(4, dtype=torch.float64)
    reference[:3, 3] = torch.tensor([15.5, 15.5, 15.5], dtype=torch.float64)
    source = descriptor_uv_to_metric(uv.double(), (32, 32), 1.0)
    targets = pose_to_ct_voxels(source, reference, torch.eye(4, dtype=torch.float64)).float()
    coords = torch.arange(8) * 8 + 3.5
    i, j, k = torch.meshgrid(coords, coords, coords, indexing="ij")
    centres = torch.stack((i.reshape(-1), j.reshape(-1), k.reshape(-1)), -1)
    # Give descriptors a unique location-dependent code, but keep differentiable.
    torch.manual_seed(13)
    us = torch.randn(1, 16, 8, requires_grad=True)
    ct = torch.randn(1, len(centres), 8, requires_grad=True)
    return us, ct, uv, centres, targets, reference


def test_pose_ranking_has_valid_common_anchors_and_gradient_flow():
    us, ct, uv, centres, targets, reference = _toy_pose_case()
    negatives = make_candidate_poses(reference, count=12, generator=torch.Generator().manual_seed(1))
    loss, stats = pose_ranking_loss(
        us, ct, uv, centres, torch.ones(16, dtype=torch.bool),
        targets, reference, torch.eye(4, dtype=torch.float64),
        torch.ones(3), image_shape_hw=(32, 32), pixel_spacing_mm=1.0,
        candidate_poses=negatives, max_anchors=16, min_common_anchors=4,
    )
    assert stats["pose_comparisons"] >= 2
    assert torch.isfinite(loss)
    loss.backward()
    assert us.grad is not None and us.grad.abs().sum() > 0
    assert ct.grad is not None and ct.grad.abs().sum() > 0


def test_geometry_mismatch_is_rejected():
    us, ct, uv, centres, targets, reference = _toy_pose_case()
    shifted_targets = targets + 10.0
    with pytest.raises(ValueError, match="geometry disagree"):
        pose_ranking_loss(
            us, ct, uv, centres, torch.ones(16, dtype=torch.bool),
            shifted_targets, reference, torch.eye(4, dtype=torch.float64),
            torch.ones(3), image_shape_hw=(32, 32), pixel_spacing_mm=1.0,
            candidate_poses=make_candidate_poses(reference, count=2),
            max_anchors=16, min_common_anchors=4,
        )


class TinyUS(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 1)
    def forward(self, x):
        return F.avg_pool2d(self.conv(x), 8)


class TinyCT(nn.Module):
    output_stride = 8
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 8, 1)
    def forward(self, x):
        return F.avg_pool3d(self.conv(x), 8)


def test_full_training_step_with_pose_loss_updates_encoders():
    torch.manual_seed(4)
    us_net, ct_net, matcher = TinyUS(), TinyCT(), MarkovaDualSoftmaxMatcher()
    optimizer = torch.optim.AdamW([*us_net.parameters(), *ct_net.parameters(),
                                   *matcher.parameters()], lr=1e-3)
    _, _, uv, _, reference_targets, pose = _toy_pose_case()
    batch = {
        "inputs": {
            "us": torch.randn(1, 1, 32, 32),
            "ct": torch.randn(1, 2, 1, 32, 32, 32),
            "ct_negative": torch.randn(1, 1, 32, 32, 32),
        },
        "targets": {
            "valid_us_cells": torch.ones((1, 4, 4), dtype=torch.bool),
            "valid_correspondences": torch.ones((1, 4, 4), dtype=torch.bool),
            "ct_volume_voxels_ijk": reference_targets.reshape(1, 4, 4, 3),
            "reference_frame_to_ct_world": pose[None],
            "us_cell_centres_uv": uv.reshape(1, 4, 4, 2),
        },
        "metadata": {
            "ct_patch_starts_ijk": torch.tensor([[[0, 0, 0], [24, 0, 0]]]),
            "ct_negative_start_ijk": torch.tensor([[160, 0, 0]]),
            "ct_spacing_ijk_mm": torch.ones((1, 3)),
            "ct_affine": torch.eye(4, dtype=torch.float64)[None],
            "us_pixel_spacing_mm": torch.tensor([1.0]),
            "sample_path": ["synthetic.npz"],
        },
    }
    before = us_net.conv.weight.detach().clone()
    results = train_batch(
        batch, us_net, ct_net, matcher,
        MarkovaSpatialCorrespondenceLoss(beta=0.25),
        torch.device("cpu"), optimizer=optimizer, max_us_cells=16,
        max_negative_ct_cells=16, contrastive_weight=0.2,
        pose_weight=0.5, pose_count=12,
        pose_translation_mm=20.0, pose_rotation_deg=20.0,
        pose_max_anchors=16,
    )
    assert np.isfinite(results["loss"])
    assert results["pose_loss"] is not None
    assert results["pose_comparisons"] >= 1
    assert not torch.equal(before, us_net.conv.weight.detach())
    assert torch.isfinite(ct_net.conv.weight.grad).all()


def test_correct_whole_plane_features_outscore_incorrect_ones():
    # Build an exactly matched descriptor codebook as an easy upper-bound task.
    # Ranking should be easier when the *entire* plane is consistent with CT.
    _, _, uv, centres, targets, reference = _toy_pose_case()
    positive_indices = torch.cdist(targets[None], centres[None]).squeeze(0).argmin(dim=1)
    ct_features = torch.eye(len(centres))[None]
    matching_us = ct_features[:, positive_indices].clone()
    mismatched_us = matching_us.roll(5, dims=1)
    kwargs = dict(
        us_cell_uv=uv, ct_centres_ijk=centres,
        valid_correspondences=torch.ones(16, dtype=torch.bool),
        reference_targets_ijk=targets,
        reference_frame_to_ct_world=reference,
        ct_affine=torch.eye(4, dtype=torch.float64),
        ct_spacing_ijk_mm=torch.ones(3),
        image_shape_hw=(32, 32), pixel_spacing_mm=1.0,
        candidate_poses=make_candidate_poses(reference, count=12, generator=torch.Generator().manual_seed(1)),
        max_anchors=16, min_common_anchors=4,
    )
    accurate_loss, accurate_stats = pose_ranking_loss(matching_us, ct_features, **kwargs)
    incorrect_loss, _ = pose_ranking_loss(mismatched_us, ct_features, **kwargs)
    assert accurate_stats["pose_comparisons"] > 0
    assert accurate_stats["pose_correct_fraction"] >= 0.5
    assert accurate_loss < incorrect_loss
