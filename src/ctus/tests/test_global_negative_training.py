"""Experiment 3 tests: physically safe CT negatives and differentiable InfoNCE."""

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from ctus.data.global_negative_dataset import (
    FullVolumeNegativeRegistrationDataset, point_to_patch_box_distances_mm,
)
from ctus.models.markova.markova_contrastive_loss import global_ct_negative_contrastive_loss
from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.models.markova.markova_spatial_loss import MarkovaSpatialCorrespondenceLoss
from ctus.models.markova.markova_run_utils import train_batch


def test_physical_box_distances_are_exact_for_axis_aligned_grid():
    points = np.array([[4., 4., 4.], [19., 4., 4.], [29., 4., 4.]])
    result = point_to_patch_box_distances_mm(points, [0, 0, 0], [16, 16, 16], [2, 1, 1])
    np.testing.assert_allclose(result, [0, 8, 28])


def test_safety_rejects_nearby_negative_ct_crops():
    grid = {"patch_shape": (16, 16, 16), "patches": [
        {"start_voxel": (0, 0, 0)}, {"start_voxel": (32, 0, 0)},
        {"start_voxel": (64, 0, 0)},
    ]}
    candidates = FullVolumeNegativeRegistrationDataset._eligible_negative_patches(
        points_ijk=np.array([[4, 4, 4], [36, 4, 4], [1000, 1000, 1000]]),
        valid_us=np.array([True, True, False]), grid=grid,
        spacing_ijk_mm=np.array([1, 1, 1]), exclusion_margin_mm=20,
    )
    assert [c[0]["start_voxel"] for c in candidates] == [(64, 0, 0)]
    assert candidates[0][1] == pytest.approx(28.0)


def test_validation_negative_sampling_is_reproducible():
    candidates = [({"start_voxel": (x, 0, 0)}, float(x)) for x in range(20, 80, 4)]
    a = FullVolumeNegativeRegistrationDataset._choose_negative_patch(candidates, "record.npz", False, "mixed")
    b = FullVolumeNegativeRegistrationDataset._choose_negative_patch(candidates, "record.npz", False, "mixed")
    assert a == b


def test_contrastive_loss_favors_correct_anatomical_features_and_backpropagates():
    us = torch.tensor([[[1., 0.]]], requires_grad=True)
    pos = torch.tensor([[[1., 0.], [0., 1.]]], requires_grad=True)
    negative = torch.tensor([[[0., 1.], [-1., 0.]]], requires_grad=True)
    kwargs = dict(
        reference_ct_voxels_ijk=torch.tensor([[[3.5, 3.5, 3.5]]]),
        positive_ct_centres_ijk=torch.tensor([[3.5, 3.5, 3.5], [11.5, 3.5, 3.5]]),
        negative_ct_centres_ijk=torch.tensor([[100., 3.5, 3.5], [108., 3.5, 3.5]]),
        valid_positive=torch.tensor([[True]]),
        ct_spacing_ijk_mm=torch.ones(1, 3),
    )
    loss, n = global_ct_negative_contrastive_loss(us, pos, negative, **kwargs)
    wrong_us = torch.tensor([[[0., 1.]]])
    wrong_loss, _ = global_ct_negative_contrastive_loss(wrong_us, pos.detach(), negative.detach(), **kwargs)
    assert n == 1
    assert loss < wrong_loss
    loss.backward()
    assert us.grad is not None and torch.isfinite(us.grad).all()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    assert negative.grad is not None and torch.isfinite(negative.grad).all()


def test_contrastive_safety_rejects_false_negative():
    with pytest.raises(ValueError, match="ambiguous"):
        global_ct_negative_contrastive_loss(
            torch.randn(1, 1, 4), torch.randn(1, 1, 4), torch.randn(1, 1, 4),
            torch.tensor([[[3.5, 3.5, 3.5]]]), torch.tensor([[3.5, 3.5, 3.5]]),
            torch.tensor([[5., 3.5, 3.5]]), torch.tensor([[True]]), torch.ones(1, 3),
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


def test_training_step_updates_both_encoders_and_matcher():
    torch.manual_seed(3)
    us, ct, matcher = TinyUS(), TinyCT(), MarkovaDualSoftmaxMatcher()
    optim = torch.optim.AdamW(list(us.parameters()) + list(ct.parameters()) +
                               list(matcher.parameters()), lr=1e-3)
    targets = torch.zeros(1, 4, 4, 3)
    targets[...] = torch.tensor([3.5, 3.5, 3.5])
    targets[:, 2:, :, :] = torch.tensor([35.5, 3.5, 3.5])
    batch = {
        "inputs": {
            "us": torch.randn(1, 1, 32, 32),
            "ct": torch.randn(1, 2, 1, 32, 32, 32),
            "ct_negative": torch.randn(1, 1, 32, 32, 32),
        },
        "targets": {
            "valid_us_cells": torch.ones((1, 4, 4), dtype=torch.bool),
            "valid_correspondences": torch.ones((1, 4, 4), dtype=torch.bool),
            "ct_volume_voxels_ijk": targets,
        },
        "metadata": {
            "ct_patch_starts_ijk": torch.tensor([[[0, 0, 0], [24, 0, 0]]]),
            "ct_negative_start_ijk": torch.tensor([[160, 0, 0]]),
            "ct_spacing_ijk_mm": torch.ones(1, 3),
            "sample_path": ["synthetic.npz"],
        }
    }
    old = ct.conv.weight.detach().clone()
    result = train_batch(
        batch, us, ct, matcher, MarkovaSpatialCorrespondenceLoss(beta=0.25),
        torch.device("cpu"), optimizer=optim, max_us_cells=8,
        max_negative_ct_cells=8, contrastive_weight=0.2,
    )
    assert np.isfinite(result["loss"])
    assert np.isfinite(result["spatial_loss"])
    assert np.isfinite(result["contrastive_loss"])
    assert result["contrastive_anchors"] > 0
    assert not torch.equal(old, ct.conv.weight.detach())
    assert us.conv.weight.grad is not None
    assert matcher.sink_score.grad is not None


def test_dataset_returns_extra_real_ct_crop_without_modifying_positive_inputs(monkeypatch):
    """Contract test for the new dataset branch, using an in-memory fake CT."""
    import ctus.data.global_negative_dataset as mod
    from ctus.data.paired_dataset import MultiPatchRegistrationDataset

    def original_two_patches(_self, _index):
        return {
            "inputs": {
                "us": torch.zeros(1, 32, 32),
                "ct": torch.zeros(2, 1, 32, 32, 32),
            },
            "targets": {
                "ct_volume_voxels_ijk": torch.tensor([[[3.5, 3.5, 3.5], [35.5, 3.5, 3.5]]]),
                "valid_us_cells": torch.tensor([True, True]),
            },
            "metadata": {
                "sample_path": "001R/synthetic.npz",
                "ct_spacing_ijk_mm": torch.ones(3),
                "ct_affine": torch.eye(4, dtype=torch.float64),
            },
        }

    class FakeCT:
        shape = (256, 128, 128)

    grid = {
        "patch_shape": (32, 32, 32),
        "patches": [{"start_voxel": (start, 0, 0)} for start in (0, 32, 64, 128, 192)],
    }
    monkeypatch.setattr(MultiPatchRegistrationDataset, "__getitem__", original_two_patches)
    monkeypatch.setattr(mod.FullVolumeNegativeRegistrationDataset, "_reference_for", lambda *a: None)
    monkeypatch.setattr(mod.FullVolumeNegativeRegistrationDataset, "_ct_for", lambda *a: (FakeCT(), {}))
    monkeypatch.setattr(mod, "generate_ct_patch_grid", lambda *a, **k: grid)
    monkeypatch.setattr(mod, "extract_ct_patch", lambda *a, **k: {"image": np.zeros((32, 32, 32), dtype=np.float32)})
    data = mod.FullVolumeNegativeRegistrationDataset(
        [{"patient_id": "001", "kidney_id": "001R", "sample_path": "001R/synthetic.npz"}],
        "/tmp", "/tmp", negative_patch_shape=(32, 32, 32),
        exclusion_margin_mm=25, random_negatives=False,
    )
    first = data[0]
    second = data[0]
    assert first["inputs"]["ct"].shape == (2, 1, 32, 32, 32)
    assert first["inputs"]["ct_negative"].shape == (1, 32, 32, 32)
    assert first["metadata"]["negative_closest_reference_mm"] >= 25
    assert torch.equal(first["metadata"]["ct_negative_start_ijk"],
                       second["metadata"]["ct_negative_start_ijk"])
