"""Run: python -m pytest tests/test_markova_spatial_loss.py -q"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.native_registration.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.native_registration.markova_spatial_loss import (
    MarkovaSpatialCorrespondenceLoss,
    ct_descriptor_centres_ijk,
    patch_spatial_target_weights,
)


def test_flattening_and_centres():
    x = ct_descriptor_centres_ijk((2, 2, 3), stride=8)
    assert x.shape == (12, 3)
    torch.testing.assert_close(x[0], torch.tensor([3.5, 3.5, 3.5]))
    torch.testing.assert_close(x[1], torch.tensor([11.5, 3.5, 3.5]))
    torch.testing.assert_close(x[3], torch.tensor([3.5, 11.5, 3.5]))
    torch.testing.assert_close(x[6], torch.tensor([3.5, 3.5, 11.5]))


def test_valid_location_exponential_weights():
    target = torch.tensor([[[3.5, 3.5, 3.5]]])
    valid = torch.tensor([[True]])
    weights = patch_spatial_target_weights(
        target, valid, (1, 1, 2), beta=0.5, distance_unit="grid"
    )
    assert weights.shape == (1, 2, 3)
    torch.testing.assert_close(weights[0, 0, :2], torch.tensor([1.0, torch.exp(torch.tensor(-0.5))]))
    assert weights[0, 0, 2] == 0
    assert torch.all(weights[0, 1] == 0)


def test_outside_patch_targets_sink_only():
    target = torch.tensor([[[100.0, 100.0, 100.0]]])
    valid = torch.tensor([[False]])
    weights = patch_spatial_target_weights(
        target, valid, (1, 1, 2), beta=0.5, distance_unit="grid"
    )
    torch.testing.assert_close(weights[0, 0], torch.tensor([0.0, 0.0, 1.0]))
    assert torch.all(weights[0, 1] == 0)


def test_anisotropic_spacing_changes_physical_weights():
    target = torch.tensor([[[3.5, 3.5, 3.5]]])
    valid = torch.tensor([[True]])
    weights = patch_spatial_target_weights(
        target, valid, (2, 1, 1), beta=0.25, distance_unit="mm",
        ct_spacing_ijk_mm=torch.tensor([0.75, 0.75, 1.2]),
    )
    torch.testing.assert_close(weights[0, 0, 0], torch.tensor(1.0))
    torch.testing.assert_close(weights[0, 0, 1], torch.exp(torch.tensor(-0.25 * 8 * 1.2)))


def test_loss_backpropagates_both_networks_and_sink():
    torch.manual_seed(2)
    us = torch.randn(1, 4, 2, 2, requires_grad=True)
    ct = torch.randn(1, 4, 2, 2, 2, requires_grad=True)
    matcher = MarkovaDualSoftmaxMatcher()
    log_a = matcher(us, ct)
    targets = torch.tensor([[[[3.5, 3.5, 3.5], [11.5, 3.5, 3.5]],
                             [[3.5, 11.5, 3.5], [30.0, 30.0, 30.0]]]])
    valid = torch.tensor([[[True, True], [True, False]]])
    criterion = MarkovaSpatialCorrespondenceLoss(beta=0.5, distance_unit="grid")
    loss = criterion(log_a, targets, valid, (2, 2, 2))
    assert torch.isfinite(loss).item()
    loss.backward()
    assert us.grad is not None and torch.isfinite(us.grad).all() and us.grad.abs().sum() > 0
    assert ct.grad is not None and torch.isfinite(ct.grad).all() and ct.grad.abs().sum() > 0
    assert matcher.sink_score.grad is not None and matcher.sink_score.grad.abs() > 0


def test_real_dataset_tensor_shapes_with_synthetic_data():
    # 32x32 US descriptor cells and a 12x12x12 CT patch descriptor grid.
    # This mimics the dimensions of the existing PairedRegistrationDataset.
    torch.manual_seed(3)
    us = torch.randn(1, 4, 32, 32, requires_grad=True)
    ct = torch.randn(1, 4, 12, 12, 12, requires_grad=True)
    matcher = MarkovaDualSoftmaxMatcher()
    log_a = matcher(us, ct)
    targets = torch.rand(1, 32, 32, 3) * 95
    valid = torch.rand(1, 32, 32) > 0.5
    criterion = MarkovaSpatialCorrespondenceLoss()
    loss = criterion(
        log_a, targets, valid, (12, 12, 12),
        ct_spacing_ijk_mm=torch.tensor([0.75, 0.75, 1.2]),
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert us.grad is not None and ct.grad is not None


def test_zero_valid_points_still_has_sink_target():
    us = torch.randn(1, 4, 2, 2, requires_grad=True)
    ct = torch.randn(1, 4, 1, 1, 1, requires_grad=True)
    log_a = MarkovaDualSoftmaxMatcher()(us, ct)
    targets = torch.zeros(1, 2, 2, 3)
    valid = torch.zeros(1, 2, 2, dtype=torch.bool)
    loss = MarkovaSpatialCorrespondenceLoss(distance_unit="grid")(
        log_a, targets, valid, (1, 1, 1)
    )
    assert torch.isfinite(loss)


def test_invalid_shape_is_rejected():
    with pytest.raises(ValueError, match="Assignment shape"):
        MarkovaSpatialCorrespondenceLoss(distance_unit="grid")(
            torch.zeros(1, 7, 7), torch.zeros(1, 2, 2, 3),
            torch.ones(1, 2, 2, dtype=torch.bool), (2, 2, 2)
        )


def test_mm_requires_spacing():
    with pytest.raises(ValueError, match="required"):
        patch_spatial_target_weights(
            torch.zeros(1, 1, 3), torch.ones(1, 1, dtype=torch.bool),
            (1, 1, 1), distance_unit="mm"
        )
