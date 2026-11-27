"""Run from project root: python -m pytest tests/test_markova_supervision_checks.py -q"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.native_registration.markova_supervision_checks import (
    audit_patch_geometry,
    partition_us_masks,
    prepare_patch_supervision,
)
from ctus.native_registration.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.native_registration.markova_spatial_loss import MarkovaSpatialCorrespondenceLoss


def _tiny_data():
    torch.manual_seed(123)
    us = torch.randn(1, 4, 2, 2, requires_grad=True)
    ct = torch.randn(1, 4, 2, 2, 2, requires_grad=True)
    targets = torch.tensor([
        [[3.5, 3.5, 3.5], [3.5, 3.5, 3.5]],
        [[40.0, 40.0, 40.0], [11.5, 11.5, 11.5]],
    ])
    valid_us = torch.tensor([[True, False], [True, True]])
    valid_ct = torch.tensor([[True, False], [False, True]])
    return us, ct, targets, valid_us, valid_ct


def test_partition_into_three_disjoint_categories():
    _, _, _, valid_us, valid_ct = _tiny_data()
    result = partition_us_masks(valid_us, valid_ct)
    assert int(result["matched"].sum()) == 2
    assert int(result["patch_local_unmatched"].sum()) == 1
    assert int(result["ignored"].sum()) == 1
    assert sum(int(v.sum()) for v in result.values()) == 4


def test_invalid_mask_or_invalid_correspondences_rejected():
    us = torch.tensor([True, False])
    ct = torch.tensor([True, True])
    with pytest.raises(ValueError, match="invalid US"):
        partition_us_masks(us, ct)

    with pytest.raises(TypeError, match="boolean"):
        partition_us_masks(us.float(), ct)


def test_filter_shape_and_no_ignored_cell_gradient():
    us, ct, targets, valid_us, valid_ct = _tiny_data()
    kept = prepare_patch_supervision(us, targets, valid_us, valid_ct)
    assert kept["us_descriptors"].shape == (1, 3, 4)
    assert kept["ct_target_voxels_ijk"].shape == (1, 3, 3)
    assert kept["valid_correspondences"].tolist() == [[True, False, True]]
    assert kept["retained_flat_indices"].tolist() == [0, 2, 3]

    matcher = MarkovaDualSoftmaxMatcher()
    loss_fn = MarkovaSpatialCorrespondenceLoss(beta=0.25, distance_unit="grid")
    log_a = matcher(kept["us_descriptors"], ct)
    loss = loss_fn(
        log_a, kept["ct_target_voxels_ijk"],
        kept["valid_correspondences"], ct.shape[-3:],
    )
    assert bool(torch.isfinite(loss))
    loss.backward()

    # The excluded *descriptor-vector* location gets no matching gradient.
    # Convolutional encoder parameters may still have shared receptive fields.
    assert torch.count_nonzero(us.grad[0, :, 0, 1]) == 0
    assert torch.count_nonzero(us.grad[0, :, 0, 0]) > 0
    assert torch.count_nonzero(ct.grad) > 0
    assert torch.isfinite(matcher.sink_score.grad)
    assert matcher.sink_score.grad.abs() > 0


def test_changing_ignored_descriptor_cannot_change_matching_loss():
    us, ct, targets, valid_us, valid_ct = _tiny_data()
    matcher = MarkovaDualSoftmaxMatcher()
    loss_fn = MarkovaSpatialCorrespondenceLoss(beta=0.25, distance_unit="grid")

    first = prepare_patch_supervision(us, targets, valid_us, valid_ct)
    loss_1 = loss_fn(matcher(first["us_descriptors"], ct),
                     first["ct_target_voxels_ijk"], first["valid_correspondences"], ct.shape[-3:])

    us_modified = us.detach().clone()
    us_modified[0, :, 0, 1] = 1e6
    second = prepare_patch_supervision(us_modified, targets, valid_us, valid_ct)
    loss_2 = loss_fn(matcher(second["us_descriptors"], ct),
                     second["ct_target_voxels_ijk"], second["valid_correspondences"], ct.shape[-3:])
    torch.testing.assert_close(loss_1, loss_2, atol=0, rtol=0)


def test_zero_valid_us_rejected():
    us, _, targets, _, valid_ct = _tiny_data()
    with pytest.raises(ValueError, match="No US descriptor"):
        prepare_patch_supervision(us, targets, torch.zeros((2, 2), dtype=torch.bool),
                                  torch.zeros_like(valid_ct))


def _fake_item(points, valid_us, valid_ct, start=(0, 0, 0)):
    return {
        "targets": {
            "ct_patch_voxels_ijk": torch.tensor(points, dtype=torch.float32),
            "valid_us_cells": torch.tensor(valid_us, dtype=torch.bool),
            "valid_correspondences": torch.tensor(valid_ct, dtype=torch.bool),
        },
        "metadata": {
            "ct_patch_start_ijk": torch.tensor(start),
            "sample_path": "synthetic.npz",
            "patient_id": "001",
            "kidney_id": "001R",
            "category": "synthetic",
        },
    }


def test_full_ct_vs_patch_unmatched_are_distinct():
    # Selected patch covers i=0..7, second patch covers i=8..15.
    item = _fake_item(
        points=[[1, 1, 1], [9, 1, 1], [10, 2, 1], [20, 1, 1], [2, 2, 2]],
        valid_us=[True, True, True, True, False],
        valid_ct=[True, False, False, False, False],
    )
    result = audit_patch_geometry(
        item, ct_shape_ijk=(16, 8, 8), patch_shape_ijk=(8, 8, 8),
        candidate_patch_starts_ijk=np.array([[0, 0, 0], [8, 0, 0]]),
    )
    assert result["ignored_us_cells"] == 1
    assert result["patch_local_sink_cells"] == 3
    assert result["out_of_full_ct_cells"] == 1
    assert result["in_ct_but_outside_selected_patch_cells"] == 2
    assert result["selected_patch_matched_cells"] == 1
    assert result["best_one_patch_cells"] == 2
    assert result["greedy_two_patch_cells"] == 3
    assert result["greedy_three_patch_cells"] == 3
    assert result["best_first_patch_start_ijk"] == (8, 0, 0)


def test_half_in_one_patch_half_in_another():
    item = _fake_item(
        points=[[1, 1, 1], [2, 2, 2], [9, 1, 1], [10, 2, 2]],
        valid_us=[True, True, True, True],
        valid_ct=[True, True, False, False],
    )
    result = audit_patch_geometry(
        item, ct_shape_ijk=(16, 8, 8), patch_shape_ijk=(8, 8, 8),
        candidate_patch_starts_ijk=np.array([[0, 0, 0], [8, 0, 0]]),
    )
    assert result["selected_fraction_of_in_ct"] == 0.5
    assert result["best_one_fraction_of_in_ct"] == 0.5
    assert result["greedy_two_fraction_of_in_ct"] == 1.0


def test_geometry_rejects_missing_selected_patch():
    item = _fake_item([[1, 1, 1]], [True], [True])
    with pytest.raises(ValueError, match="absent"):
        audit_patch_geometry(
            item, ct_shape_ijk=(16, 8, 8), patch_shape_ijk=(8, 8, 8),
            candidate_patch_starts_ijk=np.array([[8, 0, 0]]),
        )


def test_read_only_dataset_audit_writes_reports(tmp_path):
    from ctus.native_registration.audit_markova_supervision import (
        audit_training_dataset_supervision,
    )

    item = _fake_item(
        points=[[1, 1, 1], [9, 1, 1], [10, 2, 1]],
        valid_us=[True, True, True],
        valid_ct=[True, False, False],
    )

    class FakeCTImage:
        shape = (16, 8, 8)

    class FakeDataset:
        records = [{"sample_path": "synthetic.npz", "kidney_id": "001R"}]
        _ct_image_cache = {"001": FakeCTImage()}
        _ct_grid_cache = {
            "001": {
                "patch_shape": (8, 8, 8),
                "patches": [
                    {"start_voxel": (0, 0, 0)},
                    {"start_voxel": (8, 0, 0)},
                ],
            },
        }

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            return item

    output = tmp_path / "results"
    result = audit_training_dataset_supervision(
        FakeDataset(), output, progress_every=1,
    )
    assert result["success_count"] == 1
    assert result["error_count"] == 0
    assert result["totals"]["in_ct_but_outside_selected_patch_cells"] == 2
    assert (output / "summary.txt").exists()
    assert (output / "per_sample.csv").exists()
    assert (output / "per_kidney.csv").exists()
    assert not (output / "errors.csv").exists()
