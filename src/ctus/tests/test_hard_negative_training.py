"""Experiment 4: organ-agnostic candidate selection and differentiable training."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from ctus.data.hard_negative_dataset import HardNegativeRegistrationDataset
from ctus.models.markova.markova_hard_negative_mining import (
    negative_candidate_scores, choose_hard_or_random, score_ct_candidate_crops,
)
from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
from ctus.models.markova.markova_spatial_loss import MarkovaSpatialCorrespondenceLoss
from ctus.models.markova.markova_run_utils import train_batch


def test_feature_hardness_prefers_high_similarity_incorrect_ct():
    us = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.8, 0.2], [1.0, 0.0]]])
    ct = torch.tensor([
        [[1.0, 0.0], [0.9, 0.1]],  # physically wrong, visually confusing
        [[0.0, 1.0], [0.0, -1.0]], # physically wrong, visually easy
    ])
    scores = negative_candidate_scores(us, ct)
    assert scores.shape == (2,)
    assert scores[0] > scores[1]
    assert choose_hard_or_random(scores, 1.0, training=True) == (0, True)
    assert choose_hard_or_random(scores, 0.0, training=False) == (0, True)
    assert 0 <= choose_hard_or_random(scores, 0.0, training=True)[0] < 2


def test_mining_rejects_invalid_shapes():
    with pytest.raises(ValueError):
        negative_candidate_scores(torch.randn(2, 3, 4), torch.randn(3, 2, 4))
    with pytest.raises(ValueError):
        choose_hard_or_random(torch.tensor([1.0, 2.0]), 1.1)


def test_crop_candidates_are_distinct_and_deterministic_in_preflight():
    candidates = [({"start_voxel": (i * 20, 0, 0)}, float(i + 25)) for i in range(20)]
    first = HardNegativeRegistrationDataset._choose_candidate_set(
        candidates, 'synthetic.npz', 3, False, 'mixed',
    )
    second = HardNegativeRegistrationDataset._choose_candidate_set(
        candidates, 'synthetic.npz', 3, False, 'mixed',
    )
    assert first == second
    assert len({entry[0]["start_voxel"] for entry in first}) == 3
    with pytest.raises(ValueError, match="Only 1"):
        HardNegativeRegistrationDataset._choose_candidate_set(
            candidates[:1], 'synthetic.npz', 3, False, 'random',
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


def _synthetic_batch():
    # Two 32^3 positive crops plus three safe 32^3 CT negative candidates.
    # Locations are native CT voxel indices in the same global frame.
    refs = torch.full((1, 4, 4, 3), 3.5)
    refs[:, 2:, :, 0] = 35.5
    return {
        'inputs': {
            'us': torch.randn(1, 1, 32, 32),
            'ct': torch.randn(1, 2, 1, 32, 32, 32),
            'ct_negative_candidates': torch.randn(1, 3, 1, 32, 32, 32),
        },
        'targets': {
            'valid_us_cells': torch.ones(1, 4, 4, dtype=torch.bool),
            'valid_correspondences': torch.ones(1, 4, 4, dtype=torch.bool),
            'ct_volume_voxels_ijk': refs,
        },
        'metadata': {
            'ct_patch_starts_ijk': torch.tensor([[[0, 0, 0], [24, 0, 0]]]),
            'ct_negative_candidate_starts_ijk': torch.tensor([[
                [160, 0, 0], [240, 0, 0], [320, 0, 0],
            ]]),
            'ct_spacing_ijk_mm': torch.ones(1, 3),
            'sample_path': ['synthetic.npz'],
        },
    }


def test_online_hard_selection_trains_encoders_and_matcher():
    torch.manual_seed(29)
    us, ct, matcher = TinyUS(), TinyCT(), MarkovaDualSoftmaxMatcher()
    optimizer = torch.optim.AdamW(
        list(us.parameters()) + list(ct.parameters()) + list(matcher.parameters()),
        lr=1e-3,
    )
    old_ct_weights = ct.conv.weight.detach().clone()
    metrics = train_batch(
        _synthetic_batch(), us, ct, matcher,
        MarkovaSpatialCorrespondenceLoss(beta=0.25),
        torch.device('cpu'), optimizer=optimizer,
        max_us_cells=8, max_negative_ct_cells=8,
        contrastive_weight=0.2, hard_negative_fraction=1.0,
    )
    assert np.isfinite(metrics['loss'])
    assert np.isfinite(metrics['contrastive_loss'])
    assert metrics['hard_negative_selected'] == 1
    assert metrics['hard_negative_score'] == pytest.approx(metrics['hard_negative_best_score'])
    assert ct.conv.weight.grad is not None and torch.isfinite(ct.conv.weight.grad).all()
    assert us.conv.weight.grad is not None and matcher.sink_score.grad is not None
    assert not torch.equal(ct.conv.weight.detach(), old_ct_weights)


def test_negative_candidates_remain_physically_distant():
    grid = {'patch_shape': (32, 32, 32), 'patches': [
        {'start_voxel': (s, 0, 0)} for s in (0, 32, 64, 96, 128, 160, 192)
    ]}
    eligible = HardNegativeRegistrationDataset._eligible_negative_patches(
        np.asarray([[3.5, 3.5, 3.5], [35.5, 3.5, 3.5], [1e4, 1e4, 1e4]]),
        np.asarray([True, True, False]), grid, np.ones(3), 25.0,
    )
    assert all(distance >= 25.0 for _, distance in eligible)
    assert all(patch['start_voxel'][0] >= 64 for patch, _ in eligible)


def test_miner_does_not_mutate_encoder_train_mode():
    encoder = TinyCT().train(True)
    us = torch.randn(1, 3, 8)
    candidates = torch.randn(1, 2, 1, 32, 32, 32)
    scores = score_ct_candidate_crops(encoder, candidates, us)
    assert scores.shape == (2,)
    assert encoder.training


def test_candidate_dataset_returns_real_sized_crops_and_safe_metadata(monkeypatch):
    """Use fake CT I/O to check the dataset contract without TRUSTED files."""
    import ctus.data.hard_negative_dataset as module
    from ctus.data.paired_dataset import MultiPatchRegistrationDataset

    def fake_positive_item(_self, _index):
        return {
            'inputs': {
                'us': torch.zeros(1, 32, 32),
                'ct': torch.zeros(2, 1, 32, 32, 32),
            },
            'targets': {
                'ct_volume_voxels_ijk': torch.tensor([[3.5, 3.5, 3.5],
                                                      [35.5, 3.5, 3.5]]),
                'valid_us_cells': torch.tensor([True, True]),
            },
            'metadata': {
                'sample_path': 'synthetic.npz',
                'ct_affine': torch.eye(4),
                'ct_spacing_ijk_mm': torch.ones(3),
            },
        }

    class FakeCT:
        shape = (256, 128, 128)

    patches = [
        {'start_voxel': (v, 0, 0)}
        for v in (0, 32, 64, 96, 128, 160, 192)
    ]
    monkeypatch.setattr(MultiPatchRegistrationDataset, '__getitem__', fake_positive_item)
    monkeypatch.setattr(HardNegativeRegistrationDataset, '_reference_for', lambda *a: None)
    monkeypatch.setattr(HardNegativeRegistrationDataset, '_ct_for', lambda *a: (FakeCT(), {}))
    monkeypatch.setattr(module, 'generate_ct_patch_grid', lambda *a, **kw: {
        'patch_shape': (32, 32, 32), 'patches': patches,
    })
    monkeypatch.setattr(module, 'extract_ct_patch', lambda *a, **kw: {
        'image': np.zeros((32, 32, 32), np.float32),
    })
    ds = HardNegativeRegistrationDataset(
        [{'patient_id': '001', 'kidney_id': '001R', 'sample_path': 'synthetic.npz'}],
        '/tmp', '/tmp', negative_patch_shape=(32, 32, 32),
        exclusion_margin_mm=25.0, candidate_count=3, random_negatives=False,
    )
    a, b = ds[0], ds[0]
    assert a['inputs']['ct_negative_candidates'].shape == (3, 1, 32, 32, 32)
    assert a['metadata']['ct_negative_candidate_starts_ijk'].shape == (3, 3)
    assert bool((a['metadata']['ct_negative_candidate_closest_mm'] >= 25.0).all())
    assert torch.equal(a['metadata']['ct_negative_candidate_starts_ijk'],
                       b['metadata']['ct_negative_candidate_starts_ijk'])
