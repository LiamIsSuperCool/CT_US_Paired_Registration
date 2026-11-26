"""From the project root: uv run pytest tests/test_markova_matching.py -q"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.native_registration.markova_matching import (
    MarkovaDualSoftmaxMatcher,
    ct_flat_indices_to_kji,
    flatten_ct_descriptors,
    flatten_us_descriptors,
    us_flat_indices_to_uv,
)


def test_dense_equals_equations_one_and_two_with_sink():
    us = torch.tensor([[[1.0, -0.3], [0.2, 1.5]]])
    ct = torch.tensor([[[1.1, -0.1], [-0.1, 1.0], [0.2, -0.2]]])
    matcher = MarkovaDualSoftmaxMatcher(initial_sink_score=0.4)

    output = matcher(us, ct)
    similarities = us @ ct.transpose(1, 2)
    manual = torch.full((1, 3, 4), 0.4)
    manual[:, :2, :3] = similarities
    expected = torch.log_softmax(manual, dim=-1) + torch.log_softmax(manual, dim=-2)

    torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-6)
    assert output.shape == (1, 3, 4)


def test_gradients_reach_us_ct_and_sink():
    us = torch.tensor([[[1.0, 0.5], [0.3, 1.0]]], requires_grad=True)
    ct = torch.tensor([[[0.7, 0.6], [0.5, 1.2]]], requires_grad=True)
    matcher = MarkovaDualSoftmaxMatcher(initial_sink_score=0.5)

    log_assignment = matcher(us, ct)
    loss = -(log_assignment[0, 0, 0] + log_assignment[0, 1, 1]) / 2
    loss.backward()

    assert us.grad is not None and torch.isfinite(us.grad).all()
    assert ct.grad is not None and torch.isfinite(ct.grad).all()
    assert matcher.sink_score.grad is not None
    assert torch.isfinite(matcher.sink_score.grad)
    assert matcher.sink_score.grad.abs() > 0


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 20])
@pytest.mark.parametrize("topk", [1, 2, 3])
def test_chunked_is_exactly_equivalent_to_dense(chunk_size, topk):
    torch.manual_seed(25)
    us = torch.randn(1, 7, 5)
    ct = torch.randn(1, 17, 5)
    matcher = MarkovaDualSoftmaxMatcher(initial_sink_score=0.35)

    dense = matcher(us, ct)[0]
    expected_score, expected_index = dense[:7, :17].topk(k=topk, dim=1)
    result = matcher.match_full_ct_chunked(
        us, ct, chunk_size=chunk_size, topk=topk, device="cpu"
    )

    torch.testing.assert_close(result.log_confidence, expected_score, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(result.confidence, expected_score.exp(), atol=1e-6, rtol=1e-6)
    assert torch.equal(result.ct_indices, expected_index)
    torch.testing.assert_close(result.sink_confidence, dense[:7, 17].exp(), atol=1e-6, rtol=1e-6)


def test_image_feature_flattening_matches_expected_coordinates():
    us = torch.arange(6.0).reshape(1, 1, 2, 3)
    ct = torch.arange(24.0).reshape(1, 1, 2, 3, 4)

    assert flatten_us_descriptors(us).shape == (1, 6, 1)
    assert flatten_ct_descriptors(ct).shape == (1, 24, 1)
    assert flatten_us_descriptors(us)[0, 5, 0] == 5
    assert flatten_ct_descriptors(ct)[0, 23, 0] == 23

    assert torch.equal(us_flat_indices_to_uv(torch.tensor([0, 5]), width=3), torch.tensor([[0, 0], [2, 1]]))
    assert torch.equal(ct_flat_indices_to_kji(torch.tensor([0, 23]), 3, 4), torch.tensor([[0, 0, 0], [1, 2, 3]]))


def test_full_feature_shape_vs_flattened_shape():
    torch.manual_seed(41)
    us = torch.randn(1, 3, 2, 3)
    ct = torch.randn(1, 3, 2, 2, 3)
    matcher = MarkovaDualSoftmaxMatcher()

    full = matcher(us, ct)
    flat = matcher(flatten_us_descriptors(us), flatten_ct_descriptors(ct))
    torch.testing.assert_close(full, flat)


def test_dense_guard_prevents_accidental_out_of_memory():
    matcher = MarkovaDualSoftmaxMatcher(max_dense_pairs=200)
    us = torch.randn(1, 30, 8)
    ct = torch.randn(1, 30, 8)

    with pytest.raises(ValueError, match="Dense dual-softmax"):
        matcher(us, ct)


def test_chunked_rejects_unsupported_batches():
    matcher = MarkovaDualSoftmaxMatcher()

    with pytest.raises(ValueError, match="one US frame"):
        matcher.match_full_ct_chunked(torch.randn(2, 3, 4), torch.randn(2, 5, 4))


def test_sink_scalar_remains_learnable_and_no_feature_normalization():
    us = torch.tensor([[[2.0]]])
    ct = torch.tensor([[[3.0]]])
    matcher = MarkovaDualSoftmaxMatcher(initial_sink_score=0)

    log_a = matcher(us, ct)
    manual = torch.tensor([[[6.0, 0.0], [0.0, 0.0]]])
    expected = torch.log_softmax(manual, -1) + torch.log_softmax(manual, -2)
    torch.testing.assert_close(log_a, expected)


def test_exact_chunked_scores_for_identity_with_distractors():
    features = torch.eye(4).unsqueeze(0) * 3.0
    ct = torch.cat((features, torch.zeros((1, 2, 4))), dim=1)
    matcher = MarkovaDualSoftmaxMatcher(initial_sink_score=0.5)
    result = matcher.match_full_ct_chunked(features, ct, chunk_size=2, topk=1)

    assert torch.equal(result.ct_indices[:, 0], torch.arange(4))
    assert torch.all(result.confidence[:, 0] > 0.9)
