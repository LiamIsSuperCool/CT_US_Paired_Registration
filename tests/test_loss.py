"""
Checks for src/ctus/markova/loss.py and matching.py (build step 4d), with hand-computed values.
A = ln(2 + e), B = ln(3 + e); all real logits 0 and alpha = 1 unless said otherwise.

  1. matched only (2 x 2, one-hot targets)             = 2A          = 3.1029
  2. unmatched only                                    = A - 1       = 0.5514
  3. one of each                                       = (2A + A - 1) / 2 = 1.8272
  4. 3 x 2, two matched rows and one unmatched row     = ((A + B) + (A - 1)) / 2 = 1.9233
     (a per-row mean would give 2.3805, so this catches per-row averaging)
  5. d loss / d alpha = 2e/(2+e) (matched only) and e/(2+e) - 1 (unmatched only)
  6. row and column normalisers checked separately on a non-uniform, non-symmetric matrix
  7. target weights at 0 mm and 10 mm from two cells: 0.731059 / 0.268941; 15 mm cut-off
  8. targets outside the crop, or in the dropped far-edge strip, become sink targets
  9. a +100 logit on an out-of-fan US row changes neither the loss nor the gradients
 10. ignored rows enter the column normaliser but not the loss; no eligible rows -> None
 11. the match rule: best dual score, rejected when the row sink is more likely

Run from the project root:
    .venv/bin/python tests/test_loss.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import loss as L
from ctus.markova import matching

A, B, E = math.log(2 + math.e), math.log(3 + math.e), math.e


def descriptors_for(logits):
    """US and CT descriptors whose dot products are exactly `logits` (U x C)."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    return logits.clone(), torch.eye(logits.shape[1])


def loss_of(logits, matched, weights=None, alpha=1.0, in_fan=None, eligible=None, far_sink_weight=0.0):
    logits = torch.as_tensor(logits, dtype=torch.float32)
    rows, columns = logits.shape
    in_fan = np.ones(rows, bool) if in_fan is None else np.asarray(in_fan)
    eligible = in_fan.copy() if eligible is None else np.asarray(eligible)
    if weights is None:
        weights = np.zeros((int(eligible.sum()), columns))
        for r in range(len(weights)):
            weights[r, r % columns] = 1.0
    us, ct = descriptors_for(logits)
    alpha = torch.tensor(float(alpha), requires_grad=True)
    value = L.matching_loss(us, ct, alpha, in_fan, eligible, weights, np.asarray(matched),
                            far_sink_weight=far_sink_weight)
    return value, alpha


def test_matched_unmatched_mixed():
    zeros = np.zeros((2, 2))
    assert math.isclose(loss_of(zeros, [True, True])[0].item(), 2 * A, rel_tol=1e-5)
    assert math.isclose(loss_of(zeros, [False, False])[0].item(), A - 1, rel_tol=1e-5)
    assert math.isclose(loss_of(zeros, [True, False])[0].item(), (2 * A + A - 1) / 2, rel_tol=1e-5)
    assert math.isclose(2 * A, 3.1029, abs_tol=1e-4) and math.isclose((3 * A - 1) / 2, 1.8272, abs_tol=1e-4)


def test_three_by_two_group_means():
    value = loss_of(np.zeros((3, 2)), [True, True, False])[0].item()
    assert math.isclose(value, ((A + B) + (A - 1)) / 2, rel_tol=1e-5)
    assert math.isclose(value, 1.9233, abs_tol=1e-4)
    per_row = (2 * (A + B) + (A - 1)) / 3
    assert not math.isclose(value, per_row, abs_tol=1e-3)


def test_alpha_gradients():
    value, alpha = loss_of(np.zeros((2, 2)), [True, True])
    value.backward()
    assert math.isclose(alpha.grad.item(), 2 * E / (2 + E), rel_tol=1e-5)
    value, alpha = loss_of(np.zeros((2, 2)), [False, False])
    value.backward()
    assert math.isclose(alpha.grad.item(), E / (2 + E) - 1, rel_tol=1e-5)


def test_row_and_column_normalisers_separately():
    logits = torch.tensor([[2.0, -1.0, 0.5], [0.0, 3.0, -2.0]])
    us, ct = descriptors_for(logits)
    alpha = torch.tensor(0.7)
    row_log, sink_row_log, column_log = matching.log_probabilities(us, ct, alpha)
    i, j = 0, 2
    row_norm = math.log(sum(math.exp(v) for v in [2.0, -1.0, 0.5, 0.7]))
    column_norm = math.log(sum(math.exp(v) for v in [0.5, -2.0, 0.7]))
    assert math.isclose(row_log[i, j].item(), 0.5 - row_norm, rel_tol=1e-6)
    assert math.isclose(column_log[i, j].item(), 0.5 - column_norm, rel_tol=1e-6)
    assert math.isclose(sink_row_log[i].item(), 0.7 - row_norm, rel_tol=1e-6)


def test_target_weights_and_cutoff():
    # two cells along one axis (centres at voxel 3.5 and 11.5 = 10 mm apart); point on the first centre
    weights, matched = L.soft_targets(np.array([[3.5, 3.5, 3.5]]), [2, 1, 1])
    assert matched[0] and np.allclose(weights[0], [0.731059, 0.268941], atol=1e-6)
    # with a 5 mm radius only the nearest cell is kept
    weights, _ = L.soft_targets(np.array([[3.5, 3.5, 3.5]]), [2, 1, 1], radius_mm=5)
    assert np.allclose(weights[0], [1, 0])
    # 3D: at the default 15 mm radius the target covers the cell and its 6 + 12 neighbours
    weights, _ = L.soft_targets(np.array([[19.5, 19.5, 19.5]]), [5, 5, 5])
    assert (weights[0] > 0).sum() == 19


def test_outside_crop_and_edge_strip_become_sink():
    crop_cells = np.array([2, 2, 2])                     # 16 voxels per axis
    points = np.array([[-5.0, 3, 3],                     # before the crop
                       [16.2, 3, 3],                     # in the strip beyond the last full cell
                       [7.0, 7, 7]])                     # inside
    _, matched = L.soft_targets(points, crop_cells)
    assert matched.tolist() == [False, False, True]


def test_out_of_fan_rows_have_no_effect():
    logits = torch.zeros(3, 2)
    in_fan = np.array([True, True, False])
    base, _ = loss_of(logits, [True, False], in_fan=in_fan, eligible=np.array([True, True, False]))
    logits[2] = 100.0
    us, ct = descriptors_for(logits)
    us.requires_grad_(True)
    weights = np.array([[1.0, 0.0], [0.0, 0.0]])
    value = L.matching_loss(us, ct, torch.tensor(1.0), in_fan, np.array([True, True, False]), weights,
                            np.array([True, False]))
    value.backward()
    assert math.isclose(value.item(), base.item(), rel_tol=1e-6)
    assert torch.all(us.grad[2] == 0)


def test_ignored_rows_and_empty():
    # row 2 is in the fan but not eligible: it must change the column normaliser (B instead of A)
    value, _ = loss_of(np.zeros((3, 2)), [True], eligible=np.array([True, False, False]),
                       weights=np.array([[1.0, 0.0]]))
    assert math.isclose(value.item(), A + B, rel_tol=1e-5)
    nothing, _ = loss_of(np.zeros((2, 2)), [], eligible=np.array([False, False]), weights=np.zeros((0, 2)))
    assert nothing is None


def test_far_rows_get_a_sink_target():
    # same 3 x 2 case; row 2 (far) now adds 0.5 x -sink_row_log = 0.5 x (log(2 + e) - 1)
    value, _ = loss_of(np.zeros((3, 2)), [True], eligible=np.array([True, False, False]),
                       weights=np.array([[1.0, 0.0]]), far_sink_weight=0.5)
    assert math.isclose(value.item(), A + B + 0.5 * (math.log(2 + math.e) - 1), rel_tol=1e-5)
    # the far term pushes the far row's scores down (towards the sink)
    us, ct = descriptors_for(torch.zeros(3, 2))
    us.requires_grad_(True)
    L.matching_loss(us, ct, torch.tensor(1.0), np.ones(3, bool), np.array([True, False, False]),
                    np.array([[1.0, 0.0]]), np.array([True]), far_sink_weight=0.5).backward()
    assert torch.all(us.grad[2] @ ct.T > 0)          # gradient descent lowers row 2's logits
    # a frame with far rows but no eligible row is still skipped
    nothing, _ = loss_of(np.zeros((2, 2)), [], eligible=np.array([False, False]), weights=np.zeros((0, 2)),
                         far_sink_weight=0.5)
    assert nothing is None


def test_match_rule():
    # row 0: raw-logit winner is column 0, but column 0 is also wanted by row 1, so the dual score
    # prefers column 1; row 2 is weak everywhere and is rejected in favour of the sink
    logits = torch.tensor([[5.0, 4.8], [9.0, -5.0], [-3.0, -3.0]])
    us, ct = descriptors_for(logits)
    best, accepted, _ = matching.match(us, ct, torch.tensor(1.0))
    assert best[0].item() == 1 and best[1].item() == 0
    assert accepted[:2].all() and not accepted[2]


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"passed  {name}", flush=True)
    print(f"All {len(tests)} loss checks passed.")
