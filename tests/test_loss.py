"""
Checks for src/ctus/markova/loss.py (Markova Eq. 3-4) and matching.py, with hand-computed values.
A = ln(2 + e), B = ln(3 + e); all real logits 0 and alpha = 1 unless said otherwise.

  1. matched only (2 x 2, one-hot targets)             = 2A
  2. sink only                                         = A - 1
  3. one of each                                       = (2A + A - 1) / 2
  4. 3 x 2, soft row [1, 1/e], one-hot row, sink row   = ((2 + 1/e)(A + B) + (A - 1)) / (3 + 1/e)
     (ONE global normaliser, Eq. 3; a per-row mean gives a different value)
  5. d loss / d alpha = 2e/(2+e) (matched only) and e/(2+e) - 1 (sink only)
  6. row and column normalisers checked separately on a non-uniform, non-symmetric matrix
  7. Eq. 4 weights exp(-beta ||j - m(i)||) in cell units: 1, 1/e, 1/e^2; no cut-off
  8. row status: partner in a kept cell -> matched; outside the crop -> sink; in the dropped
     band or beyond the last whole cell -> ignored
  9. a +100 logit on an out-of-fan US row changes neither the loss nor the gradients
 10. ignored rows enter the column normaliser but not the loss; no target at all -> None
 11. the match rule: best dual score, rejected when the row sink is more likely
 12. the sharp target (beta 2, cut-off 2 cells): zero beyond 20 mm, about a third on the true cell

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


def loss_of(logits, matched, sink, weights=None, alpha=1.0, in_fan=None):
    logits = torch.as_tensor(logits, dtype=torch.float32)
    rows, columns = logits.shape
    in_fan = np.ones(rows, bool) if in_fan is None else np.asarray(in_fan)
    matched, sink = np.asarray(matched, bool), np.asarray(sink, bool)
    if weights is None:
        weights = np.zeros((len(matched), columns))
        for r in np.flatnonzero(matched):
            weights[r, r % columns] = 1.0
    us, ct = descriptors_for(logits)
    alpha = torch.tensor(float(alpha), requires_grad=True)
    return L.matching_loss(us, ct, alpha, in_fan, weights, matched, sink), alpha


def test_matched_sink_mixed():
    zeros = np.zeros((2, 2))
    assert math.isclose(loss_of(zeros, [1, 1], [0, 0])[0].item(), 2 * A, rel_tol=1e-5)
    assert math.isclose(loss_of(zeros, [0, 0], [1, 1])[0].item(), A - 1, rel_tol=1e-5)
    assert math.isclose(loss_of(zeros, [1, 0], [0, 1])[0].item(), (3 * A - 1) / 2, rel_tol=1e-5)


def test_global_normaliser():
    weights = np.array([[1.0, 1 / E], [0.0, 1.0], [0.0, 0.0]])
    value = loss_of(np.zeros((3, 2)), [1, 1, 0], [0, 0, 1], weights=weights)[0].item()
    expected = ((2 + 1 / E) * (A + B) + (A - 1)) / (3 + 1 / E)
    assert math.isclose(value, expected, rel_tol=1e-5)
    per_row = ((1 + 1 / E) * (A + B) / (1 + 1 / E) + (A + B) + (A - 1)) / 3
    assert not math.isclose(value, per_row, abs_tol=1e-3)


def test_alpha_gradients():
    value, alpha = loss_of(np.zeros((2, 2)), [1, 1], [0, 0])
    value.backward()
    assert math.isclose(alpha.grad.item(), 2 * E / (2 + E), rel_tol=1e-5)
    value, alpha = loss_of(np.zeros((2, 2)), [0, 0], [1, 1])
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


def test_eq4_weights_no_cutoff():
    # three kept cells along x (crop 24 x 8 x 8 voxels); the partner is the centre of cell 0
    weights, matched, sink = L.soft_targets(np.array([[3.5, 3.5, 3.5]]), [0, 0, 0], [3, 1, 1], [24, 8, 8])
    assert matched[0] and not sink[0]
    assert np.allclose(weights[0], [1, 1 / E, 1 / E ** 2], atol=1e-9)
    # m(i) is a cell index: a point anywhere in cell 0 gives the same weights
    weights2, _, _ = L.soft_targets(np.array([[6.9, 0.2, 7.0]]), [0, 0, 0], [3, 1, 1], [24, 8, 8])
    assert np.allclose(weights, weights2)
    # 3D, no cut-off: every kept cell has weight
    weights, _, _ = L.soft_targets(np.array([[19.5, 19.5, 19.5]]), [0, 0, 0], [5, 5, 5], [40, 40, 40])
    assert (weights[0] > 0).all()


def test_sharp_target_cutoff():
    # the pilot_v2 recipe: beta 2 per cell, nothing beyond 2 cells (20 mm)
    weights, matched, _ = L.soft_targets(np.array([[3.5, 3.5, 3.5]]), [0, 0, 0], [5, 1, 1], [40, 8, 8],
                                         beta=2.0, cutoff_cells=2)
    assert matched[0]
    assert np.allclose(weights[0], [1, E ** -2, E ** -4, 0, 0], atol=1e-9)
    # 3D: the partner in the middle of 9^3 kept cells; weight only within 2 cells, and the true
    # cell holds about a third of it (2% with the default beta 1 and no cut-off on 20^3 cells)
    weights, _, _ = L.soft_targets(np.array([[35.5, 35.5, 35.5]]), [0, 0, 0], [9, 9, 9], [72, 72, 72],
                                   beta=2.0, cutoff_cells=2)
    grid = np.stack(np.meshgrid(*[np.arange(9)] * 3, indexing="ij"), -1).reshape(-1, 3)
    distance = np.linalg.norm(grid - 4, axis=1)
    assert np.all(weights[0][distance > 2] == 0) and np.all(weights[0][distance <= 2] > 0)
    share = weights[0] / weights[0].sum()
    assert 0.30 < share.max() < 0.40 and share.argmax() == np.ravel_multi_index((4, 4, 4), (9, 9, 9))
    assert share[distance <= 1].sum() > 0.6
    # the default is unchanged: no cut-off
    default, _, _ = L.soft_targets(np.array([[35.5, 35.5, 35.5]]), [0, 0, 0], [9, 9, 9], [72, 72, 72])
    assert (default[0] > 0).all()


def test_row_status():
    # crop 16 voxels per axis; one band cell dropped at the low x face, so kept cells x = 1 only
    points = np.array([[-5.0, 3, 3],      # before the crop        -> sink
                       [3.0, 3, 3],       # in the dropped band    -> ignored
                       [10.0, 3, 3],      # in the kept cell       -> matched
                       [15.7, 3, 3]])     # beyond the crop        -> sink
    _, matched, sink = L.soft_targets(points, [1, 0, 0], [1, 2, 2], [16, 16, 16])
    assert matched.tolist() == [False, False, True, False]
    assert sink.tolist() == [True, False, False, True]
    # crop of 20 voxels (real CT face): 2 whole cells; voxel 18 is beyond the last whole cell -> ignored
    _, matched, sink = L.soft_targets(np.array([[18.0, 3, 3]]), [0, 0, 0], [2, 1, 1], [20, 8, 8])
    assert not matched[0] and not sink[0]


def test_out_of_fan_rows_have_no_effect():
    logits = torch.zeros(3, 2)
    in_fan = np.array([True, True, False])
    base, _ = loss_of(logits, [1, 0], [0, 1], in_fan=in_fan)
    logits[2] = 100.0
    us, ct = descriptors_for(logits)
    us.requires_grad_(True)
    weights = np.array([[1.0, 0.0], [0.0, 0.0]])
    value = L.matching_loss(us, ct, torch.tensor(1.0), in_fan, weights, np.array([True, False]),
                            np.array([False, True]))
    value.backward()
    assert math.isclose(value.item(), base.item(), rel_tol=1e-6)
    assert torch.all(us.grad[2] == 0)


def test_ignored_rows_and_empty():
    # rows 1 and 2 are in the fan but ignored: they change the column normaliser (B instead of A)
    value, _ = loss_of(np.zeros((3, 2)), [1, 0, 0], [0, 0, 0])
    assert math.isclose(value.item(), A + B, rel_tol=1e-5)
    nothing, _ = loss_of(np.zeros((2, 2)), [0, 0], [0, 0])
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
