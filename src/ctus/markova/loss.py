"""
Training targets and loss: Markova et al. 2022, Eq. 3-4.

    L = - sum_ij w(i, j) log A(i, j) / sum_ij w(i, j)
    w(i, j) = exp(-beta * ||j - m(i)||)   for a real CT cell j       (Eq. 4, first line)
            = 1                           for the sink                (Eq. 4, "otherwise")

i runs over the US descriptor cells, j over the CT cells; m(i) is the CT cell that contains the
ground-truth position of cell i's centre, and ||j - m(i)|| is measured between cell indices
(1 = one 10 mm cell). log A(i, j) = row log-probability + column log-probability (dual softmax,
Eq. 2, see matching.py). One global normaliser per pair, no distance cut-off.

Which US cells are supervised (paper: "every cell i of the US grid")
    in the fan      the cell's four central pixels hold image (after PolyCrop in training):
                    supervised. Cells outside the fan hold no image and are left out of
                    everything (also the softmax normalisers). Interpretation, not in the paper.
    matched         m(i) is a kept cell of the CT crop: soft target over all kept cells
    sink            the ground-truth position lies outside the CT crop: target = the row sink,
                    weight 1 (our reading of "otherwise": the cell has no partner in the crop)
    ignored         m(i) lies inside the crop but in the 4-cell band dropped at an interior crop
                    face (sampler.kept_cells), or beyond the last whole cell: the partner exists
                    but is not a candidate, so neither target is right. Left out of the loss
                    (still in the normalisers).
Only the sink of a US row is a target; CT cells without a US partner get no sink target
(our reading: a 3D crop has thousands of cells without a partner in one frame).

TRUSTED deviation: our ground truth is a rigid fit to the kidney landmarks (the paper had a
deformable registration), so targets far from the kidney are less certain. The soft weights are
the paper's answer to inaccurate ground truth. Not in the paper: beta = 1 per cell (weight 0.37 at
the neighbouring cell, 10 mm away).

The kidney mask is no longer used for training; `eligible` (in the fan and within 10 mm of the
kidney) is kept only for evaluation (kidney rows, oracle).
"""

import numpy as np
import torch
from scipy import ndimage

from ctus.markova import matching

BETA_PER_CELL = 1.0
KIDNEY_MARGIN_MM = 10.0
CELL = 8


def _cell_centre_pixels(size):
    centres = np.arange(size // CELL) * CELL + (CELL - 1) // 2               # pixel 3 of each cell
    return np.meshgrid(centres, centres, indexing="ij")


def kidney_distance(kidney_pixels, pixel_mm=1.25):
    """In-plane distance (mm) from each US cell centre to the GT kidney (256,), C order; inf if no kidney."""
    rows, columns = _cell_centre_pixels(kidney_pixels.shape[0])
    if not kidney_pixels.any():
        return np.full(rows.size, np.inf)
    distance = ndimage.distance_transform_edt(~kidney_pixels) * pixel_mm
    return ((distance[rows, columns] + distance[rows + 1, columns + 1]) / 2).ravel()


def us_cell_rows(valid, kidney_pixels, pixel_mm=1.25):
    """
    Per US descriptor cell (16 x 16 = 256, C order): in the fan (its four central pixels valid),
    and eligible (in the fan and within 10 mm of the kidney in the frame plane; evaluation only).
    """
    rows, columns = _cell_centre_pixels(valid.shape[0])
    in_fan = valid[rows, columns] & valid[rows + 1, columns] & valid[rows, columns + 1] & valid[rows + 1, columns + 1]
    near = kidney_distance(kidney_pixels, pixel_mm) <= KIDNEY_MARGIN_MM
    return in_fan.ravel(), in_fan.ravel() & near


def soft_targets(mapped_voxels, kept_low, kept_cells, crop_voxels, beta=BETA_PER_CELL, cutoff_cells=None):
    """
    mapped_voxels (R, 3): ground-truth positions of the supervised US cells, in crop voxel
        coordinates (voxel 0 = the crop origin).
    kept_low (3,): first kept cell of the crop (crop cell index); kept_cells (3,): kept cells per axis.
    crop_voxels (3,): crop size in voxels.
    beta: decay per cell (10 mm). cutoff_cells: if given, cells further than this many cells from
        m(i) get weight 0 (the "sharp" recipe of scripts/pilot_v2.py: beta 2, cut-off 2 cells, so
        the true cell holds about a third of the weight instead of 2%). Default: the paper's
        Eq. 4 with no cut-off, as in every run before pilot_v2.
    Returns weights (R, C) over the kept cells (Eq. 4, unnormalised; zero unless matched) and the
    row status masks matched, sink (R,) bool; rows that are neither are ignored.
    """
    kept_low, kept_cells = np.asarray(kept_low), np.asarray(kept_cells)
    inside_crop = np.all((mapped_voxels >= -0.5) & (mapped_voxels < np.asarray(crop_voxels) - 0.5), axis=1)
    cell = np.floor((mapped_voxels + 0.5) / CELL).astype(int) - kept_low          # m(i) in kept-cell indices
    matched = inside_crop & np.all((cell >= 0) & (cell < kept_cells), axis=1)
    grid = np.stack(np.meshgrid(*[np.arange(c) for c in kept_cells], indexing="ij"), -1).reshape(-1, 3)
    distance = np.linalg.norm(cell[:, None, :] - grid[None], axis=2)
    weights = np.where(matched[:, None], np.exp(-beta * distance), 0.0)
    if cutoff_cells is not None:
        weights[distance > cutoff_cells + 1e-9] = 0.0
    return weights, matched, ~inside_crop


def row_status(mapped_voxels, kept_low, kept_cells, crop_voxels):
    """The matched and sink masks of soft_targets without building the weights (cheap; used by the
    sampler to test many candidate crops)."""
    kept_low, kept_cells = np.asarray(kept_low), np.asarray(kept_cells)
    inside_crop = np.all((mapped_voxels >= -0.5) & (mapped_voxels < np.asarray(crop_voxels) - 0.5), axis=1)
    cell = np.floor((mapped_voxels + 0.5) / CELL).astype(int) - kept_low
    return inside_crop & np.all((cell >= 0) & (cell < kept_cells), axis=1), ~inside_crop


def matching_loss(us_descriptors, ct_descriptors, alpha, in_fan, weights, matched, sink):
    """
    us_descriptors (256, D) for all US cells; ct_descriptors (C, D); in_fan (256,) bool;
    weights (F, C), matched (F,), sink (F,) for the in-fan rows, in order.
    Returns the loss tensor (Eq. 3), or None when no row has a target.
    """
    matched, sink = np.asarray(matched, bool), np.asarray(sink, bool)
    if not (matched.any() or sink.any()):
        return None
    row_log, sink_row_log, column_log = matching.log_probabilities(us_descriptors[in_fan], ct_descriptors, alpha)
    device = row_log.device
    weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    matched_t, sink_t = torch.as_tensor(matched, device=device), torch.as_tensor(sink, device=device)
    weighted = (weights[matched_t] * (row_log[matched_t] + column_log[matched_t])).sum() + sink_row_log[sink_t].sum()
    return -weighted / (weights[matched_t].sum() + sink_t.sum())
