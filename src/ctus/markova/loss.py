"""
Training targets and loss (build step 4d). A deliberate change from Markova Eq. 3-4, agreed in
.ai_duo/20261125_100347 and 20261125_121316.

Which US rows are supervised (all rows = descriptor cells of the frame)
    invalid     the cell centre is outside the fan: left out of everything (also the normalisers)
    eligible    in the fan and within 10 mm (in the frame plane) of the GT kidney: supervised
    far         in the fan but not eligible (> 10 mm from the kidney): row-sink target, i.e. "no
                match" (added after the step-6 overfit, .ai_duo/20261125_162034: untrained far rows
                were accepted, 37-43 mm off, and pulled RANSAC to 40-50 deg on sweep-end frames).
                Also in the column normaliser.
Eligible rows are split by where the reference transform sends the cell centre:
    matched     inside the CT crop's cell extent: soft target over real CT cells,
                w_j = exp(-d_j / 10 mm) for cells with d_j <= 15 mm, normalised per row
                (d_j = distance from the mapped point to CT cell centre j)
    unmatched   outside it (including the dropped strip at the far edge): target = the row sink

Loss = mean of the two eligible group means (only groups that are present)
       + 0.5 x mean over far rows of -sink_row_log (0 when there are none):
    matched     -sum_j w_ij (row_log_ij + column_log_ij)     both softmax directions
    unmatched   -sink_row_log_i                               row direction only
    far         -sink_row_log_i                               row direction only, weight 0.5
No CT column-sink and no sink-corner target. A pair with no eligible rows gives no loss (the
caller skips the optimiser step entirely, so weight decay does not act either), even if it has
far rows: the 19 frames without kidney stay out of training, as agreed.
"""

import numpy as np
import torch
from scipy import ndimage

from ctus.markova import matching

TARGET_SCALE_MM = 10.0
TARGET_RADIUS_MM = 15.0
KIDNEY_MARGIN_MM = 10.0
FAR_SINK_WEIGHT = 0.5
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
    and eligible (in the fan and within 10 mm of the kidney in the frame plane).
    """
    rows, columns = _cell_centre_pixels(valid.shape[0])
    in_fan = valid[rows, columns] & valid[rows + 1, columns] & valid[rows, columns + 1] & valid[rows + 1, columns + 1]
    near = kidney_distance(kidney_pixels, pixel_mm) <= KIDNEY_MARGIN_MM
    return in_fan.ravel(), in_fan.ravel() & near


def soft_targets(mapped_voxels, crop_cells, radius_mm=TARGET_RADIUS_MM, voxel_mm=1.25):
    """
    mapped_voxels (R, 3): where eligible US cells land, in crop voxel coordinates.
    crop_cells (3,): descriptor cells per axis of the crop.
    Returns weights (R, C) over the crop's cells (rows sum to 1 for matched rows, 0 otherwise) and
    `matched` (R,) bool.
    """
    crop_cells = np.asarray(crop_cells)
    cell = np.floor((mapped_voxels + 0.5) / CELL).astype(int)
    matched = np.all((cell >= 0) & (cell < crop_cells), axis=1)
    grid = np.stack(np.meshgrid(*[np.arange(c) for c in crop_cells], indexing="ij"), -1).reshape(-1, 3)
    centres = grid * CELL + (CELL - 1) / 2
    distance = np.linalg.norm(mapped_voxels[:, None, :] - centres[None], axis=2) * voxel_mm
    weights = np.exp(-distance / TARGET_SCALE_MM) * (distance <= radius_mm)
    weights[~matched] = 0
    total = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
    matched &= total[:, 0] > 0
    return weights, matched


def matching_loss(us_descriptors, ct_descriptors, alpha, in_fan, eligible, weights, matched,
                  far_sink_weight=FAR_SINK_WEIGHT):
    """
    us_descriptors (256, D) for all US cells; ct_descriptors (C, D);
    in_fan, eligible (256,) bool; weights (E, C) and matched (E,) for the eligible rows, in order.
    Returns the loss tensor, or None when no row is supervised.
    """
    eligible_in_fan = eligible[in_fan]
    if not eligible_in_fan.any():
        return None
    row_log, sink_row_log, column_log = matching.log_probabilities(us_descriptors[in_fan], ct_descriptors, alpha)
    far = torch.as_tensor(~eligible_in_fan, device=row_log.device)
    far_term = -sink_row_log[far].mean() if far.any() and far_sink_weight > 0 else None
    row_log, sink_row_log, column_log = (row_log[eligible_in_fan], sink_row_log[eligible_in_fan],
                                         column_log[eligible_in_fan])
    weights = torch.as_tensor(weights, dtype=torch.float32, device=row_log.device)
    matched = torch.as_tensor(matched, device=row_log.device)
    groups = []
    if matched.any():
        groups.append(-(weights[matched] * (row_log[matched] + column_log[matched])).sum(dim=1).mean())
    if (~matched).any():
        groups.append(-sink_row_log[~matched].mean())
    total = torch.stack(groups).mean()
    return total if far_term is None else total + far_sink_weight * far_term
