import torch
import torch.nn.functional as F


def ct_cell_grid(grid_shape, device):
    """Coordinates (in cell units) of every cell of a 3D descriptor grid, shape (M, 3)."""

    axes = [torch.arange(size, device=device, dtype=torch.float32) for size in grid_shape]

    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def matching_loss(log_assignment, target_cells, matched, ct_grid_shape, beta=1.0, use_in_loss=None):
    """
    Soft negative log-likelihood loss of Markova et al. (2022), Eq. 3 and 4.

    For a US cell i whose true match lies at position m(i) in the CT grid,
    every CT cell j gets the weight w(i, j) = exp(-beta * |j - m(i)|), so a
    prediction next to the true cell is penalised less than a far one.
    This tolerates the imprecision of the ground-truth transform.

    A US cell without a true match (outside the fan, or mapping outside the
    CT crop) should be assigned to the sink, with weight 1.

    We use the exact (non-rounded) position of m(i), which is a
    slightly smoother version of the paper's nearest-cell m(i).

    Parameters
    ----------
    log_assignment : torch.Tensor
        Shape (N + 1, M + 1), from model.match_scores.

    target_cells : torch.Tensor
        Shape (N, 3), true match position of every US cell in CT cell units.

    matched : torch.Tensor
        Shape (N,), True when the US cell has a true match inside the crop.

    ct_grid_shape : tuple
        Shape of the CT descriptor grid, e.g. (20, 20, 20).

    beta : float
        How quickly the weight falls off with distance (per cell).

    use_in_loss : torch.Tensor or None
        Shape (N,). US cells marked False are left out of the loss
        (used to train only on correspondences close to the kidney).
    """

    grid = ct_cell_grid(ct_grid_shape, log_assignment.device)

    if use_in_loss is not None:
        kept_rows = torch.cat([use_in_loss, torch.ones(1, dtype=torch.bool, device=use_in_loss.device)])
        log_assignment = log_assignment[kept_rows]
        target_cells = target_cells[use_in_loss]
        matched = matched[use_in_loss]

    # Matched US cells: soft weights over all CT cells
    distances = torch.cdist(target_cells[matched], grid)
    weights = torch.exp(-beta * distances)

    matched_rows = log_assignment[:-1][matched, :-1]
    matched_total = (weights * matched_rows).sum()

    # Unmatched US cells: weight 1 on the sink column
    unmatched_total = log_assignment[:-1][~matched, -1].sum()

    total_weight = weights.sum() + (~matched).sum()

    return -(matched_total + unmatched_total) / total_weight


def segmentation_loss(kidney_logits, kidney_fraction):
    """
    Loss for the kidney segmentation target: binary cross-entropy plus soft Dice.

    Cross-entropy alone is dominated by the many background cells (the kidney
    fills only a few percent of a CT crop); the Dice term balances this.

    Parameters
    ----------
    kidney_logits : torch.Tensor
        Network output, one score per cell, shape (B, 1, ...).

    kidney_fraction : torch.Tensor
        Share of each cell that is kidney (0 to 1), same shape.
    """

    cross_entropy = F.binary_cross_entropy_with_logits(kidney_logits, kidney_fraction)

    probability = kidney_logits.sigmoid()
    overlap = (probability * kidney_fraction).sum()
    dice = (2 * overlap + 1) / (probability.sum() + kidney_fraction.sum() + 1)

    return cross_entropy + (1 - dice)
