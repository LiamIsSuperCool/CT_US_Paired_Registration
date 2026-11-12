import torch


def ct_cell_grid(grid_shape, device):
    """Coordinates (in cell units) of every cell of a 3D descriptor grid, shape (M, 3)."""

    axes = [torch.arange(size, device=device, dtype=torch.float32) for size in grid_shape]

    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def matching_loss(log_assignment, target_cells, matched, ct_grid_shape, beta=1.0):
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
    """

    grid = ct_cell_grid(ct_grid_shape, log_assignment.device)

    # Matched US cells: soft weights over all CT cells
    distances = torch.cdist(target_cells[matched], grid)
    weights = torch.exp(-beta * distances)

    matched_rows = log_assignment[:-1][matched, :-1]
    matched_total = (weights * matched_rows).sum()

    # Unmatched US cells: weight 1 on the sink column
    unmatched_total = log_assignment[:-1][~matched, -1].sum()

    total_weight = weights.sum() + (~matched).sum()

    return -(matched_total + unmatched_total) / total_weight
