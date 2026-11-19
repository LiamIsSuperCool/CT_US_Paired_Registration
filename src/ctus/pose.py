"""
Turn predicted matches into a rigid US -> CT transform.

As in Markova et al. (2022): keep the confident matches from the
assignment matrix, then estimate the pose with RANSAC.
"""

import numpy as np
import torch

from .transforms import apply_transform, fit_rigid_transform


def confident_matches(log_assignment, threshold=0.2):
    """
    Pick matches from the assignment matrix.

    A pair (i, j) is kept when
      - its probability A[i, j] is above the threshold, and
      - j is the best CT cell for US cell i AND i is the best US cell for
        CT cell j ("mutual nearest neighbours").

    Parameters
    ----------
    log_assignment : torch.Tensor
        Log assignment matrix of shape (N + 1, M + 1), including the sink.

    Returns
    -------
    us_indices, ct_indices, confidences : np.ndarray
    """

    # Drop the sink row and column
    assignment = log_assignment[:-1, :-1].exp()

    best_ct_for_us = assignment.argmax(dim=1)
    best_us_for_ct = assignment.argmax(dim=0)

    us_indices = torch.arange(assignment.shape[0], device=assignment.device)
    mutual = best_us_for_ct[best_ct_for_us] == us_indices

    confidences = assignment[us_indices, best_ct_for_us]
    keep = mutual & (confidences > threshold)

    return (us_indices[keep].cpu().numpy(),
            best_ct_for_us[keep].cpu().numpy(),
            confidences[keep].cpu().numpy())


MINIMUM_TRIANGLE_AREA_MM2 = 50.0   # half of one 10 mm x 10 mm descriptor cell


def ransac_rigid(us_points, ct_points, inlier_distance_mm=10.0, iterations=2000, seed=0):
    """
    Robustly fit a rigid transform to point matches, ignoring wrong matches.

    Repeatedly fits a transform to 3 random matches and counts how many of
    all matches agree with it (land within inlier_distance_mm). The best
    transform is then re-fitted on all of its agreeing matches.

    Returns
    -------
    matrix : np.ndarray or None
        4x4 US -> CT transform, or None when there are too few matches.

    inliers : np.ndarray
        Boolean array, True for the matches that agree with the final transform.
    """

    number_of_matches = len(us_points)

    if number_of_matches < 3:
        return None, np.zeros(number_of_matches, dtype=bool)

    rng = np.random.default_rng(seed)

    best_inliers = np.zeros(number_of_matches, dtype=bool)

    for _ in range(iterations):
        sample = rng.choice(number_of_matches, size=3, replace=False)

        # Skip samples whose 3 points are (almost) on a line or very close together
        triangle_area = np.linalg.norm(np.cross(us_points[sample[1]] - us_points[sample[0]],
                                                us_points[sample[2]] - us_points[sample[0]])) / 2
        if triangle_area < MINIMUM_TRIANGLE_AREA_MM2:
            continue

        matrix = fit_rigid_transform(us_points[sample], ct_points[sample])

        distances = np.linalg.norm(apply_transform(matrix, us_points) - ct_points, axis=1)
        inliers = distances < inlier_distance_mm

        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < 3:
        return None, best_inliers

    # Final fit on all agreeing matches, then count the matches that agree with that fit
    matrix = fit_rigid_transform(us_points[best_inliers], ct_points[best_inliers])

    distances = np.linalg.norm(apply_transform(matrix, us_points) - ct_points, axis=1)

    return matrix, distances < inlier_distance_mm
