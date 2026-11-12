import numpy as np


def fit_similarity_transform(source_points, target_points, allow_scaling=True, weights=None):
    """
    Find the transform that best maps one set of 3D points onto another.

    Uses the least-squares method of Umeyama (1991). With
    allow_scaling=False the result is a rigid transform
    (rotation + translation), as in the Kabsch algorithm.

    Parameters
    ----------
    source_points : np.ndarray
        Points to be moved, shape (N, 3). For example US landmarks.

    target_points : np.ndarray
        Matching points to move onto, shape (N, 3). For example CT landmarks.

    allow_scaling : bool
        If True, also estimate one uniform scale factor.

    weights : np.ndarray or None
        Optional importance of each point pair, shape (N,). Default: all equal.

    Returns
    -------
    np.ndarray
        4x4 homogeneous matrix such that
        target ≈ apply_transform(matrix, source).
    """

    source_points = np.asarray(source_points, dtype=np.float64)
    target_points = np.asarray(target_points, dtype=np.float64)

    if source_points.shape != target_points.shape or source_points.shape[1] != 3:
        raise ValueError("Expected two point arrays of the same shape (N, 3).")

    if len(source_points) < 3:
        raise ValueError("At least 3 point pairs are needed to fit a 3D transform.")

    # Normalise the weights so that they sum to 1
    if weights is None:
        weights = np.ones(len(source_points))

    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    # Move both point sets so that their (weighted) centres are at the origin
    source_centre = weights @ source_points
    target_centre = weights @ target_points

    source_centred = source_points - source_centre
    target_centred = target_points - target_centre

    # The best rotation comes from the SVD of the cross-covariance matrix
    covariance = (target_centred * weights[:, None]).T @ source_centred

    U, singular_values, Vt = np.linalg.svd(covariance)

    # Make sure we get a proper rotation and not a mirror image
    correction = np.eye(3)

    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        correction[2, 2] = -1

    rotation = U @ correction @ Vt

    # Optional uniform scale factor
    if allow_scaling:
        source_variance = weights @ (source_centred ** 2).sum(axis=1)
        scale = np.trace(np.diag(singular_values) @ correction) / source_variance
    else:
        scale = 1.0

    translation = target_centre - scale * rotation @ source_centre

    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation

    return matrix


def fit_rigid_transform(source_points, target_points, weights=None):
    """
    Find the rotation + translation that best maps source onto target.

    See fit_similarity_transform for details.
    """

    return fit_similarity_transform(source_points, target_points, allow_scaling=False, weights=weights)


def apply_transform(matrix, points):
    """
    Apply a 4x4 transform to an array of 3D points of shape (N, 3).
    """

    points = np.asarray(points, dtype=np.float64)

    return points @ matrix[:3, :3].T + matrix[:3, 3]


def landmark_errors(matrix, source_points, target_points):
    """
    Distance (mm) between each target point and its transformed source point.

    For landmark 1 (renal pelvis) this is the Target Registration Error (TRE)
    used in the TRUSTED paper.
    """

    moved_points = apply_transform(matrix, source_points)

    return np.linalg.norm(moved_points - np.asarray(target_points), axis=1)


def rotation_angle_degrees(matrix):
    """
    Size of the rotation contained in a 4x4 transform, in degrees.

    Any scaling is removed first, so this also works for similarity transforms.
    """

    linear_part = matrix[:3, :3]
    scale = np.cbrt(np.linalg.det(linear_part))
    rotation = linear_part / scale

    # For a rotation matrix R: trace(R) = 1 + 2 cos(angle)
    cosine = (np.trace(rotation) - 1) / 2
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def pose_error(estimated_matrix, true_matrix, reference_point):
    """
    Rotation (degrees) and translation (mm) difference between two transforms.

    These are the two error measures reported by Markova et al. (2022).

    The translation error depends on where it is measured, because a
    rotation moves points far from the origin more than points near it.
    We therefore measure it at a reference point, for example the
    kidney centre in the source image.
    """

    # The transform that takes the true pose to the estimated pose
    difference = estimated_matrix @ np.linalg.inv(true_matrix)

    rotation_error = rotation_angle_degrees(difference)

    # How far the reference point ends up from where it should be
    reference_point = np.asarray(reference_point, dtype=np.float64).reshape(1, 3)

    true_position = apply_transform(true_matrix, reference_point)
    estimated_position = apply_transform(estimated_matrix, reference_point)

    translation_error = float(np.linalg.norm(estimated_position - true_position))

    return rotation_error, translation_error
