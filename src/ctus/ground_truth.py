import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.spatial import cKDTree

from .transforms import apply_transform, fit_rigid_transform


def voxels_to_world(voxel_indices, affine):
    """Convert voxel indices of shape (N, 3) to world coordinates in mm."""

    return nib.affines.apply_affine(affine, voxel_indices)


def select_kidney(ct_mask, ct_affine, ct_landmarks):
    """
    Keep only the kidney that the landmarks belong to.

    The CT masks contain both kidneys. We split the mask into separate
    connected regions and keep the region closest to the landmarks.

    Returns a boolean mask with a single kidney.
    """

    labels, number_of_regions = ndimage.label(ct_mask > 0)

    if number_of_regions == 0:
        raise ValueError("The CT mask is empty.")

    # Landmark centre in voxel coordinates
    centre_world = ct_landmarks.mean(axis=0)
    centre_voxel = nib.affines.apply_affine(np.linalg.inv(ct_affine), centre_world)

    best_label = None
    best_distance = np.inf

    for label in range(1, number_of_regions + 1):
        region_voxels = np.argwhere(labels == label)

        # Ignore tiny fragments
        if len(region_voxels) < 100:
            continue

        region_world = voxels_to_world(region_voxels, ct_affine)
        distance = np.linalg.norm(region_world - centre_world, axis=1).min()

        if distance < best_distance:
            best_distance = distance
            best_label = label

    if best_label is None:
        raise ValueError("No kidney region found in the CT mask.")

    return labels == best_label


def surface_points(mask, affine):
    """
    World coordinates (mm) of the voxels on the boundary of a binary mask.
    """

    mask = mask > 0
    boundary = mask & ~ndimage.binary_erosion(mask)

    return voxels_to_world(np.argwhere(boundary), affine)


def icp_rigid(source_points, target_points, initial_matrix, max_distance_mm=10.0, iterations=100, tolerance_mm=0.01,
              source_landmarks=None, target_landmarks=None):
    """
    Refine a rigid transform with the Iterative Closest Point algorithm.

    At every step, each moved source point is paired with its nearest
    target point, and a new rigid transform is fitted to those pairs.
    Pairs further apart than max_distance_mm are ignored, so parts of the
    surface that are missing in one image do not pull the result away.

    Optionally, fixed landmark pairs are added to every fit. Together the
    landmarks get the same total weight as all surface pairs, which stops
    the surfaces from sliding along each other.

    Parameters
    ----------
    source_points : np.ndarray
        Surface points to move, shape (N, 3). For example the US kidney surface.

    target_points : np.ndarray
        Surface points to move onto, shape (M, 3). For example the CT kidney surface.

    initial_matrix : np.ndarray
        4x4 starting transform, for example from the landmark fit.

    source_landmarks, target_landmarks : np.ndarray or None
        Optional matching landmarks, shape (K, 3), used in every fit.

    Returns
    -------
    matrix : np.ndarray
        Refined 4x4 rigid transform.

    mean_distance : float
        Mean distance (mm) between paired surface points at the end.
    """

    target_tree = cKDTree(target_points)
    matrix = initial_matrix.copy()

    for _ in range(iterations):
        moved = apply_transform(matrix, source_points)
        distances, nearest = target_tree.query(moved)

        close = distances < max_distance_mm

        if close.sum() < 3:
            raise ValueError("ICP failed: too few surface points are close to each other.")

        paired_source = source_points[close]
        paired_target = target_points[nearest[close]]
        weights = np.ones(len(paired_source))

        if source_landmarks is not None:
            # Each landmark gets weight (number of surface pairs / number of landmarks)
            landmark_weight = len(paired_source) / len(source_landmarks)

            paired_source = np.vstack([paired_source, source_landmarks])
            paired_target = np.vstack([paired_target, target_landmarks])
            weights = np.concatenate([weights, np.full(len(source_landmarks), landmark_weight)])

        new_matrix = fit_rigid_transform(paired_source, paired_target, weights)

        # Stop when the points have (almost) stopped moving
        change = np.abs(apply_transform(new_matrix, source_points) - moved).max()
        matrix = new_matrix

        if change < tolerance_mm:
            break

    moved = apply_transform(matrix, source_points)
    distances, _ = target_tree.query(moved)

    return matrix, float(distances.mean())


def dice_after_transform(ct_kidney, ct_affine, us_mask, us_affine, us_to_ct, margin_voxels=10):
    """
    Dice overlap between the CT kidney and the US kidney moved into CT space.

    Only a box around the CT kidney is compared, to keep this fast.
    """

    # Box around the CT kidney
    kidney_voxels = np.argwhere(ct_kidney)
    lower = np.maximum(kidney_voxels.min(axis=0) - margin_voxels, 0)
    upper = np.minimum(kidney_voxels.max(axis=0) + margin_voxels + 1, ct_kidney.shape)

    box = tuple(slice(a, b) for a, b in zip(lower, upper))
    ct_box = ct_kidney[box]

    # World position of every voxel in the box
    grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lower, upper)], indexing="ij"), axis=-1)
    world = voxels_to_world(grid.reshape(-1, 3), ct_affine)

    # Where each of those positions lands in the US image
    ct_to_us_voxel = np.linalg.inv(us_affine) @ np.linalg.inv(us_to_ct)
    us_voxels = nib.affines.apply_affine(ct_to_us_voxel, world)

    # Nearest-neighbour lookup in the US mask (outside the image counts as 0)
    us_values = ndimage.map_coordinates(us_mask.astype(np.float32), us_voxels.T, order=0, cval=0)
    us_box = us_values.reshape(ct_box.shape) > 0.5

    overlap = np.logical_and(ct_box, us_box).sum()

    return float(2 * overlap / (ct_box.sum() + us_box.sum()))
