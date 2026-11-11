from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.spatial.distance import pdist

from .images import load_nifti
from .landmarks import load_landmarks

def check_landmark_positions(image, mask, landmarks, kidney_id, modality, mask_radius_mm=10.0)
    """
    Check whether landmarks lie inside an image and near its
    segmented kidney.

    Returns one result dictionary per landmark.
    """ 

    # Convert landmark coordinates from physical space to voxels
    inverse_affine = np.linalg.inv(image.affine)

    voxel_landmarks = nib.affines.apply_affine(inverse_affine, landmarks)

    shape = np.asarray(image.shape)
    
    inside_volume = np.all((voxel_landmarks >= 0) & (voxel_landmarks <= shape - 1), axis=1)

    results = []

    if inside_volume.any():
        valid_points = voxel_landmarks[inside_volume]

        linear_affine = image.affine[:3, :3]
        inverse_linear = np.linalg.inv(linear_affine)

        # Convert he phsyical search radius to voxel extents
        padding = np.ceil(mask_radius_mm * np.linalg.norm(inverse_linear, axis=1)).astype(int) + 1

        start = np.maximum(np.floor(valid_points.min(axis=0)).astype(int) - padding, 0)
        stop = np.minimum(np.ceil(valid_points.max(axis=0)).astype(int) + padding + 1, shape)

        selection = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))

        # Load the relevant mask region
        mask_region = (np.asarray(mask.dataobj[selection]) > 0.5)
    
    # Examine each landmark separately
    for i, point in enumerate(voxel_landmarks):
        is_inside = bool(inside_volume[i])
        inside_mask = None
        nearest_mask_mm = None

        if is_inside:
            # Determine whether trhe nearest voxel is segmented
            nearestr_voxel = np.rint(point).astype(int)

            inside_mask = bool(mask_region[tuple(nearestr_voxel - start)])

            # Extract a smaller region around this landmark
            lower = np.maximum(np.floor(point).astype(int) - padding, start)

            upper = np.minimum(np.ceil(point).astype(int) + padding + 1, stop)

            local_selection = tuple(slice(int(a-s), int(b-s)) for a,b,s in zip(lower, upper, start))

            local_mask = mask_region[local_selection]

            foreground = np.argwhere(local_mask)

            if len(foreground) > 0:
                # Recover their voxel coordinates.
                foreground_voxels = foreground + lower

                # Calculate their displacement from the landmark.
                voxel_differences = foreground_voxels - point

                # Transform displacements into physical millimetres
                physical_differences = (voxel_differences @ linear_affine.T)

                distances = np.linalg.norm(physical_differences, axis=1)

                minimum_distance = float(distances.min())

                if minimum_distance <= mask_radius_mm:
                    nearest_mask_mm = minimum_distance
        
        results.append({
            "kidney_id":kidney_id,
            "modality": modality,
            "landmark": i + 1,
            "inside_volume": is_inside,
            "inside_mask": inside_mask,
            "near_mask": nearest_mask_mm is not None,
            "nearest_mask_mm": (round(nearest_mask_mm,2) if nearest_mask_mm is not None else "")
        })

    return results

def validate_all_pairs(pairs, dataset_root, mask_radius_mm=10.0, geometry_threshold=0.25):
    """
    Validate all discovered CT/US kidney pairs.

    Returns
    -------
    pair_results : list[dict]
        One summary record per CT/US pair.

    landmark_results : list[dict]
        One record per landmark for each modality.
    """

    dataset_root = Path(dataset_root)

    if len(pairs) != 59:
        raise ValueError(f"Expected 59 kidney pairs, found {len(pairs)}.")

    if mask_radius_mm <= 0:
        raise ValueError("mask_radius_mm must be positive.")

    if geometry_threshold < 0:
        raise ValueError("geometry_threshold cannot be negative")

    pair_results = []
    landmark_results = []

    for pair in pairs: 
        patient_id = pair["patient_id"]
        kidney_side = pair["kidney_side"]
        kidney_id = f"{patient_id}{kidney_side}"

        summary = {
            "kidney_id": kidney_id,
            "status": "NO_FLAGS",
            "issues": "",
            "ct_min_separation_mm": "",
            "us_min_separation_mm": "",
            "median_geometry_difference_pct": "",
            "landmarks_outside_volume": 0,
            "landmarks_far_from_mask": 0
        }

        try: 
            # Locate the corresponding landmark files
            ct_landmark_path = (dataset_root / "CT_DATA" / "CT_landmarks_inimg" / "GT_estimated_ldksCT" / f"{kidney_id}_ldkCT.txt")
            us_landmark_path = (dataset_root / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")

            # Locate the segmentation masks.
            ct_mask_path = (dataset_root / "CT_DATA" / "CT_masks" / "GT_estimated_masksCT" / f"{patient_id}_maskCT.nii.gz")
            us_mask_path = (dataset_root / "US_DATA" / "US_masks" / "GT_estimated_masksUS" / f"{kidney_id}_maskUS.nii.gz")
        except:
        finally: