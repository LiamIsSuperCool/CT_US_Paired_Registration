from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.spatial.distance import pdist

from .images import load_nifti
from .landmarks import load_landmarks

def check_landmark_positions(image, mask, landmarks, kidney_id, modality, mask_radius_mm=10.0):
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

            ct_image = load_nifti(pair["ct_path"])
            us_image = load_nifti(pair["us_path"])

            ct_mask = load_nifti(ct_mask_path)
            us_mask = load_nifti(us_mask_path)

            ct_landmarks = load_landmarks(ct_landmark_path)
            us_landmarks = load_landmarks(us_landmark_path)

            # Confirm image/mask compatibility
            for modality, image, mask in (("CT", ct_image, ct_mask), ("US", us_image, us_mask)):
                if (not np.allclose(image.affine, mask.affine, atol=1e-4, rtol=0)) or (image.shape != mask.shape):
                    raise ValueError(f"{modality}: image/mask affine mismatch")

            # Check landmark positions in both modalities
            ct_checks = check_landmark_positions(ct_image, ct_mask, ct_landmarks, kidney_id, "CT", mask_radius_mm)

            us_checks = check_landmark_positions(us_image, us_mask, us_landmarks, kidney_id, "US", mask_radius_mm)

            checks = ct_checks + us_checks
            landmark_results.extend(checks)

            ct_distances = pdist(ct_landmarks)
            us_distances = pdist(us_landmarks)

            ct_min = float(ct_distances.min())
            us_min = float(us_distances.min())

            # Relative differences between corresponding inter-landmark distances in CT and Ultrasound
            relative_differences = (np.abs(us_distances - ct_distances) / np.maximum(ct_distances, 1e-6))

            geometry_differences = float(np.median(relative_differences))

            summary["ct_min_separation_mm"] = round (ct_min, 2)
            summary["us_min_separation_mm"] = round (us_min, 2)

            summary["median_geometry_difference_pct"] = round (100 * geometry_differences, 2)

            # Collection sus findings
            issues = []

            outside = [
                f'{r["modality"]}{r["landmark"]}'
                for r in checks
                if not r["inside_volume"]
            ]

            far_from_mask = [
                f'{r["modality"]}{r["landmark"]}'
                for r in checks
                if not r["inside_volume"] and not r["near_mask"]
            ]

            summary["landmarks_outside_volume"] = len(outside)
            summary["landmarks_far_from_mask"] = len(far_from_mask)

            if outside:
                issues.append("Outside of image: " + ", ".join(outside))

            if far_from_mask:
                issues.append("Far from segmentation: " + ", ".join(far_from_mask))

            if ct_min < 1.0:
                issues.append("CT landmarks unusually close.")

            if us_min < 1.0:
                issues.append("US landmarks unusually close.")

            if geometry_differences > geometry_threshold:
                issues.append("CT/US landmark geometry differs")

            if issues:
                summary["status"] = "REVIEW"
                summary["issues"] = "; ".join(issues)

        except (FileNotFoundError, OSError, ValueError, np.linalg.LinAlgError) as error:
            summary["status"] = "ERROR"
            summary["issues"] = (f"{type(error).__name__}: {error}")

        pair_results.append(summary)
        
        print(f'{kidney_id}: {summary["status"]}')

    return pair_results, landmark_results