import numpy as np
import nibabel as nib
import csv
import hashlib
import json
import sys

from collections import Counter
from importlib.metadata import version
from ..data.images import load_nifti
from pathlib import Path
from ..registration.landmarks import load_landmarks
from scipy.ndimage import map_coordinates

def plane_from_landmarks(landmarks, landmark_indices = (2,3,4), method="three_points"):
    """
    Define a 3D plane passing through three landmarks.

    Parameters
    ----------
    landmarks : np.ndarray
        Landmark coordinates in US physical space, shape (N, 3).

    landmark_indices : tuple
        Three zero-based landmark indices used to define
        the reference orientation.

    method : str
        "three_points": plane through the selected landmarks.
        "best_fit": least-squares plane through all landmarks.

    Returns
    -------
    plane_to_world : np.ndarray
        4x4 matrix describing the plane's position
        and orientation in US physical coordinates.
    """

    landmarks = np.asarray(landmarks, dtype=np.float64)

    if landmarks.ndim != 2 or landmarks.shape[1] != 3:
        raise ValueError("Landmarks must have shape (N, 3).")

    if not np.isfinite(landmarks).all():
        raise ValueError("Landmarks must have finite coordinates.")

    if method not in ("three_points", "best_fit"):
        raise ValueError("Invalid plane estimation method.")

    indices = np.asarray(landmark_indices)

    if indices.shape != (3,) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Exactly three landmark indices are required.")

    if len(np.unique(indices)) != 3:
        raise ValueError("Landmark indcies must be unique.")

    if np.any(indices < 0) or np.any(indices >= len(landmarks)):
        raise ValueError("Landmark index out of range")
    
    p1, p2, p3 = landmarks[indices]

    # Construct two vectors along the plane
    v1 = p2-p1
    v2 = p3-p1

    v1_length = np.linalg.norm(v1)
    v2_length  =np.linalg.norm(v2)

    if v1_length == 0  or v2_length == 0:
        raise ValueError("Selected landmarks overlap.")

    # Calculate a vector perpendicular to the plane.
    reference_cross = np.cross(v1,v2)
    cross_length = np.linalg.norm(reference_cross)

    # Reject appromximately collinear landmark configurations.
    if cross_length / (v1_length * v2_length) < 1e-3:
        raise ValueError("Selected landmarks are nearly collinear and cannot be used for creating a plane for slicing.")

    reference_normal = reference_cross / cross_length

    if method == "three_points":
        # Original approach: pass through three selected landmarks.
        origin = np.mean([p1, p2, p3], axis=0)
        normal = reference_normal

    else:
        origin = landmarks.mean(axis=0)

        centered = landmarks - origin

        # SVD of landmark positions
        U, singular_values, Vt = np.linalg.svd(centered, full_matrices=False)

        if (len(singular_values) < 2 or singular_values[1] <= 1e-3 * singular_values[0]):
            raise ValueError("Landmarks are nearly colinear and cannot be used for creating a plane for slicing.")

        normal = Vt[-1]

        # Match the normal's direction to the original method
        if np.dot(normal, reference_normal) < 0:
            normal = -normal

    x_axis = v1 - np.dot(v1, normal) * normal
    x_axis /= np.linalg.norm(x_axis)

    y_axis = np.cross(normal, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    
    # Construct the plane's 4x4 coordinate transformations
    plane_to_world = np.eye(4)

    plane_to_world[:3, 0] = x_axis
    plane_to_world[:3, 1] = y_axis
    plane_to_world[:3, 2] = normal
    plane_to_world[:3, 3] = origin

    return plane_to_world

def audit_us_landmark_coplanarity(pairs, dataset_root, tolerance_mm = 0.1, landmark_indices=(2,3,4), method="best_fit"):
    """
    Check whether all seven US landmarks lie on the plane
    defined by landmarks 3, 4, and 5.

    Returns one result dictionary per kidney pair.
    """

    dataset_root = Path(dataset_root)
    results = []

    if tolerance_mm < 0:
        raise ValueError("Tolerance must be non-negative.")

    for pair in pairs:
        kidney_id = (pair["patient_id"] + pair["kidney_side"])

        landmark_path = (dataset_root / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")

        try:
            landmarks = load_landmarks(landmark_path)

            # Construct the plane using landmarks 3, 4, 5.
            plane = plane_from_landmarks(landmarks, landmark_indices=landmark_indices, method=method)

            origin = plane[:3, 3]
            normal = plane[:3, 2]

            # Perpendicular distances from all landmarks.
            distances = np.abs((landmarks - origin) @ normal)

            max_distance = float(np.max(distances))
            rms_distance = float(np.sqrt(np.mean(distances ** 2)))

            status = ("PASS" if max_distance <= tolerance_mm else "REVIEW")

            results.append({
                "kidney_id": kidney_id,
                "status": status,
                "max_distance_mm": max_distance,
                "rms_distance_mm": rms_distance,
                "error": ""
            })

        except (FileNotFoundError, OSError, ValueError, np.linalg.LinAlgError) as error:

            results.append({
                "kidney_id": kidney_id,
                "status": "ERROR",
                "max_distance_mm": None,
                "rms_distance_mm": None,
                "error": str(error)
            })

    return results

def generate_random_planes(landmarks, num_planes=20, min_landmarks=3, max_landmarks=7, landmark_tolerance_mm=3.0, max_tilt_deg=35.0, max_shift_mm=12.0, seed=42, max_attempts=10000, landmark_indices=(2,3,4), reference_method="best_fit"):
    """
    Generate randomized 3D planes around a reference plane
    defined by ultrasound landmarks.

    Parameters
    ----------
    landmarks : np.ndarray
        Ultrasound landmark coordinates in physical space,
        shape (N, 3).

    num_planes : int
        Number of accepted planes to generate.

    min_landmarks : int
        Minimum number of landmarks near each plane.

    max_landmarks : int
        Maximum number of landmarks near each plane.

    landmark_tolerance_mm : float
        Maximum perpendicular distance between a landmark
        and a plane for it to count as nearby.

    max_tilt_deg : float
        Maximum angular deviation from the reference normal.

    max_shift_mm : float
        Maximum displacement along the reference normal.

    seed : int
        Random seed for reproducibility.

    max_attempts : int
        Maximum number of candidate planes to generate.

    landmark_indices : tuple
        Zero-based landmark indices defining the reference
        orientation for the three-point method.

    reference_method : str
        "best_fit" or "three_points".

    Returns
    -------
    accepted_planes : list[dict]
        Accepted plane transformations and metadata.
    """

    # Validate input landmarks.
    landmarks = np.asarray(landmarks, dtype=np.float64)

    if landmarks.ndim != 2 or landmarks.shape[1] != 3:
        raise ValueError("Expected landmarks with shape (N, 3).")

    if not np.isfinite(landmarks).all():
        raise ValueError("Landmarks must contain finite coordinates.")

    if num_planes < 1 or max_attempts < 1:
        raise ValueError("Plane counts must be positive.")

    if not 0 <= min_landmarks <= max_landmarks <= len(landmarks):
        raise ValueError("Invalid landmark count requirements.")

    if landmark_tolerance_mm < 0:
        raise ValueError("Landmark tolerance cannot be negative.")

    if not 0 <= max_tilt_deg < 90:
        raise ValueError("Maximum tilt must be between 0 and 90 degrees.")

    if max_shift_mm < 0:
        raise ValueError("Maximum shift cannot be negative.")

    # Calculate the anatomical reference plane.
    reference_plane = plane_from_landmarks(landmarks, landmark_indices=landmark_indices, method=reference_method)

    reference_origin = reference_plane[:3, 3]

    reference_x = reference_plane[:3, 0]
    reference_y = reference_plane[:3, 1]
    reference_normal = reference_plane[:3, 2]

    # Initialize the random number generator
    rng = np.random.default_rng(seed)

    accepted_planes = []

    max_tilt_rad = np.deg2rad(max_tilt_deg)

    # Generate random candidate planes.
    for attempt in range(max_attempts):
        if len(accepted_planes) >= num_planes:
            break

        cos_tilt = rng.uniform(np.cos(max_tilt_rad), 1.0)

        tilt = np.arccos(cos_tilt)
        azimuth = rng.uniform(0, 2 * np.pi)

        # Calculate the randomized plane normal
        normal = (np.cos(tilt) * reference_normal + np.sin(tilt) * (np.cos(azimuth) * reference_x + np.sin(azimuth) * reference_y))

        normal /= np.linalg.norm(normal)

        # Randomly translate the plane
        shift = rng.uniform(-max_shift_mm, max_shift_mm)

        origin = (reference_origin + shift * reference_normal)

        # Construct axes within the new plane.
        x_axis = (reference_x - np.dot(reference_x, normal) * normal)
        x_axis /= np.linalg.norm(x_axis)

        y_axis = np.cross(normal, x_axis)
        y_axis /= np.linalg.norm(y_axis)

        # Construct the 4x4 plane transformation
        plane = np.eye(4)

        plane[:3, 0] = x_axis
        plane[:3, 1] = y_axis
        plane[:3, 2] = normal
        plane[:3, 3] = origin

        # Calculate landmark distances
        distances = np.abs((landmarks - origin) @ normal)

        nearby = np.flatnonzero(distances <= landmark_tolerance_mm)

        landmark_count = len(nearby)

        # Reject planes not satisfying the requirements
        if not min_landmarks <= landmark_count <= max_landmarks:
            continue

        # Store the accepted plane and its metadata.
        accepted_planes.append({
            "plane_to_world": plane,
            "landmark_count": landmark_count,
            "nearby_landmarks": (nearby + 1).tolist(),
            "landmark_distances_mm": distances,
            "tilt_deg": float(np.rad2deg(tilt)),
            "reference_normal_shift_mm": float(shift),
            "reference_method": reference_method,
            "seed": seed,
            "attempt": attempt + 1
        })
        
    # Check that enough valid planes were generated.
    if len(accepted_planes) < num_planes:
        raise RuntimeError(
            f"Generated only {len(accepted_planes)} of "
            f"{num_planes} requested planes after "
            f"{max_attempts} attempts. "
            "Try relaxing the selection constraints."
        )

    return accepted_planes

def extract_us_slice_whole(us_image, us_mask, plane_to_world, output_shape=(192, 192), pixel_spacing_mm=0.5, max_roi_voxels=60_000_000):
    """
    Extract a 2D ultrasound image and kidney mask from
    a 3D ultrasound volume using an arbitrary plane.

    Parameters
    ----------
    us_image : nib.Nifti1Image
        Original 3D ultrasound image.

    us_mask : nib.Nifti1Image
        Corresponding 3D kidney segmentation mask.

    plane_to_world : np.ndarray
        4x4 transformation describing the sampling plane
        in the ultrasound image's physical coordinate system.

    output_shape : tuple
        Output image dimensions (height, width).

    pixel_spacing_mm : float
        Physical spacing of the extracted pixels.

    max_roi_voxels : int
        Maximum number of voxels to load in the source
        region, to limit memory usage.

    Returns
    -------
    dict
        Extracted image, mask, spatial transformation,
        and diagnostic information.
    """

    # Validate the function inputs
    if us_image.shape != us_mask.shape:
        raise ValueError("US image and mask shapes do not match.")

    if not np.allclose(us_image.affine, us_mask.affine, atol=1e-4,rtol=0):
        raise ValueError("US image and mask affines do not match.")

    plane = np.asarray(plane_to_world, dtype=np.float64)

    if plane.shape != (4, 4) or not np.isfinite(plane).all():
        raise ValueError("Expected a finite 4x4 plane matrix.")

    if not np.allclose(plane[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous plane matrix.")

    R = plane[:3, :3]

    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)):
        raise ValueError("Plane axes must form a valid rotation.")

    if (len(output_shape) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1 for v in output_shape)):
        raise ValueError("output_shape must contain two positive integers.")

    if not np.isfinite(pixel_spacing_mm) or pixel_spacing_mm <= 0:
        raise ValueError("pixel_spacing_mm must be positive.")

    height, width = output_shape

    # Construct the pixel-to-world transformation.
    pixel_to_world = np.eye(4)

    pixel_to_world[:3, 0] = (plane[:3, 0] * pixel_spacing_mm)
    pixel_to_world[:3, 1] = (plane[:3, 1] * pixel_spacing_mm)
    pixel_to_world[:3, 2] = plane[:3, 2]

    # Position the centre of the image at the plane origin.
    pixel_to_world[:3, 3] = (plane[:3, 3] - ((width - 1) / 2) * pixel_to_world[:3, 0] - ((height - 1) / 2) * pixel_to_world[:3, 1])

    # Generate the 2D pixel grid.
    columns, rows = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")

    pixel_coordinates = np.column_stack((columns.ravel(), rows.ravel(), np.zeros(height * width)))

    # Convert the pixel coordinates to US physical coordinates
    physical_coordinates = nib.affines.apply_affine(pixel_to_world, pixel_coordinates)

    # Convert the physical coordinates into US voxel indices.
    world_to_voxel = np.linalg.inv(us_image.affine)

    voxel_coordinates = nib.affines.apply_affine(world_to_voxel, physical_coordinates)

    # Identify pixels lying inside the original 3D volume.
    volume_shape = np.asarray(us_image.shape)

    valid = np.all((voxel_coordinates >= 0) & (voxel_coordinates <= volume_shape - 1), axis=1)

    if not np.any(valid):
        raise ValueError("The sampling plane does not intersect the ultrasound volume.")

    # Initialize the output arrays   
    image_values = np.zeros(height * width, dtype=np.float32)
    mask_values = np.zeros(height * width, dtype=bool)

    # Determine the source region needed for sampling.
    valid_coordinates = voxel_coordinates[valid]

    lower = np.maximum(np.floor(valid_coordinates.min(axis=0)).astype(int) - 1, 0)
    upper = np.minimum(np.ceil(valid_coordinates.max(axis=0)).astype(int) + 2, volume_shape)

    roi_shape = upper - lower
    roi_voxels = int(np.prod(roi_shape))

    if roi_voxels > max_roi_voxels:
        raise ValueError(f"Required source region contains {roi_voxels:,} voxels. Reduce the field of view or implment chunked sampling.")

    selection = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))

    # Convert original voxel indices into local ROI coordinates.
    local_coordinates = (valid_coordinates - lower).T

    image_region = np.asarray(us_image.dataobj[selection], dtype=np.float32)
    image_values[valid] = map_coordinates(image_region, local_coordinates, order=1, mode="nearest", prefilter=False)

    del image_region

    # Sample segmentation labels with nearest-neighbour interpolation
    mask_region = np.asarray(us_mask.dataobj[selection], dtype=np.float32)

    mask_values[valid] = (
        map_coordinates(
            mask_region,
            local_coordinates,
            order=0,
            mode="nearest",
            prefilter=False
        ) > 0.5
    )

    del mask_region

    # Restore the requested 2D shapes
    image_2d = image_values.reshape(height, width)
    mask_2d = mask_values.reshape(height, width)
    valid_2d = valid.reshape(height, width)

    # Check whether segmented kidney tissues touches any of the four image boundaries
    touches_border = bool(
        mask_2d[0, :].any() or
        mask_2d[-1, :].any() or
        mask_2d[:, 0].any() or
        mask_2d[:, -1].any())

    return {
        "image": image_2d,
        "mask": mask_2d,
        "inside_volume": valid_2d,
        "pixel_to_world": pixel_to_world,
        "plane_to_world": plane_to_world,
        "pixel_spacing_mm": pixel_spacing_mm,
        "mask_pixels": int(mask_2d.sum()),
        "mask_fraction": float(mask_2d.mean()),
        "mask_touches_border": touches_border
    }

def extract_us_slice(us_image, us_mask, plane_to_world, output_shape=(192, 192), pixel_spacing_mm=0.5, max_roi_voxels=60_000_000, tile_size=64):
    
    """
    Extract a 2D ultrasound image and kidney mask from
    a 3D ultrasound volume using an arbitrary plane.

    This tiled version samples the output image in smaller
    blocks to reduce memory usage for large oblique fields
    of view.

    Parameters
    ----------
    us_image : nib.Nifti1Image
        Original 3D ultrasound image.

    us_mask : nib.Nifti1Image
        Corresponding 3D kidney segmentation mask.

    plane_to_world : np.ndarray
        4x4 transformation describing the sampling plane
        in the ultrasound image's physical coordinate system.

    output_shape : tuple
        Output image dimensions (height, width).

    pixel_spacing_mm : float
        Physical spacing of the extracted pixels.

    max_roi_voxels : int
        Maximum number of source voxels allowed for any
        individual tile ROI.

    tile_size : int
        Tile width/height in output pixels.

    Returns
    -------
    dict
        Extracted image, mask, spatial transformation,
        and diagnostic information.
    """

    # Validate inputs
    if us_image.shape != us_mask.shape:
        raise ValueError("US image and mask shapes do not match.")

    if not np.allclose(us_image.affine, us_mask.affine, atol=1e-4, rtol=0):
        raise ValueError("US image and mask affines do not match.")

    plane = np.asarray(plane_to_world, dtype=np.float64)

    if plane.shape != (4, 4) or not np.isfinite(plane).all():
        raise ValueError("Expected a finite 4x4 plane matrix.")

    if not np.allclose(plane[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous plane matrix.")

    R = plane[:3, :3]

    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)):
        raise ValueError("Plane axes must form a valid rotation.")

    if (len(output_shape) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1 for v in output_shape)):
        raise ValueError("output_shape must contain two positive integers.")

    if not np.isfinite(pixel_spacing_mm) or pixel_spacing_mm <= 0:
        raise ValueError("pixel_spacing_mm must be positive.")

    if not isinstance(tile_size, (int, np.integer)) or tile_size < 1:
        raise ValueError("tile_size must be a positive integer.")

    height, width = output_shape

    # Construct the pixel-to-world transform matrix
    pixel_to_world = np.eye(4)

    pixel_to_world[:3, 0] = plane[:3, 0] * pixel_spacing_mm
    pixel_to_world[:3, 1] = plane[:3, 1] * pixel_spacing_mm
    pixel_to_world[:3, 2] = plane[:3, 2]

    # Position the centre of the image at the plane origin.
    pixel_to_world[:3, 3] = (plane[:3, 3] - ((width - 1) / 2) * pixel_to_world[:3, 0] - ((height - 1) / 2) * pixel_to_world[:3, 1])

    columns, rows = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")
    
    pixel_coordinates = np.column_stack((columns.ravel(), rows.ravel(), np.zeros(height * width)))

    # Convert the pixel coordinates to US physical coordinates
    physical_coordinates = nib.affines.apply_affine(pixel_to_world, pixel_coordinates)

    # Convert the physical coordinates into US voxel indices.
    world_to_voxel = np.linalg.inv(us_image.affine)

    voxel_coordinates = nib.affines.apply_affine(world_to_voxel, physical_coordinates)

    # Identify pixels lying inside the original 3D volume.
    volume_shape = np.asarray(us_image.shape)

    valid = np.all((voxel_coordinates >= 0) & (voxel_coordinates <= volume_shape - 1), axis=1)

    if not np.any(valid):
        raise ValueError("The sampling plane does not intersect the ultrasound volume.")

    valid_2d = valid.reshape(height, width)

    # Initialize the output arrays   
    image_values = np.zeros(height * width, dtype=np.float32)
    mask_values = np.zeros(height * width, dtype=bool)

    # This allows for mapping a tile back to flat indices from the full output image
    flat_indices = np.arange(height * width).reshape(height, width)

    # Track the largest tile ROI we encounter for future debugging purposes.
    largest_tile_roi_voxels = 0

    # Process the output image tile by tile
    for row_start in range(0, height, tile_size):
        row_end = min(row_start + tile_size, height)

        for col_start in range(0, width, tile_size):
            col_end = min(col_start + tile_size, width)

            # Find the pixels in this tile that are inside the source volume.
            tile_valid_mask = valid_2d[row_start:row_end, col_start:col_end]

            if not np.any(tile_valid_mask):
                continue

            tile_flat_indices = flat_indices[row_start:row_end, col_start:col_end][tile_valid_mask]

            tile_voxel_coordinates = voxel_coordinates[tile_flat_indices]

            lower = np.maximum(np.floor(tile_voxel_coordinates.min(axis=0)).astype(int) - 1, 0)
            upper = np.minimum(np.ceil(tile_voxel_coordinates.max(axis=0)).astype(int) + 2, volume_shape)

            roi_shape = upper - lower
            roi_voxels = int(np.prod(roi_shape))

            if roi_voxels > max_roi_voxels:
                raise ValueError(f"Tile ROI contains {roi_voxels:,} voxels, which exceeds the allowed maximum of {max_roi_voxels:,}. Reduce field of view, tile size, or increase the limit.")

            largest_tile_roi_voxels = max(largest_tile_roi_voxels, roi_voxels)

            selection = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))

            # Convert global vertex coordinates into local ROI coordinates.
            local_coordinates = (tile_voxel_coordinates - lower).T

            # Sample intensities (lerp)
            image_region = np.asarray(us_image.dataobj[selection], dtype=np.float32)

            image_values[tile_flat_indices] = map_coordinates(
                image_region,
                local_coordinates,
                order=1,
                mode="nearest",
                prefilter=False
            )

            del image_region

            # Sample mask labels (nearest neighbour)
            mask_region = np.asarray(us_mask.dataobj[selection], dtype=np.float32)
            mask_values[tile_flat_indices] = (
                map_coordinates(
                    mask_region,
                    local_coordinates,
                    order=0,
                    mode="nearest",
                    prefilter=False
                ) > 0.5
            )

            del mask_region

    # Restore 2D output arrays
    image_2d = image_values.reshape(height, width)
    mask_2d = mask_values.reshape(height, width)

    touches_border = bool(
        mask_2d[0, :].any() or
        mask_2d[-1, :].any() or
        mask_2d[:, 0].any() or
        mask_2d[:, -1].any())

    return {
        "image": image_2d,
        "mask": mask_2d,
        "inside_volume": valid_2d,
        "pixel_to_world": pixel_to_world,
        "plane_to_world": plane.copy(),
        "pixel_spacing_mm": float(pixel_spacing_mm),
        "mask_pixels": int(mask_2d.sum()),
        "mask_fraction": float(mask_2d.mean()),
        "mask_touches_border": touches_border,
        "largest_tile_roi_voxels": largest_tile_roi_voxels,
        "tile_size": int(tile_size)
    }

def _assess_extracted_slice(sample, landmarks, min_landmarks, max_landmarks, landmark_tolerance_mm, min_kidney_area_mm2, min_border_mm, min_volume_fraction):
    """
    Assess whether an extracted ultrasound slice is suitable
    for inclusion in the generated dataset.

    Returns
    -------
    reasons : list[str]
        Reasons for rejecting the slice. Empty if accepted.

    diagnostics : dict
        Measurements describing the extracted slice.
    """

    mask = sample["mask"]
    height, width = mask.shape
    spacing = sample["pixel_spacing_mm"]

    # Calculate the kidney's cross-sectional area.
    kidney_pixels = np.argwhere(mask)

    area_mm2 = len(kidney_pixels) * spacing**2

    # Measure the distance from the kidney to the image edges.
    if len(kidney_pixels) > 0:
        rows, columns = kidney_pixels.T

        clearance_mm = float(
            min(
                rows.min(),
                height - 1 - rows.max(),
                columns.min(),
                width - 1 - columns.max()
            ) * spacing
        )
    else:
        clearance_mm = 0.0

    # Convert landmarks into the extracted image coordinates.
    pixel_landmarks = nib.affines.apply_affine(np.linalg.inv(sample["pixel_to_world"]), landmarks)

    # Determine which landmarks are near the plane
    close_to_plane = (np.abs(pixel_landmarks[:, 2]) <= landmark_tolerance_mm)

    # Determine which landmarks are inside the finite image.
    inside_image = (
        (pixel_landmarks[:, 0] >= 0) &
        (pixel_landmarks[:, 0] <= width - 1) &
        (pixel_landmarks[:, 1] >= 0) &
        (pixel_landmarks[:, 1] <= height - 1) 
    )

    visible_landmarks = (np.flatnonzero(close_to_plane & inside_image) + 1).tolist()

    # Fraction of output pixels inside the source voulme.
    volume_fraction = float(sample["inside_volume"].mean())

    # Determine whether the slice meets the requirements
    reasons = []

    if area_mm2 < min_kidney_area_mm2:
        reasons.append("small_kidney_section")

    if clearance_mm < min_border_mm:
        reasons.append("kidney_near_border")

    if volume_fraction < min_volume_fraction:
        reasons.append("out_of_volume_pixels")

    if not min_landmarks <= len(visible_landmarks) <= max_landmarks:
        reasons.append("finite_landmark_count")

    diagonstics = {
        "kidney_area_mm2": round(area_mm2, 3),
        "border_clearance_mm": round(clearance_mm, 3),
        "volume_fraction": round(volume_fraction, 6),
        "visible_landmarks": visible_landmarks
    }

    return reasons, diagonstics

def generate_us_slice_dataset(
        pairs,
        dataset_root,
        output_dir,
        landmark_slices_per_kidney=10,
        anatomical_slices_per_kidney=10,
        output_shape=(256,256),
        pixel_spacings_mm=(0.5, 0.625, 0.75),
        landmark_tolerance_mm=3.0,
        max_tilt_deg=35.0,
        max_shift_mm=12.0,
        min_kidney_area_mm2=300.0,
        min_border_mm=5.0,
        min_volume_fraction=0.9,
        min_angle_separation_deg=5.0,
        min_shift_separation_mm=3.0,
        candidate_multiplier=8,
        max_attempts=20000,
        tile_size=64,
        seed=42,
        reference_method="best_fit"
    ):
     
    """
    Generate and save reproducible 2D ultrasound slices.

    Uses randomized planes, tiled extraction, and
    quality-based acceptance.

    Requires an empty output directory.
    Does not delete or overwrite existing datasets.

    Returns
    -------
    records : list[dict]
        Manifest records for all accepted slices.
    """

    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)

    # Prevent accidental overwriting.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    if not pairs:
        raise ValueError("No CT/US pairs supplied.")

    if (landmark_slices_per_kidney < 0 or anatomical_slices_per_kidney < 0):
        raise ValueError("Slice counts must be nonnegative.")

    if (landmark_slices_per_kidney + anatomical_slices_per_kidney == 0):
        raise ValueError("Request at least one slice per kidney.")

    if (not pixel_spacings_mm or any(not np.isfinite(s) or s <= 0 for s in pixel_spacings_mm)):
        raise ValueError("Pixel spacings must be positive.")

    if candidate_multiplier < 1 or max_attempts < 1:
        raise ValueError("Invalid generation attempt settings.")

    if min_kidney_area_mm2 <= 0 or min_border_mm < 0:
        raise ValueError("Invalid kidney quality thresholds.")

    if not 0 <= min_volume_fraction <= 1:
        raise ValueError("Invalid minimum volume fraction.")

    # Store the complete generation configuration.
    settings = {
        "landmark_slices_per_kidney": landmark_slices_per_kidney,
        "anatomical_slices_per_kidney": anatomical_slices_per_kidney,
        "output_shape": list(output_shape),
        "pixel_spacings_mm": list(pixel_spacings_mm),
        "landmark_tolerance_mm": landmark_tolerance_mm,
        "max_tilt_deg": max_tilt_deg,
        "max_shift_mm": max_shift_mm,
        "min_kidney_area_mm2": min_kidney_area_mm2,
        "min_border_mm": min_border_mm,
        "min_volume_fraction": min_volume_fraction,
        "min_angle_separation_deg": min_angle_separation_deg,
        "min_shift_separation_mm": min_shift_separation_mm,
        "candidate_multiplier": candidate_multiplier,
        "max_attempts": max_attempts,
        "tile_size": tile_size,
        "seed": seed,
        "reference_method": reference_method
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    # Marker used by the future cleanup logic
    (output_dir / "_GENERATED_BY_CTUS.txt").write_text("Generated by the CT/US 2D slice dataset pipeline.\n", encoding="utf-8")

    records=[]
    rejected = Counter()

    # Caregory name, requested count, minimum and maximum landmark counts, and category identifier.
    categories = (("landmark_guided", landmark_slices_per_kidney, 3,4,0), ("anatomical", anatomical_slices_per_kidney, 0,2,1))

    # Process each CT/US kidney pair.
    for pair in pairs:
        patient_id = str(pair["patient_id"])
        kidney_side = pair["kidney_side"]
        kidney_id = f"{patient_id}{kidney_side}"

        # Load the ultrasound volume and segmentation.
        us_image = load_nifti(pair["us_path"])
        us_mask = load_nifti(dataset_root / "US_DATA" / "US_masks" / "GT_estimated_masksUS" / f"{kidney_id}_maskUS.nii.gz")
        landmarks = load_landmarks(dataset_root / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")

        for category, target, minimum, maximum, class_id in categories:
            if target == 0:
                continue

            # Derive a reproducible seed for this kidney/category
            case_seed = int(
                np.random.SeedSequence(
                [
                    seed,
                    int(patient_id),
                    0 if kidney_side == "L" else 1,
                    class_id
                ]).generate_state(1)[0]
            )

            # Generate more candidates than required, allowing some to fail the image-quality checks
            candidates = generate_random_planes(
                landmarks=landmarks,
                num_planes=target * candidate_multiplier,
                min_landmarks=minimum,
                max_landmarks=maximum,
                landmark_tolerance_mm=landmark_tolerance_mm,
                max_tilt_deg=max_tilt_deg,
                max_shift_mm=max_shift_mm,
                max_attempts=max_attempts,
                seed=case_seed,
                reference_method=reference_method
            )

            selected_planes = []

            for candidate in candidates:
                plane = candidate["plane_to_world"]

                # Reject near-duplicate planes.
                is_duplicate = False

                for previous in selected_planes:
                    angle = np.rad2deg(np.arccos(np.clip(np.dot(plane[:3, 2], previous[:3, 2]), -1, 1)))
                    shift_difference = abs(np.dot(plane[:3, 3] - previous[:3, 3], previous[:3, 2]))
                    
                    if (angle < min_angle_separation_deg and shift_difference < min_shift_separation_mm):
                        is_duplicate = True
                        break

                if is_duplicate:
                    rejected["near_duplicate_plane"] += 1
                    continue

                accepted_sample = None
                diagnostics = None

                # Try progressively larger physical fields of view
                for spacing in pixel_spacings_mm:
                    try:
                        sample = extract_us_slice(
                            us_image=us_image,
                            us_mask = us_mask,
                            plane_to_world=plane,
                            output_shape=output_shape,
                            pixel_spacing_mm=spacing,
                            tile_size=tile_size
                        )

                    except ValueError as error:
                        if ("does not intersect the ultrasound volume" in str(error)):
                            rejected["plane_outside_volume"] += 1
                            break

                        raise
                    reasons, info = _assess_extracted_slice(
                        sample=sample,
                        landmarks=landmarks,
                        min_landmarks=minimum,
                        max_landmarks=maximum,
                        landmark_tolerance_mm=landmark_tolerance_mm,
                        min_kidney_area_mm2=min_kidney_area_mm2,
                        min_border_mm=min_border_mm,
                        min_volume_fraction=min_volume_fraction
                    )

                    if not reasons:
                        accepted_sample = sample
                        diagnostics = info
                        break

                    for reason in reasons:
                        rejected[reason] += 1

                if accepted_sample is None:
                    continue

                # Create the filename for this accepted sample.
                sample_index = len(selected_planes)

                filename = (f"{kidney_id}_{category}_{sample_index:03d}.npz")
                sample_path = output_dir / kidney_id / filename

                sample_path.parent.mkdir(parents=True, exist_ok=True)

                # save the image, mask and spatial geometry
                np.savez_compressed(
                    sample_path,
                    image=accepted_sample["image"].astype(np.float32),
                    mask=accepted_sample["mask"].astype(np.uint8),
                    inside_volume=accepted_sample["inside_volume"].astype(np.uint8),
                    pixel_to_world=accepted_sample["pixel_to_world"],
                    plane_to_world=accepted_sample["plane_to_world"],
                    pixel_spacing_mm=accepted_sample["pixel_spacing_mm"],
                    kidney_id=kidney_id,
                    us_landmarks_world=landmarks
                )

                # Record the sample in the dataset manfiest
                records.append({
                    "sample_path": sample_path.relative_to(output_dir).as_posix(),
                    "kidney_id": kidney_id,
                    "patient_id": patient_id,
                    "category": category,
                    "pixel_spacing_mm": accepted_sample["pixel_spacing_mm"],
                    "fov_mm": round(output_shape[1] * accepted_sample["pixel_spacing_mm"], 3),
                    "mask_pixels": accepted_sample["mask_pixels"],
                    "mask_fraction": round(accepted_sample["mask_fraction"], 6),
                    "kidney_area_mm2": diagnostics["kidney_area_mm2"],
                    "border_clearance_mm": diagnostics["border_clearance_mm"],
                    "volume_fraction": diagnostics["volume_fraction"],
                    "visible_landmarks": json.dumps(diagnostics["visible_landmarks"]),
                    "generator_nearby_landmarks": json.dumps(candidate["nearby_landmarks"]),
                    "tilt_deg": candidate["tilt_deg"],
                    "reference_normal_shift_mm": candidate["reference_normal_shift_mm"],
                    "case_seed": case_seed,
                    "candidate_attempt": candidate["attempt"],
                    "source_us_image": str(pair["us_path"]),
                    "source_ct_image": str(pair["ct_path"])
                })

                selected_planes.append(plane)

                if len(selected_planes) >= target:
                    break

            # Do not silently accept an incomplete dataset.
            if len(selected_planes) < target:
                raise RuntimeError(f"{kidney_id} {category}: generated {len(selected_planes)} / {target} valid slices. Increase candidate_multiplier or relax the quality requirements. Rejections: {dict(rejected)}")

        print(f"Generated slices for {kidney_id}")

    # Save the dataset manifest
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))

        writer.writeheader()
        writer.writerows(records)
        
    # Record generator's source-code version
    generator_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


    # Save machine-readable settings for dataset compatibility checks.
    settings_metadata = {"settings": settings, "source_dataset": str(dataset_root.resolve()), "generator_sha256": generator_hash}

    (output_dir / "settings.json").write_text(json.dumps(settings_metadata, indent=2) + "\n", encoding="utf-8")


    # Generate documnetation for reproducability
    readme = (
        "Generated 2D Ultrasound Dataset\n\n"
        "These are resampled planes from TRUSTED 3D ultrasound volumes, not independently acquired 2D probe frames.\n\n" \
        f"Source dataset: '{dataset_root}'\n\n"
        f"Kidney pairs: {len(pairs)}\n\n"
        f"Generated slices: {len(records)}\n\n"
        "## Generated settings:\n\n"
        "```json\n"
        + json.dumps(settings, indent=2)
        + "\n```\n\n"
        f"Generator source SHA-256: `{generator_hash}`\n\n"
        f"Python: {sys.version.split()[0]}\n\n"
        f"NumPy: {np.__version__}\n\n"
        f"NiBabel: {nib.__version__}\n\n"
        f"SciPy: {version('scipy')}\n\n"
        "## Saved Data\n\n"
        "Each NPZ contains the ultrasound image, binary kidney "
        "mask, source-volume validity mask, pixel-to-world "
        "transform, plane-to-world transform, pixel spacing, "
        "kidney ID, and original ultrasound landmarks.\n\n"
        "The manifest.csv file contains the settings and "
        "quality measurements for each accepted slice.\n\n"
        "Landmark counts refer to landmarks near the plane "
        "AND inside the finite output image.\n\n"
        "All images have the configured output dimensions. "
        "Physical pixel spacing may vary between samples.\n\n"
        "## Dataset Splitting\n\n"
        "No training, validation or test split has been "
        "assigned. Splits must be grouped by patient to "
        "prevent data leakage.\n\n"
        "## Candidate Rejections\n\n"
        "Counts include rejected field-of-view attempts.\n\n"
        "```json\n"
        + json.dumps(dict(rejected), indent=2)
        + "\n```\n"
    )

    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    return records