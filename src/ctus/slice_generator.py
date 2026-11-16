import numpy as np
from pathlib import Path
from .landmarks import load_landmarks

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

    if len(indices) != (3,) or not np.issubdtype(indices.dtype, np.integer):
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