from pathlib import Path
from .landmarks import load_landmarks

import numpy as np

def estimate_landmark_transform(moving_landmarks, fixed_landmarks, model="similarity", landmark_indices=(2,3,4)):
    """
    Estimate a 3D transformation between corresponding landmarks.

    Parameters
    ----------
    moving_landmarks : np.ndarray
        Ultrasound landmarks, shape (N, 3).

    fixed_landmarks : np.ndarray
        CT landmarks, shape (N, 3).

    model : str
        Either "rigid" or "similarity".

    landmark_indices : tuple or None
        Zero-based indices of the landmarks used for fitting.
        Defaults to (2, 3, 4), corresponding to landmarks 3, 4, 5.
        None uses all available landmarks.

    Returns
    -------
    T : np.ndarray
        A 4x4 transformation matrix mapping US coordinates to CT.
    """

    moving = np.asarray(moving_landmarks, dtype=np.float64)
    fixed = np.asarray(fixed_landmarks, dtype=np.float64)

    # Validate the inputs
    if moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("Moving landmarks must have shape (N, 3).")

    if moving.shape != fixed.shape:
        raise ValueError("Moving and fixed landmarks must have matching shapes.")

    if not np.isfinite(moving).all() or not np.isfinite(fixed).all():
        raise ValueError("Landmarks contain invalid coordinates.")

    if model not in ("rigid", "similarity"):
        raise ValueError("Model must be 'rigid' or 'similarity'.")

    # Select the landmarks used to esimate the transformations
    if landmark_indices is None:
        indices = np.arange(len(moving))
    else:
        indices = np.asarray(landmark_indices)

    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Landmark indicies must be a 1D array of integers.")

    if len(indices) < 3:
        raise ValueError("At least 3 landmarks are required for registration.")

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Landmark indicies must be unique.")

    if np.any(indices < 0) or np.any(indices >= len(moving)):
        raise ValueError("Landmark index out of range.")

    source = moving[indices]
    target = fixed[indices]

    # Calculate the centres of the selected landmark sets.
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    # Centre both sets around the origin
    source_centered = source - source_mean
    target_centered = target - target_mean

    # Check that the selected landmarks are not collinear.
    if (np.linalg.matrix_rank(source_centered) < 2 or np.linalg.matrix_rank(target_centered) < 2):
        raise ValueError("Selected landmarks are geometrically degenerate.")

    # Calculate the cross-covariance matrix
    H = source_centered.T @ target_centered

    # Singular value decomposition.
    U, singular_values, Vt = np.linalg.svd(H)

    # Prevent the transformation from introduction a reflection.
    correction = np.eye(3)
    correction[2,2] = np.sign(np.linalg.det(Vt.T @ U.T))

    # Calaulate the optimal rotation.
    rotation = Vt.T @ correction @ U.T

    # Calculate a uniform scaling.
    scale = 1.0

    if model == "similarity":
        numerator = np.sum(singular_values * np.diag(correction))
        denominator = np.sum(source_centered ** 2)

        scale = numerator / denominator

    # Calculate the translation
    translation = target_mean - scale * (rotation @ source_mean)

    # Construct the final homogeneous transformation matrix
    T = np.eye(4)

    T[:3, :3] = scale * rotation
    T[:3, 3] = translation

    return T


def evaluate_landmark_transform(transform, moving_landmarks, fixed_landmarks, landmark_indices=(2,3,4)):
    """
    Evaluate the alignment between corresponding 3D landmarks.

    Parameters
    ----------
    transform : np.ndarray
        4x4 transformation matrix mapping moving to fixed coordinates.

    moving_landmarks : np.ndarray
        Original ultrasound landmarks, shape (N, 3).

    fixed_landmarks : np.ndarray
        Corresponding CT landmarks, shape (N, 3).

    landmark_indices : tuple or None
        Zero-based indices used to estimate the transformation.
        None indicates that all landmarks were used.

    Returns
    -------
    dict
        Transformed landmarks, individual errors,
        and registration error statistics.
    """

    moving = np.asarray(moving_landmarks, dtype=np.float64)
    fixed = np.asarray(fixed_landmarks, dtype=np.float64)
    T = np.asarray(transform, dtype=np.float64)

    if moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("Moving landmarks must have shape (N, 3).")

    if moving.shape != fixed.shape:
        raise ValueError("Landmark arrays must have identical matrix shapes.")

    if not np.isfinite(moving).all() or not np.isfinite(fixed).all():
        raise ValueError("Landmarks must contain finite coordinates.")

    if T.shape != (4,4) or not np.isfinite(T).all():
        raise ValueError("Transform must be a finite 4x4 matrix.")

    if not np.allclose(T[3], [0,0,0,1]):
        raise ValueError("Invalid homogeneous transformation matrix")

    # identify which landmarks were used during fitting.
    if landmark_indices is None:
        indices = np.arange(len(moving))
    else: 
        indices = np.asarray(landmark_indices)

    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Landmark indices must be integers.")

    if (len(indices) == 0 
        or len(np.unique(indices)) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(moving))):

        raise ValueError("Invalid landmark indices.")

    # Apply the transform to every ultrasound landmarks.
    transformed = moving @ T[:3, :3].T + T[:3, 3]

    # Calculate Euclidean distances to the corresponding CT landmarks.
    errors = np.linalg.norm(transformed - fixed, axis=1)

    # Seperate fitting landmarks from held-out landmarks.
    fitting_mask = np.zeros(len(moving), dtype=bool)
    fitting_mask[indices] = True

    fitting_errors = errors[fitting_mask]
    held_out_errors = errors[~fitting_mask]

    mean_error = float(np.mean(errors))
    median_error = float(np.median(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    fitting_mean = float(np.mean(fitting_errors))

    held_out_mean = None
    held_out_rmse = None

    if len(held_out_errors) > 0:
        held_out_mean = float(np.mean(held_out_errors))
        held_out_rmse = float(np.sqrt(np.mean(held_out_errors ** 2)))

    return {
        "transformed_landmarks": transformed,
        "errors_mm": errors, 
        "mean_error_mm": mean_error,
        "median_error_mm": median_error, 
        "rmse_mm": rmse,
        "fitting_mean_error_mm": fitting_mean,
        "held_out_mean_error_mm": held_out_mean,
        "held_out_rmse_mm": held_out_rmse
    }

def compare_registration_models(pairs, dataset_root, landmark_indices=(2,3,4)):
    """
    Compare rigid and similarity landmark registration
    across all discovered CT/US kidney pairs.

    Parameters
    ----------
    pairs : list[dict]
        Registration pairs returned by discover_pairs().

    dataset_root : Path
        Root directory of the TRUSTED dataset.

    landmark_indices : tuple
        Zero-based landmark indices used for fitting.
        Defaults to landmarks 3, 4, and 5.

    Returns
    -------
    results : list[dict]
        Registration statistics for each pair and model.

    transforms : dict
        Transformation matrices indexed by (kidney_id, model).
    """

    dataset_root = Path(dataset_root)

    results = []
    transforms = {}

    for pair in pairs:
        patient_id = pair["patient_id"]
        kidney_side = pair["kidney_side"]
        kidney_id = f"{patient_id}{kidney_side}"

        # Find the corresponding landmark files
        ct_landmark_path = (dataset_root / "CT_DATA" / "CT_landmarks_inimg" / "GT_estimated_ldksCT" / f"{kidney_id}_ldkCT.txt")
        us_landmark_path = (dataset_root / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")

        # Load landmark coordinates
        ct_landmarks = load_landmarks(ct_landmark_path)
        us_landmarks = load_landmarks(us_landmark_path)

        # Calculate both transformations for this kidney
        for model in ("similarity", "rigid"):
            T = estimate_landmark_transform(
                moving_landmarks=us_landmarks,
                fixed_landmarks=ct_landmarks,
                model=model,
                landmark_indices=landmark_indices
            )

            # Evaluate the transformation.
            evaluation = evaluate_landmark_transform(transform=T, moving_landmarks=us_landmarks, fixed_landmarks=ct_landmarks, landmark_indices=landmark_indices)

            # Extract the transformation scale.
            scale = float(np.linalg.norm(T[:3, 0]))

            # Store the transformation for later use.
            transforms[(kidney_id, model)] = T
            
            # Record its evalution statistics.
            results.append({
                "kidney_id": kidney_id,
                "patient_id": patient_id,
                "model": model,
                "scale": scale,
                "mean_error_mm": evaluation["mean_error_mm"],
                "rmse_mm": evaluation["rmse_mm"],
                "fitting_mean_error_mm": evaluation["fitting_mean_error_mm"],
                "held_out_mean_error_mm": evaluation["held_out_mean_error_mm"],
                "held_out_rmse_mm": evaluation["held_out_rmse_mm"]
            })

        print(f"Completed registration: {kidney_id}")

    return results, transforms