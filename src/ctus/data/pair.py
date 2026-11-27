"""Load and geometrically validate one randomized-US / native-CT pair.

Reference poses are for supervision and evaluation, NEVER network inputs.
All world coordinates use the original NIfTI / landmark coordinate system.
"""

from pathlib import Path

import nibabel as nib
import numpy as np

from ..registration.landmarks import load_landmarks
from ..registration.registration import estimate_landmark_transform 

# Seven TRUSTED landmarks: index 0 is renal pelvis; 1..6 are surface landmarks.
SURFACE_INDICES = (1, 2, 3, 4, 5, 6)
PELVIS_INDEX = 0

def _check_affine(matrix, name):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9)
            or abs(np.linalg.det(matrix[:3, :3])) < 1e-12):
        raise ValueError(f"{name} must be a finite, invertible 4x4 affine")
    
    return matrix


def load_registration_pair(sample_path, dataset_root):
    """
    Connect one saved 2D US slice to its entire CT and reference pose.

    Parameters
    ----------
    sample_path : str or Path
        e.g. Data/Generated_US_2D/418R/418R_landmark_guided_000.npz.
    dataset_root : str or Path
        Path to Data/TRUSTED.

    Returns
    -------
    dict
        US image and geometry, a lazily loaded CT NIfTI object, landmark-derived
        *approximate* reference pose, coordinate maps, and QC-only annotations.

    The function does not read CT voxel intensities or create a training tensor.
    """
    sample_path = Path(sample_path).expanduser().resolve()
    dataset_root = Path(dataset_root).expanduser().resolve()
    if not sample_path.is_file():
        raise FileNotFoundError(f"Missing generated US slice: {sample_path}")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Missing TRUSTED directory: {dataset_root}")

    with np.load(sample_path, allow_pickle=False) as saved:
        required = {
            "image", "mask", "inside_volume", "pixel_to_world",
            "pixel_spacing_mm", "kidney_id", "us_landmarks_world"
        }

        missing = required.difference(saved.files)
        
        if missing:
            raise ValueError(f"Missing NPZ fields: {sorted(missing)}")

        us_image = np.asarray(saved["image"], dtype=np.float32)
        us_mask = np.asarray(saved["mask"], dtype=bool)
        us_inside_volume = np.asarray(saved["inside_volume"], dtype=bool)
        pixel_to_us_world = _check_affine(saved["pixel_to_world"], "pixel_to_world")
        us_pixel_spacing_mm = float(np.asarray(saved["pixel_spacing_mm"]).item())
        kidney_id = str(np.asarray(saved["kidney_id"]).item())
        us_landmarks_saved = np.asarray(saved["us_landmarks_world"], dtype=np.float64)

    if (len(kidney_id) != 4 or not kidney_id[:3].isdigit() or kidney_id[3] not in ("L", "R")):
        raise ValueError(f"Unexpected kidney ID: {kidney_id}")
    
    if not sample_path.name.startswith(f"{kidney_id}_"):
        raise ValueError("NPZ kidney ID does not agree with its filename")
    
    if us_image.ndim != 2 or us_image.size == 0 or not np.isfinite(us_image).all():
        raise ValueError("US image must be a nonempty finite 2D array")
    
    if us_mask.shape != us_image.shape or us_inside_volume.shape != us_image.shape:
        raise ValueError("US image, mask and source-volume validity shape mismatch")
    
    if us_landmarks_saved.shape != (7, 3) or not np.isfinite(us_landmarks_saved).all():
        raise ValueError("Saved US landmarks must be finite (7, 3) coordinates")
    
    if not np.isfinite(us_pixel_spacing_mm) or us_pixel_spacing_mm <= 0:
        raise ValueError("Invalid US pixel spacing")

    # Axes 0 and 1 represent physical distances per pixel; axis 2 is
    # a unit-length plane normal, not a pixel-spacing axis.
    column = pixel_to_us_world[:3, 0] / us_pixel_spacing_mm
    row = pixel_to_us_world[:3, 1] / us_pixel_spacing_mm
    normal = pixel_to_us_world[:3, 2]
    frame_rotation = np.column_stack([column, row, normal])

    if (not np.allclose(frame_rotation.T @ frame_rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(frame_rotation), 1.0, atol=1e-5)):
        raise ValueError("Saved US pixel axes do not form a valid metric frame")

    patient_id = kidney_id[:3]

    ct_path = (dataset_root / "CT_DATA" / "CT_images" / f"{patient_id}_imgCT.nii.gz")
    us_lmk_path = (dataset_root / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")
    ct_lmk_path = (dataset_root / "CT_DATA" / "CT_landmarks_inimg" / "GT_estimated_ldksCT" / f"{kidney_id}_ldkCT.txt")

    if not ct_path.is_file():
        raise FileNotFoundError(f"Missing paired CT: {ct_path}")
    
    ct_image = nib.load(str(ct_path), mmap=True)  # metadata/proxy, not full array
    
    if len(ct_image.shape) != 3:
        raise ValueError(f"CT must be 3D, found shape {ct_image.shape}")
    ct_affine = _check_affine(ct_image.affine, "CT affine")

    us_landmarks = load_landmarks(us_lmk_path)
    ct_landmarks = load_landmarks(ct_lmk_path)

    if not np.allclose(us_landmarks_saved, us_landmarks, rtol=0, atol=1e-5):
        raise ValueError("Saved US landmarks do not match current TRUSTED GT file")

    # Approximate rigid reference using six surface landmarks only.
    # The renal pelvis (index 0) remains held out for evaluation.
    reference_us_to_ct = estimate_landmark_transform(us_landmarks, ct_landmarks, model="rigid", landmark_indices=SURFACE_INDICES,)
    reference_us_to_ct = _check_affine(reference_us_to_ct, "reference_us_to_ct")

    if not np.allclose(reference_us_to_ct[:3, :3].T @ reference_us_to_ct[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("Reference registration is not rigid")

    # Define a local frame whose origin is the centre of the US image.
    # Its axes are measured in millimetres. This is NOT the unknown probe pose.
    height, width = us_image.shape
    centre_pixel = np.array([(width - 1) / 2, (height - 1) / 2, 0.0])
    frame_to_us_world = np.eye(4, dtype=np.float64)
    frame_to_us_world[:3, :3] = frame_rotation
    frame_to_us_world[:3, 3] = nib.affines.apply_affine(pixel_to_us_world, centre_pixel)

    # Maps (column, row, 0) pixels to CT voxels, via original US world space.
    reference_pixel_to_ct_world = reference_us_to_ct @ pixel_to_us_world
    reference_pixel_to_ct_voxel = (np.linalg.inv(ct_affine) @ reference_pixel_to_ct_world)
    reference_frame_to_ct_world = reference_us_to_ct @ frame_to_us_world

    transformed_landmarks = nib.affines.apply_affine(reference_us_to_ct, us_landmarks)

    errors_mm = np.linalg.norm(transformed_landmarks - ct_landmarks, axis=1)

    return {
        "sample_path": sample_path,
        "kidney_id": kidney_id,
        "patient_id": patient_id,
        "us_image": us_image,                     # [row, column]
        "us_mask_qc_only": us_mask,                # not a model input
        "us_inside_volume": us_inside_volume,    # source bounds, not acoustic fan
        "us_pixel_spacing_mm": us_pixel_spacing_mm,
        "pixel_to_us_world": pixel_to_us_world,
        "frame_to_us_world": frame_to_us_world,
        "us_landmarks_qc_only": us_landmarks,
        "ct_path": ct_path,
        "ct_image": ct_image,                     # lazy NiBabel proxy
        "ct_affine": ct_affine,
        "ct_shape_ijk": tuple(int(x) for x in ct_image.shape),
        "ct_spacing_ijk_mm": tuple(np.linalg.norm(ct_affine[:3, :3], axis=0)),
        "ct_landmarks_qc_only": ct_landmarks,
        "reference_us_to_ct": reference_us_to_ct,
        "reference_pixel_to_ct_world": reference_pixel_to_ct_world,
        "reference_pixel_to_ct_voxel": reference_pixel_to_ct_voxel,
        "reference_frame_to_ct_world": reference_frame_to_ct_world,
        "reference_surface_rms_mm": float(np.sqrt(np.mean(errors_mm[list(SURFACE_INDICES)] ** 2))),
        "reference_pelvis_tre_mm": float(errors_mm[PELVIS_INDEX]),
    }

def validate_registration_pair(pair, sample_stride=16):
    """
    Numerically audit coordinate maps and approximate CT coverage.

    Checks are independent of a network. 'Inside CT' is a diagnostic,
    NOT a correctness criterion for the approximate landmark registration.
    """

    if not isinstance(sample_stride, int) or sample_stride < 1:
        raise ValueError("sample_stride must be a positive integer")

    height, width = pair["us_image"].shape

    columns, rows = np.meshgrid(
        np.arange(0, width, sample_stride),
        np.arange(0, height, sample_stride),
        indexing="xy",
    )

    pixels = np.column_stack([columns.ravel(), rows.ravel(), np.zeros(columns.size)]).astype(np.float64)

    us_world = nib.affines.apply_affine(pair["pixel_to_us_world"], pixels)
    
    ct_world_stepwise = nib.affines.apply_affine(pair["reference_us_to_ct"], us_world)
    ct_world_direct = nib.affines.apply_affine(pair["reference_pixel_to_ct_world"], pixels)
    ct_voxel = nib.affines.apply_affine(pair["reference_pixel_to_ct_voxel"], pixels)
    ct_world_roundtrip = nib.affines.apply_affine(pair["ct_affine"], ct_voxel)

    max_chain_error_mm = float(np.max(np.linalg.norm(ct_world_stepwise - ct_world_direct, axis=1)))
    max_roundtrip_error_mm = float(np.max(np.linalg.norm(ct_world_stepwise - ct_world_roundtrip, axis=1)))

    # Unit-length columns after accounting for actual pixel spacing.
    # Check that the local metric frame and pixel frame describe the same plane.
    height, width = pair["us_image"].shape
    local_mm = np.column_stack([
        (pixels[:, 0] - (width - 1) / 2) * pair["us_pixel_spacing_mm"],
        (pixels[:, 1] - (height - 1) / 2) * pair["us_pixel_spacing_mm"],
        np.zeros(len(pixels)),
    ])

    ct_world_via_metric_frame = nib.affines.apply_affine(pair["reference_frame_to_ct_world"], local_mm)
    max_frame_chain_error_mm = float(np.max(np.linalg.norm(ct_world_stepwise - ct_world_via_metric_frame, axis=1)))

    rigid_rotation = pair["reference_frame_to_ct_world"][:3, :3]
    rigid_error = float(np.max(np.abs(rigid_rotation.T @ rigid_rotation - np.eye(3))))

    ct_shape = np.asarray(pair["ct_shape_ijk"], dtype=np.float64)
    inside = np.all((ct_voxel >= 0) & (ct_voxel <= ct_shape - 1), axis=1)
    sampled_mask = pair["us_mask_qc_only"][rows, columns].ravel()
    ct_mask_coverage = (float(inside[sampled_mask].mean()) if np.any(sampled_mask) else None)

    return {
        "max_matrix_chain_error_mm": max_chain_error_mm,
        "max_ct_world_roundtrip_error_mm": max_roundtrip_error_mm,
        "max_frame_chain_error_mm": max_frame_chain_error_mm,
        "max_frame_rotation_orthogonality_error": rigid_error,
        "sampled_pixels": len(pixels),
        "sampled_fraction_inside_ct": float(inside.mean()),
        "sampled_kidney_mask_fraction_inside_ct": ct_mask_coverage,
        "reference_surface_rms_mm": pair["reference_surface_rms_mm"],
        "reference_pelvis_tre_mm": pair["reference_pelvis_tre_mm"],
        "numerical_geometry_pass": bool(
            max_chain_error_mm < 1e-6
            and max_roundtrip_error_mm < 1e-6
            and max_frame_chain_error_mm < 1e-6
            and rigid_error < 1e-6
        ),
    }