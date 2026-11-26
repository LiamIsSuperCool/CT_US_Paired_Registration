"""Load one saved 2D US image and its FULL native CT for blind inference.

Unlike load_registration_pair(), this function never opens landmark or mask
files and never calculates a reference US->CT pose.
"""

from pathlib import Path

import numpy as np
import torch

from .ct_sliding_window import load_native_ct_volume


def load_full_volume_inference_case(
    us_sample_path,
    trusted_root,
    us_intensity_scale=255.0,
    ct_intensity_scale=1000.0,
):
    """Return model inputs (US, full CT) and non-supervisory metadata."""

    us_sample_path = Path(us_sample_path).expanduser().resolve()
    trusted_root = Path(trusted_root).expanduser().resolve()

    if not us_sample_path.is_file():
        raise FileNotFoundError(f"US sample not found: {us_sample_path}")

    if not np.isfinite(us_intensity_scale) or us_intensity_scale <= 0:
        raise ValueError("us_intensity_scale must be positive and finite.")

    with np.load(us_sample_path, allow_pickle=False) as saved:
        us_image = np.asarray(saved["image"], dtype=np.float32)
        kidney_id = str(np.asarray(saved["kidney_id"]).item())
        us_pixel_spacing_mm = float(np.asarray(saved["pixel_spacing_mm"]).item())

    if (
        len(kidney_id) != 4
        or not kidney_id[:3].isdigit()
        or kidney_id[3] not in ("L", "R")
    ):
        raise ValueError(f"Invalid kidney ID in saved US data: {kidney_id}")

    if us_image.ndim != 2 or not np.isfinite(us_image).all():
        raise ValueError("Saved ultrasound image must be a finite 2D array.")

    patient_id = kidney_id[:3]
    ct_path = (
        trusted_root
        / "CT_DATA"
        / "CT_images"
        / f"{patient_id}_imgCT.nii.gz"
    )

    ct = load_native_ct_volume(ct_path, intensity_scale=ct_intensity_scale)
    us_tensor = torch.from_numpy(
        np.ascontiguousarray(us_image / np.float32(us_intensity_scale))
    ).unsqueeze(0).unsqueeze(0)

    return {
        "inputs": {
            "us": us_tensor,   # [1,1,H,W], no pose information
            "ct": ct["ct"],     # [1,1,K,J,I], CPU, native resolution
        },
        "metadata": {
            "kidney_id": kidney_id,
            "patient_id": patient_id,
            "us_pixel_spacing_mm": us_pixel_spacing_mm,
            "ct_path": ct["ct_path"],
            "ct_shape_ijk": ct["ct_shape_ijk"],
            "ct_affine_ijk_to_world": ct["ct_affine_ijk_to_world"],
            "ct_spacing_ijk_mm": ct["ct_spacing_ijk_mm"],
        },
    }
