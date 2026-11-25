"""
CT resampled to the 1.25 mm network grid (build step 4a), cached as int16 HU.

Grid: geometry.ct_grid (same axis directions as the original CT, voxel 0 at the original voxel 0,
last output voxel inside the original extent). All 48 TRUSTED CTs share one axis-aligned
orientation (checked in scripts/build_ct_cache.py), so no reorientation is needed.

Steps
  1. clamp HU below -1024 to -1024 (scanner padding; TRUSTED is already clamped)
  2. anti-aliasing: Gaussian sigma 0.87 mm (the same as the US frames) along every axis whose
     spacing is finer than 1.25 mm; axes at >= 1.25 mm are not filtered (they are upsampled)
  3. trilinear resampling onto the 1.25 mm grid
  4. round to int16

Stored as Data/ct_1.25mm/<patient>.npy (memory-mappable) and <patient>_affine.npy.
"""

import numpy as np
import nibabel as nib
from scipy import ndimage

from ctus.markova import geometry as g

CACHE = g.PROJECT_ROOT / "Data" / "ct_1.25mm"
SIGMA_MM = 0.87
AIR_HU = -1024
TRUNCATE = 4.0


def resample_to_grid(volume, spacing, output_shape, sigma_mm=SIGMA_MM):
    """
    Float HU on the 1.25 mm grid. `volume` is HU on an axis-aligned grid with `spacing` (mm per
    axis); output voxel i on an axis sits at source coordinate i * 1.25 / spacing.
    """
    volume = np.maximum(np.asarray(volume, np.float32), AIR_HU)
    sigma_voxels = [sigma_mm / s if s < g.CT_SPACING_MM else 0.0 for s in spacing]
    if any(sigma_voxels):
        volume = ndimage.gaussian_filter(volume, sigma_voxels, mode="nearest", truncate=TRUNCATE)
    scale = np.asarray([g.CT_SPACING_MM / s for s in spacing])
    return ndimage.affine_transform(volume, scale, offset=0.0, output_shape=tuple(output_shape),
                                    order=1, mode="nearest")


def build_patient(patient):
    """Resample one patient's CT; returns (int16 volume, 1.25 mm affine)."""
    kidney_like = patient + "L"                       # ct_grid only uses the patient number
    image = nib.load(g.ct_image_path(kidney_like))
    affine, shape = g.ct_grid(kidney_like)
    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    resampled = resample_to_grid(np.asarray(image.dataobj), spacing, shape)
    return np.round(resampled).astype(np.int16), affine


def load(patient, mmap=True):
    """Cached CT (int16 HU, memory-mapped) and its affine."""
    volume = np.load(CACHE / f"{patient}.npy", mmap_mode="r" if mmap else None)
    return volume, np.load(CACHE / f"{patient}_affine.npy")
