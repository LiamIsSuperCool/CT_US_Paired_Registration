"""
Resample all TRUSTED images and ground-truth masks to 1.25 mm voxels.

Markova et al. (2022) resample both modalities to a uniform 1.25 mm spacing.
Working at this resolution also makes every later step much faster
(a 3D US image shrinks from ~600 million voxels to ~9 million).

Output (in Data/preprocessed_1.25mm/):
    CT/<patient>_imgCT.nii.gz    CT intensities in Hounsfield units (int16)
    CT/<patient>_maskCT.nii.gz   kidney mask, both kidneys (uint8, 0 or 1)
    US/<kidney>_imgUS.nii.gz     US intensities (uint8), on-screen display removed
    US/<kidney>_maskUS.nii.gz    kidney mask (uint8, 0 or 1)
    US/<kidney>_fovUS.nii.gz     region inside the ultrasound fan (uint8, 0 or 1)

The world coordinates (affines) are kept, so the original landmark
files still line up with the resampled images.

Run from the project root:
    .venv/bin/python scripts/preprocess_dataset.py

To go faster, split the work over several processes, for example in 3 terminals:
    .venv/bin/python scripts/preprocess_dataset.py --part 1 --of 3
    .venv/bin/python scripts/preprocess_dataset.py --part 2 --of 3
    .venv/bin/python scripts/preprocess_dataset.py --part 3 --of 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from ctus.dataset import discover_pairs
from ctus.images import load_nifti
from ctus.preprocessing import downsample_volume, save_nifti

DATASET_ROOT = project_root / "Data" / "TRUSTED"
OUTPUT_ROOT = project_root / "Data" / "preprocessed_1.25mm"
TARGET_SPACING_MM = 1.25


def resample_image(input_path, output_path, output_type):
    """Downsample one intensity image and save it."""

    if output_path.exists():
        return

    image = load_nifti(input_path)
    data, affine = downsample_volume(np.asarray(image.dataobj), image.affine, TARGET_SPACING_MM)

    save_nifti(np.round(data).astype(output_type), affine, output_path)


def resample_mask(input_path, output_path):
    """
    Downsample one binary mask and save it.

    After averaging, a voxel is kept when more than half of it was inside the mask.
    """

    if output_path.exists():
        return

    mask = load_nifti(input_path)
    binary = np.asarray(mask.dataobj) > 0.5

    fraction, affine = downsample_volume(binary, mask.affine, TARGET_SPACING_MM)

    save_nifti((fraction > 0.5).astype(np.uint8), affine, output_path)


def find_us_field_of_view(image_data):
    """
    Find the region covered by the ultrasound fan (at 1.25 mm resolution).

    Voxels outside the fan are exactly zero in the original image, except
    for the scanner's on-screen display (text, icons, colour bars) that is
    burned into the volume. Those are separate small regions, so we keep
    only the largest connected region and fill any holes inside it.
    """

    # Fraction of non-zero voxels after downsampling
    fraction = image_data.astype(np.float32)

    labels, number_of_regions = ndimage.label(fraction > 0.5)

    if number_of_regions == 0:
        raise ValueError("The ultrasound image is empty.")

    region_sizes = ndimage.sum_labels(np.ones_like(labels), labels, index=range(1, number_of_regions + 1))
    largest_region = labels == (np.argmax(region_sizes) + 1)

    return ndimage.binary_fill_holes(largest_region)


def resample_us_image_and_field_of_view(input_path, image_output_path, fov_output_path):
    """
    Downsample one US image, remove the on-screen display, and save
    both the image and its fan region.
    """

    if image_output_path.exists() and fov_output_path.exists():
        return

    image = load_nifti(input_path)
    data = np.asarray(image.dataobj)

    downsampled, affine = downsample_volume(data, image.affine, TARGET_SPACING_MM)
    nonzero_fraction, _ = downsample_volume(data > 0, image.affine, TARGET_SPACING_MM)

    field_of_view = find_us_field_of_view(nonzero_fraction)

    # Blank everything outside the fan
    downsampled[~field_of_view] = 0

    save_nifti(np.round(downsampled).astype(np.uint8), affine, image_output_path)
    save_nifti(field_of_view.astype(np.uint8), affine, fov_output_path)


def main():
    parser = argparse.ArgumentParser(description="Resample TRUSTED to 1.25 mm voxels.")
    parser.add_argument("--part", type=int, default=1, help="which share of the work to do (1, 2, ...)")
    parser.add_argument("--of", type=int, default=1, help="into how many shares the work is split")
    arguments = parser.parse_args()

    pairs = discover_pairs(DATASET_ROOT)

    # CT: one image and one mask per patient
    patient_ids = sorted({pair["patient_id"] for pair in pairs})

    # Only handle this process's share of the patients and kidneys
    patient_ids = patient_ids[arguments.part - 1::arguments.of]
    pairs = pairs[arguments.part - 1::arguments.of]

    for patient_id in tqdm(patient_ids, desc="CT patients"):
        resample_image(
            DATASET_ROOT / "CT_DATA" / "CT_images" / f"{patient_id}_imgCT.nii.gz",
            OUTPUT_ROOT / "CT" / f"{patient_id}_imgCT.nii.gz",
            np.int16,
        )
        resample_mask(
            DATASET_ROOT / "CT_DATA" / "CT_masks" / "GT_estimated_masksCT" / f"{patient_id}_maskCT.nii.gz",
            OUTPUT_ROOT / "CT" / f"{patient_id}_maskCT.nii.gz",
        )

    # US: one image, mask and fan region per kidney
    for pair in tqdm(pairs, desc="US kidneys"):
        kidney_id = pair["patient_id"] + pair["kidney_side"]

        resample_us_image_and_field_of_view(
            pair["us_path"],
            OUTPUT_ROOT / "US" / f"{kidney_id}_imgUS.nii.gz",
            OUTPUT_ROOT / "US" / f"{kidney_id}_fovUS.nii.gz",
        )
        resample_mask(
            DATASET_ROOT / "US_DATA" / "US_masks" / "GT_estimated_masksUS" / f"{kidney_id}_maskUS.nii.gz",
            OUTPUT_ROOT / "US" / f"{kidney_id}_maskUS.nii.gz",
        )

    print(f"Done. Resampled data is in {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
