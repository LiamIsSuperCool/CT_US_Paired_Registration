"""
Compute the "ground-truth" US -> CT rigid transform for every kidney pair.

TRUSTED does not include a CT <-> US transform, so we build one:

  1. Landmark fit: the rigid transform that best maps the US surface
     landmarks (2 to 7) onto the CT surface landmarks.
  2. Surface refinement: starting from step 1, ICP pulls the US kidney
     surface onto the CT kidney surface (ground-truth STAPLE masks),
     while the surface landmarks stay in the fit so the surfaces cannot
     slide along each other. ("surface_only" in the table is ICP without
     the landmarks, shown for comparison.)

Landmark 1 (centre of the renal pelvis) is used in neither step, so the
distance between the moved US landmark 1 and the CT landmark 1 (the
Target Registration Error, TRE) is an honest check of each transform.
We also report the Dice overlap of the two kidney masks after alignment.

For reference, the table also includes the initial transform from the
TRUSTED paper (similarity fit on landmarks 3, 4 and 5).

Output:
    Data/preprocessed_1.25mm/ground_truth/<kidney>_us_to_ct.txt   (4x4 matrix, world mm)
    outputs/ground_truth_summary.csv

Run from the project root (after scripts/preprocess_dataset.py):
    .venv/bin/python scripts/compute_ground_truth.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from ctus.dataset import discover_pairs
from ctus.ground_truth import dice_after_transform, icp_rigid, select_kidney, surface_points
from ctus.images import load_nifti
from ctus.landmarks import load_landmarks
from ctus.transforms import fit_rigid_transform, landmark_errors, pose_error

DATASET_ROOT = project_root / "Data" / "TRUSTED"
PREPROCESSED_ROOT = project_root / "Data" / "preprocessed_1.25mm"
OUTPUT_FOLDER = PREPROCESSED_ROOT / "ground_truth"
SUMMARY_FILE = project_root / "outputs" / "ground_truth_summary.csv"

SURFACE_LANDMARKS = [1, 2, 3, 4, 5, 6]  # rows for landmarks 2 to 7


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for pair in tqdm(discover_pairs(DATASET_ROOT), desc="Kidney pairs"):
        patient_id = pair["patient_id"]
        kidney_id = patient_id + pair["kidney_side"]

        # Landmarks in world coordinates (mm)
        ct_landmarks = load_landmarks(DATASET_ROOT / "CT_DATA" / "CT_landmarks_inimg" / "GT_estimated_ldksCT" / f"{kidney_id}_ldkCT.txt")
        us_landmarks = load_landmarks(DATASET_ROOT / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")

        # Resampled kidney masks
        ct_mask_image = load_nifti(PREPROCESSED_ROOT / "CT" / f"{patient_id}_maskCT.nii.gz")
        us_mask_image = load_nifti(PREPROCESSED_ROOT / "US" / f"{kidney_id}_maskUS.nii.gz")

        ct_kidney = select_kidney(np.asarray(ct_mask_image.dataobj), ct_mask_image.affine, ct_landmarks)
        us_mask = np.asarray(us_mask_image.dataobj) > 0

        ct_surface = surface_points(ct_kidney, ct_mask_image.affine)
        us_surface = surface_points(us_mask, us_mask_image.affine)

        # Step 1: rigid fit on the surface landmarks
        landmark_fit = fit_rigid_transform(us_landmarks[SURFACE_LANDMARKS], ct_landmarks[SURFACE_LANDMARKS])

        # Step 2a: refine with ICP on the kidney surfaces only (for comparison)
        surface_only, _ = icp_rigid(us_surface, ct_surface, landmark_fit)

        # Step 2b: refine with ICP on the surfaces and the surface landmarks together
        refined, surface_distance = icp_rigid(us_surface, ct_surface, landmark_fit,
                                              source_landmarks=us_landmarks[SURFACE_LANDMARKS],
                                              target_landmarks=ct_landmarks[SURFACE_LANDMARKS])

        # Reference: the TRUSTED paper's initial transform, which maps US to CT
        # coordinates *before* the CT_tbackldk translation, so we add that back
        paper_init = np.loadtxt(DATASET_ROOT / "Initial_Transforms_from_noisy_landmarks" / "ldks_transforms_std0.0" / f"{kidney_id}Tinit0.txt")
        ct_translation = np.loadtxt(DATASET_ROOT / "CT_DATA" / "CT_tbackldk_transforms" / f"{patient_id}tbackldk.txt")
        paper_init = ct_translation @ paper_init

        row = {"kidney_id": kidney_id}

        for name, matrix in (("paper_init", paper_init), ("landmark_fit", landmark_fit),
                             ("surface_only", surface_only), ("refined", refined)):
            tre = landmark_errors(matrix, us_landmarks[:1], ct_landmarks[:1])[0]
            dice = dice_after_transform(ct_kidney, ct_mask_image.affine, us_mask, us_mask_image.affine, matrix)

            row[f"{name}_tre_mm"] = round(float(tre), 2)
            row[f"{name}_dice_pct"] = round(100 * dice, 1)

        row["refined_surface_distance_mm"] = round(surface_distance, 2)

        # How much ICP changed the landmark fit, measured at the US kidney centre
        rotation_change, translation_change = pose_error(refined, landmark_fit, us_surface.mean(axis=0))
        row["icp_rotation_change_deg"] = round(rotation_change, 1)
        row["icp_translation_change_mm"] = round(translation_change, 1)

        np.savetxt(OUTPUT_FOLDER / f"{kidney_id}_us_to_ct.txt", refined)
        rows.append(row)

    with open(SUMMARY_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Print a short summary
    print()
    print(f"{'Transform':<14}{'TRE mean':>10}{'TRE median':>12}{'Dice mean':>11}{'Dice median':>13}")
    for name in ("paper_init", "landmark_fit", "surface_only", "refined"):
        tre = np.array([row[f"{name}_tre_mm"] for row in rows])
        dice = np.array([row[f"{name}_dice_pct"] for row in rows])
        print(f"{name:<14}{tre.mean():>8.2f}mm{np.median(tre):>10.2f}mm{dice.mean():>10.1f}%{np.median(dice):>12.1f}%")

    print(f"\nTransforms saved to {OUTPUT_FOLDER}")
    print(f"Per-kidney table saved to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
