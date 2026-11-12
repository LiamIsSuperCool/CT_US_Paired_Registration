"""
Visual check of the ground-truth US -> CT transform of one kidney.

Shows three orthogonal CT slices through the kidney as a checkerboard
(CT squares and US squares alternate), with the CT kidney outline in blue
and the moved US kidney outline in red, similar to Fig. 5 of the TRUSTED paper.

Run from the project root, for example:
    .venv/bin/python scripts/plot_ground_truth.py 418R

Output: outputs/ground_truth_plots/<kidney>.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from ctus.ground_truth import select_kidney
from ctus.landmarks import load_landmarks
from ctus.slices import sample_volume

DATASET_ROOT = project_root / "Data" / "TRUSTED"
PREPROCESSED_ROOT = project_root / "Data" / "preprocessed_1.25mm"
CHECKER_SIZE = 12  # voxels per checkerboard square


def main():
    kidney_id = sys.argv[1]
    patient_id = kidney_id[:3]

    ct_image = nib.load(PREPROCESSED_ROOT / "CT" / f"{patient_id}_imgCT.nii.gz")
    ct = np.asarray(ct_image.dataobj, dtype=np.float32)
    ct_mask = np.asarray(nib.load(PREPROCESSED_ROOT / "CT" / f"{patient_id}_maskCT.nii.gz").dataobj)

    us_image = nib.load(PREPROCESSED_ROOT / "US" / f"{kidney_id}_imgUS.nii.gz")
    us = np.asarray(us_image.dataobj, dtype=np.float32)
    us_mask = np.asarray(nib.load(PREPROCESSED_ROOT / "US" / f"{kidney_id}_maskUS.nii.gz").dataobj, dtype=np.float32)

    us_to_ct = np.loadtxt(PREPROCESSED_ROOT / "ground_truth" / f"{kidney_id}_us_to_ct.txt")

    ct_landmarks = load_landmarks(DATASET_ROOT / "CT_DATA" / "CT_landmarks_inimg" / "GT_estimated_ldksCT" / f"{kidney_id}_ldkCT.txt")
    ct_kidney = select_kidney(ct_mask, ct_image.affine, ct_landmarks)

    # Box of 120 mm around the CT kidney centre
    centre = np.round(np.argwhere(ct_kidney).mean(axis=0)).astype(int)
    half = 48
    lower = np.maximum(centre - half, 0)
    upper = np.minimum(centre + half, ct.shape)

    # World position of every CT voxel in the box, then moved into US space
    grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lower, upper)], indexing="ij"), axis=-1)
    ct_world = nib.affines.apply_affine(ct_image.affine, grid)
    us_world = nib.affines.apply_affine(np.linalg.inv(us_to_ct), ct_world)

    # US image and mask resampled onto the CT box
    us_in_ct = sample_volume(us, us_image.affine, us_world)
    us_mask_in_ct = sample_volume(us_mask, us_image.affine, us_world) > 0.5

    box = tuple(slice(a, b) for a, b in zip(lower, upper))
    ct_box = np.clip(ct[box], -200, 300)
    ct_kidney_box = ct_kidney[box]

    # Scale both images to [0, 1] for display
    ct_display = (ct_box - ct_box.min()) / (ct_box.max() - ct_box.min())
    us_display = us_in_ct / max(us_in_ct.max(), 1)

    figure, axes = plt.subplots(1, 3, figsize=(18, 6))

    for axis, name in enumerate(("Sagittal", "Coronal", "Axial")):
        middle = (centre - lower)[axis]

        ct_slice = np.take(ct_display, middle, axis=axis)
        us_slice = np.take(us_display, middle, axis=axis)

        # Checkerboard: alternate CT and US squares
        rows, columns = np.indices(ct_slice.shape)
        use_us = ((rows // CHECKER_SIZE) + (columns // CHECKER_SIZE)) % 2 == 1
        checkerboard = np.where(use_us, us_slice, ct_slice)

        axes[axis].imshow(checkerboard.T, cmap="gray", origin="lower")
        axes[axis].contour(np.take(ct_kidney_box, middle, axis=axis).T.astype(float), levels=[0.5], colors="blue")
        axes[axis].contour(np.take(us_mask_in_ct, middle, axis=axis).T.astype(float), levels=[0.5], colors="red")
        axes[axis].set_title(f"{name} (blue = CT kidney, red = US kidney moved to CT)")

    figure.suptitle(f"Ground-truth alignment, kidney {kidney_id}")

    output_folder = project_root / "outputs" / "ground_truth_plots"
    output_folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_folder / f"{kidney_id}.png", dpi=80, bbox_inches="tight")

    print(f"Saved {output_folder / f'{kidney_id}.png'}")


if __name__ == "__main__":
    main()
