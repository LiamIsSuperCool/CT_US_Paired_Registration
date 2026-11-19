"""
Baseline that ignores the images: predict the average rotation of the training kidneys.

For every held-out kidney, the predicted US -> CT rotation is the average rotation of
the training kidneys on the same side (L or R) in the same fold. If a method's rotation
errors are no better than this, its rotation carries no information from the images.

The method's errors are read from the saved evaluation files of one run.

Run from the project root, for example:
    .venv/bin/python scripts/orientation_baseline.py --run-name run3_segmentation \
        --evaluation-file evaluation_predicted_kidney_us_predicted_kidney.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "scripts"))

from ctus.training_data import CV_FOLDS
from train import PREPROCESSED_ROOT, kidneys_for_patients

FAILED_POSE_ERROR_DEG = 180.0   # a kidney with no pose counts as the worst possible rotation


def true_rotation(kidney_id):
    return np.loadtxt(PREPROCESSED_ROOT / "ground_truth" / f"{kidney_id}_us_to_ct.txt")[:3, :3]


def rotation_difference_deg(first, second):
    cosine = (np.trace(first.T @ second) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def average_rotation(rotations):
    """The rotation closest to the element-wise mean of the rotation matrices."""

    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1

    return u @ vt


def print_summary(name, errors):
    errors = np.array(errors)
    print(f"{name:40s} median {np.median(errors):5.1f} deg | "
          f"< 15 deg: {np.sum(errors < 15):2d} | < 25 deg: {np.sum(errors < 25):2d} | "
          f"< 45 deg: {np.sum(errors < 45):2d}   (of {len(errors)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--evaluation-file", required=True, help="file name inside outputs/<run>/fold_<k>/")
    arguments = parser.parse_args()

    baseline_error = {}
    method_error = {"single_frame": {}, "all_frames": {}}

    for fold in CV_FOLDS:
        training_patients = {patient for other, patients in CV_FOLDS.items() if other != fold for patient in patients}
        training_kidneys = kidneys_for_patients(training_patients)

        for kidney_id in kidneys_for_patients(set(CV_FOLDS[fold])):
            same_side = [true_rotation(other) for other in training_kidneys if other[-1] == kidney_id[-1]]
            baseline_error[kidney_id] = rotation_difference_deg(average_rotation(same_side), true_rotation(kidney_id))

        evaluation_file = project_root / "outputs" / arguments.run_name / f"fold_{fold}" / arguments.evaluation_file
        for row in csv.DictReader(open(evaluation_file)):
            error = float(row["rotation_error_deg"]) if row["rotation_error_deg"] else FAILED_POSE_ERROR_DEG
            method_error[row["setting"]][row["kidney_id"]] = error

    kidneys = sorted(baseline_error)
    print(f"Rotation error on {len(kidneys)} held-out kidneys ({arguments.run_name}, {arguments.evaluation_file})\n")
    print_summary("Average training rotation, no image", [baseline_error[k] for k in kidneys])

    for setting, errors in method_error.items():
        print_summary(f"Method, {setting}", [errors[k] for k in kidneys])
        better = sum(errors[k] < baseline_error[k] for k in kidneys)
        print(f"{'':40s} better than the baseline on {better} of {len(kidneys)} kidneys")


if __name__ == "__main__":
    main()
