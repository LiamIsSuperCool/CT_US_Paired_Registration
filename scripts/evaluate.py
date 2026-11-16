"""
Evaluate a trained model on the held-out kidneys of one fold.

For each test kidney:
  1. The CT network runs once on the whole CT (no initial alignment is used).
  2. A "sweep" of parallel US frames is cut from the US volume.
  3. Single frame: the pose is estimated from the frame through the kidney centre only.
     All frames:   the matches of all frames are combined (like a tracked sweep).
  4. Errors are measured against the ground-truth transform.

Metrics, as in Markova et al. (2022) and the TRUSTED paper:
  - rotation error (degrees) and translation error (mm, at the US kidney centre)
  - TRE: distance between moved US landmark 1 and CT landmark 1 (mm)
  - success rates: rotation < 10 deg and translation < 10 mm, and < 15 deg / < 20 mm

Run from the project root, for example:
    .venv/bin/python scripts/evaluate.py --run-name run2 --test-fold 1

Output: outputs/<run-name>/fold_<k>/evaluation.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from ctus.landmarks import load_landmarks
from ctus.model import MatchingModel, match_scores
from ctus.pose import confident_matches, ransac_rigid
from ctus.slices import kidney_offset_range
from ctus.training_data import CELL_SIZE, CV_FOLDS, KidneyCase, cut_frame
from ctus.transforms import landmark_errors, pose_error

sys.path.insert(0, str(project_root / "scripts"))
from train import NETWORK_SIZES, kidneys_for_patients

DATASET_ROOT = project_root / "Data" / "TRUSTED"
PREPROCESSED_ROOT = project_root / "Data" / "preprocessed_1.25mm"

SWEEP_OFFSETS_MM = np.arange(-40, 41, 10)   # 9 parallel frames, 10 mm apart


def ct_descriptors_and_positions(model, case):
    """Run the CT network on the whole CT. Returns descriptors (M, 32) and world positions (M, 3)."""

    ct = torch.from_numpy(case.ct.astype(np.float32))[None, None].cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        descriptors = model.ct_net(ct)[0]

    grid_shape = descriptors.shape[1:]
    cell_indices = np.stack(np.meshgrid(*[np.arange(n) for n in grid_shape], indexing="ij"), axis=-1).reshape(-1, 3)
    positions = nib.affines.apply_affine(case.ct_affine, cell_indices * CELL_SIZE)

    return descriptors.flatten(1).T.float(), positions


def frame_matches(model, case, ct_descriptors, ct_positions, offset_mm, threshold):
    """Match one US frame against the CT. Returns matched US and CT world positions."""

    frame, fan, world = cut_frame(case, tilt_degrees=0.0, offset_mm=offset_mm)

    image = torch.from_numpy(frame.astype(np.float32))[None, None].cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        us_descriptors = model.us_net(image)[0].flatten(1).T.float()

        log_assignment = match_scores(us_descriptors, ct_descriptors, model.sink_score)

    us_indices, ct_indices, _ = confident_matches(log_assignment, threshold)

    # Ignore cells outside the ultrasound fan
    cell_world = world[::CELL_SIZE, ::CELL_SIZE].reshape(-1, 3)
    cell_in_fan = fan[::CELL_SIZE, ::CELL_SIZE].reshape(-1)

    keep = cell_in_fan[us_indices]

    return cell_world[us_indices[keep]], ct_positions[ct_indices[keep]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--test-fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--match-threshold", type=float, default=0.0,
                        help="minimum match probability (0 = keep all mutual best matches)")
    parser.add_argument("--inlier-distance-mm", type=float, default=10.0)
    arguments = parser.parse_args()

    output_folder = project_root / "outputs" / arguments.run_name / f"fold_{arguments.test_fold}"

    checkpoint = torch.load(output_folder / "model.pt", map_location="cuda")
    network_size = checkpoint["arguments"].get("network_size", "standard")
    use_segmentation = checkpoint["arguments"].get("segmentation_weight", 0.0) > 0
    model = MatchingModel(channels=NETWORK_SIZES[network_size], segmentation=use_segmentation).cuda()
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rows = []

    for kidney_id in kidneys_for_patients(set(CV_FOLDS[arguments.test_fold])):
        case = KidneyCase(PREPROCESSED_ROOT, kidney_id)

        us_landmarks = load_landmarks(DATASET_ROOT / "US_DATA" / "US_landmarks" / "GT_estimated_ldksUS" / f"{kidney_id}_ldkUS.txt")
        ct_landmarks = load_landmarks(DATASET_ROOT / "CT_DATA" / "CT_landmarks_inimg" / "GT_estimated_ldksCT" / f"{kidney_id}_ldkCT.txt")

        kidney_centre = nib.affines.apply_affine(case.us_affine, np.argwhere(case.us_mask > 0).mean(axis=0))

        ct_descriptors, ct_positions = ct_descriptors_and_positions(model, case)

        # Single frame through the middle of the kidney
        lowest, highest = kidney_offset_range(case.us_mask, case.us_affine, 0.0)
        middle_offset = (lowest + highest) / 2

        single = frame_matches(model, case, ct_descriptors, ct_positions, middle_offset, arguments.match_threshold)

        # All frames of the sweep combined
        sweep = [frame_matches(model, case, ct_descriptors, ct_positions, offset, arguments.match_threshold)
                 for offset in SWEEP_OFFSETS_MM]
        sweep = (np.concatenate([us for us, _ in sweep]), np.concatenate([ct for _, ct in sweep]))

        for setting, (us_points, ct_points) in (("single_frame", single), ("all_frames", sweep)):
            estimate, inliers = ransac_rigid(us_points, ct_points, arguments.inlier_distance_mm)

            row = {"kidney_id": kidney_id, "setting": setting,
                   "matches": len(us_points), "inliers": int(inliers.sum())}

            if estimate is None:
                row.update(rotation_error_deg="", translation_error_mm="", tre_mm="")
            else:
                rotation_error, translation_error = pose_error(estimate, case.us_to_ct, kidney_centre)
                tre = landmark_errors(estimate, us_landmarks[:1], ct_landmarks[:1])[0]

                row.update(rotation_error_deg=round(rotation_error, 1),
                           translation_error_mm=round(translation_error, 1),
                           tre_mm=round(float(tre), 1))

            rows.append(row)
            print(row, flush=True)

    with open(output_folder / "evaluation.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary in the style of Table 1 of the paper (failed estimates count as failures)
    print()
    for setting in ("single_frame", "all_frames"):
        results = [row for row in rows if row["setting"] == setting]
        done = [row for row in results if row["rotation_error_deg"] != ""]

        rotation = np.array([row["rotation_error_deg"] for row in done], dtype=float)
        translation = np.array([row["translation_error_mm"] for row in done], dtype=float)
        tre = np.array([row["tre_mm"] for row in done], dtype=float)

        print(f"{setting}: {len(done)} of {len(results)} kidneys got a pose")
        if done:
            print(f"   rotation    {rotation.mean():6.1f} ± {rotation.std():5.1f} deg  (median {np.median(rotation):5.1f})")
            print(f"   translation {translation.mean():6.1f} ± {translation.std():5.1f} mm   (median {np.median(translation):5.1f})")
            print(f"   TRE         {tre.mean():6.1f} ± {tre.std():5.1f} mm   (median {np.median(tre):5.1f})")
            print(f"   < 10 deg and < 10 mm: {100 * np.sum((rotation < 10) & (translation < 10)) / len(results):5.1f} %")
            print(f"   < 15 deg and < 20 mm: {100 * np.sum((rotation < 15) & (translation < 20)) / len(results):5.1f} %")

    print(f"\nPer-kidney results saved to {output_folder / 'evaluation.csv'}")


if __name__ == "__main__":
    main()
