"""
Evaluate a trained model on the held-out kidneys of one fold.

For each test kidney:
  1. The CT network describes the CT. Where it looks is set by --search-region:
       whole_ct          the whole CT, every CT cell is a candidate (no prior knowledge)
       predicted_kidney  a 240 mm cube around the kidney that the CT network itself
                         segments (fully automatic; needs a model trained with segmentation;
                         the kidney side, L or R, is taken from the kidney ID)
       true_kidney       a 240 mm cube around the TRUE kidney position (uses the ground
                         truth: an upper bound for any kidney-region search, not a result)
       true_kidney_cells the whole CT goes through the network, but only cells inside the
                         true-kidney cube are candidates (separates the effect of what the
                         network sees from the effect of fewer candidates)
  2. A "sweep" of parallel US frames is cut from the US volume. With
     --us-cells predicted_kidney, only US cells that the US network segments as
     kidney (grown by one cell, 10 mm) are matched; otherwise all cells in the fan.
  3. Single frame: the pose is estimated from the frame through the kidney centre only.
     All frames:   the matches of all frames are combined (like a tracked sweep).
     Both are placed using the manual US kidney mask, as if the sonographer aims the
     probe at the kidney: the sweep's 9 frames are centred on the kidney middle.
  4. Errors are measured against the ground-truth transform.

Metrics, as in Markova et al. (2022) and the TRUSTED paper:
  - rotation error (degrees) and translation error (mm, at the US kidney centre)
  - TRE: distance between moved US landmark 1 and CT landmark 1 (mm)
  - success rates: rotation < 10 deg and translation < 10 mm, and < 15 deg / < 20 mm

Run from the project root, for example:
    .venv/bin/python scripts/evaluate.py --run-name run2 --test-fold 1
    .venv/bin/python scripts/evaluate.py --run-name run3_segmentation --test-fold 1 --search-region true_kidney

Output: outputs/<run-name>/fold_<k>/evaluation.csv (whole_ct)
        outputs/<run-name>/fold_<k>/evaluation_<search-region>.csv (other regions)
"""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from ctus.landmarks import load_landmarks
from ctus.model import MatchingModel, match_scores
from ctus.pose import confident_matches, ransac_rigid
from ctus.slices import kidney_offset_range
from ctus.training_data import CELL_SIZE, CV_FOLDS, KidneyCase, crop_ct, cut_frame
from ctus.transforms import apply_transform, landmark_errors, pose_error

sys.path.insert(0, str(project_root / "scripts"))
from train import NETWORK_SIZES, kidneys_for_patients

DATASET_ROOT = project_root / "Data" / "TRUSTED"
PREPROCESSED_ROOT = project_root / "Data" / "preprocessed_1.25mm"

SWEEP_OFFSETS_MM = np.arange(-40, 41, 10)   # 9 parallel frames, 10 mm apart, around the kidney middle
REGION_SIZE_VOXELS = 192                    # 240 mm cube, the CT crop size used in training


def ct_descriptors_and_positions(model, case, centre_world=None, size=None):
    """
    Run the CT network on the whole CT, or on a cube of `size` voxels around
    centre_world. Returns descriptors (M, 32) and the world positions of their cells (M, 3).
    """

    if centre_world is None:
        start = np.zeros(3, dtype=int)
        volume = case.ct
    else:
        volume, start = crop_ct(case, centre_world, size)

    ct = torch.from_numpy(volume.astype(np.float32))[None, None].cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        descriptors = model.ct_net(ct)[0]

    grid_shape = descriptors.shape[1:]
    cell_indices = np.stack(np.meshgrid(*[np.arange(n) for n in grid_shape], indexing="ij"), axis=-1).reshape(-1, 3)
    positions = nib.affines.apply_affine(case.ct_affine, start + cell_indices * CELL_SIZE)

    return descriptors.flatten(1).T.float(), positions


def predicted_kidney_centre(model, case, side):
    """
    Centre (world mm) of the kidney that the CT network segments on the given side.

    The network marks kidney cells on the whole CT; of the two largest connected
    groups of cells, the one on the requested side is taken. In world coordinates
    of these CTs, the right kidney lies at larger x than the left one.
    Returns None when the network finds no kidney.
    """

    ct = torch.from_numpy(case.ct.astype(np.float32))[None, None].cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, logits = model.ct_net.forward_with_segmentation(ct)

    kidney_cells = (logits[0, 0] > 0).cpu().numpy()
    labels, count = ndimage.label(kidney_cells)

    if count == 0:
        return None

    sizes = ndimage.sum(kidney_cells, labels, range(1, count + 1))
    largest = np.argsort(sizes)[::-1][:2] + 1

    centres = [nib.affines.apply_affine(case.ct_affine, np.argwhere(labels == label).mean(axis=0) * CELL_SIZE)
               for label in largest]

    if len(centres) == 1:
        return centres[0]

    centres.sort(key=lambda centre: centre[0])

    return centres[1] if side == "R" else centres[0]


def frame_matches(model, case, ct_descriptors, ct_positions, offset_mm, threshold, kidney_cells_only):
    """Match one US frame against the CT. Returns matched US and CT world positions."""

    frame, fan, world = cut_frame(case, tilt_degrees=0.0, offset_mm=offset_mm)

    image = torch.from_numpy(frame.astype(np.float32))[None, None].cuda()

    cell_world = world[::CELL_SIZE, ::CELL_SIZE].reshape(-1, 3)
    usable = fan[::CELL_SIZE, ::CELL_SIZE].reshape(-1)   # cells inside the ultrasound fan

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        if kidney_cells_only:
            us_descriptors, kidney_logits = model.us_net.forward_with_segmentation(image)
            kidney = ndimage.binary_dilation(kidney_logits[0, 0].float().cpu().numpy() > 0)
            usable = usable & kidney.reshape(-1)
        else:
            us_descriptors = model.us_net(image)

        us_descriptors = us_descriptors[0].flatten(1).T.float()

        # Only the usable US cells take part in the matching
        usable_indices = np.flatnonzero(usable)
        if len(usable_indices) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))

        log_assignment = match_scores(us_descriptors[torch.from_numpy(usable_indices).cuda()],
                                      ct_descriptors, model.sink_score)

    us_indices, ct_indices, _ = confident_matches(log_assignment, threshold)

    return cell_world[usable_indices[us_indices]], ct_positions[ct_indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--test-fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--match-threshold", type=float, default=0.0,
                        help="minimum match probability (0 = keep all mutual best matches)")
    parser.add_argument("--inlier-distance-mm", type=float, default=10.0)
    parser.add_argument("--search-region", default="whole_ct",
                        choices=["whole_ct", "predicted_kidney", "true_kidney", "true_kidney_cells"],
                        help="which part of the CT is searched (see the top of this file)")
    parser.add_argument("--us-cells", default="all", choices=["all", "predicted_kidney"],
                        help="which US cells are matched (see the top of this file)")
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

        true_centre_in_ct = apply_transform(case.us_to_ct, kidney_centre[None])[0]
        region_centre = None

        if arguments.search_region == "whole_ct":
            ct_descriptors, ct_positions = ct_descriptors_and_positions(model, case)

        elif arguments.search_region == "true_kidney":
            region_centre = true_centre_in_ct
            ct_descriptors, ct_positions = ct_descriptors_and_positions(model, case, region_centre, REGION_SIZE_VOXELS)

        elif arguments.search_region == "predicted_kidney":
            region_centre = predicted_kidney_centre(model, case, side=kidney_id[-1])
            if region_centre is None:
                region_centre = nib.affines.apply_affine(case.ct_affine, (np.array(case.ct.shape) - 1) / 2)
            ct_descriptors, ct_positions = ct_descriptors_and_positions(model, case, region_centre, REGION_SIZE_VOXELS)

        elif arguments.search_region == "true_kidney_cells":
            region_centre = true_centre_in_ct
            ct_descriptors, ct_positions = ct_descriptors_and_positions(model, case)
            half_size_mm = REGION_SIZE_VOXELS * 1.25 / 2
            inside = np.all(np.abs(ct_positions - region_centre) <= half_size_mm, axis=1)
            ct_descriptors, ct_positions = ct_descriptors[torch.from_numpy(inside).cuda()], ct_positions[inside]

        # Single frame through the middle of the kidney
        lowest, highest = kidney_offset_range(case.us_mask, case.us_affine, 0.0)
        middle_offset = (lowest + highest) / 2

        kidney_cells_only = arguments.us_cells == "predicted_kidney"

        single = frame_matches(model, case, ct_descriptors, ct_positions, middle_offset,
                               arguments.match_threshold, kidney_cells_only)

        # All frames of the sweep combined
        sweep = [frame_matches(model, case, ct_descriptors, ct_positions, offset,
                               arguments.match_threshold, kidney_cells_only)
                 for offset in middle_offset + SWEEP_OFFSETS_MM]
        sweep = (np.concatenate([us for us, _ in sweep]), np.concatenate([ct for _, ct in sweep]))

        for setting, (us_points, ct_points) in (("single_frame", single), ("all_frames", sweep)):
            estimate, inliers = ransac_rigid(us_points, ct_points, arguments.inlier_distance_mm)

            # How far the searched region's centre is from the true kidney centre
            centre_error = "" if region_centre is None else round(float(np.linalg.norm(region_centre - true_centre_in_ct)), 1)

            row = {"kidney_id": kidney_id, "setting": setting, "region_centre_error_mm": centre_error,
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

    # File name: evaluation.csv for the default settings, otherwise the settings are added
    name_parts = ["evaluation"]
    if arguments.search_region != "whole_ct":
        name_parts.append(arguments.search_region)
    if arguments.us_cells != "all":
        name_parts.append(f"us_{arguments.us_cells}")
    output_file = output_folder / ("_".join(name_parts) + ".csv")

    with open(output_file, "w", newline="") as file:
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

    print(f"\nPer-kidney results saved to {output_file}")


if __name__ == "__main__":
    main()
