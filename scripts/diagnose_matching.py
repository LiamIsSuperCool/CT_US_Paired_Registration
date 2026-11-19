"""
Where does matching work? Match accuracy grouped by distance from the kidney.

The ground-truth transform is fitted to the kidney only (landmarks + kidney surface).
Tissue around the kidney can move differently between the CT and the US scan
(breathing, probe pressure, patient position), so correspondences far from the
kidney may be wrong. If so, cells far from the kidney should match worse.

For every US cell of fixed, non-augmented frames, we check whether its best CT
match (inside a 240 mm crop) is within 15 mm of the true position, and group
the cells by their distance to the kidney surface.

Run from the project root, for example:
    .venv/bin/python scripts/diagnose_matching.py --run-name run3_segmentation --test-fold 1
    .venv/bin/python scripts/diagnose_matching.py --run-name run3_segmentation --test-fold 1 --training-kidneys
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "scripts"))

from ctus.loss import ct_cell_grid
from ctus.model import MatchingModel, match_scores
from ctus.slices import sample_volume
from ctus.training_data import CV_FOLDS, KidneyCase, make_training_example
from train import NETWORK_SIZES, PREPROCESSED_ROOT, kidneys_for_patients

DISTANCE_GROUPS_MM = [(-1000, 0, "inside the kidney"),
                      (0, 20, "0-20 mm outside"),
                      (20, 50, "20-50 mm outside"),
                      (50, 1000, "more than 50 mm outside")]


def signed_distance_to_kidney(case):
    """Distance (mm) from every US voxel to the kidney surface; negative inside the kidney."""

    spacing = np.linalg.norm(case.us_affine[:3, :3], axis=0)
    kidney = case.us_mask > 0

    outside = ndimage.distance_transform_edt(~kidney, sampling=spacing)
    inside = ndimage.distance_transform_edt(kidney, sampling=spacing)

    return np.where(kidney, -inside, outside).astype(np.float32)


def load_model(run_name, test_fold):
    checkpoint = torch.load(project_root / "outputs" / run_name / f"fold_{test_fold}" / "model.pt")
    settings = checkpoint["arguments"]

    model = MatchingModel(channels=NETWORK_SIZES[settings.get("network_size", "standard")],
                          segmentation=settings.get("segmentation_weight", 0.0) > 0).cuda()
    model.load_state_dict(checkpoint["model"])
    model.eval()

    return model


def best_match_is_correct(model, example):
    """For every US cell: is its best CT cell within 1.5 cells (15 mm) of the truth?"""

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        us = model.us_net(torch.from_numpy(example["us_frame"])[None].cuda())[0]
        ct = model.ct_net(torch.from_numpy(example["ct_crop"])[None].cuda())[0]

    log_assignment = match_scores(us.flatten(1).T.float(), ct.flatten(1).T.float(), model.sink_score)
    best = log_assignment[:-1, :-1].argmax(dim=1)

    grid = ct_cell_grid(ct.shape[1:], "cuda")
    targets = torch.from_numpy(example["target_cells"]).cuda()

    return (torch.linalg.norm(grid[best] - targets, dim=1) < 1.5).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--test-fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--frames-per-kidney", type=int, default=8)
    parser.add_argument("--training-kidneys", action="store_true",
                        help="use 12 training kidneys instead of the held-out ones")
    arguments = parser.parse_args()

    model = load_model(arguments.run_name, arguments.test_fold)

    if arguments.training_kidneys:
        patients = {p for fold, ps in CV_FOLDS.items() if fold != arguments.test_fold for p in ps}
        kidney_ids = kidneys_for_patients(patients)[:12]
    else:
        kidney_ids = kidneys_for_patients(set(CV_FOLDS[arguments.test_fold]))

    correct_per_group = np.zeros(len(DISTANCE_GROUPS_MM))
    total_per_group = np.zeros(len(DISTANCE_GROUPS_MM))
    rng = np.random.default_rng(0)

    for kidney_id in kidney_ids:
        case = KidneyCase(PREPROCESSED_ROOT, kidney_id)
        distance_volume = signed_distance_to_kidney(case)

        for _ in range(arguments.frames_per_kidney):
            example = make_training_example(case, rng, 192, augment=False)

            correct = best_match_is_correct(model, example)
            cell_distance = sample_volume(distance_volume, case.us_affine, example["cell_world_us"], order=1)

            for group, (low, high, _) in enumerate(DISTANCE_GROUPS_MM):
                in_group = example["matched"] & (cell_distance > low) & (cell_distance <= high)
                correct_per_group[group] += correct[in_group].sum()
                total_per_group[group] += in_group.sum()

    which = "training" if arguments.training_kidneys else "held-out"
    print(f"Match accuracy (best CT cell within 15 mm) on {which} kidneys, by distance to the kidney:")

    for group, (_, _, name) in enumerate(DISTANCE_GROUPS_MM):
        share = 100 * correct_per_group[group] / max(total_per_group[group], 1)
        print(f"   {name:26s} {share:5.1f} %   ({int(total_per_group[group])} cells)")


if __name__ == "__main__":
    main()
