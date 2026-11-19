"""
Train the US/CT descriptor networks of Markova et al. (2022) on TRUSTED.

The patients of one cross-validation fold are held out for testing;
the model is trained on the other four folds.

Run from the project root, for example:
    .venv/bin/python scripts/train.py --run-name run2 --test-fold 1 --steps 20000

With kidney segmentation as a second training target (run 3):
    .venv/bin/python scripts/train.py --run-name run3_segmentation --test-fold 1 --segmentation-weight 1.0

Also training only on correspondences within 20 mm of the kidney (run 4):
    .venv/bin/python scripts/train.py --run-name run4_kidney_matches --test-fold 1 \
        --segmentation-weight 1.0 --correspondence-margin-mm 20

Outputs (in outputs/<run-name>/fold_<k>/):
    model.pt          the trained weights and the settings used
    training_log.csv  every 100 steps: the loss
                      every 1000 steps: match accuracy on training and held-out kidneys
                      (and, with segmentation, the kidney Dice on held-out kidneys)
                      the held-out accuracy is also given for US cells within
                      20 mm of the kidney only ("near kidney")

Match accuracy = share of US cells whose best-matching CT cell lies within
15 mm of the true position, using a CT crop around the kidney and frames
without augmentation. A large gap between training and held-out accuracy
means the model is memorising the training patients (overfitting).
The held-out numbers are only for monitoring; they are not used to pick a model.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from ctus.dataset import discover_pairs
from ctus.loss import ct_cell_grid, matching_loss, segmentation_loss
from ctus.model import MatchingModel, match_scores
from ctus.training_data import CV_FOLDS, KidneyCase, make_training_example

DATASET_ROOT = project_root / "Data" / "TRUSTED"
PREPROCESSED_ROOT = project_root / "Data" / "preprocessed_1.25mm"

NETWORK_SIZES = {
    "standard": (8, 16, 32, 64, 96, 128),
    "small": (8, 12, 16, 24, 32, 48),
}


class RandomExamples(IterableDataset):
    """An endless stream of random training examples from the given kidneys."""

    def __init__(self, cases, ct_crop_size, correspondence_margin_mm):
        self.cases = cases
        self.ct_crop_size = ct_crop_size
        self.correspondence_margin_mm = correspondence_margin_mm

    def __iter__(self):
        # Every data-loading worker gets its own random numbers
        worker = torch.utils.data.get_worker_info()
        seed = (worker.seed if worker is not None else 0) % 2**32
        rng = np.random.default_rng(seed)

        while True:
            case = self.cases[rng.integers(len(self.cases))]
            yield make_training_example(case, rng, self.ct_crop_size,
                                        correspondence_margin_mm=self.correspondence_margin_mm)


def kidneys_for_patients(patient_ids):
    """All kidney IDs (e.g. '418R') of the given patients that have a US image."""

    pairs = discover_pairs(DATASET_ROOT)

    return [pair["patient_id"] + pair["kidney_side"] for pair in pairs if pair["patient_id"] in patient_ids]


def fixed_examples(cases, count, ct_crop_size, seed):
    """The same set of non-augmented examples every time, for monitoring accuracy."""

    rng = np.random.default_rng(seed)

    return [make_training_example(cases[i % len(cases)], rng, ct_crop_size, augment=False) for i in range(count)]


def match_accuracy(model, examples, within_cells=1.5, near_kidney_mm=None):
    """
    Share of matched US cells whose best CT cell is within 1.5 cells (15 mm) of the truth.
    With near_kidney_mm, only US cells within that distance of the kidney are counted.
    """

    model.eval()
    correct, total = 0, 0

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for example in examples:
            us = model.us_net(torch.from_numpy(example["us_frame"])[None].cuda())[0]
            ct = model.ct_net(torch.from_numpy(example["ct_crop"])[None].cuda())[0]

            log_assignment = match_scores(us.flatten(1).T.float(), ct.flatten(1).T.float(), model.sink_score)

            counted = example["matched"]
            if near_kidney_mm is not None:
                counted = counted & (example["cell_distance_mm"] <= near_kidney_mm)

            matched = torch.from_numpy(counted).cuda()
            best = log_assignment[:-1, :-1][matched].argmax(dim=1)

            grid = ct_cell_grid(ct.shape[1:], "cuda")
            targets = torch.from_numpy(example["target_cells"]).cuda()[matched]

            correct += (torch.linalg.norm(grid[best] - targets, dim=1) < within_cells).sum().item()
            total += matched.sum().item()

    model.train()

    return 100 * correct / max(total, 1)


def segmentation_dice(model, examples):
    """Kidney Dice (%) of the US and CT networks on the given examples, at cell resolution."""

    model.eval()
    overlap = {"us": 0.0, "ct": 0.0}
    size = {"us": 0.0, "ct": 0.0}

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for example in examples:
            for name, network, image, truth in (
                    ("us", model.us_net, example["us_frame"], example["us_kidney"]),
                    ("ct", model.ct_net, example["ct_crop"], example["ct_kidney"])):
                _, logits = network.forward_with_segmentation(torch.from_numpy(image)[None].cuda())
                predicted = (logits[0] > 0).float()
                truth = torch.from_numpy(truth).cuda() > 0.5

                overlap[name] += (predicted * truth).sum().item()
                size[name] += predicted.sum().item() + truth.sum().item()

    model.train()

    return {name: 100 * 2 * overlap[name] / max(size[name], 1) for name in ("us", "ct")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True, help="name of the output folder for this experiment")
    parser.add_argument("--test-fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--network-size", default="small", choices=NETWORK_SIZES.keys())
    parser.add_argument("--ct-crop-size", type=int, default=192, help="CT cube size in voxels (1.25 mm each)")
    parser.add_argument("--beta", type=float, default=1.0, help="fall-off of the soft target weights, per cell")
    parser.add_argument("--segmentation-weight", type=float, default=0.0,
                        help="weight of the kidney segmentation loss (0 = no segmentation, as in the paper)")
    parser.add_argument("--correspondence-margin-mm", type=float, default=None,
                        help="train only on US cells within this distance of the kidney (default: all cells)")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    output_folder = project_root / "outputs" / arguments.run_name / f"fold_{arguments.test_fold}"
    output_folder.mkdir(parents=True, exist_ok=True)

    # Training patients: everyone outside the test fold
    training_patients = {patient for fold, patients in CV_FOLDS.items()
                         if fold != arguments.test_fold for patient in patients}
    training_kidneys = kidneys_for_patients(training_patients)
    test_kidneys = kidneys_for_patients(set(CV_FOLDS[arguments.test_fold]))

    print(f"Test fold {arguments.test_fold}: training on {len(training_kidneys)} kidneys, "
          f"{len(test_kidneys)} held out")
    print("Loading data into memory...")
    training_cases = [KidneyCase(PREPROCESSED_ROOT, kidney_id) for kidney_id in training_kidneys]
    test_cases = [KidneyCase(PREPROCESSED_ROOT, kidney_id) for kidney_id in test_kidneys]

    training_monitor = fixed_examples(training_cases, 48, arguments.ct_crop_size, seed=1)
    test_monitor = fixed_examples(test_cases, 48, arguments.ct_crop_size, seed=2)

    loader = DataLoader(RandomExamples(training_cases, arguments.ct_crop_size, arguments.correspondence_margin_mm),
                        batch_size=arguments.batch_size,
                        num_workers=arguments.workers,
                        persistent_workers=True)

    device = "cuda"
    use_segmentation = arguments.segmentation_weight > 0
    model = MatchingModel(channels=NETWORK_SIZES[arguments.network_size], segmentation=use_segmentation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=arguments.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=arguments.steps)

    log_file = open(output_folder / "training_log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "loss", "segmentation_loss", "matched_cells_per_frame",
                  "train_accuracy_pct", "heldout_accuracy_pct", "heldout_near_kidney_accuracy_pct",
                  "heldout_us_dice_pct", "heldout_ct_dice_pct", "seconds"])

    recent_losses = []
    recent_segmentation_losses = []
    recent_matched = []
    start_time = time.time()

    for step, batch in enumerate(loader, start=1):
        us_frames = batch["us_frame"].to(device)
        ct_crops = batch["ct_crop"].to(device)
        target_cells = batch["target_cells"].to(device)
        matched = batch["matched"].to(device)
        use_in_loss = batch["use_in_loss"].to(device)

        # Run both networks on the whole batch at once
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if use_segmentation:
                us_descriptors, us_kidney_logits = model.us_net.forward_with_segmentation(us_frames)
                ct_descriptors, ct_kidney_logits = model.ct_net.forward_with_segmentation(ct_crops)
            else:
                us_descriptors = model.us_net(us_frames)
                ct_descriptors = model.ct_net(ct_crops)

        ct_grid_shape = ct_descriptors.shape[2:]

        # The matching and loss are computed separately for every example
        losses = []

        for example in range(us_frames.shape[0]):
            us_cells = us_descriptors[example].flatten(1).T.float()   # (N, 32)
            ct_cells = ct_descriptors[example].flatten(1).T.float()   # (M, 32)

            log_assignment = match_scores(us_cells, ct_cells, model.sink_score)

            losses.append(matching_loss(log_assignment, target_cells[example], matched[example],
                                        ct_grid_shape, arguments.beta, use_in_loss[example]))

        loss = torch.stack(losses).mean()

        # Second target: which cells are kidney, in the US frame and in the CT crop
        if use_segmentation:
            kidney_loss = (segmentation_loss(us_kidney_logits.float(), batch["us_kidney"].to(device))
                           + segmentation_loss(ct_kidney_logits.float(), batch["ct_kidney"].to(device)))
            recent_segmentation_losses.append(kidney_loss.item())

            loss = loss + arguments.segmentation_weight * kidney_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        recent_losses.append(loss.item())
        recent_matched.append((matched & use_in_loss).float().sum(dim=1).mean().item())

        if step % 100 == 0:
            elapsed = time.time() - start_time

            # Every 1000 steps, also measure accuracy on training and held-out kidneys
            us_dice, ct_dice, near_kidney_accuracy = "", "", ""

            if step % 1000 == 0:
                train_accuracy = round(match_accuracy(model, training_monitor), 1)
                heldout_accuracy = round(match_accuracy(model, test_monitor), 1)
                near_kidney_accuracy = round(match_accuracy(model, test_monitor, near_kidney_mm=20), 1)
                accuracy_text = (f" | accuracy train {train_accuracy:5.1f}% held-out {heldout_accuracy:5.1f}%"
                                 f" (near kidney {near_kidney_accuracy:5.1f}%)")

                if use_segmentation:
                    dice = segmentation_dice(model, test_monitor)
                    us_dice, ct_dice = round(dice["us"], 1), round(dice["ct"], 1)
                    accuracy_text += f" | held-out kidney Dice US {us_dice:5.1f}% CT {ct_dice:5.1f}%"
            else:
                train_accuracy, heldout_accuracy, accuracy_text = "", "", ""

            segmentation_value = round(np.mean(recent_segmentation_losses), 4) if recent_segmentation_losses else ""

            log.writerow([step, round(np.mean(recent_losses), 4), segmentation_value, round(np.mean(recent_matched), 1),
                          train_accuracy, heldout_accuracy, near_kidney_accuracy, us_dice, ct_dice, round(elapsed)])
            log_file.flush()

            print(f"step {step:6d} | loss {np.mean(recent_losses):.4f} | "
                  f"matched cells used per frame {np.mean(recent_matched):5.1f} | {elapsed / 60:5.1f} min{accuracy_text}",
                  flush=True)

            recent_losses.clear()
            recent_segmentation_losses.clear()
            recent_matched.clear()

        if step % 2000 == 0 or step == arguments.steps:
            torch.save({"model": model.state_dict(), "arguments": vars(arguments), "step": step},
                       output_folder / "model.pt")

        if step == arguments.steps:
            break

    log_file.close()
    print(f"Finished. Model saved to {output_folder / 'model.pt'}")


if __name__ == "__main__":
    main()
