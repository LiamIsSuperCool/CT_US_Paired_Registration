"""Train the first Markova-style 2D-US / 3D-CT descriptor registration baseline.

Run from repository root on Windows:
  .\\.venv\\Scripts\\python.exe src\\ctus\\training\\train_markova.py --epochs 8

This trains on reference-selected native CT PATCHES. Full CT processing and
RANSAC are handled by the separate evaluation script. No test patients are
used to choose a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ctus.models.markova.markova_encoders import (  # noqa: E402
    MarkovaUSDescriptorEncoder2D,
    MarkovaCTDescriptorEncoder3D,
)
from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher  # noqa: E402
from ctus.models.markova.markova_spatial_loss import MarkovaSpatialCorrespondenceLoss  # noqa: E402
from ctus.data.paired_dataset import PairedRegistrationDataset, MultiPatchRegistrationDataset  # noqa: E402
from ctus.data.global_negative_dataset import FullVolumeNegativeRegistrationDataset  # noqa: E402
from ctus.data.hard_negative_dataset import HardNegativeRegistrationDataset  # noqa: E402
from ctus.models.markova.markova_run_utils import (  # noqa: E402
    balanced_sample_limit, load_verified_splits, save_json, train_batch,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--encoder-context", choices=("none", "dilated"), default="none",
                        help="none = original encoders; dilated = multiscale context at stride 8")
    parser.add_argument("--ct-patches", type=int, choices=(1, 2), default=1,
                        help="1=original baseline, 2=greedy two-patch training")
    parser.add_argument("--global-negatives", action="store_true",
                        help="Experiment 3: 2 positive CT patches plus 1 full-volume-sampled negative crop")
    parser.add_argument("--hard-negatives", action="store_true",
                        help="Experiment 4: choose one of several safe CT negatives using current descriptors")
    parser.add_argument("--hard-negative-candidates", type=int, default=3,
                        help="Number of safe full-CT crops ranked per training sample (2-8)")
    parser.add_argument("--hard-negative-fraction", type=float, default=0.75,
                        help="Chance of choosing the hardest crop; otherwise choose a random candidate")
    parser.add_argument("--negative-patch-size", type=int, default=64,
                        help="Cubic negative CT crop size, multiple of 16")
    parser.add_argument("--negative-exclusion-mm", type=float, default=25.0,
                        help="Reference exclusion margin around every valid US cell")
    parser.add_argument("--negative-sampling", choices=("random", "mixed"), default="mixed",
                        help="Mixed uses random and physically near-but-safe CT negatives")
    parser.add_argument("--max-negative-ct-cells", type=int, default=256,
                        help="Maximum descriptors selected from the negative CT crop")
    parser.add_argument("--contrastive-weight", type=float, default=0.2)
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--positive-radius-mm", type=float, default=10.0)
    parser.add_argument("--pose-weight", type=float, default=0.0,
                        help="Experiment 8: weight of pose-ranking objective, 0=disabled")
    parser.add_argument("--pose-count", type=int, default=4,
                        help="Rigid negative pose hypotheses per US frame")
    parser.add_argument("--pose-translation-mm", type=float, default=20.0,
                        help="Magnitude of local-frame translation perturbations")
    parser.add_argument("--pose-rotation-deg", type=float, default=20.0,
                        help="Magnitude of proper-rotation perturbations")
    parser.add_argument("--pose-max-anchors", type=int, default=64,
                        help="US descriptors used in pairwise pose ranking")
    parser.add_argument("--max-us-cells", type=int, default=256,
                        help="Max US descriptors in each two-patch loss step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.25, help="Spatial loss decay, inverse mm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=0,
                        help="0 = all 820 training samples")
    parser.add_argument("--max-val-samples", type=int, default=0,
                        help="0 = all 180 validation samples")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Use 0 on Windows initially")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every-steps", type=int, default=0,
                        help="Optional partial-epoch recovery files; never resume from those")
    parser.add_argument("--amp", action="store_true", help="Optional CUDA mixed precision")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume from a previous latest.pt (epoch boundary recommended)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Required unused output directory, to protect baseline checkpoints")
    return parser.parse_args()


def write_checkpoint(path, epoch, step, best_val_loss, models, optimizer,
                     arguments_dict, manifest_hash):
    checkpoint = {
        "epoch": int(epoch),
        "global_step": int(step),
        "best_val_loss": float(best_val_loss),
        "us_encoder": models[0].state_dict(),
        "ct_encoder": models[1].state_dict(),
        "matcher": models[2].state_dict(),
        "optimizer": optimizer.state_dict(),
        "train_args": arguments_dict,
        "manifest_sha256": manifest_hash,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def run_epoch(loader, models, criterion, device, optimizer, scaler, amp,
              epoch, total_epochs, log_every, save_every, recovery_callback, max_us_cells,
              max_negative_ct_cells, contrastive_weight, contrastive_temperature,
              negative_exclusion_mm, positive_radius_mm, hard_negative_fraction=0.75,
              pose_weight=0.0, pose_count=4, pose_translation_mm=20.0,
              pose_rotation_deg=20.0, pose_max_anchors=64):
    training = optimizer is not None
    for model in models:
        model.train(training)

    result = {"loss": [], "spatial_loss": [], "contrastive_loss": [], "contrastive_anchors": [],
              "pose_loss": [], "pose_comparisons": [], "pose_positive_score": [],
              "pose_negative_score": [], "pose_correct_fraction": [],
              "hard_negative_score": [], "hard_negative_best_score": [], "hard_negative_selected": [],
              "median_mm": [], "within_10mm": [],
              "positive_detection_rate": [], "patch_sink_accuracy": []}
    total_matches = 0
    running_start = time.monotonic()

    for index, batch in enumerate(loader, start=1):
        context = torch.enable_grad() if training else torch.inference_mode()
        with context:
            metrics = train_batch(
                batch, models[0], models[1], models[2], criterion, device,
                optimizer=optimizer, scaler=scaler, use_amp=amp,
                max_us_cells=max_us_cells,
                max_negative_ct_cells=max_negative_ct_cells,
                contrastive_weight=contrastive_weight,
                contrastive_temperature=contrastive_temperature,
                negative_exclusion_mm=negative_exclusion_mm,
                positive_radius_mm=positive_radius_mm,
                hard_negative_fraction=hard_negative_fraction,
                pose_weight=pose_weight, pose_count=pose_count,
                pose_translation_mm=pose_translation_mm,
                pose_rotation_deg=pose_rotation_deg, pose_max_anchors=pose_max_anchors,
            )

        for key in result:
            if metrics.get(key) is not None:
                result[key].append(metrics[key])

        total_matches += metrics["matched"]

        if training and save_every > 0 and index % save_every == 0:
            recovery_callback(index)

        if log_every > 0 and (index % log_every == 0 or index == len(loader)):
            label = "train" if training else "val"
            print(
                f"Epoch {epoch}/{total_epochs} {label} {index}/{len(loader)} | "
                f"loss={np.mean(result['loss']):.4f} | "
                f"matched={total_matches} | "
                f"pose_pairs={sum(result['pose_comparisons']):.0f} | "
                f"elapsed={time.monotonic() - running_start:.1f}s",
                flush=True,
            )

    if pose_weight > 0 and not any(n > 0 for n in result["pose_comparisons"]):
        raise RuntimeError("No geometrically comparable pose candidates were found; do not train with a zero pose objective. Inspect CT patch coverage or pose offsets.")
    return {"loss": float(np.mean(result["loss"])),
            "spatial_loss": float(np.mean(result["spatial_loss"])) if result["spatial_loss"] else None,
            "contrastive_loss": float(np.mean(result["contrastive_loss"])) if result["contrastive_loss"] else None,
            "contrastive_anchors_mean": float(np.mean(result["contrastive_anchors"])) if result["contrastive_anchors"] else None,
            "pose_loss": float(np.mean(result["pose_loss"])) if result["pose_loss"] else None,
            "pose_comparisons": float(np.mean(result["pose_comparisons"])) if result["pose_comparisons"] else None,
            "pose_positive_score": float(np.mean(result["pose_positive_score"])) if result["pose_positive_score"] else None,
            "pose_negative_score": float(np.mean(result["pose_negative_score"])) if result["pose_negative_score"] else None,
            "pose_correct_fraction": float(np.mean(result["pose_correct_fraction"])) if result["pose_correct_fraction"] else None,
            "hard_negative_score_mean": float(np.mean(result["hard_negative_score"])) if result["hard_negative_score"] else None,
            "hard_negative_best_score_mean": float(np.mean(result["hard_negative_best_score"])) if result["hard_negative_best_score"] else None,
            "hard_negative_selected_rate": float(np.mean(result["hard_negative_selected"])) if result["hard_negative_selected"] else None,
            "median_match_error_mm": float(np.median(result["median_mm"])) if result["median_mm"] else None,
            "positive_within_10mm": float(np.mean(result["within_10mm"])) if result["within_10mm"] else None,
            "positive_detection_rate": float(np.mean(result["positive_detection_rate"])) if result["positive_detection_rate"] else None,
            "patch_sink_accuracy": float(np.mean(result["patch_sink_accuracy"])) if result["patch_sink_accuracy"] else None,
            "matches": total_matches}


def main():
    args = arguments()
    torch.set_num_threads(min(8, torch.get_num_threads()))

    if args.epochs < 1 or args.lr <= 0 or args.num_workers < 0 or args.max_us_cells < 1:
        raise ValueError("Check epochs, learning rate and num_workers.")
    if args.pose_weight < 0 or not np.isfinite(args.pose_weight):
        raise ValueError("--pose-weight must be nonnegative and finite")
    if args.pose_weight > 0:
        if args.ct_patches != 2 or not args.global_negatives or args.encoder_context != "dilated":
            raise ValueError("Experiment 8 pose ranking requires --ct-patches 2, --global-negatives and --encoder-context dilated")
        if not (1 <= args.pose_count <= 12 and 8 <= args.pose_max_anchors <= args.max_us_cells and
                args.pose_translation_mm > 0 and 0 < args.pose_rotation_deg <= 90):
            raise ValueError("Invalid pose hypothesis count, anchors, or perturbation parameters")
    if args.hard_negatives:
        if not args.global_negatives:
            raise ValueError("--hard-negatives requires --global-negatives")
        if not (2 <= args.hard_negative_candidates <= 8):
            raise ValueError("--hard-negative-candidates must be 2..8")
        if not (np.isfinite(args.hard_negative_fraction) and 0.0 <= args.hard_negative_fraction <= 1.0):
            raise ValueError("--hard-negative-fraction must be in [0,1]")
    if args.global_negatives:
        if args.ct_patches != 2:
            raise ValueError("Global negative training requires --ct-patches 2")
        if args.negative_patch_size < 16 or args.negative_patch_size % 16:
            raise ValueError("--negative-patch-size must be divisible by 16")
        if not (args.max_negative_ct_cells > 0 and args.contrastive_weight >= 0 and
                np.isfinite(args.contrastive_weight) and 0 < args.contrastive_temperature <= 1 and
                np.isfinite(args.negative_exclusion_mm) and
                args.negative_exclusion_mm > args.positive_radius_mm > 0):
            raise ValueError("Invalid contrastive temperature, weights, sampling limits or margins")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    protected = [
        PROJECT_ROOT / "outputs" / "native_registration" / name
        for name in ("markova_baseline_v1", "markova_two_patch_v1")
    ]
    if output.resolve() in [p.resolve() for p in protected]:
        raise ValueError("Refusing to overwrite a completed baseline or two-patch run.")
    if args.resume is None and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}. Choose a new run name.")
    if args.resume is not None and Path(args.resume).name != "latest.pt":
        raise ValueError("Resume only from an epoch-complete latest.pt, never recovery.pt.")
    output.mkdir(parents=True, exist_ok=True)

    generated_root = PROJECT_ROOT / "Data" / "Generated_US_2D"
    trusted_root = PROJECT_ROOT / "Data" / "TRUSTED"
    split_file = PROJECT_ROOT / "outputs" / "native_registration" / "patient_splits_seed42.json"
    splits, manifest_hash = load_verified_splits(generated_root, split_file)

    train_rows = balanced_sample_limit(splits["train"], args.max_train_samples, args.seed)
    val_rows = balanced_sample_limit(splits["val"], args.max_val_samples, args.seed)
    if args.global_negatives:
        common = dict(
            negative_patch_shape=(args.negative_patch_size,) * 3,
            exclusion_margin_mm=args.negative_exclusion_mm,
            negative_sampling=args.negative_sampling,
        )
        if args.hard_negatives:
            train_data = HardNegativeRegistrationDataset(
                train_rows, generated_root, trusted_root, random_negatives=True,
                candidate_count=args.hard_negative_candidates, **common,
            )
        else:
            train_data = FullVolumeNegativeRegistrationDataset(
                train_rows, generated_root, trusted_root, random_negatives=True, **common,
            )
        # Match Experiment 3 validation: one deterministic negative crop,
        # never mined using current validation descriptors. This also makes
        # the across-epoch validation loss comparable to the prior experiment.
        val_data = FullVolumeNegativeRegistrationDataset(
            val_rows, generated_root, trusted_root, random_negatives=False, **common,
        )
    else:
        dataset_class = (MultiPatchRegistrationDataset if args.ct_patches == 2
                         else PairedRegistrationDataset)
        train_data = dataset_class(train_rows, generated_root, trusted_root)
        val_data = dataset_class(val_rows, generated_root, trusted_root)

    train_loader = DataLoader(train_data, batch_size=1, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    models = (MarkovaUSDescriptorEncoder2D(context_mode=args.encoder_context).to(device),
              MarkovaCTDescriptorEncoder3D(context_mode=args.encoder_context).to(device),
              MarkovaDualSoftmaxMatcher().to(device))
    criterion = MarkovaSpatialCorrespondenceLoss(beta=args.beta, distance_unit="mm")
    optimizer = torch.optim.AdamW(
        [parameter for model in models for parameter in model.parameters()],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        resume_file = args.resume if args.resume.is_absolute() else PROJECT_ROOT / args.resume
        checkpoint = torch.load(resume_file, map_location="cpu", weights_only=True)
        stored_args = checkpoint.get("train_args", {})
        for key in ("pose_weight", "pose_count", "pose_translation_mm", "pose_rotation_deg", "pose_max_anchors"):
            if stored_args.get(key, {"pose_weight": 0.0, "pose_count": 4,
                                   "pose_translation_mm": 20.0, "pose_rotation_deg": 20.0,
                                   "pose_max_anchors": 64}[key]) != getattr(args, key):
                raise ValueError(f"Cannot resume: {key} differs from saved experiment")
        if stored_args.get("encoder_context", "none") != args.encoder_context:
            raise ValueError("Cannot resume with a different encoder-context architecture")
        if stored_args.get("hard_negatives", False) != args.hard_negatives:
            raise ValueError("Cannot resume with different hard-negative mining settings")
        if args.hard_negatives:
            for key in ("hard_negative_candidates", "hard_negative_fraction"):
                if stored_args.get(key) != getattr(args, key):
                    raise ValueError(f"Cannot resume: {key} differs from saved experiment")
        if stored_args.get("global_negatives", False) != args.global_negatives:
            raise ValueError("Cannot resume checkpoint with a different negative-sampling objective")
        if args.global_negatives:
            for key in ("negative_patch_size", "negative_exclusion_mm", "negative_sampling",
                        "max_negative_ct_cells", "contrastive_weight",
                        "contrastive_temperature", "positive_radius_mm"):
                if stored_args.get(key) != getattr(args, key):
                    raise ValueError(f"Cannot resume: {key} differs from saved experiment")
        if stored_args.get("ct_patches", 1) != args.ct_patches:
            raise ValueError("Checkpoint CT patch count differs from requested training mode.")
        if args.ct_patches == 2 and checkpoint.get("train_args", {}).get("max_us_cells") != args.max_us_cells:
            raise ValueError("Checkpoint max-us-cells differs from requested setting.")
        if checkpoint.get("manifest_sha256") != manifest_hash:
            raise ValueError("Checkpoint dataset checksum does not match current manifest.")
        for model, key in zip(models, ("us_encoder", "ct_encoder", "matcher")):
            model.load_state_dict(checkpoint[key])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if resume_file.resolve() != (output / "latest.pt").resolve():
            raise ValueError("Resume checkpoint must be latest.pt in the selected output directory.")
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_val_loss = float(checkpoint["best_val_loss"])
        print(f"Resumed after epoch {start_epoch - 1}")

    config = vars(args).copy()
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in config.items()}
    save_json(output / "run_config.json", {
        "command_arguments": config,
        "manifest_sha256": manifest_hash,
        "device": str(device),
        "train_samples": len(train_rows), "val_samples": len(val_rows),
        "train_patients": len({r["patient_id"] for r in train_rows}),
        "val_patients": len({r["patient_id"] for r in val_rows}),
        "encoder_context": args.encoder_context,
        "ct_patches": args.ct_patches,
        "max_us_cells": args.max_us_cells if args.ct_patches == 2 else None,
        "global_negative_sampling": args.global_negatives,
        "hard_negative_mining": args.hard_negatives,
        "hard_negative_candidates": args.hard_negative_candidates if args.hard_negatives else None,
        "hard_negative_fraction": args.hard_negative_fraction if args.hard_negatives else None,
        "negative_exclusion_mm": args.negative_exclusion_mm if args.global_negatives else None,
        "contrastive_weight": args.contrastive_weight if args.global_negatives else None,
        "pose_training": args.pose_weight > 0,
        "pose_weight": args.pose_weight,
        "pose_count": args.pose_count,
        "pose_translation_mm": args.pose_translation_mm,
        "pose_rotation_deg": args.pose_rotation_deg,
        "pose_max_anchors": args.pose_max_anchors,
        "note": "Two positive CT patches, sampled real CT negatives and optional organ-agnostic pose ranking. No reflection, no full-volume backpropagation, no test patients.",
    })

    print(f"Device: {device} | train={len(train_rows)} | val={len(val_rows)} | epochs={args.epochs}", flush=True)
    metrics_file = output / "training_history.csv"

    if start_epoch > args.epochs:
        print("Checkpoint already reached the requested number of epochs.")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        current_epoch = epoch

        def save_recovery(steps_this_epoch):
            # Snapshot only: partial epochs are NOT eligible for exact resume.
            write_checkpoint(output / "recovery.pt", current_epoch - 1,
                             global_step + steps_this_epoch, best_val_loss, models, optimizer,
                             config, manifest_hash)

        train_stats = run_epoch(
            train_loader, models, criterion, device, optimizer, scaler, args.amp,
            epoch, args.epochs, args.log_every, args.save_every_steps, save_recovery,
            args.max_us_cells, args.max_negative_ct_cells, args.contrastive_weight,
            args.contrastive_temperature, args.negative_exclusion_mm, args.positive_radius_mm,
            args.hard_negative_fraction,
            args.pose_weight, args.pose_count, args.pose_translation_mm,
            args.pose_rotation_deg, args.pose_max_anchors,
        )
        global_step += len(train_loader)
        val_stats = run_epoch(
            val_loader, models, criterion, device, None, None, False,
            epoch, args.epochs, args.log_every, 0, lambda: None,
            args.max_us_cells, args.max_negative_ct_cells, args.contrastive_weight,
            args.contrastive_temperature, args.negative_exclusion_mm, args.positive_radius_mm,
            args.hard_negative_fraction,
            args.pose_weight, args.pose_count, args.pose_translation_mm,
            args.pose_rotation_deg, args.pose_max_anchors,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "train_spatial_loss": train_stats["spatial_loss"],
            "val_spatial_loss": val_stats["spatial_loss"],
            "train_contrastive_loss": train_stats["contrastive_loss"],
            "val_contrastive_loss": val_stats["contrastive_loss"],
            "train_contrastive_anchors_mean": train_stats["contrastive_anchors_mean"],
            "val_contrastive_anchors_mean": val_stats["contrastive_anchors_mean"],
            "train_pose_loss": train_stats["pose_loss"],
            "val_pose_loss": val_stats["pose_loss"],
            "train_pose_comparisons": train_stats["pose_comparisons"],
            "val_pose_comparisons": val_stats["pose_comparisons"],
            "train_pose_correct_fraction": train_stats["pose_correct_fraction"],
            "val_pose_correct_fraction": val_stats["pose_correct_fraction"],
            "train_pose_positive_score": train_stats["pose_positive_score"],
            "val_pose_positive_score": val_stats["pose_positive_score"],
            "train_pose_negative_score": train_stats["pose_negative_score"],
            "val_pose_negative_score": val_stats["pose_negative_score"],
            "train_hard_negative_score_mean": train_stats["hard_negative_score_mean"],
            "train_hard_negative_best_score_mean": train_stats["hard_negative_best_score_mean"],
            "train_hard_negative_selected_rate": train_stats["hard_negative_selected_rate"],
            "train_median_match_error_mm": train_stats["median_match_error_mm"],
            "val_median_match_error_mm": val_stats["median_match_error_mm"],
            "train_positive_within_10mm": train_stats["positive_within_10mm"],
            "val_positive_within_10mm": val_stats["positive_within_10mm"],
            "train_positive_detection_rate": train_stats["positive_detection_rate"],
            "val_positive_detection_rate": val_stats["positive_detection_rate"],
            "train_patch_sink_accuracy": train_stats["patch_sink_accuracy"],
            "val_patch_sink_accuracy": val_stats["patch_sink_accuracy"],
        }
        first_write = not metrics_file.is_file()
        with metrics_file.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if first_write:
                writer.writeheader()
            writer.writerow(row)

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            write_checkpoint(output / "best.pt", epoch, global_step, best_val_loss,
                             models, optimizer, config, manifest_hash)

        write_checkpoint(output / "latest.pt", epoch, global_step, best_val_loss,
                         models, optimizer, config, manifest_hash)

        print(f"EPOCH {epoch}: train loss={train_stats['loss']:.4f} | "
              f"val loss={val_stats['loss']:.4f} | "
              f"val 10mm positive recall={val_stats['positive_within_10mm']:.3f} | "
              f"best val loss={best_val_loss:.4f}", flush=True)

    print(f"Training complete. Best checkpoint: {output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
