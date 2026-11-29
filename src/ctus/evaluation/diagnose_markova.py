"""Read-only real-data diagnostics: US-to-full-CT top-k recall and grid oracle.

Run from the project root; see README_DIAGNOSTICS.md.
This script does not train, alter weights, change datasets, or write predictions.
Reference geometry is loaded only AFTER the model has produced blind matches.
Use the validation split for model-development decisions; keep test untouched.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ctus.evaluation.ct_sliding_window import infer_ct_descriptor_volume, load_native_ct_volume
from ctus.evaluation.evaluate_markova import load_models, load_blind_us
from ctus.evaluation.diagnostic_geometry import retrieval_diagnostics, oracle_pose_diagnostics, apply_affine
from ctus.data.pair import load_registration_pair
from ctus.models.markova.markova_run_utils import (
    load_verified_splits, select_evaluation_samples, us_descriptor_metric_points,
    rigid_ransac, rotation_error_degrees, save_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples-per-kidney", type=int, default=1,
                        help="1 = fast representative run; 0 = all 180 validation images")
    parser.add_argument("--topk", type=int, default=10, choices=(10,),
                        help="Retrieve top 10 and evaluate recall at 1, 5 and 10")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle-ransac-iterations", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def valid_ct_world_grid(ct_out):
    """Return valid descriptor points in world mm and corresponding mask."""
    mask = ct_out["valid_descriptor_centres_kji"].flatten().cpu().bool()
    ids = torch.nonzero(mask, as_tuple=False).flatten().numpy().astype(np.int64)
    if len(ids) < 10:
        raise ValueError("CT contains too few valid descriptor centres")
    kd, jd, idim = ct_out["descriptor_shape_kji"]
    k = ids // (jd * idim)
    j = (ids // idim) % jd
    i = ids % idim
    grid_ijk = np.stack((i, j, k), axis=1)
    world = apply_affine(ct_out["ct_descriptor_to_world"], grid_ijk)
    return mask, world


def inside_us_cells(pair, feature_shape_hw, image_shape_hw, stride=8):
    """Diagnostic-only inside-source-volume mask sampled at descriptor centres."""
    h, w = feature_shape_hw
    image_h, image_w = image_shape_hw
    vs, us = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    pixels_u = np.clip(np.rint(us.ravel() * stride + (stride - 1) / 2).astype(int), 0, image_w-1)
    pixels_v = np.clip(np.rint(vs.ravel() * stride + (stride - 1) / 2).astype(int), 0, image_h-1)
    return pair["us_inside_volume"][pixels_v, pixels_u].astype(bool)


def summarize_rows(rows):
    count = sum(row["n_eligible"] for row in rows)
    overall = {"samples_evaluated": len(rows), "evaluable_descriptor_cells": count}
    for distance in (10, 20):
        for rank in (1, 5, 10):
            key = f"hits_top{rank}_{distance}mm"
            overall[f"recall_top{rank}_{distance}mm"] = (
                sum(row[key] for row in rows) / count if count else None
            )
    oracle_successes = [row for row in rows if row["oracle_success"]]
    oracle_accurate = [row for row in oracle_successes if (
        row["oracle_rotation_error_deg"] <= 5.0 and row["oracle_center_error_mm"] <= 10.0
    )]
    overall.update({
        "oracle_pose_success_count": len(oracle_successes),
        "oracle_pose_within_5deg_10mm_count": len(oracle_accurate),
        "oracle_pose_success_rate": len(oracle_successes)/len(rows) if rows else None,
        "notes": [
            "Top-k recall is against approximate landmark-derived reference points, not absolute ground truth.",
            "Eligible cells are inside the original ultrasound source volume and within 10 mm of a valid CT descriptor centre.",
            "Oracle uses snapped reference-derived CT grid correspondences, NOT model predictions.",
            "Reference information is used for diagnostics only; no network weights or inference outputs are changed.",
        ],
    })
    return overall


def main():
    args = parse_args()
    if args.samples_per_kidney < 0 or args.chunk_size < 1 or args.oracle_ransac_iterations < 1:
        raise ValueError("Invalid evaluation settings")
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing diagnostics: {output}")
    output.mkdir(parents=True, exist_ok=True)

    generated_root = PROJECT_ROOT / "Data" / "Generated_US_2D"
    trusted_root = PROJECT_ROOT / "Data" / "TRUSTED"
    split_file = PROJECT_ROOT / "outputs" / "native_registration" / "patient_splits_seed42.json"
    splits, manifest_sha = load_verified_splits(generated_root, split_file)
    records = select_evaluation_samples(splits["val"], args.samples_per_kidney)
    ckpt = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (us_model, ct_model, matcher), epoch = load_models(ckpt, device, manifest_sha)
    by_patient = defaultdict(list)
    for record in records:
        by_patient[record["patient_id"]].append(record)

    rows = []
    print(f"Diagnostic run: {len(records)} validation US images, model={ckpt.name}, device={device}", flush=True)
    for patient, patient_records in sorted(by_patient.items()):
        ct_path = trusted_root / "CT_DATA" / "CT_images" / f"{patient}_imgCT.nii.gz"
        ct_volume = load_native_ct_volume(ct_path)
        ct_out = infer_ct_descriptor_volume(
            ct_tensor_cpu=ct_volume["ct"],
            ct_affine_ijk_to_world=ct_volume["ct_affine_ijk_to_world"],
            model=ct_model, roi_size_kji=(96, 96, 96), overlap=0.25,
            descriptor_stride=8, sw_batch_size=1, sw_device=device, progress=False,
        )
        del ct_volume
        valid_mask, ct_grid_world = valid_ct_world_grid(ct_out)
        kd_tree = cKDTree(ct_grid_world)
        ct_features = ct_out["ct_descriptors"].flatten(2).transpose(1, 2)[:, valid_mask, :].contiguous()

        for record in patient_records:
            sample_path = generated_root / record["sample_path"]
            us_input, image_shape, spacing_mm, kidney = load_blind_us(sample_path)
            if kidney != record["kidney_id"]:
                raise ValueError("Kidney ID mismatch between manifest and generated image")

            # Blind descriptor retrieval first. These matches cannot use the reference.
            with torch.inference_mode():
                us_features = us_model(us_input.to(device))
                matches = matcher.match_full_ct_chunked(
                    us_features, ct_features, chunk_size=args.chunk_size,
                    topk=args.topk, device=device,
                )
            us_shape = tuple(int(x) for x in us_features.shape[-2:])
            source_mm = us_descriptor_metric_points(us_shape, image_shape, spacing_mm, stride=8)
            candidates_world = ct_grid_world[matches.ct_indices.numpy()]

            # Annotations are loaded only after model outputs have been computed.
            pair = load_registration_pair(sample_path, trusted_root)
            ref_pose = pair["reference_frame_to_ct_world"]
            reference_world = apply_affine(ref_pose, source_mm)
            grid_distances, nearest_ids = kd_tree.query(reference_world, k=1)
            inside_us = inside_us_cells(pair, us_shape, image_shape)
            retrieval = retrieval_diagnostics(
                source_mm, candidates_world, ref_pose, grid_distances, inside_us,
            )
            oracle = oracle_pose_diagnostics(
                source_mm, ct_grid_world[nearest_ids], grid_distances,
                inside_us, ref_pose, rigid_ransac, rotation_error_degrees,
                iterations=args.oracle_ransac_iterations, seed=args.seed,
            )
            row = {"sample_path": record["sample_path"], "patient_id": patient,
                   "kidney_id": kidney, **retrieval, **oracle}
            rows.append(row)
            print(f"{kidney}: top1={row['recall_top1_10mm']}, "
                  f"top5={row['recall_top5_10mm']}, top10={row['recall_top10_10mm']}, "
                  f"oracle={row['oracle_success']} ", flush=True)

        del ct_out, ct_features, ct_grid_world, kd_tree
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("No diagnostic results")
    with (output / "diagnostics_per_sample.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"checkpoint": str(ckpt), "checkpoint_epoch": epoch, "split": "val", "samples_per_kidney": args.samples_per_kidney,
               "topk": args.topk, **summarize_rows(rows)}
    save_json(output / "diagnostics_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
