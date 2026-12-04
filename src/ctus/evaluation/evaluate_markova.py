"""Full-volume, pose-free inference and held-out evaluation for Markova CT/US.

Examples from the repository root (Windows):
  .\\.venv\\Scripts\\python.exe src\\ctus\\evaluation\\evaluate_markova.py --split val
  .\\.venv\\Scripts\\python.exe src\\ctus\\evaluation\\evaluate_markova.py --split val --samples-per-kidney 0

No landmark, reference pose, or kidney mask is used to produce predictions.
Reference annotations are loaded ONLY AFTER predictions for scoring.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ctus.evaluation.ct_sliding_window import (  # noqa: E402
    infer_ct_descriptor_volume, load_native_ct_volume,
)
from ctus.models.markova.markova_encoders import (  # noqa: E402
    MarkovaCTDescriptorEncoder3D, MarkovaUSDescriptorEncoder2D,
)
from ctus.models.markova.markova_matching import (  # noqa: E402
    MarkovaDualSoftmaxMatcher, ct_flat_indices_to_kji,
)
from ctus.models.markova.markova_run_utils import (  # noqa: E402
    load_verified_splits, numpy_apply_affine, rigid_ransac,
    rotation_error_degrees, save_json, select_evaluation_samples,
    summarize_numeric, us_descriptor_metric_points,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("outputs/native_registration/markova_baseline_v1/best.pt"))
    parser.add_argument("--split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--samples-per-kidney", type=int, default=1,
                        help="1 = quick evaluation, 0 = ALL held-out images")
    parser.add_argument("--max-correspondences", type=int, default=192)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--ransac-iterations", type=int, default=2500)
    parser.add_argument("--ransac-threshold-mm", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-reference-metrics", action="store_true",
                        help="Only output predictions, without opening annotations")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--filter-mode", choices=("none", "sink"), default="none",
                        help="none = baseline; sink = require real match to beat unmatched sink")
    parser.add_argument("--min-log-margin", type=float, default=0.0,
                        help="Minimum log(real match) minus log(sink) for sink filtering")
    parser.add_argument("--match-topk", type=int, choices=(1, 5, 10), default=1,
                        help="1 = unchanged baseline; 5/10 = geometric multi-candidate RANSAC")
    parser.add_argument("--topk-triangle-tolerance-mm", type=float, default=20.0,
                        help="Pairwise distance tolerance when forming rigid top-k hypotheses")
    parser.add_argument("--topk-hypotheses-per-triple", type=int, default=3,
                        help="Maximum feasible candidate triples evaluated for each US triple")
    parser.add_argument("--write-correspondences", action="store_true",
                        help="Save selected matches, geometrical reference error, and RANSAC residuals")
    return parser.parse_args()


def load_models(checkpoint_path, device, expected_manifest_sha):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if saved.get("manifest_sha256") != expected_manifest_sha:
        raise ValueError("Checkpoint was trained using a different manifest.")

    # Old checkpoints default to the original architecture. Experiment 7
    # records the new encoder choice in train_args, so no manual evaluator
    # flags and no unsafe non-strict weight loading are required.
    context_mode = saved.get("train_args", {}).get("encoder_context", "none")
    if context_mode not in ("none", "dilated"):
        raise ValueError(f"Unsupported checkpoint encoder_context: {context_mode!r}")
    models = (MarkovaUSDescriptorEncoder2D(context_mode=context_mode).to(device).eval(),
              MarkovaCTDescriptorEncoder3D(context_mode=context_mode).to(device).eval(),
              MarkovaDualSoftmaxMatcher().to(device).eval())

    for model, name in zip(models, ("us_encoder", "ct_encoder", "matcher")):
        model.load_state_dict(saved[name])

    return models, int(saved["epoch"])


def load_blind_us(sample_path):
    """Read only image, spacing. No masks, transforms or landmark labels."""
    with np.load(sample_path, allow_pickle=False) as file:
        image = np.asarray(file["image"], dtype=np.float32)
        spacing = float(np.asarray(file["pixel_spacing_mm"]).item())
        kidney = str(np.asarray(file["kidney_id"]).item())

    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError(f"Invalid ultrasound image: {sample_path}")

    us_input = torch.from_numpy(np.ascontiguousarray(image / 255.0))[None, None]
    return us_input, image.shape, spacing, kidney


def estimate_pose_from_full_ct(us_input, image_shape_hw, spacing_mm,
                               ct_descriptor_result, models, device, args):
    """Blind descriptor matching and RANSAC, with no reference pose inputs."""
    us_model, _, matcher = models
    with torch.inference_mode():
        us_features = us_model(us_input.to(device))

    descriptors = ct_descriptor_result["ct_descriptors"]
    valid = ct_descriptor_result["valid_descriptor_centres_kji"].flatten()
    valid_flat_indices = torch.nonzero(valid, as_tuple=False).flatten()
    ct_features = descriptors.flatten(2).transpose(1, 2)[:, valid, :].contiguous()

    match_topk = int(args.match_topk)
    matches = matcher.match_full_ct_chunked(
        us_features, ct_features, chunk_size=args.chunk_size,
        topk=match_topk, device=device,
    )

    us_count = int(us_features.shape[-2] * us_features.shape[-1])
    source_mm = us_descriptor_metric_points(
        us_features.shape[-2:], image_shape_hw, spacing_mm, stride=8
    )
    assert len(source_mm) == us_count

    local_ct_index = matches.ct_indices[:, 0]
    global_ct_index = valid_flat_indices[local_ct_index]
    dk, dj, di = ct_descriptor_result["descriptor_shape_kji"]
    matched_kji = ct_flat_indices_to_kji(global_ct_index, height=dj, width=di)
    ct_grid_ijk = matched_kji[:, [2, 1, 0]].numpy().astype(np.float64)
    target_world = numpy_apply_affine(
        ct_descriptor_result["ct_descriptor_to_world"], ct_grid_ijk,
    )

    confidence = matches.confidence[:, 0].numpy()
    log_confidence = matches.log_confidence[:, 0].numpy()
    sink_confidence = matches.sink_confidence.numpy()
    sink_log_confidence = matches.sink_log_confidence.numpy()
    log_margin = log_confidence - sink_log_confidence
    eligible = (np.ones(len(log_margin), dtype=bool) if args.filter_mode == "none"
                else log_margin >= args.min_log_margin)
    # Rank in log space to avoid confidence underflow for very large CT grids.
    order = np.argsort(-log_confidence, kind="stable")

    # Each CT descriptor contributes at most one 2D-to-3D candidate.
    chosen = []
    seen_ct = set()

    for index in order:
        if not eligible[index]:
            continue
        ct_id = int(global_ct_index[index])
        if ct_id in seen_ct:
            continue
        chosen.append(int(index))
        seen_ct.add(ct_id)
        if len(chosen) >= args.max_correspondences:
            break

    chosen = np.asarray(chosen, dtype=np.int64)
    selected_ct_global = global_ct_index[chosen].numpy()
    selected_ct_world = target_world[chosen].copy()
    selected_log_scores = log_confidence[chosen].copy()
    selected_ranks = np.zeros(len(chosen), dtype=np.int64)
    unique_inlier_mask = None
    hypotheses_evaluated = None

    if match_topk == 1:
        # Preserve Experiment 4's original top-1 RANSAC path exactly.
        ransac = rigid_ransac(
            source_mm[chosen], selected_ct_world,
            seed=args.seed, iterations=args.ransac_iterations,
            inlier_threshold_mm=args.ransac_threshold_mm,
        )
    else:
        from ctus.evaluation.geometry_topk import grouped_topk_ransac

        # Convert every top-k CT descriptor index into the same physical CT
        # world-coordinate system used by the original top-1 evaluator.
        all_ct_flat = valid_flat_indices[matches.ct_indices[chosen]]
        all_kji = ct_flat_indices_to_kji(
            all_ct_flat.reshape(-1), height=dj, width=di,
        )
        candidate_grid_ijk = all_kji[:, [2, 1, 0]].numpy().astype(np.float64)
        all_ct_world = numpy_apply_affine(
            ct_descriptor_result["ct_descriptor_to_world"], candidate_grid_ijk,
        ).reshape(len(chosen), match_topk, 3)
        all_ct_ids = all_ct_flat.numpy()
        all_scores = matches.log_confidence[chosen].numpy()

        ransac = grouped_topk_ransac(
            source_mm[chosen], all_ct_world, all_ct_ids, all_scores,
            seed=args.seed, iterations=args.ransac_iterations,
            inlier_threshold_mm=args.ransac_threshold_mm,
            triangle_tolerance_mm=args.topk_triangle_tolerance_mm,
            max_hypotheses_per_triple=args.topk_hypotheses_per_triple,
        )
        # For diagnostics, select each US cell's geometrically closest CT
        # candidate under the blind predicted pose. Unsuccessful fits retain
        # top1 candidates so downstream reports can still be produced.
        hypotheses_evaluated = int(ransac["hypotheses_evaluated"])
        if ransac["success"]:
            selected_ranks = ransac["candidate_ranks"]
            unique_inlier_mask = ransac["inlier_mask"]
        selected_ct_global = all_ct_ids[np.arange(len(chosen)), selected_ranks]
        selected_ct_world = all_ct_world[np.arange(len(chosen)), selected_ranks]
        selected_log_scores = all_scores[np.arange(len(chosen)), selected_ranks]

    return {
        "ransac": ransac,
        "candidate_matches": int(len(chosen)),
        "match_topk": match_topk,
        "geometric_hypotheses_evaluated": hypotheses_evaluated,
        "mean_candidate_rank_used": (
            float(np.mean(selected_ranks + 1)) if len(chosen) and ransac["success"] else None
        ),
        "unique_ct_descriptor_matches": int(len(np.unique(global_ct_index.numpy()))),
        "fraction_top1_above_sink": float(np.mean(log_margin > 0)),
        "median_top1_confidence": float(np.median(confidence)),
        "ct_descriptor_locations": int(ct_features.shape[1]),
        "top1_eligible_count": int(eligible.sum()),
        "selected_matches": {
            "us_flat_indices": chosen.copy(),
            "ct_flat_indices": selected_ct_global,
            "us_metric_points_mm": source_mm[chosen].copy(),
            "ct_world_points_mm": selected_ct_world,
            "log_match_score": selected_log_scores,
            "candidate_rank": selected_ranks + 1,
            "unique_ransac_inlier_mask": unique_inlier_mask,
            "log_sink_score": sink_log_confidence[chosen].copy(),
            "log_margin": selected_log_scores - sink_log_confidence[chosen],
        },
    }


def reference_metrics(sample_path, trusted_root, predicted_pose):
    """Load labels ONLY after predicting; reference itself is approximate."""
    from ctus.data.pair import load_registration_pair

    pair = load_registration_pair(sample_path, trusted_root)
    reference = pair["reference_frame_to_ct_world"]
    result = {
        "reference_surface_rms_mm": float(pair["reference_surface_rms_mm"]),
        "reference_pelvis_tre_mm": float(pair["reference_pelvis_tre_mm"]),
    }

    if predicted_pose is None:
        result.update({"rotation_error_deg": None,
                       "center_error_mm": None,
                       "pelvis_tre_mm": None,
                       "surface_mean_tre_mm": None,
                       "success_10deg_10mm": False})
        return result

    result["rotation_error_deg"] = rotation_error_degrees(predicted_pose, reference)
    result["center_error_mm"] = float(np.linalg.norm(predicted_pose[:3, 3] - reference[:3, 3]))
    result["success_10deg_10mm"] = bool(
        result["rotation_error_deg"] < 10.0 and result["center_error_mm"] < 10.0
    )

    # Score predicted physical pose against TRUSTED landmarks. The renal pelvis
    # at index zero was held out from fitting the six-surface landmark reference.
    original_us_landmarks = pair["us_landmarks_qc_only"]
    frame_landmarks = numpy_apply_affine(
        np.linalg.inv(pair["frame_to_us_world"]), original_us_landmarks
    )
    predicted_world = numpy_apply_affine(predicted_pose, frame_landmarks)
    errors = np.linalg.norm(predicted_world - pair["ct_landmarks_qc_only"], axis=1)
    result["pelvis_tre_mm"] = float(errors[0])
    result["surface_mean_tre_mm"] = float(errors[1:].mean())

    return result



def selected_match_diagnostics(record, selected_matches, pose, inlier_threshold_mm,
                               reference_frame_to_ct_world=None):
    """Post-prediction diagnostics, never used to select the predicted pose."""
    source = selected_matches["us_metric_points_mm"]
    target = selected_matches["ct_world_points_mm"]
    reference_points = (
        numpy_apply_affine(reference_frame_to_ct_world, source)
        if reference_frame_to_ct_world is not None else None
    )
    fitted_points = numpy_apply_affine(pose, source) if pose is not None else None
    rows = []
    for i, (us_point, ct_point) in enumerate(zip(source, target)):
        residual = (float(np.linalg.norm(fitted_points[i] - ct_point))
                    if fitted_points is not None else None)
        error = (float(np.linalg.norm(reference_points[i] - ct_point))
                 if reference_points is not None else None)
        rows.append({
            "sample_path": record["sample_path"],
            "patient_id": record["patient_id"],
            "kidney_id": record["kidney_id"],
            "us_flat_index": int(selected_matches["us_flat_indices"][i]),
            "ct_flat_index": int(selected_matches["ct_flat_indices"][i]),
            "us_local_x_mm": float(us_point[0]),
            "us_local_y_mm": float(us_point[1]),
            "ct_world_x_mm": float(ct_point[0]),
            "ct_world_y_mm": float(ct_point[1]),
            "ct_world_z_mm": float(ct_point[2]),
            "log_match_score": float(selected_matches["log_match_score"][i]),
            "log_sink_score": float(selected_matches["log_sink_score"][i]),
            "log_margin": float(selected_matches["log_margin"][i]),
            "candidate_rank": int(selected_matches["candidate_rank"][i]),
            "reference_match_error_mm": error,
            "ransac_residual_mm": residual,
            "ransac_inlier": (bool(selected_matches["unique_ransac_inlier_mask"][i])
                               if selected_matches["unique_ransac_inlier_mask"] is not None
                               else (residual is not None and residual <= inlier_threshold_mm)),
        })
    return rows

def main():
    args = arguments()
    torch.set_num_threads(min(8, torch.get_num_threads()))

    if args.samples_per_kidney < 0 or args.max_correspondences < 6:
        raise ValueError("Invalid evaluation sample or correspondence count.")
    if not np.isfinite(args.min_log_margin):
        raise ValueError("--min-log-margin must be finite.")
    if args.ransac_iterations < 1 or args.topk_hypotheses_per_triple < 1 or args.topk_triangle_tolerance_mm < 0:
        raise ValueError("Invalid top-k geometry settings.")

    generated_root = PROJECT_ROOT / "Data" / "Generated_US_2D"
    trusted_root = PROJECT_ROOT / "Data" / "TRUSTED"
    split_file = PROJECT_ROOT / "outputs" / "native_registration" / "patient_splits_seed42.json"
    splits, manifest_sha = load_verified_splits(generated_root, split_file)
    records = select_evaluation_samples(splits[args.split], args.samples_per_kidney)

    checkpoint_path = (args.checkpoint if args.checkpoint.is_absolute()
                       else PROJECT_ROOT / args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, epoch = load_models(checkpoint_path, device, manifest_sha)

    output = (args.output if args.output is not None
              else Path("outputs/native_registration/markova_baseline_v1") /
                   f"evaluation_{args.split}")
    output = output if output.is_absolute() else PROJECT_ROOT / output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Evaluation output already exists and is not empty: {output}. "
            "Choose a fresh --output directory to preserve previous results."
        )
    output.mkdir(parents=True, exist_ok=True)

    by_patient = defaultdict(list)
    for record in records:
        by_patient[record["patient_id"]].append(record)

    print(f"Checkpoint epoch {epoch} | split={args.split} | "
          f"patients={len(by_patient)} | US frames={len(records)} | device={device}", flush=True)

    rows = []
    jsonl_path = output / "predictions.jsonl"
    correspondences_path = output / "selected_correspondences.csv"
    correspondence_rows = []
    initial_time = time.monotonic()

    with jsonl_path.open("w", encoding="utf-8") as json_handle:
        for patient_index, (patient, patient_records) in enumerate(sorted(by_patient.items()), 1):
            ct_path = trusted_root / "CT_DATA" / "CT_images" / f"{patient}_imgCT.nii.gz"
            native_ct = load_native_ct_volume(ct_path)
            ct_output = infer_ct_descriptor_volume(
                ct_tensor_cpu=native_ct["ct"],
                ct_affine_ijk_to_world=native_ct["ct_affine_ijk_to_world"],
                model=models[1], roi_size_kji=(96, 96, 96), overlap=0.25,
                descriptor_stride=8, sw_batch_size=1,
                sw_device=device, progress=False,
            )
            del native_ct
            gc.collect()

            print(f"CT {patient_index}/{len(by_patient)} patient {patient}: "
                  f"{tuple(ct_output['ct_descriptors'].shape)} | "
                  f"US frames={len(patient_records)}", flush=True)

            for record in patient_records:
                sample_path = generated_root / record["sample_path"]
                us_input, image_shape, us_spacing, kidney = load_blind_us(sample_path)
                if kidney != record["kidney_id"]:
                    raise ValueError("Manifest and US NPZ kidney IDs disagree.")

                blind = estimate_pose_from_full_ct(
                    us_input, image_shape, us_spacing, ct_output, models,
                    device, args,
                )
                pose = blind["ransac"]["pose"]

                row = {
                    "sample_path": record["sample_path"],
                    "patient_id": patient,
                    "kidney_id": kidney,
                    "split": args.split,
                    "pose_success": bool(blind["ransac"]["success"]),
                    "failure_reason": blind["ransac"]["reason"],
                    "ransac_inliers": int(blind["ransac"]["inliers"]),
                    "ransac_inlier_rmse_mm": blind["ransac"]["inlier_rmse_mm"],
                    "candidate_matches": blind["candidate_matches"],
                    "match_topk": blind["match_topk"],
                    "geometric_hypotheses_evaluated": blind["geometric_hypotheses_evaluated"],
                    "mean_candidate_rank_used": blind["mean_candidate_rank_used"],
                    "unique_ct_descriptor_matches": blind["unique_ct_descriptor_matches"],
                    "fraction_top1_above_sink": blind["fraction_top1_above_sink"],
                    "median_top1_confidence": blind["median_top1_confidence"],
                    "ct_descriptor_locations": blind["ct_descriptor_locations"],
                    "top1_eligible_count": blind["top1_eligible_count"],
                }

                if not args.skip_reference_metrics:
                    row.update(reference_metrics(sample_path, trusted_root, pose))

                if args.write_correspondences:
                    # Only read annotated reference geometry AFTER blind prediction.
                    reference_pose = None
                    if not args.skip_reference_metrics:
                        from ctus.data.pair import load_registration_pair
                        reference_pose = load_registration_pair(
                            sample_path, trusted_root
                        )["reference_frame_to_ct_world"]
                    correspondence_rows.extend(selected_match_diagnostics(
                        record, blind["selected_matches"], pose,
                        args.ransac_threshold_mm, reference_pose,
                    ))

                rows.append(row)
                prediction_record = {
                    **row,
                    "predicted_frame_to_ct_world": pose.tolist() if pose is not None else None,
                }
                json_handle.write(json.dumps(prediction_record, allow_nan=False) + "\n")
                json_handle.flush()

                print(f"  {record['sample_path']}: "
                      f"{'POSE' if row['pose_success'] else 'FAIL'} "
                      f"inliers={row['ransac_inliers']} "
                      f"pelvis_TRE={row.get('pelvis_tre_mm')} ", flush=True)

            del ct_output
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("No registration results were generated.")

    csv_path = output / "per_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if args.write_correspondences:
        fieldnames = [
            "sample_path", "patient_id", "kidney_id", "us_flat_index",
            "ct_flat_index", "us_local_x_mm", "us_local_y_mm",
            "ct_world_x_mm", "ct_world_y_mm", "ct_world_z_mm",
            "log_match_score", "log_sink_score", "log_margin", "candidate_rank",
            "reference_match_error_mm", "ransac_residual_mm", "ransac_inlier",
        ]
        with correspondences_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(correspondence_rows)

    successful = [row for row in rows if row["pose_success"]]
    summary = {
        "checkpoint": str(checkpoint_path), "checkpoint_epoch": epoch,
        "split": args.split, "samples_per_kidney": args.samples_per_kidney,
        "filter_mode": args.filter_mode, "min_log_margin": args.min_log_margin,
        "max_correspondences": args.max_correspondences,
        "match_topk": args.match_topk,
        "topk_triangle_tolerance_mm": args.topk_triangle_tolerance_mm if args.match_topk > 1 else None,
        "topk_hypotheses_per_triple": args.topk_hypotheses_per_triple if args.match_topk > 1 else None,
        "samples_evaluated": len(rows),
        "patients_evaluated": len(by_patient),
        "pose_success_count": len(successful),
        "pose_success_rate": len(successful) / len(rows),
        "runtime_seconds": round(time.monotonic() - initial_time, 2),
        "reference_metrics_available": not args.skip_reference_metrics,
        "notes": [
            "Reference poses derive from six landmarks and are approximate.",
            "Pelvis landmark is held out from reference fitting.",
            "Failures count as failures, not zero-error registrations.",
            "Global inference uses no masks, landmarks, or reference pose.",
        ],
    }

    if not args.skip_reference_metrics:
        summary["success_10deg_10mm_rate_all_samples"] = (
            sum(bool(row["success_10deg_10mm"]) for row in rows) / len(rows)
        )
        for name in ("rotation_error_deg", "center_error_mm", "pelvis_tre_mm",
                     "surface_mean_tre_mm", "ransac_inliers"):
            summary[name] = summarize_numeric(row.get(name) for row in successful)

    save_json(output / "summary.json", summary)
    print("\nEVALUATION COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"Per-sample metrics: {csv_path}")
    print(f"Predicted poses: {jsonl_path}")
    if args.write_correspondences:
        print(f"Selected correspondences: {correspondences_path}")


if __name__ == "__main__":
    main()
