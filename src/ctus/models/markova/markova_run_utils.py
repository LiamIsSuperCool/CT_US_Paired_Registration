"""Shared utilities for the first end-to-end Markova-style CT/US baseline.

Reference poses and landmarks may be used ONLY when producing quantitative
training/validation/evaluation targets, never as inference model inputs.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def load_verified_splits(generated_root: Path, split_file: Path):
    """Read fixed patient splits; reject changed manifests or patient leakage."""
    from ...data.paired_dataset import read_generated_manifest

    generated_root = Path(generated_root)
    split_file = Path(split_file)
    manifest = generated_root / "manifest.csv"
    saved = json.loads(split_file.read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

    if actual_hash != saved.get("manifest_sha256"):
        raise ValueError("Manifest checksum differs from the saved patient split.")

    patient_groups = {name: set(saved["patients"][name]) for name in ("train", "val", "test")}

    if any(patient_groups[a] & patient_groups[b]
           for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Patient leakage between splits.")

    records = read_generated_manifest(generated_root)
    record_patients = {record["patient_id"] for record in records}

    if set.union(*patient_groups.values()) != record_patients:
        raise ValueError("Saved patient assignments do not cover the manifest exactly.")

    splits = {
        name: [record for record in records if record["patient_id"] in ids]
        for name, ids in patient_groups.items()
    }

    for name in splits:
        if len(splits[name]) != int(saved["sample_counts"][name]):
            raise ValueError(f"Unexpected {name} sample count in split file.")

    return splits, actual_hash


def balanced_sample_limit(records, limit: int, seed: int = 42):
    """Interleave kidneys so a short development run is not one kidney only."""
    if limit <= 0 or limit >= len(records):
        return list(records)

    rng = np.random.default_rng(seed)
    by_kidney = defaultdict(list)

    for row in records:
        by_kidney[row["kidney_id"]].append(row)

    keys = sorted(by_kidney)
    rng.shuffle(keys)

    for key in keys:
        rng.shuffle(by_kidney[key])

    selected = []
    while len(selected) < limit:
        any_added = False

        for key in keys:
            if by_kidney[key]:
                selected.append(by_kidney[key].pop())
                any_added = True

            if len(selected) == limit:
                break

        if not any_added:
            break

    return selected


def select_evaluation_samples(records, samples_per_kidney: int):
    """0 means all samples; otherwise choose early, reproducible examples."""
    if samples_per_kidney <= 0:
        return list(records)

    counts = defaultdict(int)
    selected = []

    for record in records:
        kid = record["kidney_id"]
        if counts[kid] < samples_per_kidney:
            selected.append(record)
            counts[kid] += 1

    return selected


def numpy_apply_affine(affine, points):
    """Transform one or more 3D points using 4x4 affine."""
    points = np.asarray(points, dtype=np.float64)
    affine = np.asarray(affine, dtype=np.float64)
    return points @ affine[:3, :3].T + affine[:3, 3]


def us_descriptor_metric_points(us_descriptor_shape_hw, image_shape_hw, spacing_mm, stride=8):
    """US descriptor centres in a metric plane with image centre as origin.

    Output flatten order [v,u], u fastest, matching the Markova US encoder.
    """
    h, w = map(int, us_descriptor_shape_hw)
    image_h, image_w = map(int, image_shape_hw)
    v, u = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    u_px = u.reshape(-1) * stride + (stride - 1) / 2
    v_px = v.reshape(-1) * stride + (stride - 1) / 2
    x = (u_px - (image_w - 1) / 2) * float(spacing_mm)
    y = (v_px - (image_h - 1) / 2) * float(spacing_mm)

    return np.stack((x, y, np.zeros_like(x)), axis=1)


def rotation_error_degrees(estimate, reference):
    relative = np.asarray(estimate)[:3, :3] @ np.asarray(reference)[:3, :3].T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def kabsch_points(source, target):
    """Proper rigid fit, source @ R.T + t = target."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    cov = (source - source_mean).T @ (target - target_mean)
    u, _, vt = np.linalg.svd(cov)
    rotation = vt.T @ u.T

    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T

    translation = target_mean - rotation @ source_mean
    return rotation, translation


def _triangle_altitude(triangles):
    """Smallest altitude of (...,3,3) triangles."""
    a = triangles[..., 1, :] - triangles[..., 0, :]
    b = triangles[..., 2, :] - triangles[..., 0, :]
    twice_area = np.linalg.norm(np.cross(a, b), axis=-1)
    side_ab = np.linalg.norm(a, axis=-1)
    side_ac = np.linalg.norm(b, axis=-1)
    side_bc = np.linalg.norm(triangles[..., 2, :] - triangles[..., 1, :], axis=-1)
    return twice_area / np.maximum(np.maximum.reduce((side_ab, side_ac, side_bc)), 1e-9)


def _source_spread(source):
    if len(source) < 3:
        return 0.0
    singular = np.linalg.svd(source - source.mean(axis=0), compute_uv=False)
    return float(singular[1] / np.sqrt(len(source)))


def rigid_ransac(source_mm, target_world_mm, *, seed=42,
                 iterations=2500, inlier_threshold_mm=10.0,
                 min_inliers=6, min_triangle_altitude_mm=5.0,
                 min_source_spread_mm=5.0):
    """Fast, standalone 3-point rigid RANSAC suitable for initial experiments.

    Uses unique CT point matches selected upstream. Failed registrations return
    an explicit reason, never a default/identity pose.
    """
    source = np.asarray(source_mm, dtype=np.float64)
    target = np.asarray(target_world_mm, dtype=np.float64)
    count = len(source)

    def failure(reason):
        return {"success": False, "reason": reason, "inliers": 0,
                "pose": None, "inlier_rmse_mm": None}

    if count < min_inliers:
        return failure("fewer than six candidate matches")

    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Source and target must both be [N,3].")

    rng = np.random.default_rng(seed)
    best_count = 0
    best_rmse = np.inf
    best_r = None
    best_t = None

    # A vectorized hypothesis loop can use excessive CPU memory; work in batches.
    for _ in range(0, iterations, 128):
        chunk = min(128, iterations - _)
        proposals = np.array([rng.choice(count, size=3, replace=False)
                              for _ in range(chunk)], dtype=np.int64)
        valid = (_triangle_altitude(source[proposals]) >= min_triangle_altitude_mm)
        valid &= (_triangle_altitude(target[proposals]) >= min_triangle_altitude_mm)

        for triple in proposals[valid]:
            rotation, translation = kabsch_points(source[triple], target[triple])
            residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
            inside = residual <= inlier_threshold_mm
            number = int(inside.sum())

            if number < min_inliers or number < best_count:
                continue

            rmse = float(np.sqrt(np.mean(residual[inside] ** 2)))
            if number > best_count or rmse < best_rmse:
                best_count = number
                best_rmse = rmse
                best_r = rotation
                best_t = translation

    if best_r is None:
        return failure("no RANSAC hypothesis reached six inliers")

    # Refit twice on all consensus inliers.
    for _ in range(2):
        residual = np.linalg.norm(source @ best_r.T + best_t - target, axis=1)
        inside = residual <= inlier_threshold_mm

        if int(inside.sum()) < min_inliers:
            return failure("insufficient inliers after refinement")

        best_r, best_t = kabsch_points(source[inside], target[inside])

    residual = np.linalg.norm(source @ best_r.T + best_t - target, axis=1)
    inside = residual <= inlier_threshold_mm
    n_inliers = int(inside.sum())

    if n_inliers < min_inliers:
        return failure("insufficient inliers after refinement")

    if _source_spread(source[inside]) < min_source_spread_mm:
        return failure("inliers nearly collinear")

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = best_r
    pose[:3, 3] = best_t

    return {"success": True, "reason": "", "inliers": n_inliers,
            "pose": pose, "inlier_rmse_mm": float(np.sqrt(np.mean(residual[inside] ** 2)))}


def summarize_numeric(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"n": 0, "median": None, "mean": None, "p90": None}
    return {"n": len(values), "median": float(np.median(values)),
            "mean": float(np.mean(values)), "p90": float(np.percentile(values, 90))}


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compute_patch_matching_metrics(log_assignment, projected_voxels, valid_ct,
                                   ct_shape_kji, spacing_ijk_mm, stride=8):
    """Basic positive-match localization accuracy under reference geometry."""
    from .markova_spatial_loss import ct_descriptor_centres_ijk

    n = int(valid_ct.shape[1])
    n_ct = int(np.prod(ct_shape_kji))

    real_log, best_ct = log_assignment[:, :n, :n_ct].max(dim=-1)
    sink_log = log_assignment[:, :n, n_ct]
    predicts_real = real_log > sink_log
    positive_detection = (float(predicts_real[valid_ct].float().mean().detach().cpu())
                          if bool(valid_ct.any()) else None)
    negative_sink_accuracy = (float((~predicts_real[~valid_ct]).float().mean().detach().cpu())
                              if bool((~valid_ct).any()) else None)

    if not bool(valid_ct.any()):
        return {"matched": 0, "median_mm": None, "within_10mm": None,
                "positive_detection_rate": positive_detection,
                "patch_sink_accuracy": negative_sink_accuracy}

    centres = ct_descriptor_centres_ijk(
        ct_shape_kji, stride=stride, device=log_assignment.device,
        dtype=projected_voxels.dtype,
    )
    predicted = centres[best_ct]
    distances = torch.linalg.vector_norm(
        (predicted - projected_voxels) * spacing_ijk_mm[:, None, :], dim=-1
    )[valid_ct]

    return {"matched": int(distances.numel()),
            "median_mm": float(distances.median().detach().cpu()),
            "within_10mm": float((distances <= 10.0).float().mean().detach().cpu()),
            "positive_detection_rate": positive_detection,
            "patch_sink_accuracy": negative_sink_accuracy}


def train_batch(batch, us_encoder, ct_encoder, matcher, criterion, device,
                optimizer=None, scaler=None, use_amp=False):
    """Compute one complete end-to-end local Markova-style training step."""
    inputs = batch["inputs"]
    targets = batch["targets"]
    meta = batch["metadata"]

    us = inputs["us"].to(device, non_blocking=True)
    ct = inputs["ct"].to(device, non_blocking=True)
    valid_us = targets["valid_us_cells"].reshape(-1).to(device)
    valid_patch = targets["valid_correspondences"].reshape(-1).to(device)
    ct_voxels = targets["ct_patch_voxels_ijk"].reshape(-1, 3).to(device)
    spacing = meta["ct_spacing_ijk_mm"].reshape(1, 3).to(device, dtype=torch.float32)

    if us.shape[0] != 1:
        raise ValueError("Initial baseline uses batch_size=1.")

    if not bool(valid_us.any()):
        raise ValueError("Sample has no valid US descriptor locations.")

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
        us_features = us_encoder(us)
        ct_features = ct_encoder(ct)
        us_valid_features = us_features.flatten(2).transpose(1, 2)[:, valid_us, :]
        log_a = matcher(us_valid_features, ct_features)
        ct_targets = ct_voxels[valid_us][None]
        ct_valid = valid_patch[valid_us][None]
        loss = criterion(log_a, ct_targets, ct_valid, tuple(ct_features.shape[-3:]),
                         ct_spacing_ijk_mm=spacing)

    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("Training loss became NaN/Inf.")

    if optimizer is not None:
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(us_encoder.parameters()) + list(ct_encoder.parameters()) +
                list(matcher.parameters()), max_norm=1.0,
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(us_encoder.parameters()) + list(ct_encoder.parameters()) +
                list(matcher.parameters()), max_norm=1.0,
            )
            optimizer.step()

    with torch.no_grad():
        metrics = compute_patch_matching_metrics(
            log_a.detach(), ct_targets.detach(), ct_valid.detach(),
            tuple(ct_features.shape[-3:]), spacing.detach(),
        )

    return {"loss": float(loss.detach().cpu()), **metrics,
            "valid_us": int(valid_us.sum()),
            "sink_cells": int((~valid_patch[valid_us]).sum())}
