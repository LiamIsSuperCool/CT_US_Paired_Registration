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
                optimizer=None, scaler=None, use_amp=False, max_us_cells=256,
                max_negative_ct_cells=256, contrastive_weight=0.2,
                contrastive_temperature=0.1, negative_exclusion_mm=25.0,
                positive_radius_mm=10.0, hard_negative_fraction=0.75,
                pose_weight=0.0, pose_count=4, pose_translation_mm=20.0,
                pose_rotation_deg=20.0, pose_max_anchors=64):
    """Compute one complete end-to-end local Markova-style training step."""
    if batch["inputs"]["ct"].ndim == 6:
        return train_batch_multi_patch(
            batch, us_encoder, ct_encoder, matcher, criterion, device,
            optimizer=optimizer, scaler=scaler, use_amp=use_amp,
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


def unique_ct_centres(centres_ijk: torch.Tensor):
    """Indices of the first copy of each physical descriptor centre.

    Overlapping patches can represent the same CT location twice. Retaining
    only the first avoids teaching dual-softmax that duplicates are different
    anatomical locations. Inputs are detached geometry, not network features.
    """
    if centres_ijk.ndim != 2 or centres_ijk.shape[-1] != 3:
        raise ValueError("CT centres must have shape [N,3].")
    _, unique_indices = np.unique(
        centres_ijk.detach().cpu().numpy(), axis=0, return_index=True,
    )
    unique_indices.sort()
    keep = torch.as_tensor(unique_indices, device=centres_ijk.device, dtype=torch.long)
    return keep


def train_batch_multi_patch(
    batch, us_encoder, ct_encoder, matcher, criterion, device,
    optimizer=None, scaler=None, use_amp=False, max_us_cells=256,
    max_negative_ct_cells=256, contrastive_weight=0.2,
    contrastive_temperature=0.1, negative_exclusion_mm=25.0,
    positive_radius_mm=10.0, hard_negative_fraction=0.75,
    pose_weight=0.0, pose_count=4, pose_translation_mm=20.0,
    pose_rotation_deg=20.0, pose_max_anchors=64,
):
    """Supervise US->CT assignments against two CT patches simultaneously.

    One US encoding is compared to the *union* of deduplicated CT descriptors.
    CT centres and supervision targets are in full-volume CT voxel indices.
    Up to max_us_cells are sampled to respect the dense matcher memory guard.
    All reference geometry remains outside the model inputs.
    """
    from torch.utils.checkpoint import checkpoint
    from .markova_spatial_loss import (
        ct_descriptor_centres_ijk, multi_patch_spatial_loss,
    )

    if max_us_cells < 1 or max_negative_ct_cells < 1:
        raise ValueError("Descriptor sampling limits must be positive integers")
    inputs, targets, meta = batch["inputs"], batch["targets"], batch["metadata"]
    us = inputs["us"].to(device, non_blocking=True)
    ct = inputs["ct"].to(device, non_blocking=True)
    if ct.ndim != 6 or us.shape[0] != 1 or ct.shape[0] != 1 or ct.shape[1] != 2:
        raise ValueError("Two-patch training requires US [1,1,H,W] and CT [1,2,1,K,J,I].")

    valid_us = targets["valid_us_cells"].reshape(-1).to(device)
    valid_match = targets["valid_correspondences"].reshape(-1).to(device)
    full_targets = targets["ct_volume_voxels_ijk"].reshape(-1, 3).to(device)
    starts = meta["ct_patch_starts_ijk"].reshape(2, 3).to(device=device, dtype=torch.float32)
    spacing = meta["ct_spacing_ijk_mm"].reshape(1, 3).to(device=device, dtype=torch.float32)
    if not bool(valid_us.any()):
        raise ValueError("No valid US cells to supervise.")
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    use_hard_negative_candidates = "ct_negative_candidates" in inputs
    use_global_negatives = "ct_negative" in inputs or use_hard_negative_candidates
    if "ct_negative" in inputs and use_hard_negative_candidates:
        raise ValueError("Specify one negative input format, not both")
    if use_global_negatives and (contrastive_weight < 0 or not np.isfinite(contrastive_weight)):
        raise ValueError("contrastive_weight must be nonnegative and finite")

    with torch.autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
        us_features = us_encoder(us)
        flattened_us = us_features.flatten(2).transpose(1, 2)
        valid_positions = torch.where(valid_us)[0]
        sample_path = meta["sample_path"]
        sample_path = sample_path[0] if isinstance(sample_path, (tuple, list)) else sample_path
        seed = int.from_bytes(
            hashlib.sha256(str(sample_path).encode("utf-8")).digest()[:8], "big"
        ) % (2**63)
        if valid_positions.numel() > max_us_cells:
            # Fixed deterministic subset during validation, random during training.
            if optimizer is None:
                generator = torch.Generator(device="cpu").manual_seed(seed)
                permutation = torch.randperm(len(valid_positions), generator=generator)
            else:
                permutation = torch.randperm(len(valid_positions))
            positions = valid_positions[permutation[:max_us_cells].to(device)]
        else:
            positions = valid_positions

        us_selected = flattened_us[:, positions, :]
        ct_feature_groups, ct_centres = [], []
        for patch_idx in range(2):
            ct_patch = ct[:, patch_idx]
            # Non-reentrant checkpointing trades compute for lower activation memory.
            if optimizer is not None:
                ct_features = checkpoint(ct_encoder, ct_patch, use_reentrant=False)
            else:
                ct_features = ct_encoder(ct_patch)
            ct_feature_groups.append(ct_features.flatten(2).transpose(1, 2))
            local_centres = ct_descriptor_centres_ijk(
                tuple(ct_features.shape[-3:]),
                stride=int(getattr(ct_encoder, "output_stride", 8)),
                device=device, dtype=torch.float32,
            )
            ct_centres.append(local_centres + starts[patch_idx][None, :])

        positive_centres = torch.cat(ct_centres, dim=0)
        keep = unique_ct_centres(positive_centres)
        positive_centres = positive_centres[keep]
        positive_features = torch.cat(ct_feature_groups, dim=1)[:, keep, :]

        if use_global_negatives:
            from .markova_contrastive_loss import global_ct_negative_contrastive_loss

            hard_negative_score = None
            hard_negative_best_score = None
            hard_negative_selected = None
            if use_hard_negative_candidates:
                from .markova_hard_negative_mining import (
                    choose_hard_or_random, score_ct_candidate_crops,
                )
                candidate_crops = inputs["ct_negative_candidates"].to(device, non_blocking=True)
                candidate_starts = meta["ct_negative_candidate_starts_ijk"]
                if (candidate_crops.ndim != 6 or candidate_crops.shape[0] != 1 or
                        candidate_starts.shape != (1, candidate_crops.shape[1], 3)):
                    raise ValueError("Invalid negative candidate tensor or start geometry")
                # Rank using valid positive-supervision US anchors, not ignored
                # pixels. Geometry is used ONLY to label / filter training.
                mining_anchors = valid_match[positions]
                if not bool(mining_anchors.any()):
                    raise ValueError("No positive US anchors for hard-negative selection")
                anchor_features = us_selected[:, mining_anchors, :].detach()
                if anchor_features.shape[1] > 64:
                    anchor_features = anchor_features[:, :64]
                hardness = score_ct_candidate_crops(
                    ct_encoder, candidate_crops, anchor_features,
                )
                selected_idx, used_hard = choose_hard_or_random(
                    hardness, hard_negative_fraction, training=(optimizer is not None),
                )
                neg_patch = candidate_crops[:, selected_idx]
                negative_start = candidate_starts[:, selected_idx]
                hard_negative_score = float(hardness[selected_idx].detach().cpu())
                hard_negative_best_score = float(hardness.max().detach().cpu())
                hard_negative_selected = int(used_hard)
            else:
                neg_patch = inputs["ct_negative"].to(device, non_blocking=True)
                negative_start = meta["ct_negative_start_ijk"]
            if neg_patch.ndim != 5 or neg_patch.shape[0] != 1:
                raise ValueError("Negative crop must have shape [1,1,K,J,I]")
            if optimizer is not None:
                neg_out = checkpoint(ct_encoder, neg_patch, use_reentrant=False)
            else:
                neg_out = ct_encoder(neg_patch)
            neg_features = neg_out.flatten(2).transpose(1, 2)
            neg_centres = ct_descriptor_centres_ijk(
                tuple(neg_out.shape[-3:]),
                stride=int(getattr(ct_encoder, "output_stride", 8)),
                device=device, dtype=torch.float32,
            ) + negative_start.reshape(1, 3).to(device=device, dtype=torch.float32)
            # Fixed validation sampling; stochastic training sampling.
            if neg_features.shape[1] > max_negative_ct_cells:
                if optimizer is None:
                    generator = torch.Generator(device="cpu").manual_seed(seed)
                    selection = torch.randperm(neg_features.shape[1], generator=generator)
                else:
                    selection = torch.randperm(neg_features.shape[1])
                selection = selection[:max_negative_ct_cells].to(device)
                neg_features = neg_features[:, selection]
                neg_centres = neg_centres[selection]
            # A negative crop may geometrically overlap a positive patch.
            # Remove exact duplicate physical descriptor centres across both
            # sets, retaining the positive copy to avoid duplicate candidates.
            together = torch.cat((positive_centres, neg_centres), dim=0)
            unique = unique_ct_centres(together)
            keep_neg = unique[unique >= len(positive_centres)] - len(positive_centres)
            if keep_neg.numel() == 0:
                raise ValueError("Negative crop has no distinct CT descriptor centres")
            neg_features = neg_features[:, keep_neg]
            neg_centres = neg_centres[keep_neg]
            full_features = torch.cat((positive_features, neg_features), dim=1)
            full_centres = torch.cat((positive_centres, neg_centres), dim=0)
        else:
            full_features = positive_features
            full_centres = positive_centres

        max_supported_us = matcher.max_dense_pairs // (full_features.shape[1] + 1) - 1
        if max_supported_us < 1:
            raise ValueError("Too many CT descriptors for the dense training matcher.")
        if us_selected.shape[1] > max_supported_us:
            positions = positions[:max_supported_us]
            us_selected = flattened_us[:, positions, :]

        log_a = matcher(us_selected, full_features)
        ct_targets = full_targets[positions][None]
        ct_valid = valid_match[positions][None]
        if criterion.distance_unit != "mm":
            raise ValueError("Multi-patch training currently requires distance_unit='mm'.")
        spatial_loss = multi_patch_spatial_loss(
            log_a, ct_targets, ct_valid, full_centres,
            beta=criterion.beta, ct_spacing_ijk_mm=spacing,
        )
        loss = spatial_loss
        contrastive_loss = None
        contrastive_anchors = 0
        if use_global_negatives:
            # Use ALL valid projected US positions to verify global negatives,
            # even though the matcher samples only up to max_us_cells.
            all_reference_targets = full_targets[valid_us]
            all_reference_mask = torch.ones((1, len(all_reference_targets)), dtype=torch.bool, device=device)
            from .markova_contrastive_loss import global_ct_negative_contrastive_loss
            # Also check every valid reference target against this crop, not
            # only the chosen anchor descriptors.
            with torch.no_grad():
                global_dists = torch.cdist(
                    all_reference_targets[None].float() * spacing[:, None, :],
                    neg_centres[None].float() * spacing[:, None, :],
                )
                if bool((global_dists < negative_exclusion_mm - 1e-4).any()):
                    raise ValueError("Global negative crop too close to a valid US reference target")
            contrastive_loss, contrastive_anchors = global_ct_negative_contrastive_loss(
                us_selected, positive_features, neg_features,
                ct_targets, positive_centres, neg_centres, ct_valid, spacing,
                positive_radius_mm=positive_radius_mm,
                negative_exclusion_mm=negative_exclusion_mm,
                temperature=contrastive_temperature,
            )
            loss = spatial_loss + contrastive_weight * contrastive_loss

        pose_loss = None
        pose_metrics = {"pose_comparisons": None, "pose_positive_score": None,
                        "pose_negative_score": None, "pose_correct_fraction": None}
        if pose_weight > 0:
            from .markova_pose_ranking import make_candidate_poses, pose_ranking_loss
            if "reference_frame_to_ct_world" not in targets:
                raise ValueError("Pose training needs reference_frame_to_ct_world as a training label")
            if "ct_affine" not in meta or "us_cell_centres_uv" not in targets:
                raise ValueError("Pose training requires CT affine and US cell-centre geometry")
            # Training draws new pose perturbations each step. Validation uses
            # a per-sample fixed seed, independent of random training order.
            pose_generator = None
            if optimizer is None:
                pose_generator = torch.Generator(device="cpu").manual_seed(seed)
            candidates = make_candidate_poses(
                targets["reference_frame_to_ct_world"].reshape(4, 4),
                count=pose_count, translation_mm=pose_translation_mm,
                rotation_deg=pose_rotation_deg, generator=pose_generator,
            )
            uv = targets["us_cell_centres_uv"].reshape(-1, 2).to(device)
            pose_loss, pose_metrics = pose_ranking_loss(
                us_selected, full_features, uv[positions], full_centres,
                ct_valid.reshape(-1), ct_targets.reshape(-1, 3),
                targets["reference_frame_to_ct_world"].reshape(4, 4),
                meta["ct_affine"].reshape(4, 4), spacing,
                image_shape_hw=tuple(us.shape[-2:]),
                pixel_spacing_mm=float(torch.as_tensor(meta["us_pixel_spacing_mm"]).reshape(-1)[0]),
                candidate_poses=candidates,
                max_anchors=pose_max_anchors,
            )
            loss = loss + pose_weight * pose_loss

    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("Multi-patch training loss became NaN/Inf.")

    if optimizer is not None:
        parameters = (list(us_encoder.parameters()) + list(ct_encoder.parameters())
                      + list(matcher.parameters()))
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            optimizer.step()

    with torch.no_grad():
        n_ct = full_centres.shape[0]
        real_log, best_ct = log_a[:, :-1, :n_ct].max(dim=-1)
        sink_log = log_a[:, :-1, n_ct]
        predicts_real = real_log > sink_log
        positives = ct_valid
        negatives = ~ct_valid
        predicted_centres = full_centres[best_ct]
        errors = torch.linalg.vector_norm(
            (predicted_centres - ct_targets) * spacing[:, None, :], dim=-1
        )
        positive_errors = errors[positives]
        positive_rate = (float(predicts_real[positives].float().mean().cpu())
                         if bool(positives.any()) else None)
        sink_accuracy = (float((~predicts_real[negatives]).float().mean().cpu())
                         if bool(negatives.any()) else None)

    return {
        "loss": float(loss.detach().cpu()),
        "spatial_loss": float(spatial_loss.detach().cpu()),
        "contrastive_loss": float(contrastive_loss.detach().cpu()) if contrastive_loss is not None else None,
        "contrastive_anchors": contrastive_anchors,
        "pose_loss": float(pose_loss.detach().cpu()) if pose_loss is not None else None,
        **pose_metrics,
        "hard_negative_score": hard_negative_score if use_hard_negative_candidates else None,
        "hard_negative_best_score": hard_negative_best_score if use_hard_negative_candidates else None,
        "hard_negative_selected": hard_negative_selected if use_hard_negative_candidates else None,
        "matched": int(positive_errors.numel()),
        "median_mm": float(positive_errors.median().cpu()) if positive_errors.numel() else None,
        "within_10mm": float((positive_errors <= 10).float().mean().cpu()) if positive_errors.numel() else None,
        "positive_detection_rate": positive_rate,
        "patch_sink_accuracy": sink_accuracy,
        "valid_us": int(valid_us.sum()),
        "sink_cells": int((~valid_match & valid_us).sum()),
    }
