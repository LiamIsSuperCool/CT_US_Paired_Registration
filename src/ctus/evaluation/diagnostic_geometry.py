"""Pure, organ-agnostic geometry diagnostics for US/CT descriptor retrieval.

Reference positions are used for evaluation ONLY, never for blind inference.
"""
from __future__ import annotations

import numpy as np


def apply_affine(affine, points):
    affine = np.asarray(affine, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if affine.shape != (4, 4) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected a 4x4 affine and Nx3 points")
    return points @ affine[:3, :3].T + affine[:3, 3]


def retrieval_diagnostics(
    source_mm,
    candidate_world,  # [N, topk, 3] ordered from highest score to lowest
    reference_pose,
    nearest_grid_dist_mm,
    inside_us,
    *,
    reachable_mm=10.0,
    error_thresholds_mm=(10.0, 20.0),
    ranks=(1, 5, 10),
):
    """Return hit counts on eligible US cells, not calibrated probabilities.

    Eligibility requires the US cell to sample the source 3D-US volume AND the
    reference-projected point to have a sufficiently close valid CT descriptor.
    The kidney segmentation mask is not required.
    """
    source_mm = np.asarray(source_mm, dtype=np.float64)
    candidate_world = np.asarray(candidate_world, dtype=np.float64)
    nearest_grid_dist_mm = np.asarray(nearest_grid_dist_mm, dtype=np.float64)
    inside_us = np.asarray(inside_us, dtype=bool)
    n = len(source_mm)
    if (source_mm.shape != (n, 3) or candidate_world.ndim != 3
        or candidate_world.shape[0] != n or candidate_world.shape[2] != 3
        or nearest_grid_dist_mm.shape != (n,) or inside_us.shape != (n,)):
        raise ValueError("Incorrect diagnostic input shapes")
    if not (np.isfinite(source_mm).all() and np.isfinite(candidate_world).all()
            and np.isfinite(nearest_grid_dist_mm).all()):
        raise ValueError("Diagnostic points and distances must be finite")
    if candidate_world.shape[1] < max(ranks):
        raise ValueError("Not enough retrieved CT ranks for requested recall")
    if not reachable_mm > 0:
        raise ValueError("reachable_mm must be positive")

    ref_world = apply_affine(reference_pose, source_mm)
    errors = np.linalg.norm(candidate_world - ref_world[:, None, :], axis=2)
    eligible = inside_us & (nearest_grid_dist_mm <= reachable_mm)
    n_eligible = int(eligible.sum())
    result = {
        "n_us_cells": int(n),
        "n_inside_us_volume": int(inside_us.sum()),
        "n_reachable_ct_grid": int((nearest_grid_dist_mm <= reachable_mm).sum()),
        "n_eligible": n_eligible,
        "median_oracle_grid_distance_mm": (
            float(np.median(nearest_grid_dist_mm[eligible])) if n_eligible else None
        ),
        "median_top1_error_mm": float(np.median(errors[eligible, 0])) if n_eligible else None,
        "median_top10_best_error_mm": float(np.median(errors[eligible, :10].min(axis=1))) if n_eligible else None,
    }
    for threshold in error_thresholds_mm:
        suffix = f"{threshold:g}mm"
        for rank in ranks:
            hits = np.any(errors[:, :rank] <= threshold, axis=1) & eligible
            count = int(hits.sum())
            result[f"hits_top{rank}_{suffix}"] = count
            result[f"recall_top{rank}_{suffix}"] = (count / n_eligible if n_eligible else None)
    return result


def oracle_pose_diagnostics(
    source_mm, snapped_world, nearest_dist_mm, inside_us,
    reference_pose, rigid_ransac, rotation_error_degrees,
    *, reachable_mm=10.0, max_points=128, iterations=250, seed=42,
):
    """Test the real CT descriptor grid and RANSAC using reference-derived pairs.

    The CT targets are nearest valid CT *grid* points, not exact continuous
    locations. This tests quantization and pose recovery independently of ML.
    The resulting oracle pose must never be used as a model prediction.
    """
    source = np.asarray(source_mm, dtype=np.float64)
    target = np.asarray(snapped_world, dtype=np.float64)
    distances = np.asarray(nearest_dist_mm, dtype=np.float64)
    eligible = np.asarray(inside_us, dtype=bool) & (distances <= reachable_mm)
    selected = np.flatnonzero(eligible)
    if len(selected) < 6:
        return {"oracle_success": False, "oracle_failure_reason": "fewer than 6 eligible reference pairs",
                "oracle_rotation_error_deg": None, "oracle_center_error_mm": None, "oracle_inliers": 0}

    # Spread samples across the US descriptor lattice, avoiding unnecessary
    # repeated CT targets from CT-grid quantization.
    selected = selected[np.linspace(0, len(selected)-1, min(len(selected), max_points), dtype=int)]
    _, unique_index = np.unique(np.round(target[selected], decimals=6), axis=0, return_index=True)
    selected = selected[np.sort(unique_index)]
    if len(selected) < 6:
        return {"oracle_success": False, "oracle_failure_reason": "fewer than 6 unique CT grid targets",
                "oracle_rotation_error_deg": None, "oracle_center_error_mm": None, "oracle_inliers": 0}
    fit = rigid_ransac(source[selected], target[selected], seed=seed, iterations=iterations)
    if not fit["success"]:
        return {"oracle_success": False, "oracle_failure_reason": fit["reason"],
                "oracle_rotation_error_deg": None, "oracle_center_error_mm": None,
                "oracle_inliers": int(fit["inliers"])}
    pose = fit["pose"]
    return {
        "oracle_success": True,
        "oracle_failure_reason": "",
        "oracle_rotation_error_deg": float(rotation_error_degrees(pose, reference_pose)),
        "oracle_center_error_mm": float(np.linalg.norm(pose[:3, 3] - reference_pose[:3, 3])),
        "oracle_inliers": int(fit["inliers"]),
    }
