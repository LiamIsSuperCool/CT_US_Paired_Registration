"""Organ-agnostic multiple-candidate 2D-to-3D rigid RANSAC.

Each ultrasound descriptor contributes up to K CT candidates, but at most
one candidate per US location and one US location per CT descriptor may be
counted as an inlier. No organ labels, masks, or reference pose are read.

Candidate triples are screened using rigid distance invariance before fitting.
The final consensus is refined with Kabsch. This is an inference-only method.
"""
from __future__ import annotations

import numpy as np

from ctus.models.markova.markova_run_utils import kabsch_points


def _altitude(triangle):
    a, b, c = triangle
    area2 = np.linalg.norm(np.cross(b - a, c - a))
    return float(area2 / max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b), 1e-12))


def _assign_consensus(source, ct_candidates, ct_ids, rotation, translation, threshold):
    """Nearest geometric candidate per US, followed by unique-CT assignment."""
    transformed = source @ rotation.T + translation
    residuals = np.linalg.norm(ct_candidates - transformed[:, None, :], axis=-1)
    best_ranks = residuals.argmin(axis=1)
    residual = residuals[np.arange(len(source)), best_ranks]
    # A candidate can appear under multiple US locations. Count it only once.
    order = np.argsort(residual, kind="stable")
    inliers = np.zeros(len(source), dtype=bool)
    used_ct = set()
    for u in order:
        if residual[u] > threshold:
            break
        ct_index = int(ct_ids[u, best_ranks[u]])
        if ct_index in used_ct:
            continue
        inliers[u] = True
        used_ct.add(ct_index)
    return inliers, best_ranks, residual


def _valid_candidate_triples(source_triple, candidates_triple, tolerance, min_altitude):
    """Enumerate geometry-compatible triples, including non-top1 ranks."""
    a, b, c = candidates_triple
    reference_lengths = [
        np.linalg.norm(source_triple[0] - source_triple[1]),
        np.linalg.norm(source_triple[0] - source_triple[2]),
        np.linalg.norm(source_triple[1] - source_triple[2]),
    ]
    d_ab = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    d_ac = np.linalg.norm(a[:, None, :] - c[None, :, :], axis=-1)
    d_bc = np.linalg.norm(b[:, None, :] - c[None, :, :], axis=-1)
    feasible = (
        (np.abs(d_ab - reference_lengths[0]) <= tolerance)[:, :, None]
        & (np.abs(d_ac - reference_lengths[1]) <= tolerance)[:, None, :]
        & (np.abs(d_bc - reference_lengths[2]) <= tolerance)[None, :, :]
    )
    ranks = np.column_stack(np.where(feasible))
    if not len(ranks):
        return ranks
    # Vectorized altitude avoids expensive Python loops when candidate points
    # lie in a dense anatomical region and many triples pass distance checks.
    p0 = a[ranks[:, 0]]
    p1 = b[ranks[:, 1]]
    p2 = c[ranks[:, 2]]
    twice_areas = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    largest_edge = np.maximum.reduce((
        np.linalg.norm(p1 - p0, axis=1),
        np.linalg.norm(p2 - p0, axis=1),
        np.linalg.norm(p2 - p1, axis=1),
    ))
    keep = twice_areas / np.maximum(largest_edge, 1e-12) >= min_altitude
    return ranks[keep]


def grouped_topk_ransac(
    source_mm, ct_candidates_world_mm, ct_candidate_ids, log_scores,
    *, seed=42, iterations=600, inlier_threshold_mm=10.0,
    triangle_tolerance_mm=20.0, max_hypotheses_per_triple=3,
    min_inliers=6, min_triangle_altitude_mm=5.0, min_source_spread_mm=5.0,
):
    """Return a rigid US-to-CT pose from top-k hypotheses.

    ``iterations`` counts sampled *US triples*; each is evaluated against
    geometrically feasible CT candidate triples. RANSAC consensus counts
    distinct US and CT descriptor indices, preventing duplicate CT matches
    from inflating the score. Scores are not treated as calibrated probabilities.
    """
    source = np.asarray(source_mm, dtype=np.float64)
    candidates = np.asarray(ct_candidates_world_mm, dtype=np.float64)
    ids = np.asarray(ct_candidate_ids, dtype=np.int64)
    scores = np.asarray(log_scores, dtype=np.float64)

    if source.ndim != 2 or source.shape[1] != 3 or candidates.ndim != 3 or candidates.shape[2] != 3:
        raise ValueError("Expected source [N,3] and CT candidates [N,K,3].")
    n, k = candidates.shape[:2]
    if ids.shape != (n, k) or scores.shape != (n, k) or len(source) != n:
        raise ValueError("Candidate positions, CT indices, scores and source must agree.")
    if not (np.isfinite(source).all() and np.isfinite(candidates).all() and np.isfinite(scores).all()):
        raise ValueError("Non-finite input to top-k RANSAC.")
    if iterations < 1 or max_hypotheses_per_triple < 1 or inlier_threshold_mm <= 0 or triangle_tolerance_mm < 0:
        raise ValueError("Invalid geometric matching configuration.")
    if n < min_inliers or k < 1:
        return {"success": False, "reason": "insufficient candidate correspondences", "pose": None,
                "inliers": 0, "inlier_rmse_mm": None, "candidate_ranks": None,
                "hypotheses_evaluated": 0}

    rng = np.random.default_rng(seed)
    best_pose = None
    best_inliers = 0
    best_rmse = float("inf")
    evaluated = 0
    rows = np.arange(n)

    for _ in range(iterations):
        selected = rng.choice(n, size=3, replace=False)
        src3 = source[selected]
        if _altitude(src3) < min_triangle_altitude_mm:
            continue
        candidates3 = candidates[selected]
        # Distance between points is preserved by a rigid transformation.
        triples = _valid_candidate_triples(
            src3, candidates3, triangle_tolerance_mm, min_triangle_altitude_mm,
        )
        if len(triples) == 0:
            continue
        # Ensure both high-scoring and randomly chosen feasible alternatives
        # are explored; relying only on top1 recreates the original failure.
        triple_scores = scores[selected[0], triples[:, 0]] + scores[selected[1], triples[:, 1]] + scores[selected[2], triples[:, 2]]
        top = int(np.argmax(triple_scores))
        take = [top]
        if max_hypotheses_per_triple > 1 and len(triples) > 1:
            remaining = np.delete(np.arange(len(triples)), top)
            extras = rng.choice(remaining, size=min(len(remaining), max_hypotheses_per_triple - 1), replace=False)
            take.extend(int(x) for x in np.atleast_1d(extras))
        for idx in take:
            ranks = triples[idx]
            tgt3 = candidates3[np.arange(3), ranks]
            if len(set(int(x) for x in ids[selected, ranks])) < 3:
                continue
            r, t = kabsch_points(src3, tgt3)
            evaluated += 1
            inliers, nearest_ranks, residual = _assign_consensus(
                source, candidates, ids, r, t, inlier_threshold_mm,
            )
            count = int(inliers.sum())
            if count < min_inliers:
                continue
            rmse = float(np.sqrt(np.mean(residual[inliers] ** 2)))
            if count > best_inliers or (count == best_inliers and rmse < best_rmse):
                best_pose = (r, t)
                best_inliers, best_rmse = count, rmse

    def fail(reason):
        return {"success": False, "reason": reason, "pose": None,
                "inliers": 0, "inlier_rmse_mm": None,
                "candidate_ranks": None, "hypotheses_evaluated": evaluated}

    if best_pose is None:
        return fail("no geometrically consistent top-k hypothesis with enough inliers")

    r, t = best_pose
    for _ in range(3):
        inliers, rank, residual = _assign_consensus(source, candidates, ids, r, t, inlier_threshold_mm)
        if int(inliers.sum()) < min_inliers:
            return fail("insufficient unique inliers during refinement")
        tgt = candidates[rows, rank]
        r, t = kabsch_points(source[inliers], tgt[inliers])

    inliers, ranks, residual = _assign_consensus(source, candidates, ids, r, t, inlier_threshold_mm)
    if int(inliers.sum()) < min_inliers:
        return fail("insufficient unique inliers after refinement")
    singular = np.linalg.svd(source[inliers] - source[inliers].mean(axis=0), compute_uv=False)
    if singular[1] / np.sqrt(int(inliers.sum())) < min_source_spread_mm:
        return fail("consensus US locations nearly collinear")

    pose = np.eye(4)
    pose[:3, :3] = r
    pose[:3, 3] = t
    return {"success": True, "reason": "", "pose": pose,
            "inliers": int(inliers.sum()),
            "inlier_rmse_mm": float(np.sqrt(np.mean(residual[inliers] ** 2))),
            "candidate_ranks": ranks, "inlier_mask": inliers,
            "hypotheses_evaluated": evaluated}
