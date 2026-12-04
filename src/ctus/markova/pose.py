"""
Rigid pose from 3D-3D matches with RANSAC (build step 3), and pose errors.

Points
------
`source` = US points in frame coordinates (mm; for one frame z = 0, for a sweep the coordinates of
the central frame), `target` = matched CT points (world mm). The pose maps source -> target.

RANSAC (settings fixed in advance, .ai_duo/20261125_100347 and 20261125_103034)
------
- hypotheses from 3 random matches; triangles with a smallest altitude < 5 mm in either point
  set are skipped (too thin to fix a rotation)
- up to 20,000 usable hypotheses, at most 200,000 draws
- inlier: transformed source within 10 mm of its target; each CT target (id) counts once
- the best hypothesis (most inliers, then smallest mean inlier residual) is refitted on its
  inliers and the inliers recomputed, twice
- success needs >= 6 inliers spread in 2D (second principal spread of the inlier source points
  >= 5 mm); otherwise the result is an explicit failure
"""

import numpy as np

INLIER_RADIUS_MM = 10.0
MIN_ALTITUDE_MM = 5.0
MAX_HYPOTHESES = 20_000
MAX_DRAWS = 200_000
MIN_INLIERS = 6
MIN_SPREAD_MM = 5.0


def kabsch(source, target):
    """
    Least-squares rigid fit(s). source, target: (..., N, 3). Returns rotation (..., 3, 3) and
    translation (..., 3) with target ~ rotation @ source + translation. No reflections.
    """
    source_mean = source.mean(axis=-2, keepdims=True)
    target_mean = target.mean(axis=-2, keepdims=True)
    covariance = np.swapaxes(source - source_mean, -1, -2) @ (target - target_mean)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(np.swapaxes(vt, -1, -2) @ np.swapaxes(u, -1, -2)))
    correction = np.zeros(covariance.shape)
    correction[..., 0, 0] = 1
    correction[..., 1, 1] = 1
    correction[..., 2, 2] = np.where(sign == 0, 1, sign)
    rotation = np.swapaxes(vt, -1, -2) @ correction @ np.swapaxes(u, -1, -2)
    translation = target_mean[..., 0, :] - (rotation @ source_mean[..., 0, :, None])[..., 0]
    return rotation, translation


def smallest_altitude(points):
    """Smallest altitude of triangles; points (..., 3, 3)."""
    sides = np.stack([points[..., 1, :] - points[..., 0, :], points[..., 2, :] - points[..., 1, :],
                      points[..., 0, :] - points[..., 2, :]], axis=-2)
    area2 = np.linalg.norm(np.cross(sides[..., 0, :], sides[..., 1, :]), axis=-1)       # twice the area
    longest = np.linalg.norm(sides, axis=-1).max(axis=-1)
    return area2 / np.maximum(longest, 1e-9)


def spread_2d(points):
    """Second principal standard deviation (mm) of a point set: ~0 when the points lie on a line."""
    if len(points) < 3:
        return 0.0
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return singular[1] / np.sqrt(len(points))


def _inliers(rotation, translation, source, target):
    residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
    return residual < INLIER_RADIUS_MM, residual


def _unique_count(inlier_mask, target_ids):
    return len(np.unique(target_ids[inlier_mask]))


def ransac_pose(source, target, rng, target_ids=None):
    """
    Returns a dict: success (bool), rotation, translation, inliers (bool mask), reason (on failure),
    hypotheses (usable hypotheses tried).
    """
    source = np.asarray(source, float)
    target = np.asarray(target, float)
    count = len(source)
    if target_ids is None:
        target_ids = np.arange(count)
    failure = lambda reason, tried=0: {"success": False, "reason": reason, "hypotheses": tried,
                                       "rotation": None, "translation": None, "inliers": np.zeros(count, bool)}
    if count < MIN_INLIERS:
        return failure("fewer than 6 matches")

    # Usable hypotheses
    triples = []
    drawn = 0
    while sum(len(t) for t in triples) < MAX_HYPOTHESES and drawn < MAX_DRAWS:
        batch = min(20_000, MAX_DRAWS - drawn)
        drawn += batch
        candidates = _random_triples(count, batch, rng)
        usable = (smallest_altitude(source[candidates]) >= MIN_ALTITUDE_MM) & \
                 (smallest_altitude(target[candidates]) >= MIN_ALTITUDE_MM)
        triples.append(candidates[usable])
    triples = np.concatenate(triples)[:MAX_HYPOTHESES]
    if len(triples) == 0:
        return failure("no usable triangle (matches nearly collinear or coincident)")

    # Score every hypothesis (plain inlier counts), then the best few with unique CT targets
    best_counts, best_residuals = [], []
    rotations, translations = kabsch(source[triples], target[triples])
    for start in range(0, len(triples), 4000):
        r, t = rotations[start:start + 4000], translations[start:start + 4000]
        residual = np.linalg.norm(np.einsum("hij,nj->hni", r, source) + t[:, None, :] - target[None], axis=2)
        inside = residual < INLIER_RADIUS_MM
        best_counts.append(inside.sum(axis=1))
        best_residuals.append(np.where(inside, residual, 0).sum(axis=1) / np.maximum(inside.sum(axis=1), 1))
    counts, mean_residual = np.concatenate(best_counts), np.concatenate(best_residuals)
    shortlist = np.lexsort((mean_residual, -counts))[:50]
    scored = []
    for h in shortlist:
        inside, residual = _inliers(rotations[h], translations[h], source, target)
        scored.append((-_unique_count(inside, target_ids), residual[inside].mean() if inside.any() else np.inf, h))
    _, _, best = min(scored)

    # Refit on the inliers, twice
    rotation, translation = rotations[best], translations[best]
    for _ in range(2):
        inside, _ = _inliers(rotation, translation, source, target)
        if inside.sum() < 3:
            break
        rotation, translation = kabsch(source[inside], target[inside])
    inside, _ = _inliers(rotation, translation, source, target)

    if _unique_count(inside, target_ids) < MIN_INLIERS:
        return failure("fewer than 6 inliers", len(triples))
    if spread_2d(source[inside]) < MIN_SPREAD_MM:
        return failure("inliers nearly on a line", len(triples))
    return {"success": True, "reason": "", "hypotheses": len(triples), "rotation": rotation,
            "translation": translation, "inliers": inside}


def _random_triples(count, number, rng):
    """`number` triples of distinct indices in [0, count)."""
    first = rng.integers(0, count, number)
    second = (first + rng.integers(1, count, number)) % count
    third = rng.integers(0, count - 2, number)
    # map third onto the indices not equal to first or second
    low, high = np.minimum(first, second), np.maximum(first, second)
    third = third + (third >= low)
    third = third + (third >= high)
    return np.stack([first, second, third], axis=1)


def to_central_frame(points, frame_to_us, central_to_us):
    """
    Multi-frame variant (paper section 2.3): move points from one frame's coordinates (mm) into
    the coordinates of the central frame, using only the US tracking (frame -> US world), never the
    CT ground truth. Matches from all frames can then go into one RANSAC; the pose it finds maps
    the central frame to CT.
    """
    relative = np.linalg.inv(central_to_us) @ frame_to_us
    return np.asarray(points, float) @ relative[:3, :3].T + relative[:3, 3]


def as_matrix(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def pose_error(estimated, truth, point):
    """Rotation error (deg) and displacement (mm) at `point` (source coordinates) between two 4x4 poses."""
    relative = estimated[:3, :3] @ truth[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    point = np.asarray(point, float)
    moved = lambda m: m[:3, :3] @ point + m[:3, 3]
    return angle, float(np.linalg.norm(moved(estimated) - moved(truth)))


def success(rotation_deg, distance_mm, max_deg=10.0, max_mm=10.0):
    return rotation_deg < max_deg and distance_mm < max_mm


def paper_metrics(rotations_deg, displacements_mm):
    """
    The initial-pose rows of Markova Tables 1-2: rotation and translation error as mean +- std
    (median), the share with < 25 deg and < 25 mm, and the share with > 50 deg or > 50 mm.
    A failed RANSAC (NaN) counts as a > 50 / > 50 case and never as < 25 / < 25; mean, std and
    median are over the poses that exist (their number is reported). The paper reports no
    failures; our RANSAC can refuse, so this rule is ours.
    """
    rotation = np.asarray(rotations_deg, float)
    displacement = np.asarray(displacements_mm, float)
    found = ~np.isnan(rotation)
    total = len(rotation)
    good = found & (rotation < 25) & (displacement < 25)
    bad = ~found | (rotation > 50) | (displacement > 50)

    def spread(values):
        values = values[found]
        if not len(values):
            return "  -"
        return f"{values.mean():.1f} +- {values.std():.1f} ({np.median(values):.1f})"

    return {"cases": total, "poses_found": int(found.sum()),
            "rotation": spread(rotation), "translation": spread(displacement),
            "under_25": float(good.sum() / max(total, 1)), "over_50": float(bad.sum() / max(total, 1))}


def paper_metrics_line(rotations_deg, displacements_mm):
    """One readable line of paper_metrics."""
    m = paper_metrics(rotations_deg, displacements_mm)
    return (f"rot {m['rotation']} deg | trans {m['translation']} mm | <25&<25 {m['under_25']:.0%} | "
            f">50|>50 {m['over_50']:.0%} | poses {m['poses_found']}/{m['cases']}")
