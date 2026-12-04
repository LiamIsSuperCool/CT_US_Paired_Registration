"""Organ-agnostic, pose-level descriptor ranking for supervised training only.

A reference plane pose is contrasted with a few *rigidly perturbed* poses.
For each comparison, positive and negative poses are evaluated on the exact
same visible US descriptor cells; this prevents exploiting CT-patch coverage.

All landmarks, poses and CT affines are LABELS ONLY. Nothing from this module
is called by global CT inference. The rotation matrices are always proper
rotations (determinant +1), never reflections.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def make_candidate_poses(reference_pose: torch.Tensor, *,
                         translation_mm: float = 20.0,
                         rotation_deg: float = 20.0,
                         count: int = 4,
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Choose proper-rigid 6-DOF perturbations around the US plane centre.

    Translations are in the US plane's local XYZ frame and transformed into
    world coordinates. Rotation is applied in that same local frame.
    """
    ref = torch.as_tensor(reference_pose, dtype=torch.float64, device="cpu")
    if ref.shape != (4, 4) or not torch.isfinite(ref).all():
        raise ValueError("reference_pose must be a finite 4x4 matrix")
    if not torch.allclose(ref[3], torch.tensor([0., 0., 0., 1.], dtype=ref.dtype)):
        raise ValueError("Invalid last row of reference_pose")
    rotation = ref[:3, :3]
    if not torch.allclose(rotation.T @ rotation, torch.eye(3, dtype=rotation.dtype), atol=1e-3):
        raise ValueError("Reference pose rotation is not orthogonal")
    if not torch.isclose(torch.det(rotation), torch.tensor(1.0, dtype=rotation.dtype), atol=1e-3):
        raise ValueError("Reference pose is not a proper rigid rotation (reflection forbidden)")
    if not (math.isfinite(translation_mm) and translation_mm > 0 and
            math.isfinite(rotation_deg) and 0 < rotation_deg <= 90):
        raise ValueError("Pose perturbations must be finite and positive")
    if not 1 <= count <= 12:
        raise ValueError("count must be in 1..12")

    eye = torch.eye(3, dtype=torch.float64)
    base = []
    radians = math.radians(rotation_deg)
    for axis in range(3):
        for sign in (-1, 1):
            step = torch.zeros(3, dtype=torch.float64)
            step[axis] = sign * translation_mm
            base.append((eye, step))
    for axis in range(3):
        for sign in (-1, 1):
            theta = sign * radians
            c, s = math.cos(theta), math.sin(theta)
            if axis == 0:
                delta = torch.tensor([[1., 0., 0.], [0., c, -s], [0., s, c]], dtype=torch.float64)
            elif axis == 1:
                delta = torch.tensor([[c, 0., s], [0., 1., 0.], [-s, 0., c]], dtype=torch.float64)
            else:
                delta = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype=torch.float64)
            base.append((delta, torch.zeros(3, dtype=torch.float64)))

    permutation = torch.randperm(len(base), generator=generator)[:count]
    proposals = []
    for idx in permutation.tolist():
        delta_rot, delta_translation = base[idx]
        pose = ref.clone()
        pose[:3, :3] = rotation @ delta_rot
        pose[:3, 3] = ref[:3, 3] + rotation @ delta_translation
        proposals.append(pose)
    return torch.stack(proposals)


def descriptor_uv_to_metric(uv: torch.Tensor, image_shape_hw, pixel_spacing_mm: float) -> torch.Tensor:
    """Convert (u,v) pixel positions to centre-origin plane (x,y,0) in mm."""
    h, w = map(int, image_shape_hw)
    if h < 1 or w < 1 or not (math.isfinite(pixel_spacing_mm) and pixel_spacing_mm > 0):
        raise ValueError("Invalid ultrasound image dimensions or spacing")
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv must be [N,2]")
    x = (uv[:, 0] - (w - 1) / 2.0) * pixel_spacing_mm
    y = (uv[:, 1] - (h - 1) / 2.0) * pixel_spacing_mm
    return torch.stack((x, y, torch.zeros_like(x)), -1)


def pose_to_ct_voxels(source_mm: torch.Tensor, pose: torch.Tensor,
                      ct_affine: torch.Tensor) -> torch.Tensor:
    """Map local US-plane points through a world-mm pose into CT i,j,k indices."""
    if source_mm.ndim != 2 or source_mm.shape[-1] != 3:
        raise ValueError("source_mm must be [N,3]")
    if pose.shape != (4, 4) or ct_affine.shape != (4, 4):
        raise ValueError("Expected 4x4 pose and CT affine")
    world = source_mm @ pose[:3, :3].T + pose[:3, 3]
    inv_ct = torch.linalg.inv(ct_affine)
    return world @ inv_ct[:3, :3].T + inv_ct[:3, 3]


def pose_ranking_loss(
    us_descriptors: torch.Tensor, ct_descriptors: torch.Tensor,
    us_cell_uv: torch.Tensor, ct_centres_ijk: torch.Tensor,
    valid_correspondences: torch.Tensor, reference_targets_ijk: torch.Tensor,
    reference_frame_to_ct_world: torch.Tensor, ct_affine: torch.Tensor,
    ct_spacing_ijk_mm: torch.Tensor, *, image_shape_hw, pixel_spacing_mm: float,
    candidate_poses: torch.Tensor, max_anchors: int = 64,
    ct_radius_mm: float = 11.0, min_displacement_mm: float = 10.0,
    min_common_anchors: int = 8, margin: float = 0.05,
    temperature: float = 0.2, verify_reference: bool = True,
):
    """Rank the reference plane above incorrect rigid poses using whole-plane evidence.

    Each candidate uses only anchors for which both reference and negative
    projected points have nearby *encoded* CT descriptor centres. We never
    use CT coverage itself as a shortcut to a positive score. Candidate
    locations and nearest-neighbour selection are not differentiable; the
    resulting cosine scores *are* differentiable wrt both encoders.

    Returns (scalar loss, diagnostic dict). If no negative is comparable,
    returns a differentiable zero and a zero-valid-candidate diagnostic.
    """
    if (us_descriptors.ndim != 3 or ct_descriptors.ndim != 3 or
            us_descriptors.shape[0] != 1 or ct_descriptors.shape[0] != 1 or
            us_descriptors.shape[2] != ct_descriptors.shape[2]):
        raise ValueError("Expect US [1,N,C] and CT [1,M,C] with same channels")
    n, m = us_descriptors.shape[1], ct_descriptors.shape[1]
    if us_cell_uv.shape != (n, 2) or ct_centres_ijk.shape != (m, 3):
        raise ValueError("US positions or CT centres do not match descriptor counts")
    if valid_correspondences.shape != (n,) or reference_targets_ijk.shape != (n, 3):
        raise ValueError("Invalid reference target shapes")
    if candidate_poses.ndim != 3 or candidate_poses.shape[1:] != (4, 4):
        raise ValueError("candidate_poses must have shape [K,4,4]")
    if not (0 < temperature and 0 <= margin and ct_radius_mm > 0 and
            0 <= min_displacement_mm < float('inf') and
            max_anchors >= min_common_anchors >= 3):
        raise ValueError("Invalid pose-loss hyperparameters")

    device = us_descriptors.device
    dtype = torch.float64
    reference_pose = torch.as_tensor(reference_frame_to_ct_world, device=device, dtype=dtype)
    ct_affine = torch.as_tensor(ct_affine, device=device, dtype=dtype)
    ct_centres = ct_centres_ijk.detach().to(device=device, dtype=dtype)
    reference_targets = reference_targets_ijk.detach().to(device=device, dtype=dtype)
    spacing = ct_spacing_ijk_mm.detach().to(device=device, dtype=dtype).reshape(3)
    uv = us_cell_uv.detach().to(device=device, dtype=dtype)
    reference_valid = valid_correspondences.bool().detach().to(device=device)
    source = descriptor_uv_to_metric(uv, image_shape_hw, pixel_spacing_mm)

    with torch.no_grad():
        implied_targets = pose_to_ct_voxels(source, reference_pose, ct_affine)
        deviations = torch.linalg.vector_norm((implied_targets - reference_targets) * spacing, dim=-1)
        if verify_reference and bool(reference_valid.any()) and float(deviations[reference_valid].max()) > 1.5:
            raise ValueError("Reference pose and saved US-to-CT target geometry disagree (>1.5 mm)")

        # Deterministic anchor downsampling, spread throughout the original
        # 2D descriptor grid; avoid confidence-biased selection.
        eligible = torch.where(reference_valid)[0]
        if eligible.numel() > max_anchors:
            grid_positions = torch.linspace(0, eligible.numel() - 1, max_anchors, device=device).long()
            eligible = eligible[grid_positions]
        if eligible.numel() < min_common_anchors:
            raise ValueError("Too few geometrically valid US points for pose ranking")

        query_ref = reference_targets[eligible] * spacing
        physical_centres = ct_centres * spacing
        d_ref, nearest_ref = torch.cdist(query_ref[None], physical_centres[None]).squeeze(0).min(dim=1)
        proposals = []
        for pose in candidate_poses:
            pose = torch.as_tensor(pose, device=device, dtype=dtype)
            query_neg_ijk = pose_to_ct_voxels(source[eligible], pose, ct_affine)
            query_neg = query_neg_ijk * spacing
            d_neg, nearest_neg = torch.cdist(query_neg[None], physical_centres[None]).squeeze(0).min(dim=1)
            displacement = torch.linalg.vector_norm(query_neg - query_ref, dim=-1)
            common = ((d_ref <= ct_radius_mm) & (d_neg <= ct_radius_mm) &
                      (displacement >= min_displacement_mm) &
                      (nearest_ref != nearest_neg))
            if int(common.sum()) >= min_common_anchors:
                proposals.append((eligible[common], nearest_ref[common], nearest_neg[common]))

    us_norm = F.normalize(us_descriptors.float()[0], p=2, dim=-1)
    ct_norm = F.normalize(ct_descriptors.float()[0], p=2, dim=-1)
    losses, positive_scores, negative_scores = [], [], []
    for us_idx, ref_idx, negative_idx in proposals:
        us_vec = us_norm[us_idx]
        positive = (us_vec * ct_norm[ref_idx]).sum(dim=-1).mean()
        negative = (us_vec * ct_norm[negative_idx]).sum(dim=-1).mean()
        losses.append(F.softplus((margin + negative - positive) / temperature))
        positive_scores.append(positive.detach())
        negative_scores.append(negative.detach())

    if not losses:
        return us_descriptors.sum() * 0.0, {
            "pose_comparisons": 0, "pose_positive_score": None,
            "pose_negative_score": None, "pose_correct_fraction": None,
        }
    return torch.stack(losses).mean(), {
        "pose_comparisons": len(losses),
        "pose_positive_score": float(torch.stack(positive_scores).mean().cpu()),
        "pose_negative_score": float(torch.stack(negative_scores).mean().cpu()),
        "pose_correct_fraction": float((torch.stack(positive_scores) > torch.stack(negative_scores)).float().mean().cpu()),
    }
