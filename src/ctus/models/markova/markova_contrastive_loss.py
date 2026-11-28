"""Positive-vs-global-negative contrastive loss for CT/US descriptors.

Uses reference pose only to assign *training* labels. Encoders receive only
US and CT intensity data. Negative CT descriptors are sampled from a crop
certified distant from every valid reference-projected ultrasound cell.
"""

import torch
import torch.nn.functional as F


def global_ct_negative_contrastive_loss(
    us_descriptors, positive_ct_descriptors, negative_ct_descriptors,
    reference_ct_voxels_ijk, positive_ct_centres_ijk,
    negative_ct_centres_ijk, valid_positive,
    ct_spacing_ijk_mm, *, positive_radius_mm=10.0,
    negative_exclusion_mm=25.0, temperature=0.1,
):
    """One-positive, multiple-negative InfoNCE with physically guarded labels.

    All coordinates use full CT voxel (i,j,k) space. Descriptor shapes:
      US [1,N,C], positive CT [1,M,C], negative CT [1,Q,C]
      reference [1,N,3], pos_centres [M,3], neg_centres [Q,3]
      valid_positive [1,N]. Only an anchor whose nearest positive CT cell
      lies <=positive_radius_mm away contributes to the loss.

    Return (loss, n_anchors). The real negative CT crop must be at least
    negative_exclusion_mm away from ALL valid US reference locations; this
    function additionally checks all passed anchor targets.
    """
    if (us_descriptors.ndim != 3 or positive_ct_descriptors.ndim != 3 or
            negative_ct_descriptors.ndim != 3 or
            us_descriptors.shape[0] != 1 or positive_ct_descriptors.shape[0] != 1 or
            negative_ct_descriptors.shape[0] != 1):
        raise ValueError("Contrastive descriptors must have batch size one and shape [1,N,C]")
    if (us_descriptors.shape[-1] != positive_ct_descriptors.shape[-1] or
            us_descriptors.shape[-1] != negative_ct_descriptors.shape[-1] or
            positive_ct_descriptors.shape[1] == 0 or negative_ct_descriptors.shape[1] == 0):
        raise ValueError("Descriptor channel counts must match and CT sets cannot be empty")
    if (reference_ct_voxels_ijk.shape != (1, us_descriptors.shape[1], 3) or
            valid_positive.shape != reference_ct_voxels_ijk.shape[:2] or
            positive_ct_centres_ijk.shape != (positive_ct_descriptors.shape[1], 3) or
            negative_ct_centres_ijk.shape != (negative_ct_descriptors.shape[1], 3)):
        raise ValueError("Invalid contrastive reference/CT coordinate shapes")
    if valid_positive.dtype != torch.bool:
        raise ValueError("valid_positive must be boolean")
    if not (0 < temperature <= 1 and positive_radius_mm > 0 and
            negative_exclusion_mm > positive_radius_mm):
        raise ValueError("Temperature/radii must be valid, with negative margin > positive radius")
    spacing = torch.as_tensor(ct_spacing_ijk_mm, device=us_descriptors.device, dtype=torch.float32).reshape(-1)
    if spacing.numel() != 3 or not torch.isfinite(spacing).all() or not (spacing > 0).all():
        raise ValueError("Spacing must be positive finite [3]")

    with torch.no_grad():
        targets = reference_ct_voxels_ijk[0].float().detach()
        pos_centres = positive_ct_centres_ijk.float().detach()
        neg_centres = negative_ct_centres_ijk.float().detach()
        positive_dists = torch.cdist(targets * spacing, pos_centres * spacing)
        closest_mm, pos_idx = positive_dists.min(dim=1)
        anchor_mask = valid_positive[0] & (closest_mm <= positive_radius_mm)
        n_anchors = int(anchor_mask.sum().item())
        if n_anchors == 0:
            raise ValueError("No correctly localized positive anchors within positive_radius_mm")
        # Every selected negative location must be distant from all *valid*
        # reference US positions (including US cells not sampled this step).
        neg_distances = torch.cdist(targets[valid_positive[0]] * spacing, neg_centres * spacing)
        if bool((neg_distances < negative_exclusion_mm - 1e-4).any()):
            raise ValueError("Negative CT crop includes an ambiguous near-positive descriptor")

    us = F.normalize(us_descriptors[0, anchor_mask].float(), dim=-1)
    pos = F.normalize(positive_ct_descriptors[0, pos_idx[anchor_mask]].float(), dim=-1)
    neg = F.normalize(negative_ct_descriptors[0].float(), dim=-1)
    positive_logits = (us * pos).sum(dim=-1, keepdim=True) / temperature
    negative_logits = (us @ neg.T) / temperature
    logits = torch.cat((positive_logits, negative_logits), dim=-1)
    labels = torch.zeros(n_anchors, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels), n_anchors
