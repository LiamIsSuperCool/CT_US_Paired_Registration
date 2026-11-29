"""Online, organ-independent selection of difficult CT negative crops.

The criterion is feature similarity between real US descriptors and
spatially excluded CT descriptors. Anatomical class, kidney side, and
landmarks are not passed to this ranking module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def negative_candidate_scores(us_anchor_features, candidate_ct_features):
    """Score hard negatives by the mean of the top quartile of US maxima.

    Parameters
    ----------
    us_anchor_features : Tensor [1,N,C]
        US descriptors for anchors with known positive CT correspondences.
    candidate_ct_features : Tensor [K,Q,C]
        Encoded candidate CT crops, flattened in CT descriptor order.

    Returns
    -------
    Tensor [K] : larger means more confusing for the current model.

    The score is detached; it is used to select candidates, not to train the
    selector. The subsequently re-encoded selected crop does receive gradients.
    """
    if (us_anchor_features.ndim != 3 or us_anchor_features.shape[0] != 1 or
            candidate_ct_features.ndim != 3 or
            candidate_ct_features.shape[2] != us_anchor_features.shape[2] or
            not us_anchor_features.shape[1] or
            not candidate_ct_features.shape[0] or not candidate_ct_features.shape[1]):
        raise ValueError("Expected nonempty US [1,N,C] and CT candidates [K,Q,C]")
    us = F.normalize(us_anchor_features.detach().float(), dim=-1)[0]
    ct = F.normalize(candidate_ct_features.detach().float(), dim=-1)
    # [K,N,Q]: only a few candidate crops, not a whole-volume dense matrix.
    similarity = torch.matmul(us.unsqueeze(0), ct.transpose(1, 2))
    hardest_for_each_us = similarity.max(dim=-1).values
    k = max(1, (us.shape[0] + 3) // 4)
    return hardest_for_each_us.topk(k, dim=1).values.mean(dim=1)


def choose_hard_or_random(scores, hard_fraction, training=True):
    """Pick the highest-scoring negative, or uniformly sample for diversity."""
    if scores.ndim != 1 or scores.numel() < 2 or not bool(torch.isfinite(scores).all()):
        raise ValueError("Need at least two finite candidate hardness scores")
    if not 0.0 <= hard_fraction <= 1.0:
        raise ValueError("hard_fraction must lie in [0,1]")
    use_hard = (not training) or (float(torch.rand(())) < hard_fraction)
    index = int(scores.argmax()) if use_hard else int(torch.randint(scores.numel(), (1,)))
    return index, bool(use_hard)


def score_ct_candidate_crops(ct_encoder, candidate_crops, us_anchor_features):
    """Encode CT candidates without gradients or BatchNorm running-stat updates.

    candidate_crops: [1,K,1,D,H,W]. The chosen crop is re-encoded with
    gradients in the main training step. No organ-specific spatial prior.
    """
    if candidate_crops.ndim != 6 or candidate_crops.shape[0] != 1:
        raise ValueError("CT candidate crops must be [1,K,1,D,H,W]")
    was_training = ct_encoder.training
    scores = []
    try:
        ct_encoder.eval()
        with torch.no_grad():
            for idx in range(candidate_crops.shape[1]):
                descriptors = ct_encoder(candidate_crops[:, idx])
                flattened = descriptors.flatten(2).transpose(1, 2)
                scores.append(negative_candidate_scores(
                    us_anchor_features, flattened,
                )[0])
    finally:
        ct_encoder.train(was_training)
    return torch.stack(scores)
