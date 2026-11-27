"""Spatially softened descriptor matching supervision inspired by Markova et al.

Paper: Markova et al. (2022), Sec. 2.2, Eqs. (3)-(4)
https://arxiv.org/pdf/2205.03439

IMPORTANT DISTINCTION FROM THE PAPER:
The paper states an exponential spatial weight w(i,j)=exp(-beta*||j-m(i)||)
for real descriptor cells, and w=1 'otherwise' (sink row/column).
The sink interpretation is ambiguous for incomplete training CT patches.
This implementation uses explicit PATCH-LOCAL sink targets:
  - A US cell with a valid corresponding position inside this CT patch:
    exponentially softened weights over real CT descriptor cells.
  - A US cell without a corresponding position in this CT patch:
    weight 1 on the US-to-sink column, and zero on real CT cells.
  - The CT-to-sink row is not directly supervised (weight 0).
This is a documented adaptation, NOT a verbatim implementation of Eq. (4).

Two distance units are supported:
  'grid': Euclidean distance in CT descriptor-grid cell units, closest to Eq. (4).
  'mm': Euclidean physical distance in mm, recommended when native CT voxel
        spacing is anisotropic. Beta is then in inverse millimetres.

The loss uses the log dual-softmax output of MarkovaDualSoftmaxMatcher.
Reference geometry and masks are supplied as SUPERVISION ONLY.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def ct_descriptor_centres_ijk(
    shape_kji: tuple[int, int, int],
    stride: int = 8,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return flattened CT descriptor centre locations in patch voxel (i,j,k).

    Matches tensor flattening [K,J,I], with i advancing fastest. With stride 8,
    a descriptor at index (k=0,j=0,i=0) represents voxel (3.5,3.5,3.5).
    """
    if stride < 1 or len(shape_kji) != 3 or any(int(n) <= 0 for n in shape_kji):
        raise ValueError("Expected positive stride and positive (K,J,I) grid shape.")

    k, j, i = (
        torch.arange(n, device=device, dtype=dtype)
        for n in shape_kji
    )
    kk, jj, ii = torch.meshgrid(k, j, i, indexing="ij")
    centres = torch.stack((ii, jj, kk), dim=-1)
    return centres.reshape(-1, 3) * stride + (stride - 1) / 2


def patch_spatial_target_weights(
    ct_target_voxels_ijk: torch.Tensor,
    valid_correspondences: torch.Tensor,
    ct_shape_kji: tuple[int, int, int],
    *,
    stride: int = 8,
    beta: float = 0.25,
    distance_unit: str = "mm",
    ct_spacing_ijk_mm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [B,N_US+1,N_CT+1] patch-local supervision weights.

    ct_target_voxels_ijk: [B,H_US,W_US,3] or [B,N_US,3] native patch voxels.
    valid_correspondences: [B,H_US,W_US] or [B,N_US], bool.
    ct_shape_kji: output descriptor grid dimensions, e.g. (12,12,12).

    For valid US cells, target strength decays as exp(-beta * spatial distance).
    For invalid US cells, only the unmatched CT column gets weight one.
    The extra CT sink row is left unsupervised.
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite.")

    if distance_unit not in {"mm", "grid"}:
        raise ValueError("distance_unit must be 'mm' or 'grid'.")

    if ct_target_voxels_ijk.ndim not in (3, 4) or ct_target_voxels_ijk.shape[-1] != 3:
        raise ValueError("Targets must be [B,N,3] or [B,H,W,3].")

    targets = ct_target_voxels_ijk.reshape(ct_target_voxels_ijk.shape[0], -1, 3)
    valid = valid_correspondences.reshape(valid_correspondences.shape[0], -1)

    if valid.shape != targets.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Valid mask must be boolean and align with US targets.")

    if not targets.is_floating_point() or not torch.isfinite(targets).all():
        raise ValueError("Projected CT target coordinates must be finite floats.")

    batch, n_us, _ = targets.shape
    centres = ct_descriptor_centres_ijk(
        ct_shape_kji,
        stride=stride,
        device=targets.device,
        dtype=targets.dtype,
    )
    n_ct = centres.shape[0]

    if distance_unit == "mm":
        if ct_spacing_ijk_mm is None:
            raise ValueError("ct_spacing_ijk_mm is required for distance_unit='mm'.")

        spacing = torch.as_tensor(
            ct_spacing_ijk_mm,
            dtype=targets.dtype,
            device=targets.device,
        )
        if spacing.shape == (3,):
            spacing = spacing.unsqueeze(0).expand(batch, -1)

        if spacing.shape != (batch, 3) or not torch.isfinite(spacing).all() or not (spacing > 0).all():
            raise ValueError("CT spacing must be positive finite [3] or [B,3].")

        differences = (targets[:, :, None, :] - centres[None, None, :, :])
        differences = differences * spacing[:, None, None, :]
    else:
        differences = (targets[:, :, None, :] - centres[None, None, :, :]) / stride

    distances = torch.linalg.vector_norm(differences, dim=-1)
    real_weights = torch.exp(-float(beta) * distances)
    real_weights = real_weights * valid.unsqueeze(-1)

    # Last column is the unmatched-CT sink. The last CT sink ROW is
    # deliberately not given target weights; see module docstring.
    weights = torch.zeros(
        (batch, n_us + 1, n_ct + 1),
        dtype=targets.dtype,
        device=targets.device,
    )
    weights[:, :n_us, :n_ct] = real_weights
    weights[:, :n_us, n_ct] = (~valid).to(targets.dtype)
    return weights


class MarkovaSpatialCorrespondenceLoss(nn.Module):
    """Patch-local, spatially softened negative log-likelihood of assignments.

    Notes:
      * Requires the DENSE log dual-softmax matrix, not top-k inference results.
      * Does not input reference poses to either encoder at inference.
      * Not an exact replication of the paper's Eq. (4) sink convention.
      * Beta must be tuned on training/validation patients; 0.25/mm is only
        a provisional example, not an author-reported hyperparameter.
    """

    def __init__(
        self,
        *,
        stride: int = 8,
        beta: float = 0.25,
        distance_unit: str = "mm",
    ) -> None:
        super().__init__()
        self.stride = stride
        self.beta = beta
        self.distance_unit = distance_unit

    def forward(
        self,
        log_assignments: torch.Tensor,
        ct_target_voxels_ijk: torch.Tensor,
        valid_correspondences: torch.Tensor,
        ct_shape_kji: tuple[int, int, int],
        *,
        ct_spacing_ijk_mm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if log_assignments.ndim != 3 or not log_assignments.is_floating_point():
            raise ValueError("log_assignments must be [B,N_US+1,N_CT+1] float.")

        if not torch.isfinite(log_assignments).all():
            raise ValueError("Log assignments must be finite.")

        n_us = ct_target_voxels_ijk[0].numel() // 3
        n_ct = math.prod(ct_shape_kji)
        expected = (ct_target_voxels_ijk.shape[0], n_us + 1, n_ct + 1)

        if tuple(log_assignments.shape) != expected:
            raise ValueError(f"Assignment shape {tuple(log_assignments.shape)} != {expected}.")

        if log_assignments.device != ct_target_voxels_ijk.device:
            raise ValueError("Assignments and targets must be on the same device.")

        # Targets are geometry metadata. Do not propagate gradients into them.
        with torch.no_grad():
            weights = patch_spatial_target_weights(
                ct_target_voxels_ijk.detach().to(dtype=log_assignments.dtype),
                valid_correspondences.detach(),
                ct_shape_kji,
                stride=self.stride,
                beta=self.beta,
                distance_unit=self.distance_unit,
                ct_spacing_ijk_mm=ct_spacing_ijk_mm,
            )

        normalizer = weights.sum()
        if not bool((normalizer > 0).item()):
            raise ValueError("No supervised weights found.")

        return -torch.sum(weights * log_assignments) / normalizer


def multi_patch_spatial_target_weights(
    ct_target_volume_voxels_ijk: torch.Tensor,
    valid_correspondences: torch.Tensor,
    ct_descriptor_centres_volume_ijk: torch.Tensor,
    *,
    beta: float = 0.25,
    ct_spacing_ijk_mm: torch.Tensor,
) -> torch.Tensor:
    """Physical-mm supervision for CT descriptors assembled across patches.

    All CT centres and US reference targets use *full CT voxel indices* (i,j,k).
    Thus patch starts, including overlap, are accounted for before computing
    spatial distances. The unmatched sink is supervised only for US cells with
    no corresponding point in either selected patch.
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    target = ct_target_volume_voxels_ijk
    centres = ct_descriptor_centres_volume_ijk
    valid = valid_correspondences
    if target.ndim != 3 or target.shape[-1] != 3:
        raise ValueError("Target shape must be [B,N_US,3].")
    if centres.ndim != 2 or centres.shape[-1] != 3:
        raise ValueError("CT centres shape must be [N_CT,3].")
    if valid.shape != target.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Valid mask must be boolean [B,N_US].")
    batch, n_us, _ = target.shape
    n_ct = centres.shape[0]
    if n_ct == 0:
        raise ValueError("At least one CT descriptor must be provided.")
    spacing = torch.as_tensor(ct_spacing_ijk_mm, dtype=target.dtype, device=target.device)
    if spacing.shape == (3,):
        spacing = spacing[None, :].expand(batch, -1)
    if spacing.shape != (batch, 3) or not torch.isfinite(spacing).all() or not (spacing > 0).all():
        raise ValueError("Spacing must be finite positive [B,3].")
    if not torch.isfinite(target).all() or not torch.isfinite(centres).all():
        raise ValueError("Targets and centres must contain finite values.")

    distances = torch.linalg.vector_norm(
        (target[:, :, None, :] - centres[None, None, :, :])
        * spacing[:, None, None, :], dim=-1,
    )
    real_weights = torch.exp(-beta * distances) * valid[:, :, None]
    weights = target.new_zeros((batch, n_us + 1, n_ct + 1))
    weights[:, :n_us, :n_ct] = real_weights
    weights[:, :n_us, n_ct] = (~valid).to(dtype=weights.dtype)
    return weights


def multi_patch_spatial_loss(
    log_assignments: torch.Tensor,
    ct_target_volume_voxels_ijk: torch.Tensor,
    valid_correspondences: torch.Tensor,
    ct_descriptor_centres_volume_ijk: torch.Tensor,
    *,
    beta: float = 0.25,
    ct_spacing_ijk_mm: torch.Tensor,
) -> torch.Tensor:
    """Differentiable dual-softmax NLL on the union of the real CT patches."""
    batch, n_us, _ = ct_target_volume_voxels_ijk.shape
    n_ct = ct_descriptor_centres_volume_ijk.shape[0]
    if tuple(log_assignments.shape) != (batch, n_us + 1, n_ct + 1):
        raise ValueError("Multi-patch assignment matrix shape does not match targets.")
    if log_assignments.device != ct_target_volume_voxels_ijk.device:
        raise ValueError("Assignments and targets must share a device.")
    with torch.no_grad():
        weights = multi_patch_spatial_target_weights(
            ct_target_volume_voxels_ijk.detach().to(dtype=log_assignments.dtype),
            valid_correspondences.detach(),
            ct_descriptor_centres_volume_ijk.detach().to(dtype=log_assignments.dtype),
            beta=beta,
            ct_spacing_ijk_mm=ct_spacing_ijk_mm,
        )
    normalizer = weights.sum()
    if not bool((normalizer > 0).item()):
        raise ValueError("No multi-patch supervised weights.")
    return -(weights * log_assignments).sum() / normalizer
