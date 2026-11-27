"""Patch-local Markova supervision helpers and geometry-only diagnostics.

Training inputs remain US and CT intensities. Reference positions and masks are
used only for supervised training and audits. No anatomy is matched here.

The helper accepts one US frame per call because different frames may have
varying numbers of retained descriptor locations.
"""

from __future__ import annotations

import numpy as np
import torch


def partition_us_masks(
    valid_us_cells: torch.Tensor,
    valid_correspondences: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Separate matched, patch-local-unmatched and ignored US descriptor cells."""

    if valid_us_cells.shape != valid_correspondences.shape:
        raise ValueError("US and correspondence masks must have identical shapes.")

    if valid_us_cells.dtype != torch.bool or valid_correspondences.dtype != torch.bool:
        raise TypeError("Both masks must be boolean tensors.")

    if valid_us_cells.device != valid_correspondences.device:
        raise ValueError("Both masks must be on the same device.")

    if torch.any(valid_correspondences & ~valid_us_cells).item():
        raise ValueError("A CT correspondence cannot be valid for an invalid US cell.")

    return {
        "matched": valid_correspondences,
        "patch_local_unmatched": valid_us_cells & ~valid_correspondences,
        "ignored": ~valid_us_cells,
    }


def prepare_patch_supervision(
    us_descriptors: torch.Tensor,
    ct_target_voxels_ijk: torch.Tensor,
    valid_us_cells: torch.Tensor,
    valid_correspondences: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Remove invalid US rows *before* dual-softmax matching (batch size 1).

    Args:
        us_descriptors: [1,D,H,W] or [1,N,D].
        ct_target_voxels_ijk: [H,W,3], [1,H,W,3] or [1,N,3].
        valid_us_cells: [H,W], [1,H,W], or [N] boolean.
        valid_correspondences: same cell layout as valid_us_cells.

    Returns:
        us_descriptors: [1,N_valid,D]
        ct_target_voxels_ijk: [1,N_valid,3]
        valid_correspondences: [1,N_valid]
        retained_flat_indices: [N_valid], in original US row-major order.

    A US cell outside the *selected CT patch* is still kept if the US acquisition
    includes it. Only source-volume-invalid US cells are removed.
    """

    if us_descriptors.ndim == 4:
        if us_descriptors.shape[0] != 1:
            raise ValueError("Expected exactly one US frame per call.")

        us_flat = us_descriptors.flatten(start_dim=2).transpose(1, 2)

    elif us_descriptors.ndim == 3 and us_descriptors.shape[0] == 1:
        us_flat = us_descriptors

    else:
        raise ValueError("US descriptors must be [1,D,H,W] or [1,N,D].")

    if ct_target_voxels_ijk.shape[-1] != 3:
        raise ValueError("Projected CT targets must end in an (i,j,k) axis.")

    if ct_target_voxels_ijk.ndim not in (2, 3, 4):
        raise ValueError("CT targets must be [H,W,3], [1,H,W,3] or [1,N,3].")

    n_us = us_flat.shape[1]
    target_flat = ct_target_voxels_ijk.reshape(-1, 3)
    valid_us = valid_us_cells.reshape(-1)
    valid_ct = valid_correspondences.reshape(-1)

    if (target_flat.shape[0] != n_us or valid_us.numel() != n_us or valid_ct.numel() != n_us):
        raise ValueError("US features, projected targets and masks have different cell counts.")

    if any(t.device != us_descriptors.device for t in (ct_target_voxels_ijk, valid_us_cells, valid_correspondences)):
        raise ValueError("Move US descriptors, CT targets and masks to one device before filtering.")

    partition_us_masks(valid_us, valid_ct)
    retained = torch.nonzero(valid_us, as_tuple=False).flatten()

    if retained.numel() == 0:
        raise ValueError("No US descriptor locations are inside the acquired US volume.")

    return {
        "us_descriptors": us_flat.index_select(1, retained),
        "ct_target_voxels_ijk": target_flat.index_select(0, retained).unsqueeze(0),
        "valid_correspondences": valid_ct.index_select(0, retained).unsqueeze(0),
        "retained_flat_indices": retained,
    }


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def audit_patch_geometry(
    item: dict,
    *,
    ct_shape_ijk: tuple[int, int, int],
    patch_shape_ijk: tuple[int, int, int],
    candidate_patch_starts_ijk: np.ndarray,
) -> dict:
    """Compare the selected patch with other available patches, geometrically.

    Only existing reference-projected descriptor centres and CT grid metadata
    are used. CT intensity values, kidney masks and learned descriptors are not
    used. Coverage is NOT a measure of registration accuracy.

    CT coordinates are native (i,j,k); the CT input tensor is (k,j,i).
    All counts are at the US descriptor-cell level, not pixels or anatomy.
    """

    targets = item["targets"]
    metadata = item["metadata"]
    valid_us = _as_numpy(targets["valid_us_cells"]).reshape(-1).astype(bool)
    matched = _as_numpy(targets["valid_correspondences"]).reshape(-1).astype(bool)
    local_points = _as_numpy(targets["ct_patch_voxels_ijk"]).reshape(-1, 3)
    selected_start = _as_numpy(metadata["ct_patch_start_ijk"]).reshape(3)

    ct_shape = np.asarray(ct_shape_ijk, dtype=np.float64)
    patch_shape = np.asarray(patch_shape_ijk, dtype=np.float64)
    starts = np.asarray(candidate_patch_starts_ijk, dtype=np.float64)

    if starts.ndim != 2 or starts.shape[1] != 3 or len(starts) == 0:
        raise ValueError("Candidate starts must be a nonempty [number_of_patches,3] array.")

    if ct_shape.shape != (3,) or patch_shape.shape != (3,) or np.any(ct_shape <= 0) or np.any(patch_shape <= 0):
        raise ValueError("CT and patch shapes must contain three positive dimensions.")

    if np.any(starts < 0) or np.any(starts + patch_shape > ct_shape):
        raise ValueError("A candidate patch extends outside the CT volume.")

    if not np.any(np.all(starts == selected_start, axis=1)):
        raise ValueError("Selected patch is absent from the candidate CT grid.")

    if not (len(valid_us) == len(matched) == len(local_points)):
        raise ValueError("Projected positions and masks have inconsistent lengths.")

    if np.any(matched & ~valid_us):
        raise ValueError("A valid correspondence cannot lie outside the US acquisition.")

    if not np.isfinite(local_points).all():
        raise ValueError("Projected CT coordinates contain nonfinite values.")

    # Patch-local CT coordinates plus the patch start give original CT voxels.
    world_grid_points = local_points.astype(np.float64) + selected_start[None, :]
    in_full_ct = np.all(
        (world_grid_points >= 0) & (world_grid_points <= ct_shape - 1),
        axis=1,
    )
    matchable_in_ct = valid_us & in_full_ct

    if np.any(matched & ~in_full_ct):
        raise ValueError("The dataset claims valid CT matches outside the full CT extent.")

    # [number of US cells, number of CT candidate patches]. No CT patch is loaded.
    covered_by_each = np.all(
        (world_grid_points[:, None, :] >= starts[None, :, :])
        & (world_grid_points[:, None, :] <= starts[None, :, :] + patch_shape - 1),
        axis=2,
    )
    covered_by_each &= matchable_in_ct[:, None]

    # Check the selected-patch geometry independently. Near integer boundary
    # coordinates, casting the reference targets to float32 may change a
    # comparison by a few ulps. Report mismatches instead of hiding them.
    selected_index = int(np.flatnonzero(np.all(starts == selected_start, axis=1))[0])
    selected_membership_mismatches = int(np.count_nonzero(
        covered_by_each[:, selected_index] != matched
    ))

    # Greedily select up to three candidate patches to maximize the union of
    # covered US cells. This is diagnostic, not a proven optimal set-cover solver.
    selected_candidate_indices = []
    covered_union = np.zeros(len(valid_us), dtype=bool)
    coverage_counts = []

    for _ in range(3):
        available = np.ones(len(starts), dtype=bool)
        available[selected_candidate_indices] = False

        incremental = np.count_nonzero(
            covered_by_each & ~covered_union[:, None], axis=0
        )
        incremental[~available] = -1
        best = int(np.argmax(incremental))

        if incremental[best] <= 0:
            coverage_counts.append(int(covered_union.sum()))
            continue

        selected_candidate_indices.append(best)
        covered_union |= covered_by_each[:, best]
        coverage_counts.append(int(covered_union.sum()))

    in_ct_count = int(matchable_in_ct.sum())
    current_count = int(matched.sum())
    one_count, two_count, three_count = coverage_counts

    return {
        "sample_path": metadata["sample_path"],
        "patient_id": metadata["patient_id"],
        "kidney_id": metadata["kidney_id"],
        "category": metadata["category"],
        "ct_candidate_patches": int(len(starts)),
        "selected_patch_membership_mismatches": selected_membership_mismatches,
        "all_us_cells": int(len(valid_us)),
        "valid_us_cells": int(valid_us.sum()),
        "ignored_us_cells": int((~valid_us).sum()),
        "selected_patch_matched_cells": current_count,
        "patch_local_sink_cells": int((valid_us & ~matched).sum()),
        "in_full_ct_cells": in_ct_count,
        "out_of_full_ct_cells": int((valid_us & ~in_full_ct).sum()),
        "in_ct_but_outside_selected_patch_cells": int((matchable_in_ct & ~matched).sum()),
        "best_one_patch_cells": one_count,
        "greedy_two_patch_cells": two_count,
        "greedy_three_patch_cells": three_count,
        "selected_fraction_of_in_ct": current_count / in_ct_count if in_ct_count else float("nan"),
        "best_one_fraction_of_in_ct": one_count / in_ct_count if in_ct_count else float("nan"),
        "greedy_two_fraction_of_in_ct": two_count / in_ct_count if in_ct_count else float("nan"),
        "greedy_three_fraction_of_in_ct": three_count / in_ct_count if in_ct_count else float("nan"),
        "best_first_patch_start_ijk": (
            tuple(int(x) for x in starts[selected_candidate_indices[0]])
            if selected_candidate_indices else None
        ),
        "selected_patch_start_ijk": tuple(int(x) for x in selected_start),
    }
