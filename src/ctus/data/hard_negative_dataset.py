"""Organ-agnostic, physically safe candidates for online hard-negative mining.

The positive CT patches and supervision are identical to Experiment 3.
Candidate negative CT crops are drawn from a grid across the same patient's
whole native CT, with a physical exclusion distance from *every* projected
valid ultrasound descriptor. The model selects one crop inside the training
step; the dataset never uses organ identity or introduces reflections.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from ..preprocessing.ct_preprocessing import extract_ct_patch, generate_ct_patch_grid
from .global_negative_dataset import FullVolumeNegativeRegistrationDataset
from .paired_dataset import MultiPatchRegistrationDataset


class HardNegativeRegistrationDataset(FullVolumeNegativeRegistrationDataset):
    """Return ``K`` safely distant CT crops, not one preselected crop.

    With batch_size=1, ``inputs['ct_negative_candidates']`` has shape
    [1,K,1,D,H,W], and ``metadata['ct_negative_candidate_starts_ijk']`` is
    [1,K,3]. Selection by feature similarity belongs to the training step.
    """

    def __init__(self, *args, candidate_count=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_count = int(candidate_count)
        if not 2 <= self.candidate_count <= 8:
            raise ValueError("candidate_count must be between 2 and 8")

    @staticmethod
    def _choose_candidate_set(candidates, sample_path, count, random_negatives, mode):
        if len(candidates) < count:
            raise ValueError(
                f"Only {len(candidates)} physically safe CT crops; "
                f"need {count}. Reduce --hard-negative-candidates or crop size."
            )
        if random_negatives:
            # A train worker is seeded by the DataLoader. This state advances
            # as training samples are encountered, giving new crops each epoch.
            rng = np.random
        else:
            digest = hashlib.sha256(str(sample_path).encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))

        chosen = []
        if mode == "mixed":
            # Geometrically close (but safe) negatives plus globally random
            # negatives; neither group is linked to an organ label.
            near_count = count // 2
            ranked = np.argsort([c[1] for c in candidates])
            near_pool = ranked[:min(len(ranked), max(8, count * 4))]
            chosen.extend(int(i) for i in rng.choice(near_pool, size=near_count, replace=False))

        available = np.asarray([i for i in range(len(candidates)) if i not in chosen])
        remaining = count - len(chosen)
        chosen.extend(int(i) for i in rng.choice(available, size=remaining, replace=False))
        return [candidates[i] for i in chosen]

    def __getitem__(self, index):
        # Skip Exp. 3's single negative crop without changing its behaviour.
        item = MultiPatchRegistrationDataset.__getitem__(self, index)
        record = self.records[int(index)]
        reference = self._reference_for(record, self._sample_path(record))
        ct_image, _ = self._ct_for(record, reference)
        patient_id = record["patient_id"]
        if patient_id not in self._negative_grid_cache:
            self._negative_grid_cache[patient_id] = generate_ct_patch_grid(
                ct_image, patch_shape=self.negative_patch_shape, overlap_fraction=0.25,
            )
        grid = self._negative_grid_cache[patient_id]

        affine = np.asarray(item["metadata"]["ct_affine"], dtype=np.float64)
        axes = affine[:3, :3]
        lengths = np.linalg.norm(axes, axis=0)
        if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
            raise ValueError("Invalid CT affine")
        basis = axes / lengths
        if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-3):
            raise ValueError("Hard negatives require orthogonal CT voxel axes")

        valid_points = item["targets"]["ct_volume_voxels_ijk"].numpy()
        valid_us = item["targets"]["valid_us_cells"].numpy()
        spacing = item["metadata"]["ct_spacing_ijk_mm"].numpy()
        eligible = self._eligible_negative_patches(
            valid_points, valid_us, grid, spacing, self.exclusion_margin_mm,
        )
        selected = self._choose_candidate_set(
            eligible, item["metadata"]["sample_path"], self.candidate_count,
            self.random_negatives, self.negative_sampling,
        )

        crops, starts, distances = [], [], []
        for patch, closest_mm in selected:
            patch_data = extract_ct_patch(
                ct_image, start_voxel=patch["start_voxel"],
                patch_shape=grid["patch_shape"], normalize=True,
                intensity_scale=self.ct_intensity_scale,
            )
            array = np.ascontiguousarray(
                np.asarray(patch_data["image"], dtype=np.float32).transpose(2, 1, 0)
            )
            crops.append(torch.from_numpy(array).unsqueeze(0))
            starts.append(patch["start_voxel"])
            distances.append(closest_mm)

        item["inputs"]["ct_negative_candidates"] = torch.stack(crops, dim=0)
        item["metadata"]["ct_negative_candidate_starts_ijk"] = torch.tensor(
            np.asarray(starts), dtype=torch.int64,
        )
        item["metadata"]["ct_negative_candidate_closest_mm"] = torch.tensor(
            distances, dtype=torch.float32,
        )
        return item
