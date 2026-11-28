"""Training-only 2D-US / native-CT pairs with full-volume-sampled negative CT crops.

This extends the *unchanged* two-positive-patch dataset from Experiment 2.
A third, smaller CT crop is sampled from a grid spanning the patient's entire
real CT. Its physical bounding box must stay >= ``exclusion_margin_mm`` from
ALL reference-projected, valid US descriptor centres, not merely selected US
anchors. Reference landmarks are used ONLY to label training candidates.
Nothing is reflected, resampled, or changed in the saved US dataset.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from ..preprocessing.ct_preprocessing import extract_ct_patch, generate_ct_patch_grid
from .paired_dataset import MultiPatchRegistrationDataset


def point_to_patch_box_distances_mm(points_ijk, start_ijk, shape_ijk, spacing_ijk_mm):
    """Conservative axis-aligned patch-box distance in CT physical-axis mm.

    Points, start and shape are (i,j,k), inclusive last voxel index. This is
    exact for orthogonal CT affines (including rotated acquisitions), and an
    approximation for sheared CT grids. The dataset validates shear below.
    """
    points = np.asarray(points_ijk, dtype=np.float64).reshape(-1, 3)
    start = np.asarray(start_ijk, dtype=np.float64)
    shape = np.asarray(shape_ijk, dtype=np.float64)
    spacing = np.asarray(spacing_ijk_mm, dtype=np.float64)
    if points.shape[0] == 0 or points.shape[1] != 3 or np.any(shape < 1) or np.any(spacing <= 0):
        raise ValueError("Invalid CT points, patch shape, or spacing")
    stop = start + shape - 1.0
    displacements = np.maximum(np.maximum(start - points, points - stop), 0.0)
    return np.linalg.norm(displacements * spacing, axis=1)


class FullVolumeNegativeRegistrationDataset(MultiPatchRegistrationDataset):
    """Two positive 96^3 CT patches and one negative 64^3 crop per US frame.

    ``inputs`` additionally contains ``ct_negative`` as [1,K,J,I]. The CT
    negative crop is selected across the *full CT* but does not put the full
    CT in GPU memory. Its start is stored only in metadata. Training crops
    change over epochs; validation crops are deterministic per sample.
    """

    def __init__(
        self, *args, negative_patch_shape=(64, 64, 64),
        exclusion_margin_mm=25.0, random_negatives=True,
        negative_sampling="mixed", **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.negative_patch_shape = tuple(int(x) for x in negative_patch_shape)
        self.exclusion_margin_mm = float(exclusion_margin_mm)
        self.random_negatives = bool(random_negatives)
        self.negative_sampling = str(negative_sampling)
        if (len(self.negative_patch_shape) != 3 or
                any(n < 16 or n % 16 for n in self.negative_patch_shape)):
            raise ValueError("negative_patch_shape must contain multiples of 16 >=16")
        if not np.isfinite(self.exclusion_margin_mm) or self.exclusion_margin_mm <= 0:
            raise ValueError("exclusion_margin_mm must be positive")
        if self.negative_sampling not in {"random", "mixed"}:
            raise ValueError("negative_sampling must be random or mixed")
        self._negative_grid_cache = {}

    def __getstate__(self):
        state = super().__getstate__()
        state["_negative_grid_cache"] = {}
        return state

    @staticmethod
    def _eligible_negative_patches(
        points_ijk, valid_us, grid, spacing_ijk_mm, exclusion_margin_mm,
    ):
        points = np.asarray(points_ijk, dtype=np.float64).reshape(-1, 3)
        valid = np.asarray(valid_us, dtype=bool).reshape(-1)
        if len(points) != len(valid) or not np.any(valid):
            raise ValueError("Need matching reference positions and valid US mask")
        candidates = []
        for patch in grid["patches"]:
            nearest = float(np.min(point_to_patch_box_distances_mm(
                points[valid], patch["start_voxel"], grid["patch_shape"],
                spacing_ijk_mm,
            )))
            if nearest >= exclusion_margin_mm:
                candidates.append((patch, nearest))
        return candidates

    @staticmethod
    def _choose_negative_patch(candidates, sample_path, random_negatives, mode):
        if not candidates:
            raise ValueError("No safe distant CT negative crop; decrease crop size or inspect CT geometry")
        if random_negatives:
            # np.random is seeded by train_markova.py and by PyTorch DataLoader
            # workers. Avoid default_rng() without an explicit seed here.
            choose_random = mode == "random" or np.random.random() < 0.5
            idx = int(np.random.randint(len(candidates))) if choose_random else None
            if idx is None:
                near = sorted(range(len(candidates)), key=lambda k: candidates[k][1])
                idx = int(near[np.random.randint(min(8, len(near)))])
        else:
            digest = hashlib.sha256(str(sample_path).encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "big")
            rng = np.random.default_rng(seed)
            choose_random = mode == "random" or rng.random() < 0.5
            if choose_random:
                idx = int(rng.integers(len(candidates)))
            else:
                near = sorted(range(len(candidates)), key=lambda k: candidates[k][1])
                idx = int(near[rng.integers(min(8, len(near)))])
        return candidates[idx]

    def __getitem__(self, index):
        result = super().__getitem__(index)
        record = self.records[int(index)]
        reference = self._reference_for(record, self._sample_path(record))
        ct_image, _ = self._ct_for(record, reference)
        patient = record["patient_id"]
        if patient not in self._negative_grid_cache:
            self._negative_grid_cache[patient] = generate_ct_patch_grid(
                ct_image, patch_shape=self.negative_patch_shape, overlap_fraction=0.25,
            )
        grid = self._negative_grid_cache[patient]

        # In a sheared CT affine, spacing-scaled voxel distances can be wrong.
        # Refuse such geometry rather than risking false-negative labels.
        affine = np.asarray(result["metadata"]["ct_affine"], dtype=np.float64)
        axes = affine[:3, :3]
        unit_axes = axes / np.linalg.norm(axes, axis=0, keepdims=True)
        if not np.allclose(unit_axes.T @ unit_axes, np.eye(3), atol=1e-3):
            raise ValueError("Negative sampling requires an orthogonal CT voxel basis")

        points = result["targets"]["ct_volume_voxels_ijk"].numpy()
        valid = result["targets"]["valid_us_cells"].numpy()
        spacing = result["metadata"]["ct_spacing_ijk_mm"].numpy()
        candidates = self._eligible_negative_patches(
            points, valid, grid, spacing, self.exclusion_margin_mm,
        )
        selected, closest_mm = self._choose_negative_patch(
            candidates, result["metadata"]["sample_path"],
            self.random_negatives, self.negative_sampling,
        )
        crop = extract_ct_patch(
            ct_image, start_voxel=selected["start_voxel"],
            patch_shape=grid["patch_shape"], normalize=True,
            intensity_scale=self.ct_intensity_scale,
        )
        negative_kji = np.ascontiguousarray(
            np.asarray(crop["image"], dtype=np.float32).transpose(2, 1, 0)
        )
        result["inputs"]["ct_negative"] = torch.from_numpy(negative_kji).unsqueeze(0)
        result["metadata"]["ct_negative_start_ijk"] = torch.tensor(
            selected["start_voxel"], dtype=torch.int64,
        )
        result["metadata"]["negative_closest_reference_mm"] = closest_mm
        return result
