"""
PyTorch pairs for the randomized-US / native-resolution-CT registration model.

One dataset item contains one 2D ultrasound image and ONE native CT patch.
The patch is selected using an approximate landmark-derived reference pose,
so this dataset is for supervised TRAINING and geometry tests, not inference.

No kidney mask, landmark, reference pose, or spatial metadata is included
in the ``inputs`` dictionary. Geometry is isolated under ``targets`` and
``metadata`` so the network caller can explicitly choose its inputs.
"""

import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from ..preprocessing.ct_preprocessing import extract_ct_patch, generate_ct_patch_grid
from .pair import load_registration_pair


REQUIRED_MANIFEST_COLUMNS = {
    "sample_path",
    "patient_id",
    "kidney_id",
    "category",
}


def read_generated_manifest(generated_root):
    """
    Read the original 1,180-slice manifest without loading image arrays.

    All paths remain relative to ``generated_root`` so another machine can
    use the same manifest without relying on the original Windows paths.
    """

    generated_root = Path(generated_root).expanduser().resolve()
    manifest_path = generated_root / "manifest.csv"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")

        records = list(reader)

    if not records:
        raise ValueError("Generated ultrasound manifest is empty.")

    seen_paths = set()

    for record in records:
        relative_path = Path(record["sample_path"])
        kidney_id = record["kidney_id"]
        patient_id = record["patient_id"]

        if (relative_path.is_absolute() or ".." in relative_path.parts):
            raise ValueError(f"Unsafe manifest path: {relative_path}")

        if record["sample_path"] in seen_paths:
            raise ValueError(f"Duplicate sample: {relative_path}")

        if (len(kidney_id) != 4 or not kidney_id[:3].isdigit() or kidney_id[3] not in ("L", "R") or kidney_id[:3] != patient_id):
            raise ValueError(f"Inconsistent patient/kidney IDs: {record}")

        seen_paths.add(record["sample_path"])

    return records


def split_manifest_by_patient(records, seed=42, train_fraction=0.70, validation_fraction=0.15,):
    """
    Split at patient level, keeping all kidneys and slices together.

    For 39 patients, the default fractions produce 27 train, 6 validation,
    and 6 test patients. Sample counts need not follow the same fractions
    because different patients contribute different numbers of kidneys.
    """

    if not records:
        raise ValueError("No records to split.")

    if (not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1):
        raise ValueError("Split fractions must be positive and sum to less than 1.")

    patients = sorted({row["patient_id"] for row in records})

    if len(patients) < 3:
        raise ValueError("At least three distinct patients are required.")

    rng = np.random.default_rng(seed)
    shuffled_patients = rng.permutation(patients).tolist()

    n_train = round(len(patients) * train_fraction)
    n_validation = round(len(patients) * validation_fraction)
    n_test = len(patients) - n_train - n_validation

    if min(n_train, n_validation, n_test) < 1:
        raise ValueError("The split leaves at least one subset without patients.")

    patient_groups = {
        "train": set(shuffled_patients[:n_train]),
        "val": set(shuffled_patients[n_train:n_train + n_validation]),
        "test": set(shuffled_patients[n_train + n_validation:]),
    }

    splits = {
        name: [row for row in records if row["patient_id"] in group]
        for name, group in patient_groups.items()
    }

    # Ensure the groups are disjoint and every sample is accounted for.
    assert sum(map(len, splits.values())) == len(records)
    assert not (patient_groups["train"] & patient_groups["val"])
    assert not (patient_groups["train"] & patient_groups["test"])
    assert not (patient_groups["val"] & patient_groups["test"])

    return splits


def save_patient_splits(splits, manifest_path, output_path, seed=42):
    """
    Record the exact patients and input-manifest checksum used for splits.
    """

    manifest_path = Path(manifest_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()

    patients_by_split = {name: sorted({row["patient_id"] for row in rows}) for name, rows in splits.items()}

    if set(patients_by_split) != {"train", "val", "test"}:
        raise ValueError("Expected train, val, and test splits.")

    if len(set().union(*map(set, patients_by_split.values()))) != sum(len(patients) for patients in patients_by_split.values()):
        raise ValueError("A patient appears in multiple splits.")

    output = {
        "seed": seed,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "patients": patients_by_split,
        "sample_counts": {name: len(rows) for name, rows in splits.items()},
    }

    if output_path.exists():
        previous = json.loads(output_path.read_text(encoding="utf-8"))

        if (previous.get("manifest_sha256") != output["manifest_sha256"] or previous.get("patients") != output["patients"]):
            raise ValueError("The existing patient split differs from this one. Choose a new output filename rather than overwriting it.")

        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    return output_path


class PairedRegistrationDataset(Dataset):
    """
    One 2D ultrasound slice paired with a reference-overlapping CT patch.

    ``inputs``:
        us: [1, 256, 256] float32, fixed scaling by 255, no clipping.
        ct: [1, K, J, I] float32, native-resolution CT patch, HU / 1000.

    ``targets`` (SUPERVISION ONLY, never network inputs):
        us_cell_centres_uv: [H // stride, W // stride, 2] pixel coordinates.
        ct_patch_voxels_ijk: [H // stride, W // stride, 3] continuous voxel positions.
        valid_correspondences: [H // stride, W // stride] bool.
        reference_frame_to_ct_world: [4, 4] rigid pose in CT world mm.
        reference_pixel_to_patch_voxel: [4, 4] pixel -> local CT voxel map.

    ``metadata`` contains IDs, geometry, and QC numbers for bookkeeping.

    A single reference-selected CT patch does NOT represent the entire CT.
    Full-volume descriptor extraction and inference will be separate stages.
    """

    def __init__(self, records, generated_root, trusted_root, patch_shape=(96, 96, 96), overlap_fraction=0.25, descriptor_stride=8, ct_intensity_scale=1000.0, us_intensity_scale=255.0,):
        self.records = list(records)
        self.generated_root = Path(generated_root).expanduser().resolve()
        self.trusted_root = Path(trusted_root).expanduser().resolve()

        if not self.records:
            raise ValueError("PairedRegistrationDataset cannot be empty.")

        if (not isinstance(descriptor_stride, int) or isinstance(descriptor_stride, bool) or descriptor_stride <= 0):
            raise ValueError("descriptor_stride must be a positive integer.")

        for name, scale in (("ct_intensity_scale", ct_intensity_scale), ("us_intensity_scale", us_intensity_scale), ):
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"{name} must be positive and finite.")

        self.patch_shape = tuple(patch_shape)
        self.overlap_fraction = overlap_fraction
        self.descriptor_stride = descriptor_stride
        self.ct_intensity_scale = float(ct_intensity_scale)
        self.us_intensity_scale = float(us_intensity_scale)

        # Caches belong to the loading worker. They contain metadata and image
        # proxies, but never preloaded CT voxel volumes or output CT patches.
        self._reference_cache = {}
        self._ct_image_cache = {}
        self._ct_grid_cache = {}

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        """
        Avoid transferring open file proxies to DataLoader workers.
        """

        state = self.__dict__.copy()
        state["_reference_cache"] = {}
        state["_ct_image_cache"] = {}
        state["_ct_grid_cache"] = {}
        return state

    def _sample_path(self, record):
        relative = Path(record["sample_path"])

        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe sample path: {relative}")

        sample_path = (self.generated_root / relative).resolve()

        if not sample_path.is_relative_to(self.generated_root):
            raise ValueError(f"Sample escapes generated dataset: {relative}")

        return sample_path

    def _reference_for(self, record, sample_path):
        """
        Fit each kidney's reference at most once per loading worker.
        """

        kidney_id = record["kidney_id"]

        if kidney_id not in self._reference_cache:
            pair = load_registration_pair(sample_path, self.trusted_root)

            if pair["kidney_id"] != kidney_id:
                raise ValueError("Manifest and NPZ kidney IDs disagree.")

            self._reference_cache[kidney_id] = {
                "ct_path": pair["ct_path"],
                "ct_affine": pair["ct_affine"],
                "reference_us_to_ct": pair["reference_us_to_ct"],
                "reference_surface_rms_mm": pair["reference_surface_rms_mm"],
                "reference_pelvis_tre_mm": pair["reference_pelvis_tre_mm"],
            }

        return self._reference_cache[kidney_id]

    def _ct_for(self, record, reference):
        """
        Open a CT proxy and compute its patch grid once per patient.
        """

        patient_id = record["patient_id"]

        if patient_id not in self._ct_image_cache:
            ct_image = nib.load(str(reference["ct_path"]), mmap=True)
            self._ct_image_cache[patient_id] = ct_image
            self._ct_grid_cache[patient_id] = generate_ct_patch_grid(ct_image, patch_shape=self.patch_shape, overlap_fraction=self.overlap_fraction,)

        return (self._ct_image_cache[patient_id], self._ct_grid_cache[patient_id],)

    @staticmethod
    def _centre_patch(ct_voxel, grid):
        """
        Select the grid patch whose centre is nearest the mapped US centre.

        This uses reference geometry ONLY to choose a supervised training patch.
        It must never be used to select a region during blind inference.
        """

        chosen_starts = []

        for axis, voxel in enumerate(ct_voxel):
            starts = grid["starts_per_axis"][axis]
            patch_size = grid["patch_shape"][axis]

            containing = [
                start
                for start in starts
                if start <= voxel <= start + patch_size - 1
            ]

            if not containing:
                raise ValueError(f"Projected ultrasound centre is outside the CT patch grid on axis {axis}: {voxel:.2f}")

            selected = min(containing, key=lambda start: abs(voxel - (start + (patch_size - 1) / 2)),)
            chosen_starts.append(selected)

        chosen_starts = tuple(chosen_starts)

        for location in grid["patches"]:
            if location["start_voxel"] == chosen_starts:
                return location

        raise RuntimeError("Selected patch was not found in the CT grid.")

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Dataset index must be an integer.")

        index = int(index)

        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index out of range: {index}")

        record = self.records[index]
        sample_path = self._sample_path(record)

        # Load one saved ultrasound image. Masks and landmarks are not model
        # inputs. Only source-volume validity is used to screen supervision.
        with np.load(sample_path, allow_pickle=False) as saved:
            us_image = np.asarray(saved["image"], dtype=np.float32)
            us_inside_volume = np.asarray(saved["inside_volume"], dtype=bool)
            pixel_to_us_world = np.asarray(saved["pixel_to_world"], dtype=np.float64)
            pixel_spacing_mm = float(np.asarray(saved["pixel_spacing_mm"]).item())
            saved_kidney = str(np.asarray(saved["kidney_id"]).item())

        if saved_kidney != record["kidney_id"]:
            raise ValueError(f"NPZ and manifest kidney IDs differ: {sample_path}")

        if (us_image.ndim != 2 or not np.isfinite(us_image).all() or us_inside_volume.shape != us_image.shape):
            raise ValueError(f"Invalid ultrasound arrays: {sample_path}")

        if (pixel_to_us_world.shape != (4, 4) or not np.isfinite(pixel_to_us_world).all() or not np.allclose(pixel_to_us_world[3], [0, 0, 0, 1]) or not np.isfinite(pixel_spacing_mm) or pixel_spacing_mm <= 0):
            raise ValueError(f"Invalid ultrasound geometry: {sample_path}")

        height, width = us_image.shape

        if height % self.descriptor_stride or width % self.descriptor_stride:
            raise ValueError("Ultrasound dimensions must be divisible by descriptor_stride.")

        reference = self._reference_for(record, sample_path)
        ct_image, grid = self._ct_for(record, reference)

        reference_pixel_to_ct_world = (reference["reference_us_to_ct"] @ pixel_to_us_world)
        reference_pixel_to_ct_voxel = (np.linalg.inv(reference["ct_affine"]) @ reference_pixel_to_ct_world)

        centre_pixel = [(width - 1) / 2, (height - 1) / 2, 0]
        centre_ct_voxel = nib.affines.apply_affine(reference_pixel_to_ct_voxel, centre_pixel,)

        # Select only ONE patch, and load its native-resolution voxel values.
        location = self._centre_patch(centre_ct_voxel, grid)
        extracted = extract_ct_patch(ct_image, start_voxel=location["start_voxel"], patch_shape=grid["patch_shape"], normalize=True, intensity_scale=self.ct_intensity_scale,)

        ct_kji = np.ascontiguousarray(np.asarray(extracted["image"], dtype=np.float32).transpose(2, 1, 0))
        us_tensor = torch.from_numpy(np.ascontiguousarray(us_image / self.us_intensity_scale)).unsqueeze(0)
        ct_tensor = torch.from_numpy(ct_kji).unsqueeze(0)

        # Geometry of potential descriptor-cell correspondences.
        # Each 8x8 US cell is represented by its centre at pixels 3.5, 11.5, ...
        stride = self.descriptor_stride
        col_centres = np.arange(width // stride) * stride + (stride - 1) / 2
        row_centres = np.arange(height // stride) * stride + (stride - 1) / 2
        columns, rows = np.meshgrid(col_centres, row_centres, indexing="xy")

        us_cell_uv = np.stack([columns, rows], axis=-1)
        pixel_uvw = np.column_stack([columns.ravel(), rows.ravel(), np.zeros(columns.size)])

        pixel_to_patch_voxel = (np.linalg.inv(extracted["patch_to_ct_voxel"]) @ reference_pixel_to_ct_voxel)
        ct_patch_points = nib.affines.apply_affine(pixel_to_patch_voxel, pixel_uvw,).reshape(*columns.shape, 3)

        patch_last = np.asarray(grid["patch_shape"]) - 1
        in_patch = np.all((ct_patch_points >= 0) & (ct_patch_points <= patch_last), axis=-1,)
        valid_us = us_inside_volume[np.rint(rows).astype(int), np.rint(columns).astype(int),]
        valid_correspondences = valid_us & in_patch

        # A patch with no geometrically valid matches cannot supervise matching.
        if not np.any(valid_correspondences):
            raise ValueError(f"No CT correspondences in selected patch: {sample_path}")

        # Convert centre-origin metric coordinates (mm) to US world, then CT.
        frame_rotation = pixel_to_us_world[:3, :3].copy()
        frame_rotation[:, :2] /= pixel_spacing_mm
        frame_to_us_world = np.eye(4)
        frame_to_us_world[:3, :3] = frame_rotation
        frame_to_us_world[:3, 3] = nib.affines.apply_affine(pixel_to_us_world, centre_pixel,)
        reference_frame_to_ct_world = (reference["reference_us_to_ct"] @ frame_to_us_world)
        
        return {
            "inputs": {
                "us": us_tensor,
                "ct": ct_tensor,
            },
            "targets": {
                "us_cell_centres_uv": torch.tensor(us_cell_uv.copy(), dtype=torch.float32),
                "ct_patch_voxels_ijk": torch.tensor(ct_patch_points.copy(), dtype=torch.float32),
                "valid_us_cells": torch.from_numpy(valid_us.copy()),
                "valid_correspondences": torch.from_numpy(valid_correspondences.copy()),
                "reference_pixel_to_patch_voxel": torch.from_numpy(pixel_to_patch_voxel.copy()),
                "reference_frame_to_ct_world": torch.from_numpy(reference_frame_to_ct_world.copy()),
            },
            "metadata": {
                "patient_id": record["patient_id"],
                "kidney_id": record["kidney_id"],
                "category": record["category"],
                "sample_path": record["sample_path"],
                "ct_patch_index": location["patch_index"],
                "ct_patch_start_ijk": torch.tensor(location["start_voxel"], dtype=torch.int64),
                "ct_patch_to_world": torch.from_numpy(extracted["patch_to_world"].copy()),
                "ct_affine": torch.from_numpy(extracted["ct_affine"].copy()),
                "ct_spacing_ijk_mm": torch.tensor(extracted["voxel_spacing_mm"], dtype=torch.float64),
                "us_pixel_spacing_mm": pixel_spacing_mm,
                "reference_surface_rms_mm": reference["reference_surface_rms_mm"],
                "reference_pelvis_tre_mm": reference["reference_pelvis_tre_mm"],
                "valid_match_count": int(valid_correspondences.sum()),
            },
        }


class MultiPatchRegistrationDataset(PairedRegistrationDataset):
    """Two real CT patches, selected by reference US coverage for *training*.

    This is a training-only dataset. Reference geometry appears in targets and
    metadata, never in inputs. The generated US data and its manifest are read
    without modification. CT patch tensors have shape [P,1,K,J,I] before the
    DataLoader adds a batch dimension.
    """

    def __init__(self, *args, num_patches=2, **kwargs):
        if num_patches != 2:
            raise ValueError("MultiPatchRegistrationDataset currently supports exactly 2 patches.")
        super().__init__(*args, **kwargs)
        self.num_patches = num_patches

    @staticmethod
    def _select_secondary_patch(points_ijk, valid_us, first_start_ijk, grid):
        """Greedily maximize valid US cells covered beyond the first patch."""
        points = np.asarray(points_ijk, dtype=np.float64).reshape(-1, 3)
        valid = np.asarray(valid_us, dtype=bool).reshape(-1)
        extent = np.asarray(grid["patch_shape"], dtype=np.float64) - 1.0
        first_start = np.asarray(first_start_ijk, dtype=np.int64)
        first_covered = valid & np.all(
            (points >= first_start) & (points <= first_start + extent), axis=1
        )
        uncovered = valid & ~first_covered

        best = None
        best_additional = -1
        for candidate in grid["patches"]:
            start = np.asarray(candidate["start_voxel"], dtype=np.int64)
            if np.array_equal(start, first_start):
                continue
            newly_covered = uncovered & np.all(
                (points >= start) & (points <= start + extent), axis=1
            )
            gain = int(np.count_nonzero(newly_covered))
            if gain > best_additional:
                best = candidate
                best_additional = gain

        if best is None:
            raise ValueError("CT patch grid contains fewer than two distinct patches.")
        return best, int(first_covered.sum()), best_additional

    def __getitem__(self, index):
        primary = super().__getitem__(index)
        record = self.records[int(index)]
        first_start = primary["metadata"]["ct_patch_start_ijk"].numpy()
        full_points = (
            primary["targets"]["ct_patch_voxels_ijk"].numpy()
            + first_start
        )
        valid_us = primary["targets"]["valid_us_cells"].numpy()
        reference = self._reference_for(record, self._sample_path(record))
        ct_image, grid = self._ct_for(record, reference)
        second, covered_first, additional = self._select_secondary_patch(
            full_points, valid_us, first_start, grid,
        )
        second_extracted = extract_ct_patch(
            ct_image,
            start_voxel=second["start_voxel"],
            patch_shape=grid["patch_shape"],
            normalize=True,
            intensity_scale=self.ct_intensity_scale,
        )
        second_ct = torch.from_numpy(np.ascontiguousarray(
            np.asarray(second_extracted["image"], dtype=np.float32).transpose(2, 1, 0)
        )).unsqueeze(0)
        patch_starts = np.stack([first_start, second["start_voxel"]], axis=0)
        extent = np.asarray(grid["patch_shape"]) - 1
        in_any = np.zeros_like(valid_us, dtype=bool)
        for start in patch_starts:
            in_any |= np.all(
                (full_points >= start) & (full_points <= start + extent), axis=-1
            )
        union_valid = valid_us & in_any

        primary["inputs"]["ct"] = torch.stack([
            primary["inputs"]["ct"], second_ct,
        ], dim=0)
        primary["targets"]["ct_volume_voxels_ijk"] = torch.from_numpy(
            np.ascontiguousarray(full_points, dtype=np.float32)
        )
        primary["targets"]["valid_correspondences"] = torch.from_numpy(union_valid.copy())
        primary["metadata"]["ct_patch_starts_ijk"] = torch.from_numpy(patch_starts.copy())
        primary["metadata"]["valid_match_count"] = int(union_valid.sum())
        primary["metadata"]["first_patch_covered_count"] = covered_first
        primary["metadata"]["additional_covered_count"] = additional
        return primary
