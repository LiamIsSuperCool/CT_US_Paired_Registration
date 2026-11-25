"""
Read-only, dataset-wide quality audit of PairedRegistrationDataset.

This tests actual US and native-resolution CT patch loading for every row of
Generated_US_2D/manifest.csv. Kidney masks are used for QC statistics only;
no mask, landmark, or reference pose is added to neural-network inputs.

Outputs are stored separately from the generated ultrasound dataset.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .paired_dataset import (
    PairedRegistrationDataset,
    read_generated_manifest,
)


SAMPLE_COLUMNS = (
    "sample_path",
    "patient_id",
    "kidney_id",
    "category",
    "split",
    "status",
    "notes",
    "potential_us_cells",
    "valid_ct_cells",
    "valid_fraction",
    "kidney_mask_cells",
    "kidney_cells_in_patch",
    "kidney_coverage_fraction",
    "ct_patch_index",
    "ct_patch_start_ijk",
    "max_mapping_error_mm",
    "reference_surface_rms_mm",
    "reference_pelvis_tre_mm",
    "error",
)

KIDNEY_COLUMNS = (
    "kidney_id",
    "patient_id",
    "split",
    "samples",
    "pass",
    "review",
    "error",
    "min_valid_ct_cells",
    "median_valid_ct_cells",
    "min_kidney_coverage_fraction",
    "median_kidney_coverage_fraction",
)


def _summary(values):
    """
    Return distribution statistics, ignoring missing or nonfinite values.
    """

    numbers = np.asarray(values, dtype=np.float64)
    numbers = numbers[np.isfinite(numbers)]

    if numbers.size == 0:
        return "No valid measurements"

    return (f"n={numbers.size}, min={numbers.min():.3f}, p05={np.percentile(numbers, 5):.3f}, median={np.median(numbers):.3f}, p95={np.percentile(numbers, 95):.3f}, max={numbers.max():.3f}")


def _load_patient_split_map(records, manifest_path, saved_split_path, seed):
    """
    Verify the existing patient split instead of regenerating or changing it.
    """

    saved_split_path = Path(saved_split_path)

    if not saved_split_path.is_file():
        raise FileNotFoundError(f"Saved split not found: {saved_split_path}. Run the original patient-split notebook first.")

    saved = json.loads(saved_split_path.read_text(encoding="utf-8"))
    expected_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if saved.get("manifest_sha256") != expected_digest:
        raise ValueError("Saved patient split was made from a different manifest.")

    if saved.get("seed") != seed:
        raise ValueError("Saved split seed does not match the requested seed.")

    patient_to_split = {}

    for split_name in ("train", "val", "test"):
        saved_patients = saved.get("patients", {}).get(split_name, [])

        if len(saved_patients) != len(set(saved_patients)):
            raise ValueError(f"Duplicate patient in saved {split_name} split.")

        expected_count = sum(record["patient_id"] in saved_patients for record in records)
        saved_count = saved.get("sample_counts", {}).get(split_name)

        if saved_count != expected_count:
            raise ValueError(f"Saved {split_name} sample count does not match.")

        for patient in saved_patients:
            if patient in patient_to_split:
                raise ValueError(f"Patient {patient} appears in multiple splits.")

            patient_to_split[patient] = split_name

    if set(patient_to_split) != {record["patient_id"] for record in records}:
        raise ValueError("Some patients are missing from the saved splits.")

    return patient_to_split


def _check_one_item(dataset, index, record, min_valid_cells, min_kidney_coverage):
    """
    Load one true PyTorch item and validate its data and coordinate mapping.
    """

    sample = dataset[index]
    inputs = sample["inputs"]
    targets = sample["targets"]
    metadata = sample["metadata"]

    us = inputs["us"]
    ct = inputs["ct"]

    if (us.dtype != torch.float32 or ct.dtype != torch.float32 or us.ndim != 3 or ct.ndim != 4 or us.shape[0] != 1 or ct.shape[0] != 1):
        raise ValueError("Unexpected US or CT tensor shape/dtype.")

    if (not bool(torch.isfinite(us).all()) or not bool(torch.isfinite(ct).all())):
        raise ValueError("US or CT tensor contains nonfinite intensities.")

    if (metadata["patient_id"] != record["patient_id"] or metadata["kidney_id"] != record["kidney_id"] or metadata["sample_path"] != record["sample_path"]):
        raise ValueError("Loaded sample metadata disagrees with the manifest.")

    height, width = us.shape[-2:]
    stride = dataset.descriptor_stride
    expected_grid_shape = (height // stride, width // stride)

    valid = targets["valid_correspondences"].numpy().astype(bool)
    uv = targets["us_cell_centres_uv"].numpy().astype(np.float64)
    ct_ijk = targets["ct_patch_voxels_ijk"].numpy().astype(np.float64)

    if (valid.shape != expected_grid_shape or uv.shape != (*expected_grid_shape, 2) or ct_ijk.shape != (*expected_grid_shape, 3)):
        raise ValueError("Unexpected correspondence grid dimensions.")

    potential = valid.size
    valid_count = int(valid.sum())

    if valid_count != metadata["valid_match_count"]:
        raise ValueError("Valid correspondence count disagrees with metadata.")

    if valid_count == 0:
        raise ValueError("Selected CT patch has no valid correspondence cells.")

    patch_shape_ijk = np.asarray(dataset.patch_shape, dtype=np.float64)
    valid_points = ct_ijk[valid]

    if not np.all((valid_points >= -1e-4) & (valid_points <= patch_shape_ijk - 1 + 1e-4)):
        raise ValueError("Valid CT points lie outside the patch boundaries.")

    # Compare two independent coordinate chains:
    #   local CT patch voxel -> CT world
    #   US cell pixel -> centred frame mm -> CT world (reference pose)
    patch_to_world = metadata["ct_patch_to_world"].numpy()
    frame_to_ct_world = targets["reference_frame_to_ct_world"].numpy()

    pixel_spacing = float(metadata["us_pixel_spacing_mm"])
    local_mm = np.column_stack([
        (uv[valid, 0] - (width - 1) / 2) * pixel_spacing,
        (uv[valid, 1] - (height - 1) / 2) * pixel_spacing,
        np.zeros(valid_count, dtype=np.float64),
    ])

    ct_world_from_patch = (valid_points @ patch_to_world[:3, :3].T + patch_to_world[:3, 3])
    ct_world_from_frame = (local_mm @ frame_to_ct_world[:3, :3].T + frame_to_ct_world[:3, 3])

    max_error = float(np.linalg.norm(ct_world_from_patch - ct_world_from_frame, axis=1,).max())

    if not np.isfinite(max_error) or max_error >= 1e-3:
        raise ValueError(f"Coordinate mapping mismatch ({max_error:.5g} mm).")

    # Kidney segmentation is accessed only for QC. It is not part of
    # 'inputs', and it does not alter patch selection or target validity.
    sample_path = dataset._sample_path(record)

    with np.load(sample_path, allow_pickle=False) as archive:
        kidney_mask = np.asarray(archive["mask"], dtype=bool)

    if kidney_mask.shape != (height, width):
        raise ValueError("Saved kidney mask shape disagrees with ultrasound image.")

    row_pixels = np.rint(uv[..., 1]).astype(int)
    col_pixels = np.rint(uv[..., 0]).astype(int)
    kidney_cells = kidney_mask[row_pixels, col_pixels]

    kidney_count = int(kidney_cells.sum())
    kidney_valid = int(np.count_nonzero(kidney_cells & valid))
    kidney_fraction = (kidney_valid / kidney_count if kidney_count > 0 else None)

    notes = []

    if valid_count < min_valid_cells:
        notes.append(f"Fewer than {min_valid_cells} valid descriptor cells")

    if kidney_count == 0:
        notes.append("No kidney-mask descriptor cells at this grid spacing")

    elif kidney_fraction < min_kidney_coverage:
        notes.append(f"Less than {min_kidney_coverage:.0%} of kidney-mask cells within selected CT patch")

    return {
        "status": "REVIEW" if notes else "PASS",
        "notes": " | ".join(notes),
        "potential_us_cells": potential,
        "valid_ct_cells": valid_count,
        "valid_fraction": round(valid_count / potential, 6),
        "kidney_mask_cells": kidney_count,
        "kidney_cells_in_patch": kidney_valid,
        "kidney_coverage_fraction": (
            round(kidney_fraction, 6) if kidney_fraction is not None else ""
        ),
        "ct_patch_index": metadata["ct_patch_index"],
        "ct_patch_start_ijk": ",".join(
            str(int(v)) for v in metadata["ct_patch_start_ijk"].tolist()
        ),
        "max_mapping_error_mm": max_error,
        "reference_surface_rms_mm": metadata["reference_surface_rms_mm"],
        "reference_pelvis_tre_mm": metadata["reference_pelvis_tre_mm"],
        "error": "",
    }


def audit_paired_dataset(generated_root, trusted_root, saved_split_path, output_root, *, seed=42, expected_samples=1180, patch_shape=(96, 96, 96), overlap_fraction=0.25, descriptor_stride=8, min_valid_cells=64, min_kidney_coverage=0.50, progress_every=50,):
    """
    Load EVERY paired sample and write a per-sample and summary report.

    Low correspondence counts and low kidney coverage are REVIEW flags only,
    not grounds for excluding samples. Loading errors are reported as ERROR.
    This function does not edit the ultrasound dataset or patient split file.
    """

    generated_root = Path(generated_root).expanduser().resolve()
    trusted_root = Path(trusted_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    manifest_path = generated_root / "manifest.csv"

    if not (0 <= min_kidney_coverage <= 1):
        raise ValueError("min_kidney_coverage must be between 0 and 1.")

    if min_valid_cells < 1:
        raise ValueError("min_valid_cells must be positive.")

    records = read_generated_manifest(generated_root)

    if len(records) != expected_samples:
        raise ValueError(f"Expected {expected_samples} saved US images, found {len(records)}.")

    patient_to_split = _load_patient_split_map(records, manifest_path, saved_split_path, seed,)

    dataset = PairedRegistrationDataset(records=records, generated_root=generated_root, trusted_root=trusted_root, patch_shape=patch_shape, overlap_fraction=overlap_fraction, descriptor_stride=descriptor_stride,)

    output_root.mkdir(parents=True, exist_ok=True)
    per_sample_path = output_root / "per_sample.csv"
    per_kidney_path = output_root / "per_kidney.csv"
    summary_path = output_root / "summary.txt"

    rows = []
    counts = Counter()

    with per_sample_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()

        for index, record in enumerate(records):
            row = {
                "sample_path": record["sample_path"],
                "patient_id": record["patient_id"],
                "kidney_id": record["kidney_id"],
                "category": record["category"],
                "split": patient_to_split[record["patient_id"]],
            }

            try:
                row.update(_check_one_item(
                    dataset,
                    index,
                    record,
                    min_valid_cells,
                    min_kidney_coverage,
                ))

            except Exception as error:
                row.update({
                    "status": "ERROR",
                    "notes": "",
                    "error": f"{type(error).__name__}: {error}",
                })

            writer.writerow(row)
            rows.append(row)
            counts[row["status"]] += 1

            if (index + 1) % progress_every == 0 or index + 1 == len(records):
                handle.flush()
                print(f"Audited {index + 1}/{len(records)}: PASS={counts['PASS']}, REVIEW={counts['REVIEW']}, ERROR={counts['ERROR']}", flush=True,)

    by_kidney = defaultdict(list)

    for row in rows:
        by_kidney[row["kidney_id"]].append(row)

    with per_kidney_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=KIDNEY_COLUMNS)
        writer.writeheader()

        for kidney, group in sorted(by_kidney.items()):
            successful = [r for r in group if r["status"] != "ERROR"]
            valid_counts = [float(r["valid_ct_cells"]) for r in successful]
            kidney_fractions = [float(r["kidney_coverage_fraction"]) for r in successful if r["kidney_coverage_fraction"] != ""]

            writer.writerow({
                "kidney_id": kidney,
                "patient_id": group[0]["patient_id"],
                "split": group[0]["split"],
                "samples": len(group),
                "pass": sum(r["status"] == "PASS" for r in group),
                "review": sum(r["status"] == "REVIEW" for r in group),
                "error": sum(r["status"] == "ERROR" for r in group),
                "min_valid_ct_cells": min(valid_counts) if valid_counts else "",
                "median_valid_ct_cells": np.median(valid_counts) if valid_counts else "",
                "min_kidney_coverage_fraction": (min(kidney_fractions) if kidney_fractions else "" ),
                "median_kidney_coverage_fraction": (np.median(kidney_fractions) if kidney_fractions else ""),
            })

    good = [row for row in rows if row["status"] != "ERROR"]
    overall = ("FAIL" if counts["ERROR"] else "REVIEW" if counts["REVIEW"] else "PASS")

    lines = [
        "Native-resolution paired PyTorch loader audit",
        "=" * 48,
        f"Overall status: {overall}",
        f"Samples: {len(records)}",
        f"Patients: {len(set(r['patient_id'] for r in records))}",
        f"Kidneys: {len(by_kidney)}",
        f"PASS: {counts['PASS']}",
        f"REVIEW: {counts['REVIEW']}",
        f"ERROR: {counts['ERROR']}",
        "",
        "Verified patient-level split (train / val / test):",
    ]

    for split in ("train", "val", "test"):
        split_rows = [r for r in records if patient_to_split[r["patient_id"]] == split]
        patients = {r["patient_id"] for r in split_rows}
        lines.append(f"  {split}: {len(patients)} patients, {len(split_rows)} US images")

    lines.extend([
        "",
        f"CT patches: {tuple(patch_shape)}, native resolution, overlap {overlap_fraction:.0%}",
        f"US descriptor stride: {descriptor_stride}",
        "",
        "Geometrically valid cells in the selected CT patch:",
        "  " + _summary([r["valid_ct_cells"] for r in good]),
        "Fraction of descriptor cells geometrically valid:",
        "  " + _summary([r["valid_fraction"] for r in good]),
        "Fraction of kidney-mask cells within selected CT patch (QC only):",
        "  " + _summary([
            r["kidney_coverage_fraction"] for r in good
            if r["kidney_coverage_fraction"] != ""
        ]),
        "Maximum coordinate-chain error (mm, float32 CT targets):",
        "  " + _summary([r["max_mapping_error_mm"] for r in good]),
        "",
        "REVIEW criteria (diagnostic, no samples excluded):",
        f"  Valid CT cells < {min_valid_cells}",
        f"  Kidney-mask coverage < {min_kidney_coverage:.0%}, or no kidney-mask cells",
        "",
        "Note: a geometrically valid correspondence is not an anatomically",
        "verified descriptor match. Approximate landmark-derived poses supply",
        "these targets. Kidney masks are used for this audit only, never as inputs.",
        "",
    ])

    flagged = [r for r in rows if r["status"] != "PASS"]

    if flagged:
        lines.append("Flagged samples (first 30):")

        for row in flagged[:30]:
            reason = row["error"] or row["notes"]
            lines.append(f"  {row['sample_path']}: {row['status']} - {reason}")

        if len(flagged) > 30:
            lines.append(f"  ... plus {len(flagged) - 30} more in per_sample.csv")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines), flush=True)
    print(f"Reports: {output_root}", flush=True)

    return {
        "overall_status": overall,
        "counts": dict(counts),
        "per_sample_path": per_sample_path,
        "per_kidney_path": per_kidney_path,
        "summary_path": summary_path,
    }
