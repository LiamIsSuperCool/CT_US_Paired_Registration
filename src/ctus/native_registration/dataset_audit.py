"""
Read-only geometry audit for the 1,180 generated US / native CT pairs.

This audit uses the existing single-pair loader. It never resamples CT,
loads CT voxel intensities, or modifies generated ultrasound data.

Reports are written to a separate output directory.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from .pair import load_registration_pair, validate_registration_pair


REQUIRED_MANIFEST_COLUMNS = {
    "sample_path",
    "kidney_id",
    "patient_id",
    "category",
    "pixel_spacing_mm",
    "mask_pixels",
    "mask_fraction",
    "kidney_area_mm2",
    "volume_fraction",
}

DEFAULT_CATEGORY_COUNTS = {
    "landmark_guided": 10,
    "anatomical": 10,
}


def _describe(values):
    """
    Return descriptive statistics without treating repeated slices as kidneys.
    """

    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]

    if array.size == 0:
        return "not available"

    return (
        f"n={array.size}, min={array.min():.3f}, "
        f"median={np.median(array):.3f}, "
        f"p95={np.percentile(array, 95):.3f}, "
        f"max={array.max():.3f}"
    )


def _write_csv(path, rows, fieldnames):
    """
    Write a CSV with stable columns, including when all rows failed.
    """

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_manifest(manifest_path):
    """
    Load manifest rows and check its required schema.
    """

    with manifest_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_MANIFEST_COLUMNS - columns

        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        return list(reader)


def _safe_sample_path(dataset_dir, sample_name):
    """
    Resolve a manifest path without permitting escape from the dataset.
    """

    relative = Path(sample_name)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe sample path: {sample_name}")

    resolved = (dataset_dir / relative).resolve()

    if not resolved.is_relative_to(dataset_dir):
        raise ValueError(f"Sample path leaves dataset directory: {sample_name}")

    return resolved


def _corners_inside_ct(pair):
    """
    Check all four US frame corners against the native CT voxel bounds.

    Because the pixel-to-CT mapping is affine and the CT voxel domain is
    convex, all corners inside implies the entire rectangular frame is inside.
    The converse is not true: a frame corner may be outside while the kidney
    and other important pixels remain inside.
    """

    height, width = pair["us_image"].shape

    corners = np.array(
        [
            [0, 0, 0],
            [width - 1, 0, 0],
            [width - 1, height - 1, 0],
            [0, height - 1, 0],
        ],
        dtype=np.float64,
    )

    mapped = nib.affines.apply_affine(pair["reference_pixel_to_ct_voxel"], corners, )

    last_voxel = np.asarray(pair["ct_shape_ijk"]) - 1

    return bool(np.all((mapped >= -1e-6) & (mapped <= last_voxel + 1e-6)))


def _audit_one_sample(record, sample_path, trusted_root, sample_stride, expected_shape):
    """
    Audit one NPZ using the same reference and geometry as the pair loader.
    """

    issues = []
    notes = []

    pair = load_registration_pair(sample_path, trusted_root)
    geometry = validate_registration_pair(pair, sample_stride=sample_stride)

    kidney_id = record["kidney_id"]
    patient_id = record["patient_id"]
    category = record["category"]

    if kidney_id != pair["kidney_id"]:
        issues.append("Manifest kidney ID disagrees with NPZ")

    if patient_id != pair["patient_id"]:
        issues.append("Manifest patient ID disagrees with NPZ")

    if category not in DEFAULT_CATEGORY_COUNTS:
        issues.append("Unexpected ultrasound category")

    if not sample_path.name.startswith(f"{kidney_id}_{category}_"):
        issues.append("Filename does not match manifest kidney/category")

    if pair["us_image"].shape != expected_shape:
        issues.append("Unexpected ultrasound image shape")

    if not geometry["numerical_geometry_pass"]:
        issues.append("Coordinate transformation consistency FAILED")

    us_mask = pair["us_mask_qc_only"]
    us_valid = pair["us_inside_volume"]
    spacing = pair["us_pixel_spacing_mm"]

    mask_pixels = int(us_mask.sum())
    mask_fraction = float(us_mask.mean())
    volume_fraction = float(us_valid.mean())
    kidney_area_mm2 = mask_pixels * spacing**2

    if mask_pixels == 0:
        issues.append("Kidney segmentation mask is empty")

    if np.any(us_mask & ~us_valid):
        issues.append("Kidney mask includes pixels outside US source volume")

    # Numerical manifest comparisons allow the generator's saved rounding.
    comparisons = {
        "pixel_spacing_mm": (spacing, 1e-6),
        "mask_pixels": (mask_pixels, 0),
        "mask_fraction": (mask_fraction, 2e-6),
        "kidney_area_mm2": (kidney_area_mm2, 2e-3),
        "volume_fraction": (volume_fraction, 2e-6),
    }

    for field, (actual, tolerance) in comparisons.items():
        expected = float(record[field])

        if not np.isclose(actual, expected, rtol=0, atol=tolerance):
            issues.append(f"Manifest {field} differs from NPZ")

    all_corners_inside = _corners_inside_ct(pair)
    sampled_fraction_inside_ct = geometry["sampled_fraction_inside_ct"]
    sampled_mask_fraction_inside_ct = geometry["sampled_kidney_mask_fraction_inside_ct"]

    if not all_corners_inside:
        notes.append("Some frame corners map outside the CT")

    if sampled_fraction_inside_ct < 1.0:
        notes.append("Some sampled US pixels map outside the CT")

    if (sampled_mask_fraction_inside_ct is not None and sampled_mask_fraction_inside_ct < 1.0):
        notes.append("Some sampled kidney pixels map outside the CT")

    return {
        "status": "ERROR" if issues else "REVIEW" if notes else "PASS",
        "errors": " | ".join(issues),
        "review_notes": " | ".join(notes),
        "us_height": pair["us_image"].shape[0],
        "us_width": pair["us_image"].shape[1],
        "us_pixel_spacing_mm": spacing,
        "kidney_mask_pixels": mask_pixels,
        "kidney_area_mm2": round(kidney_area_mm2, 3),
        "us_source_volume_fraction": round(volume_fraction, 6),
        "all_frame_corners_inside_ct": all_corners_inside,
        "sampled_fraction_inside_ct": sampled_fraction_inside_ct,
        "sampled_mask_fraction_inside_ct": sampled_mask_fraction_inside_ct,
        "sampled_pixel_count": geometry["sampled_pixels"],
        "max_matrix_chain_error_mm": geometry["max_matrix_chain_error_mm"],
        "max_ct_world_roundtrip_error_mm": geometry["max_ct_world_roundtrip_error_mm"],
        "max_frame_chain_error_mm": geometry["max_frame_chain_error_mm"],
        "reference_surface_rms_mm": geometry["reference_surface_rms_mm"],
        "reference_pelvis_tre_mm": geometry["reference_pelvis_tre_mm"],
        "ct_shape_ijk": "x".join(map(str, pair["ct_shape_ijk"])),
        "ct_spacing_ijk_mm": ",".join(f"{value:.6f}" for value in pair["ct_spacing_ijk_mm"]),
    }

def audit_dataset(generated_root, trusted_root, output_root, *, sample_stride=16, expected_total=1180, expected_kidneys=59, expected_patients=48, category_counts=None, expected_shape=(256, 256), progress_every=50,):
    """
    Audit every sample listed in the generated-US manifest.

    Missing or malformed samples become ERROR rows instead of stopping the
    entire audit. Dataset-level completeness problems appear in the summary.

    Returns a dict containing report paths, counts, and overall status.
    """

    generated_root = Path(generated_root).expanduser().resolve()
    trusted_root = Path(trusted_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()

    if not generated_root.is_dir() or not trusted_root.is_dir():
        raise FileNotFoundError("Generated US or TRUSTED directory was not found")

    if not isinstance(sample_stride, int) or sample_stride < 1:
        raise ValueError("sample_stride must be a positive integer")

    # Never put reports inside either source dataset.
    for source_root in (generated_root, trusted_root):
        if output_root.is_relative_to(source_root):
            raise ValueError("The audit output directory must be outside the source datasets")

    if category_counts is None:
        category_counts = DEFAULT_CATEGORY_COUNTS.copy()

    manifest_path = generated_root / "manifest.csv"
    records = _read_manifest(manifest_path)
    output_root.mkdir(parents=True, exist_ok=True)

    sample_rows = []
    seen_paths = set()
    global_issues = []
    manifest_paths = set()

    for index, record in enumerate(records, start=1):
        relative_path = record["sample_path"]

        result = {
            "sample_path": relative_path,
            "kidney_id": record["kidney_id"],
            "patient_id": record["patient_id"],
            "category": record["category"],
        }

        try:
            sample_path = _safe_sample_path(generated_root, relative_path)
            manifest_paths.add(sample_path)

            if sample_path in seen_paths:
                raise ValueError("Duplicate sample path in manifest")

            seen_paths.add(sample_path)

            result.update(_audit_one_sample(record, sample_path, trusted_root, sample_stride, expected_shape,))

        except Exception as exc:
            # Preserve the rest of the report even when one NPZ is damaged.
            result.update(status="ERROR", errors=f"{type(exc).__name__}: {exc}", review_notes="",)

        sample_rows.append(result)

        if progress_every and (index % progress_every == 0 or index == len(records)):
            counts = Counter(row["status"] for row in sample_rows)
            print(f"Audited {index}/{len(records)} samples PASS={counts['PASS']}, REVIEW={counts['REVIEW']} ERROR={counts['ERROR']})", flush=True,)

    # Check manifest completeness separately from individual sample validity.
    actual_files = {path.resolve() for path in generated_root.rglob("*.npz")}
    orphan_files = actual_files - manifest_paths
    missing_files = manifest_paths - actual_files

    if len(records) != expected_total:
        global_issues.append(f"Expected {expected_total} manifest rows, found {len(records)}")

    if len(manifest_paths) != len(records):
        global_issues.append("Manifest contains duplicate or invalid sample paths")

    if orphan_files:
        global_issues.append(f"{len(orphan_files)} NPZ files absent from manifest")

    if missing_files:
        global_issues.append(f"{len(missing_files)} manifest NPZ files are missing")

    kidneys = {row["kidney_id"] for row in records}
    patients = {row["patient_id"] for row in records}

    if len(kidneys) != expected_kidneys:
        global_issues.append(
            f"Expected {expected_kidneys} kidneys, found {len(kidneys)}"
        )

    if len(patients) != expected_patients:
        global_issues.append(f"Expected {expected_patients} patients, found {len(patients)}")

    # Each kidney should have ten slices in each of the two categories.
    actual_categories = Counter((row["kidney_id"], row["category"]) for row in records)

    for kidney in sorted(kidneys):
        for category, expected_count in category_counts.items():
            actual_count = actual_categories[(kidney, category)]

            if actual_count != expected_count:
                global_issues.append(f"{kidney} {category}: expected {expected_count}, found {actual_count}")

    unexpected_categories = sorted({row["category"] for row in records} - set(category_counts))

    if unexpected_categories:
        global_issues.append(f"Unexpected categories: {', '.join(unexpected_categories)}")

    # Summarize independent kidney-level quality, without multiplying the
    # reference registration sample count by twenty.
    rows_by_kidney = defaultdict(list)

    for row in sample_rows:
        rows_by_kidney[row["kidney_id"]].append(row)

    kidney_rows = []

    for kidney, rows in sorted(rows_by_kidney.items()):
        counts = Counter(row["status"] for row in rows)
        successful_loads = [row for row in rows if "reference_pelvis_tre_mm" in row]

        reference = successful_loads[0] if successful_loads else {}
        sampled_coverages = [row["sampled_fraction_inside_ct"] for row in successful_loads]

        kidney_rows.append(
            {
                "kidney_id": kidney,
                "patient_id": kidney[:3],
                "samples": len(rows),
                "pass": counts["PASS"],
                "review": counts["REVIEW"],
                "error": counts["ERROR"],
                "reference_surface_rms_mm": reference.get("reference_surface_rms_mm", ""),
                "reference_pelvis_tre_mm": reference.get("reference_pelvis_tre_mm", ""),
                "min_sampled_fraction_inside_ct": (min(sampled_coverages) if sampled_coverages else ""),
            }
        )

    sample_statuses = Counter(row["status"] for row in sample_rows)
    pelvis_tre = [row["reference_pelvis_tre_mm"] for row in kidney_rows if row["reference_pelvis_tre_mm"] != ""]
    surface_rms = [row["reference_surface_rms_mm"] for row in kidney_rows if row["reference_surface_rms_mm"] != ""]
    sample_ct_coverage = [row["sampled_fraction_inside_ct"] for row in sample_rows if "sampled_fraction_inside_ct" in row]

    all_clear = not global_issues and sample_statuses["ERROR"] == 0
    status = "PASS" if all_clear and sample_statuses["REVIEW"] == 0 else ("REVIEW" if all_clear else "FAIL")

    lines = [
        "Native-registration dataset-wide geometry audit",
        "=============================================",
        f"Overall status: {status}",
        f"Manifest: {manifest_path}",
        f"US samples in manifest: {len(records)}",
        f"Unique kidneys: {len(kidneys)}",
        f"Unique patients: {len(patients)}",
        f"Sampling stride for CT coverage: {sample_stride} pixels",
        "",
        "Sample status:",
        f"  PASS: {sample_statuses['PASS']}",
        f"  REVIEW: {sample_statuses['REVIEW']}",
        f"  ERROR: {sample_statuses['ERROR']}",
        "",
        "CT coverage (fraction of subsampled US pixels):",
        f"  {_describe(sample_ct_coverage)}",
        "",
        "Landmark-derived rigid reference (one result per kidney):",
        f"  Surface RMS (mm): {_describe(surface_rms)}",
        f"  Held-out pelvis TRE (mm): {_describe(pelvis_tre)}",
        "",
        "Important: transformation-chain accuracy checks internal consistency,",
        "not anatomical registration accuracy. Landmark fits are approximate.",
        "Coverage is sampled; corner coverage is checked separately per frame.",
        "Kidney masks and landmark data are QC-only, not model inputs.",
        "",
        "Dataset-level issues:",
    ]

    lines.extend(f"  - {issue}" for issue in global_issues)

    if not global_issues:
        lines.append("  None")

    problematic = [row for row in sample_rows if row["status"] != "PASS"]
    lines += ["", f"Samples requiring review: {len(problematic)}"]

    for row in problematic[:30]:
        reason = row.get("errors") or row.get("review_notes") or "Unspecified"
        lines.append(f"  {row['sample_path']}: {reason}")

    if len(problematic) > 30:
        lines.append(f"  ... plus {len(problematic) - 30} others in per_sample.csv")

    sample_fields = [
        "sample_path", "kidney_id", "patient_id", "category", "status",
        "errors", "review_notes", "us_height", "us_width",
        "us_pixel_spacing_mm", "kidney_mask_pixels", "kidney_area_mm2",
        "us_source_volume_fraction", "all_frame_corners_inside_ct",
        "sampled_fraction_inside_ct", "sampled_mask_fraction_inside_ct",
        "sampled_pixel_count", "max_matrix_chain_error_mm",
        "max_ct_world_roundtrip_error_mm", "max_frame_chain_error_mm",
        "reference_surface_rms_mm", "reference_pelvis_tre_mm",
        "ct_shape_ijk", "ct_spacing_ijk_mm",
    ]

    kidney_fields = [
        "kidney_id", "patient_id", "samples", "pass", "review", "error",
        "reference_surface_rms_mm", "reference_pelvis_tre_mm",
        "min_sampled_fraction_inside_ct",
    ]

    sample_csv = output_root / "per_sample.csv"
    kidney_csv = output_root / "per_kidney.csv"
    summary_txt = output_root / "summary.txt"
    settings_json = output_root / "audit_settings.json"

    _write_csv(sample_csv, sample_rows, sample_fields)
    _write_csv(kidney_csv, kidney_rows, kidney_fields)
    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    settings_json.write_text(
        json.dumps(
            {
                "generated_root": str(generated_root),
                "trusted_root": str(trusted_root),
                "expected_total": expected_total,
                "expected_kidneys": expected_kidneys,
                "expected_patients": expected_patients,
                "category_counts": category_counts,
                "expected_shape": list(expected_shape),
                "sample_stride": sample_stride,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n" + "\n".join(lines[:22]))
    print(f"\nReports saved to: {output_root}")

    return {
        "status": status,
        "total_samples": len(records),
        "sample_statuses": dict(sample_statuses),
        "global_issues": global_issues,
        "sample_csv": sample_csv,
        "kidney_csv": kidney_csv,
        "summary_txt": summary_txt,
        "settings_json": settings_json,
    }
