"""
Read-only audit of patch-local versus full-volume geometric supervision.

This invokes the existing PairedRegistrationDataset to obtain the same
reference-projected US cell positions as training. Alternative candidate CT
patches are evaluated using coordinates only, without loading their intensities.

No training, model inference, splitting, or source-data modifications occur.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ctus.models.markova.markova_supervision_checks import audit_patch_geometry


def _describe(values) -> str:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return "No finite observations"

    return (
        f"n={len(arr)}, min={arr.min():.3f}, "
        f"p05={np.percentile(arr, 5):.3f}, "
        f"median={np.median(arr):.3f}, "
        f"p95={np.percentile(arr, 95):.3f}, max={arr.max():.3f}"
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit_training_dataset_supervision(
    dataset,
    output_dir: str | Path,
    *,
    max_samples: int | None = None,
    progress_every: int = 50,
) -> dict:
    """Audit the existing dataset, without writing or changing source data.

    This read-only audit uses the existing loader's metadata caches to obtain
    the CT shape and *existing* patch-grid locations. They are populated when
    dataset[index] loads. It does not load any alternative candidate CT patch.

    The output is a geometry diagnostic, NOT an anatomical matching metric.
    """

    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be None or a positive integer.")

    if progress_every < 1:
        raise ValueError("progress_every must be positive.")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    limit = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    rows = []
    errors = []

    for index in range(limit):
        try:
            item = dataset[index]
            patient_id = item["metadata"]["patient_id"]

            # These caches are populated by the dataset when loading the item.
            # Access them only to avoid re-reading CT or reconstructing the grid.
            ct_image = dataset._ct_image_cache[patient_id]
            grid = dataset._ct_grid_cache[patient_id]

            candidate_starts = np.asarray(
                [patch["start_voxel"] for patch in grid["patches"]],
                dtype=np.float64,
            )
            result = audit_patch_geometry(
                item,
                ct_shape_ijk=tuple(int(x) for x in ct_image.shape),
                patch_shape_ijk=tuple(int(x) for x in grid["patch_shape"]),
                candidate_patch_starts_ijk=candidate_starts,
            )
            rows.append(result)

        except Exception as exc:
            record = dataset.records[index]
            errors.append({
                "sample_path": record.get("sample_path", ""),
                "kidney_id": record.get("kidney_id", ""),
                "error": f"{type(exc).__name__}: {exc}",
            })

        if (index + 1) % progress_every == 0 or index + 1 == limit:
            print(f"Supervision audit {index + 1}/{limit}: OK={len(rows)}, ERROR={len(errors)}")

    _write_csv(output_dir / "per_sample.csv", rows)
    _write_csv(output_dir / "errors.csv", errors)

    kidney_groups = defaultdict(list)
    for row in rows:
        kidney_groups[row["kidney_id"]].append(row)

    per_kidney = []
    for kidney_id, samples in sorted(kidney_groups.items()):
        per_kidney.append({
            "kidney_id": kidney_id,
            "patient_id": samples[0]["patient_id"],
            "samples": len(samples),
            "median_selected_fraction_of_in_ct": float(np.nanmedian([
                row["selected_fraction_of_in_ct"] for row in samples
            ])),
            "median_greedy_two_fraction_of_in_ct": float(np.nanmedian([
                row["greedy_two_fraction_of_in_ct"] for row in samples
            ])),
            "total_full_ct_cells_outside_selected": sum(
                row["in_ct_but_outside_selected_patch_cells"] for row in samples
            ),
        })
    _write_csv(output_dir / "per_kidney.csv", per_kidney)

    totals = Counter()
    for row in rows:
        for key in (
            "all_us_cells", "valid_us_cells", "ignored_us_cells",
            "selected_patch_membership_mismatches",
            "selected_patch_matched_cells", "patch_local_sink_cells",
            "in_full_ct_cells", "out_of_full_ct_cells",
            "in_ct_but_outside_selected_patch_cells",
        ):
            totals[key] += row[key]

    lines = [
        "Markova CT patch-local supervision diagnostic (read-only)",
        "=" * 58,
        f"Audited: {limit}/{len(dataset)} samples",
        f"Successful: {len(rows)}",
        f"Errors: {len(errors)}",
        f"Patients: {len({row['patient_id'] for row in rows})}",
        f"Kidneys: {len(kidney_groups)}",
        "",
        "Aggregate US descriptor cells:",
    ]
    lines.extend(f"  {name}: {count}" for name, count in totals.items())
    lines.extend([
        "",
        "Coverage of geometrically projected US cells INSIDE the full CT:",
        "  Selected CT patch: " + _describe([
            row["selected_fraction_of_in_ct"] for row in rows
        ]),
        "  Best single candidate CT patch: " + _describe([
            row["best_one_fraction_of_in_ct"] for row in rows
        ]),
        "  Greedy union of 2 patches: " + _describe([
            row["greedy_two_fraction_of_in_ct"] for row in rows
        ]),
        "  Greedy union of 3 patches: " + _describe([
            row["greedy_three_fraction_of_in_ct"] for row in rows
        ]),
        "",
        "Interpretation:",
        "  'Patch-local sink' includes US cells whose CT reference target lies outside",
        "  the selected CT patch. Many may lie inside the COMPLETE CT volume.",
        "  These are NOT proven globally unmatched descriptors.",
        "  Fractions are descriptor-cell geometry only, not anatomical coverage",
        "  or registration accuracy; the landmark-derived reference is approximate.",
        "  Greedy 2/3-patch numbers are heuristic, not guaranteed optimal.",
        "  Alternative patches were checked via metadata, without reading voxels.",
        "  Selected-patch membership mismatches can arise from float32 rounding",
        "  at voxel boundaries; inspect per_sample.csv if the count is nonzero.",
        "  No samples or masks were modified, and no model was trained.",
    ])

    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("Reports:", output_dir)

    return {
        "sample_count": limit,
        "success_count": len(rows),
        "error_count": len(errors),
        "totals": dict(totals),
        "report_dir": output_dir,
    }
