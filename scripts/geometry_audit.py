"""
Geometry audit (build step 1): check coordinate conventions and measure how good the
US -> CT reference transform is, for all 59 TRUSTED kidneys.

Reference = rigid fit on the 6 surface landmarks (GT annotations); the pelvis is held out.

Per kidney it reports:
  pelvis_in_us_mask, pelvis_in_ct_mask   convention check: landmarks map into the images as stored
  shipped_vs_ours_mm      largest difference between the dataset's own initial transform and our
                          3-landmark similarity fit (same landmarks #3-#5), applied to the landmarks
  fit_rms_mm              RMS residual of the rigid fit on the 6 surface landmarks
  loo_tre_mm              leave-one-out error: fit on 5 surface landmarks, error at the 6th (mean)
  pelvis_tre_mm           error at the pelvis (never used in the fit)
  similarity_scale        isotropic scale of a 6-landmark similarity fit (1 = same size)
  scale_floor_mm          |scale - 1| x largest kidney radius: what a rigid fit cannot absorb
  annotators_mm, annotators_deg
                          rigid fit from Annotator1 vs Annotator2 landmarks, compared at the
                          US kidney centre (displacement) and as a rotation angle
  surface_mm              mean surface distance, US kidney mesh mapped into CT vs CT kidney mesh
  icp_surface_mm, icp_pelvis_tre_mm, icp_change_mm
                          the same after rigid ICP started from the reference (diagnostic only),
                          and how far ICP moved the kidney centre

Run from the project root:
    .venv/bin/python scripts/geometry_audit.py
Output: outputs/geometry_audit/per_kidney.csv and summary.txt
"""

import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import geometry as g

OUTPUT = g.PROJECT_ROOT / "outputs" / "geometry_audit"
MESH_POINTS = 5000          # mesh vertices used for ICP and surface distances


def point_in_mask(mask_path, point):
    image = nib.load(mask_path)
    voxel = np.round(g.world_to_voxel(image.affine, [point])[0]).astype(int)
    if np.any(voxel < 0) or np.any(voxel >= image.shape):
        return False
    return bool(np.asarray(image.dataobj[voxel[0], voxel[1], voxel[2]]) > 0)


def subsample(points, count, seed=0):
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), min(count, len(points)), replace=False)]


def compare_transforms(first, second, at_point):
    """Displacement (mm) at a point and the rotation angle (deg) between two transforms."""
    displacement = np.linalg.norm(g.apply(first, [at_point]) - g.apply(second, [at_point]))
    angle = g.rotation_angle_degrees(first[:3, :3] @ second[:3, :3].T)
    return displacement, angle


def audit_kidney(kidney):
    us, ct = g.us_landmarks(kidney), g.ct_landmarks(kidney)
    us_mesh = subsample(g.us_mesh(kidney), MESH_POINTS)
    ct_mesh = subsample(g.ct_mesh(kidney), 4 * MESH_POINTS, seed=1)
    centre = us_mesh.mean(axis=0)
    row = {"kidney": kidney}

    # Conventions
    row["pelvis_in_us_mask"] = point_in_mask(g.us_mask_path(kidney), us[g.PELVIS])
    row["pelvis_in_ct_mask"] = point_in_mask(g.ct_mask_path(kidney), ct[g.PELVIS])
    ours = g.fit_similarity(us, ct, g.TRUSTED_INIT)
    row["shipped_vs_ours_mm"] = np.abs(g.apply(g.trusted_initial_transform(kidney), us) - g.apply(ours, us)).max()

    # Reference transform and its errors
    reference = g.fit_rigid(us, ct)
    residuals = np.linalg.norm(g.apply(reference, us[list(g.SURFACE)]) - ct[list(g.SURFACE)], axis=1)
    row["fit_rms_mm"] = np.sqrt(np.mean(residuals ** 2))
    leave_one_out = []
    for left_out in g.SURFACE:
        others = [i for i in g.SURFACE if i != left_out]
        fit = g.fit_rigid(us, ct, others)
        leave_one_out.append(np.linalg.norm(g.apply(fit, us[[left_out]]) - ct[[left_out]]))
    row["loo_tre_mm"] = np.mean(leave_one_out)
    row["pelvis_tre_mm"] = np.linalg.norm(g.apply(reference, us[[g.PELVIS]]) - ct[[g.PELVIS]])

    # Size difference between the modalities
    scale = g.scale_of(g.fit_similarity(us, ct))[0]
    row["similarity_scale"] = scale
    row["scale_floor_mm"] = abs(scale - 1) * np.linalg.norm(us_mesh - centre, axis=1).max()

    # Annotator agreement
    by_annotator = [g.fit_rigid(g.us_landmarks(kidney, a), g.ct_landmarks(kidney, a))
                    for a in ("Annotator1", "Annotator2")]
    row["annotators_mm"], row["annotators_deg"] = compare_transforms(*by_annotator, centre)

    # Surfaces, and rigid ICP as a diagnostic
    row["surface_mm"] = g.surface_distance(g.apply(reference, us_mesh), ct_mesh)
    refined = g.rigid_icp(us_mesh, ct_mesh, reference)
    row["icp_surface_mm"] = g.surface_distance(g.apply(refined, us_mesh), ct_mesh)
    row["icp_pelvis_tre_mm"] = np.linalg.norm(g.apply(refined, us[[g.PELVIS]]) - ct[[g.PELVIS]])
    row["icp_change_mm"], row["icp_change_deg"] = compare_transforms(refined, reference, centre)
    return row


def summary_line(name, values, unit=""):
    values = np.asarray(values, dtype=float)
    return (f"{name:28} median {np.median(values):7.2f}{unit}   mean {values.mean():7.2f}{unit}   "
            f"90% {np.percentile(values, 90):7.2f}{unit}   max {values.max():7.2f}{unit}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, kidney in enumerate(g.all_kidneys(), 1):
        rows.append(audit_kidney(kidney))
        r = rows[-1]
        print(f"{number:2}/59 {kidney}: pelvis TRE {r['pelvis_tre_mm']:5.1f} mm, fit RMS {r['fit_rms_mm']:4.1f} mm, "
              f"scale {r['similarity_scale']:.3f}", flush=True)

    with open(OUTPUT / "per_kidney.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    column = lambda key: [r[key] for r in rows]
    lines = [
        f"Geometry audit, {len(rows)} kidneys. Reference = rigid fit on the 6 GT surface landmarks.",
        "",
        "Conventions",
        f"  pelvis inside the US mask: {sum(column('pelvis_in_us_mask'))}/{len(rows)}, "
        f"inside the CT mask: {sum(column('pelvis_in_ct_mask'))}/{len(rows)}",
        "  " + summary_line("shipped vs our similarity fit", column("shipped_vs_ours_mm"), " mm"),
        "",
        "Reference transform error",
        "  " + summary_line("fit RMS (6 surface points)", column("fit_rms_mm"), " mm"),
        "  " + summary_line("leave-one-out surface TRE", column("loo_tre_mm"), " mm"),
        "  " + summary_line("pelvis TRE (held out)", column("pelvis_tre_mm"), " mm"),
        "  " + summary_line("annotator 1 vs 2 at centre", column("annotators_mm"), " mm"),
        "  " + summary_line("annotator 1 vs 2 rotation", column("annotators_deg"), " deg"),
        "",
        "Size difference US vs CT (6-point similarity fit)",
        "  " + summary_line("scale", column("similarity_scale")),
        "  " + summary_line("scale floor at kidney poles", column("scale_floor_mm"), " mm"),
        "",
        "Surfaces and rigid ICP (diagnostic)",
        "  " + summary_line("surface distance, reference", column("surface_mm"), " mm"),
        "  " + summary_line("surface distance, after ICP", column("icp_surface_mm"), " mm"),
        "  " + summary_line("pelvis TRE after ICP", column("icp_pelvis_tre_mm"), " mm"),
        "  " + summary_line("ICP moved the centre by", column("icp_change_mm"), " mm"),
        "  " + summary_line("ICP rotated by", column("icp_change_deg"), " deg"),
        "",
        "Worst 5 kidneys by pelvis TRE: " + ", ".join(
            f"{r['kidney']} {r['pelvis_tre_mm']:.1f} mm" for r in sorted(rows, key=lambda r: -r["pelvis_tre_mm"])[:5]),
        "For context: TRUSTED landmark #1 annotation error is about 1.8 mm (CT) and 2.2 mm (US);",
        "their best refined registrations reach about 3.2-4.9 mm pelvis TRE (TRUSTED paper, Table 4).",
    ]
    (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
