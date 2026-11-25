"""
Pose oracle (build step 3): can 10 mm descriptor cells + our RANSAC reach the success thresholds
when every match is correct? Uses the frozen frames and the reference transform.

For every frame, each US descriptor cell (8 x 8 pixels = 10 x 10 mm, centre inside the fan) is
matched to the CT descriptor cell that the reference transform maps it into, i.e. the best a
perfect network could do on this grid. Up to 128 matches per frame (random, seeded), RANSAC,
then the pose error against the reference:
    rotation error (deg) and displacement at the US kidney centre (GT mask centroid, scoring only)
Success = rotation < 10 deg and displacement < 10 mm (secondary: 15 deg / 20 mm). Failures count.

Budgets: each single frame (11 offsets), 5 frames (-20, -10, 0, +10, +20 mm) and all 11 frames,
fitted in the central frame's coordinates. CT grid phases: 0 and 5 random sub-cell shifts.

Also reported: direct inter-annotator agreement, i.e. how often the Annotator1-fit and the
Annotator2-fit poses of the central frame agree within 10 deg / 10 mm at the kidney centre.

Gate (agreed in advance): >= 90% joint success over all single frames and phases; otherwise the
cell size or the pipeline must be looked at before any network is trained.

Run from the project root:
    .venv/bin/python scripts/pose_oracle.py
Outputs in outputs/pose_oracle/: per_frame.csv, summary.txt; US kidney centres are cached in
outputs/geometry_audit/us_kidney_centres.csv
"""

import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import frames as f
from ctus.markova import geometry as g
from ctus.markova import pose as p

OUTPUT = g.PROJECT_ROOT / "outputs" / "pose_oracle"
CENTRES = g.PROJECT_ROOT / "outputs" / "geometry_audit" / "us_kidney_centres.csv"
FRAMES = g.PROJECT_ROOT / "Data" / "frames_v1"
MATCHES_PER_FRAME = 128
PHASES = 6
FIVE_FRAMES = (1, 3, 5, 7, 9)            # offsets -20, -10, 0, +10, +20 mm
CELL = 8


def us_kidney_centres():
    """GT US mask centroid (world mm) of every kidney, computed once and cached."""
    if CENTRES.exists():
        return {r["kidney"]: np.array([float(r["x"]), float(r["y"]), float(r["z"])]) for r in csv.DictReader(open(CENTRES))}
    centres = {}
    for kidney in g.all_kidneys():
        image = nib.load(g.us_mask_path(kidney))
        voxels = np.argwhere(np.asarray(image.dataobj) > 0).mean(axis=0)
        centres[kidney] = g.apply(image.affine, [voxels])[0]
        print(f"  centre of {kidney}", flush=True)
    with open(CENTRES, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kidney", "x", "y", "z"])
        writer.writerows([[k, *np.round(c, 3)] for k, c in centres.items()])
    return centres


def frame_to_us(pixel_to_world):
    """4x4 from frame coordinates (mm, origin at the frame centre, z along the normal) to US world."""
    matrix = np.eye(4)
    matrix[:3, 0] = pixel_to_world[:3, 0] / f.PIXEL_MM
    matrix[:3, 1] = pixel_to_world[:3, 1] / f.PIXEL_MM
    matrix[:3, 2] = pixel_to_world[:3, 2]
    middle = (f.FRAME_SIZE - 1) / 2
    matrix[:3, 3] = pixel_to_world[:3, :3] @ [middle, middle, 0] + pixel_to_world[:3, 3]
    return matrix


def us_cells(valid):
    """Frame coordinates (mm) of the US descriptor cells whose four central pixels are in the fan."""
    centres = np.arange(f.FRAME_SIZE // CELL) * CELL + (CELL - 1) / 2         # pixel 3.5, 11.5, ...
    rows, columns = np.meshgrid(centres, centres, indexing="ij")
    middle_rows = rows.astype(int)                                             # pixels 3 and 4 of the cell
    inside = valid[middle_rows, columns.astype(int)] & valid[middle_rows + 1, columns.astype(int)] & \
        valid[middle_rows, columns.astype(int) + 1] & valid[middle_rows + 1, columns.astype(int) + 1]
    middle = (f.FRAME_SIZE - 1) / 2
    points = np.column_stack([(columns[inside] - middle) * f.PIXEL_MM, (rows[inside] - middle) * f.PIXEL_MM,
                              np.zeros(inside.sum())])
    return points


def oracle_matches(points_frame, frame_to_ct, ct_affine, ct_shape, phase, rng):
    snapped, ids, inside = g.snap_to_ct_cells(g.apply(frame_to_ct, points_frame), ct_affine, ct_shape, phase)
    keep = np.flatnonzero(inside)
    if len(keep) > MATCHES_PER_FRAME:
        keep = rng.choice(keep, MATCHES_PER_FRAME, replace=False)
    return points_frame[keep], snapped[keep], ids[keep]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    centres = us_kidney_centres()
    rows = []
    agreement = []
    for number, kidney in enumerate(g.all_kidneys(), 1):
        reference = g.reference_transform(kidney)
        data = np.load(FRAMES / f"{kidney}.npz")
        ct_affine, ct_shape = g.ct_grid(kidney)
        to_us = [frame_to_us(m) for m in data["pixel_to_world"]]
        to_ct = [reference @ m for m in to_us]
        central = 5
        centre_in = lambda i: g.apply(np.linalg.inv(to_us[i]), [centres[kidney]])[0]   # kidney centre, frame i coords
        cells = [us_cells(v) for v in data["valid"]]

        # Direct inter-annotator agreement on the central frame
        fits = [g.fit_rigid(g.us_landmarks(kidney, a), g.ct_landmarks(kidney, a)) for a in ("Annotator1", "Annotator2")]
        angle, distance = p.pose_error(fits[0] @ to_us[central], fits[1] @ to_us[central], centre_in(central))
        agreement.append((kidney, angle, distance))

        for phase_number in range(PHASES):
            rng = np.random.default_rng([number, phase_number])
            phase = np.zeros(3) if phase_number == 0 else rng.uniform(0, CELL, 3)
            per_frame = [oracle_matches(cells[i], to_ct[i], ct_affine, ct_shape, phase, rng) for i in range(11)]

            budgets = [(f"single {data['offsets_mm'][i]:+d}", [i], i) for i in range(11)]
            budgets += [("5 frames", list(FIVE_FRAMES), central), ("11 frames", list(range(11)), central)]
            for name, used, home in budgets:
                # all matches in the coordinates of frame `home`
                source = np.vstack([g.apply(np.linalg.inv(to_us[home]) @ to_us[i], per_frame[i][0]) for i in used])
                target = np.vstack([per_frame[i][1] for i in used])
                ids = np.concatenate([per_frame[i][2] for i in used])
                result = p.ransac_pose(source, target, rng, target_ids=ids)
                row = {"kidney": kidney, "phase": phase_number, "budget": name, "matches": len(source),
                       "success": result["success"], "reason": result["reason"]}
                if result["success"]:
                    estimate = p.as_matrix(result["rotation"], result["translation"])
                    row["rotation_deg"], row["centre_mm"] = p.pose_error(estimate, to_ct[home], centre_in(home))
                else:
                    row["rotation_deg"] = row["centre_mm"] = np.inf
                row["joint_10"] = p.success(row["rotation_deg"], row["centre_mm"])
                row["joint_15_20"] = p.success(row["rotation_deg"], row["centre_mm"], 15, 20)
                rows.append(row)
        singles = [r for r in rows if r["kidney"] == kidney and r["budget"].startswith("single")]
        print(f"{number:2}/59 {kidney}: single-frame oracle success {np.mean([r['joint_10'] for r in singles]):.0%}, "
              f"annotators {angle:.1f} deg / {distance:.1f} mm", flush=True)

    with open(OUTPUT / "per_frame.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    def summarise(selected):
        rotation = np.array([r["rotation_deg"] for r in selected])
        centre = np.array([r["centre_mm"] for r in selected])
        fitted = np.isfinite(rotation)
        return (f"n={len(selected):4}  success 10/10 {np.mean([r['joint_10'] for r in selected]):6.1%}   "
                f"15/20 {np.mean([r['joint_15_20'] for r in selected]):6.1%}   pose returned {fitted.mean():6.1%}   "
                f"median {np.median(rotation[fitted]):4.2f} deg / {np.median(centre[fitted]):4.2f} mm   "
                f"95% {np.percentile(rotation[fitted], 95):4.2f} deg / {np.percentile(centre[fitted], 95):4.2f} mm")

    singles = [r for r in rows if r["budget"].startswith("single")]
    single_success = np.mean([r["joint_10"] for r in singles])
    lines = ["Pose oracle: correct matches snapped to 10 mm CT cells, RANSAC, error against the reference.",
             f"{len(g.all_kidneys())} kidneys x {PHASES} grid phases; up to {MATCHES_PER_FRAME} matches per frame.", "",
             "All single frames    " + summarise(singles),
             "Central frame only   " + summarise([r for r in rows if r["budget"] == "single +0"]),
             "5 frames             " + summarise([r for r in rows if r["budget"] == "5 frames"]),
             "11 frames            " + summarise([r for r in rows if r["budget"] == "11 frames"]), "",
             "Single frames by offset:"]
    for offset in f.OFFSETS_MM:
        lines.append(f"  {offset:+3d} mm            " + summarise([r for r in rows if r["budget"] == f"single {offset:+d}"]))
    lines.append("Single frames by grid phase:")
    for phase in range(PHASES):
        lines.append(f"  phase {phase}             " + summarise([r for r in singles if r["phase"] == phase]))
    failed = [r for r in singles if not r["joint_10"]]
    by_kidney = {}
    for r in failed:
        by_kidney[r["kidney"]] = by_kidney.get(r["kidney"], 0) + 1
    lines += ["", "Kidneys with failed single frames (count of 66): " +
              (", ".join(f"{k} {n}" for k, n in sorted(by_kidney.items(), key=lambda x: -x[1])) or "none"),
              "Failure reasons: " + (", ".join(sorted({r['reason'] or 'pose outside threshold' for r in failed})) or "none")]

    angles = np.array([a for _, a, _ in agreement])
    distances = np.array([d for _, _, d in agreement])
    agree = (angles < 10) & (distances < 10)
    lines += ["", "Direct inter-annotator agreement (central frame, Annotator1 fit vs Annotator2 fit):",
              f"  within 10 deg & 10 mm: {agree.sum()}/{len(agree)} kidneys ({agree.mean():.0%}); "
              f"within 15 deg & 20 mm: {((angles < 15) & (distances < 20)).sum()}/{len(agree)}",
              f"  rotation median {np.median(angles):.1f} deg (90% {np.percentile(angles, 90):.1f}); "
              f"centre median {np.median(distances):.1f} mm (90% {np.percentile(distances, 90):.1f})",
              "", f"Gate (>= 90% single-frame success at 10/10): {'PASS' if single_success >= 0.9 else 'FAIL'} "
              f"({single_success:.1%})"]
    (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
