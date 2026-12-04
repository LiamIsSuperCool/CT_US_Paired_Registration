"""
Constant-orientation baseline: how wrong is "always predict the usual orientation"?

A registration method should at least beat a guess that does not look at the images. This
script measures that guess for the rotation part of the pose.

Definition
----------
  pose of a kidney   the ground-truth rotation of its US frames in CT world coordinates:
                     the 3x3 rotation of  reference_transform(kidney) @ frame_to_us(central plane)
                     (frame axes: x lateral, y depth, z elevation). The 11 planes of a kidney are
                     parallel, so every frame of the kidney, and its multi-frame pose (the pose of
                     the central frame), have this same rotation: one number per kidney covers
                     single frame and multi frame alike.
  the guess          for kidney K: the mean rotation of all OTHER PATIENTS' kidneys of the SAME
                     SIDE (left or right), over all 59 TRUSTED kidneys of all folds
                     (leave one patient out: K's own patient is never in the mean).
                     Mean rotation = scipy's Rotation.mean(): the rotation that minimises the sum
                     of squared chordal distances to the given rotations (computed from the
                     quaternions; equal weights).
  baseline error     the angle (degrees) of the rotation between the guess and K's true rotation
                     (the same angle as pose.pose_error reports for a predicted pose).
All TRUSTED CTs share one axis-aligned orientation (checked in scripts/build_ct_cache.py), so
rotations in CT world coordinates can be compared across patients.

Not covered: translation (a constant position has no agreed reference point across CTs).
For scale: a uniformly random rotation is wrong by 132 degrees in the median (126 on average);
180 is the maximum.

Run from the project root (CPU, a few seconds):
    .venv/bin/python -W ignore scripts/constant_baseline.py
Output: outputs/constant_baseline.csv, one row per kidney:
    kidney, side, fold, group (held out / training reference / training / outer test fold 1, as
    in scripts/pilot.py), others_in_mean, baseline_rotation_deg
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pilot
from ctus.markova import geometry as g
from ctus.markova import sampler as s

CENTRAL_PLANE = 5
OUTPUT = g.PROJECT_ROOT / "outputs" / "constant_baseline.csv"


def frame_rotation(kidney):
    """Ground-truth rotation (3x3) of the kidney's frames in CT world coordinates."""
    pixel_to_world = np.load(s.FRAMES / f"{kidney}.npz")["pixel_to_world"][CENTRAL_PLANE]
    return (g.reference_transform(kidney) @ s.frame_to_us(pixel_to_world))[:3, :3]


def angle_between(first, second):
    return float(g.rotation_angle_degrees(first @ second.T))


def baseline_errors(rotations):
    """{kidney: (error in degrees, number of kidneys in the mean)} for {kidney: rotation}."""
    errors = {}
    for kidney, rotation in rotations.items():
        others = [r for other, r in rotations.items() if other[-1] == kidney[-1] and other[:3] != kidney[:3]]
        guess = Rotation.from_matrix(np.array(others)).mean().as_matrix()
        errors[kidney] = (angle_between(guess, rotation), len(others))
    return errors


def main():
    folds = g.read_folds()
    fold_of = {kidney: fold for fold, kidneys in folds.items() for kidney in kidneys}
    _, held_out, reference = pilot.split()

    def group(kidney):
        if kidney in held_out:
            return "held out"
        if kidney in reference:
            return "training reference"
        return "outer test fold 1" if fold_of[kidney] == pilot.OUTER_TEST_FOLD else "training"

    errors = baseline_errors({kidney: frame_rotation(kidney) for kidney in g.all_kidneys()})
    rows = [{"kidney": kidney, "side": kidney[-1], "fold": fold_of[kidney], "group": group(kidney),
             "others_in_mean": count, "baseline_rotation_deg": round(error, 2)}
            for kidney, (error, count) in sorted(errors.items())]
    with open(OUTPUT, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def line(label, selected):
        values = np.array([r["baseline_rotation_deg"] for r in selected])
        return (f"  {label:34} {len(values):2d} kidneys: median {np.median(values):5.1f} deg, mean {values.mean():5.1f}, "
                f"within 25 deg {np.mean(values < 25):4.0%}, over 90 deg {np.mean(values > 90):4.0%}")

    print("Constant-orientation baseline (same-side mean of the other patients; rotation error in degrees)")
    print(line("all left kidneys", [r for r in rows if r["side"] == "L"]))
    print(line("all right kidneys", [r for r in rows if r["side"] == "R"]))
    print(line("all kidneys", rows))
    for name in ("held out", "training reference", "outer test fold 1"):
        selected = [r for r in rows if r["group"] == name]
        print(line(f"pilot group: {name}", selected))
        print(f"  {'':34} " + ", ".join(f"{r['kidney']} {r['baseline_rotation_deg']:.0f}" for r in selected))
    print(f"Wrote {OUTPUT.relative_to(g.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
