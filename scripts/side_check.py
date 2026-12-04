"""
Side check: do the wrong poses come from matching the OTHER kidney in the CT?

Every TRUSTED CT shows both kidneys, but the US sweep shows only one. For each evaluation kidney
of the pilot split (held out + training reference) and a saved checkpoint:

  1. accepted matches of kidney rows (US cells on the kidney, all 11 frames): where does the
     matched CT cell lie?  own kidney / other kidney (within 10 mm of that kidney in the CT mask)
     / elsewhere
  2. multi-frame pose: where does it put the kidney? The true renal pelvis is moved into
     central-frame coordinates with the reference pose and then into CT with the estimated pose;
     its distance to the own and to the other kidney's pelvis landmark is reported.

The CT mask holds both kidneys under one label; each mask voxel is given to the nearer of the two
pelvis landmarks. Ground truth is used here only for this diagnosis, never for the pose.

Run from the project root (GPU, about 10 min):
    .venv/bin/python scripts/side_check.py --checkpoint outputs/runs/pilot_fold1/model_10k.pt
Output: next to the checkpoint, side_<checkpoint name>.txt
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import overfit_one_kidney as o
import pilot
from ctus.markova import geometry as g
from ctus.markova import networks as n
from ctus.markova import pose as p

NEAR_MM = 10.0


def other_side(kidney):
    return kidney[:3] + ("L" if kidney[3] == "R" else "R")


def kidney_trees(kidney):
    """KD-trees of the CT mask voxels (world mm) of the own and the other kidney, and both pelvis landmarks."""
    own_pelvis = g.ct_landmarks(kidney)[g.PELVIS]
    other_pelvis = g.ct_landmarks(other_side(kidney))[g.PELVIS]
    mask = nib.load(g.ct_mask_path(kidney))
    voxels = np.argwhere(np.asarray(mask.dataobj) > 0)
    world = g.apply(mask.affine, voxels)
    closer_to_own = np.linalg.norm(world - own_pelvis, axis=1) < np.linalg.norm(world - other_pelvis, axis=1)
    return cKDTree(world[closer_to_own]), cKDTree(world[~closer_to_own]), own_pelvis, other_pelvis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    checkpoint_path = parser.parse_args().checkpoint
    checkpoint = torch.load(checkpoint_path)
    training, held_out, reference = pilot.split()
    model = n.DescriptorModel(widths=checkpoint.get("widths", n.WIDTHS)).cuda()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    output = checkpoint_path.parent / f"side_{checkpoint_path.stem}.txt"
    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        output.write_text("\n".join(lines) + "\n")

    say(f"Side check of {checkpoint_path}")
    say(f"accepted kidney-row matches land on: own kidney / other kidney / elsewhere (within {NEAR_MM:g} mm of the CT mask)")
    say(f"multi-frame pose: true pelvis moved by the estimated pose, distance to own / other pelvis landmark")
    say("")
    say(f"{'kidney':8} {'group':10} | {'matches':>7} {'own':>5} {'other':>6} {'elsewhere':>9} | "
        f"{'rot deg':>7} {'to own pelvis':>13} {'to other pelvis':>15} | verdict")
    totals = {"held out": np.zeros(3), "reference": np.zeros(3)}
    for name in held_out + reference:
        group = "held out" if name in held_out else "reference"
        kidney = o.Kidney(name)
        own_tree, other_tree, own_pelvis, other_pelvis = kidney_trees(name)
        matches = []
        o.evaluate(model, kidney, checkpoint["step"], matches)

        # 1. kidney rows only: matches whose US cell lies on the kidney
        targets = []
        for plane, points, ct_points, _ in matches:
            frame = kidney.frames[plane]
            on_kidney = {tuple(xyz) for xyz in kidney.frame_xyz[frame["eligible"]]}
            keep = np.array([tuple(xyz) in on_kidney for xyz in points], bool)
            targets.append(ct_points[keep] if len(points) else np.empty((0, 3)))
        targets = np.vstack(targets)
        own = own_tree.query(targets)[0] <= NEAR_MM
        other = (other_tree.query(targets)[0] <= NEAR_MM) & ~own
        counts = np.array([own.sum(), other.sum(), (~own & ~other).sum()])
        totals[group] += counts
        share = counts / max(len(targets), 1)

        # 2. where the multi-frame pose puts the kidney
        sweep = o.sweep_pose(kidney, matches)
        truth = kidney.frames[o.CENTRAL_PLANE]["frame_to_ct"]
        source = np.vstack([kidney.in_central_frame(pl, pts) for pl, pts, _, _ in matches])
        result = o.ransac(source, np.vstack([t for _, _, t, _ in matches]),
                          np.concatenate([i for _, _, _, i in matches]), 0)
        if result is None:
            to_own = to_other = np.nan
            verdict = "no pose"
        else:
            pelvis_in_frame = g.apply(np.linalg.inv(truth), own_pelvis[None])
            placed = g.apply(p.as_matrix(result["rotation"], result["translation"]), pelvis_in_frame)[0]
            to_own, to_other = np.linalg.norm(placed - own_pelvis), np.linalg.norm(placed - other_pelvis)
            verdict = ("right kidney" if to_own <= 25 else "OTHER kidney" if to_other <= 25 else "elsewhere")
        say(f"{name:8} {group:10} | {len(targets):>7} {share[0]:>5.0%} {share[1]:>6.0%} {share[2]:>9.0%} | "
            f"{sweep['rotation_deg']:>7.1f} {to_own:>10.1f} mm {to_other:>12.1f} mm | {verdict}")
        del kidney
        torch.cuda.empty_cache()
    say("")
    for group, counts in totals.items():
        share = counts / max(counts.sum(), 1)
        say(f"{group:10}: {int(counts.sum())} accepted kidney-row matches -> own {share[0]:.0%}, "
            f"other kidney {share[1]:.0%}, elsewhere {share[2]:.0%}")


if __name__ == "__main__":
    main()
