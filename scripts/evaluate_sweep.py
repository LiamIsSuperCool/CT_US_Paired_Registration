"""
Multi-frame evaluation of a saved pilot checkpoint (paper section 2.3, "Multiple frames").

For each evaluation kidney of the pilot split (held out + training reference):
  single frame : RANSAC on each frame's own accepted matches (as in the pilot), one pose per frame
  multi frame  : the accepted matches of all 11 frames, moved into the central frame's coordinates
                 with the US tracking (no ground truth), go into ONE RANSAC -> one pose per kidney
  oracle sweep : the same with perfect cell matches (upper limit; must pass on every kidney)
Pose success at 10 deg / 10 mm and 15 deg / 20 mm, displacement at the (central) frame centre.
Nothing is trained or tuned; the whole CT is the search space.

Run from the project root (GPU, about 10 min):
    .venv/bin/python scripts/evaluate_sweep.py --checkpoint outputs/runs/pilot_fold1/model_10k.pt
Output: next to the checkpoint, sweep_<checkpoint name>.csv and sweep_<checkpoint name>.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import overfit_one_kidney as o
import pilot
from ctus.markova import geometry as g
from ctus.markova import networks as n
from ctus.markova import pose as p


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    checkpoint_path = parser.parse_args().checkpoint
    checkpoint = torch.load(checkpoint_path)
    training, held_out, reference = pilot.split()
    assert sorted(training) == sorted(checkpoint["training_kidneys"]), "checkpoint was not trained on the pilot split"
    model = n.DescriptorModel(widths=checkpoint.get("widths", n.WIDTHS)).cuda()
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output = checkpoint_path.parent / f"sweep_{checkpoint_path.stem}"
    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        output.with_suffix(".txt").write_text("\n".join(lines) + "\n")

    say(f"Multi-frame evaluation of {checkpoint_path} (step {checkpoint['step']})")
    say(f"{'kidney':8} {'group':10} | {'single frame 10/10':>18} {'15/20':>6} | {'multi frame: matches':>20} "
        f"{'inliers':>7} {'rot deg':>8} {'disp mm':>8} {'10/10':>5} {'15/20':>5} | {'oracle sweep':>12}")
    rows = []
    for name in held_out + reference:
        kidney = o.Kidney(name)
        oracle = o.oracle_sweep(kidney)
        matches = []
        frames = [r for r in o.evaluate(model, kidney, checkpoint["step"], matches) if r["eligible"] > 0]
        sweep = o.sweep_pose(kidney, matches)
        single10 = sum(r["rotation_deg"] <= 10 and r["displacement_mm"] <= 10 for r in frames)
        single15 = sum(r["rotation_deg"] <= 15 and r["displacement_mm"] <= 20 for r in frames)
        group = "held out" if name in held_out else "reference"
        rows.append({"kidney": name, "group": group, "kidney_frames": len(frames),
                     "single_10_10": single10, "single_15_20": single15, **sweep,
                     "oracle_rotation_deg": oracle["rotation_deg"], "oracle_displacement_mm": oracle["displacement_mm"],
                     "oracle_pass": oracle["pose_10_10"]})
        say(f"{name:8} {group:10} | {f'{single10}/{len(frames)}':>18} {f'{single15}/{len(frames)}':>6} | "
            f"{sweep['matches']:>20} {sweep['ransac_inliers']:>7} {sweep['rotation_deg']:>8.1f} "
            f"{sweep['displacement_mm']:>8.1f} {'yes' if sweep['pose_10_10'] else 'no':>5} "
            f"{'yes' if sweep['pose_15_20'] else 'no':>5} | "
            f"{oracle['rotation_deg']:>4.1f} deg {oracle['displacement_mm']:>4.1f} mm")
        del kidney
        torch.cuda.empty_cache()
    o.write_csv(output.with_suffix(".csv"), rows)

    say("")
    say("Paper metrics (Markova Tables 1-2, initial pose), multi frame, one pose per kidney:")
    for group in ("held out", "reference"):
        part = [r for r in rows if r["group"] == group]
        frames = sum(r["kidney_frames"] for r in part)
        say(f"  {group:10}: {p.paper_metrics_line([r['rotation_deg'] for r in part], [r['displacement_mm'] for r in part])}")
        say(f"  {'':10}  secondary: single frame 10/10 {sum(r['single_10_10'] for r in part)}/{frames}, "
            f"15/20 {sum(r['single_15_20'] for r in part)}/{frames} | multi frame 10/10 "
            f"{sum(r['pose_10_10'] for r in part)}/{len(part)}, 15/20 {sum(r['pose_15_20'] for r in part)}/{len(part)} "
            f"kidneys | oracle sweep {sum(r['oracle_pass'] for r in part)}/{len(part)}")


if __name__ == "__main__":
    main()
