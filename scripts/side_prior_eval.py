"""
Left/right side prior: does knowing WHICH kidney was scanned fix the other-kidney matches?

The side check (scripts/side_check.py) showed that many wrong poses come from matching the
patient's OTHER kidney: every TRUSTED CT shows both kidneys, but the US sweep shows one. At scan
time the sonographer knows which side they scan, so the kidney name's last letter (L/R) is
information we may use. This script uses it at match time only (no retraining):

    1. midline: the centre of the body along world x, from the CT alone
       (mean x of voxels above -500 HU; no landmarks, no masks)
    2. candidates: only CT cells on the scanned kidney's side of that midline
       (left kidney: x < midline, right kidney: x > midline; checked on all 39 patients with both
       kidneys: left pelvis 46-92 mm below the midline, right pelvis 47-97 mm above it)
    3. the frozen match rule and RANSAC, unchanged, over those candidates only

How step 2 is applied: matching.log_probabilities is wrapped so the scores of excluded CT cells
are -inf. Those cells can then never win, and they add nothing to the softmax sums. The rank and
"raw best" diagnostics in evaluate() still use all cells; every pose and match number uses the
restricted set.

Run from the project root (GPU, about 10 min per checkpoint):
    .venv/bin/python -W ignore scripts/side_prior_eval.py --checkpoint outputs/runs/pilot_fold1_paper/model_30k.pt
Output, next to the checkpoint: side_prior_<checkpoint name>.txt, side_prior_<...>_eval.csv,
side_prior_<...>_sweep.csv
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
from ctus.markova import matching
from ctus.markova import networks as n

BODY_HU = -500

_unrestricted_log_probabilities = matching.log_probabilities
_allowed_cells = None              # bool tensor over whole-CT cells, set per kidney; None = all cells


def restricted_log_probabilities(us, ct, alpha):
    """matching.log_probabilities with the excluded CT cells' scores set to -inf."""
    if _allowed_cells is None:
        return _unrestricted_log_probabilities(us, ct, alpha)
    us, ct = us.float(), ct.float()
    logits = (us @ ct.T).masked_fill(~_allowed_cells[None, :], float("-inf"))
    alpha = alpha.float()
    row_norm = torch.logsumexp(torch.cat([logits, alpha.expand(len(us), 1)], dim=1), dim=1)
    column_norm = torch.logsumexp(torch.cat([logits, alpha.expand(1, len(ct))], dim=0), dim=0)
    return logits - row_norm[:, None], alpha - row_norm, logits - column_norm[None, :]


matching.log_probabilities = restricted_log_probabilities


def body_midline_x(kidney):
    """World x of the body centre: mean x of voxels above -500 HU (every 4th voxel per axis)."""
    body = np.argwhere(np.asarray(kidney.volume[::4, ::4, ::4]) > BODY_HU) * 4
    return float(o.g.apply(kidney.affine, [body.mean(axis=0)])[0][0])


def own_side_cells(kidney):
    """Bool (cells,) tensor: True for whole-CT cells on the scanned kidney's side of the midline."""
    midline = body_midline_x(kidney)
    x = kidney.centres[:, 0]
    keep = x < midline if kidney.name[3] == "L" else x > midline
    return torch.from_numpy(keep).cuda(), midline


def main():
    global _allowed_cells
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    checkpoint_path = parser.parse_args().checkpoint
    checkpoint = torch.load(checkpoint_path)
    _, held_out, reference = pilot.split()
    model = n.DescriptorModel(widths=checkpoint.get("widths", n.WIDTHS)).cuda()
    model.load_state_dict(checkpoint["model"])
    output = checkpoint_path.parent / f"side_prior_{checkpoint_path.stem}"
    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)
        Path(f"{output}.txt").write_text("\n".join(lines) + "\n")

    say(f"Side prior on {checkpoint_path} (step {checkpoint['step']}): CT candidates restricted to the "
        f"scanned kidney's side of the body midline")
    say("")
    rows = {"held out": [], "training reference": []}
    sweeps = {"held out": [], "training reference": []}
    evaluations, sweep_rows = [], []
    for name in held_out + reference:
        group = "held out" if name in held_out else "training reference"
        kidney = o.Kidney(name)
        _allowed_cells, midline = own_side_cells(kidney)
        matches = []
        for r in o.evaluate(model, kidney, checkpoint["step"], matches):
            rows[group].append(r)
            evaluations.append({"kidney": name, "group": group, **r})
        sweep = o.sweep_pose(kidney, matches)
        sweeps[group].append(sweep)
        sweep_rows.append({"kidney": name, "group": group, "midline_x_mm": midline,
                           "candidate_share": _allowed_cells.float().mean().item(), **sweep})
        _allowed_cells = None
        del kidney
        torch.cuda.empty_cache()
    o.write_csv(Path(f"{output}_eval.csv"), evaluations)
    o.write_csv(Path(f"{output}_sweep.csv"), sweep_rows)
    for group in rows:
        say(pilot.summarise(rows[group], group))
        say(pilot.sweep_line(sweeps[group], group))
    say("")
    for row in sweep_rows:
        say(f"    {row['kidney']:6} {row['group']:18} multi frame {row['rotation_deg']:6.1f} deg "
            f"{row['displacement_mm']:6.1f} mm ({row['ransac_inliers']} inliers of {row['matches']} matches) | "
            f"midline x {row['midline_x_mm']:+.0f} mm, {row['candidate_share']:.0%} of CT cells kept")


if __name__ == "__main__":
    main()
