"""
Replay before retraining (.ai_duo/20261125_162034, "step 0"): which US rows drive the wrong poses of
the step-6 model? Evaluation only, on a saved checkpoint, whole CT, frozen match rule and RANSAC.

US in-fan rows are split by in-plane distance to the GT kidney (the training mask, cell centre):
    interior   inside the kidney (distance 0)
    ring       eligible but not interior (0 < distance <= 10 mm)
    far        not eligible (> 10 mm); reported further in bands 10-15, 15-20, > 20 mm
Per frame: accepted rows and rows in the winning RANSAC consensus per group, median match error,
the row-vs-sink margin per group, and the pose with each group removed.

Run from the project root:
    .venv/bin/python scripts/replay_row_groups.py --checkpoint outputs/runs/overfit_701R/model_6b.pt
Output: outputs/runs/overfit_701R/replay_<checkpoint name>.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import overfit_one_kidney as o
from ctus.markova import loss as L
from ctus.markova import matching
from ctus.markova import networks as n
from ctus.markova import sampler as s


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    arguments = parser.parse_args()
    n.deterministic()
    model = n.DescriptorModel().cuda().eval()
    model.load_state_dict(torch.load(arguments.checkpoint, map_location="cuda")["model"])
    kidney = o.Kidney()
    ct = kidney.ct_descriptors(model)
    kidney_pixels = s._kidney_data(o.KIDNEY)[1]
    passes = {"all": 0, "without far": 0, "without far and ring": 0}
    lines = [f"Replay of {arguments.checkpoint} on {o.KIDNEY} (whole CT, frozen match rule; pose gate "
             f"{o.POSE_DEG:g} deg / {o.POSE_MM:g} mm)", "",
             "accepted / in consensus (median match error mm, median row-minus-sink margin) per group; pose deg/mm"]
    for plane, frame in enumerate(kidney.frames):
        fan = frame["in_fan"]
        distance = L.kidney_distance(kidney_pixels[plane])[fan]
        with torch.inference_mode():
            us = model.us(torch.from_numpy(frame["us"])[None, None].cuda())[0].flatten(1).T[torch.from_numpy(fan).cuda()]
            row_log, sink_row_log, column_log = matching.log_probabilities(us, ct, model.alpha)
            best, accepted, _ = matching.match(us, ct, model.alpha)
            margin = (row_log.gather(1, best[:, None])[:, 0] - sink_row_log).cpu().numpy()
        best, accepted = best.cpu().numpy(), accepted.cpu().numpy()
        source, error = kidney.frame_xyz[fan], np.linalg.norm(kidney.centres[best] - frame["truth"][fan], axis=1)
        groups = {"interior": distance == 0, "ring": (distance > 0) & (distance <= 10),
                  "far 10-15": (distance > 10) & (distance <= 15), "far 15-20": (distance > 15) & (distance <= 20),
                  "far >20": distance > 20}
        result = o.ransac(source[accepted], kidney.centres[best[accepted]], best[accepted], plane)
        consensus = np.zeros(len(best), bool)
        if result is not None:
            consensus[np.flatnonzero(accepted)[result["inliers"]]] = True
        parts = []
        for name, mask in groups.items():
            chosen = mask & accepted
            if mask.any():
                parts.append(f"{name} {chosen.sum()}/{(mask & consensus).sum()} "
                             f"({np.median(error[chosen]) if chosen.any() else np.nan:.0f}, "
                             f"{np.median(margin[mask]):+.1f})")
        far = distance > 10
        ring = groups["ring"]
        poses = {}
        for label, keep in (("all", accepted), ("without far", accepted & ~far),
                            ("without far and ring", accepted & ~far & ~ring)):
            r = o.ransac(source[keep], kidney.centres[best[keep]], best[keep], plane)
            angle, shift, ok = o.pose_check(r, frame["frame_to_ct"])
            passes[label] += ok
            poses[label] = f"{angle:.1f}/{shift:.1f}"
        lines.append(f"plane {plane:2}: " + "; ".join(parts))
        lines.append(f"          pose all {poses['all']} | without far {poses['without far']} | "
                     f"without far and ring {poses['without far and ring']}")
    lines += ["", "Frames within the pose gate: " + ", ".join(f"{k} {v}/11" for k, v in passes.items())]
    output = arguments.checkpoint.parent / f"replay_{arguments.checkpoint.stem}.txt"
    output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
