"""
Build step 4d (data part): kidney pixels of every frozen frame (from the GT US mask; training
supervision only, never a network input), plus two audits.

  1. Frames with no eligible (kidney + 10 mm) US cells: if more than 1% of the 649, investigate.
  2. Target spread on real positive pairs (every in-fan cell mapped into a kidney-centred CT crop,
     loss.py Eq. 4 weights normalised per row for the audit): weight on the nearest CT cell,
     number of cells with weight > 1% of the row, and entropy.

Run from the project root (after scripts/build_frames.py):
    .venv/bin/python scripts/build_training_targets.py
Outputs: Data/frames_v1/<kidney>_kidney.npz (kidney (11,128,128) bool),
         outputs/training_targets/summary.txt
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import frames as f
from ctus.markova import geometry as g
from ctus.markova import loss as L
from ctus.markova import sampler as s

OUTPUT = g.PROJECT_ROOT / "outputs" / "training_targets"


def kidney_pixels(kidney, pixel_to_world):
    image = nib.load(g.us_mask_path(kidney))
    mask = np.asarray(image.dataobj) > 0
    to_voxel = np.linalg.inv(image.affine)
    out = []
    for matrix in pixel_to_world:
        voxel = g.apply(to_voxel, f.pixel_world_coordinates(matrix).reshape(-1, 3))
        out.append(ndimage.map_coordinates(mask, voxel.T, order=0, mode="constant", cval=0)
                   .reshape(f.FRAME_SIZE, f.FRAME_SIZE).astype(bool))
    return np.stack(out)


def spread(weights):
    w = weights[weights.sum(axis=1) > 0]
    entropy = -(np.where(w > 0, w * np.log(np.maximum(w, 1e-12)), 0)).sum(axis=1)
    return w.max(axis=1), (w > 0).sum(axis=1), entropy


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    empty, statistics = [], {"Eq. 4, beta 1/cell": []}
    for number, kidney in enumerate(g.all_kidneys(), 1):
        frames = np.load(s.FRAMES / f"{kidney}.npz")
        path = s.FRAMES / f"{kidney}_kidney.npz"
        if not path.exists():
            np.savez_compressed(path, kidney=kidney_pixels(kidney, frames["pixel_to_world"]))
        sampler = s.TrainingSampler([kidney], seed=0)
        for plane in range(11):
            positive = sampler.example(kidney, plane, kind="positive", rng=np.random.default_rng([number, plane]),
                                       jitter_mm=0.0, augment=False)
            if not positive["eligible"].any():
                empty.append(f"{kidney} plane {plane}")
            weights = positive["weights"][positive["matched"]]
            weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
            statistics["Eq. 4, beta 1/cell"].append(spread(np.where(weights > 0.01, weights, 0)))
        print(f"{number:2}/59 {kidney}", flush=True)

    lines = [f"Frames with no eligible US cells: {len(empty)}/649 ({len(empty) / 649:.1%})"
             + (f": {', '.join(empty)}" if empty else ""),
             "  -> " + ("investigate (more than 1%)" if len(empty) > 6 else "OK (at most 1%)"), "",
             "Target spread over real positive pairs (in-fan rows whose target is a kept crop cell):"]
    for label, values in statistics.items():
        nearest = np.concatenate([v[0] for v in values])
        support = np.concatenate([v[1] for v in values])
        entropy = np.concatenate([v[2] for v in values])
        lines.append(f"  {label:14} rows {len(nearest)}: weight on nearest cell median {np.median(nearest):.3f} "
                     f"(5-95% {np.percentile(nearest, 5):.3f}-{np.percentile(nearest, 95):.3f}), cells with weight "
                     f"median {np.median(support):.0f}, entropy median {np.median(entropy):.2f} nats")
    (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
