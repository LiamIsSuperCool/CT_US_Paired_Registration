"""
Parity gate (.ai_duo/20261125_135249): the kept cells of a 224^3 training crop must give the same
CT descriptors as the whole-CT pass used at test time. Hard gate before the step-6 overfit and
again on its final checkpoint.

Settings: FP32, TF32 off, deterministic cuDNN. Crops on 701R (kidney-centred, low corner, high
corner, one seeded random) and on 735 (CT shorter than 224 in z: low and high corner).

  1. Descriptor test, every kept cell of every crop: relative L2 = |crop - whole| / max(|whole|, 1e-6).
     PASS if the maximum <= 1e-4.
  2. Winner test (kidney crop, 11 frames of 701R, same candidate IDs): for each US row, delta = largest
     absolute score difference between the two paths; rows whose reference top-two margin > 2 delta
     must all pick the same winner. Also reported: raw agreement over all rows, and agreement of the
     frozen match rule (best cell and accepted flag).
  3. Negative controls, which MUST fail 1e-4 (show the test can detect drift):
     a. the kidney crop with the 4-cell band included (all crop cells)
     b. a CT encoder with instance norm, kept cells of the kidney crop

Run from the project root:
    .venv/bin/python scripts/parity_check.py                       # default initialisation
    .venv/bin/python scripts/parity_check.py --checkpoint outputs/runs/overfit_701R/model_6b.pt
Output: outputs/parity_check/summary_<init|checkpoint name>.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import ct_cache, matching
from ctus.markova import geometry as g
from ctus.markova import networks as n
from ctus.markova import sampler as s

OUTPUT = g.PROJECT_ROOT / "outputs" / "parity_check"
TOLERANCE = 1e-4


def whole_descriptors(encoder, volume):
    with torch.inference_mode():
        return encoder(torch.from_numpy(n.normalise_ct(volume))[None, None].cuda())[0]


def crop_vs_whole(encoder, volume, whole, origin, band_included=False):
    """Relative L2 per kept cell (or per crop cell when band_included) between crop and whole CT."""
    shape = np.array(volume.shape)
    end = np.minimum(origin + s.CROP, shape)
    crop = volume[origin[0]:end[0], origin[1]:end[1], origin[2]:end[2]]
    with torch.inference_mode():
        part = encoder(torch.from_numpy(n.normalise_ct(crop))[None, None].cuda())[0]
    if band_included:
        low = origin // s.CELL
        high = low + np.array(part.shape[1:])
    else:
        low, high = s.kept_cells(origin, shape)
    local = low - origin // s.CELL
    a = part[:, local[0]:local[0] + (high - low)[0], local[1]:local[1] + (high - low)[1],
             local[2]:local[2] + (high - low)[2]].flatten(1).T
    b = whole[:, low[0]:high[0], low[1]:high[1], low[2]:high[2]].flatten(1).T
    relative = (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-6)
    return relative.cpu().numpy(), a, b, low, high


def describe(label, relative, low, high):
    worst = int(relative.argmax())
    cell = np.unravel_index(worst, high - low)
    return (f"  {label:34} cells {len(relative):6}: max {relative.max():.2e}, p99 {np.percentile(relative, 99):.2e} "
            f"(worst whole-CT cell {tuple(int(c) for c in np.array(cell) + low)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path)
    arguments = parser.parse_args()
    n.deterministic()
    torch.manual_seed(0)
    model = n.DescriptorModel().cuda().eval()
    name = "init"
    if arguments.checkpoint:
        model.load_state_dict(torch.load(arguments.checkpoint, map_location="cuda")["model"])
        name = arguments.checkpoint.stem
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lines = [f"Parity gate ({'default initialisation, seed 0' if name == 'init' else arguments.checkpoint}); "
             f"FP32, TF32 off; pass = max relative L2 <= {TOLERANCE:g}", "", "1. Descriptor test (kept cells)"]
    passed = True
    sampler = s.TrainingSampler(["701R"], seed=0)

    # 701R crops
    volume, _ = ct_cache.load("701")
    shape = np.array(volume.shape)
    whole = whole_descriptors(model.ct, volume)
    kidney = sampler.example("701R", 5, "positive", np.random.default_rng(0), jitter_mm=0.0, augment=False)
    highest = s.highest_origin(shape)
    random_origin = (np.random.default_rng(7).uniform(0, highest + 1) // 8 * 8).astype(int)
    crops = {"701 kidney-centred": kidney["origin"], "701 low corner": np.zeros(3, int),
             "701 high corner": highest, "701 random": random_origin}
    for label, origin in crops.items():
        relative, *_, low, high = crop_vs_whole(model.ct, volume, whole, origin)
        passed &= relative.max() <= TOLERANCE
        lines.append(describe(f"{label} {tuple(int(o) for o in origin)}", relative, low, high))

    # Winner test on the kidney crop
    relative, crop_ct, whole_ct, *_ = crop_vs_whole(model.ct, volume, whole, kidney["origin"])
    frames = np.load(s.FRAMES / "701R.npz")
    margin_rows = agree_margin = agree_all = rows = match_agree = 0
    with torch.inference_mode():
        for plane in range(11):
            image = n.normalise_us(frames["images"][plane], frames["valid"][plane])
            us = model.us(torch.from_numpy(image)[None, None].cuda())[0].flatten(1).T
            score_crop, score_whole = us @ crop_ct.T, us @ whole_ct.T
            delta = (score_crop - score_whole).abs().max(dim=1).values
            top2 = score_whole.topk(2, dim=1).values
            qualified = (top2[:, 0] - top2[:, 1]) > 2 * delta
            same = score_crop.argmax(dim=1) == score_whole.argmax(dim=1)
            margin_rows += int(qualified.sum())
            agree_margin += int((same & qualified).sum())
            agree_all += int(same.sum())
            rows += len(us)
            best_c, acc_c, _ = matching.match(us, crop_ct, model.alpha)
            best_w, acc_w, _ = matching.match(us, whole_ct, model.alpha)
            match_agree += int(((best_c == best_w) & (acc_c == acc_w)).sum())
    winner_ok = margin_rows > 0 and agree_margin == margin_rows
    passed &= winner_ok
    lines += ["", "2. Winner test (kidney crop, 11 frames x 256 US rows, same candidates)",
              f"  rows with margin > 2 delta: {margin_rows}/{rows}; of these same winner {agree_margin} "
              f"-> {'PASS' if winner_ok else 'FAIL'}",
              f"  raw same winner, all rows: {agree_all}/{rows}; frozen match rule same best cell and accept flag: "
              f"{match_agree}/{rows}"]

    # 735: CT shorter than 224 in z
    volume735, _ = ct_cache.load("735")
    shape735 = np.array(volume735.shape)
    whole735 = whole_descriptors(model.ct, volume735)
    lines += ["", f"1b. CT shorter than the crop (735, shape {tuple(int(x) for x in shape735)}; z face = CT face)"]
    for label, origin in {"735 low corner": np.zeros(3, int),
                          "735 high corner": s.highest_origin(shape735)}.items():
        relative, *_, low, high = crop_vs_whole(model.ct, volume735, whole735, origin)
        passed &= relative.max() <= TOLERANCE
        lines.append(describe(f"{label} {tuple(int(o) for o in origin)}", relative, low, high))
    del whole735

    # Negative controls
    lines += ["", "3. Negative controls (must FAIL the tolerance)"]
    relative, *_, low, high = crop_vs_whole(model.ct, volume, whole, kidney["origin"], band_included=True)
    control_a = relative.max() > TOLERANCE
    lines.append(describe("a. band included", relative, low, high) + f" -> {'fails as expected' if control_a else 'DID NOT FAIL'}")
    torch.manual_seed(0)
    normed = n.DescriptorModel(ct_instance_norm=True).cuda().eval()
    whole_normed = whole_descriptors(normed.ct, volume)
    relative, *_, low, high = crop_vs_whole(normed.ct, volume, whole_normed, kidney["origin"])
    control_b = relative.max() > TOLERANCE
    lines.append(describe("b. instance norm, kept cells", relative, low, high)
                 + f" -> {'fails as expected' if control_b else 'DID NOT FAIL'}")
    passed &= control_a and control_b

    lines += ["", f"PARITY GATE: {'PASS' if passed else 'FAIL'}"]
    (OUTPUT / f"summary_{name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
