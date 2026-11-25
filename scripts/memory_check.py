"""
Build step 4c: GPU memory and time, and 4c' crop-vs-whole descriptor drift, at random initialisation.

1. Whole-CT inference on the largest cached CT (FP32, inference mode): CT encoder, then matching
   one US frame against every CT cell with the frozen match rule.
2. One FP32 training step: a 160^3 CT crop and one frame, forward, a dual-softmax loss stand-in,
   backward, AdamW step.
3. 4c': the same kidney-region CT cells computed from a 160^3 crop and from the whole CT: cosine
   similarity, and whether one real US frame picks the same best cell among the same candidates.

Pass: completes, and peak reserved GPU memory <= 90% of the card.
Predictions written down before running (whole CT 92.5 M voxels; one 8-channel FP32 map = 3.0 GB):
whole-CT encoder ~9-12 GB (may not fit); scoring < 0.5 GB; training step ~3-5 GB.

Run from the project root:
    .venv/bin/python scripts/memory_check.py
Output: outputs/memory_check/summary.txt
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import ct_cache, matching
from ctus.markova import geometry as g
from ctus.markova import networks as n

OUTPUT = g.PROJECT_ROOT / "outputs" / "memory_check"
CROP = 160
LIMIT = 0.9


def gigabytes(value):
    return value / 1024 ** 3


def measure(label, function, lines):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = time.time()
    try:
        result = function()
        torch.cuda.synchronize()
        ok = True
    except torch.OutOfMemoryError as error:
        result, ok = None, False
        lines.append(f"{label}: OUT OF MEMORY ({str(error).splitlines()[0][:120]})")
    seconds = time.time() - start
    reserved = torch.cuda.max_memory_reserved()
    total = torch.cuda.get_device_properties(0).total_memory
    if ok:
        lines.append(f"{label}: {seconds:.2f} s, peak allocated {gigabytes(torch.cuda.max_memory_allocated() - before):.2f} GB "
                     f"above start, peak reserved {gigabytes(reserved):.2f} GB = {reserved / total:.0%} of the card "
                     f"-> {'PASS' if reserved <= LIMIT * total else 'FAIL'}")
    print(lines[-1], flush=True)
    return result, ok


def frame_tensor(kidney, plane=5):
    data = np.load(g.PROJECT_ROOT / "Data" / "frames_v1" / f"{kidney}.npz")
    image = n.normalise_us(data["images"][plane], data["valid"][plane])
    return torch.from_numpy(image)[None, None].cuda(), data


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    lines = [f"GPU: {torch.cuda.get_device_name(0)}, {gigabytes(torch.cuda.get_device_properties(0).total_memory):.1f} GB",
             "Predictions: whole-CT encoder ~9-12 GB (may not fit); scoring < 0.5 GB; training step ~3-5 GB", ""]
    model = n.DescriptorModel().cuda()

    # 1. Whole-CT inference on the largest CT
    patient = "398"
    volume, _ = ct_cache.load(patient)
    ct = torch.from_numpy(n.normalise_ct(volume))[None, None].cuda()
    us, _ = frame_tensor("398R")
    lines.append(f"Largest CT: patient {patient}, {tuple(volume.shape)} voxels at 1.25 mm")
    with torch.inference_mode():
        ct_descriptors, encoded = measure("  whole-CT encoder", lambda: model.ct(ct), lines)
        if encoded:
            cells = ct_descriptors.shape[2:]
            ct_flat = ct_descriptors[0].flatten(1).T
            del ct_descriptors
            us_flat = model.us(us)[0].flatten(1).T
            measure(f"  matching 256 US cells x {int(np.prod(cells))} CT cells",
                    lambda: matching.match(us_flat, ct_flat, model.alpha), lines)
            del ct_flat
    del ct
    lines.append("")

    # 2. One training step on a 160^3 crop
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    crop = torch.rand(1, 1, CROP, CROP, CROP, device="cuda")

    def training_step():
        optimiser.zero_grad()
        us_desc = model.us(us)[0].flatten(1).T
        ct_desc = model.ct(crop)[0].flatten(1).T
        row_log, sink_row_log, column_log = matching.log_probabilities(us_desc, ct_desc, model.alpha)
        loss = -(row_log + column_log)[:, :10].mean() - sink_row_log[:5].mean()      # stand-in for 4d
        loss.backward()
        optimiser.step()
        return loss.item()

    measure(f"  training step ({CROP}^3 crop, one frame, FP32, AdamW)", training_step, lines)
    lines.append("")

    # 3. Crop vs whole CT for the same cells (a medium-sized CT, kidney-centred crop)
    kidney = "701R"
    volume, affine = ct_cache.load(kidney[:3])
    centre = g.apply(np.linalg.inv(affine), [g.ct_landmarks(kidney)[g.PELVIS]])[0]
    origin = np.clip((np.round(centre - CROP / 2) // 8 * 8).astype(int), 0, np.array(volume.shape) - CROP)
    origin = origin // 8 * 8
    model.eval()
    with torch.inference_mode():
        whole = model.ct(torch.from_numpy(n.normalise_ct(volume))[None, None].cuda())[0]
        part = volume[origin[0]:origin[0] + CROP, origin[1]:origin[1] + CROP, origin[2]:origin[2] + CROP]
        cropped = model.ct(torch.from_numpy(n.normalise_ct(part))[None, None].cuda())[0]
        o, c = origin // 8, CROP // 8
        same = whole[:, o[0]:o[0] + c, o[1]:o[1] + c, o[2]:o[2] + c]
        cosine = torch.nn.functional.cosine_similarity(cropped.flatten(1), same.flatten(1), dim=0)
        interior = cosine.view(c, c, c)[4:-4, 4:-4, 4:-4]
        us_desc = model.us(frame_tensor(kidney)[0])[0].flatten(1).T
        best_crop = (us_desc @ cropped.flatten(1)).argmax(dim=1)
        best_whole = (us_desc @ same.flatten(1)).argmax(dim=1)
    lines += [f"Crop vs whole CT ({kidney}, {CROP}^3 crop at the kidney, random initialisation):",
              f"  descriptor cosine similarity, all {c}^3 cells: median {cosine.median():.3f}, 5% {cosine.quantile(0.05):.3f}",
              f"  interior cells only (>= 4 cells from the crop edge): median {interior.median():.3f}, 5% {interior.quantile(0.05):.3f}",
              f"  same best CT cell for a real frame's 256 US cells (same candidates): {(best_crop == best_whole).float().mean():.0%}"]
    print("\n".join(lines[-4:]))
    (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
