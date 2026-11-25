"""
Figures for the course slides: an example US frame with its CT slice, the oracle curve and a method comparison.

Run from the project root:
    .venv/bin/python presentation/make_figures.py presentation
"""
import csv, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from ctus.training_data import KidneyCase, cut_frame, normalise_ct
from ctus.slices import kidney_offset_range, sample_volume
from ctus.transforms import apply_transform
from train import PREPROCESSED_ROOT

out = Path(sys.argv[1])

# 1. Example: US frame through the kidney middle and the CT at the same place (ground truth)
case = KidneyCase(PREPROCESSED_ROOT, "263L")
low, high = kidney_offset_range(case.us_mask, case.us_affine, 0.0)
frame, fan, world = cut_frame(case, 0.0, (low + high) / 2)
ct_world = apply_transform(case.us_to_ct, world.reshape(-1, 3)).reshape(world.shape)
ct_slice = sample_volume(case.ct.astype(np.float32), case.ct_affine, ct_world)
us_kidney = sample_volume(case.us_mask.astype(np.float32), case.us_affine, world, order=0)
figure, axes = plt.subplots(1, 2, figsize=(8, 3.2))
for axis, image, title in zip(axes, (frame, ct_slice), ("2D US frame (cut from the 3D US)", "CT at the same place (ground truth)")):
    axis.imshow(image, cmap="gray"); axis.contour(us_kidney, levels=[0.5], colors="orange", linewidths=1)
    axis.set_title(title, fontsize=10); axis.axis("off")
figure.tight_layout(); figure.savefig(out / "example_frame.png", dpi=150)

# 2. Oracle: registered kidneys vs share of correct matches
rows = list(csv.DictReader(open("outputs/oracle_registration.csv")))
shares = sorted({float(r["correct_share"]) for r in rows})
figure, axis = plt.subplots(figsize=(5, 3.2))
for setting, label in (("all_frames", "9 frames"), ("single_frame", "1 frame")):
    for kind, style in (("cube", "-"), ("kidney", "--")):
        counts = [sum(float(r["rotation_error_deg"]) < 15 and float(r["translation_error_mm"]) < 20 for r in rows
                      if r["setting"] == setting and r["outliers"] == kind and float(r["correct_share"]) == s) for s in shares]
        axis.plot([100 * s for s in shares], counts, style, marker="o", label=f"{label}, wrong matches in {kind}")
axis.set_xscale("log"); axis.set_xticks([5, 10, 20, 30, 50, 100]); axis.set_xticklabels(["5", "10", "20", "30", "50", "100"])
axis.set_xlabel("Correct matches given to RANSAC (%)"); axis.set_ylabel("Registered kidneys (of 59)")
axis.legend(fontsize=7, frameon=False); figure.tight_layout(); figure.savefig(out / "oracle.png", dpi=150)

print("saved")
