"""Figures for paper/rebuild_report_explained.md, written to paper/figures/. Reads saved data only (CPU)."""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path("/home/mina/Project/CT_US/CT_US_Paired_Registration")
sys.path.insert(0, str(ROOT / "src"))
from ctus.markova import ct_cache, geometry as g, sampler as s  # noqa: E402

OUT = ROOT / "paper" / "figures"
OUT.mkdir(exist_ok=True)
RUNS = ROOT / "outputs" / "runs"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED, GRID = "#8a8985", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# 1. US frames ------------------------------------------------------------------------------------------
frames = np.load(ROOT / "Data" / "frames_v1" / "510L.npz")
kidney = np.load(ROOT / "Data" / "frames_v1" / "510L_kidney.npz")["kidney"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, plane in zip(axes[:3], (0, 5, 10)):
    ax.imshow(frames["images"][plane], cmap="gray", vmin=0, vmax=255)
    ax.contour(kidney[plane], levels=[0.5], colors=[ORANGE], linewidths=1)
    ax.set_title(f"plane {plane + 1} of 11 ({frames['offsets_mm'][plane]:+.0f} mm)")
    ax.axis("off")
ax = axes[3]
ax.imshow(frames["images"][5], cmap="gray", vmin=0, vmax=255)
valid = frames["valid"][5]
in_fan, _ = s.L.us_cell_rows(valid, kidney[5])
for index, inside in enumerate(in_fan):
    r, c = divmod(index, 16)
    ax.add_patch(Rectangle((c * 8 - 0.5, r * 8 - 0.5), 8, 8, fill=False, lw=0.4,
                           edgecolor=AQUA if inside else "#555555"))
ax.set_title("16 x 16 cells of 10 mm\n(green = in the fan, used)")
ax.axis("off")
fig.suptitle("Kidney 510L: frames cut from the 3D ultrasound (orange = kidney outline, evaluation only)", y=1.02)
save(fig, "fig1_us_frames.png")

# 2. Augmentation: PolyCrop and flip --------------------------------------------------------------------
rng = np.random.default_rng(3)
image = frames["images"][5]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
cropped = s.polycrop(valid, rng)
for ax, (title, img) in zip(axes, [("original frame", np.where(valid, image, 0)),
                                    ("PolyCrop (random polygon)", np.where(cropped, image, 0)),
                                    ("left-right flip", np.where(valid, image, 0)[:, ::-1])]):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")
fig.suptitle("Training augmentation of a US frame (plus random noise, not shown)", y=1.02)
save(fig, "fig2_augmentation.png")

# 3. CT axial slice, both kidneys, body midline ----------------------------------------------------------
volume, affine = ct_cache.load("510")
left, right = g.ct_landmarks("510L")[g.PELVIS], g.ct_landmarks("510R")[g.PELVIS]
k = int(round(g.world_to_voxel(affine, [(left + right) / 2])[0][2]))
body = np.argwhere(np.asarray(volume[::4, ::4, ::4]) > -500) * 4
midline = g.apply(affine, [body.mean(axis=0)])[0][0]
ni, nj = volume.shape[:2]
x0, x1 = g.apply(affine, [[0, 0, k]])[0][0], g.apply(affine, [[ni - 1, 0, k]])[0][0]
y0, y1 = g.apply(affine, [[0, 0, k]])[0][1], g.apply(affine, [[0, nj - 1, k]])[0][1]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(np.asarray(volume[:, :, k]).T, cmap="gray", vmin=-200, vmax=300, extent=(x0, x1, y1, y0))
ax.axvline(midline, color=AQUA, lw=2)
ax.axvspan(midline, max(x0, x1), color=GREY, alpha=0.45, lw=0)
for name, point, colour in (("510L (scanned)", left, ORANGE), ("510R (other kidney)", right, BLUE)):
    ax.plot(point[0], point[1], "o", ms=9, mfc="none", mec=colour, mew=2)
    ax.annotate(name, (point[0], point[1]), xytext=(0, -18), textcoords="offset points", ha="center",
                color="white", fontsize=9, weight="bold")
ax.text(midline, min(y0, y1) + 15, " body midline", color=AQUA, weight="bold", va="top")
ax.set_xlabel("world x (mm)")
ax.set_ylabel("world y (mm)")
ax.set_title("CT of patient 510 at kidney level. Side prior for 510L:\nthe grey half is removed from the search")
save(fig, "fig3_ct_side_prior.png")

# 4. Training target weights -----------------------------------------------------------------------------
grid = np.stack(np.meshgrid(*[np.arange(-10, 10)] * 3, indexing="ij"), -1).reshape(-1, 3)
d = np.linalg.norm(grid, axis=1)
share = {}
for label, beta, cut in (("v1", 1.0, None), ("v2", 2.0, 2)):
    w = np.exp(-beta * d)
    if cut is not None:
        w[d > cut + 1e-9] = 0
    share[label] = (w[d == 0].sum() / w.sum(), w[d > 2.7].sum() / w.sum())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
distance = np.linspace(0, 5, 200)
axes[0].plot(distance * 10, np.exp(-distance), color=BLUE, lw=2, label="v1: beta 1, no cut-off (paper form)")
v2 = np.where(distance <= 2, np.exp(-2 * distance), 0)
axes[0].plot(distance * 10, v2, color=ORANGE, lw=2, label="v2: beta 2, cut-off 20 mm")
axes[0].set_xlabel("distance of a CT cell from the true cell (mm)")
axes[0].set_ylabel("weight w (before normalising)")
axes[0].set_title("Weight per CT cell")
axes[0].legend(frameon=False)
labels = ["true cell", "cells > 27 mm away"]
x = np.arange(2)
axes[1].bar(x - 0.2, [share["v1"][0] * 100, share["v1"][1] * 100], 0.38, color=BLUE, label="v1")
axes[1].bar(x + 0.2, [share["v2"][0] * 100, share["v2"][1] * 100], 0.38, color=ORANGE, label="v2")
for xi, v in zip(list(x - 0.2) + list(x + 0.2), [share["v1"][0], share["v1"][1], share["v2"][0], share["v2"][1]]):
    axes[1].text(xi, v * 100 + 1.5, f"{v:.0%}", ha="center", color=INK)
axes[1].set_xticks(x, labels)
axes[1].set_ylabel("share of the total weight (%)")
axes[1].set_title("Where the target puts its weight (idealised: US cell at the\ncentre of a full 224³ crop; measured median over real pairs: v1 2.4%)")
axes[1].legend(frameon=False)
save(fig, "fig4_target_weights.png")

# 5. Loss curves -----------------------------------------------------------------------------------------
def rolling_median(values, window):
    values = np.asarray(values, float)
    return np.array([np.median(values[max(0, i - window + 1):i + 1]) for i in range(0, len(values), 50)])

fig, ax = plt.subplots(figsize=(9, 4))
for label, run, colour in (("pilot v1 (1 frame per update, beta 1)", "pilot_fold1_paper", BLUE),
                           ("pilot v2 (4 frames per update, beta 2)", "pilot_fold1_v2", ORANGE),
                           ("wide network (as v2, 215 mm view)", "pilot_fold1_v2_wide", AQUA)):
    rows = read(RUNS / run / "log.csv")
    steps = np.array([int(r["step"]) for r in rows])
    smooth = rolling_median([float(r["loss"]) for r in rows], 500)
    ax.plot(steps[::50][:len(smooth)], smooth, color=colour, lw=2, label=label)
ax.set_xlabel("training update")
ax.set_ylabel("training loss (rolling median of 500)")
ax.set_title("Training loss. Lower = better fit to TRAINING patients only.\n"
             "v1 has a blurrier target, so its loss cannot go as low; compare shapes, not levels.")
ax.yaxis.grid(True, color=GRID)
ax.legend(frameon=False)
save(fig, "fig5_loss_curves.png")

# 6. All models: training vs held-out ---------------------------------------------------------------------
models = ["Pilot v1\n30k", "Pilot v1\n60k", "Pilot v1\n+ side prior", "Pilot v2 30k\n+ side prior",
          "Wide 20k\n+ side prior"]
train_share = [79, 47, 68, 100, 100]
held_share = [4, 0, 0, 11, 0]
x = np.arange(len(models))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x - 0.2, train_share, 0.38, color=BLUE, label="training kidneys (2)")
ax.bar(x + 0.2, held_share, 0.38, color=ORANGE, label="held-out kidneys (5, new patients)")
for xi, v in zip(list(x - 0.2) + list(x + 0.2), train_share + held_share):
    ax.text(xi, v + 1.5, f"{v}%", ha="center", color=INK, fontsize=9)
ax.set_xticks(x, models)
ax.set_ylabel("single frames within 25° and 25 mm (%)")
ax.set_ylim(0, 112)
ax.set_title("Every model fits the training kidneys; none works on new patients")
ax.legend(frameon=False, loc="upper left")
save(fig, "fig6_models_summary.png")

# 7. Pilot v2 over training -------------------------------------------------------------------------------
steps = [5, 10, 20, 30]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(steps, [42, 74, 89, 100], "o-", color=BLUE, lw=2, ms=7, label="training kidneys")
axes[0].plot(steps, [13, 4, 7, 11], "o-", color=ORANGE, lw=2, ms=7, label="held-out kidneys")
axes[0].set_ylabel("single frames within 25°/25 mm (%)")
axes[0].set_title("Registration success")
axes[1].plot(steps, [7, 8, 14, 15], "o-", color=BLUE, lw=2, ms=7, label="training kidneys")
axes[1].plot(steps, [3, 3, 3, 3], "o-", color=ORANGE, lw=2, ms=7, label="held-out kidneys")
axes[1].axhline(40, color=GREY, ls="--", lw=1)
axes[1].text(5, 41.5, "goal set before the run: 40%", color=MUTED, fontsize=9)
axes[1].set_ylabel("best cell within 10 mm (%)")
axes[1].set_title("Match sharpness")
for ax in axes:
    ax.set_xlabel("training update (thousands)")
    ax.set_xticks(steps)
    ax.yaxis.grid(True, color=GRID)
    ax.legend(frameon=False)
fig.suptitle("Pilot v2 with the side prior: the gap between seen and new patients grows", y=1.03)
save(fig, "fig7_v2_progress.png")

# 8. Fold 1 per kidney ----------------------------------------------------------------------------------
rows = [r for r in read(RUNS / "fold1_test" / "sweep.csv") if r["candidates"] == "side prior"]
kidneys = [r["kidney"] for r in rows if r["model"] == "pilot v2 30k"]
get = lambda model, key: [float(next(r for r in rows if r["model"] == model and r["kidney"] == k)[key]) for k in kidneys]
baseline = get("pilot v2 30k", "baseline_rotation_deg")
v2 = get("pilot v2 30k", "rotation_deg")
wide = get("wide 20k", "rotation_deg")
x = np.arange(len(kidneys))
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(x - 0.27, baseline, 0.26, color=GREY, label="constant guess (no images)")
ax.bar(x, v2, 0.26, color=BLUE, label="pilot v2 30k + side prior")
ax.bar(x + 0.27, wide, 0.26, color=AQUA, label="wide 20k + side prior")
ax.axhline(25, color=INK, ls="--", lw=1)
ax.text(-0.75, 27, "25°", color=INK, ha="left")
ax.set_xticks(x, kidneys)
ax.set_ylabel("multi-frame rotation error (°)")
ax.set_title(f"Fold 1 test, 12 unseen kidneys. Median: guess {np.median(baseline):.0f}°, "
             f"v2 {np.median(v2):.0f}°, wide {np.median(wide):.0f}°. Lower is better.")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.set_ylim(0, 200)
ax.set_xlim(-0.8, len(kidneys) - 0.5)
save(fig, "fig8_fold1_per_kidney.png")
