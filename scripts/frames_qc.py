"""
Quality check of the frozen frames (build step 2b). Uses the GT US kidney masks for scoring only;
nothing here changes the frames.

Per frame: share of the frame inside the fan, kidney area (mm^2), and whether the kidney touches
the frame border (clipped). Per kidney: where the kidney centre lies along the sweep.

Flags (reviewed, not used to drop frames; all 649 frames stay):
  coverage     a kidney should show >= 100 mm^2 of kidney on >= 7 of its 11 planes
               (wanted for >= 55 of 59 kidneys)
  one-sided    missing kidney concentrated at one end of the sweep points to a centring/sign bug

Run from the project root (after scripts/build_frames.py):
    .venv/bin/python scripts/frames_qc.py
Outputs in outputs/frames_v1/: qc_per_frame.csv, qc_summary.txt, contact_centre_frames.png,
contact_sweeps.png
"""

import csv
import sys
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import frames as f
from ctus.markova import geometry as g

OUTPUT = g.PROJECT_ROOT / "outputs" / "frames_v1"
FRAMES = g.PROJECT_ROOT / "Data" / "frames_v1"
PIXEL_AREA = f.PIXEL_MM ** 2
ENOUGH_KIDNEY_MM2 = 100
PLANES_NEEDED = 7


def kidney_in_frames(kidney, pixel_to_world):
    """GT kidney mask sampled at every pixel of every frame (nearest voxel), plus the mask centre."""
    image = nib.load(g.us_mask_path(kidney))
    mask = np.asarray(image.dataobj) > 0
    to_voxel = np.linalg.inv(image.affine)
    sampled = []
    for matrix in pixel_to_world:
        world = f.pixel_world_coordinates(matrix)
        voxel = world @ to_voxel[:3, :3].T + to_voxel[:3, 3]
        sampled.append(ndimage.map_coordinates(mask, voxel.reshape(-1, 3).T, order=0, mode="constant",
                                               cval=0).reshape(f.FRAME_SIZE, f.FRAME_SIZE).astype(bool))
    centre = image.affine[:3, :3] @ np.argwhere(mask).mean(axis=0) + image.affine[:3, 3]
    return np.stack(sampled), centre


def main():
    sweeps = {row["kidney"]: row for row in csv.DictReader(open(OUTPUT / "sweeps.csv"))}
    rows, per_kidney, stored = [], {}, {}
    for number, kidney in enumerate(g.all_kidneys(), 1):
        data = np.load(FRAMES / f"{kidney}.npz")
        kidney_pixels, kidney_centre = kidney_in_frames(kidney, data["pixel_to_world"])
        plane_centre = data["pixel_to_world"][5][:3, :3] @ [63.5, 63.5, 0] + data["pixel_to_world"][5][:3, 3]
        elevation = data["pixel_to_world"][5][:3, 2]
        along_sweep = float((kidney_centre - plane_centre) @ elevation)
        areas = kidney_pixels.sum(axis=(1, 2)) * PIXEL_AREA
        for plane in range(len(areas)):
            k = kidney_pixels[plane]
            rows.append({"kidney": kidney, "plane": plane, "offset_mm": int(data["offsets_mm"][plane]),
                         "inside_fan": f"{data['valid'][plane].mean():.3f}",
                         "kidney_mm2": f"{areas[plane]:.0f}",
                         "kidney_clipped": bool(k[0].any() or k[-1].any() or k[:, 0].any() or k[:, -1].any())})
        per_kidney[kidney] = {"areas": areas, "along_sweep": along_sweep}
        stored[kidney] = (data["images"], data["valid"], kidney_pixels)
        print(f"{number:2}/59 {kidney}: kidney on {int((areas >= ENOUGH_KIDNEY_MM2).sum())}/11 planes, "
              f"kidney centre {along_sweep:+.0f} mm from the central plane", flush=True)

    with open(OUTPUT / "qc_per_frame.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    kidneys = list(per_kidney)
    planes_with_kidney = np.array([(per_kidney[k]["areas"] >= ENOUGH_KIDNEY_MM2).sum() for k in kidneys])
    covered = planes_with_kidney >= PLANES_NEEDED
    missing_by_offset = [sum(per_kidney[k]["areas"][p] < ENOUGH_KIDNEY_MM2 for k in kidneys) for p in range(11)]
    along = np.array([per_kidney[k]["along_sweep"] for k in kidneys])
    inside_fan = np.array([[float(r["inside_fan"])] for r in rows]).reshape(len(kidneys), 11)
    clipped = np.array([r["kidney_clipped"] for r in rows]).reshape(len(kidneys), 11)
    centre_area = np.array([per_kidney[k]["areas"][5] for k in kidneys])
    beam_axes = sorted({row["beam_axis"] for row in sweeps.values()})

    lines = [
        f"Frame QC: {len(kidneys)} kidneys x 11 planes = {len(rows)} frames (all kept).",
        f"Beam axis found from the fan shape: {', '.join(beam_axes)} (expected '1' for every kidney)",
        f"Manifest SHA-256: {(OUTPUT / 'manifest.sha256').read_text().split()[0]}",
        "",
        f"Inside the fan: median {np.median(inside_fan):.0%} of a frame (central planes {np.median(inside_fan[:, 5]):.0%}, "
        f"outer planes {np.median(inside_fan[:, [0, 10]]):.0%})",
        f"Kidney on the central plane: median {np.median(centre_area):.0f} mm^2; "
        f"no kidney (< {ENOUGH_KIDNEY_MM2} mm^2) on the central plane for {int((centre_area < ENOUGH_KIDNEY_MM2).sum())} kidneys",
        f"Coverage: {int(covered.sum())}/{len(kidneys)} kidneys show >= {ENOUGH_KIDNEY_MM2} mm^2 of kidney on "
        f">= {PLANES_NEEDED}/11 planes (wanted >= 55)  ->  {'OK' if covered.sum() >= 55 else 'FLAG'}",
        "Kidneys missing on each plane (offset mm: count): " +
        ", ".join(f"{o:+d}: {c}" for o, c in zip(f.OFFSETS_MM, missing_by_offset)),
        f"Kidney centre along the sweep (mm from the central plane): median {np.median(along):+.1f}, "
        f"10-90% {np.percentile(along, 10):+.1f} to {np.percentile(along, 90):+.1f}, |x| > 25 mm for {int((abs(along) > 25).sum())}",
        f"Kidney touching the frame border: {clipped.mean():.0%} of frames",
        "",
        "Kidneys under the coverage flag: " + (", ".join(
            f"{k} ({n}/11 planes, centre {per_kidney[k]['along_sweep']:+.0f} mm)"
            for k, n, ok in zip(kidneys, planes_with_kidney, covered) if not ok) or "none"),
    ]
    (OUTPUT / "qc_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # Contact sheet 1: the central frame of every kidney, kidney outline in red (scoring only)
    figure, axes = plt.subplots(8, 8, figsize=(16, 16))
    for axis, kidney in zip(axes.ravel(), kidneys):
        images, valid, kidney_pixels = stored[kidney]
        axis.imshow(images[5], cmap="gray", vmin=0, vmax=255)
        axis.contour(valid[5], [0.5], colors="cyan", linewidths=0.5)
        if kidney_pixels[5].any():
            axis.contour(kidney_pixels[5], [0.5], colors="red", linewidths=0.8)
        axis.set_title(f"{kidney}  {per_kidney[kidney]['areas'][5]:.0f} mm²", fontsize=9)
    for axis in axes.ravel():
        axis.axis("off")
    figure.suptitle("Central frame (offset 0) of every kidney. Cyan = edge of the fan, red = GT kidney (QC only). "
                    "Columns = lateral, rows = depth (down).", fontsize=12)
    figure.tight_layout()
    figure.savefig(OUTPUT / "contact_centre_frames.png", dpi=70)
    plt.close(figure)

    # Contact sheet 2: whole sweeps of five kidneys (most, median and least covered, plus two others)
    order = np.argsort(planes_with_kidney + 0.001 * centre_area)
    chosen = [kidneys[i] for i in (order[0], order[1], order[len(order) // 2], order[-2], order[-1])]
    figure, axes = plt.subplots(5, 11, figsize=(22, 10.5))
    for row, kidney in enumerate(chosen):
        images, valid, kidney_pixels = stored[kidney]
        for plane in range(11):
            axis = axes[row, plane]
            axis.imshow(images[plane], cmap="gray", vmin=0, vmax=255)
            if kidney_pixels[plane].any():
                axis.contour(kidney_pixels[plane], [0.5], colors="red", linewidths=0.6)
            axis.set_title(f"{kidney} {f.OFFSETS_MM[plane]:+d} mm", fontsize=8)
            axis.axis("off")
    figure.suptitle("Whole sweeps (-25 to +25 mm) of five kidneys: two least covered, the median, two most covered", fontsize=12)
    figure.tight_layout()
    figure.savefig(OUTPUT / "contact_sweeps.png", dpi=70)
    plt.close(figure)


if __name__ == "__main__":
    main()
