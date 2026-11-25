"""
Build and freeze the fixed frame sweep (build step 2) for all 59 TRUSTED kidneys.

Uses only the US images: no masks, no landmarks (tests/test_frames.py checks this).

For each kidney: find the image support, check which axis is the beam, place the 11-plane
sweep at the support centre, render the frames, and record a SHA-256 of the source file.

Run from the project root:
    .venv/bin/python scripts/build_frames.py

Outputs
    outputs/frames_v1/manifest.csv     one row per frame: kidney, plane, offset, pixel->world (16 numbers)
    outputs/frames_v1/sweeps.csv       one row per kidney: centre, support box, beam check, source SHA-256
    outputs/frames_v1/manifest.sha256  SHA-256 of manifest.csv (the frozen geometry)
    Data/frames_v1/<kidney>.npz        images (11,128,128) float32, valid (11,128,128) bool,
                                       pixel_to_world (11,4,4), offsets_mm (11,)
"""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import frames as f
from ctus.markova import geometry as g

MANIFEST_DIR = g.PROJECT_ROOT / "outputs" / "frames_v1"
FRAMES_DIR = g.PROJECT_ROOT / "Data" / "frames_v1"


def build_kidney(kidney):
    """Sweep geometry and rendered frames of one kidney (images only)."""
    path = g.us_image_path(kidney)
    volume = f.UltrasoundVolume.load(path)
    sweep = f.sweep_geometry(volume)
    rendered = [f.render_frame(volume, matrix) for matrix in sweep["pixel_to_world"]]
    return {
        "kidney": kidney,
        "sweep": sweep,
        "beam_growth": f.beam_axis_check(volume),
        "shape": volume.data.shape,
        "images": np.stack([image for image, _ in rendered]),
        "valid": np.stack([valid for _, valid in rendered]),
        "source": path,
    }


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows, sweep_rows = [], []
    for number, kidney in enumerate(g.all_kidneys(), 1):
        built = build_kidney(kidney)
        sweep = built["sweep"]
        np.savez_compressed(FRAMES_DIR / f"{kidney}.npz", images=built["images"], valid=built["valid"],
                            pixel_to_world=np.stack(sweep["pixel_to_world"]), offsets_mm=np.array(sweep["offsets_mm"]))
        for plane, (offset, matrix) in enumerate(zip(sweep["offsets_mm"], sweep["pixel_to_world"])):
            manifest_rows.append([kidney, plane, offset] + [f"{v:.6f}" for v in matrix.ravel()])
        growth = built["beam_growth"]
        sweep_rows.append({
            "kidney": kidney,
            "volume_shape": "x".join(map(str, built["shape"])),
            "centre_voxel": " ".join(f"{v:.1f}" for v in sweep["centre_voxel"]),
            "support_low": " ".join(map(str, sweep["support_low"])),
            "support_high": " ".join(map(str, sweep["support_high"])),
            "beam_axis": max(growth, key=growth.get),
            "width_growth_axis0": f"{growth[0]:.2f}",
            "width_growth_axis1": f"{growth[1]:.2f}",
            "width_growth_axis2": f"{growth[2]:.2f}",
            "valid_fraction_centre_frame": f"{built['valid'][5].mean():.3f}",
            "source_sha256": f.file_digest(built["source"]),
        })
        print(f"{number:2}/59 {kidney}: beam axis {sweep_rows[-1]['beam_axis']}, "
              f"centre frame {100 * built['valid'][5].mean():.0f}% inside the fan", flush=True)

    with open(MANIFEST_DIR / "manifest.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kidney", "plane", "offset_mm"] + [f"pixel_to_world_{r}{c}" for r in range(4) for c in range(4)])
        writer.writerows(manifest_rows)
    with open(MANIFEST_DIR / "sweeps.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(sweep_rows[0]))
        writer.writeheader()
        writer.writerows(sweep_rows)
    digest = hashlib.sha256((MANIFEST_DIR / "manifest.csv").read_bytes()).hexdigest()
    (MANIFEST_DIR / "manifest.sha256").write_text(f"{digest}  manifest.csv\n")
    print(f"\n{len(manifest_rows)} frames from {len(sweep_rows)} kidneys. Manifest SHA-256 {digest}")


if __name__ == "__main__":
    main()
