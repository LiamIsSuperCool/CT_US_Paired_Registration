"""
Build step 4a: audit the orientation and spacing of all 48 TRUSTED CTs, then resample the CTs of
the 39 patients that have paired US to 1.25 mm (src/ctus/markova/ct_cache.py).

Run from the project root:
    .venv/bin/python scripts/build_ct_cache.py
Outputs
    Data/ct_1.25mm/<patient>.npy, <patient>_affine.npy
    outputs/ct_cache/audit.csv     every CT: direction pattern, spacing, original and 1.25 mm shape
    outputs/ct_cache/cache.csv     cached CTs: shape, bytes, SHA-256 of the .npy file
    outputs/ct_cache/summary.txt
"""

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.markova import ct_cache as c
from ctus.markova import geometry as g

OUTPUT = g.PROJECT_ROOT / "outputs" / "ct_cache"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    c.CACHE.mkdir(parents=True, exist_ok=True)

    # Orientation and spacing audit of all 48 CTs
    audit = []
    for path in sorted((g.TRUSTED / "CT_DATA" / "CT_images").glob("*_imgCT.nii.gz")):
        image = nib.load(path)
        spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
        directions = image.affine[:3, :3] / spacing
        pattern = np.round(directions).astype(int)
        audit.append({"patient": path.name[:3],
                      "directions": " ".join(map(str, pattern.ravel())),
                      "axis_aligned": bool(np.allclose(directions, pattern, atol=1e-4)),
                      "spacing_mm": " ".join(f"{s:.3f}" for s in spacing),
                      "shape": "x".join(map(str, image.shape)),
                      "shape_1.25mm": "x".join(map(str, g.ct_grid(path.name[:3] + "L")[1]))})
    with open(OUTPUT / "audit.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    patterns = Counter((a["directions"], a["axis_aligned"]) for a in audit)
    if len(patterns) != 1 or not next(iter(patterns))[1]:
        sys.exit(f"CT orientations differ or are oblique: {dict(patterns)}. Decide before caching.")

    # Cache the CTs of patients with paired US
    patients = sorted({k[:3] for k in g.all_kidneys()})
    rows = []
    for number, patient in enumerate(patients, 1):
        volume, affine = c.build_patient(patient)
        np.save(c.CACHE / f"{patient}.npy", volume)
        np.save(c.CACHE / f"{patient}_affine.npy", affine)
        digest = hashlib.sha256((c.CACHE / f"{patient}.npy").read_bytes()).hexdigest()
        rows.append({"patient": patient, "shape": "x".join(map(str, volume.shape)), "bytes": volume.nbytes,
                     "share_at_air": f"{np.mean(volume <= c.AIR_HU):.3f}", "sha256": digest})
        print(f"{number:2}/{len(patients)} {patient}: {volume.shape}, {volume.nbytes / 1e6:.0f} MB", flush=True)
    with open(OUTPUT / "cache.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    z = Counter(a["spacing_mm"].split()[2] for a in audit if a["patient"] in patients)
    voxels = [int(np.prod(list(map(int, r["shape"].split("x"))))) for r in rows]
    largest = rows[int(np.argmax(voxels))]
    lines = [f"CT audit: {len(audit)} CTs, one orientation for all: directions {next(iter(patterns))[0]} (axis-aligned)",
             f"Cached: {len(rows)} patients with paired US, {sum(r['bytes'] for r in rows) / 1e9:.2f} GB int16",
             f"Slice spacing of the cached CTs (mm: count): " + ", ".join(f"{k}: {v}" for k, v in sorted(z.items())),
             "  (axes coarser than 1.25 mm are upsampled without filtering; finer ones get the 0.87 mm Gaussian)",
             f"Largest at 1.25 mm: patient {largest['patient']}, {largest['shape']} = {max(voxels) / 1e6:.1f} M voxels",
             f"Median size: {np.median(voxels) / 1e6:.1f} M voxels"]
    (OUTPUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
