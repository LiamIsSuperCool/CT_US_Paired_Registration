"""
Varied US frames for Model A: many random planes per kidney instead of the fixed 11-plane sweep.

Why: the fixed sweep (Data/frames_v1: 11 parallel planes, 5 mm apart) gives the network almost no
variety of views; it memorised the training kidneys (100% on training, 11% on held-out kidneys).
Markova et al. trained on thousands of freehand frames from many probe angles, so varied planes
are closer to the paper than the fixed sweep was.

What a varied frame is (same format and conventions as Data/frames_v1)
----------------------------------------------------------------------
Start from the central plane of the fixed sweep (lateral x depth, at the centre of the image
support) and move it like a hand-held probe would move:
    tilt   the plane normal is turned away from the elevation axis by up to MAX_TILT_DEG (35 deg),
           in a random direction (uniform over the cap of directions, the rule of Liam's
           slice_generator.generate_random_planes)
    roll   the frame is turned in its own plane by up to +-MAX_ROLL_DEG (30 deg)
    shift  the plane centre is moved by up to +-MAX_ELEVATION_SHIFT_MM (25 mm, the span of the
           fixed sweep) along elevation and up to +-MAX_IN_PLANE_SHIFT_MM (10 mm) along lateral
           and depth
Plane placement uses only the US image (support centre and axes): no masks, no landmarks, exactly
as for the fixed sweep. (Liam's planes are placed on the kidney landmarks; we do not do that.)
Frames: 128 x 128 pixels of 1.25 mm, pixel (column c, row r) at
    plane_centre + (c - 63.5) * 1.25 mm * column_direction + (r - 63.5) * 1.25 mm * row_direction

Rendering (as frames.render_frame, but for any plane orientation)
-----------------------------------------------------------------
The plane is sampled 4x finer than the frame (0.3125 mm, about one US voxel) with linear
interpolation, low-pass filtered in the plane with the same Gaussian (sigma 0.87 mm, normalised by
the support), and every 4th sample is kept. A pixel is valid when it lies inside the support.
Check: with tilt = roll = shift = 0 this reproduces the central frame of Data/frames_v1
(--check prints the difference).

Which kidneys: the pilot's 42 training kidneys and its 5 held-out kidneys (scripts/pilot.py
split()). Fold 1 (the final test fold) is NOT built, so it cannot leak into training.

Deviation from the paper, labelled: these are still planes cut from one 3D US volume per kidney
(TRUSTED has no freehand 2D sweeps), not real freehand frames.

Run from the project root (3 processes, ~5 GB of RAM each; more ran out of RAM). Kidneys whose files are already
complete are kept, so an interrupted build can simply be started again:
    nohup .venv/bin/python3 -W ignore scripts/build_frames_varied.py > outputs/build_frames_varied.log 2>&1 &
    .venv/bin/python3 scripts/build_frames_varied.py --qc-only  # QC of an existing build
Outputs
    Data/frames_varied/<kidney>.npz          images (N,128,128) float32, valid (N,128,128) bool,
                                             pixel_to_world (N,4,4), offsets_mm (N,) elevation shift,
                                             tilt_deg (N,), roll_deg (N,), in_plane_shift_mm (N,2)
    Data/frames_varied/<kidney>_kidney.npz   kidney (N,128,128) bool: GT US kidney mask in each
                                             frame (evaluation rows and QC only, never an input)
    outputs/frames_varied/manifest.csv       one row per frame: geometry and kidney area
    outputs/frames_varied/qc_summary.txt     counts, and the ground-truth check (US kidney vs CT kidney)
    outputs/frames_varied/qc_frames.png      example frames with the kidney outline
    outputs/frames_varied/qc_ground_truth.png   the same frames next to the CT cut along frame_to_ct
"""

import argparse
import csv
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pilot
from ctus.markova import ct_cache
from ctus.markova import frames as f
from ctus.markova import geometry as g
from ctus.markova import sampler as s

FRAMES_DIR = g.PROJECT_ROOT / "Data" / "frames_varied"
OUTPUT = g.PROJECT_ROOT / "outputs" / "frames_varied"

FRAMES_PER_KIDNEY = 200
MAX_TILT_DEG = 35.0
MAX_ROLL_DEG = 30.0
MAX_ELEVATION_SHIFT_MM = 25.0
MAX_IN_PLANE_SHIFT_MM = 10.0
SEED = 0
SUPERSAMPLING = 4                    # fine samples per frame pixel (1.25 mm / 4 = 0.3125 mm)
ENOUGH_KIDNEY_MM2 = 100              # as scripts/frames_qc.py


# ----------------------------------------------------------------------------------------
# Random planes
# ----------------------------------------------------------------------------------------

def rotation_about(axis, angle_rad):
    """3x3 rotation by `angle_rad` about the unit vector `axis` (Rodrigues' formula)."""
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle_rad) * cross + (1 - np.cos(angle_rad)) * cross @ cross


def random_planes(sweep, count, rng):
    """`count` random planes around the central plane of the fixed sweep. One dict per plane."""
    lateral, depth, elevation = sweep["lateral"], sweep["depth"], sweep["elevation"]
    planes = []
    for _ in range(count):
        # tilt: uniform over the cap of directions within MAX_TILT_DEG of the elevation axis
        tilt = np.arccos(rng.uniform(np.cos(np.radians(MAX_TILT_DEG)), 1.0))
        azimuth = rng.uniform(0, 2 * np.pi)
        roll = np.radians(rng.uniform(-MAX_ROLL_DEG, MAX_ROLL_DEG))
        tilt_axis = np.cos(azimuth) * lateral + np.sin(azimuth) * depth          # lies in the central plane
        turn = rotation_about(tilt_axis, tilt) @ rotation_about(elevation, roll)
        shift = np.array([rng.uniform(-MAX_IN_PLANE_SHIFT_MM, MAX_IN_PLANE_SHIFT_MM),
                          rng.uniform(-MAX_IN_PLANE_SHIFT_MM, MAX_IN_PLANE_SHIFT_MM),
                          rng.uniform(-MAX_ELEVATION_SHIFT_MM, MAX_ELEVATION_SHIFT_MM)])
        centre = sweep["centre_world"] + shift[0] * lateral + shift[1] * depth + shift[2] * elevation
        matrix = f.pixel_to_world_matrix(centre, turn @ lateral, turn @ depth)
        planes.append({"pixel_to_world": matrix, "tilt_deg": np.degrees(tilt), "roll_deg": np.degrees(roll),
                       "shift_mm": shift})
    return planes


# ----------------------------------------------------------------------------------------
# Rendering a plane of any orientation
# ----------------------------------------------------------------------------------------

def full_support(volume):
    """The image support at full resolution (bool, same shape as the volume), slice by slice."""
    support = np.zeros(volume.data.shape, bool)
    for k in range(volume.data.shape[f.ELEVATION]):
        support[:, :, k] = volume.support_slice(k)
    return support


def render_oblique_frame(volume, support, pixel_to_world, size=f.FRAME_SIZE, sigma_mm=f.ANTI_ALIAS_SIGMA_MM):
    """One frame on any plane. Returns (image float32 [row, column], valid bool [row, column])."""
    fine_mm = f.PIXEL_MM / SUPERSAMPLING
    sigma_fine = sigma_mm / fine_mm
    margin = int(np.ceil(4 * sigma_fine))                                  # fine samples around the frame
    fine_index = (np.arange((size - 1) * SUPERSAMPLING + 1 + 2 * margin) - margin) / SUPERSAMPLING
    rows, columns = np.meshgrid(fine_index, fine_index, indexing="ij")     # in frame pixel units
    pixels = np.stack([columns, rows, np.zeros_like(rows), np.ones_like(rows)], axis=-1)
    world = (pixels @ pixel_to_world.T)[..., :3]
    voxel = g.apply(np.linalg.inv(volume.affine), world.reshape(-1, 3)).T

    values = ndimage.map_coordinates(volume.data, voxel, order=1, mode="constant", cval=0,
                                     output=np.float32).reshape(rows.shape)
    inside = ndimage.map_coordinates(support.view(np.uint8), voxel, order=1, mode="constant", cval=0,
                                     output=np.float32).reshape(rows.shape)
    # the same low-pass as the fixed sweep: Gaussian in the plane, normalised by the support
    smoothed = ndimage.gaussian_filter(values * inside, sigma_fine, truncate=4.0)
    smoothed_support = ndimage.gaussian_filter(inside, sigma_fine, truncate=4.0)
    filtered = np.where(smoothed_support > 1e-3, smoothed / np.maximum(smoothed_support, 1e-3), 0)

    keep = slice(margin, margin + (size - 1) * SUPERSAMPLING + 1, SUPERSAMPLING)     # the frame's own pixels
    valid = inside[keep, keep] >= 0.5
    return np.where(valid, filtered[keep, keep], 0).astype(np.float32), valid


def kidney_in_frames(kidney, pixel_to_world):
    """GT US kidney mask sampled at every pixel of every frame (nearest voxel); as build_training_targets.py."""
    image = nib.load(g.us_mask_path(kidney))
    mask = np.asarray(image.dataobj) > 0
    to_voxel = np.linalg.inv(image.affine)
    sampled = []
    for matrix in pixel_to_world:
        voxel = g.apply(to_voxel, f.pixel_world_coordinates(matrix).reshape(-1, 3))
        sampled.append(ndimage.map_coordinates(mask, voxel.T, order=0, mode="constant", cval=0)
                       .reshape(f.FRAME_SIZE, f.FRAME_SIZE).astype(bool))
    return np.stack(sampled)


# ----------------------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------------------

def kidneys_to_build():
    """The pilot's training and held-out kidneys. Fold 1 is never built."""
    training, held_out, _ = pilot.split()
    fold1 = set(g.read_folds()[pilot.OUTER_TEST_FOLD])
    kidneys = sorted(training + held_out)
    assert not fold1 & set(kidneys), "a fold 1 kidney is in the build list"
    return kidneys


def already_built(kidney):
    """True when both files of a kidney exist, can be read and hold FRAMES_PER_KIDNEY frames."""
    try:
        frames = np.load(FRAMES_DIR / f"{kidney}.npz")["images"]
        kidney_pixels = np.load(FRAMES_DIR / f"{kidney}_kidney.npz")["kidney"]
        return len(frames) == len(kidney_pixels) == FRAMES_PER_KIDNEY
    except Exception:                    # missing or cut short by an interrupted build
        return False


def save_whole(path, **arrays):
    """Write an .npz under a temporary name and rename it, so an interrupted build leaves no half file."""
    temporary = path.with_name("unfinished_" + path.name)
    np.savez_compressed(temporary, **arrays)
    temporary.rename(path)


def manifest_rows(kidney):
    """One manifest row per saved frame of a kidney (read back from its files)."""
    data = np.load(FRAMES_DIR / f"{kidney}.npz")
    kidney_pixels = np.load(FRAMES_DIR / f"{kidney}_kidney.npz")["kidney"]
    return [{"kidney": kidney, "plane": plane, "tilt_deg": f"{data['tilt_deg'][plane]:.2f}",
             "roll_deg": f"{data['roll_deg'][plane]:.2f}",
             "shift_lateral_mm": f"{data['in_plane_shift_mm'][plane, 0]:.2f}",
             "shift_depth_mm": f"{data['in_plane_shift_mm'][plane, 1]:.2f}",
             "shift_elevation_mm": f"{data['offsets_mm'][plane]:.2f}",
             "inside_fan": f"{data['valid'][plane].mean():.3f}",
             "kidney_mm2": f"{kidney_pixels[plane].sum() * f.PIXEL_MM ** 2:.0f}",
             **{f"pixel_to_world_{r}{c}": f"{data['pixel_to_world'][plane, r, c]:.6f}"
                for r in range(4) for c in range(4)}}
            for plane in range(len(data["images"]))]


def build_kidney(kidney):
    """Render and save the varied frames of one kidney (skipped when its files are already complete).
    Returns its manifest rows and a check line."""
    if already_built(kidney):
        return kidney, manifest_rows(kidney), "already built, kept"
    volume = f.UltrasoundVolume.load(g.us_image_path(kidney))
    support = full_support(volume)
    sweep = f.sweep_geometry(volume)
    # seeded by the kidney's name, so one kidney can be rebuilt alone and gives the same planes
    rng = np.random.default_rng([SEED, int(kidney[:3]), kidney[3] == "R"])
    planes = random_planes(sweep, FRAMES_PER_KIDNEY, rng)
    rendered = [render_oblique_frame(volume, support, plane["pixel_to_world"]) for plane in planes]
    images = np.stack([image for image, _ in rendered])
    valid = np.stack([v for _, v in rendered])
    pixel_to_world = np.stack([plane["pixel_to_world"] for plane in planes])
    shifts = np.stack([plane["shift_mm"] for plane in planes])

    # check of the renderer: no tilt, roll or shift must reproduce the fixed sweep's central frame
    central = np.load(s.FRAMES / f"{kidney}.npz")
    again, again_valid = render_oblique_frame(volume, support, central["pixel_to_world"][5])
    both = again_valid & central["valid"][5]
    difference = np.abs(again - central["images"][5])[both]
    check = (f"central frame re-rendered: mean |difference| {difference.mean():.2f} grey levels (of 255), "
             f"valid masks agree on {np.mean(again_valid == central['valid'][5]):.1%} of pixels")

    kidney_pixels = kidney_in_frames(kidney, pixel_to_world)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    save_whole(FRAMES_DIR / f"{kidney}.npz", images=images, valid=valid, pixel_to_world=pixel_to_world,
               offsets_mm=shifts[:, 2], tilt_deg=np.array([plane["tilt_deg"] for plane in planes]),
               roll_deg=np.array([plane["roll_deg"] for plane in planes]), in_plane_shift_mm=shifts[:, :2])
    save_whole(FRAMES_DIR / f"{kidney}_kidney.npz", kidney=kidney_pixels)
    return kidney, manifest_rows(kidney), check


# ----------------------------------------------------------------------------------------
# QC: does the ground-truth frame_to_ct put the US kidney on the CT kidney?
# ----------------------------------------------------------------------------------------

@lru_cache(maxsize=2)
def ct_kidney_mask(patient):
    """GT CT kidney mask of a patient (bool) and its affine; kept in memory for the frames of one kidney."""
    image = nib.load(g.ct_mask_path(patient + "L"))            # the path only uses the patient number
    return np.asarray(image.dataobj) > 0, image.affine


def ct_along_frame(kidney, pixel_to_world):
    """The CT (HU) and the CT kidney mask cut along one frame, through the ground-truth frame_to_ct
    (reference transform x frame geometry: exactly what the sampler uses for the training targets)."""
    frame_to_ct = g.reference_transform(kidney) @ s.frame_to_us(pixel_to_world)
    points = g.apply(frame_to_ct, frame_grid_mm())
    volume, affine = ct_cache.load(kidney[:3])
    hu = ndimage.map_coordinates(volume, g.apply(np.linalg.inv(affine), points).T, order=1, mode="constant",
                                 cval=-1024, output=np.float32).reshape(f.FRAME_SIZE, f.FRAME_SIZE)
    mask, mask_affine = ct_kidney_mask(kidney[:3])
    in_mask = ndimage.map_coordinates(mask, g.apply(np.linalg.inv(mask_affine), points).T, order=0,
                                      mode="constant", cval=0).reshape(f.FRAME_SIZE, f.FRAME_SIZE).astype(bool)
    return hu, in_mask


def frame_grid_mm():
    """Frame coordinates (mm, origin at the frame centre) of every pixel, C order over [row, column]."""
    rows, columns = np.meshgrid(np.arange(f.FRAME_SIZE), np.arange(f.FRAME_SIZE), indexing="ij")
    middle = (f.FRAME_SIZE - 1) / 2
    return np.column_stack([((columns - middle) * f.PIXEL_MM).ravel(), ((rows - middle) * f.PIXEL_MM).ravel(),
                            np.zeros(rows.size)])


def dice(a, b):
    return 2 * np.sum(a & b) / max(np.sum(a) + np.sum(b), 1)


def ground_truth_overlap(kidney, folder, planes):
    """Dice between the US kidney (in the frame) and the CT kidney (cut along frame_to_ct), frames with kidney."""
    data, kidney_pixels = np.load(folder / f"{kidney}.npz"), np.load(folder / f"{kidney}_kidney.npz")["kidney"]
    values = []
    for plane in planes:
        if kidney_pixels[plane].sum() * f.PIXEL_MM ** 2 < ENOUGH_KIDNEY_MM2:
            continue
        _, in_ct_mask = ct_along_frame(kidney, data["pixel_to_world"][plane])
        values.append(dice(kidney_pixels[plane], in_ct_mask))
    return values


def quality_check(kidneys):
    rows = list(csv.DictReader(open(OUTPUT / "manifest.csv")))
    tilt = np.array([float(r["tilt_deg"]) for r in rows])
    roll = np.array([float(r["roll_deg"]) for r in rows])
    area = np.array([float(r["kidney_mm2"]) for r in rows])
    fan = np.array([float(r["inside_fan"]) for r in rows])
    per_kidney = len(rows) // len(kidneys)
    with_kidney = (area >= ENOUGH_KIDNEY_MM2).reshape(len(kidneys), per_kidney).mean(axis=1)

    # ground truth: US kidney against CT kidney through frame_to_ct, varied frames vs the fixed sweep
    training, held_out, reference = pilot.split()
    others = [k for k in training if k not in reference]
    check_kidneys = held_out + reference + others[::len(others) // 3][:3]          # only kidneys that were built
    varied, fixed = [], []
    for kidney in check_kidneys:
        varied += ground_truth_overlap(kidney, FRAMES_DIR, range(0, per_kidney, 10))
        fixed += ground_truth_overlap(kidney, s.FRAMES, range(11))

    lines = [
        f"Varied frames: {len(kidneys)} kidneys x {per_kidney} planes = {len(rows)} frames "
        f"(pilot training + held-out kidneys; fold 1 not built).",
        f"Tilt of the plane normal from the elevation axis: median {np.median(tilt):.1f} deg, "
        f"range {tilt.min():.1f}-{tilt.max():.1f} deg",
        f"Roll in the plane: range {roll.min():+.1f} to {roll.max():+.1f} deg",
        f"Shift: up to +-{MAX_ELEVATION_SHIFT_MM:g} mm along elevation, +-{MAX_IN_PLANE_SHIFT_MM:g} mm in the plane",
        f"Inside the fan: median {np.median(fan):.0%} of a frame (fixed sweep: 46% on central planes)",
        f"Frames showing >= {ENOUGH_KIDNEY_MM2} mm^2 of kidney: {np.mean(area >= ENOUGH_KIDNEY_MM2):.0%} of all frames; "
        f"per kidney min {with_kidney.min():.0%}, median {np.median(with_kidney):.0%}",
        f"Kidney area in those frames: median {np.median(area[area >= ENOUGH_KIDNEY_MM2]):.0f} mm^2",
        "",
        f"Ground-truth check on {len(check_kidneys)} kidneys ({' '.join(check_kidneys)}):",
        "  Dice between the GT US kidney in the frame and the GT CT kidney cut along frame_to_ct",
        f"  varied frames: median {np.median(varied):.2f} (10-90% {np.percentile(varied, 10):.2f}-"
        f"{np.percentile(varied, 90):.2f}, {len(varied)} frames)",
        f"  fixed sweep  : median {np.median(fixed):.2f} (10-90% {np.percentile(fixed, 10):.2f}-"
        f"{np.percentile(fixed, 90):.2f}, {len(fixed)} frames)",
        "  (the same reference transform is used for both, so the two should be about equal; a wrong",
        "   pixel_to_world for the varied frames would give a Dice near 0)",
    ]
    (OUTPUT / "qc_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # Pictures: 3 kidneys x 6 varied frames. Sheet 1 the US frames, sheet 2 the CT cut along frame_to_ct.
    picture_kidneys, picture_planes = ["510L", "610L", "398R"], [0, 1, 2, 3, 4, 5]
    us_figure, us_axes = plt.subplots(len(picture_kidneys), len(picture_planes), figsize=(18, 9.5))
    ct_figure, ct_axes = plt.subplots(len(picture_kidneys), len(picture_planes), figsize=(18, 9.5))
    for row, kidney in enumerate(picture_kidneys):
        data, kidney_pixels = np.load(FRAMES_DIR / f"{kidney}.npz"), np.load(FRAMES_DIR / f"{kidney}_kidney.npz")["kidney"]
        for column, plane in enumerate(picture_planes):
            title = (f"{kidney} frame {plane}: tilt {data['tilt_deg'][plane]:.0f}°, roll {data['roll_deg'][plane]:+.0f}°, "
                     f"shift {data['offsets_mm'][plane]:+.0f} mm")
            hu, in_ct_mask = ct_along_frame(kidney, data["pixel_to_world"][plane])
            for axis, picture, limits in ((us_axes[row, column], data["images"][plane], (0, 255)),
                                          (ct_axes[row, column], hu, (-200, 300))):
                axis.imshow(picture, cmap="gray", vmin=limits[0], vmax=limits[1])
                if kidney_pixels[plane].any():
                    axis.contour(kidney_pixels[plane], [0.5], colors="red", linewidths=1.0)
                axis.set_title(title, fontsize=9)
                axis.axis("off")
            us_axes[row, column].contour(data["valid"][plane], [0.5], colors="cyan", linewidths=0.5)
            if in_ct_mask.any():
                ct_axes[row, column].contour(in_ct_mask, [0.5], colors="yellow", linewidths=1.0)
    us_figure.suptitle("Varied US frames (random tilt, roll and shift). Cyan = edge of the fan, red = GT US kidney (QC only).",
                       fontsize=12)
    ct_figure.suptitle("The CT cut along the same frames through the ground-truth frame_to_ct. Red = GT US kidney of the "
                       "frame, yellow = GT CT kidney: they should lie on each other.", fontsize=12)
    for figure, name in ((us_figure, "qc_frames.png"), (ct_figure, "qc_ground_truth.png")):
        figure.tight_layout()
        figure.savefig(OUTPUT / name, dpi=110)
        plt.close(figure)
    print(f"\nPictures: {OUTPUT / 'qc_frames.png'}, {OUTPUT / 'qc_ground_truth.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qc-only", action="store_true", help="skip the build, only check an existing one")
    parser.add_argument("--processes", type=int, default=3, help="kidneys built at the same time (~5 GB RAM each)")
    arguments = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    kidneys = kidneys_to_build()
    if not arguments.qc_only:
        print(f"Building {FRAMES_PER_KIDNEY} varied frames for each of {len(kidneys)} kidneys "
              f"(tilt <= {MAX_TILT_DEG:g} deg, roll <= {MAX_ROLL_DEG:g} deg) into {FRAMES_DIR}", flush=True)
        manifest = []
        with Pool(arguments.processes) as pool:
            for number, (kidney, rows, check) in enumerate(pool.imap(build_kidney, kidneys), 1):
                manifest += rows
                with_kidney = np.mean([float(r["kidney_mm2"]) >= ENOUGH_KIDNEY_MM2 for r in rows])
                print(f"{number:2}/{len(kidneys)} {kidney}: kidney visible in {with_kidney:.0%} of frames | {check}",
                      flush=True)
        with open(OUTPUT / "manifest.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
    quality_check(kidneys)


if __name__ == "__main__":
    main()
