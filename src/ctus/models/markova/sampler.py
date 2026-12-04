"""
Training pairs: one frozen frame + one 224^3 CT crop of the same patient.

Per step (seeded by (seed, step), so a run can be replayed exactly):
  - a training kidney uniformly, then one of its 11 frozen planes uniformly
  - 75% positive: crop centred on the CT renal pelvis landmark, moved by up to +-20 mm per axis
    (uniform), origin snapped down to a multiple of 8 voxels, kept inside the CT; must contain at
    least one matched row, otherwise redrawn (up to 20 times)
  - 25% distractor: a random crop of the same CT (origin multiple of 8) in which no US cell has
    its partner (every supervised row gets the sink target). If none is found in 50 tries, a
    positive is used instead and counted
  ("random cropping", Markova Sec. 3.1; the 75/25 mix and the +-20 mm are our choices)

Augmentation (Markova Sec. 3.1; parameters not in the paper, our choices), training only:
  - PolyCrop: the outer part of the US frame is set to zero with a random convex polygon:
    5-8 vertices at evenly spaced, jittered angles around the centre of the fan, at 50-100% of the
    fan's largest radius (about 65% of the fan kept on average, at least ~30%); the cells that lose their image leave the loss (loss.us_cell_rows)
  - Gaussian noise: US (after standardisation) sigma ~ U(0, 0.2) on the remaining fan pixels;
    CT (after scaling to [0, 1]) sigma ~ U(0, 0.02), i.e. up to 10 HU
Evaluation frames use augment=False.

Options added for scripts/pilot_v2.py (all off by default, so earlier runs replay unchanged):
  - flip_share: share of training examples whose US frame is mirrored left-right. A frame is a
    plane (z = 0), so mirroring its columns shows the same plane seen from the other side: exactly
    a 180 degree turn of the frame about its depth (beam) axis, FLIP_ABOUT_BEAM. Image, fan mask
    and kidney mask are mirrored and frame_to_ct is multiplied by FLIP_ABOUT_BEAM, so every target
    stays on the same physical point. (TRUSTED probes point head-ward in 36 kidneys and foot-ward
    in 23, so both directions must be learned.)
  - beta, cutoff_cells: shape of the soft target (loss.soft_targets).
  - crop, band_cells, origin_step: crop geometry for a network with a wider view
    (networks.WideDescriptorModel: 288^3 crops, 11 cells dropped at inner faces, origins on
    multiples of 16). Defaults: 224, 4, 8, as described below.
  - distractor_min_sink_rows: a distractor crop must also leave at least this many in-fan US
    cells OUTSIDE the crop (these get the sink target). Default 0 = the old rule (no matched row
    is enough). Needed for 288^3 crops: they cover most of the CT, so under the old rule a
    "distractor" usually just had the frame in its dropped band (rows ignored, nothing learned
    about the sink): about 2 sink rows per example instead of 20.

Option added for scripts/pilot_v3_varied.py (off by default, earlier runs replay unchanged):
  - frames_dir: the folder the US frames come from. Default: Data/frames_v1 (the fixed sweep of
    11 parallel planes). VARIED_FRAMES = Data/frames_varied holds many random planes per kidney
    (random tilt, roll and shift; scripts/build_frames_varied.py), in the same file format. The
    plane is drawn uniformly from however many frames the kidney's file holds (11 for the sweep).

Crop origins are multiples of 8, so crop cell (i, j, k) is whole-CT cell (i, j, k) + origin / 8.

Kept cells (.ai_duo/20261125_135249): the CT encoder has no normalisation and each descriptor sees
68 voxels (30 beyond its own cell on each side), so a crop cell equals the whole-CT cell unless it
is within 4 cells (32 voxels) of a crop face that lies INSIDE the CT. Only kept cells are
candidates and targets. Crops are 224^3 (28 cells), so a crop with all faces inside the CT keeps
the central 20^3 = 8,000 cells. On an axis shorter than 224 voxels the crop covers the whole axis
and both faces are real CT faces (nothing removed).
"""

from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull

from ctus.markova import ct_cache
from ctus.markova import geometry as g
from ctus.markova import loss as L
from ctus.markova import networks as n

FRAMES = g.PROJECT_ROOT / "Data" / "frames_v1"
VARIED_FRAMES = g.PROJECT_ROOT / "Data" / "frames_varied"      # scripts/build_frames_varied.py
CROP = 224
BAND_CELLS = 4
POSITIVE_SHARE = 0.75
JITTER_MM = 20.0
CELL = 8
POLYCROP_VERTICES = (5, 8)
POLYCROP_RADIUS = (0.5, 1.0)
US_NOISE_MAX = 0.2
CT_NOISE_MAX = 0.02
# Frame coordinates (x lateral, y depth, z normal): x -> -x, z -> -z is a 180 degree turn about y.
FLIP_ABOUT_BEAM = np.diag([-1.0, 1.0, -1.0, 1.0])


def polycrop(valid, rng):
    """PolyCrop (Markova Sec. 3.1): `valid` restricted to a random convex polygon around the fan centre."""
    pixels = np.argwhere(valid)
    if len(pixels) < 3:
        return valid
    centre = pixels.mean(axis=0)
    largest = np.linalg.norm(pixels - centre, axis=1).max()
    count = rng.integers(POLYCROP_VERTICES[0], POLYCROP_VERTICES[1] + 1)
    # evenly spaced angles with jitter, so the polygon always surrounds the fan centre
    angles = (np.arange(count) + rng.uniform(-0.4, 0.4, count)) * 2 * np.pi / count + rng.uniform(0, 2 * np.pi)
    radii = rng.uniform(*POLYCROP_RADIUS, count) * largest
    vertices = centre + np.column_stack([np.cos(angles), np.sin(angles)]) * radii[:, None]
    try:
        hull = ConvexHull(vertices)
    except Exception:                                    # degenerate polygon: no crop this time
        return valid
    grid = np.argwhere(np.ones(valid.shape, bool))
    inside = np.all(grid @ hull.equations[:, :2].T + hull.equations[:, 2] <= 0, axis=1).reshape(valid.shape)
    return valid & inside


def frame_to_us(pixel_to_world, size=128, pixel_mm=1.25):
    """4x4 from frame coordinates (mm, origin at the frame centre) to US world."""
    matrix = np.eye(4)
    matrix[:3, 0] = pixel_to_world[:3, 0] / pixel_mm
    matrix[:3, 1] = pixel_to_world[:3, 1] / pixel_mm
    matrix[:3, 2] = pixel_to_world[:3, 2]
    middle = (size - 1) / 2
    matrix[:3, 3] = pixel_to_world[:3, :3] @ [middle, middle, 0] + pixel_to_world[:3, 3]
    return matrix


def us_cell_frame_coordinates(size=128, pixel_mm=1.25):
    """Frame coordinates (mm) of the 256 US cell centres, C order (row-major over [row, column])."""
    centres = np.arange(size // CELL) * CELL + (CELL - 1) / 2
    rows, columns = np.meshgrid(centres, centres, indexing="ij")
    middle = (size - 1) / 2
    return np.column_stack([((columns - middle) * pixel_mm).ravel(), ((rows - middle) * pixel_mm).ravel(),
                            np.zeros(rows.size)])


@lru_cache(maxsize=64)
def _kidney_data(kidney, frames_dir=FRAMES):
    frames = np.load(frames_dir / f"{kidney}.npz")
    kidney_path = frames_dir / f"{kidney}_kidney.npz"
    kidney_pixels = np.load(kidney_path)["kidney"] if kidney_path.exists() else None
    reference = g.reference_transform(kidney)
    pelvis = g.ct_landmarks(kidney)[g.PELVIS]
    return {key: frames[key] for key in frames.files}, kidney_pixels, reference, pelvis


def highest_origin(shape, crop=CROP, step=CELL):
    """
    Largest crop origin per axis: the smallest multiple of 8 whose crop reaches the far CT face (the
    crop is then cut at the face, so that face is a real CT face and its cells are kept). Rounding
    down instead (the first step-6 runs) left the last 4 cells of every far face out of all training
    crops; those never-trained cells then won wrong matches on the whole CT.
    """
    return -(-np.maximum(np.asarray(shape) - crop, 0) // step) * step


def kept_cells(origin, shape, crop=CROP, band_cells=BAND_CELLS):
    """
    Whole-CT cell index range [low, high) per axis of the cells a crop at `origin` may use.
    A face at the CT boundary keeps its cells; a face inside the CT drops BAND_CELLS cells.
    """
    origin, shape = np.asarray(origin), np.asarray(shape)
    end = np.minimum(origin + crop, shape)
    low = np.where(origin > 0, origin // CELL + band_cells, 0)
    high = np.where(end < shape, end // CELL - band_cells, shape // CELL)
    return low, high


def crop_descriptors(descriptors, example):
    """(D, *crop cells) descriptors of the crop -> (kept cells, D), C order, matching the targets."""
    low = example["cell_low"] - example["origin"] // CELL
    high = low + example["crop_cells"]
    return descriptors[:, low[0]:high[0], low[1]:high[1], low[2]:high[2]].flatten(1).T


class TrainingSampler:
    def __init__(self, kidneys, seed, flip_share=0.0, beta=L.BETA_PER_CELL, cutoff_cells=None,
                 crop=CROP, band_cells=BAND_CELLS, origin_step=CELL, distractor_min_sink_rows=0,
                 frames_dir=FRAMES):
        self.distractor_min_sink_rows = distractor_min_sink_rows
        self.frames_dir = frames_dir
        assert crop % CELL == 0 and origin_step % CELL == 0, "crop size and origin step must be whole cells"
        self.crop, self.band_cells, self.origin_step = crop, band_cells, origin_step
        self.kidneys = list(kidneys)
        self.seed = seed
        self.fallbacks = 0
        self.flip_share = flip_share
        self.beta = beta
        self.cutoff_cells = cutoff_cells

    def __call__(self, step):
        rng = np.random.default_rng([self.seed, step])
        kidney = self.kidneys[rng.integers(len(self.kidneys))]
        # 11 for the fixed sweep (the same draw as before), more for the varied frames
        plane = int(rng.integers(len(_kidney_data(kidney, self.frames_dir)[0]["images"])))
        kind = "positive" if rng.random() < POSITIVE_SHARE else "distractor"
        # the extra draw happens only when flipping is switched on, so old runs replay exactly
        flip = self.flip_share > 0 and rng.random() < self.flip_share
        return self.example(kidney, plane, kind, rng, flip=flip)

    def example(self, kidney, plane, kind, rng, jitter_mm=JITTER_MM, augment=True, flip=False):
        frames, kidney_pixels, reference, pelvis = _kidney_data(kidney, self.frames_dir)
        image, valid = frames["images"][plane], frames["valid"][plane]
        if kidney_pixels is None:
            raise FileNotFoundError(f"run scripts/build_training_targets.py first ({kidney}_kidney.npz missing)")
        kidney_plane = kidney_pixels[plane]
        if flip:                                             # mirror the columns (left-right)
            image, valid, kidney_plane = image[:, ::-1].copy(), valid[:, ::-1].copy(), kidney_plane[:, ::-1].copy()
        if augment:
            valid = polycrop(valid, rng)
        in_fan, eligible = L.us_cell_rows(valid, kidney_plane)
        to_ct = reference @ frame_to_us(frames["pixel_to_world"][plane])
        if flip:
            to_ct = to_ct @ FLIP_ABOUT_BEAM
        volume, affine = ct_cache.load(kidney[:3])
        shape = np.array(volume.shape)
        mapped_world = g.apply(to_ct, us_cell_frame_coordinates()[in_fan])
        mapped_grid = g.apply(np.linalg.inv(affine), mapped_world)

        crop_size, step = self.crop, self.origin_step
        highest = highest_origin(shape, crop_size, step)

        def snapped(origin):
            return np.clip(np.floor(origin / step) * step, 0, highest).astype(int)

        def targets(origin):
            low, high = kept_cells(origin, shape, crop_size, self.band_cells)
            crop_voxels = np.minimum(origin + crop_size, shape) - origin
            return L.soft_targets(mapped_grid - origin, low - origin // CELL, high - low, crop_voxels,
                                  beta=self.beta, cutoff_cells=self.cutoff_cells)

        origin = None
        if kind == "distractor":
            for _ in range(50):
                candidate = snapped(rng.uniform(0, highest + step))
                if self.distractor_min_sink_rows:                # stricter rule (wide recipe)
                    low, high = kept_cells(candidate, shape, crop_size, self.band_cells)
                    crop_voxels = np.minimum(candidate + crop_size, shape) - candidate
                    matched_rows, sink_rows = L.row_status(mapped_grid - candidate, low - candidate // CELL,
                                                           high - low, crop_voxels)
                    accept = not matched_rows.any() and sink_rows.sum() >= self.distractor_min_sink_rows
                else:
                    accept = not targets(candidate)[1].any()
                if accept:
                    origin = candidate
                    break
            if origin is None:
                kind = "positive"
                self.fallbacks += 1
        if kind == "positive":
            pelvis_grid = g.apply(np.linalg.inv(affine), [pelvis])[0]
            for _ in range(20):
                jitter = rng.uniform(-jitter_mm, jitter_mm, 3) / g.CT_SPACING_MM
                origin = snapped(pelvis_grid + jitter - crop_size / 2)
                if targets(origin)[1].any() or not in_fan.any():
                    break
        weights, matched, sink = targets(origin)
        low, high = kept_cells(origin, shape, crop_size, self.band_cells)
        crop = n.normalise_ct(volume[origin[0]:origin[0] + crop_size, origin[1]:origin[1] + crop_size,
                                     origin[2]:origin[2] + crop_size])
        us = n.normalise_us(image, valid)
        if augment:
            us = np.where(valid, us + rng.uniform(0, US_NOISE_MAX) * rng.standard_normal(us.shape, np.float32), 0).astype(np.float32)
            crop = crop + np.float32(rng.uniform(0, CT_NOISE_MAX)) * rng.standard_normal(crop.shape, np.float32)
        return {"kidney": kidney, "plane": plane, "kind": kind, "origin": origin, "flip": bool(flip),
                "us": us, "ct": crop, "valid": valid,
                "in_fan": in_fan, "eligible": eligible, "weights": weights.astype(np.float32),
                "matched": matched, "sink": sink, "mapped_voxels": mapped_grid - low * CELL,
                "crop_cells": high - low, "cell_low": low,
                "frame_to_ct": to_ct, "ct_affine": affine}
