"""
Build training examples: one 2D US frame, one 3D CT crop, and the
ground-truth location in the CT of every cell of the US descriptor grid.
"""

from pathlib import Path

import numpy as np
import nibabel as nib
from matplotlib.path import Path as PolygonPath
from scipy import ndimage
from scipy.spatial import ConvexHull

from .slices import (FRAME_DEPTH_PIXELS, FRAME_WIDTH_PIXELS, frame_world_coordinates,
                     kidney_offset_range, sample_volume)
from .transforms import apply_transform

# The networks output one descriptor per 8x8 (or 8x8x8) block of pixels.
# Descriptor cell k sits at input pixel 8k (the centre of its receptive field).
CELL_SIZE = 8

# 5-fold cross-validation splits from the TRUSTED README.txt (patient IDs in the test set)
CV_FOLDS = {
    1: ['263', '794', '592', '206', '579', '915', '250', '905', '249'],
    2: ['561', '418', '636', '258', '283', '737', '610', '517', '801'],
    3: ['443', '506', '641', '398', '711', '532', '371', '721', '735', '680'],
    4: ['755', '510', '701', '948', '329', '239', '284', '656', '704', '399'],
    5: ['861', '200', '220', '716', '348', '466', '738', '314', '832', '406'],
}


def normalise_ct(hounsfield_units):
    """Clip CT values to [-400, 600] HU and scale them to about [-1, 1]."""

    return (np.clip(hounsfield_units, -400, 600) - 100) / 500


def normalise_us(us_values):
    """Scale 8-bit ultrasound values to [0, 1]. Outside the fan stays 0."""

    return us_values / 255.0


class KidneyCase:
    """
    All preprocessed data for one kidney: its US volume, the CT volume of the
    same patient, and the ground-truth US -> CT transform.
    """

    # CT volumes (and kidney masks) already loaded, by patient ID, so that the
    # left and right kidney of one patient share a single copy in memory
    loaded_ct = {}

    def __init__(self, preprocessed_root, kidney_id):
        preprocessed_root = Path(preprocessed_root)
        patient_id = kidney_id[:3]

        self.kidney_id = kidney_id

        if patient_id not in KidneyCase.loaded_ct:
            ct_image = nib.load(preprocessed_root / "CT" / f"{patient_id}_imgCT.nii.gz")
            ct = normalise_ct(np.asarray(ct_image.dataobj, dtype=np.float32)).astype(np.float16)
            ct_mask = np.asarray(nib.load(preprocessed_root / "CT" / f"{patient_id}_maskCT.nii.gz").dataobj).astype(np.uint8)
            KidneyCase.loaded_ct[patient_id] = (ct, ct_image.affine, ct_mask)

        self.ct, self.ct_affine, self.ct_mask = KidneyCase.loaded_ct[patient_id]

        us_image = nib.load(preprocessed_root / "US" / f"{kidney_id}_imgUS.nii.gz")
        self.us = normalise_us(np.asarray(us_image.dataobj, dtype=np.float32)).astype(np.float32)
        self.us_affine = us_image.affine

        self.us_fov = np.asarray(nib.load(preprocessed_root / "US" / f"{kidney_id}_fovUS.nii.gz").dataobj).astype(np.float32)
        self.us_mask = np.asarray(nib.load(preprocessed_root / "US" / f"{kidney_id}_maskUS.nii.gz").dataobj)

        # Distance (mm) of every US voxel to the kidney surface, negative inside
        # the kidney. The ground truth is fitted to the kidney, so it is most
        # trustworthy close to it.
        spacing = np.linalg.norm(self.us_affine[:3, :3], axis=0)
        kidney = self.us_mask > 0
        self.us_kidney_distance = np.where(kidney,
                                           -ndimage.distance_transform_edt(kidney, sampling=spacing),
                                           ndimage.distance_transform_edt(~kidney, sampling=spacing)).astype(np.float32)

        self.us_to_ct = np.loadtxt(preprocessed_root / "ground_truth" / f"{kidney_id}_us_to_ct.txt")


def cut_frame(case, tilt_degrees, offset_mm, pixel_size_mm=1.25):
    """
    Cut one 2D frame out of the case's US volume.

    Returns the frame image, its fan mask, and the world position (US space)
    of every pixel.
    """

    world = frame_world_coordinates(case.us_affine, case.us.shape, tilt_degrees, offset_mm, pixel_size_mm)

    frame = sample_volume(case.us, case.us_affine, world, order=1)
    fan = sample_volume(case.us_fov, case.us_affine, world, order=1) > 0.5

    return frame * fan, fan, world


def random_polygon_crop(fan, rng, number_of_corners=8):
    """
    PolyCrop augmentation (Markova et al. 2022).

    Keep only the part of the fan inside a random convex polygon, so the
    network cannot learn the shape of the ultrasound field of view and must
    use the image content instead.
    """

    rows, columns = np.nonzero(fan)

    if len(rows) < 100:
        return fan

    # Random corners around the centre of the fan, at 60-100% of its
    # half-size, so that mainly the outer part of the fan is removed
    centre_row, centre_column = rows.mean(), columns.mean()
    half_height = (rows.max() - rows.min()) / 2
    half_width = (columns.max() - columns.min()) / 2

    angles = np.sort(rng.uniform(0, 2 * np.pi, number_of_corners))
    radii = rng.uniform(0.6, 1.0, number_of_corners)

    corner_rows = centre_row + radii * half_height * np.sin(angles)
    corner_columns = centre_column + radii * half_width * np.cos(angles)
    corners = np.column_stack([corner_columns, corner_rows])

    hull = ConvexHull(corners)
    polygon = PolygonPath(corners[hull.vertices])

    # Test every pixel against the polygon
    all_rows, all_columns = np.mgrid[0:fan.shape[0], 0:fan.shape[1]]
    pixel_positions = np.column_stack([all_columns.ravel(), all_rows.ravel()])

    inside = polygon.contains_points(pixel_positions).reshape(fan.shape)

    return fan & inside


def cut_cube(volume, start, size, fill_value):
    """Cut a cube of `size` voxels starting at `start`, padding with fill_value where the volume ends."""

    stop = start + size
    cube = volume[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]

    padding = [(0, size - length) for length in cube.shape]

    return np.pad(cube, padding, constant_values=fill_value)


def crop_ct(case, centre_world, crop_size):
    """
    Cut a cube of crop_size voxels out of the CT, centred near centre_world.

    The cube is moved to stay inside the CT where possible, and padded with
    the value of air when the CT is smaller than the cube.

    Returns the crop and the voxel index of its first corner.
    """

    centre_voxel = nib.affines.apply_affine(np.linalg.inv(case.ct_affine), centre_world)

    start = np.round(centre_voxel - crop_size / 2).astype(int)
    start = np.clip(start, 0, np.maximum(np.array(case.ct.shape) - crop_size, 0))

    crop = cut_cube(case.ct, start, crop_size, fill_value=normalise_ct(-1000.0))

    return crop, start


def kidney_fraction_per_cell(mask):
    """
    Share of every descriptor cell that is kidney, for the segmentation target.

    Descriptor cell k sits at pixel 8k, so it covers pixels 8k-4 to 8k+3
    along every axis. Works for 2D frames and 3D crops.
    """

    half = CELL_SIZE // 2
    cells = [length // CELL_SIZE for length in mask.shape]

    padded = np.pad(mask.astype(np.float32), half)
    padded = padded[tuple(slice(0, n * CELL_SIZE) for n in cells)]

    # Reshape (24*8, 32*8) into (24, 8, 32, 8) and average every 8x8 block
    blocks = padded.reshape([size for n in cells for size in (n, CELL_SIZE)])

    return blocks.mean(axis=tuple(range(1, 2 * len(cells), 2)))


def augment_intensities(frame, ct_crop, rng):
    """
    Random brightness and contrast changes, so the networks cannot rely on
    the exact grey values of particular patients or scanner settings.
    """

    # US: gamma curve (brightens or darkens mid-grey values) and contrast
    frame = np.clip(frame, 0, None) ** rng.uniform(0.7, 1.4) * rng.uniform(0.8, 1.2)

    # CT: contrast and brightness
    ct_crop = ct_crop * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)

    return frame, ct_crop


def make_training_example(case, rng, ct_crop_size=160, kidney_probability=0.8,
                          max_tilt_degrees=30, max_crop_shift_mm=50, polycrop_probability=0.5,
                          noise_std=0.03, max_zoom=0.15, augment=True, correspondence_margin_mm=None):
    """
    Create one random training example from one kidney case.

    With augment=False the frame is cut at its true scale, without PolyCrop,
    noise or intensity changes (used to monitor accuracy during training).

    correspondence_margin_mm: if given, only US cells within this distance of
    the kidney are used for the matching loss; other cells inside the fan are
    ignored (neither matched nor sent to the sink), because the kidney-based
    ground truth may not hold for tissue far from the kidney. None = use all
    cells, as in Markova et al.

    Returns a dictionary with
        us_frame      (1, 192, 256) float32 image
        ct_crop       (1, S, S, S)  float32 image
        target_cells  (N, 3) position of each US cell's true match, in CT-crop cell units
        matched       (N,)   True when the US cell has a true match inside the CT crop
        us_kidney     (1, 24, 32)       share of each US cell that is kidney
        ct_kidney     (1, S/8, S/8, S/8) share of each CT cell that is kidney
        cell_world_us (N, 3) world position (US space, mm) of each US cell
        cell_distance_mm (N,) distance of each US cell to the kidney (negative inside)
        use_in_loss   (N,)   False for fan cells ignored by the matching loss
    where N = number of cells of the US descriptor grid (24 x 32 = 768).
    """

    tilt = rng.uniform(-max_tilt_degrees, max_tilt_degrees)

    # Most frames should cut through the kidney, some anywhere in the volume
    if rng.random() < kidney_probability:
        lowest, highest = kidney_offset_range(case.us_mask, case.us_affine, tilt)
    else:
        lowest, highest = -60.0, 60.0

    offset = rng.uniform(lowest, highest)

    # Scale augmentation: kidneys differ in size between patients and between
    # CT and US, so show the US frame slightly zoomed in or out. The world
    # position of every pixel stays exact, so the ground truth stays correct.
    if augment:
        pixel_size = 1.25 * rng.uniform(1 - max_zoom, 1 + max_zoom)
    else:
        pixel_size = 1.25

    frame, fan, world = cut_frame(case, tilt, offset, pixel_size)

    if augment and rng.random() < polycrop_probability:
        fan = random_polygon_crop(fan, rng)

    # Speckle-like noise inside the fan, then blank everything outside it
    if augment:
        frame = frame + rng.normal(0, noise_std, frame.shape)

    frame = frame * fan

    # Kidney in the frame (zero where the fan was cropped away, since the
    # network cannot see the kidney there)
    frame_kidney = (sample_volume(case.us_mask.astype(np.float32), case.us_affine, world, order=1) > 0.5) & fan

    # World position (US space) and fan membership of each descriptor cell
    cell_world = world[::CELL_SIZE, ::CELL_SIZE].reshape(-1, 3)
    cell_in_fan = fan[::CELL_SIZE, ::CELL_SIZE].reshape(-1)

    cell_distance = sample_volume(case.us_kidney_distance, case.us_affine, cell_world, order=1)

    if correspondence_margin_mm is None:
        use_in_loss = np.ones(len(cell_world), dtype=bool)
    else:
        use_in_loss = ~cell_in_fan | (cell_distance <= correspondence_margin_mm)

    # Where each cell truly lies in the CT (world mm)
    cell_in_ct = apply_transform(case.us_to_ct, cell_world)

    # Choose the CT crop around the frame's content, with a random shift
    if cell_in_fan.any():
        centre = cell_in_ct[cell_in_fan].mean(axis=0)
    else:
        centre = cell_in_ct.mean(axis=0)

    centre = centre + rng.uniform(-max_crop_shift_mm, max_crop_shift_mm, 3)

    ct_crop, crop_start = crop_ct(case, centre, ct_crop_size)
    ct_kidney = cut_cube(case.ct_mask, crop_start, ct_crop_size, fill_value=0)

    if augment:
        frame, ct_crop = augment_intensities(frame, ct_crop, rng)
        frame = frame * fan

    # Convert the true CT positions into crop cell coordinates
    cell_in_ct_voxels = nib.affines.apply_affine(np.linalg.inv(case.ct_affine), cell_in_ct)
    target_cells = (cell_in_ct_voxels - crop_start) / CELL_SIZE

    cells_per_side = int(np.ceil(ct_crop_size / CELL_SIZE))
    inside_crop = np.all((target_cells > -0.5) & (target_cells < cells_per_side - 0.5), axis=1)

    return {
        "us_frame": frame[None].astype(np.float32),
        "ct_crop": ct_crop[None].astype(np.float32),
        "target_cells": target_cells.astype(np.float32),
        "matched": cell_in_fan & inside_crop,
        "us_kidney": kidney_fraction_per_cell(frame_kidney)[None].astype(np.float32),
        "ct_kidney": kidney_fraction_per_cell(ct_kidney)[None].astype(np.float32),
        "cell_world_us": cell_world.astype(np.float32),
        "cell_distance_mm": cell_distance.astype(np.float32),
        "use_in_loss": use_in_loss,
    }
