"""
2D US frames cut from the TRUSTED 3D US volumes: a fixed sweep of 11 parallel planes per kidney.

What a TRUSTED US volume looks like (checked in scripts/build_frames.py, see the report)
-------------------------------------------------------------------------------------
- Voxel axis 0 = lateral, axis 1 = depth (the beam: the fan widens with increasing axis 1),
  axis 2 = elevation (the direction the 3D probe sweeps). A slice at fixed axis 2 is the usual
  curvilinear probe image.
- The scanner's screen overlay (text, colour bar, a 3D icon) is burned into every axis-2 slice at
  the same place, and a separate slab of image sits at the first ~8 slices. These are not tissue.

Support rule (image only, never masks or landmarks)
---------------------------------------------------
Support = the largest connected region of nonzero voxels (found at 1/4 resolution), with holes
filled, refined to full resolution inside that region. Everything else is invalid.

Sweep
-----
Planes are perpendicular to the elevation axis (synthetic native-axis slices: the central plane
is close to a real acquisition plane; the others are parallel, not fanned like the real sweep).
- centre: the middle of the support's bounding box along all three axes
- offsets: -25, -20, ..., +25 mm along +elevation (11 planes)
- frame: 128 x 128 pixels of 1.25 mm; columns run along +lateral, rows along +depth
  (so depth increases downward, as on a scanner screen)
Pixel convention (same as Liam's extract_us_slice): pixel (column c, row r) sits at
    plane_centre + (c - 63.5) * 1.25 mm * lateral + (r - 63.5) * 1.25 mm * depth

Rendering
---------
Before sampling at 1.25 mm, each source slice is low-pass filtered in-plane with a Gaussian of
sigma = 0.87 mm (anti-aliasing; response exp(-2 pi^2 sigma^2 f^2): 0.86 at 0.1, 0.09 at 0.4
cycles/mm). The filter is normalised by the support, so the black outside the fan does not
darken the edge. Values are then linearly interpolated. A pixel is valid when it is inside the
support. Invalid pixels are 0. Intensities stay raw (0-255); normalisation happens in training.
"""

import hashlib

import nibabel as nib
import numpy as np
from scipy import ndimage

FRAME_SIZE = 128
PIXEL_MM = 1.25
OFFSETS_MM = tuple(range(-25, 30, 5))          # 11 planes
ANTI_ALIAS_SIGMA_MM = 0.87
SUPPORT_STRIDE = 4

LATERAL, DEPTH, ELEVATION = 0, 1, 2            # voxel axes of a TRUSTED US volume


# ----------------------------------------------------------------------------------------
# Volume and support
# ----------------------------------------------------------------------------------------

class UltrasoundVolume:
    """A 3D US volume with its image-only support. `support_coarse` is at 1/SUPPORT_STRIDE resolution."""

    def __init__(self, data, affine, support_coarse=None):
        self.data = data
        self.affine = np.asarray(affine, dtype=np.float64)
        self.spacing = np.linalg.norm(self.affine[:3, :3], axis=0)
        if support_coarse is None:
            support_coarse = find_support(data)
        self.support_coarse = support_coarse

    @classmethod
    def load(cls, path):
        image = nib.load(path)
        return cls(np.asarray(image.dataobj), image.affine)

    def support_slice(self, k):
        """Full-resolution support of slice k along the elevation axis (bool, lateral x depth)."""
        coarse = self.support_coarse[:, :, min(k // SUPPORT_STRIDE, self.support_coarse.shape[2] - 1)]
        region = np.repeat(np.repeat(coarse, SUPPORT_STRIDE, 0), SUPPORT_STRIDE, 1)
        region = region[: self.data.shape[0], : self.data.shape[1]]
        region = ndimage.binary_dilation(region, iterations=SUPPORT_STRIDE)   # do not lose the true edge
        nonzero = (self.data[:, :, k] > 0) & region
        return ndimage.binary_fill_holes(nonzero) & region


def find_support(data):
    """Largest connected nonzero region at 1/SUPPORT_STRIDE resolution, holes filled."""
    coarse = data[::SUPPORT_STRIDE, ::SUPPORT_STRIDE, ::SUPPORT_STRIDE] > 0
    labels, count = ndimage.label(coarse)
    if count == 0:
        raise ValueError("volume has no nonzero voxels")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    support = ndimage.binary_fill_holes(labels == sizes.argmax())
    for k in range(support.shape[ELEVATION]):          # also dark regions open at the sweep ends
        support[:, :, k] = ndimage.binary_fill_holes(support[:, :, k])
    return support


def support_bounding_box(volume):
    """(low, high) voxel indices of the support along each axis (full resolution, inclusive)."""
    occupied = np.argwhere(volume.support_coarse)
    low = occupied.min(axis=0) * SUPPORT_STRIDE
    high = np.minimum((occupied.max(axis=0) + 1) * SUPPORT_STRIDE - 1, np.array(volume.data.shape) - 1)
    return low, high


def beam_axis_check(volume):
    """
    Which voxel axis is depth? For each axis, compare the support's width (along the other
    two axes) at 25% and 75% of its extent. In a fan the width grows along the beam.
    Returns {axis: growth factor}; the beam axis has the largest growth.
    """
    coarse = volume.support_coarse
    growth = {}
    for axis in range(3):
        positions = np.argwhere(coarse.any(axis=tuple(a for a in range(3) if a != axis)))[:, 0]
        quarter, three_quarters = np.percentile(positions, [25, 75]).astype(int)
        width = lambda i: np.take(coarse, i, axis=axis).sum()
        growth[axis] = width(three_quarters) / max(width(quarter), 1)
    return growth


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------
# Sweep geometry
# ----------------------------------------------------------------------------------------

def pixel_to_world_matrix(plane_centre, column_direction, row_direction, size=FRAME_SIZE, pixel_mm=PIXEL_MM):
    """4x4 map from (column, row, 0, 1) to world mm, Liam's convention (centre between the middle pixels)."""
    column_direction = np.asarray(column_direction, float) / np.linalg.norm(column_direction)
    row_direction = np.asarray(row_direction, float) / np.linalg.norm(row_direction)
    normal = np.cross(column_direction, row_direction)
    matrix = np.eye(4)
    matrix[:3, 0] = column_direction * pixel_mm
    matrix[:3, 1] = row_direction * pixel_mm
    matrix[:3, 2] = normal
    middle = (size - 1) / 2
    matrix[:3, 3] = np.asarray(plane_centre, float) - middle * matrix[:3, 0] - middle * matrix[:3, 1]
    return matrix


def sweep_geometry(volume, offsets_mm=OFFSETS_MM, size=FRAME_SIZE, pixel_mm=PIXEL_MM):
    """The fixed sweep of one volume: centre, axes and one pixel->world matrix per plane."""
    low, high = support_bounding_box(volume)
    centre_voxel = (low + high) / 2
    centre_world = volume.affine[:3, :3] @ centre_voxel + volume.affine[:3, 3]
    axis_direction = lambda axis: volume.affine[:3, axis] / np.linalg.norm(volume.affine[:3, axis])
    lateral, depth, elevation = (axis_direction(a) for a in (LATERAL, DEPTH, ELEVATION))
    assert np.allclose(np.cross(lateral, depth), elevation), "lateral x depth must point along +elevation"
    planes = [pixel_to_world_matrix(centre_world + offset * elevation, lateral, depth, size, pixel_mm)
              for offset in offsets_mm]
    return {"centre_voxel": centre_voxel, "centre_world": centre_world, "support_low": low,
            "support_high": high, "lateral": lateral, "depth": depth, "elevation": elevation,
            "offsets_mm": list(offsets_mm), "pixel_to_world": planes}


def pixel_world_coordinates(pixel_to_world, size=FRAME_SIZE):
    """World coordinates (size, size, 3) of every pixel centre; [row, column]."""
    rows, columns = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    pixels = np.stack([columns, rows, np.zeros_like(rows), np.ones_like(rows)], axis=-1).astype(float)
    return (pixels @ pixel_to_world.T)[..., :3]


# ----------------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------------

def render_frame(volume, pixel_to_world, size=FRAME_SIZE, sigma_mm=ANTI_ALIAS_SIGMA_MM):
    """
    Sample one frame. Returns (image float32 [row, column], valid bool [row, column]).
    The plane must be perpendicular to the elevation axis (it is, for the fixed sweep).
    """
    world = pixel_world_coordinates(pixel_to_world, size)
    voxel = world @ np.linalg.inv(volume.affine)[:3, :3].T + np.linalg.inv(volume.affine)[:3, 3]
    elevation = voxel[..., ELEVATION]
    if np.ptp(elevation) > 1e-6:
        raise ValueError("render_frame only handles planes perpendicular to the elevation axis")
    elevation = elevation.flat[0]
    image = np.zeros((size, size), np.float32)
    valid = np.zeros((size, size), bool)
    if not 0 <= elevation <= volume.data.shape[ELEVATION] - 1:
        return image, valid

    # Region of the source slices needed, with a margin for the filter
    sigma_voxels = sigma_mm / volume.spacing[[LATERAL, DEPTH]]
    margin = np.ceil(4 * sigma_voxels).astype(int) + 2
    in_plane = voxel[..., [LATERAL, DEPTH]].reshape(-1, 2)
    low = np.maximum(np.floor(in_plane.min(axis=0)).astype(int) - margin, 0)
    high = np.minimum(np.ceil(in_plane.max(axis=0)).astype(int) + margin + 1,
                      np.array(volume.data.shape)[[LATERAL, DEPTH]])
    if np.any(high <= low):
        return image, valid
    local = (in_plane - low).T                                # coordinates inside the region

    below = int(np.floor(elevation))
    above = min(below + 1, volume.data.shape[ELEVATION] - 1)
    weight_above = elevation - below
    values, support = 0.0, 0.0
    for k, weight in ((below, 1 - weight_above), (above, weight_above)):
        if weight == 0:
            continue
        region = (slice(low[0], high[0]), slice(low[1], high[1]))
        source = volume.data[region + (k,)].astype(np.float32)
        inside = volume.support_slice(k)[region].astype(np.float32)
        smoothed = ndimage.gaussian_filter(source * inside, sigma_voxels, truncate=4.0)
        smoothed_support = ndimage.gaussian_filter(inside, sigma_voxels, truncate=4.0)
        filtered = np.where(smoothed_support > 1e-3, smoothed / np.maximum(smoothed_support, 1e-3), 0)
        # pixels outside the source volume take the nearest edge value but are marked invalid below
        values = values + weight * ndimage.map_coordinates(filtered, local, order=1, mode="nearest")
        support = support + weight * ndimage.map_coordinates(inside, local, order=1, mode="constant", cval=0)

    inside_volume = np.all((in_plane >= 0) & (in_plane <= np.array(volume.data.shape)[[LATERAL, DEPTH]] - 1), axis=1)
    valid = (support >= 0.5) & inside_volume
    image = np.where(valid, values, 0).astype(np.float32).reshape(size, size)
    return image, valid.reshape(size, size)
