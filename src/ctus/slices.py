"""
Cut 2D ultrasound "frames" out of the 3D ultrasound volumes.

Markova et al. register 2D ultrasound frames to a 3D volume. TRUSTED has
3D ultrasound from a mechanically swept probe, so we recreate 2D frames
by slicing the 3D volume.

Geometry of the TRUSTED 3D US volumes (seen in the images):
    US voxel axis 0 : lateral direction inside a 2D B-mode frame
    US voxel axis 1 : depth (away from the probe)
    US voxel axis 2 : direction in which the motor sweeps the frame

A frame is therefore a plane that contains the lateral direction (axis 0)
and a depth direction tilted between axis 1 and axis 2 by a "tilt" angle.
In the output image, rows follow depth and columns follow the lateral direction.

Because we know exactly where each frame lies inside the volume, several
frames from the same volume play the role of a tracked sweep.
"""

import numpy as np
import nibabel as nib
from scipy import ndimage

PIXEL_SIZE_MM = 1.25
FRAME_DEPTH_PIXELS = 192    # image rows    (240 mm)
FRAME_WIDTH_PIXELS = 256    # image columns (320 mm)


def frame_world_coordinates(us_affine, volume_shape, tilt_degrees, offset_mm, pixel_size_mm=PIXEL_SIZE_MM):
    """
    World coordinates (mm) of every pixel of one 2D frame.

    Parameters
    ----------
    us_affine : np.ndarray
        4x4 voxel-to-world matrix of the (resampled) US volume.

    volume_shape : tuple
        Shape of the US volume.

    tilt_degrees : float
        Angle of the frame around the lateral axis (0 = plane of axes 0 and 1).

    offset_mm : float
        Shift of the frame along its normal, measured from the volume centre.

    pixel_size_mm : float
        Distance between frame pixels. Values other than 1.25 zoom the
        frame in or out, which is used as a scale augmentation in training.

    Returns
    -------
    np.ndarray
        Shape (FRAME_DEPTH_PIXELS, FRAME_WIDTH_PIXELS, 3).
    """

    # World directions of the three US voxel axes
    axis_directions = us_affine[:3, :3] / np.linalg.norm(us_affine[:3, :3], axis=0)

    lateral = axis_directions[:, 0]

    tilt = np.radians(tilt_degrees)
    depth = np.cos(tilt) * axis_directions[:, 1] + np.sin(tilt) * axis_directions[:, 2]

    normal = np.cross(lateral, depth)

    # Centre of the volume in world coordinates
    centre_voxel = (np.array(volume_shape) - 1) / 2
    centre = nib.affines.apply_affine(us_affine, centre_voxel) + offset_mm * normal

    # Pixel (row, column) -> world position, with the frame centred on "centre"
    rows = (np.arange(FRAME_DEPTH_PIXELS) - (FRAME_DEPTH_PIXELS - 1) / 2) * pixel_size_mm
    columns = (np.arange(FRAME_WIDTH_PIXELS) - (FRAME_WIDTH_PIXELS - 1) / 2) * pixel_size_mm

    return (centre
            + rows[:, None, None] * depth
            + columns[None, :, None] * lateral)


def sample_volume(volume, affine, world_points, order=1):
    """
    Read a volume at arbitrary world positions (trilinear when order=1).

    Positions outside the volume read as 0.
    """

    voxels = nib.affines.apply_affine(np.linalg.inv(affine), world_points.reshape(-1, 3))

    values = ndimage.map_coordinates(volume, voxels.T, order=order, cval=0.0)

    return values.reshape(world_points.shape[:-1])


def frame_normal(us_affine, tilt_degrees):
    """Unit normal (world direction) of a frame with the given tilt."""

    axis_directions = us_affine[:3, :3] / np.linalg.norm(us_affine[:3, :3], axis=0)

    tilt = np.radians(tilt_degrees)
    depth = np.cos(tilt) * axis_directions[:, 1] + np.sin(tilt) * axis_directions[:, 2]

    return np.cross(axis_directions[:, 0], depth)


def kidney_offset_range(us_mask, us_affine, tilt_degrees):
    """
    Range of frame offsets (mm) for which the frame cuts through the kidney.
    """

    kidney_world = nib.affines.apply_affine(us_affine, np.argwhere(us_mask > 0))

    centre_voxel = (np.array(us_mask.shape) - 1) / 2
    centre = nib.affines.apply_affine(us_affine, centre_voxel)

    distances = (kidney_world - centre) @ frame_normal(us_affine, tilt_degrees)

    return float(distances.min()), float(distances.max())
