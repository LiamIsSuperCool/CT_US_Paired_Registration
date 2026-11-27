import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

from pathlib import Path

def plot_landmark_slice(image, landmarks, axis=2, slice_index=None, tolerance_mm=2.0):
    """
    Display one 2D slice of a 3D NIfTI image with nearby landmarks.

    Parameters
    ----------
    image : nib.Nifti1Image
        The loaded 3D image.

    landmarks : np.ndarray
        Landmark coordinates in physical space, shape (7, 3).

    axis : int
        Image axis along which to select the slice (0, 1, or 2).

    slice_index : int or None
        Slice to display. If None, use the slice closest
        to the first landmark.

    tolerance_mm : float
        Maximum physical distance between a landmark
        and the displayed slice for it to be shown.
    """

    # Validate the axis
    if axis not in (0,1,2):
        raise ValueError("Axis must be 0, 1, or 2")

    # Convert the physical landmark coordinates to voxel indicies.
    inverse_affine = np.linalg.inv(image.affine)
    voxel_landmarks = nib.affines.apply_affine(inverse_affine, landmarks)

    # If no slice is specified chose the first landmark's slice
    if slice_index is None:
        slice_index = int(round(voxel_landmarks[0, axis]))

    # check whether the selected slice exists
    if not 0 <= slice_index < image.shape[axis]:
        raise ValueError(f"Invalid slice index: {slice_index}")

    # Select only the requested 2D slice
    selection = [slice(None)] * 3
    selection[axis] = slice_index

    slice_data = np.asarray(image.dataobj[tuple(selection)], dtype=np.float32)

    # Determine the two axes remaining in the 2D image
    display_axes  =[i for i in range(3) if i != axis]

    # Determine which landmarks are close to the slice
    spacing = image.header.get_zooms()[axis]

    distances_mm = (np.abs(voxel_landmarks[:, axis] - slice_index) * spacing)

    visible = distances_mm <= tolerance_mm

    # Create visualization
    fig, ax = plt.subplots(figsize=(9,7))

    ax.imshow(slice_data.T, cmap="gray", origin="lower")

    # Display landmarks that are near the selected slice
    for landmark_index in np.where(visible)[0]:
        x = voxel_landmarks[landmark_index, display_axes[0]]
        y = voxel_landmarks[landmark_index, display_axes[1]]

        ax.scatter(x,y, color="red", edgecolors="white", s=70)

        ax.text(x+5, y+5, str(landmark_index + 1), color="yellow", fontsize=11)

    ax.set_title(f"Axis {axis}, slice {slice_index} | {np.sum(visible)} landmarks visible")

    ax.set_xlabel(f"Voxel axis {display_axes[0]}")

    ax.set_ylabel(f"Voxel axis {display_axes[1]}")

    plt.show()

def plot_orthogonal_landmarks(image, mask, landmarks, landmark_number=1, tolerance_mm=2.0, slice_indices=None):
    """
    Display sagittal, coronal, and axial slices of a 3D image,
    with segmentation contours and nearby landmarks.

    Parameters
    ----------
    image : nib.Nifti1Image
        The CT or ultrasound image.

    mask : nib.Nifti1Image
        The segmentation mask corresponding to the image.

    landmarks : np.ndarray
        Seven landmark coordinates, shape (7, 3), in
        the same physical coordinate system as the image.

    landmark_number : int
        Landmark to centre the views on (1 through 7).

    tolerance_mm : float
        Maximum distance from a slice for a landmark
        to be displayed.

    slice_indices : tuple or None
        Optional manual slice indices for axes 0, 1, and 2.
        If None, use the selected landmark's location.
    """

    landmarks = np.asarray(landmarks, dtype=np.float64)

    if landmarks.shape != (7,3):
        raise ValueError("Expected seven 3D landmarks")

    if not 1 <= landmark_number <= 7:
        raise ValueError("landmark_number must be between 1 and 7.")

    if image.shape != mask.shape:
        raise ValueError("Image and mask shapes do not match.")

    if not np.allclose(image.affine, mask.affine, atol=1e-4, rtol=0):
        raise ValueError("Image and mask affines do not match.")

    if tolerance_mm < 0:
        raise ValueError("tolerance_mm cannot be negative.")

    # Convert physical landmark coordinates into voxel indicies.
    inverse_affine = np.linalg.inv(image.affine)

    voxel_landmarks = nib.affines.apply_affine(inverse_affine, landmarks)

    # Chose which slices to display
    if slice_indices is None:
        selected_point = voxel_landmarks[landmark_number - 1]

        slice_indices = tuple(int(np.rint(selected_point[axis])) for axis in range(3))


    if len(slice_indices) != 3:
        raise ValueError("Provide 3 slice indices")

    # Prepare the three-panel figure
    view_names = ("Sagittal", "Coronal", "Axial")
    spacing = image.header.get_zooms()

    fig, axes = plt.subplots(1,3,figsize=(18,6))

    # Generate each view
    for axis in range(3):
        slice_index = slice_indices[axis]

        if not 0 <= slice_index < image.shape[axis]:
            raise ValueError(f"Invalid slice {slice_index} for axis {axis}.")

        selection = [slice(None)] * 3
        selection[axis] = slice_index

        image_slice = np.asarray(image.dataobj[tuple(selection)])

        mask_slice = np.asarray(mask.dataobj[tuple(selection)]) > 0.5

        display_axes = [i for i in range(3) if i != axis]

        ax = axes[axis]

        # Display the original image
        ax.imshow(image_slice.T, cmap="gray", origin="lower")

        # Overlay the kidney segmentation boundary
        if mask_slice.any():
            ax.contour(mask_slice.T.astype(float), levels=[0.5], colors="lime", linewidths=1.5)

        # Calculate landmark distances form this slice
        distances_mm = (np.abs(voxel_landmarks[:, axis] - slice_index) * spacing[axis])

        visible = distances_mm <= tolerance_mm

        for i in np.where(visible)[0]:
            x = voxel_landmarks[i, display_axes[0]]
            y = voxel_landmarks[i, display_axes[1]]

            ax.scatter(x,y, color="red", edgecolors="white", s=65, zorder=3)

            ax.text(x+5, y+5, str(i+1), color="yellow", fontsize=11)

        ax.set_aspect(spacing[display_axes[1]] / spacing[display_axes[0]])

        ax.set_title(f"{view_names[axis]} | Slice {slice_index}\n{np.sum(visible)} landmarks visible")

        ax.set_xlabel(f"Voxel axis {display_axes[0]}")
        ax.set_ylabel(f"Voxel axis {display_axes[1]}")

    fig.suptitle(f"Orthogonal views through landmarks {landmark_number}")

    plt.tight_layout()
    plt.show()

def plot_registered_segmentations(ct_image, ct_mask, us_mask, ct_landmarks, transform, landmark_number=1, radius_mm=75.0, title="Registration"):
    """
    Overlay a transformed ultrasound segmentation onto
    three orthogonal CT slices.

    The transform must map US physical coordinates to
    CT physical coordinates.
    """

    if ct_landmarks.shape != (7,3):
        raise ValueError("Expected seven CT landmarks.")

    if not 1 <= landmark_number <= 7:
        raise ValueError("landmark_number must be between 1 and 7.")
    
    if transform.shape != (4,4) or not np.isfinite(transform).all():
        raise ValueError("Expected a finite 4x4 transform.")

    if not np.allclose(transform[3], [0,0,0,1]):
        raise ValueError("Invalid homogeneous transformation.")

    if ct_image.shape != ct_mask.shape:
        raise ValueError("CT image and mask shapes do not match:")

    if not np.allclose(ct_image.affine, ct_mask.affine, atol=1e-4, rtol=0):
        raise ValueError("CT image and mask affine do not match.")

    if radius_mm <= 0:
        raise ValueError("radius_mm must be positive.")

    # Locate the selected CT landmark in voxel coordinates.
    ct_landmark_voxels = nib.affines.apply_affine(np.linalg.inv(ct_image.affine), ct_landmarks)

    centre = ct_landmark_voxels[landmark_number - 1]
    centre_index = np.rint(centre).astype(int)

    if np.any(centre_index < 0) or np.any(centre_index >= np.asarray(ct_image.shape)):
        raise ValueError("Selected landmark is outside the CT volume.")

    # Convert CT voxel corrdinates into US voxel coordinates.
    # Transform direction: CT voxel -> CT physical -> US physical -> US voxel
    ct_to_us_voxel = (
        np.linalg.inv(us_mask.affine)
        @ np.linalg.inv(transform)
        @ ct_image.affine
    )

    # Physical voxel sizes along the CT axes.
    spacing = np.linalg.norm(ct_image.affine[:3, :3], axis=0)

    view_names = ("Sagittal", "Coronal", "Axial")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for axis in range(3):

        # Select the two axes displayed in this view.
        display_axes = [i for i in range(3) if i != axis]

        # Calculate the display region around the landmark.
        starts = {}
        stops = {}

        for dim in display_axes:
            half_width = int(np.ceil(radius_mm / spacing[dim]))

            starts[dim] = max(
                0, int(centre_index[dim]) - half_width
            )

            stops[dim] = min(
                ct_image.shape[dim],
                int(centre_index[dim]) + half_width + 1
            )

        # Extract the cropped CT image and segmentation.
        selection = [slice(None)] * 3
        selection[axis] = int(centre_index[axis])

        for dim in display_axes:
            selection[dim] = slice(starts[dim], stops[dim])

        selection = tuple(selection)

        ct_slice = np.asarray(
            ct_image.dataobj[selection],
            dtype=np.float32
        )

        ct_mask_slice = (
            np.asarray(ct_mask.dataobj[selection]) > 0.5
        )

        # Construct the CT voxel grid for this slice.
        x_values = np.arange(
            starts[display_axes[0]],
            stops[display_axes[0]]
        )

        y_values = np.arange(
            starts[display_axes[1]],
            stops[display_axes[1]]
        )

        xx, yy = np.meshgrid(
            x_values, y_values, indexing="ij"
        )

        ct_grid = np.zeros(xx.shape + (3,), dtype=np.float64)

        ct_grid[..., axis] = centre_index[axis]
        ct_grid[..., display_axes[0]] = xx
        ct_grid[..., display_axes[1]] = yy

        # Find the corresponding US voxel for each CT pixel.
        us_coordinates = nib.affines.apply_affine(
            ct_to_us_voxel,
            ct_grid.reshape(-1, 3)
        )

        # Nearest-neighbour sampling for segmentation labels.
        us_indices = np.rint(us_coordinates).astype(int)

        us_shape = np.asarray(us_mask.shape)

        valid = np.all(
            (us_indices >= 0) & (us_indices < us_shape),
            axis=1
        )

        sampled_us = np.zeros(len(us_indices), dtype=bool)

        if np.any(valid):

            valid_indices = us_indices[valid]

            # Read only the ultrasound region needed for this view.
            lower = valid_indices.min(axis=0)
            upper = valid_indices.max(axis=0) + 1

            us_selection = tuple(
                slice(int(a), int(b))
                for a, b in zip(lower, upper)
            )

            us_region = np.asarray(
                us_mask.dataobj[us_selection]
            )

            local_indices = valid_indices - lower

            sampled_us[valid] = (
                us_region[
                    local_indices[:, 0],
                    local_indices[:, 1],
                    local_indices[:, 2]
                ] > 0.5
            )

        us_mask_slice = sampled_us.reshape(xx.shape)

        # Plot the CT image.
        ax = axes[axis]

        ax.imshow(
            ct_slice.T,
            cmap="gray",
            origin="lower",
            extent=(
                x_values[0] - 0.5,
                x_values[-1] + 0.5,
                y_values[0] - 0.5,
                y_values[-1] + 0.5
            )
        )

        # Draw the original CT segmentation boundary.
        if ct_mask_slice.any() and not ct_mask_slice.all():
            ax.contour(
                x_values,
                y_values,
                ct_mask_slice.T.astype(float),
                levels=[0.5],
                colors="lime",
                linewidths=1.5
            )

        # Draw the transformed ultrasound segmentation boundary.
        if us_mask_slice.any() and not us_mask_slice.all():
            ax.contour(
                x_values,
                y_values,
                us_mask_slice.T.astype(float),
                levels=[0.5],
                colors="magenta",
                linewidths=1.5
            )

        # Mark the selected CT landmark.
        ax.scatter(
            centre[display_axes[0]],
            centre[display_axes[1]],
            color="yellow",
            marker="x",
            s=65,
            zorder=4
        )

        # Preserve physical proportions.
        ax.set_aspect(
            spacing[display_axes[1]]
            / spacing[display_axes[0]]
        )

        ax.set_title(
            f"{view_names[axis]} | Slice {centre_index[axis]}"
        )

        ax.set_xlabel(f"CT voxel axis {display_axes[0]}")
        ax.set_ylabel(f"CT voxel axis {display_axes[1]}")

    fig.suptitle(
        f"{title} | Landmark {landmark_number}\n"
        "CT mask: green | Transformed US mask: magenta"
    )

    plt.tight_layout()
    plt.show()

    return fig, axes

def plot_extracted_us_slice(sample, landmarks, landmark_tolerance_mm=3.0, title="Extracted ultrasound slice"):
    """
    Display an extracted 2D ultrasound slice with its
    kidney segmentation and nearby anatomical landmarks.
    """

    image = sample["image"]
    mask = sample["mask"]

    height, width = image.shape

    # Convert physical landmark coordinates into the extracted slice's pixel coordinate system.
    world_to_pixel = np.linalg.inv(sample["pixel_to_world"])

    pixel_landmarks = nib.affines.apply_affine(world_to_pixel, landmarks)

    # The third coordinate is perpendicular distance from the sampling plane, measured in millimetres.
    nearby = np.abs(pixel_landmarks[:, 2]) <= landmark_tolerance_mm

    # Check whether each landmark lies within the finite boundaries of the extracted image.
    within_image = (
        (pixel_landmarks[:, 0] >= 0) &
        (pixel_landmarks[:, 0] <= width - 1) &
        (pixel_landmarks[:, 1] >= 0) &
        (pixel_landmarks[:, 1] <= height - 1)
    )

    visible = nearby & within_image

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax in axes:
        ax.imshow(image, cmap="gray", origin="lower")

        ax.set_aspect("equal")
        ax.set_xlabel("Pixel Column")
        ax.set_ylabel("Pixel Row")

    axes[0].set_title("Extracted 2D ultrasound")

    # Draw segmentation boundary
    if mask.any() and not mask.all():
        axes[1].contour(mask.astype(float), levels=[0.5], colors="lime", linewidths=1.5)

    for i in np.flatnonzero(visible):
        col = pixel_landmarks[i, 0]
        row = pixel_landmarks[i, 1]

        axes[1].scatter(col, row, color="red", edgecolors="white", s=65)
        axes[1].text(col + 4, row + 4, str(i + 1), color="yellow", fontsize=11)

    axes[1].set_title(f"Kidney mask + landmark | {visible.sum()} landmarks visible")

    fig.suptitle(f"{title}\nKidney mask area: {sample['mask_fraction']:.1%} | Touches border: {sample['mask_touches_border']}")

    plt.tight_layout()
    plt.show()


def plot_saved_us_slices(
    dataset_dir,
    records,
    landmark_tolerance_mm=3.0
):
    """
    Visualize saved ultrasound slices and their landmarks.

    Parameters
    ----------
    dataset_dir : Path
        Root directory containing the generated dataset.

    records : list[dict]
        Records loaded from manifest.csv.

    landmark_tolerance_mm : float
        Maximum perpendicular distance from the slice
        for displaying a landmark.
    """

    dataset_dir = Path(dataset_dir)
    records = list(records)

    if not records:
        raise ValueError("No samples provided for visualization.")

    fig, axes = plt.subplots(
        len(records),
        2,
        figsize=(12, 4 * len(records)),
        squeeze=False,
        constrained_layout=True
    )

    for row_index, record in enumerate(records):

        sample_path = dataset_dir / record["sample_path"]

        # Load the actual saved image and geometry.
        with np.load(sample_path, allow_pickle=False) as saved:
            image = saved["image"]
            mask = saved["mask"].astype(bool)
            pixel_to_world = saved["pixel_to_world"]
            landmarks = saved["us_landmarks_world"]

        height, width = image.shape

        # Convert physical landmarks to slice coordinates.
        world_to_pixel = np.linalg.inv(pixel_to_world)

        pixel_landmarks = nib.affines.apply_affine(
            world_to_pixel,
            landmarks
        )

        # Determine which landmarks are near the plane.
        near_plane = (
            np.abs(pixel_landmarks[:, 2])
            <= landmark_tolerance_mm
        )

        # Check finite 2D image boundaries.
        within_image = (
            (pixel_landmarks[:, 0] >= 0)
            & (pixel_landmarks[:, 0] <= width - 1)
            & (pixel_landmarks[:, 1] >= 0)
            & (pixel_landmarks[:, 1] <= height - 1)
        )

        visible = np.flatnonzero(
            near_plane & within_image
        )

        ax_image = axes[row_index, 0]
        ax_overlay = axes[row_index, 1]

        # Use the same intensity limits in both panels.
        vmin, vmax = np.percentile(image, [1, 99])

        for ax in (ax_image, ax_overlay):
            ax.imshow(
                image,
                cmap="gray",
                origin="lower",
                vmin=vmin,
                vmax=vmax
            )

            ax.set_aspect("equal")
            ax.set_xlabel("Pixel column")
            ax.set_ylabel("Pixel row")

        # Draw the kidney segmentation boundary.
        if mask.any() and not mask.all():
            ax_overlay.contour(
                mask.astype(float),
                levels=[0.5],
                colors="lime",
                linewidths=1.5
            )

        # Draw the landmarks inside this image.
        for landmark_index in visible:

            col = pixel_landmarks[landmark_index, 0]
            row = pixel_landmarks[landmark_index, 1]

            ax_overlay.scatter(
                col,
                row,
                color="red",
                edgecolors="white",
                s=55,
                zorder=3
            )

            ax_overlay.text(
                col + 4,
                row + 4,
                str(landmark_index + 1),
                color="yellow",
                fontsize=10
            )

        category = record["category"].replace("_", " ")

        ax_image.set_title(
            f"{record['kidney_id']} | {category}\n"
            "Extracted ultrasound"
        )

        ax_overlay.set_title(
            f"Kidney segmentation | "
            f"{len(visible)} landmarks visible\n"
            f"Border clearance: "
            f"{float(record['border_clearance_mm']):.1f} mm"
        )

    fig.suptitle(
        "Generated 2D ultrasound dataset",
        fontsize=16
    )

    plt.show()
