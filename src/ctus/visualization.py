import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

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

    if not np.allclose(image.affine, mask.affine, atol=1e-4):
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