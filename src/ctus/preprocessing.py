import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F


def downsample_volume(data, affine, target_spacing_mm=1.25, device="cuda"):
    """
    Resample a 3D volume to a coarser, (almost) isotropic voxel spacing.

    Each output voxel is the average of the input voxels it covers
    ("area" interpolation). Averaging avoids the aliasing artefacts
    that simple trilinear sampling creates when shrinking an image.

    The number of output voxels along each axis is rounded, so the final
    spacing can differ very slightly from target_spacing_mm. The returned
    affine always describes the exact spacing that was used.

    Parameters
    ----------
    data : np.ndarray
        3D input volume.

    affine : np.ndarray
        4x4 voxel-to-world matrix of the input volume.

    target_spacing_mm : float
        Desired voxel size of the output, in millimetres.

    device : str
        "cuda" to use the GPU, or "cpu".

    Returns
    -------
    output : np.ndarray (float32)
        The downsampled volume.

    output_affine : np.ndarray
        4x4 voxel-to-world matrix of the downsampled volume.
    """

    input_shape = np.array(data.shape)
    input_spacing = np.linalg.norm(affine[:3, :3], axis=0)

    # Number of output voxels along each axis
    output_shape = np.maximum(np.round(input_shape * input_spacing / target_spacing_mm), 1).astype(int)

    # How many input voxels each output voxel covers, per axis
    factor = input_shape / output_shape

    # Average the input voxels on the GPU (the volumes are large)
    tensor = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)).to(device)
    tensor = tensor[None, None]  # add batch and channel dimensions

    output = F.interpolate(tensor, size=tuple(int(n) for n in output_shape), mode="area")
    output = output[0, 0].cpu().numpy()

    # Output voxel i covers input voxels [i*factor, (i+1)*factor), so its
    # centre lies at input index (i + 0.5) * factor - 0.5
    scale_and_shift = np.eye(4)
    scale_and_shift[:3, :3] = np.diag(factor)
    scale_and_shift[:3, 3] = 0.5 * factor - 0.5

    output_affine = affine @ scale_and_shift

    return output, output_affine


def save_nifti(data, affine, path):
    """
    Save a 3D array as a NIfTI file, so it can be opened in tools like 3D Slicer.
    """

    path.parent.mkdir(parents=True, exist_ok=True)

    image = nib.Nifti1Image(data, affine)

    # Store the affine in both header fields so all tools read it the same way
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)

    nib.save(image, str(path))
