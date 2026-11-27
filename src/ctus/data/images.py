from pathlib import Path
import nibabel as nib


def load_nifti(image_path: Path) -> nib.Nifti1Image:
    """
    Load a 3D NIfTI image without immediately loading the voxel data.

    Parameters
    ----------
    image_path : Path 
        Path to the NIfTI file (.nii or .nii.gz)

    Returns
    -------
    nib.Nifti1Image
        The loaded NIfTI image object.
    """

    # Ensures that the object passed in is a path object
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = nib.load(str(image_path))

    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D image, but got shape {image.shape} from the temporarily loaded file.")

    return image