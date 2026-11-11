from pathlib import Path
import numpy as np

def load_landmarks(file_path: Path) -> np.ndarray:
    """
    Load seven 3D anatomical landmarks from a text file.

    Parameters
    ----------
    file_path : Path
        Location of the landmark text file.

    Returns
    -------
    np.ndarray
        NumPy array of shape (7, 3), containing
        the X, Y, and Z coordinates of each landmark.
    """

    if not file_path.is_file():
        raise FileNotFoundError(f"Landmark file not found: {file_path}")

    landmarks = np.loadtxt(file_path, dtype=np.float64)

    if landmarks.shape != (7, 3):
        raise ValueError(f"Expected landmark shape (7, 3), but found {landmarks.shape} in {file_path}.")

    if not np.isfinite(landmarks).all():
        raise ValueError(f"Invalid landmark coordinates in {file_path}")

    return landmarks
