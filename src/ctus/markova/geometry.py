"""
Geometry for the TRUSTED data: file locations, folds, landmarks, meshes, coordinate maps,
and the US -> CT reference transform.

Coordinates
-----------
All points are in physical millimetres ("world" coordinates). An image's NIfTI affine maps
voxel indices (i, j, k) to world. Landmarks and meshes come from the "inimg" folders
(the US landmarks are already in device coordinates, see Data/TRUSTED/README.txt).
Checked by scripts/geometry_audit.py:
  - landmarks: world coordinates of the NIfTI affine, as stored (pelvis lies inside both masks);
  - meshes ("inimg" folders): stored with x and y negated (LPS), so the loaders flip them back;
  - the dataset's initial transforms (ldks_transforms_std0.0) map US world -> CT landmarks
    *before* the CT origin shift; CT world = CT_tbackldk_transforms @ that.

Landmarks (TRUSTED paper, Fig. 1): 7 per kidney, row 0 = renal pelvis centre (landmark #1,
the evaluation target), rows 1-6 = points on the kidney surface.

Reference transform
-------------------
A rigid US -> CT transform fitted to the 6 surface landmarks (consensus "GT" annotations).
The pelvis is not used for the fit, so its error is an independent check.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from ctus.landmarks import load_landmarks
from ctus.registration import estimate_landmark_transform

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRUSTED = PROJECT_ROOT / "Data" / "TRUSTED"

PELVIS = 0                         # landmark #1
SURFACE = (1, 2, 3, 4, 5, 6)       # landmarks #2-#7
TRUSTED_INIT = (2, 3, 4)           # landmarks #3-#5, used by the dataset's own initial transforms

ANNOTATIONS = ("GT", "Annotator1", "Annotator2")


# ----------------------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------------------

def read_folds():
    """Official 5 folds from the TRUSTED README: {fold: [kidney ids]} for the US kidneys."""
    folds = {}
    for line in (TRUSTED / "README.txt").read_text().splitlines():
        line = line.strip()
        if line.startswith("US_cv"):
            fold = int(line[len("US_cv")])
            folds[fold] = [k.strip(" '") for k in line.split("[")[1].split("]")[0].split(",")]
    assert sorted(folds) == [1, 2, 3, 4, 5], "could not read the 5 US folds from README.txt"
    return folds


def all_kidneys():
    return sorted(k for kidneys in read_folds().values() for k in kidneys)


# ----------------------------------------------------------------------------------------
# File locations
# ----------------------------------------------------------------------------------------

def _annotation_suffix(annotation):
    """Annotator files carry a 1 or 2 after the kidney id; GT files carry nothing."""
    return {"GT": "", "Annotator1": "1", "Annotator2": "2"}[annotation]


def us_image_path(kidney):
    return TRUSTED / "US_DATA" / "US_images" / f"{kidney}_imgUS.nii.gz"


def ct_image_path(kidney):
    return TRUSTED / "CT_DATA" / "CT_images" / f"{kidney[:3]}_imgCT.nii.gz"


def us_mask_path(kidney):
    return TRUSTED / "US_DATA" / "US_masks" / "GT_estimated_masksUS" / f"{kidney}_maskUS.nii.gz"


def ct_mask_path(kidney):
    return TRUSTED / "CT_DATA" / "CT_masks" / "GT_estimated_masksCT" / f"{kidney[:3]}_maskCT.nii.gz"


def us_landmarks(kidney, annotation="GT"):
    folder = "GT_estimated_ldksUS" if annotation == "GT" else annotation
    return load_landmarks(TRUSTED / "US_DATA" / "US_landmarks" / folder /
                          f"{kidney}{_annotation_suffix(annotation)}_ldkUS.txt")


def ct_landmarks(kidney, annotation="GT"):
    folder = "GT_estimated_ldksCT" if annotation == "GT" else annotation
    return load_landmarks(TRUSTED / "CT_DATA" / "CT_landmarks_inimg" / folder /
                          f"{kidney}{_annotation_suffix(annotation)}_ldkCT.txt")


LPS_TO_WORLD = np.diag([-1.0, -1.0, 1.0, 1.0])     # meshes are stored with x and y negated


def us_mesh(kidney):
    return read_obj_vertices(TRUSTED / "US_DATA" / "US_meshes_inimg" / "GT_estimated_meshesUS" /
                             f"{kidney}meshfaceUS.obj")


def ct_mesh(kidney):
    return read_obj_vertices(TRUSTED / "CT_DATA" / "CT_meshes_inimg" / "GT_estimated_meshesCT" /
                             f"{kidney}meshfaceCT.obj")


def trusted_initial_transform(kidney):
    """The dataset's own zero-noise initial transform, as US world -> CT world (4x4)."""
    shipped = np.loadtxt(TRUSTED / "Initial_Transforms_from_noisy_landmarks" / "ldks_transforms_std0.0" /
                         f"{kidney}Tinit0.txt")
    ct_origin_shift = np.loadtxt(TRUSTED / "CT_DATA" / "CT_tbackldk_transforms" / f"{kidney[:3]}tbackldk.txt")
    return ct_origin_shift @ shipped


def read_obj_vertices(path):
    """Vertices (N, 3) of a Wavefront .obj mesh, in world coordinates (x and y flipped back)."""
    vertices = [line.split()[1:4] for line in open(path) if line.startswith("v ")]
    return apply(LPS_TO_WORLD, np.array(vertices, dtype=np.float64))


# ----------------------------------------------------------------------------------------
# Coordinate maps and transforms
# ----------------------------------------------------------------------------------------

def apply(transform, points):
    """Apply a 4x4 transform to points (N, 3)."""
    points = np.asarray(points, dtype=np.float64)
    return points @ transform[:3, :3].T + transform[:3, 3]


def world_to_voxel(affine, points):
    return apply(np.linalg.inv(affine), points)


def voxel_to_world(affine, voxels):
    return apply(affine, voxels)


def rotation_angle_degrees(rotation):
    """Angle of a 3x3 rotation matrix (geodesic distance to the identity)."""
    cosine = (np.trace(rotation) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def scale_of(transform):
    """The three singular values of the linear part (all 1 for a rigid transform)."""
    return np.linalg.svd(transform[:3, :3], compute_uv=False)


def fit_rigid(us_points, ct_points, indices=SURFACE):
    """Rigid US -> CT fit (rotation + translation), always with explicit model and indices."""
    return estimate_landmark_transform(us_points, ct_points, model="rigid", landmark_indices=tuple(indices))


def fit_similarity(us_points, ct_points, indices=SURFACE):
    return estimate_landmark_transform(us_points, ct_points, model="similarity", landmark_indices=tuple(indices))


def reference_transform(kidney):
    """The reference US -> CT transform: rigid fit on the 6 GT surface landmarks."""
    return fit_rigid(us_landmarks(kidney), ct_landmarks(kidney))


# ----------------------------------------------------------------------------------------
# CT grid used by the networks: 1.25 mm voxels, descriptors every 8 voxels (10 mm cells)
# ----------------------------------------------------------------------------------------

CT_SPACING_MM = 1.25
CELL_VOXELS = 8


def ct_grid(kidney):
    """
    Affine and shape of the CT resampled to 1.25 mm: same axis directions as the original CT,
    voxel 0 at the same world point as the original voxel 0, covering the whole original CT.
    """
    image = nib.load(ct_image_path(kidney))
    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    affine = np.eye(4)
    affine[:3, :3] = image.affine[:3, :3] / spacing * CT_SPACING_MM
    affine[:3, 3] = image.affine[:3, 3]
    shape = np.floor((np.array(image.shape) - 1) * spacing / CT_SPACING_MM).astype(int) + 1
    return affine, shape


def snap_to_ct_cells(points, affine, shape, phase=(0.0, 0.0, 0.0)):
    """
    Nearest descriptor-cell centre for world points. Cell n holds grid voxels 8n ... 8n + 7
    (shifted by `phase`, in voxels); voxel k spans k - 0.5 ... k + 0.5, so the cell spans
    8n - 0.5 ... 8n + 7.5 and its centre is voxel 8n + 3.5.
    Returns cell centres (world), flat cell ids, and whether the point lies inside the grid.
    """
    voxel = apply(np.linalg.inv(affine), points) - np.asarray(phase)
    cell = np.floor((voxel + 0.5) / CELL_VOXELS).astype(int)
    cells_per_axis = (shape - np.ceil(np.asarray(phase)).astype(int)) // CELL_VOXELS
    inside = np.all((cell >= 0) & (cell < cells_per_axis), axis=1)
    centre_voxel = cell * CELL_VOXELS + (CELL_VOXELS - 1) / 2 + np.asarray(phase)
    ids = np.ravel_multi_index(np.clip(cell, 0, cells_per_axis - 1).T, cells_per_axis)
    return apply(affine, centre_voxel), ids, inside


# ----------------------------------------------------------------------------------------
# Surfaces
# ----------------------------------------------------------------------------------------

def surface_distance(points_a, points_b):
    """Symmetric mean nearest-neighbour distance between two point sets (mm)."""
    a_to_b = cKDTree(points_b).query(points_a)[0]
    b_to_a = cKDTree(points_a).query(points_b)[0]
    return (a_to_b.mean() + b_to_a.mean()) / 2


def rigid_icp(moving, fixed, start, iterations=50, tolerance=1e-4):
    """
    Point-to-point rigid ICP: refine `start` (4x4) so that apply(T, moving) lies on `fixed`.
    Used only as a diagnostic of the landmark reference.
    """
    tree = cKDTree(fixed)
    transform = start.copy()
    previous = np.inf
    for _ in range(iterations):
        moved = apply(transform, moving)
        distance, nearest = tree.query(moved)
        step = estimate_landmark_transform(moved, fixed[nearest], model="rigid", landmark_indices=None)
        transform = step @ transform
        if abs(previous - distance.mean()) < tolerance:
            break
        previous = distance.mean()
    return transform
