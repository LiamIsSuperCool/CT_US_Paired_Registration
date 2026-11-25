import nibabel as nib
import numpy as np

from pathlib import Path

def inspect_ct_volume(ct_path, sample_slices=3, sample_stride=8):
    """
    Inspect a native-resolution 3D CT NIfTI volume.

    The function does not crop, resample, normalize, or
    permanently load the entire CT into memory.

    Parameters
    ----------
    ct_path : str or Path
        Path to the CT NIfTI image.

    sample_slices : int
        Number of axial-array slices to inspect for intensity
        statistics. Set to 0 for metadata-only inspection.

    sample_stride : int
        Pixel sampling interval within each selected slice.
        Used only to estimate intensity statistics.

    Returns
    -------
    dict
        CT geometry, metadata, memory estimates,
        sampled intensity statistics, and warnings.
    """

    ct_path = Path(ct_path)

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT file not found: {ct_path}")

    if sample_slices < 0:
        raise ValueError("sample_slices must be non-negative.")

    if sample_stride < 1: 
        raise ValueError("sample_stride must be at least 1.")

    # Load NIfTI image object, not full voxel array
    ct_image = nib.load(str(ct_path), mmap=True)

    shape = tuple(int(v) for v in ct_image.shape)

    if len(shape) != 3:
        raise ValueError(f"Expected a 3D CT volume, found shape {shape}.")

    if any(v <= 0 for v in shape):
        raise ValueError("CT contains an invalid dimension.")

    header = ct_image.header
    affine = np.asarray(ct_image.affine, dtype=np.float64)

    # Validate the affine transformation

    if affine.shape != (4,4):
        raise ValueError("CT affine must be 4x4.")

    if not np.isfinite(affine).all():
        raise ValueError("CT affine contains non-finite values.")

    if not np.allclose(affine[3], [0,0,0,1]):
        raise ValueError("CT affine has an invalid final row.")

    linear = affine[:3, :3]

    if abs(np.linalg.det(linear)) < 1e-12:
        raise ValueError("CT affine is singular.")

    voxel_spacing = np.linalg.norm(linear, axis=0)

    if np.any(voxel_spacing <= 0):
        raise ValueError("Invalid CT voxel spacing.")

    header_spacing = np.asarray(header.get_zooms()[:3], dtype=np.float64)
    spatial_units, temporal_units = header.get_xyzt_units()
    orientation = tuple(nib.aff2axcodes(affine))

    # Check voxels if their axes are approximately orthogonal.
    direction_matrix = linear / voxel_spacing[np.newaxis, :]
    gram_matrix = direction_matrix.T @ direction_matrix
    maximum_nonorthogonality = float(np.max(np.abs(gram_matrix - np.eye(3))))

    # Inspect data storage
    stored_dtype = str(ct_image.get_data_dtype())
    voxel_count = int(np.prod(shape, dtype=np.int64))
    stored_bytes_per_voxel = np.dtype(ct_image.get_data_dtype()).itemsize
    stored_memory_mib = (voxel_count  *stored_bytes_per_voxel / 1024**2)

    float32_memory_mib = voxel_count * 4 / 1024**2

    # The proxy contains the original NIfTI scaling information, when applicable
    proxy = ct_image.dataobj

    scaling_slope = getattr(proxy, "slope", 1.0)
    scaling_intercept = getattr(proxy, "inter", 0.0)

    # Inspect a small sample of CT intensities
    intensity_statistics = None
    sampled_slice_indices = []

    if sample_slices > 0:
        # Sample evenly distributed positions along axis 2.
        positions = (np.arange(sample_slices) + 0.5) / sample_slices
        sampled_slice_indices = sorted({int(round(position * (shape[2] - 1))) for position in positions})

        samples = []
        for slice_index in sampled_slice_indices:
            # Load only one 2D slice at a time.
            ct_slice = np.asarray(proxy[:, :, slice_index])

            # Subsample for statistics only.
            sampled_values = ct_slice[::sample_stride, ::sample_stride]

            samples.append(sampled_values.ravel().astype(np.float64))

        values = np.concatenate(samples)

        finite_mask = np.isfinite(values)
        finite_values = values[finite_mask]

        if finite_values.size == 0:
            raise ValueError("No finite intensity values in sampled CT slices.")

        percentiles = np.percentile(finite_values, [1,5,25,50,75,95,99])

        intensity_statistics = {
            "sampled_voxels": int(values.size),
            "finite_fraction": float(finite_mask.mean()),
            "minimum": float(finite_values.min()),
            "maximum": float(finite_values.max()),
            "mean": float(finite_values.mean()),
            "std": float(finite_values.std()),
            "p01": float(percentiles[0]),
            "p05": float(percentiles[1]),
            "p25": float(percentiles[2]),
            "median": float(percentiles[3]),
            "p75": float(percentiles[4]),
            "p95": float(percentiles[5]),
            "p99": float(percentiles[6]),
        }

    # Identify potential metadata problems
    warnings = []

    if spatial_units != "mm":
        warnings.append(f"Spatial units are '{spatial_units}', not mm.")

    if not np.allclose(voxel_spacing, header_spacing, rtol=1e-3, atol=1e-4):
        warnings.append("Header voxel spacing differs from the affine spacing.")

    if maximum_nonorthogonality > 0.01:
        warnings.append("CT affine contains noticeable shear or nonorthogonal voxel axes.")

    qform_code = int(header["qform_code"])
    sform_code = int(header["sform_code"])

    if qform_code == 0 and sform_code == 0:
        warnings.append("Neither qform nor sform has a defined spatial reference code.")

    if (intensity_statistics is not None and intensity_statistics["finite_fraction"] < 1.0):
        warnings.append("Non-finite intensity values were found in sample slices.")

    # Return the inspection report

    return {
        "path": str(ct_path.resolve()),
        "shape": shape,
        "voxel_count": voxel_count,
        "stored_dtype": stored_dtype,
        "stored_memory_mib": float(stored_memory_mib),
        "float32_memory_mib": float(float32_memory_mib),
        "voxel_spacing": tuple(voxel_spacing.tolist()),
        "header_spacing": tuple(header_spacing.tolist()),
        "spatial_units": spatial_units,
        "temporal_units": temporal_units,
        "orientation": orientation,
        "affine": affine,
        "qform_code": qform_code,
        "sform_code": sform_code,
        "maximum_nonorthogonality": maximum_nonorthogonality,
        "scaling_slope": float(scaling_slope),
        "scaling_intercept": float(scaling_intercept),
        "sampled_slice_indices": sampled_slice_indices,
        "intensity_statistics": intensity_statistics,
        "warnings": warnings,
    }

def normalize_ct_intensity(ct_array, scale=1000.0):
    """
    Apply fixed linear intensity normalization to CT data.

    This operation does not clip intensity values, change
    image dimensions, or modify spatial resolution.

    Parameters
    ----------
    ct_array : np.ndarray
        CT intensity values, typically in Hounsfield units.

    scale : float
        Fixed intensity scaling factor.

    Returns
    -------
    np.ndarray
        Normalized CT intensities as float32.
    """

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive and finite.")

    ct_array = np.asarray(ct_array)

    if not np.issubdtype(ct_array.dtype, np.number):
        raise TypeError("CT intensities must be numeric.")

    if np.iscomplexobj(ct_array):
        raise TypeError("Compelx CT intensities are not supported.")

    # Convert to float32 for neural network compatibility.
    normalized = ct_array.astype(np.float32)

    if not np.isfinite(normalized).all():
        raise ValueError("CT contains non-finite intensity values.")

    # Fixed scaling, without clipping or per-volume statistics.
    normalized /= np.float32(scale)

    return normalized

def extract_ct_patch(ct_image, start_voxel, patch_shape=(96,96,96), normalize=True, intensity_scale=1000.0):
    """
    Extract a native-resolution 3D patch from a CT volume.

    No resampling or interpolation is performed.

    Parameters
    ----------
    ct_image : nibabel image or str or Path
        Original CT NIfTI image or its file path.

    start_voxel : tuple of 3 integers
        Starting voxel (i, j, k) within the full CT.

    patch_shape : tuple of 3 integers
        Requested patch dimensions in voxels.

    normalize : bool
        Apply fixed CT intensity normalization.

    intensity_scale : float
        Scale factor used for intensity normalization.

    Returns
    -------
    dict
        Extracted CT patch, spatial metadata, and
        transformation from patch voxels to world coordinates.
    """

    if isinstance(ct_image, (str, Path)):
        ct_image = nib.load(str(ct_image), mmap=True)

    if not isinstance(ct_image, nib.spatialimages.SpatialImage):
        raise TypeError("ct_image must be a NiBabel spatial image.")

    if len(ct_image.shape) != 3:
        raise ValueError("Expected a 3D CT volume.")

    # Validate the requested voxel coordinates and dimensions.
    start_voxel = tuple(start_voxel)
    patch_shape = tuple(patch_shape)

    if len(start_voxel) != 3 or len(patch_shape) != 3:
        raise ValueError("Expected three spatial dimensions.")

    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in start_voxel + patch_shape):
        raise TypeError("Patch coordinates and dimensions must be integers.")

    start_voxel = tuple(int(v) for v in start_voxel)
    patch_shape = tuple(int(v) for v in patch_shape)

    if any(v < 0 for v in start_voxel):
        raise ValueError("Patch start coordinates cannot be negative.")

    if any(v <= 0 for v in patch_shape):
        raise ValueError("Patch dimensions must be positive.")

    ct_shape = tuple(int(v) for v in ct_image.shape)
    end_voxel = tuple(start + size for start, size in zip(start_voxel, patch_shape))

    if any(end > dimension for end, dimension in zip(end_voxel, ct_shape)):
        raise ValueError("Requested patch extends beyond the CT volume.")

    ct_affine = np.asarray(ct_image.affine, dtype=np.float64)

    if (not np.isfinite(ct_affine).all() or not np.allclose(ct_affine[3], [0,0,0,1]) or abs(np.linalg.det(ct_affine[:3, :3])) < 1e-12):
        raise ValueError("Invalid CT affine transformation.")

    # Extract only the requested voxels. 
    slices = tuple(slice(start, end) for start, end in zip(start_voxel, end_voxel))

    patch = np.asarray(ct_image.dataobj[slices])

    if patch.shape != patch_shape:
        raise RuntimeError("Extracted patch has unexpected dimensions.")

    # Normalize without modifying spatial geometry.
    if normalize:
        patch = normalize_ct_intensity(patch, scale=intensity_scale)

    # Calculate patch-to-world transformation.

    # Patch voxels (0,0,0) corresponds to CT voxel start_voxel.
    patch_to_ct_voxel = np.eye(4, dtype=np.float64)
    patch_to_ct_voxel[:3, 3] = start_voxel
    
    patch_to_world = ct_affine @ patch_to_ct_voxel

    voxel_spacing = np.linalg.norm(ct_affine[:3, :3], axis=0)

    # Return the patch and its metadata.

    return {
        "image": patch,
        "start_voxel": start_voxel,
        "end_voxel_exclusive": end_voxel,
        "patch_shape": patch_shape,
        "source_shape": ct_shape,
        "patch_to_ct_voxel": patch_to_ct_voxel,
        "patch_to_world": patch_to_world,
        "ct_affine": ct_affine.copy(),
        "voxel_spacing_mm": tuple(voxel_spacing.tolist()),
        "normalized": normalize,
        "intensity_scale": intensity_scale if normalize else None
    }

def generate_ct_patch_grid(ct_image, patch_shape=(96,96,96), overlap_fraction=0.25):
    """
    Generate a complete grid of overlapping 3D CT patches.

    Only patch coordinates and metadata are generated.
    No CT voxel data is loaded, cropped, or resampled.

    Parameters
    ----------
    ct_image : nibabel image or str or Path
        Original CT NIfTI image or file path.

    patch_shape : tuple of 3 integers
        Patch dimensions in native CT voxels.

    overlap_fraction : float
        Minimum intended fractional overlap between
        neighbouring patches along each axis.

    Returns
    -------
    dict
        Full-volume grid metadata and a list of patches,
        each with local-to-CT and local-to-world transforms.
    """

    from itertools import product

    # Accept either a loaded image or a file path.
    if isinstance(ct_image, (str, Path)):
        ct_image = nib.load(str(ct_image), mmap=True)

    if not isinstance(ct_image, nib.spatialimages.SpatialImage):
        raise TypeError("ct_image must be a NiBabel spatial image.")

    if len(ct_image.shape) != 3:
        raise ValueError("Expected a 3D CT volume.")

    ct_shape = tuple(int(v) for v in ct_image.shape)

    # Validate patch dimensions.
    patch_shape = tuple(patch_shape)

    if len(patch_shape) != 3:
        raise ValueError("patch_shape must contain three dimensions.")

    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in patch_shape):
        raise TypeError("Patch dimensions must be integers.")

    patch_shape = tuple(int(v) for v in patch_shape)

    if any(v <= 0 for v in patch_shape):
        raise ValueError("Patch dimensions must be positive")

    if any(size > dimension for size, dimension in zip(patch_shape, ct_shape)):
        raise ValueError("Patch dimensions cannot exceed the CT dimensions.")

    # Validate overlap
    if (isinstance(overlap_fraction, (bool, np.bool_)) or not np.isscalar(overlap_fraction) or not np.isreal(overlap_fraction)):
        raise TypeError("overlap_fraction must be a real number.")

    overlap_fraction = float(overlap_fraction)

    if (not np.isfinite(overlap_fraction) or not 0 <= overlap_fraction < 1):
        raise ValueError("overlap_fraction must be between 0 and 1 (exclusive of 1).")

    # Validate original spatial geometry.
    ct_affine = np.asarray(ct_image.affine, dtype=np.float64)

    if (ct_affine.shape != (4,4) or not np.isfinite(ct_affine).all() or not np.allclose(ct_affine[3], [0,0,0,1]) or abs(np.linalg.det(ct_affine[:3, :3])) < 1e-12):
        raise ValueError("Invalid CT affine.")

    voxel_spacing = np.linalg.norm(ct_affine[:3, :3], axis=0)

    # Calculate nominal patch strides.

    nominal_stride = tuple(max(1, int(np.floor(size * (1.0 - overlap_fraction)))) for size in patch_shape)

    # Calculate patch starts along each CT axis.

    axis_starts = []

    for dimension, size, stride in zip(ct_shape, patch_shape, nominal_stride): 
        maximum_start = dimension - size

        if maximum_start == 0:
            starts = (0,)
        else:
            # Number of intervals necessary for full coverage.
            intervals = (maximum_start + stride - 1) // stride

            # Distribute the starts across the entire axis. This avoids extremely small final patches or almost duplicate patches at the boundary.
            starts = tuple((index * maximum_start) // intervals for index in range(intervals + 1))

        axis_starts.append(starts)

    axis_starts = tuple(axis_starts)

    # Generate patch metadata.

    patches = []

    for patch_index, start_voxel in enumerate(product(*axis_starts)):
        start_voxel = tuple(int(v) for v in start_voxel)
        end_voxel = tuple(start + size for start, size in zip(start_voxel, patch_shape))

        # Convert patch-local coordinates to full CT voxels.
        patch_to_ct_voxel = np.eye(4, dtype=np.float64)
        patch_to_ct_voxel[:3, 3] = start_voxel

        # Convert patch-local coordinates to world coordinates.
        patch_to_world = ct_affine @ patch_to_ct_voxel
        patches.append({
            "patch_index": patch_index,
            "start_voxel": start_voxel,
            "end_voxel_exclusive": end_voxel,
            "patch_to_ct_voxel": patch_to_ct_voxel,
            "patch_to_world": patch_to_world     
        })

    # Return the complete patch grid.

    return {
        "source_shape": ct_shape,
        "patch_shape": patch_shape,
        "overlap_fraction": overlap_fraction,
        "nominal_stride_voxels": nominal_stride,
        "starts_per_axis": axis_starts,
        "patches_per_axis": tuple(
            len(starts) for starts in axis_starts
        ),
        "patch_count": len(patches),
        "ct_affine": ct_affine.copy(),
        "voxel_spacing_mm": tuple(voxel_spacing.tolist()),
        "patches": patches
    }