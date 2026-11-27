"""Native CT -> whole-volume descriptors using MONAI sliding-window inference.

The complete CT is held in CPU RAM (not GPU memory). MONAI transfers only
one or a few windows to the GPU and stitches the lower-resolution outputs
back on the CPU. The CT is NEVER resampled.

IMPORTANT: 3D CNN descriptor coordinates must stay on a common voxel grid.
We pad the high ends of the native CT so that every window starts at an
integer multiple of the descriptor stride. MONAI handles window extraction,
blending, and stitching; we handle only alignment and coordinate metadata.
"""

import math
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from ..preprocessing.ct_preprocessing import normalize_ct_intensity


DEFAULT_ROI_KJI = (96, 96, 96)
DEFAULT_OVERLAP = 0.25
DEFAULT_DESCRIPTOR_STRIDE = 8
DEFAULT_PADDING_NORMALIZED = -1.024  # air-like CT background if raw data are HU


def load_native_ct_volume(ct_path, intensity_scale=1000.0):
    """Load a full, unresampled CT into CPU memory, ordered [1,1,K,J,I].

    This is intentionally different from nib.load's lightweight image proxy:
    MONAI needs an actual volume tensor. It DOES NOT send the CT to the GPU.
    """

    ct_path = Path(ct_path).expanduser().resolve()

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT image not found: {ct_path}")

    image = nib.load(str(ct_path), mmap=True)

    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D CT volume, found shape {image.shape}.")

    affine = np.asarray(image.affine, dtype=np.float64)

    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or not np.allclose(affine[3], [0, 0, 0, 1])
        or abs(np.linalg.det(affine[:3, :3])) < 1e-12
    ):
        raise ValueError("Invalid native CT affine transformation.")

    # Uncompressed .nii files may be memory-mapped. Compressed .nii.gz
    # files still require CPU decompression to construct the full tensor.
    raw_ijk = np.asarray(image.dataobj)
    normalized_ijk = normalize_ct_intensity(raw_ijk, scale=intensity_scale)

    # NiBabel stores [I,J,K]; PyTorch Conv3d uses [N,C,K,J,I].
    normalized_kji = np.ascontiguousarray(normalized_ijk.transpose(2, 1, 0))
    ct_tensor = torch.from_numpy(normalized_kji).unsqueeze(0).unsqueeze(0)

    return {
        "ct": ct_tensor,
        "ct_path": str(ct_path),
        "ct_shape_ijk": tuple(int(v) for v in image.shape),
        "ct_affine_ijk_to_world": affine.copy(),
        "ct_spacing_ijk_mm": tuple(np.linalg.norm(affine[:3, :3], axis=0).tolist()),
        "ct_intensity_scale": float(intensity_scale),
    }


def aligned_sliding_shape(
    native_shape_kji,
    roi_size_kji=DEFAULT_ROI_KJI,
    overlap=DEFAULT_OVERLAP,
    descriptor_stride=DEFAULT_DESCRIPTOR_STRIDE,
):
    """Compute right-side padding to align ALL MONAI window starts.

    An ROI of 96 and overlap .25 has a step of 72 native voxels.
    Both 96 and 72 are multiples of descriptor stride 8. Each window
    therefore has descriptor centres on the exact same global CT grid.
    """

    shape = tuple(int(v) for v in native_shape_kji)
    roi = tuple(int(v) for v in roi_size_kji)

    if len(shape) != 3 or len(roi) != 3:
        raise ValueError("Native CT shape and ROI must contain three dimensions.")

    if any(v <= 0 for v in shape + roi):
        raise ValueError("Native shape and ROI dimensions must be positive.")

    if (
        not isinstance(descriptor_stride, int)
        or isinstance(descriptor_stride, bool)
        or descriptor_stride <= 0
    ):
        raise ValueError("descriptor_stride must be a positive integer.")

    if (
        not np.isscalar(overlap)
        or not np.isreal(overlap)
        or not np.isfinite(overlap)
        or not 0 <= float(overlap) < 1
    ):
        raise ValueError("overlap must be a finite fraction in [0, 1).")

    # MONAI uses int(roi * (1 - overlap)) as its nominal scan interval.
    steps = tuple(max(int(v * (1.0 - float(overlap))), 1) for v in roi)

    for size, step in zip(roi, steps):
        if size % descriptor_stride != 0 or step % descriptor_stride != 0:
            raise ValueError(
                "ROI and window step must both be multiples of the descriptor "
                "stride to avoid misaligned stitched feature maps."
            )

    padded = []
    for dimension, roi_axis, step in zip(shape, roi, steps):
        intervals = max(0, math.ceil((dimension - roi_axis) / step))
        padded.append(roi_axis + intervals * step)

    padded = tuple(padded)
    padding = tuple(new - old for new, old in zip(padded, shape))
    window_counts = tuple(1 + (new - size) // step for new, size, step in zip(padded, roi, steps))

    return {
        "native_shape_kji": shape,
        "padded_shape_kji": padded,
        "padding_kji": padding,
        "roi_size_kji": roi,
        "step_kji": steps,
        "windows_per_axis": window_counts,
        "window_count": math.prod(window_counts),
        "descriptor_stride": descriptor_stride,
    }


def descriptor_affines(ct_affine_ijk_to_world, descriptor_stride=8):
    """Return CT descriptor [i,j,k] -> native CT voxel -> world matrices.

    Output cell index (i,j,k) refers to the centre of native voxels
    8*i ... 8*i+7 and similarly for j and k (centre = 8*i+3.5).
    NOTE: tensor indexing remains [K,J,I], not [I,J,K].
    """

    affine = np.asarray(ct_affine_ijk_to_world, dtype=np.float64)

    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("ct_affine_ijk_to_world must be a finite 4x4 matrix.")

    if not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError("Invalid affine last row.")

    descriptor_to_voxel = np.eye(4, dtype=np.float64)
    descriptor_to_voxel[:3, :3] *= descriptor_stride
    descriptor_to_voxel[:3, 3] = (descriptor_stride - 1) / 2

    return descriptor_to_voxel, affine @ descriptor_to_voxel


def valid_descriptor_centres(native_shape_ijk, descriptor_shape_kji, stride=8):
    """Mask descriptor centres that lie inside the true (unpadded) CT."""

    i_size, j_size, k_size = (int(v) for v in native_shape_ijk)
    kd, jd, id_ = (int(v) for v in descriptor_shape_kji)

    i = torch.arange(id_, dtype=torch.float64) * stride + (stride - 1) / 2
    j = torch.arange(jd, dtype=torch.float64) * stride + (stride - 1) / 2
    k = torch.arange(kd, dtype=torch.float64) * stride + (stride - 1) / 2

    return (
        (k[:, None, None] <= k_size - 1)
        & (j[None, :, None] <= j_size - 1)
        & (i[None, None, :] <= i_size - 1)
    )


def infer_ct_descriptor_volume(
    ct_tensor_cpu,
    ct_affine_ijk_to_world,
    model,
    roi_size_kji=DEFAULT_ROI_KJI,
    overlap=DEFAULT_OVERLAP,
    descriptor_stride=DEFAULT_DESCRIPTOR_STRIDE,
    sw_batch_size=1,
    sw_device=None,
    pad_value=DEFAULT_PADDING_NORMALIZED,
    progress=False,
):
    """Infer one stitched descriptor volume for one native CT.

    Input: CPU tensor [1,1,K,J,I] (full native CT, normalized).
    Output: CPU tensor [1,C,ceil(K/s),ceil(J/s),ceil(I/s)].

    The CT affine is never modified. The output affine maps descriptor
    indices [i,j,k] to CT world mm. This function is inference-only;
    training requires a separate patch sampling and matching loss.
    """

    try:
        from monai.inferers import sliding_window_inference
    except ImportError as exc:
        raise ImportError(
            "MONAI is required: run `python -m pip install monai` "
            "in the same environment as your Jupyter kernel."
        ) from exc

    if (
        not isinstance(ct_tensor_cpu, torch.Tensor)
        or ct_tensor_cpu.ndim != 5
        or ct_tensor_cpu.shape[:2] != (1, 1)
        or ct_tensor_cpu.device.type != "cpu"
        or ct_tensor_cpu.dtype != torch.float32
    ):
        raise ValueError("CT tensor must be float32 CPU [1,1,K,J,I].")

    if not torch.isfinite(ct_tensor_cpu).all():
        raise ValueError("CT volume contains non-finite values.")

    if not isinstance(sw_batch_size, int) or sw_batch_size < 1:
        raise ValueError("sw_batch_size must be a positive integer.")

    if not np.isfinite(pad_value):
        raise ValueError("pad_value must be finite.")

    if getattr(model, "output_stride", descriptor_stride) != descriptor_stride:
        raise ValueError("Model output_stride and descriptor_stride do not match.")

    native_shape_kji = tuple(ct_tensor_cpu.shape[2:])
    native_shape_ijk = native_shape_kji[::-1]

    grid = aligned_sliding_shape(
        native_shape_kji,
        roi_size_kji=roi_size_kji,
        overlap=overlap,
        descriptor_stride=descriptor_stride,
    )

    padding_k, padding_j, padding_i = grid["padding_kji"]
    padded_ct = F.pad(
        ct_tensor_cpu,
        (0, padding_i, 0, padding_j, 0, padding_k),
        mode="constant",
        value=float(pad_value),
    )

    if sw_device is None:
        sw_device = "cuda" if torch.cuda.is_available() else "cpu"

    target_device = torch.device(sw_device)
    model = model.to(target_device)
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            stitched = sliding_window_inference(
                inputs=padded_ct,
                roi_size=grid["roi_size_kji"],
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=overlap,
                mode="gaussian",
                sw_device=target_device,
                device="cpu",
                progress=progress,
            )
    finally:
        model.train(was_training)

    if not isinstance(stitched, torch.Tensor) or stitched.ndim != 5:
        raise TypeError("The CT encoder must return one 5D descriptor tensor.")

    expected_padded = tuple(v // descriptor_stride for v in grid["padded_shape_kji"])

    if tuple(stitched.shape[2:]) != expected_padded:
        raise ValueError(
            f"Unexpected stitched descriptor shape: {tuple(stitched.shape[2:])}; "
            f"expected {expected_padded}. Check model stride and MONAI output."
        )

    # Remove descriptors belonging completely to padding. Partial cells
    # at the original high-end boundary remain, and are flagged below.
    descriptor_shape_kji = tuple(
        math.ceil(size / descriptor_stride) for size in native_shape_kji
    )
    dk, dj, di = descriptor_shape_kji
    descriptors = stitched[:, :, :dk, :dj, :di].contiguous()

    voxel_affine, world_affine = descriptor_affines(
        ct_affine_ijk_to_world, descriptor_stride=descriptor_stride
    )
    valid_centres = valid_descriptor_centres(
        native_shape_ijk, descriptor_shape_kji, stride=descriptor_stride
    )

    return {
        "ct_descriptors": descriptors,
        "ct_descriptor_to_native_voxel_ijk": voxel_affine,
        "ct_descriptor_to_world": world_affine,
        "valid_descriptor_centres_kji": valid_centres,
        "native_shape_ijk": native_shape_ijk,
        "descriptor_shape_kji": descriptor_shape_kji,
        "sliding_window_grid": grid,
    }
