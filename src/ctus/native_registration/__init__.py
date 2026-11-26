"""Native-resolution CT / randomized 2D US registration pipeline."""

from .pair import load_registration_pair, validate_registration_pair

# Keep the new full-volume utilities available without importing MONAI here.
from .ct_encoder import CTDescriptorEncoder3D
from .ct_sliding_window import (
    aligned_sliding_shape,
    descriptor_affines,
    infer_ct_descriptor_volume,
    load_native_ct_volume,
)
from .inference_case import load_full_volume_inference_case

__all__ = [
    "load_registration_pair",
    "validate_registration_pair",
    "CTDescriptorEncoder3D",
    "aligned_sliding_shape",
    "descriptor_affines",
    "infer_ct_descriptor_volume",
    "load_native_ct_volume",
    "load_full_volume_inference_case",
]
