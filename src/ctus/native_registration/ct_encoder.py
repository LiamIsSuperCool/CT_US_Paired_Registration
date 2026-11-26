"""Small, untrained 3D CT descriptor encoder for pipeline validation.

This is a shape-and-memory baseline, NOT a learned multimodal matcher.
The encoder outputs one descriptor every eight native CT voxels.
"""

import torch
from torch import nn


class CTDescriptorEncoder3D(nn.Module):
    """Produce dense CT features at 1/8 of each input spatial dimension.

    Input:  [batch, 1, K, J, I] in NiBabel's reversed axis order.
    Output: [batch, descriptor_channels, K/8, J/8, I/8].

    Each dimension of the input should be a multiple of eight when
    descriptor positions are merged from multiple sliding windows.
    """

    output_stride = 8

    def __init__(self, descriptor_channels=8):
        super().__init__()

        if (
            not isinstance(descriptor_channels, int)
            or isinstance(descriptor_channels, bool)
            or descriptor_channels < 1
        ):
            raise ValueError("descriptor_channels must be a positive integer.")

        self.encoder = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(24, descriptor_channels, kernel_size=1),
        )

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("CT input must have shape [N, 1, K, J, I].")

        return self.encoder(x)
