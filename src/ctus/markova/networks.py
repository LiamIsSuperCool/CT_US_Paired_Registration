"""
Descriptor networks (build step 4b): one 2D encoder for US frames, one 3D encoder for CT.

Layout (Markova: U-Net-like without the last upsampling layers, residual blocks, leaky ReLU,
instance norm, 32-d descriptors at 1/8 resolution; "small" widths):

Normalisation (deliberate change, .ai_duo/20261125_135249): the US encoder keeps instance norm
(frames always have the same size); the CT encoder has NO normalisation. Instance-norm statistics
depend on how much air and table the input holds, so a 160^3 training crop and the whole test CT
gave different descriptors for the same cells (same best cell 11%). Without normalisation every
CT descriptor depends only on the 68^3 voxels around it, so crop and whole CT agree exactly away
from interior crop faces (scripts/parity_check.py).

    residual block (8)                         stride 1
    down 2x2(x2) stride 2 -> residual block (16)   stride 2
    down 2x2(x2) stride 2 -> residual block (24)   stride 4
    down 2x2(x2) stride 2 -> residual block (32)   stride 8
    1x1 conv -> 32-d descriptors (no normalisation: the norm carries confidence, Markova Sec. 2.2)

Lattice: every downsampling is a kernel-2, stride-2, unpadded convolution and every other
convolution is 3x3 with padding 1, so descriptor n is centred on input pixel/voxel 8n + 3.5 and
the output has shape // 8 cells per axis (tests/test_networks.py checks both).

Inputs are normalised before the network:
    US: clip to the 1st-99th percentile of the valid (in-fan) pixels, standardise on valid pixels,
        set invalid pixels to 0
    CT: clip HU to [-200, 300], scale to [0, 1]
"""

import numpy as np
import torch
from torch import nn

WIDTHS = (8, 16, 24, 32)
DESCRIPTOR_SIZE = 32
CELL = 8
CT_WINDOW_HU = (-200.0, 300.0)


# ----------------------------------------------------------------------------------------
# Intensity normalisation
# ----------------------------------------------------------------------------------------

def normalise_us(image, valid):
    """Frame (raw 0-255) -> standardised on its valid pixels; invalid pixels 0. float32."""
    image = np.asarray(image, np.float32)
    values = image[valid]
    if values.size < 2:
        return np.zeros_like(image)
    low, high = np.percentile(values, [1, 99])
    clipped = np.clip(image, low, high)
    mean, std = clipped[valid].mean(), clipped[valid].std()
    return np.where(valid, (clipped - mean) / max(std, 1e-6), 0).astype(np.float32)


def normalise_ct(hu):
    """HU -> [0, 1] over the window [-200, 300] HU. float32."""
    low, high = CT_WINDOW_HU
    return ((np.clip(np.asarray(hu, np.float32), low, high) - low) / (high - low)).astype(np.float32)


# ----------------------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------------------

def _layers(dims):
    if dims == 2:
        return nn.Conv2d, nn.InstanceNorm2d
    if dims == 3:
        return nn.Conv3d, nn.InstanceNorm3d
    raise ValueError("dims must be 2 or 3")


def deterministic():
    """Exact FP32 everywhere (no TF32), deterministic cuDNN: used by every training and check script."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


class ResidualBlock(nn.Module):
    """conv3-norm-act-conv3-norm, plus the input (1x1 projection when the width changes), then act."""

    def __init__(self, dims, in_channels, out_channels, normalise=True):
        super().__init__()
        conv, instance_norm = _layers(dims)
        norm = (lambda channels, affine: instance_norm(channels, affine=affine)) if normalise else \
            (lambda channels, affine: nn.Identity())
        self.body = nn.Sequential(
            conv(in_channels, out_channels, 3, padding=1), norm(out_channels, affine=True), nn.LeakyReLU(0.01),
            conv(out_channels, out_channels, 3, padding=1), norm(out_channels, affine=True))
        self.shortcut = nn.Identity() if in_channels == out_channels else conv(in_channels, out_channels, 1)
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.activation(self.body(x) + self.shortcut(x))


class Downsample(nn.Module):
    """Kernel 2, stride 2, no padding: cell n of the output covers inputs 2n and 2n + 1."""

    def __init__(self, dims, channels):
        super().__init__()
        conv, _ = _layers(dims)
        self.conv = conv(channels, channels, 2, stride=2, padding=0)

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Module):
    """Image (batch, 1, *spatial) -> descriptors (batch, 32, *spatial // 8)."""

    def __init__(self, dims, widths=WIDTHS, descriptor_size=DESCRIPTOR_SIZE, normalise=True):
        super().__init__()
        conv, _ = _layers(dims)
        self.stem = ResidualBlock(dims, 1, widths[0], normalise)
        self.downsamplers = nn.ModuleList(Downsample(dims, w) for w in widths[:-1])
        self.blocks = nn.ModuleList(ResidualBlock(dims, a, b, normalise) for a, b in zip(widths[:-1], widths[1:]))
        self.head = conv(widths[-1], descriptor_size, 1)

    def forward(self, x):
        x = self.stem(x)
        for down, block in zip(self.downsamplers, self.blocks):
            x = block(down(x))
        return self.head(x)


class DescriptorModel(nn.Module):
    """The two encoders and the learned sink score alpha (Markova Eq. 1)."""

    def __init__(self, widths=WIDTHS, alpha=1.0, ct_instance_norm=False):
        super().__init__()
        self.us = Encoder(2, widths, normalise=True)
        self.ct = Encoder(3, widths, normalise=ct_instance_norm)   # True only for the negative control
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
