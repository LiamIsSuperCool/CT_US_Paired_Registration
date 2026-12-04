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

Wide network (WideDescriptorModel, added 2026-11-30; DescriptorModel above is unchanged)
-------------------------------------------------------------------------------------
Why: a descriptor of the network above sees 68 voxels = 85 mm. That is one kidney and its fat:
not enough to tell the left kidney from the right, or where in the body the patch lies.
What: the same four levels, then deeper levels and a decoder that brings their wide view back to
the 1/8 grid (a U-Net whose last three upsampling steps are left out, as in the paper):

    ... residual block (32) at stride 8                 --------------- skip ---------+
    down 2x2(x2) stride 2 -> residual block (48)   stride 16                           |
    [US only] down -> residual block (64) stride 32 -> up x2, concat, block (48)       |
    up x2 (each coarse cell copied to its 2 fine cells per axis), concat with the skip, <-+
    residual block (32) -> 1x1 conv -> 32-d descriptors at stride 8 (same lattice as above)

From the paper: U-Net shape without the last upsampling layers, residual blocks, leaky ReLU,
instance norm, 32-d descriptors at 1/8. Not in the paper (our choices): the number of levels and
the widths; no normalisation in the CT branch (as above); copy-upsampling; CT depth 1 extra level.

    view of one descriptor       before            wide
    CT                           68 voxels, 85 mm  172 voxels, 215 mm  (107 mm to each side: from a
                                                   kidney this reaches the spine and liver/spleen)
    US                           68 pixels, 85 mm  380 pixels > the whole 128-pixel (160 mm) frame

Crop = whole CT, exactly (tests/test_wide_network.py), needs three things:
  - no normalisation in the CT branch (as before);
  - crop origins on multiples of 16 voxels (WIDE_ORIGIN_STEP), so that the stride-16 cells of the
    crop are the stride-16 cells of the whole CT;
  - a wider dropped band at crop faces inside the CT. A descriptor in cell c uses the stride-8
    features of cells c-7 ... c+7 (worst case), and each of those sees 30 voxels below and beyond
    its own 8: 7 cells + 30 voxels = 86 voxels = 10.75 cells -> WIDE_BAND_CELLS = 11.
With 11 cells dropped on both sides a 224^3 crop (28 cells) would keep only 6 cells per axis, so
the wide network trains on 288^3 crops (36 cells, WIDE_CROP): 14 kept cells = 175 mm per axis
when all faces are inside the CT (more when the crop reaches a CT face).
The CT branch has ONE extra level only: a second one would see 380 voxels and need a 24-cell band.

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

# Wide network (see the module text)
WIDE_US_DEEP_WIDTHS = (48, 64)       # extra US levels at stride 16 and 32
WIDE_CT_DEEP_WIDTHS = (48,)          # one extra CT level at stride 16
WIDE_CROP = 288                      # training crop size in voxels
WIDE_BAND_CELLS = 11                 # cells dropped at crop faces inside the CT
WIDE_ORIGIN_STEP = 16                # crop origins are multiples of this many voxels
# A distractor crop must leave at least this many in-fan US cells outside the crop (sink targets):
# one full row of the 16 x 16 US grid, about a tenth of a typical fan. Fewer would give a whole
# training example to a handful of rows; asking for more makes suitable crops rare.
WIDE_DISTRACTOR_MIN_SINK_ROWS = 16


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


# ----------------------------------------------------------------------------------------
# Wide network: deeper levels plus a decoder back to the 1/8 grid
# ----------------------------------------------------------------------------------------

def upsample_to(coarse, shape):
    """Copy every coarse cell to its 2 fine cells per axis (coarse cell m covers fine cells 2m and
    2m + 1, the reverse of Downsample). When the fine grid has an odd number of cells its last
    cell has no coarse cell: it gets zeros (it always lies at a real image face)."""
    for axis in range(2, coarse.dim()):
        coarse = coarse.repeat_interleave(2, dim=axis)
    padding = []
    for axis in reversed(range(2, coarse.dim())):
        padding += [0, shape[axis] - coarse.shape[axis]]
    return nn.functional.pad(coarse, padding)


class ContextEncoder(nn.Module):
    """Image (batch, 1, *spatial) -> descriptors (batch, 32, *spatial // 8), like Encoder, but each
    descriptor also gets the wide view of `deep_widths` extra levels through a decoder."""

    def __init__(self, dims, widths=WIDTHS, deep_widths=(48,), descriptor_size=DESCRIPTOR_SIZE, normalise=True):
        super().__init__()
        conv, _ = _layers(dims)
        self.stem = ResidualBlock(dims, 1, widths[0], normalise)
        self.downsamplers = nn.ModuleList(Downsample(dims, w) for w in widths[:-1])
        self.blocks = nn.ModuleList(ResidualBlock(dims, a, b, normalise) for a, b in zip(widths[:-1], widths[1:]))
        levels = (widths[-1],) + tuple(deep_widths)                       # widths at stride 8, 16, 32, ...
        self.deep_downsamplers = nn.ModuleList(Downsample(dims, w) for w in levels[:-1])
        self.deep_blocks = nn.ModuleList(ResidualBlock(dims, a, b, normalise) for a, b in zip(levels[:-1], levels[1:]))
        # decoder, deepest first: (finer level's features + upsampled coarser features) -> finer width
        self.decoder_blocks = nn.ModuleList(ResidualBlock(dims, fine + coarse, fine, normalise)
                                            for fine, coarse in reversed(list(zip(levels[:-1], levels[1:]))))
        self.head = conv(widths[-1], descriptor_size, 1)

    def forward(self, x):
        x = self.stem(x)
        for down, block in zip(self.downsamplers, self.blocks):
            x = block(down(x))
        features = [x]                                                    # stride 8, 16, 32, ...
        for down, block in zip(self.deep_downsamplers, self.deep_blocks):
            features.append(block(down(features[-1])))
        x = features.pop()
        for block in self.decoder_blocks:
            skip = features.pop()
            x = block(torch.cat([skip, upsample_to(x, skip.shape)], dim=1))
        return self.head(x)


class WideDescriptorModel(nn.Module):
    """DescriptorModel with the wide-view encoders (same interface: .us, .ct, .alpha)."""

    def __init__(self, widths=WIDTHS, alpha=1.0):
        super().__init__()
        self.us = ContextEncoder(2, widths, WIDE_US_DEEP_WIDTHS, normalise=True)
        self.ct = ContextEncoder(3, widths, WIDE_CT_DEEP_WIDTHS, normalise=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
