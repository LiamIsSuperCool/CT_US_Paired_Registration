"""Markova-style detector-free 2D/3D local descriptor encoders.

Paper: Markova et al., Global Multi-modal 2D/3D Registration via Local
Descriptors Learning (MICCAI 2022), arXiv:2205.03439, section 2.2.

Paper-specified design: separate 2D and 3D U-Net-like CNNs, residual blocks,
LeakyReLU, instance normalization, 32-dimensional descriptors at stride 8.

IMPORTANT: The paper does not publish exact feature widths, layer counts,
normalization configuration, or downsampling operators. This is a transparent
paper-consistent baseline, NOT an exact reproduction of unreleased weights.

Average-pooling downsamples in aligned 2x cells so our existing native-CT
stride-8 descriptor-to-world mapping (cell index * 8 + 3.5) is retained.
"""

import torch
import torch.nn.functional as F
from torch import nn


DEFAULT_FEATURE_WIDTHS = (8, 16, 24, 32, 48)


class ResidualBlock2D(nn.Module):
    """Two 3x3 convolutions with instance normalization and a residual path."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.activation = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x):
        residual = self.skip(x)
        y = self.activation(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.activation(y + residual)


class ResidualBlock3D(nn.Module):
    """3D counterpart of ResidualBlock2D."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1, bias=False)
        )
        self.activation = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x):
        residual = self.skip(x)
        y = self.activation(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.activation(y + residual)




class DilatedContext2D(nn.Module):
    """Multiscale descriptor-grid context without changing grid stride/coordinates.

    Depthwise 3x3 dilated branches cover offsets of 1, 2 and 4 descriptor
    cells in each direction. The zero-initialized fusion starts as an exact
    identity residual, allowing gradual learning of wider spatial context.
    """

    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation,
                      dilation=dilation, groups=channels, bias=False)
            for dilation in (1, 2, 4)
        ])
        self.fusion = nn.Conv2d(3 * channels, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.fusion.weight)

    def forward(self, x):
        views = [F.leaky_relu(branch(x), negative_slope=0.1) for branch in self.branches]
        return x + self.fusion(torch.cat(views, dim=1))


class DilatedContext3D(nn.Module):
    """3D counterpart of DilatedContext2D, applied to the CT stride-8 grid."""

    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation,
                      dilation=dilation, groups=channels, bias=False)
            for dilation in (1, 2, 4)
        ])
        self.fusion = nn.Conv3d(3 * channels, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.fusion.weight)

    def forward(self, x):
        views = [F.leaky_relu(branch(x), negative_slope=0.1) for branch in self.branches]
        return x + self.fusion(torch.cat(views, dim=1))


def _validate_context_mode(context_mode):
    if context_mode not in ("none", "dilated"):
        raise ValueError("context_mode must be 'none' or 'dilated'.")


class MarkovaUSDescriptorEncoder2D(nn.Module):
    """US frame [N,1,H,W] -> [N,32,H/8,W/8], H/W multiples of 16."""

    output_stride = 8

    def __init__(self, descriptor_channels=32, feature_widths=DEFAULT_FEATURE_WIDTHS,
                 context_mode="none"):
        super().__init__()
        _validate_context_mode(context_mode)
        channels = _validate_channels(descriptor_channels, feature_widths)
        c0, c1, c2, c3, c4 = channels

        self.stem = ResidualBlock2D(1, c0)
        self.down2 = ResidualBlock2D(c0, c1)
        self.down4 = ResidualBlock2D(c1, c2)
        self.down8 = ResidualBlock2D(c2, c3)
        self.bottleneck16 = ResidualBlock2D(c3, c4)
        self.decode8 = ResidualBlock2D(c4 + c3, c3)
        self.projection = nn.Conv2d(c3, descriptor_channels, kernel_size=1)
        # Preserve the baseline model's RNG stream for controlled experiments:
        # extra context initialization must not change downstream CT/matcher
        # weights or dataloader randomization at the same training seed.
        self.context = None
        if context_mode == "dilated":
            with torch.random.fork_rng(devices=[]):
                self.context = DilatedContext2D(c3)

    def forward(self, x):
        _validate_input(x, dimensionality=2)

        at1 = self.stem(x)
        at2 = self.down2(F.avg_pool2d(at1, 2, 2))
        at4 = self.down4(F.avg_pool2d(at2, 2, 2))
        at8 = self.down8(F.avg_pool2d(at4, 2, 2))
        at16 = self.bottleneck16(F.avg_pool2d(at8, 2, 2))

        up8 = F.interpolate(at16, size=at8.shape[2:], mode="bilinear", align_corners=False)
        merged8 = self.decode8(torch.cat((at8, up8), dim=1))
        if self.context is not None:
            merged8 = self.context(merged8)
        return self.projection(merged8)


class MarkovaCTDescriptorEncoder3D(nn.Module):
    """CT window [N,1,K,J,I] -> [N,32,K/8,J/8,I/8].

    Compatible with infer_ct_descriptor_volume and the existing native CT
    descriptor affine. A full CT is processed by MONAI windowing, not here.
    """

    output_stride = 8

    def __init__(self, descriptor_channels=32, feature_widths=DEFAULT_FEATURE_WIDTHS,
                 context_mode="none"):
        super().__init__()
        _validate_context_mode(context_mode)
        channels = _validate_channels(descriptor_channels, feature_widths)
        c0, c1, c2, c3, c4 = channels

        self.stem = ResidualBlock3D(1, c0)
        self.down2 = ResidualBlock3D(c0, c1)
        self.down4 = ResidualBlock3D(c1, c2)
        self.down8 = ResidualBlock3D(c2, c3)
        self.bottleneck16 = ResidualBlock3D(c3, c4)
        self.decode8 = ResidualBlock3D(c4 + c3, c3)
        self.projection = nn.Conv3d(c3, descriptor_channels, kernel_size=1)
        self.context = None
        if context_mode == "dilated":
            with torch.random.fork_rng(devices=[]):
                self.context = DilatedContext3D(c3)

    def forward(self, x):
        _validate_input(x, dimensionality=3)

        at1 = self.stem(x)
        at2 = self.down2(F.avg_pool3d(at1, 2, 2))
        at4 = self.down4(F.avg_pool3d(at2, 2, 2))
        at8 = self.down8(F.avg_pool3d(at4, 2, 2))
        at16 = self.bottleneck16(F.avg_pool3d(at8, 2, 2))

        up8 = F.interpolate(at16, size=at8.shape[2:], mode="trilinear", align_corners=False)
        merged8 = self.decode8(torch.cat((at8, up8), dim=1))
        if self.context is not None:
            merged8 = self.context(merged8)
        return self.projection(merged8)


def _validate_channels(descriptor_channels, feature_widths):
    if not isinstance(descriptor_channels, int) or descriptor_channels <= 0:
        raise ValueError("descriptor_channels must be a positive integer.")

    if len(feature_widths) != 5 or any(
        not isinstance(width, int) or width <= 0 for width in feature_widths
    ):
        raise ValueError("feature_widths must contain five positive integers.")

    return tuple(feature_widths)


def _validate_input(x, dimensionality):
    expected = dimensionality + 2

    if x.ndim != expected or x.shape[1] != 1:
        raise ValueError(f"Input must be [N,1,...] with {dimensionality} spatial axes.")

    if any(side < 16 or side % 16 != 0 for side in x.shape[2:]):
        raise ValueError("All spatial dimensions must be multiples of 16 and at least 16.")
