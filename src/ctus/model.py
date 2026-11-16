"""
Networks from Markova et al. (2022), "Global Multi-modal 2D/3D Registration
via Local Descriptors Learning".

  - FeatureNet: a U-Net without its last upsampling layers. It turns an image
    into a grid of 32-dimensional descriptors at 1/8 of the input resolution.
    The same class builds the 2D network (US slices) and the 3D network (CT).

  - Optionally, each network also predicts which cells are kidney
    (segmentation as a second training target). This pushes the networks
    to learn what kidney tissue looks like in each modality, instead of
    memorising patient-specific texture. The paper suggests this in its
    conclusion; it is not part of the published method.

  - match_scores: compares every US descriptor with every CT descriptor
    (dot product), adds a learned "sink" for points that have no match,
    and turns the scores into match probabilities with a dual softmax.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def layers_for(dimensions):
    """Return the convolution and normalisation layer types for 2D or 3D images."""

    if dimensions == 2:
        return nn.Conv2d, nn.InstanceNorm2d
    if dimensions == 3:
        return nn.Conv3d, nn.InstanceNorm3d

    raise ValueError("dimensions must be 2 or 3")


class ResidualBlock(nn.Module):
    """
    Two 3x3 convolutions with a shortcut connection (He et al. 2016),
    using instance normalisation and leaky ReLU, as in the paper.
    """

    def __init__(self, in_channels, out_channels, dimensions, stride=1):
        super().__init__()
        Conv, Norm = layers_for(dimensions)

        self.conv1 = Conv(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.norm1 = Norm(out_channels, affine=True)
        self.conv2 = Conv(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = Norm(out_channels, affine=True)

        # The shortcut needs a 1x1 convolution when the shape changes
        if stride != 1 or in_channels != out_channels:
            self.shortcut = Conv(in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.leaky_relu(self.norm1(self.conv1(x)), 0.1)
        out = self.norm2(self.conv2(out))

        return F.leaky_relu(out + self.shortcut(x), 0.1)


class FeatureNet(nn.Module):
    """
    U-Net style feature extractor with output at 1/8 resolution.

    The encoder halves the resolution five times (down to 1/32), and the
    decoder goes back up to 1/8 only, using skip connections from the
    encoder. The output is a grid of descriptors.

    Parameters
    ----------
    dimensions : int
        2 for ultrasound slices, 3 for CT volumes.

    channels : tuple
        Number of feature channels at resolutions 1, 1/2, 1/4, 1/8, 1/16, 1/32.
        The paper found that a smaller network generalised better.

    descriptor_size : int
        Length of each output descriptor (32 in the paper).

    segmentation : bool
        Also predict a kidney score for every cell (see forward_with_segmentation).
    """

    def __init__(self, dimensions, channels=(8, 16, 32, 64, 96, 128), descriptor_size=32, segmentation=False):
        super().__init__()
        Conv, _ = layers_for(dimensions)

        self.dimensions = dimensions

        # Encoder: the first block keeps full resolution, every next one halves it
        self.encoder = nn.ModuleList()
        in_channels = 1

        for level, out_channels in enumerate(channels):
            stride = 1 if level == 0 else 2
            self.encoder.append(ResidualBlock(in_channels, out_channels, dimensions, stride))
            in_channels = out_channels

        # Decoder: 1/32 -> 1/16 -> 1/8, each time joined with the encoder output
        self.decoder = nn.ModuleList([
            ResidualBlock(channels[5] + channels[4], channels[4], dimensions),
            ResidualBlock(channels[4] + channels[3], channels[3], dimensions),
        ])

        # Final 1x1 convolution that produces the descriptors
        self.head = Conv(channels[3], descriptor_size, kernel_size=1)

        # Optional 1x1 convolution that gives one kidney score (logit) per cell
        if segmentation:
            self.segmentation_head = Conv(channels[3], 1, kernel_size=1)

    def features(self, image):
        """The decoder output at 1/8 resolution, shared by both heads."""

        # Run the encoder and remember every resolution level
        levels = []
        x = image

        for block in self.encoder:
            x = block(x)
            levels.append(x)

        # Decoder: upsample and join with the encoder features of the same size
        x = levels[5]

        for block, skip in zip(self.decoder, (levels[4], levels[3])):
            x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
            x = block(torch.cat([x, skip], dim=1))

        return x

    def forward(self, image):
        """Descriptors only (used for matching)."""

        return self.head(self.features(image))

    def forward_with_segmentation(self, image):
        """Descriptors and kidney logits, from the same features (used in training)."""

        x = self.features(image)

        return self.head(x), self.segmentation_head(x)


class MatchingModel(nn.Module):
    """
    The full trainable model: a 2D network for US, a 3D network for CT,
    and the learned sink score alpha.
    """

    def __init__(self, channels=(8, 16, 32, 64, 96, 128), descriptor_size=32, segmentation=False):
        super().__init__()

        self.us_net = FeatureNet(2, channels, descriptor_size, segmentation)
        self.ct_net = FeatureNet(3, channels, descriptor_size, segmentation)

        # Score given to "no match" (the sink row and column of the score matrix)
        self.sink_score = nn.Parameter(torch.tensor(1.0))


def match_scores(us_descriptors, ct_descriptors, sink_score):
    """
    Turn two sets of descriptors into a soft assignment matrix.

    Parameters
    ----------
    us_descriptors : torch.Tensor
        Shape (N, D): one descriptor per cell of the US grid.

    ct_descriptors : torch.Tensor
        Shape (M, D): one descriptor per cell of the CT grid.

    sink_score : torch.Tensor
        The learned score alpha for "no match".

    Returns
    -------
    torch.Tensor
        Log of the assignment matrix A, shape (N + 1, M + 1).
        The last row and the last column are the sink.
        A[i, j] = softmax over j of S[i, :]  *  softmax over i of S[:, j]   (Eq. 2)
    """

    # Similarity of every US cell with every CT cell (Eq. 1)
    scores = us_descriptors @ ct_descriptors.T

    # Add the sink row and column, filled with alpha
    n, m = scores.shape
    scores = torch.cat([scores, sink_score.expand(n, 1)], dim=1)
    scores = torch.cat([scores, sink_score.expand(1, m + 1)], dim=0)

    # Dual softmax, computed in log space for numerical stability
    log_assignment = scores.log_softmax(dim=1) + scores.log_softmax(dim=0)

    return log_assignment
