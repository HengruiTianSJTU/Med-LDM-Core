# SPDX-License-Identifier: Apache-2.0
"""3D PatchGAN using per-sample GroupNorm to avoid batch-statistic coupling."""

from torch import nn

from medldm.serialization import ModelSerializationMixin

from .blocks import group_norm


class PatchDiscriminator3D(ModelSerializationMixin, nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 32, num_layers: int = 3):
        super().__init__()
        if min(in_channels, base_channels, num_layers) < 1:
            raise ValueError("Channels and layer count must be positive")
        self.config = dict(
            in_channels=in_channels, base_channels=base_channels, num_layers=num_layers
        )
        layers = []
        current = in_channels
        for level in range(num_layers):
            width = base_channels * min(2**level, 8)
            layers.append(nn.Conv3d(current, width, 4, stride=2, padding=1))
            if level:
                layers.append(group_norm(width))
            layers.append(nn.LeakyReLU(0.2))
            current = width
        layers.append(nn.Conv3d(current, 1, 3, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, images):
        return self.layers(images)
