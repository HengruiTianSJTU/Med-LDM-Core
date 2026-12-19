# SPDX-License-Identifier: Apache-2.0
"""Residual 3D vector-quantized autoencoder."""

from torch import Tensor, nn

from medldm.serialization import ModelSerializationMixin

from .adapters import FrozenLatentAdapter
from .blocks import SpatialResidualBlock, group_norm
from .quantizer import VectorQuantizer

__all__ = ["VQAutoencoder3D", "FrozenLatentAdapter", "VectorQuantizer"]


class VQAutoencoder3D(ModelSerializationMixin, nn.Module):
    """Symmetric residual autoencoder with an EMA codebook.

    Each entry in ``channels`` adds a factor-two spatial reduction. ``encode``
    returns continuous features; ``quantize`` makes discretization explicit.
    ``decode`` consumes latents without requantization. The output activation
    applies to the reconstructed image, after the output convolution.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int | None = None,
        channels=(32, 64, 128),
        num_res_blocks: int = 2,
        latent_channels: int = 4,
        num_embeddings: int = 512,
        commitment_weight: float = 0.25,
        codebook_decay: float = 0.99,
        distance_chunk_size: int = 4096,
        output_activation: str = "identity",
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        if (
            not channels
            or min(*channels, in_channels, out_channels, num_res_blocks, latent_channels) < 1
        ):
            raise ValueError("Channels, depth and block counts must be positive")
        if output_activation not in {"identity", "tanh"}:
            raise ValueError("output_activation must be identity or tanh")
        self.config = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            channels=list(channels),
            num_res_blocks=num_res_blocks,
            latent_channels=latent_channels,
            num_embeddings=num_embeddings,
            commitment_weight=commitment_weight,
            codebook_decay=codebook_decay,
            distance_chunk_size=distance_chunk_size,
            output_activation=output_activation,
        )
        self.latent_channels = latent_channels
        self.spatial_factor = (2 ** len(channels),) * 3
        encoder = []
        current = in_channels
        for width in channels:
            encoder.append(nn.Conv3d(current, width, 4, stride=2, padding=1))
            encoder.extend(SpatialResidualBlock(width) for _ in range(num_res_blocks))
            current = width
        encoder.extend((group_norm(current), nn.SiLU(), nn.Conv3d(current, latent_channels, 1)))
        self.encoder = nn.Sequential(*encoder)
        self.quantizer = VectorQuantizer(
            num_embeddings, latent_channels, commitment_weight, codebook_decay, distance_chunk_size
        )
        decoder = [nn.Conv3d(latent_channels, channels[-1], 3, padding=1)]
        current = channels[-1]
        for width in reversed(channels):
            decoder.extend(SpatialResidualBlock(current) for _ in range(num_res_blocks))
            decoder.extend(
                (
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv3d(current, width, 3, padding=1),
                )
            )
            current = width
        decoder.extend((group_norm(current), nn.SiLU()))
        self.decoder = nn.Sequential(*decoder)
        self.output = nn.Conv3d(current, out_channels, 3, padding=1)
        self.activation = nn.Tanh() if output_activation == "tanh" else nn.Identity()

    def encode(self, images: Tensor) -> Tensor:
        if images.ndim != 5 or images.shape[1] != self.config["in_channels"]:
            raise ValueError("Expected image volume [B,in_channels,D,H,W]")
        if any(size % factor for size, factor in zip(images.shape[2:], self.spatial_factor)):
            raise ValueError(f"Spatial sizes must be divisible by {self.spatial_factor}")
        return self.encoder(images)

    def quantize(self, encoded: Tensor):
        return self.quantizer(encoded)

    def decode(self, latents: Tensor) -> Tensor:
        return self.activation(self.output(self.decoder(latents)))

    def forward(self, images: Tensor):
        quantized, commitment, _ = self.quantize(self.encode(images))
        return self.decode(quantized), commitment

    def get_last_layer(self):
        return self.output.weight
