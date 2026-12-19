# SPDX-License-Identifier: Apache-2.0
"""Adapters for continuous latent modules without a quantization stage."""

from torch import Tensor, nn


class FrozenLatentAdapter(nn.Module):
    """Freeze parameters and codebook mode; caller retains ownership of autograd.

    Calling ``train()`` on a parent cannot enable codebook EMA updates. This adapter
    imposes no ``no_grad`` context, preserving gradients with respect to inputs.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.latent_channels = model.latent_channels
        self.spatial_factor = model.spatial_factor
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def encode(self, images: Tensor) -> Tensor:
        self.model.eval()
        return self.model.encode(images)

    def quantize(self, encoded: Tensor):
        self.model.eval()
        return self.model.quantize(encoded)

    def decode(self, latents: Tensor) -> Tensor:
        self.model.eval()
        return self.model.decode(latents)

    def forward(self, images: Tensor):
        self.model.eval()
        return self.model(images)


class ContinuousLatentAdapter(nn.Module):
    """Adapt tensor-valued encoders/decoders to the latent protocol.

    For posterior-valued VAEs, provide ``encode_fn(model, images)`` that explicitly
    chooses posterior sampling or mode. Decode functions similarly adapt structured
    output objects. This keeps posterior policy out of solvers and flow objectives.
    This adapter does not freeze its model or suppress gradients.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        latent_channels: int,
        spatial_factor: tuple[int, int, int],
        encode_fn=None,
        decode_fn=None,
    ):
        super().__init__()
        if latent_channels < 1 or len(spatial_factor) != 3 or min(spatial_factor) < 1:
            raise ValueError("Invalid latent shape metadata")
        self.model = model
        self.latent_channels, self.spatial_factor = latent_channels, tuple(spatial_factor)
        self.encode_fn, self.decode_fn = encode_fn, decode_fn

    def encode(self, images: Tensor) -> Tensor:
        output = (
            self.model.encode(images)
            if self.encode_fn is None
            else self.encode_fn(self.model, images)
        )
        if not isinstance(output, Tensor):
            raise TypeError("encode_fn must return a tensor; choose a posterior policy explicitly")
        return output

    def quantize(self, encoded: Tensor):
        return encoded, encoded.new_zeros(()), None

    def forward(self, images: Tensor):
        encoded = self.encode(images)
        return self.decode(encoded), encoded.new_zeros(())

    def decode(self, latents: Tensor) -> Tensor:
        output = (
            self.model.decode(latents)
            if self.decode_fn is None
            else self.decode_fn(self.model, latents)
        )
        if not isinstance(output, Tensor):
            raise TypeError("decode_fn must return an image tensor")
        return output
