# SPDX-License-Identifier: Apache-2.0
"""Structural contracts; external components need not inherit package classes."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor


@dataclass(frozen=True)
class Conditioning:
    """Token embeddings and a boolean keep mask (True means attend)."""

    tokens: Tensor
    mask: Tensor

    def __post_init__(self) -> None:
        if self.tokens.ndim != 3 or self.mask.shape != self.tokens.shape[:2]:
            raise ValueError("Expected tokens [B,L,E] and mask [B,L]")
        if self.mask.dtype != torch.bool or self.mask.device != self.tokens.device:
            raise ValueError("Mask must be boolean and on the token device")
        if not self.mask.any(dim=1).all():
            raise ValueError("Each conditioning sequence must have at least one valid token")

    def to(self, device=None, dtype=None) -> "Conditioning":
        return Conditioning(self.tokens.to(device=device, dtype=dtype), self.mask.to(device=device))

    @classmethod
    def concatenate(cls, first: "Conditioning", second: "Conditioning") -> "Conditioning":
        return cls(torch.cat((first.tokens, second.tokens)), torch.cat((first.mask, second.mask)))


@runtime_checkable
class LatentAutoencoder(Protocol):
    latent_channels: int
    spatial_factor: tuple[int, int, int]

    def encode(self, images: Tensor) -> Tensor: ...
    def quantize(self, encoded: Tensor) -> tuple[Tensor, Tensor, object]: ...
    def decode(self, latents: Tensor) -> Tensor: ...


class VelocityModel(Protocol):
    def __call__(
        self, sample: Tensor, time: Tensor, conditioning: Conditioning | None = None
    ) -> Tensor: ...


@dataclass(frozen=True)
class LatentScaling:
    """Affine latent normalization, shared by training and inference."""

    scale: float = 1.0
    shift: float = 0.0

    def __post_init__(self) -> None:
        import math

        if not math.isfinite(self.scale) or self.scale <= 0 or not math.isfinite(self.shift):
            raise ValueError("scale must be finite and positive; shift must be finite")

    def normalize(self, value: Tensor) -> Tensor:
        return value * self.scale + self.shift

    def denormalize(self, value: Tensor) -> Tensor:
        return (value - self.shift) / self.scale
