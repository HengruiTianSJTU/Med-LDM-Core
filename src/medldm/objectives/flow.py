# SPDX-License-Identifier: Apache-2.0
"""Rectified flow: noise at t=0, normalized data at t=1."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from medldm.contracts import LatentScaling


@dataclass(frozen=True)
class FlowBatch:
    sample: Tensor
    time: Tensor
    target: Tensor


class RectifiedFlowObjective:
    def __init__(
        self,
        time_sampling: str = "logit_normal",
        loc: float = 0.0,
        std: float = 1.0,
        scaling: LatentScaling = LatentScaling(),
    ):
        if time_sampling not in {"uniform", "logit_normal"} or std <= 0:
            raise ValueError("Expected uniform/logit_normal sampling and positive std")
        self.time_sampling, self.loc, self.std, self.scaling = time_sampling, loc, std, scaling

    def prepare(
        self,
        latents: Tensor,
        *,
        generator=None,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> FlowBatch:
        clean = self.scaling.normalize(latents)
        if noise is None:
            noise = torch.randn(
                clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
            )
        if time is None:
            if self.time_sampling == "uniform":
                time = torch.rand(clean.shape[0], device=clean.device, generator=generator)
            else:
                time = (
                    torch.randn(clean.shape[0], device=clean.device, generator=generator) * self.std
                    + self.loc
                ).sigmoid()
        if noise.shape != clean.shape or time.shape != (clean.shape[0],):
            raise ValueError("Noise and time shapes must match latents and batch")
        if not torch.isfinite(time).all() or ((time < 0) | (time > 1)).any():
            raise ValueError("Time must be finite and in [0,1]")
        blend = time.reshape(-1, *([1] * (latents.ndim - 1)))
        return FlowBatch((1 - blend) * noise + blend * clean, time, clean - noise)

    def loss(self, prediction: Tensor, batch: FlowBatch) -> Tensor:
        if prediction.shape != batch.target.shape:
            raise ValueError("Velocity prediction shape differs from target")
        return F.mse_loss(prediction.float(), batch.target.float())
