# SPDX-License-Identifier: Apache-2.0
"""Fixed-step ODE integration, independent of model and latent conventions."""

import torch
from torch import Tensor


class ODESolver:
    def __init__(self, num_steps: int = 50, method: str = "heun"):
        if not isinstance(num_steps, int) or num_steps < 1 or method not in {"euler", "heun"}:
            raise ValueError("Expected positive integer num_steps and euler/heun method")
        self.num_steps, self.method = num_steps, method

    @torch.no_grad()
    def integrate(self, velocity, initial: Tensor, *, callback=None) -> Tensor:
        sample = initial.clone()
        dt = 1.0 / self.num_steps
        for step in range(self.num_steps):
            time = torch.full((sample.shape[0],), step * dt, device=sample.device)
            first = velocity(sample, time)
            if first.shape != sample.shape:
                raise ValueError("Velocity shape must equal sample shape")
            proposal = sample + dt * first
            if self.method == "heun":
                second = velocity(proposal, time + dt)
                proposal = sample + dt * (first + second) / 2
            sample = proposal
            if callback is not None:
                callback(step + 1, sample)
        return sample
