# SPDX-License-Identifier: Apache-2.0
"""EMA with explicit ownership of frozen parameters and mutable buffers."""

from copy import deepcopy

import torch
from torch import nn

from medldm.serialization import unwrap


class EMA(nn.Module):
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        super().__init__()
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.decay = decay
        self.shadow = deepcopy(unwrap(model)).eval().requires_grad_(False)
        self.register_buffer(
            "num_updates",
            torch.zeros((), dtype=torch.int64, device=next(self.shadow.parameters()).device),
        )

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model = unwrap(model)
        for name, source in model.named_parameters():
            target = self.shadow.get_parameter(name)
            if source.requires_grad:
                target.lerp_(source.detach().to(target), 1 - self.decay)
            else:
                target.copy_(source.detach())
        for name, source in model.named_buffers():
            self.shadow.get_buffer(name).copy_(source.detach())
        self.num_updates.add_(1)

    def get_extra_state(self):
        return {"decay": self.decay}

    def set_extra_state(self, state):
        self.decay = state["decay"]

    def forward(self, *args, **kwargs):
        return self.shadow(*args, **kwargs)
