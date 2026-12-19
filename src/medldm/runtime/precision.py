# SPDX-License-Identifier: Apache-2.0
"""Explicit autocast, scaler and optimizer-step acceptance."""

from contextlib import nullcontext

import torch


class Precision:
    def __init__(
        self, device: torch.device | str, mode: str = "fp32", max_grad_norm: float | None = None
    ):
        self.device = torch.device(device)
        if mode not in {"fp32", "bf16", "fp16"}:
            raise ValueError("Precision mode must be fp32, bf16 or fp16")
        if mode == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 training requires CUDA")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        self.mode, self.max_grad_norm = mode, max_grad_norm
        self.scaler = torch.amp.GradScaler("cuda", enabled=mode == "fp16")

    def autocast(self):
        if self.mode == "fp32":
            return nullcontext()
        dtype = torch.bfloat16 if self.mode == "bf16" else torch.float16
        return torch.autocast(self.device.type, dtype=dtype)

    def step(self, loss, optimizer, parameters) -> tuple[bool, float]:
        parameters = list(parameters)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm or float("inf"))
        finite = bool(torch.isfinite(norm))
        if self.scaler.is_enabled():
            self.scaler.step(optimizer)
            self.scaler.update()
        elif finite:
            optimizer.step()
        return finite, float(norm)

    def state_dict(self):
        return {
            "mode": self.mode,
            "max_grad_norm": self.max_grad_norm,
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state):
        if state["mode"] != self.mode or state["max_grad_norm"] != self.max_grad_norm:
            raise ValueError("Precision configuration differs from checkpoint")
        self.scaler.load_state_dict(state["scaler"])
