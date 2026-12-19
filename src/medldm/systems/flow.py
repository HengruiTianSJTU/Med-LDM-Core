# SPDX-License-Identifier: Apache-2.0
"""Flow optimization owns frozen latent extraction and conditional dropout."""

from dataclasses import asdict

import torch

from medldm.contracts import Conditioning
from medldm.objectives import RectifiedFlowObjective
from medldm.runtime.precision import Precision
from medldm.serialization import unwrap


class FlowMatchingSystem:
    def __init__(
        self,
        velocity,
        latent_model,
        optimizer,
        *,
        objective=None,
        ema=None,
        precision=None,
        conditioning_dropout: float = 0.1,
    ):
        if not 0 <= conditioning_dropout <= 1:
            raise ValueError("conditioning_dropout must be in [0,1]")
        if any(parameter.requires_grad for parameter in latent_model.parameters()):
            raise ValueError("Flow latent_model must be frozen; use FrozenLatentAdapter")
        self.velocity, self.latent_model, self.optimizer = velocity, latent_model, optimizer
        self.objective = objective or RectifiedFlowObjective()
        self.ema = ema
        self.precision = precision or Precision(next(velocity.parameters()).device)
        self.conditioning_dropout = conditioning_dropout
        self.global_step = 0

    def _configuration(self):
        return {
            "objective": {
                "time_sampling": self.objective.time_sampling,
                "loc": self.objective.loc,
                "std": self.objective.std,
                "scaling": asdict(self.objective.scaling),
            },
            "conditioning_dropout": self.conditioning_dropout,
            "velocity": getattr(unwrap(self.velocity), "config", None),
            "latent": getattr(
                getattr(self.latent_model, "model", self.latent_model), "config", None
            ),
        }

    def training_step(self, images, conditioning: Conditioning | None = None) -> dict[str, float]:
        self.velocity.train()
        self.latent_model.eval()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            encoded = self.latent_model.encode(images)
            latents, _, _ = self.latent_model.quantize(encoded)
        batch = self.objective.prepare(latents)
        if conditioning is not None:
            if conditioning.tokens.requires_grad:
                raise ValueError(
                    "Precomputed conditioning must be detached; joint text training needs its own system"
                )
            tokens = conditioning.tokens
            null = unwrap(self.velocity).null_conditioning(tokens.shape[0], tokens.shape[1])
            drop = torch.rand(tokens.shape[0], device=tokens.device) < self.conditioning_dropout
            conditioning = Conditioning(
                torch.where(drop[:, None, None], null.tokens, tokens),
                torch.where(drop[:, None], null.mask, conditioning.mask),
            )
        with self.precision.autocast():
            prediction = self.velocity(batch.sample, batch.time, conditioning)
            loss = self.objective.loss(prediction, batch)
        accepted, norm = self.precision.step(loss, self.optimizer, self.velocity.parameters())
        if accepted and self.ema is not None:
            self.ema.update(self.velocity)
        self.global_step += 1
        return {"loss": float(loss.detach()), "grad_norm": norm, "accepted": float(accepted)}

    def state_dict(self):
        return {
            "kind": "flow",
            "configuration": self._configuration(),
            "global_step": self.global_step,
            "velocity": unwrap(self.velocity).state_dict(),
            "latent": self.latent_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "precision": self.precision.state_dict(),
            "ema": None if self.ema is None else self.ema.state_dict(),
        }

    def load_state_dict(self, state):
        if state["kind"] != "flow" or state["configuration"] != self._configuration():
            raise ValueError("Flow checkpoint configuration mismatch")
        if (state["ema"] is None) != (self.ema is None):
            raise ValueError("EMA presence differs from checkpoint")
        unwrap(self.velocity).load_state_dict(state["velocity"], strict=True)
        self.latent_model.load_state_dict(state["latent"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.precision.load_state_dict(state["precision"])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.global_step = state["global_step"]
