# SPDX-License-Identifier: Apache-2.0
"""Method-specific G → EMA → D sequence with explicit graph isolation."""

import torch
import torch.nn.functional as F

from medldm.objectives.adversarial import adaptive_weight, discriminator_loss
from medldm.runtime.precision import Precision
from medldm.serialization import unwrap


class VQGANSystem:
    """Train a VQ generator and a separately wrapped discriminator.

    Generator-phase discriminator evaluation uses frozen parameters outside its
    DDP wrapper. The discriminator's single trainable forward concatenates real
    and detached fake samples. Use per-sample normalization (the supplied PatchGAN
    uses GroupNorm); batch-statistic discriminators change this method's semantics.
    Adaptive weighting requires a differentiable ``get_last_layer`` parameter.
    """

    def __init__(
        self,
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        *,
        ema=None,
        precision=None,
        perceptual=None,
        perceptual_weight=0.0,
        pixel_weight=1.0,
        codebook_weight=1.0,
        adversarial_weight=0.75,
        discriminator_start=0,
        discriminator_factor=1.0,
        loss_kind="hinge",
    ):
        self.generator, self.discriminator = generator, discriminator
        self.optimizer_g, self.optimizer_d = optimizer_g, optimizer_d
        self.ema = ema
        self.precision = precision or Precision(next(generator.parameters()).device)
        if self.precision.mode == "fp16":
            raise ValueError(
                "Adaptive VQGAN supports fp32/bf16; fp16 probes require separate loss scaling"
            )
        if perceptual_weight and perceptual is None:
            raise ValueError(
                "Provide a validated perceptual module when perceptual_weight is nonzero"
            )
        if (
            min(
                perceptual_weight,
                pixel_weight,
                codebook_weight,
                adversarial_weight,
                discriminator_factor,
            )
            < 0
        ):
            raise ValueError("Loss weights must be nonnegative")
        if discriminator_start < 0 or loss_kind not in {"hinge", "logistic"}:
            raise ValueError("Invalid discriminator warmup or loss kind")
        self.perceptual = perceptual
        if perceptual is not None:
            perceptual.eval().requires_grad_(False)
        self.loss_config = dict(
            perceptual_weight=perceptual_weight,
            pixel_weight=pixel_weight,
            codebook_weight=codebook_weight,
            adversarial_weight=adversarial_weight,
            discriminator_start=discriminator_start,
            discriminator_factor=discriminator_factor,
            loss_kind=loss_kind,
        )
        self.global_step = 0

    def training_step(self, images) -> dict[str, float]:
        self.generator.train()
        self.discriminator.train()
        self.optimizer_g.zero_grad(set_to_none=True)
        self.optimizer_d.zero_grad(set_to_none=True)
        discriminator = unwrap(self.discriminator)
        flags = [parameter.requires_grad for parameter in discriminator.parameters()]
        config = self.loss_config
        factor = (
            config["discriminator_factor"]
            if self.global_step >= config["discriminator_start"]
            else 0.0
        )
        # No hooks or callbacks may split this atomic sequence.
        try:
            discriminator.requires_grad_(False)
            with self.precision.autocast():
                reconstruction, commitment = self.generator(images)
                pixel = F.l1_loss(reconstruction.float(), images.float())
                perceptual = images.new_zeros(())
                if config["perceptual_weight"]:
                    self.perceptual.eval()
                    perceptual = self.perceptual(images, reconstruction)
                nll = config["pixel_weight"] * pixel + config["perceptual_weight"] * perceptual
                adversarial = -discriminator(reconstruction).float().mean()
                weight = adaptive_weight(
                    nll,
                    adversarial,
                    unwrap(self.generator).get_last_layer(),
                    config["adversarial_weight"],
                )
                loss_g = (
                    nll
                    + factor * weight * adversarial
                    + config["codebook_weight"] * commitment.float().mean()
                )
            accepted_g, norm_g = self.precision.step(
                loss_g, self.optimizer_g, self.generator.parameters()
            )
            if accepted_g and self.ema is not None:
                self.ema.update(self.generator)
        finally:
            for parameter, flag in zip(discriminator.parameters(), flags):
                parameter.requires_grad_(flag)
        with self.precision.autocast():
            logits = self.discriminator(torch.cat((images.detach(), reconstruction.detach())))
            real, fake = logits.float().chunk(2)
            loss_d = factor * discriminator_loss(real, fake, config["loss_kind"])
        accepted_d, norm_d = self.precision.step(
            loss_d, self.optimizer_d, self.discriminator.parameters()
        )
        self.global_step += 1
        return {
            "loss_g": float(loss_g.detach()),
            "loss_d": float(loss_d.detach()),
            "pixel": float(pixel.detach()),
            "perceptual": float(perceptual.detach()),
            "commitment": float(commitment.detach()),
            "adaptive_weight": float(weight),
            "grad_norm_g": norm_g,
            "grad_norm_d": norm_d,
            "accepted_g": float(accepted_g),
            "accepted_d": float(accepted_d),
        }

    def _configuration(self):
        return {
            "loss": self.loss_config,
            "generator": getattr(unwrap(self.generator), "config", None),
            "discriminator": getattr(unwrap(self.discriminator), "config", None),
        }

    def state_dict(self):
        return {
            "kind": "vqgan",
            "configuration": self._configuration(),
            "global_step": self.global_step,
            "generator": unwrap(self.generator).state_dict(),
            "discriminator": unwrap(self.discriminator).state_dict(),
            "optimizer_g": self.optimizer_g.state_dict(),
            "optimizer_d": self.optimizer_d.state_dict(),
            "ema": None if self.ema is None else self.ema.state_dict(),
            "perceptual": None if self.perceptual is None else self.perceptual.state_dict(),
            "precision": self.precision.state_dict(),
        }

    def load_state_dict(self, state):
        if state["kind"] != "vqgan" or state["configuration"] != self._configuration():
            raise ValueError("VQGAN checkpoint configuration mismatch")
        if (state["ema"] is None) != (self.ema is None):
            raise ValueError("EMA presence differs from checkpoint")
        if (state["perceptual"] is None) != (self.perceptual is None):
            raise ValueError("Perceptual module presence differs from checkpoint")
        unwrap(self.generator).load_state_dict(state["generator"], strict=True)
        unwrap(self.discriminator).load_state_dict(state["discriminator"], strict=True)
        self.optimizer_g.load_state_dict(state["optimizer_g"])
        self.optimizer_d.load_state_dict(state["optimizer_d"])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        if self.perceptual is not None:
            self.perceptual.load_state_dict(state["perceptual"])
        self.precision.load_state_dict(state["precision"])
        self.global_step = state["global_step"]
