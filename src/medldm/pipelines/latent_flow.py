# SPDX-License-Identifier: Apache-2.0
"""Inference composition; model classes and training systems remain independent."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from medldm.contracts import Conditioning, LatentScaling
from medldm.solvers import ODESolver


@dataclass(frozen=True)
class PipelineOutput:
    images: Tensor
    latents: Tensor


class LatentFlowPipeline(nn.Module):
    """Compose a latent decoder, velocity model and stateless solver.

    ``shape`` includes batch and latent channels. Geometry of generated volumes
    must be supplied explicitly by the caller at NIfTI export.
    """

    def __init__(
        self,
        autoencoder: nn.Module,
        velocity: nn.Module,
        solver: ODESolver | None = None,
        scaling: LatentScaling = LatentScaling(),
    ):
        super().__init__()
        self.autoencoder, self.velocity = autoencoder, velocity
        self.solver, self.scaling = solver or ODESolver(), scaling

    @torch.no_grad()
    def forward(
        self,
        shape: tuple[int, ...],
        *,
        conditioning: Conditioning | None = None,
        negative_conditioning: Conditioning | None = None,
        guidance_scale: float = 1.0,
        generator=None,
        noise: Tensor | None = None,
        callback=None,
    ) -> PipelineOutput:
        if len(shape) != 5 or min(shape) < 1 or shape[1] != self.autoencoder.latent_channels:
            raise ValueError("shape must be positive [B,latent_channels,D,H,W]")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if conditioning is None and guidance_scale != 1:
            raise ValueError("Guidance requires conditioning")
        parameter = next(self.velocity.parameters())
        if conditioning is not None:
            conditioning = conditioning.to(parameter.device, parameter.dtype)
            if conditioning.tokens.shape[0] != shape[0]:
                raise ValueError("Conditioning batch must match requested shape")
        if negative_conditioning is not None:
            if conditioning is None:
                raise ValueError("Negative conditioning requires positive conditioning")
            negative_conditioning = negative_conditioning.to(parameter.device, parameter.dtype)
        modes = self.autoencoder.training, self.velocity.training
        self.autoencoder.eval()
        self.velocity.eval()
        try:
            if noise is None:
                noise = torch.randn(
                    shape, device=parameter.device, dtype=parameter.dtype, generator=generator
                )
            else:
                if tuple(noise.shape) != tuple(shape):
                    raise ValueError("Noise shape mismatch")
                noise = noise.to(parameter)

            def velocity(sample, time):
                if conditioning is None or guidance_scale == 1:
                    return self.velocity(sample, time, conditioning)
                # Two evaluations also support differing positive/negative token lengths.
                negative = negative_conditioning
                unconditional = self.velocity(sample, time, negative)
                conditional = self.velocity(sample, time, conditioning)
                return unconditional + guidance_scale * (conditional - unconditional)

            normalized = self.solver.integrate(velocity, noise, callback=callback)
            latents = self.scaling.denormalize(normalized)
            images = self.autoencoder.decode(latents)
            return PipelineOutput(images, latents)
        finally:
            self.autoencoder.train(modes[0])
            self.velocity.train(modes[1])

    def save_pretrained(self, directory: str | Path):
        directory = Path(directory)
        self.autoencoder.save_pretrained(directory / "autoencoder")
        self.velocity.save_pretrained(directory / "velocity")
        manifest = {
            "format_version": 1,
            "autoencoder": type(self.autoencoder).__name__,
            "velocity": type(self.velocity).__name__,
            "scaling": asdict(self.scaling),
            "solver": {"num_steps": self.solver.num_steps, "method": self.solver.method},
        }
        (directory / "pipeline.json").write_text(json.dumps(manifest, indent=2) + "\n")

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        device="cpu",
        dtype=None,
        component_classes: dict | None = None,
    ):
        from medldm.models import VelocityUNet3D

        directory = Path(directory)
        manifest = json.loads((directory / "pipeline.json").read_text())
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported pipeline format")
        classes = {"VelocityUNet3D": VelocityUNet3D}
        if manifest["autoencoder"] == "VQAutoencoder3D":
            from medldm.models.vq import VQAutoencoder3D

            classes["VQAutoencoder3D"] = VQAutoencoder3D
        classes.update(component_classes or {})
        components = {}
        for role in ("autoencoder", "velocity"):
            name = manifest[role]
            if name not in classes:
                raise ValueError(f"Supply an explicit component class for {name}")
            components[role] = classes[name].from_pretrained(
                directory / role, device=device, dtype=dtype
            )
        return cls(
            **components,
            solver=ODESolver(**manifest["solver"]),
            scaling=LatentScaling(**manifest["scaling"]),
        ).eval()
