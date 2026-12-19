# SPDX-License-Identifier: Apache-2.0
"""Streaming scalar latent calibration without retaining a dataset in memory."""

import math

import torch

from medldm.contracts import LatentScaling


@torch.no_grad()
def estimate_latent_scaling(latent_model, batches, *, device="cpu", center=False) -> LatentScaling:
    """Estimate global latent std from training batches only, in float64.

    Supply a frozen latent adapter and an iterable of image tensors. Do not include
    validation cases. Persist this calibration with the inference pipeline.
    This is a single-process utility; distributed callers must shard and aggregate
    their statistics explicitly or run calibration once before torchrun.
    """
    if any(parameter.requires_grad for parameter in latent_model.parameters()):
        raise ValueError("Calibration requires a frozen latent adapter")
    count, mean, squared_deviation = 0, 0.0, 0.0
    latent_model.eval()
    for images in batches:
        latent, _, _ = latent_model.quantize(latent_model.encode(images.to(device)))
        values = latent.double()
        size = values.numel()
        if not size:
            continue
        batch_mean = float(values.mean())
        batch_deviation = float(((values - batch_mean) ** 2).sum())
        delta = batch_mean - mean
        total = count + size
        squared_deviation += batch_deviation + delta * delta * count * size / total
        mean += delta * size / total
        count = total
    if count < 2:
        raise ValueError("Insufficient latent values for calibration")
    std = math.sqrt(squared_deviation / count)
    if not math.isfinite(std) or std <= 1e-8:
        raise ValueError("Latent distribution has zero or non-finite variance")
    return LatentScaling(1 / std, -mean / std if center else 0.0)
