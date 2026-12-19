# SPDX-License-Identifier: Apache-2.0
"""Run one real MSD/BiomedBERT integration without a long training experiment."""

import argparse
import json
from pathlib import Path

import torch

from medldm.conditioning import BiomedBERTEncoder
from medldm.data import MSDDataset, VolumePreprocessor, collate_volumes
from medldm.models import VelocityUNet3D
from medldm.models.discriminator import PatchDiscriminator3D
from medldm.models.vq import FrozenLatentAdapter, VQAutoencoder3D
from medldm.pipelines import LatentFlowPipeline
from medldm.runtime import EMA
from medldm.runtime.checkpoint import seed_everything
from medldm.solvers import ODESolver
from medldm.systems import FlowMatchingSystem, VQGANSystem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--vq-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device(args.device)
    dataset = MSDDataset(args.data, transform=VolumePreprocessor((32, 48, 32)), load_labels=True)
    batch = collate_volumes([dataset[0], dataset[1]])
    images = batch["image"].to(device)
    text = BiomedBERTEncoder.from_pretrained(args.text_encoder, local_files_only=True).to(device)
    texts = [
        "Magnetic resonance image of the hippocampus.",
        "A T1-weighted magnetic resonance image of a healthy human brain and hippocampus.",
    ]
    conditioning = text(texts)
    single = text(texts[:1])
    count = int(single.mask[0].sum())
    torch.testing.assert_close(
        single.tokens[0, :count], conditioning.tokens[0, :count], atol=2e-5, rtol=2e-5
    )
    assert not conditioning.tokens.requires_grad
    text.train()
    assert not text.model.training
    autoencoder = VQAutoencoder3D(**json.loads(args.vq_config.read_text())).to(device)
    discriminator = PatchDiscriminator3D(base_channels=16, num_layers=2).to(device)
    gan = VQGANSystem(
        autoencoder,
        discriminator,
        torch.optim.Adam(autoencoder.parameters(), lr=1e-4),
        torch.optim.Adam(discriminator.parameters(), lr=1e-4),
        ema=EMA(autoencoder, 0.9),
    )
    gan_metrics = [gan.training_step(images) for _ in range(2)]
    latent = FrozenLatentAdapter(autoencoder)
    velocity = VelocityUNet3D(
        in_channels=4,
        model_channels=16,
        channel_mult=(1, 2),
        num_res_blocks=1,
        context_dim=text.context_dim,
        attention_levels=(False, True),
        attention_heads=4,
    ).to(device)
    flow = FlowMatchingSystem(
        velocity, latent, torch.optim.AdamW(velocity.parameters(), lr=1e-4), ema=EMA(velocity, 0.9)
    )
    flow_metrics = [flow.training_step(images, conditioning) for _ in range(2)]
    shape = (2, 4, 8, 12, 8)
    pipeline = LatentFlowPipeline(autoencoder, velocity, ODESolver(2))
    output = pipeline(
        shape,
        conditioning=conditioning,
        guidance_scale=2,
        generator=torch.Generator(device=device).manual_seed(42),
    )
    assert output.images.shape == images.shape and torch.isfinite(output.images).all()
    unconditional = pipeline((1, *shape[1:]))
    assert unconditional.images.shape == (1, 1, 32, 48, 32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "passed",
        "torch": torch.__version__,
        "device": str(device),
        "cases": len(dataset),
        "image_shape": list(images.shape),
        "label_ids": sorted(batch["label"].unique().tolist()),
        "text_shape": list(conditioning.tokens.shape),
        "text_mask_counts": conditioning.mask.sum(1).tolist(),
        "gan": gan_metrics,
        "flow": flow_metrics,
        "sample_shape": list(output.images.shape),
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
