# SPDX-License-Identifier: Apache-2.0
"""Explicit single-device/torchrun recipe for an extracted MSD task.

This example is intentionally a thin, editable application. Optimization order
belongs to the method systems; data iteration and experiment policy remain here.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from medldm.conditioning import BiomedBERTEncoder
from medldm.contracts import Conditioning, LatentScaling
from medldm.data import MSDDataset, VolumePreprocessor, collate_volumes, split_cases
from medldm.models import VelocityUNet3D
from medldm.models.discriminator import PatchDiscriminator3D
from medldm.models.vq import FrozenLatentAdapter, VQAutoencoder3D
from medldm.objectives import RectifiedFlowObjective
from medldm.runtime import EMA, DistributedContext
from medldm.runtime.checkpoint import load_checkpoint, save_checkpoint, seed_everything
from medldm.runtime.precision import Precision
from medldm.serialization import unwrap
from medldm.systems import FlowMatchingSystem, VQGANSystem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["vq", "flow"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--autoencoder", type=Path)
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument(
        "--prompt", default="T1-weighted magnetic resonance image of the hippocampus."
    )
    parser.add_argument("--shape", type=int, nargs=3, default=(48, 64, 48))
    parser.add_argument("--normalization", choices=["mri", "ct", "none"], default="mri")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-rank batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--discriminator-start", type=int, default=200)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--latent-scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache-data", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_every, args.log_every) < 1:
        parser.error("steps, batch size and intervals must be positive")
    torch.set_num_threads(4)
    with DistributedContext.initialize() as runtime:
        seed_everything(args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        transform = VolumePreprocessor(tuple(args.shape), normalization=args.normalization)
        dataset = MSDDataset(args.data, transform=transform)
        training, validation = split_cases(dataset.records, seed=args.seed)
        dataset = MSDDataset(args.data, transform=transform, records=training)
        if runtime.is_main:
            (args.output / "split.json").write_text(
                json.dumps({"training": training, "validation": validation}, indent=2)
            )
            config = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            }
            config["world_size"] = runtime.world_size
            (args.output / "run.json").write_text(json.dumps(config, indent=2))
        if args.cache_data:
            dataset = [dataset[index] for index in range(len(dataset))]
        sampler = runtime.sampler(dataset, seed=args.seed)
        if len(sampler) < args.batch_size:
            parser.error("Per-rank dataset is smaller than batch size")
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            drop_last=True,
            num_workers=args.workers,
            collate_fn=collate_volumes,
            generator=torch.Generator().manual_seed(args.seed + runtime.rank),
        )
        model_config = json.loads(args.model_config.read_text())
        precision = Precision(runtime.device, args.precision, max_grad_norm=1.0)
        text_context = None
        if args.stage == "vq":
            model = runtime.wrap(VQAutoencoder3D(**model_config))
            discriminator = runtime.wrap(PatchDiscriminator3D())
            system = VQGANSystem(
                model,
                discriminator,
                torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.5, 0.9)),
                torch.optim.Adam(
                    discriminator.parameters(), lr=args.learning_rate, betas=(0.5, 0.9)
                ),
                ema=EMA(model, args.ema_decay),
                precision=precision,
                discriminator_start=args.discriminator_start,
            )
        else:
            if args.autoencoder is None:
                parser.error("flow stage requires --autoencoder export")
            latent = FrozenLatentAdapter(
                VQAutoencoder3D.from_pretrained(args.autoencoder, device=runtime.device)
            )
            model = runtime.wrap(VelocityUNet3D(**model_config))
            if args.text_encoder:
                encoder = BiomedBERTEncoder.from_pretrained(
                    args.text_encoder, local_files_only=True
                ).to(runtime.device)
                text_context = encoder([args.prompt])
                if text_context.tokens.shape[-1] != model_config["context_dim"]:
                    parser.error("Text encoder hidden size differs from velocity context_dim")
                del encoder
            objective = RectifiedFlowObjective(scaling=LatentScaling(args.latent_scale))
            system = FlowMatchingSystem(
                model,
                latent,
                torch.optim.AdamW(model.parameters(), lr=args.learning_rate),
                objective=objective,
                ema=EMA(model, args.ema_decay),
                precision=precision,
            )
        epoch, next_batch = 0, 0
        if args.resume:
            progress = load_checkpoint(args.resume, system)
            epoch, next_batch = progress["epoch"], progress["next_batch"]
        else:
            seed_everything(args.seed + runtime.rank)
        metrics_file = args.output / "metrics.jsonl"
        while system.global_step < args.steps:
            sampler.set_epoch(epoch)
            for index, batch in enumerate(loader):
                if index < next_batch:
                    continue
                images = batch["image"].to(runtime.device)
                if args.stage == "flow":
                    conditioning = (
                        None
                        if text_context is None
                        else Conditioning(
                            text_context.tokens.expand(images.shape[0], -1, -1),
                            text_context.mask.expand(images.shape[0], -1),
                        )
                    )
                    metrics = system.training_step(images, conditioning)
                else:
                    metrics = system.training_step(images)
                if system.global_step % args.log_every == 0 or system.global_step == 1:
                    metrics = {
                        key: float(runtime.mean(torch.tensor(value, device=runtime.device)))
                        for key, value in metrics.items()
                    }
                    metrics["step"] = system.global_step
                    if runtime.is_main:
                        line = json.dumps(metrics)
                        print(line, flush=True)
                        with metrics_file.open("a") as handle:
                            handle.write(line + "\n")
                if system.global_step % args.save_every == 0 or system.global_step == args.steps:
                    save_checkpoint(
                        args.output / "latest.pt",
                        system,
                        progress={"epoch": epoch, "next_batch": index + 1},
                    )
                if system.global_step >= args.steps:
                    break
            epoch, next_batch = epoch + 1, 0
        if runtime.is_main:
            unwrap(model).save_pretrained(args.output / "model")
            system.ema.shadow.save_pretrained(args.output / "ema")
            print(f"Completed {system.global_step} steps; exports: {args.output}", flush=True)


if __name__ == "__main__":
    main()
