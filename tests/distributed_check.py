# SPDX-License-Identifier: Apache-2.0
"""Launch with torchrun --standalone --nproc-per-node=2 tests/distributed_check.py.

Checks combined-batch quantizer semantics, consecutive DDP GAN/flow steps,
cross-rank state agreement, mixed precision and per-rank checkpoint continuation.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist

from medldm.contracts import Conditioning
from medldm.models import VelocityUNet3D
from medldm.models.discriminator import PatchDiscriminator3D
from medldm.models.vq import FrozenLatentAdapter, VectorQuantizer, VQAutoencoder3D
from medldm.runtime import EMA, DistributedContext
from medldm.runtime.checkpoint import load_checkpoint, save_checkpoint, seed_everything
from medldm.runtime.precision import Precision
from medldm.serialization import unwrap
from medldm.systems import FlowMatchingSystem, VQGANSystem


class TestPerceptualRange(torch.nn.Module):
    def __init__(self, distance):
        super().__init__()
        self.distance = distance

    def forward(self, real, reconstruction):
        return self.distance((real / 3).clamp(-1, 1), (reconstruction / 3).clamp(-1, 1))


def build_vq():
    return VQAutoencoder3D(channels=(8, 16), num_res_blocks=1, latent_channels=2, num_embeddings=16)


def assert_rank_agreement(module):
    for name, value in module.state_dict().items():
        if not isinstance(value, torch.Tensor):
            continue
        reference = value.detach().clone()
        dist.broadcast(reference, src=0)
        torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-6, msg=name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--perceptual-backbone", type=Path)
    parser.add_argument("--perceptual-calibration", type=Path)
    args = parser.parse_args()
    if (args.perceptual_backbone is None) != (args.perceptual_calibration is None):
        parser.error("Supply both perceptual weight files")
    torch.set_num_threads(2)
    # Reference computed before process-group initialization: a single global batch.
    seed_everything(17)
    quantizer = VectorQuantizer(16, 2)
    inputs = torch.randn(4, 2, 4, 4, 4)
    reference = deepcopy(quantizer)
    expected, _, _ = reference(inputs)
    with DistributedContext.initialize(args.device) as runtime:
        assert runtime.world_size == 2
        quantizer = quantizer.to(runtime.device)
        actual, _, _ = quantizer(inputs.chunk(2)[runtime.rank].to(runtime.device))
        torch.testing.assert_close(
            actual.cpu(), expected.chunk(2)[runtime.rank], rtol=1e-5, atol=1e-6
        )
        for key, value in quantizer.state_dict().items():
            torch.testing.assert_close(
                value.cpu(), reference.state_dict()[key], rtol=1e-5, atol=1e-6
            )
        seed_everything(31)
        generator = runtime.wrap(build_vq())
        discriminator = runtime.wrap(PatchDiscriminator3D(base_channels=8, num_layers=2))
        ema = EMA(generator, decay=0.9)
        perceptual = None
        if args.perceptual_backbone:
            from medldm.objectives.perceptual import MultiviewPerceptualLoss

            perceptual = TestPerceptualRange(
                MultiviewPerceptualLoss.from_vgg_weights(
                    args.perceptual_backbone,
                    args.perceptual_calibration,
                    slices_per_axis=1,
                    chunk_size=2,
                )
            ).to(runtime.device)
        system = VQGANSystem(
            generator,
            discriminator,
            torch.optim.Adam(generator.parameters(), lr=1e-3),
            torch.optim.Adam(discriminator.parameters(), lr=1e-3),
            ema=ema,
            precision=Precision(runtime.device, args.precision),
            perceptual=perceptual,
            perceptual_weight=0.1 if perceptual is not None else 0.0,
        )
        seed_everything(41 + runtime.rank)
        images = torch.randn(2, 1, 16, 16, 16, device=runtime.device)
        gan_metrics = [system.training_step(images) for _ in range(3)]
        assert all(item["accepted_g"] == item["accepted_d"] == 1 for item in gan_metrics)
        if perceptual is not None:
            assert all(item["perceptual"] > 0 for item in gan_metrics)
            assert all(parameter.grad is None for parameter in perceptual.parameters())
        assert_rank_agreement(unwrap(generator))
        assert_rank_agreement(unwrap(discriminator))
        assert_rank_agreement(ema)
        frozen = FrozenLatentAdapter(deepcopy(unwrap(generator)))
        frozen_before = deepcopy(frozen.state_dict())
        seed_everything(51)
        velocity = runtime.wrap(
            VelocityUNet3D(
                in_channels=2,
                model_channels=8,
                channel_mult=(1, 2),
                num_res_blocks=1,
                context_dim=12,
                attention_levels=(False, True),
                attention_heads=2,
            )
        )
        flow = FlowMatchingSystem(
            velocity,
            frozen,
            torch.optim.Adam(velocity.parameters(), lr=1e-3),
            ema=EMA(velocity, decay=0.9),
            precision=Precision(runtime.device, args.precision),
        )
        seed_everything(61 + runtime.rank)
        conditioning = Conditioning(
            torch.randn(2, 5, 12, device=runtime.device),
            torch.ones(2, 5, dtype=torch.bool, device=runtime.device),
        )
        flow_metrics = [flow.training_step(images, conditioning) for _ in range(3)]
        assert all(item["accepted"] == 1 for item in flow_metrics)
        assert_rank_agreement(unwrap(velocity))
        assert_rank_agreement(flow.ema)
        checkpoint = args.output.parent / f"ddp-{args.precision}-resume.pt"
        save_checkpoint(checkpoint, flow, progress={"next_step": 3})
        expected_metrics = flow.training_step(images, conditioning)
        expected_state = deepcopy(unwrap(velocity).state_dict())
        progress = load_checkpoint(checkpoint, flow)
        actual_metrics = flow.training_step(images, conditioning)
        assert actual_metrics == expected_metrics
        assert progress == {"next_step": 3}
        for key, value in unwrap(velocity).state_dict().items():
            torch.testing.assert_close(value, expected_state[key], rtol=0, atol=0)
        for key, value in frozen.state_dict().items():
            torch.testing.assert_close(value, frozen_before[key], rtol=0, atol=0)
        if runtime.is_main:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "world_size": runtime.world_size,
                        "device": str(runtime.device),
                        "torch": torch.__version__,
                        "precision": args.precision,
                        "gan": gan_metrics,
                        "flow": flow_metrics,
                        "resume": actual_metrics,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"Distributed checks passed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
