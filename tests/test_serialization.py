# SPDX-License-Identifier: Apache-2.0
import torch

from medldm.contracts import Conditioning, LatentScaling
from medldm.pipelines import LatentFlowPipeline
from medldm.solvers import ODESolver


def test_model_and_pipeline_roundtrip(vq, velocity, tmp_path):
    vq.eval()
    velocity.eval()
    pipeline = LatentFlowPipeline(vq, velocity, ODESolver(2), LatentScaling(0.7, -0.2))
    noise = torch.randn(2, 2, 4, 4, 4)
    condition = Conditioning(torch.randn(2, 3, 12), torch.ones(2, 3, dtype=torch.bool))
    expected = pipeline(tuple(noise.shape), noise=noise, conditioning=condition, guidance_scale=2)
    pipeline.save_pretrained(tmp_path / "pipeline")
    restored = LatentFlowPipeline.from_pretrained(tmp_path / "pipeline")
    actual = restored(tuple(noise.shape), noise=noise, conditioning=condition, guidance_scale=2)
    torch.testing.assert_close(actual.images, expected.images, rtol=0, atol=0)
    torch.testing.assert_close(actual.latents, expected.latents, rtol=0, atol=0)


def test_unconditional_pipeline_restores_modes(vq, velocity):
    vq.train()
    velocity.train()
    pipeline = LatentFlowPipeline(vq, velocity, ODESolver(1, "euler"))
    before = vq.quantizer.embedding.weight.detach().clone()
    result = pipeline((1, 2, 4, 4, 4), generator=torch.Generator().manual_seed(3))
    assert result.images.shape == (1, 1, 16, 16, 16)
    assert vq.training and velocity.training
    torch.testing.assert_close(before, vq.quantizer.embedding.weight)
