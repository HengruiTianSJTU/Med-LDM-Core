# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import torch

from medldm.contracts import Conditioning
from medldm.models.discriminator import PatchDiscriminator3D
from medldm.runtime import EMA
from medldm.runtime.checkpoint import load_checkpoint, save_checkpoint
from medldm.systems import FlowMatchingSystem, VQGANSystem


def test_frozen_adapter_preserves_codebook_and_input_gradients(vq):
    from medldm.models.vq import FrozenLatentAdapter

    adapter = FrozenLatentAdapter(vq)
    before = deepcopy(vq.state_dict())
    adapter.train()
    inputs = torch.randn(2, 1, 16, 16, 16, requires_grad=True)
    reconstruction, _ = adapter(inputs)
    reconstruction.square().mean().backward()
    assert inputs.grad is not None
    assert not vq.training and not vq.quantizer.training
    assert all(parameter.grad is None for parameter in vq.parameters())
    for key, value in vq.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_ema_copies_frozen_codebook(vq):
    ema = EMA(vq, decay=0.5)
    trainable = next(vq.parameters())
    before = trainable.detach().clone()
    with torch.no_grad():
        trainable.add_(2)
        vq.quantizer.embedding.weight.add_(3)
        vq.quantizer.ema_sum.add_(4)
    ema.update(vq)
    torch.testing.assert_close(next(ema.shadow.parameters()), before + 1)
    torch.testing.assert_close(ema.shadow.quantizer.embedding.weight, vq.quantizer.embedding.weight)
    torch.testing.assert_close(ema.shadow.quantizer.ema_sum, vq.quantizer.ema_sum)
    ema.train()
    assert not ema.shadow.training


def make_gan(vq):
    discriminator = PatchDiscriminator3D(base_channels=8, num_layers=2)
    return VQGANSystem(
        vq,
        discriminator,
        torch.optim.Adam(vq.parameters(), lr=1e-3),
        torch.optim.Adam(discriminator.parameters(), lr=1e-3),
        ema=EMA(vq, decay=0.9),
    )


def test_gan_two_steps_and_gradient_isolation(vq):
    system = make_gan(vq)
    for _ in range(2):
        metrics = system.training_step(torch.randn(2, 1, 16, 16, 16))
        assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
        assert metrics["accepted_g"] == metrics["accepted_d"] == 1
        assert metrics["adaptive_weight"] > 0
    gradients = [
        parameter.grad.clone() if parameter.grad is not None else None
        for parameter in vq.parameters()
    ]
    system.optimizer_d.zero_grad(set_to_none=True)
    system.discriminator(torch.randn(2, 1, 16, 16, 16).detach()).square().mean().backward()
    for parameter, gradient in zip(vq.parameters(), gradients):
        if gradient is not None:
            torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
    assert int(system.ema.num_updates) == 2


def test_gan_resume_exact_continuation(vq, tmp_path):
    system = make_gan(vq)
    image = torch.randn(2, 1, 16, 16, 16)
    system.training_step(image)
    save_checkpoint(tmp_path / "resume.pt", system, progress={"epoch": 3, "next_batch": 1})
    expected = system.training_step(image)
    state = deepcopy(vq.state_dict())
    restored = make_gan(deepcopy(vq))
    progress = load_checkpoint(tmp_path / "resume.pt", restored)
    actual = restored.training_step(image)
    assert actual == expected
    assert progress["epoch"] == 3
    for key, value in restored.generator.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


def test_flow_freezing_and_rng_resume(vq, velocity, tmp_path):
    from medldm.models.vq import FrozenLatentAdapter

    latent = FrozenLatentAdapter(vq)
    optimizer = torch.optim.Adam(velocity.parameters(), lr=1e-3)
    system = FlowMatchingSystem(velocity, latent, optimizer, ema=EMA(velocity, decay=0.9))
    image = torch.randn(2, 1, 16, 16, 16)
    before = deepcopy(latent.state_dict())
    condition = Conditioning(torch.randn(2, 4, 12), torch.ones(2, 4, dtype=torch.bool))
    system.training_step(image, condition)
    save_checkpoint(tmp_path / "flow.pt", system)
    expected = system.training_step(image, condition)
    expected_weights = deepcopy(velocity.state_dict())
    load_checkpoint(tmp_path / "flow.pt", system)
    actual = system.training_step(image, condition)
    assert actual == expected
    for key, value in velocity.state_dict().items():
        torch.testing.assert_close(value, expected_weights[key], rtol=0, atol=0)
    for key, value in latent.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
