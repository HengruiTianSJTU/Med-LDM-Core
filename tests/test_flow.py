# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from medldm.contracts import Conditioning, LatentScaling
from medldm.objectives import RectifiedFlowObjective
from medldm.solvers import ODESolver


def test_flow_endpoints_and_scale():
    clean = torch.randn(2, 2, 3, 4, 5)
    noise = torch.randn_like(clean)
    scaling = LatentScaling(2.5, -0.3)
    objective = RectifiedFlowObjective(scaling=scaling)
    batch = objective.prepare(clean, noise=noise, time=torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(batch.sample[0], noise[0])
    torch.testing.assert_close(batch.sample[1], scaling.normalize(clean[1]))
    torch.testing.assert_close(batch.target, scaling.normalize(clean) - noise)
    torch.testing.assert_close(scaling.denormalize(scaling.normalize(clean)), clean)


def test_time_sampling_generator_reproducibility():
    objective = RectifiedFlowObjective()
    latents = torch.zeros(8, 2, 4, 4, 4)
    first = objective.prepare(latents, generator=torch.Generator().manual_seed(4))
    second = objective.prepare(latents, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(first.sample, second.sample)
    assert ((first.time > 0) & (first.time < 1)).all()


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_ode_constant_velocity(method):
    initial = torch.randn(2, 1, 3, 3, 3)
    seen = []
    output = ODESolver(8, method).integrate(
        lambda x, t: torch.ones_like(x) * 3, initial, callback=lambda step, x: seen.append(step)
    )
    torch.testing.assert_close(output, initial + 3)
    assert seen == list(range(1, 9))


def test_heun_convergence():
    initial = torch.ones(1, 1, 1, 1, 1)
    exact = torch.exp(torch.tensor(1.0))
    euler = ODESolver(16, "euler").integrate(lambda x, t: x, initial)
    heun = ODESolver(16, "heun").integrate(lambda x, t: x, initial)
    assert (heun - exact).abs().max() < (euler - exact).abs().max() / 10


def test_masked_tokens_do_not_affect_predictions(velocity):
    velocity.eval()
    sample = torch.randn(2, 2, 5, 7, 3)
    tokens = torch.randn(2, 4, 12)
    mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    changed = tokens.clone()
    changed[~mask] = 1e4
    first = velocity(sample, torch.tensor([0.2, 0.5]), Conditioning(tokens, mask))
    second = velocity(sample, torch.tensor([0.2, 0.5]), Conditioning(changed, mask))
    assert first.shape == sample.shape
    torch.testing.assert_close(first, second)


def test_conditional_and_null_graphs_use_all_parameters(velocity):
    for conditional in (False, True):
        velocity.zero_grad(set_to_none=True)
        context = (
            Conditioning(torch.randn(2, 3, 12), torch.ones(2, 3, dtype=torch.bool))
            if conditional
            else None
        )
        velocity(torch.randn(2, 2, 4, 4, 4), torch.rand(2), context).square().mean().backward()
        assert all(parameter.grad is not None for parameter in velocity.parameters())


@pytest.mark.parametrize("kwargs", [{"num_steps": 0}, {"method": "rk4"}])
def test_solver_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ODESolver(**kwargs)
