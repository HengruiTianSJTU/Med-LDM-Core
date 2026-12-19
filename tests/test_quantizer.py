# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from medldm.models import VectorQuantizer, VQAutoencoder3D


def test_assignments_match_dense_reference_and_straight_through_gradient():
    quantizer = VectorQuantizer(17, 3, distance_chunk_size=7).eval()
    image = torch.randn(2, 3, 3, 4, 5, requires_grad=True)
    quantized, commitment, info = quantizer(image)
    flat = image.detach().movedim(1, -1).reshape(-1, 3)
    distances = (flat[:, None] - quantizer.embedding.weight[None]).square().sum(-1)
    indices = distances.argmin(-1)
    expected = (
        F.embedding(indices, quantizer.embedding.weight).reshape(2, 3, 4, 5, 3).movedim(-1, 1)
    )
    torch.testing.assert_close(quantized, expected)
    assert torch.equal(info["indices"].flatten(), indices)
    quantized.sum().backward()
    torch.testing.assert_close(image.grad, torch.ones_like(image))
    assert commitment >= 0 and quantizer.embedding.weight.grad is None


def test_quantization_uses_pre_update_codebook_and_statistics_are_exact():
    quantizer = VectorQuantizer(7, 2, decay=0.8, distance_chunk_size=5)
    initial = deepcopy(quantizer.state_dict())
    image = torch.randn(2, 2, 3, 4, 2)
    quantized, _, info = quantizer(image)
    indices = info["indices"].flatten()
    flat = image.movedim(1, -1).reshape(-1, 2)
    counts = torch.bincount(indices, minlength=7).float()
    sums = torch.zeros(7, 2).index_add_(0, indices, flat)
    torch.testing.assert_close(quantizer.ema_count, initial["ema_count"] * 0.8 + counts * 0.2)
    torch.testing.assert_close(quantizer.ema_sum, initial["ema_sum"] * 0.8 + sums * 0.2)
    expected = (
        F.embedding(indices, initial["embedding.weight"]).reshape(2, 3, 4, 2, 2).movedim(-1, 1)
    )
    torch.testing.assert_close(quantized, expected)


def test_unused_entries_stay_finite_and_eval_does_not_update():
    quantizer = VectorQuantizer(64, 2, decay=0.5)
    for _ in range(150):
        quantizer(torch.zeros(1, 2, 1, 1, 1))
    assert torch.isfinite(quantizer.embedding.weight).all()
    state = deepcopy(quantizer.state_dict())
    quantizer.eval()(torch.randn(1, 2, 2, 2, 2))
    for key, value in state.items():
        torch.testing.assert_close(quantizer.state_dict()[key], value, rtol=0, atol=0)


def test_output_activation_is_applied_after_output_convolution():
    model = VQAutoencoder3D(
        channels=(8,),
        num_res_blocks=1,
        latent_channels=2,
        num_embeddings=8,
        output_activation="tanh",
    ).eval()
    with torch.no_grad():
        model.output.bias.fill_(100)
    images, _ = model(torch.randn(1, 1, 8, 8, 8))
    assert images.max() <= 1 and images.min() >= -1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"channels": ()},
        {"num_embeddings": 0},
        {"codebook_decay": 1.0},
        {"output_activation": "relu"},
    ],
)
def test_invalid_autoencoder_configuration(kwargs):
    with pytest.raises(ValueError):
        VQAutoencoder3D(**kwargs)
