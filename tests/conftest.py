# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.fixture(autouse=True)
def deterministic_seed():
    torch.manual_seed(123)
    torch.set_num_threads(2)


@pytest.fixture
def vq():
    from medldm.models import VQAutoencoder3D

    return VQAutoencoder3D(channels=(8, 16), num_res_blocks=1, latent_channels=2, num_embeddings=16)


@pytest.fixture
def velocity():
    from medldm.models import VelocityUNet3D

    return VelocityUNet3D(
        in_channels=2,
        model_channels=8,
        channel_mult=(1, 2),
        num_res_blocks=1,
        context_dim=12,
        attention_levels=(False, True),
        attention_heads=2,
    )
