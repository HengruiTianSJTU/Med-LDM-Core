# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from medldm.contracts import LatentAutoencoder
from medldm.data.statistics import estimate_latent_scaling
from medldm.models.adapters import ContinuousLatentAdapter, FrozenLatentAdapter
from medldm.systems import FlowMatchingSystem


class OtherAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv3d(1, 2, 1)
        self.decoder = nn.Conv3d(2, 1, 1)

    def encode(self, images):
        return self.encoder(images)

    def decode(self, latent):
        return self.decoder(latent)


def test_continuous_autoencoder_trains_existing_flow_system(velocity):
    latent = FrozenLatentAdapter(
        ContinuousLatentAdapter(OtherAutoencoder(), latent_channels=2, spatial_factor=(1, 1, 1))
    )
    assert isinstance(latent, LatentAutoencoder)
    reconstruction, commitment = latent(torch.randn(2, 1, 5, 7, 3))
    assert reconstruction.shape == (2, 1, 5, 7, 3) and commitment == 0
    system = FlowMatchingSystem(velocity, latent, torch.optim.Adam(velocity.parameters(), lr=1e-3))
    metrics = system.training_step(torch.randn(2, 1, 5, 7, 3))
    assert metrics["accepted"] == 1


def test_streaming_latent_calibration_matches_dense():
    adapter = FrozenLatentAdapter(
        ContinuousLatentAdapter(OtherAutoencoder(), latent_channels=2, spatial_factor=(1, 1, 1))
    )
    batches = [torch.randn(2, 1, 3, 4, 5) for _ in range(3)]
    scaling = estimate_latent_scaling(adapter, batches, center=True)
    latent = torch.cat([adapter.encode(batch).detach().flatten() for batch in batches])
    normalized = scaling.normalize(latent)
    torch.testing.assert_close(normalized.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(normalized.std(unbiased=False), torch.tensor(1.0))
