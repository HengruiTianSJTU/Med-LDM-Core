# SPDX-License-Identifier: Apache-2.0
"""Exercise the real optional backend without downloading pretrained weights."""

import pytest
import torch

from medldm.objectives.perceptual import MultiviewPerceptualLoss


def test_reference_lpips_complete_checkpoint_and_reconstruction_gradient(tmp_path):
    lpips = pytest.importorskip("lpips")
    # Random backbone is used only to test loading/graph mechanics, not image quality.
    backend = lpips.LPIPS(net="alex", pnet_rand=True, pretrained=False, verbose=False).eval()
    state = backend.state_dict()
    path = tmp_path / "complete.pt"
    torch.save(state, path)
    distance = MultiviewPerceptualLoss.lpips(
        weights_path=path, net="alex", slices_per_axis=1, chunk_size=1
    )
    real = torch.randn(1, 1, 64, 64, 64)
    reconstruction = torch.randn_like(real).requires_grad_()
    loss = distance(real, reconstruction)
    loss.backward()
    assert torch.isfinite(loss) and reconstruction.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in distance.parameters())
    torch.save({key: value for key, value in state.items() if not key.startswith("net.")}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        MultiviewPerceptualLoss.lpips(weights_path=path, net="alex")
