# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from medldm.models.adapters import FrozenLatentAdapter
from medldm.runtime import EMA
from medldm.runtime.checkpoint import load_checkpoint, save_checkpoint
from medldm.runtime.precision import Precision
from medldm.systems import FlowMatchingSystem


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for FP16 scaler validation"
)
def test_fp16_flow_scaler_resume(vq, velocity, tmp_path):
    device = torch.device("cuda:0")
    vq, velocity = vq.to(device), velocity.to(device)
    system = FlowMatchingSystem(
        velocity,
        FrozenLatentAdapter(vq),
        torch.optim.Adam(velocity.parameters(), lr=1e-4),
        precision=Precision(device, "fp16", max_grad_norm=1.0),
        ema=EMA(velocity, 0.9),
    )
    images = torch.randn(2, 1, 16, 16, 16, device=device)
    accepted = False
    for _ in range(5):
        accepted = bool(system.training_step(images)["accepted"])
        if accepted:
            break
    assert accepted
    save_checkpoint(tmp_path / "fp16.pt", system)
    expected = system.training_step(images)
    expected_scale = system.precision.scaler.get_scale()
    load_checkpoint(tmp_path / "fp16.pt", system)
    actual = system.training_step(images)
    assert actual == expected
    assert system.precision.scaler.get_scale() == expected_scale
