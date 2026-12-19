# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest
import torch

from medldm.contracts import Conditioning, LatentScaling
from medldm.objectives.perceptual import MultiviewPerceptualLoss
from medldm.pipelines import LatentFlowPipeline
from medldm.runtime.precision import Precision
from medldm.systems import FlowMatchingSystem


def test_invalid_conditioning_rejected():
    with pytest.raises(ValueError, match="at least one"):
        Conditioning(torch.zeros(1, 3, 4), torch.zeros(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        Conditioning(torch.zeros(1, 3, 4), torch.ones(1, 3))


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_invalid_latent_scales(scale):
    with pytest.raises(ValueError):
        LatentScaling(scale)


def test_flow_refuses_trainable_latent_model(vq, velocity):
    with pytest.raises(ValueError, match="frozen"):
        FlowMatchingSystem(velocity, vq, torch.optim.Adam(velocity.parameters()))


def test_pipeline_error_restores_model_modes(vq, velocity):
    pipeline = LatentFlowPipeline(vq, velocity)
    vq.train()
    velocity.train()
    with pytest.raises(ValueError, match="Noise"):
        pipeline((1, 2, 4, 4, 4), noise=torch.zeros(1))
    assert vq.training and velocity.training


def test_pretrained_class_mismatch_is_explicit(vq, velocity, tmp_path):
    vq.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="not a VelocityUNet3D"):
        type(velocity).from_pretrained(tmp_path)


def test_precision_skips_nonfinite_optimizer_step():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    precision = Precision("cpu")
    accepted, _ = precision.step(parameter * torch.tensor(float("nan")), optimizer, [parameter])
    assert not accepted and float(parameter.detach()) == 1


def test_perceptual_resume_rejects_different_slice_policy():
    module = torch.nn.Identity()
    first = MultiviewPerceptualLoss(module, slices_per_axis=2)
    second = MultiviewPerceptualLoss(deepcopy(module), slices_per_axis=3)
    with pytest.raises(ValueError, match="slice policy"):
        second.load_state_dict(first.state_dict())
