# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from medldm.objectives.perceptual import MultiviewPerceptualLoss


class SquaredDistance(nn.Module):
    def forward(self, first, second):
        return (first - second).square().mean(dim=(1, 2, 3), keepdim=True)


def test_chunked_perceptual_loss_and_gradients_match_dense():
    first = torch.randn(2, 1, 5, 7, 9)
    second = torch.randn_like(first).requires_grad_()
    chunked = MultiviewPerceptualLoss(SquaredDistance(), None, chunk_size=3, recompute=True)
    dense = MultiviewPerceptualLoss(SquaredDistance(), None, chunk_size=100, recompute=False)
    loss = chunked(first, second)
    gradient = torch.autograd.grad(loss, second)[0]
    expected = dense(first, second)
    expected_gradient = torch.autograd.grad(expected, second)[0]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(gradient, expected_gradient)
    assert gradient.abs().sum() > 0
