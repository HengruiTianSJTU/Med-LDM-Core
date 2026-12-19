# SPDX-License-Identifier: Apache-2.0
"""Loss math without optimizer ownership or distributed wrappers."""

import torch
import torch.nn.functional as F


def adaptive_weight(reconstruction_loss, adversarial_loss, last_layer, weight=1.0):
    """Probe the exact decoder output parameter; release graph at final backward."""
    reconstruction_gradient = torch.autograd.grad(
        reconstruction_loss, last_layer, retain_graph=True
    )[0]
    adversarial_gradient = torch.autograd.grad(adversarial_loss, last_layer, retain_graph=True)[0]
    ratio = reconstruction_gradient.float().norm() / (adversarial_gradient.float().norm() + 1e-4)
    return ratio.clamp(0, 1e4).detach() * weight


def discriminator_loss(real, fake, kind="hinge"):
    if kind == "hinge":
        return 0.5 * (F.relu(1 - real).mean() + F.relu(1 + fake).mean())
    if kind == "logistic":
        return 0.5 * (F.softplus(-real).mean() + F.softplus(fake).mean())
    raise ValueError("Discriminator loss must be hinge or logistic")
