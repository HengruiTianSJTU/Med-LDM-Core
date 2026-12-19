# SPDX-License-Identifier: Apache-2.0
"""Memory-bounded vector quantization with globally synchronized EMA statistics."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


class VectorQuantizer(nn.Module):
    """Nearest-neighbor codebook with straight-through encoder gradients.

    FP32 distances are bounded to ``distance_chunk_size × num_embeddings``.
    Counts and sums need no dense one-hot matrix. Training updates the codebook
    collectively after lookup; evaluation never mutates it.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_weight: float = 0.25,
        decay: float = 0.99,
        distance_chunk_size: int = 4096,
    ):
        super().__init__()
        if min(num_embeddings, embedding_dim, distance_chunk_size) < 1:
            raise ValueError("Codebook dimensions and chunk size must be positive")
        if not 0 <= decay < 1 or commitment_weight < 0:
            raise ValueError("Expected decay in [0,1) and nonnegative commitment weight")
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.commitment_weight, self.decay = commitment_weight, decay
        self.distance_chunk_size = distance_chunk_size
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=embedding_dim**-0.5)
        self.embedding.requires_grad_(False)
        self.register_buffer("ema_count", torch.ones(num_embeddings))
        self.register_buffer("ema_sum", self.embedding.weight.detach().clone())

    def forward(self, encoded: Tensor):
        if encoded.ndim != 5 or encoded.shape[1] != self.embedding_dim:
            raise ValueError("Expected encoded volume [B,embedding_dim,D,H,W]")
        with torch.autocast(encoded.device.type, enabled=False):
            values = encoded.float().movedim(1, -1).contiguous()
            flat = values.reshape(-1, self.embedding_dim)
            weights = self.embedding.weight.float()
            indices = []
            with torch.no_grad():
                squared_weights = weights.square().sum(dim=1)
                for part in flat.split(self.distance_chunk_size):
                    distances = part.square().sum(dim=1, keepdim=True) + squared_weights
                    distances = distances - 2 * part @ weights.T
                    indices.append(distances.argmin(dim=1))
                indices = torch.cat(indices)
                selected = F.embedding(indices, weights).reshape_as(values)
            loss = self.commitment_weight * F.mse_loss(values, selected)
            quantized = values + (selected - values).detach()
            if self.training:
                self._update(flat.detach(), indices)
        shape = (encoded.shape[0], *encoded.shape[2:])
        return quantized.movedim(-1, 1).contiguous(), loss, {"indices": indices.reshape(shape)}

    @torch.no_grad()
    def _update(self, values: Tensor, indices: Tensor):
        count = torch.bincount(indices, minlength=self.num_embeddings).to(values.dtype)
        total = torch.zeros(self.num_embeddings, self.embedding_dim, device=values.device)
        total.index_add_(0, indices, values)
        if dist.is_initialized():
            dist.all_reduce(count)
            dist.all_reduce(total)
        self.ema_count.lerp_(count.to(self.ema_count), 1 - self.decay)
        self.ema_sum.lerp_(total.to(self.ema_sum), 1 - self.decay)
        denominator = self.ema_count.clamp_min(torch.finfo(self.ema_count.dtype).tiny)
        updated = self.ema_sum / denominator[:, None]
        self.embedding.weight.copy_(torch.where(count[:, None] > 0, updated, self.embedding.weight))
