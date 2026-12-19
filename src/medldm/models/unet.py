# SPDX-License-Identifier: Apache-2.0
"""A configurable 3D velocity U-Net with masked token conditioning.

Attention is confined to explicitly selected resolutions. Spatial alignment uses
the skip tensor's size, so odd latent dimensions are supported.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from medldm.contracts import Conditioning
from medldm.serialization import ModelSerializationMixin

from .blocks import group_norm


class TimeEmbedding(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4), nn.SiLU(), nn.Linear(channels * 4, channels * 4)
        )

    def forward(self, time: Tensor) -> Tensor:
        half = self.channels // 2
        frequencies = torch.exp(
            torch.arange(half, device=time.device, dtype=torch.float32)
            * (-math.log(10000) / max(half - 1, 1))
        )
        phases = time.float()[:, None] * 1000 * frequencies[None]
        embedding = torch.cat((phases.sin(), phases.cos()), dim=-1)
        embedding = F.pad(embedding, (0, self.channels - embedding.shape[-1]))
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_channels, dropout):
        super().__init__()
        self.norm1 = group_norm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_channels, out_channels * 2)
        self.norm2 = group_norm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.skip = (
            nn.Conv3d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, value, time):
        hidden = self.conv1(F.silu(self.norm1(value)))
        scale, shift = self.time(F.silu(time)).chunk(2, dim=1)
        hidden = self.norm2(hidden) * (1 + scale[:, :, None, None, None])
        hidden = hidden + shift[:, :, None, None, None]
        return self.skip(value) + self.conv2(self.dropout(F.silu(hidden)))


class TokenAttention(nn.Module):
    def __init__(self, channels, context_dim, heads):
        super().__init__()
        if channels % heads:
            raise ValueError("Attention channels must be divisible by attention_heads")
        self.heads = heads
        self.norm = group_norm(channels)
        self.query = nn.Conv3d(channels, channels, 1)
        self.key = nn.Linear(context_dim, channels)
        self.value = nn.Linear(context_dim, channels)
        self.output = nn.Conv3d(channels, channels, 1)

    def forward(self, value: Tensor, context: Conditioning) -> Tensor:
        batch, channels, *spatial = value.shape
        head_dim = channels // self.heads
        query = self.query(self.norm(value)).flatten(2).transpose(1, 2)
        query = query.reshape(batch, -1, self.heads, head_dim).transpose(1, 2)
        key = self.key(context.tokens).reshape(batch, -1, self.heads, head_dim).transpose(1, 2)
        val = self.value(context.tokens).reshape(batch, -1, self.heads, head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query, key, val, attn_mask=context.mask[:, None, None, :]
        )
        attended = attended.transpose(1, 2).reshape(batch, -1, channels).transpose(1, 2)
        return value + self.output(attended.reshape(batch, channels, *spatial))


class VelocityUNet3D(ModelSerializationMixin, nn.Module):
    """Velocity predictor; train with ``RectifiedFlowObjective``.

    Null conditioning uses a learned token through the same attention path. Its
    parameter remains in every forward graph, including fully conditional batches,
    so DDP does not need unused-parameter discovery.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int | None = None,
        model_channels: int = 64,
        channel_mult=(1, 2, 4),
        num_res_blocks: int = 2,
        context_dim: int = 768,
        attention_levels=(False, False, True),
        attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if len(channel_mult) != len(attention_levels) or not channel_mult:
            raise ValueError("channel_mult and attention_levels must have equal nonzero length")
        if min(in_channels, model_channels, num_res_blocks, context_dim, attention_heads) <= 0:
            raise ValueError("Channel counts, blocks and heads must be positive")
        if not attention_levels[-1]:
            raise ValueError("The deepest level must use token attention for conditioning")
        if not 0 <= dropout < 1 or any(m <= 0 for m in channel_mult):
            raise ValueError("Invalid dropout or channel multiplier")
        out_channels = in_channels if out_channels is None else out_channels
        self.config = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            model_channels=model_channels,
            channel_mult=list(channel_mult),
            num_res_blocks=num_res_blocks,
            context_dim=context_dim,
            attention_levels=list(attention_levels),
            attention_heads=attention_heads,
            dropout=dropout,
        )
        self.in_channels, self.context_dim = in_channels, context_dim
        self.null_token = nn.Parameter(torch.randn(1, 1, context_dim) * 0.02)
        self.time = TimeEmbedding(model_channels)
        self.input = nn.Conv3d(in_channels, model_channels, 3, padding=1)
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        self.up = nn.ModuleList()
        current = model_channels
        widths = [model_channels * multiplier for multiplier in channel_mult]
        for level, width in enumerate(widths):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResidualBlock(current, width, model_channels * 4, dropout))
                current = width
            if attention_levels[level]:
                blocks.append(TokenAttention(width, context_dim, attention_heads))
            self.down.append(blocks)
            if level + 1 < len(widths):
                self.downsample.append(nn.Conv3d(width, width, 3, stride=2, padding=1))
        self.middle = ResidualBlock(current, current, model_channels * 4, dropout)
        for level in reversed(range(len(widths))):
            width = widths[level]
            blocks = nn.ModuleList(
                [ResidualBlock(current + width, width, model_channels * 4, dropout)]
            )
            blocks.extend(
                ResidualBlock(width, width, model_channels * 4, dropout)
                for _ in range(num_res_blocks - 1)
            )
            if attention_levels[level]:
                blocks.append(TokenAttention(width, context_dim, attention_heads))
            self.up.append(blocks)
            current = width
        self.output = nn.Sequential(
            group_norm(current), nn.SiLU(), nn.Conv3d(current, out_channels, 3, padding=1)
        )

    def null_conditioning(self, batch: int, length: int = 1) -> Conditioning:
        tokens = self.null_token.expand(batch, length, -1)
        return Conditioning(
            tokens, torch.ones(batch, length, dtype=torch.bool, device=tokens.device)
        )

    def _blocks(self, blocks, hidden, time, conditioning):
        for block in blocks:
            hidden = (
                block(hidden, conditioning)
                if isinstance(block, TokenAttention)
                else block(hidden, time)
            )
        return hidden

    def forward(
        self, sample: Tensor, time: Tensor, conditioning: Conditioning | None = None
    ) -> Tensor:
        if sample.ndim != 5 or sample.shape[1] != self.in_channels:
            raise ValueError("Expected volume [B,in_channels,D,H,W]")
        if time.shape != (sample.shape[0],):
            raise ValueError("Expected one continuous time per batch item")
        if conditioning is None:
            conditioning = self.null_conditioning(sample.shape[0])
        else:
            if (
                conditioning.tokens.shape[0] != sample.shape[0]
                or conditioning.tokens.shape[2] != self.context_dim
            ):
                raise ValueError("Conditioning batch or embedding dimension mismatch")
            conditioning = Conditioning(
                conditioning.tokens + self.null_token * 0, conditioning.mask
            )
        time_embedding = self.time(time)
        hidden = self.input(sample)
        skips = []
        for level, blocks in enumerate(self.down):
            hidden = self._blocks(blocks, hidden, time_embedding, conditioning)
            skips.append(hidden)
            if level < len(self.downsample):
                hidden = self.downsample[level](hidden)
        hidden = self.middle(hidden, time_embedding)
        for blocks in self.up:
            skip = skips.pop()
            if hidden.shape[2:] != skip.shape[2:]:
                hidden = F.interpolate(hidden, size=skip.shape[2:], mode="nearest")
            hidden = self._blocks(
                blocks, torch.cat((hidden, skip), dim=1), time_embedding, conditioning
            )
        return self.output(hidden)
