# SPDX-License-Identifier: Apache-2.0
"""Explicit torchrun lifecycle and dataloader sharding helpers."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler


@dataclass
class DistributedContext:
    device: torch.device
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    owns_group: bool = False

    @classmethod
    def initialize(cls, device: str | None = None) -> "DistributedContext":
        world = int(os.environ.get("WORLD_SIZE", "1"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        selected = torch.device(device or (f"cuda:{local}" if torch.cuda.is_available() else "cpu"))
        if selected.type == "cuda":
            torch.cuda.set_device(selected)
        owns = world > 1 and not dist.is_initialized()
        if owns:
            dist.init_process_group("nccl" if selected.type == "cuda" else "gloo")
        if dist.is_initialized():
            return cls(selected, dist.get_rank(), dist.get_world_size(), local, owns)
        return cls(selected)

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def wrap(self, model: nn.Module) -> nn.Module:
        model = model.to(self.device)
        if self.world_size == 1:
            return model
        ids = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=ids, find_unused_parameters=False)

    def sampler(self, dataset, *, shuffle=True, seed=0, drop_last=False):
        return DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )

    def mean(self, value: torch.Tensor) -> torch.Tensor:
        result = value.detach().clone()
        if self.world_size > 1:
            dist.all_reduce(result)
            result /= self.world_size
        return result

    def close(self) -> None:
        if self.owns_group and dist.is_initialized():
            dist.destroy_process_group()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
